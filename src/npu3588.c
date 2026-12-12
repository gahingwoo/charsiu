// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 w8a8 backend. include/charsiu_npu3588.h says what it computes
 * and what it refuses; this file is how. Under CHARSIU_NPU3588_W4=1 it also
 * runs int4 tensors as W4A8 on the int4 x int4 arm (see THE INT4 ARM below).
 *
 * NOTHING HERE IS SHARED WITH THE RK3576 PATH. npudev.c is not called and not
 * changed: the RK3576 stream, its coefficient buffers, its int4 and its two
 * cores stay where they are. What this shares is the arithmetic around the
 * dot product -- npu_tensor_build's weights, charsiu_act_q1's activation and
 * npu_matvec's dequant -- because that is what makes the CPU reference an
 * oracle for it.
 *
 * ONE FD A CORE, ONE JOB A CORE A CALL. RK3588 has three cores with an IOMMU
 * each and rocket gives every fd its own domain, so an IOVA means something
 * only on the fd that allocated it. CHARSIU_NPU3588_CORES (1, 2 or 3; default
 * 1, and anything else is refused on stderr and read as 1) is how many fds
 * the backend opens; everything that belongs to one fd is in struct r88_core.
 * Every task of a call that goes to one core is in one job on that core's fd,
 * so rocket runs them in order, and one wait on that core's output covers
 * them. A call submits every core's job before it waits on any. A GROUP
 * (npu3588_matvec_group/_matmul_group) is still one job a core: the tasks of
 * every member that reads the same input, one submit and one wait a core
 * where it was one a tensor -- 197 rounds a token became 113 on Qwen3-0.6B.
 *
 * THE SPLIT IS BY OUTPUT CHANNEL, FIXED PER TENSOR. A tensor's padded N is cut
 * into the cores' shares in groups of 32 channels, as evenly as the groups
 * allow (a share can be empty: N = 32 on three cores is one core's), and
 * core c packs ONLY ITS OWN CHANNELS, every K slice of them, into a weight
 * buffer on its own fd. The tiles are independent (disjoint output ranges,
 * the same input), so each core tiles its share by itself, writes its own
 * output buffer, and the host reads each output channel from the one core
 * that owns it; nothing in the arithmetic moves. The input is copied to
 * every core, since each fd needs it at its own IOVA.
 *
 * MEMORY. The weights are NOT copied to every core: across the cores they
 * take what one core's packing takes (each core's buffer carries its own
 * IN_MARGIN), and each fd's 32-bit IOVA space holds only its share. What is
 * per core is the scratch: the input (the same bytes on every core), the
 * output share and the register streams. A design that packed the whole
 * tensor on every fd would cost the weights once a core, three times on
 * three cores, and on a large model would not fit three 4 GiB IOVA spaces.
 *
 * A FAILED CORE TURNS THE BACKEND OFF. A submit that fails or a wait that
 * times out on ANY core makes the call fail as a whole: the cores already
 * submitted are still waited on (so no buffer is reused under a running job),
 * nothing of any core's output is read, r->dead is set, and that call and
 * every later one take the CPU. Until one core is exact on the board, the
 * default stays 1.
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <errno.h>
#include <math.h>
#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_rk3588.h"
#include "charsiu_npu3588.h"
#ifndef CHARSIU_RK3588_SIM
#include "cpuhold.h"
#endif

/*
 * CHARSIU_NPU3588_NEON=0: the scalar slice sums and dequant, for an A/B. The
 * vector arms give the same bits (sum_items, deq_span; npu3588_host runs
 * both). r449, TaishanPi 4M, three reps interleaved, text identical: Qwen3-0.6B
 * 164-token prompt 381-384 -> 353-359 ms and decode 30.2-30.3 -> 31.9 tok/s;
 * Llama-3.2-1B 554-556 -> 517-522 ms, 19.6 -> 20.2; Qwen3-1.7B 790-794 ->
 * 742-747 ms, 13.2 -> 13.75.
 */
static int r88_neon = 1;

/* the most fds the backend opens; CHARSIU_NPU3588_CORES picks 1 .. this */
#define NPU3588_CORES_MAX 3

#define ALIGN_UP(v, a) (((v) + (a) - 1) / (a) * (a))

/* one task's stream: 126 words today, room for 128 */
#define TASK_WORDS 128
#define TASK_BYTES (TASK_WORDS * 8)

/* rocket-userspace allocates a bank of margin past an int32 cube */
#define OUT_MARGIN 32768
#define IN_MARGIN  4096

/* two seconds, then the backend is off for the rest of the process */
#define WAIT_NS 2000000000LL

struct r88_ent {
	const struct npu_tensor *t;
	int state;               /* 1 packed, -1 refused */
	unsigned n, np, k, ks;   /* np: n to 32; ks: K slices */
	unsigned kslice;         /* the K slice it was packed at (CHARSIU_NPU3588_KSLICE) */
	/* core c's share: output channels c0 .. c0 + cn, multiples of 32, cn may be 0 */
	unsigned c0[NPU3588_CORES_MAX], cn[NPU3588_CORES_MAX];
	/* core c's channels, every slice, slice s at slice_woff(e, c, s), on core c's fd */
	struct charsiu_bo w[NPU3588_CORES_MAX];
	/*
	 * CHARSIU_NPU3588_FUSE: w[c] is a range of core c's slab slab[c], not a
	 * buffer of its own (sub[c] set): close() frees the slab, not this.
	 */
	unsigned char sub[NPU3588_CORES_MAX];
	short slab[NPU3588_CORES_MAX];
	/*
	 * CHARSIU_NPU3588_CPU_FRAC: the channels core c runs in a DECODE call,
	 * the first dn[c] of its share; the CPU computes the rest of the share
	 * (cpu_rows) while the cores stream theirs. dn == cn without the knob,
	 * and a batched call always runs all of cn.
	 */
	unsigned dn[NPU3588_CORES_MAX];
	double pwait;            /* CHARSIU_NPU3588_PROF: ms waited, this tensor */
	unsigned long pcalls, ptasks;
	/*
	 * CHARSIU_NPU3588_W4: an int4 tensor (t->packed) on the int4 x int4
	 * arm, one K slice per scale group. Channels go in groups of 64
	 * (np, the shares, the CPU share), a slice is K padded to 128 at half
	 * a byte a code, and wsum4[s * np + o] is the sum of channel o's codes
	 * in slice s, the constant of the nibble split (rk3588_w4_split). See
	 * the W4 block above ent_pack.
	 */
	unsigned w4;
	int32_t *wsum4;
	float *sc4;              /* the steps as [s * np + o], for w4_item's vector arm */
	/*
	 * The channels with a K slice rk3588_w4_bound_ok does not certify:
	 * packed as zero codes (the NPU computes 0 there, inside int16) and
	 * recomputed on the CPU after every round (w4_fix). nbad of them.
	 */
	unsigned *bad, nbad;
	unsigned char *isbad;    /* n flags, for the packer */
};

#ifdef CHARSIU_RK3588_SIM
struct simbo {
	uint32_t handle;
	uint64_t iova;
	size_t size;
	void *map;
};
#endif

/* one call's scratch on one core: the input, the int32 output, the streams */
struct r88_scr {
	struct charsiu_bo in, out, reg;
};

/*
 * CHARSIU_NPU3588_REGCACHE (default on, =0 off): one round's register streams
 * on one core, kept.
 * A decode round's streams are a function of the tensors it carries, the
 * input and output buffers' addresses and the cube (w, h), and of nothing
 * the token changes: the weights never move after packing, and decode's
 * scratch stops growing after the first token. So the streams are emitted
 * once into an arena buffer of their own and every later round with the same
 * key submits them as they are: no emission, and no sync of reg (nothing the
 * CPU writes is in it any more). The key is everything the stream reads; a
 * round whose key is new is emitted, as before, and cached if there is room.
 */
#define RC_ARENA_BYTES  (1u << 20)
#define RC_ARENAS_MAX   16u
#define RC_ENTRIES_MAX  4096u

/* CHARSIU_NPU3588_FUSE's slabs: their size, and how many a core may have */
#define SLAB_BYTES (16u << 20)
#define SLAB_MAX   1024u

struct r88_rc {
	const struct npu_tensor *t[NPU3588_GROUP_MAX];
	unsigned ne, w, h, stream;
	uint64_t in_dma, out_dma;
	struct charsiu_task *tasks;
	unsigned ntask;
	unsigned mtask[NPU3588_GROUP_MAX];
};

/* the alternate scratch sets a call may swap in, below */
enum { SCR_BIG, SCR_BATCH, SCR_ALT };

/* CHARSIU_NPU3588_SIZED's classes: 64 KiB to 16 MiB in half octaves */
#define SZ_CLASSES 17u
#define SZ_BASE    (64u << 10)

struct r88_core {
	struct charsiu_device *dev;          /* NULL in the simulator */
	struct charsiu_bo in, out, reg;      /* scratch, grown, never shrunk */
	/*
	 * EVERY PREP AND FINI SYNCS THE WHOLE BO (rocket's PREP_BO and FINI_BO
	 * take a handle and nothing else, see run_job), and scratch only
	 * grows, so a small call pays for the largest call that shared its
	 * buffer: a 3 MB out made each decode call wait about 0.3 ms longer on
	 * the TaishanPi 4M. So a call swaps in a set of its own kind for its
	 * duration: alt[SCR_BIG] for an output over BIG_OUT (the output
	 * projection), alt[SCR_BATCH] for a batched call (npu3588_matmul and
	 * _group). Decode's in, out and reg are then sized by decode alone.
	 */
	struct r88_scr alt[SCR_ALT];
	/*
	 * CHARSIU_NPU3588_SIZED=1: a batched call's in and out from the class
	 * its own bytes fall in (sized_class), so o and down stop paying
	 * gate+up's sync. See sets_enter.
	 */
	struct charsiu_bo bin[SZ_CLASSES], bout[SZ_CLASSES];
	struct charsiu_task *tasks;          /* this core's job of this call */
	unsigned taskcap, ntask;
	uint32_t ins[1 + NPU3588_GROUP_MAX], outs[2];
	struct charsiu_joblist job;
	unsigned long jobs, tasks_run;       /* for the close() summary */
	/* CHARSIU_NPU3588_REGCACHE: the cached rounds and the arenas they are in */
	struct r88_rc *rc;
	unsigned nrc, caprc, rc_next;
	struct charsiu_bo arena[RC_ARENAS_MAX];
	unsigned narena;
	size_t arena_used;                   /* in arena[narena - 1] */
	/*
	 * CHARSIU_NPU3588_FUSE: the slabs the weights are packed into, in pack
	 * order and with no gap, so q, k and v (gate and up) lie one after
	 * another; dirty until the CPU's writes are given to the device.
	 */
	struct r88_slab {
		struct charsiu_bo bo;
		size_t used;
		int dirty;
	} slab[SLAB_MAX];
	unsigned nslab;
	/* CHARSIU_NPU3588_FLAG_WAIT: a page the job also writes, polled instead of out */
	struct charsiu_bo flag;
	/* CHARSIU_NPU3588_ATTN: the fp16 attention's buffers, [0] scores, [1] values */
	struct charsiu_bo ain[2], aw[2], aout[2], areg[2];
	struct charsiu_task atask[2][64];
	struct charsiu_joblist ajob[2];
	uint32_t ains[2][2], aouts[2][1];
	int use_reg;                         /* this call emitted into reg */
#ifdef CHARSIU_RK3588_SIM
	/* this fd's buffers and its own IOVA and handle spaces */
	struct simbo *sb;
	unsigned nsb, capsb;
	uint64_t next_iova;
	uint32_t next_handle;
	const struct charsiu_joblist *pending; /* submitted, run at the wait */
#endif
};

struct r88_pend;

/*
 * The scratch a round runs in: the alternate set swapped in (or -1), and
 * under CHARSIU_NPU3588_SIZED each core's in and out class (or -1).
 * sets_enter fills it and swaps them in, sets_leave swaps them back.
 */
struct r88_sets {
	int set;
	int ci[NPU3588_CORES_MAX], co[NPU3588_CORES_MAX];
};

struct npu3588 {
	int sim, dead;
	unsigned ncores;
	struct r88_core core[NPU3588_CORES_MAX];
	struct r88_ent *e;
	unsigned ne, cape, last;
	int8_t *q1;                          /* matmul: rows of q1 */
	size_t q1cap;
	float *d1;
	int32_t *acc;                        /* a member after another, m x np each */
	size_t acccap;
	size_t accoff[NPU3588_GROUP_MAX];    /* where each member of the last round starts */
	/*
	 * calls and rows count TENSORS (a group of three is three calls);
	 * rounds counts what the device saw: one job a core, one submit and one
	 * wait a core, however many tensors it carried. grouped is the rounds
	 * that carried more than one, gcalls the tensors they carried, summed
	 * over those rounds (a two-chunk batched group counts its members twice).
	 */
	unsigned long calls, rows, ntasks, refused, packed;
	unsigned long rounds, grouped, gcalls, tokens, packed_open;
	double dev_ms, pack_ms, pack_open_ms;
	/*
	 * THE ROUND IN FLIGHT between npu3588_group_begin and _end (the prompt
	 * pipeline), NULL until the first. pend_on says one is in flight; any
	 * other entry refuses while it is (pend_refused), so its caller computes
	 * on the CPU and the in-flight job keeps its buffers. async_wait_ms is
	 * the time _end spent in the wait, the device time the CPU work between
	 * the two did not cover.
	 */
	struct r88_pend *pend;
	struct r88_sets pend_sets;
	int pend_on, pend_fuse;
	unsigned pend_mc, pend_done;
	float *pend_ys[NPU3588_GROUP_MAX];
	unsigned long async_jobs, pend_refused;
	double async_wait_ms, async_ms, last_wait_ms;
	/*
	 * CHARSIU_NPU3588_PROF=1: where a call's time goes, in ms summed over
	 * calls: [0] the CPU-ownership preps of in and reg, [1] input packing
	 * (straight into every busy core's in) and the register streams, [2]
	 * the finis of in and reg, [3] the submits, [4] the waits (the output's prep, which
	 * covers the job and the output's sync), [5] the slice sums and the
	 * output's fini.
	 */
	int prof;
	double pt[6];
	/*
	 * CHARSIU_NPU3588_CPU_FRAC=f (default 0.35, 0.25 under W4; 0 is off; 0 .. 1): a decode call's
	 * tensors give about f of every core's channels, in groups of 32, to
	 * the CPU, which computes them on the pool between the submits and the
	 * waits -- the time the A76s otherwise spend blocked on the fence.
	 * CHARSIU_NPU3588_CPU_FRAC_HEAD (default 0) is the same for a tensor
	 * wider than CPU_HEAD_N (the output head).
	 *
	 * r462, TaishanPi 4M, no taskset, -t 4, 164-token prompt, -n 128, 3
	 * interleaved reps, text and charsiu_ppl fnv64 identical at every f:
	 * Qwen3-0.6B 32.03-32.07 tok/s at 0, 32.43-32.79 at 0.1, 32.54-32.88 at
	 * 0.2, 33.51-33.94 at 0.35, 33.00-33.46 at 0.5; Qwen3-1.7B 13.97-14.05
	 * at 0, 14.40-14.64 at 0.35, 13.82-14.07 at 0.5. The head at 0.2 did not
	 * add to 0.2 alone. The CPU's share at 0.35 is ~127 us a call (0.6B),
	 * ~410 (1.7B): the fixed part of the NPU's wait, not its bandwidth, is
	 * what it hides, so the gain is a few percent and peaks below 0.5. The CPU's dot product
	 * is the int8 x int8 -> int32 sum of the same codes, exact in any
	 * order, and the dequant is dequant_row's, so the bits do not move.
	 * hyb_dot: SDOT is there (HWCAP_ASIMDDP); without it the widening
	 * multiply-accumulate, the same int32.
	 */
	double cpu_frac, cpu_frac_head;
	int hyb_dot;
	unsigned long cpu_rows_done, cpu_calls;
	double cpu_ms;
	/* PROF: the out prep that ends every wait, by out size (<64 KiB, <1 MiB, more) */
	double osync[3];
	unsigned long nosync[3];
	/*
	 * The bytes the syncs of a call walk, summed over calls and cores (the
	 * simulator counts them too): [0] out's prep at the end of the wait,
	 * [1] in's fini after packing. A sync is the whole BO, so this is BO
	 * sizes, not bytes written. Printed under PROF.
	 */
	double syncb[2];
	/* CHARSIU_NPU3588_SIZED: see struct r88_core's bin and bout */
	int sized;
	/*
	 * CHARSIU_NPU3588_LAYOUT: how a BATCHED call's padded M lies on the
	 * input cube (decode is always w = 1, h = 1 or 4). LAY_H is w = 1 and M on
	 * the height, the layout rocket-userspace runs; LAY_W is M on the
	 * width, h = 1; LAY_WH is a fixed height lay_hh and the rest on the
	 * width. The bytes of the input and of the int32 output are the same
	 * in all three (job_rk3588.c packs pixel (y, x) as row y * w + x), so
	 * only the register program differs.
	 */
	int lay;
	unsigned lay_hh;
	/*
	 * CHARSIU_NPU3588_LEAN_SYNC=1: no PREP_BO on in and reg before the CPU
	 * writes them, and no FINI_BO on out after the CPU has read it. The NPU
	 * never writes in or reg and the CPU never writes out, so on a
	 * non-coherent arm64 those syncs move no data; the job that used them
	 * is known finished, because its out was waited on. On by default: on a
	 * TaishanPi 4M the hashes held at 1 and 3 cores in every layout (r440),
	 * and a 164-token prompt went from about 0.95 to 0.8 s. =0 restores
	 * every sync.
	 */
	int lean;
	/*
	 * THE DECODE KNOBS, each exact on the desk (tests/npu3588_host.c,
	 * charsiu_ppl_r88sim) on and off. STREAM=1, DECODE_H=1, REGCACHE=1 and
	 * FLAG_WAIT=1 are the defaults since r443 (TaishanPi 4M, Qwen3-0.6B, -n 64
	 * --spec 0, three cores, three reps interleaved, text identical in every
	 * arm): decode 18.63-18.67 tok/s with all four off, 22.65-23.33 with them
	 * and KSLICE=3072, 21.29-22.26 with STREAM alone; after a 164-token prompt
	 * Qwen3-1.7B decodes 11.00-11.03 against 8.23-8.28. Each =0 turns it off
	 * (DECODE_H=0 or 4 is the four-row cube). KSLICE stays 1024 (3072 made
	 * Qwen3-1.7B's prompt 1446-1462 ms against 1209-1318) and STREAM=2 stays
	 * opt-in (1.7B prompt 1488-1528 ms).
	 *
	 * CHARSIU_NPU3588_STREAM=1 (default): decode tasks stream their weights through
	 * the CBUF (rk3588_mm.stream), so one task covers up to stream_nt
	 * channels of a K slice where it covered what fits beside the input
	 * (288 at K = 1024). =2 does the same for batched calls. Each task the
	 * chip runs is one interrupt and one resubmit in rocket (rocket_job.c
	 * submits the next task from the irq thread), about 13 us of NPU idle a
	 * task on the TaishanPi 4M. CHARSIU_NPU3588_STREAM_NT caps the task
	 * width (32 to 4096, a multiple of 32; default 4096).
	 *
	 * CHARSIU_NPU3588_DECODE_H=1 (default): decode's one row is a 1 x 1 cube, not
	 * padded to four rows. The weights are read once a task either way; the
	 * output, its sync and the slice sums are a quarter.
	 *
	 * CHARSIU_NPU3588_KSLICE: the K slice the weights are packed at (1024
	 * default; a multiple of 32 up to 8192). Wider is fewer tasks and fewer
	 * int32 partials a decode call. A batched call's rows a job shrink so
	 * its input still fits (rows_a_job), which costs prefill unless the
	 * batched calls stream too (STREAM=2).
	 *
	 * CHARSIU_NPU3588_REGCACHE=1 (default): see struct r88_rc.
	 *
	 * CHARSIU_NPU3588_FLAG_WAIT=1 (default): every job also writes-lists a one-page
	 * buffer, and the wait polls that page (PREP_BO syncs the whole BO on
	 * every poll, rocket_gem.c, even one that says busy) for up to
	 * CHARSIU_NPU_SPIN_US, then takes out once.
	 */
	int stream;
	unsigned stream_nt, dec_h, kslice, mmax;
	int regcache, flagwait;
	/*
	 * CHARSIU_NPU3588_KDIAG=1: a decode call whose K is more than one slice
	 * runs as ONE streamed task a core over every slice of its pack, not one
	 * task a slice. See diag_ok.
	 */
	int kdiag;
	/*
	 * CHARSIU_NPU3588_ATTN=1: a prompt chunk's attention on the NPU in
	 * fp16 (npu3588_attn). OFF BY DEFAULT, AND MEASURED TO STAY OFF (r450,
	 * TaishanPi 4M, three reps interleaved): SLOWER on all three models
	 * (Qwen3-0.6B 164-token prompt 353-357 -> 468-472 ms; Llama-3.2-1B
	 * 519-550 -> 576-578; Qwen3-1.7B 744-757 -> 860-865), and Qwen3-0.6B's
	 * ppl on long.txt (-n 256 --batch) 40.02 -> 43.00, where Llama-3.2-1B
	 * goes 17.26 -> 17.42 and Qwen3-1.7B 20.02 -> 19.92. Of its 173 ms on
	 * the 0.6B prompt (CPU attention: ~77 ms), the k/v pack is 74 and the
	 * copy to the cores 26 -- removable with a mirror kept across chunks --
	 * but the rest (two rounds 37, softmax 20, q pack 7, unpack 9) is
	 * already the CPU's whole cost. The layer checks equal the
	 * simulator's to the digit, so the silicon computes what is asked.
	 */
	int attn;
	unsigned long attn_calls, attn_rows, attn_refused;
	double attn_ms;
	/* PROF: kv pack, kv copy to the cores, q pack, scores round, softmax, values round, unpack */
	double attn_pt[7];
	/*
	 * CHARSIU_NPU3588_HOST_POOL=1: a decode call with at least
	 * HOST_POOL_ITEMS groups of four channels (the head) sums its slices and
	 * dequantises on the worker pool, as a batched call does. Each item
	 * writes only its own outputs, so the bits do not move.
	 */
	int hostpool;
	/*
	 * CHARSIU_NPU3588_FUSE_DEQ=1 (default): a batched call's slice sums and
	 * its dequant are one pass. The sum goes straight from the four lanes
	 * into deq_span's expression and into Y, instead of to acc and back in
	 * a second pool pass; the same operations in the same order, so the
	 * same bits (npu3588_host runs both). =0 is the two-pass control.
	 * r451, TaishanPi 4M, three reps interleaved, text identical: 164-token
	 * prompt Qwen3-0.6B 356-369 -> 334-351 ms, Llama-3.2-1B 514-519 ->
	 * 497-499, Qwen3-1.7B 739-744 -> 712-713.
	 * fys is the call's Y of each member at its first row, set by the
	 * batched entry points for the round they run; NULL otherwise.
	 */
	int fuse_deq;
	/*
	 * CHARSIU_NPU3588_DATA_REUSE=1 (default): a task whose input is the
	 * one the previous task of its job on that core read (the next N tile
	 * of the same slice, or the next member when every member is one
	 * slice) sets DATA_REUSE and the CNA does not fetch it again. The
	 * simulator refuses the bit on any other task. r452, TaishanPi 4M,
	 * three reps interleaved, text and ppl hashes identical, no job
	 * failed, 10712 of 16802 tasks reusing: 164-token prompt Qwen3-0.6B
	 * 336-339 -> 321-325 ms, Llama-3.2-1B 495-497 -> 470-473, Qwen3-1.7B
	 * 713-715 -> 679-683; decode unchanged. =0 fetches every input.
	 */
	int data_reuse;
	unsigned long reuse_tasks, emitted_tasks;
	float *fys[NPU3588_GROUP_MAX];
	int fuse_now;
	/*
	 * The one row's activation scale when a DECODE call fuses (the head
	 * under HOST_POOL, see npu3588_matvec); a batched call reads d1.
	 */
	float dec_d1;
	/*
	 * CHARSIU_NPU3588_FUSE=1: weights packed into slabs in pack order, and a
	 * decode group whose members' shares lie back to back on every core (q,
	 * k, v; gate, up: llama.c packs them in that order) runs as ONE pass of
	 * tasks over all their channels. See fuse_ok.
	 */
	int fuse;
	/*
	 * CHARSIU_NPU3588_STREAM_ROWS=N (default 8 since r447, 0 off): a batched call of at
	 * most N rows streams its weights as a decode call does (STREAM=1 is
	 * enough). A speculative verify pass is 2 to 6 rows and reads every
	 * weight once, as a token does; r442's case against batched streaming
	 * was 80-row prompt chunks. The bits are the same either way (int32
	 * sums).
	 */
	unsigned stream_rows;
	/*
	 * CHARSIU_NPU3588_W4=1 (default 0): int4 tensors (CHARSIU_NPU_W4V=1)
	 * run on the int4 x int4 arm instead of staying on the CPU, the int8
	 * ones (CHARSIU_NPU_INT8_LAYERS) as before. A round carries one width;
	 * a batched job carries at most NPU3588_MMAX / 2 tokens, since each
	 * token is two int4 rows. w4_tensors counts the int4 tensors packed,
	 * w4_uncert the ones refused because a K slice could leave int16.
	 */
	int w4;
	unsigned long w4_tensors, w4_uncert, w4_split_rounds, w4_badch;
	/*
	 * The NPU devfreq min_freq as found at open, restored at close; empty
	 * when charsiu did not raise it. See clock_hold.
	 */
	char clk_path[160];
	char clk_min[32];
#ifndef CHARSIU_RK3588_SIM
	/* CHARSIU_CPU_HOLD (default on): the CPU clocks, see src/cpuhold.h */
	struct cpuhold cpuhold;
#endif
	long spin_us;
	unsigned long rc_hits, rc_miss;
	/* CHARSIU_NPU3588_FUSE: slabs given to the device by npu3588_flush and at a submit */
	unsigned long slab_fini_flush, slab_fini_submit;
#ifdef CHARSIU_RK3588_SIM
	/* CHARSIU_NPU3588_SIM_FAIL=core,job: that core's job-th job fails at its wait */
	int fail_core;
	unsigned long fail_job;
#endif
};

/*
 * The NPU clock while charsiu holds it. With Igor Paunovic's rocket DVFS
 * (devfreq, simple_ondemand) the NPU idles at 200 MHz, and a prompt follows
 * the CPU-only staging, so most of it ran at 200 MHz before the governor's
 * next poll: r447 measured 0.6B's 157-token prompt at 538-545 ms under the
 * governor and 358-368 ms with min_freq at max_freq (Llama-3.2-1B 583-593
 * -> 516-518, Qwen3-1.7B 844-852 -> 733-745; decode the same, text
 * identical). The driver keeps the cores powered while the clock is above
 * 200 MHz (it never switches a domain at a high rate), so a pin held for
 * good would keep the NPU on at idle: it is held while charsiu has the
 * device and given back at close. etc/udev/61-charsiu-npu-devfreq.rules
 * lets the render group write min_freq; without it this says so once and
 * runs under the governor. CHARSIU_NPU3588_CLOCK=0 leaves the clock alone.
 * A second charsiu that finds the pin already up does not take it, so the
 * first to close gives it back and the other runs on under the governor.
 */
#ifndef CHARSIU_RK3588_SIM
static int sysfs_read(const char *path, char *buf, size_t n)
{
	FILE *f = fopen(path, "r");
	size_t len;

	if (!f)
		return -1;
	len = fread(buf, 1, n - 1, f);
	fclose(f);
	buf[len] = 0;
	while (len && (buf[len - 1] == '\n' || buf[len - 1] == ' '))
		buf[--len] = 0;
	return len ? 0 : -1;
}

static int sysfs_write(const char *path, const char *val)
{
	FILE *f = fopen(path, "w");
	int ok;

	if (!f)
		return -errno;
	ok = fputs(val, f) >= 0;
	ok = (fclose(f) == 0) && ok;
	return ok ? 0 : -EIO;
}

static void clock_hold(struct npu3588 *r)
{
	static const char *const nodes[] = {
		"/sys/class/devfreq/fdab0000.npu",
	};
	char p[160], maxf[32], minf[32];
	int err;

	if (!charsiu_env_flag("CHARSIU_NPU3588_CLOCK", 1))
		return;
	for (unsigned i = 0; i < sizeof(nodes) / sizeof(nodes[0]); i++) {
		snprintf(p, sizeof(p), "%s/max_freq", nodes[i]);
		if (sysfs_read(p, maxf, sizeof(maxf)))
			continue;
		snprintf(p, sizeof(p), "%s/min_freq", nodes[i]);
		if (sysfs_read(p, minf, sizeof(minf)))
			continue;
		if (!strcmp(minf, maxf))
			return;         /* already pinned, by us elsewhere or by root */
		err = sysfs_write(p, maxf);
		if (err) {
			/*
			 * SAY WHAT TO DO, not where the rule lives in a source
			 * tree the user never cloned: the installer puts it in
			 * /usr/lib/udev/rules.d, and it only helps a user who is
			 * in group render.
			 */
			fprintf(stderr, "charsiu: could not raise the NPU clock (%s: %s), "
				"so a prompt runs slower (r447: 1.5x the time on Qwen3-0.6B, "
				"13-14%% on the 1B and 1.7B). The "
				"61-charsiu-npu-devfreq udev rule from charsiu-install.sh "
				"lets group render raise it; check this user is in render "
				"and run: sudo udevadm trigger --subsystem-match=devfreq\n",
				p, strerror(-err));
			return;
		}
		snprintf(r->clk_path, sizeof(r->clk_path), "%s", p);
		snprintf(r->clk_min, sizeof(r->clk_min), "%s", minf);
		if (charsiu_diag())
			fprintf(stderr, "charsiu: rk3588 NPU clock held at %s Hz while charsiu has "
				"the NPU (was %s; CHARSIU_NPU3588_CLOCK=0 leaves it alone)\n",
				maxf, minf);
		return;
	}
}

static void clock_release(struct npu3588 *r)
{
	if (!r->clk_path[0])
		return;
	sysfs_write(r->clk_path, r->clk_min);
	r->clk_path[0] = 0;
}
#endif

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* ---- the device, or the simulator ---------------------------------------- */

#ifdef CHARSIU_RK3588_SIM
/* a range of ONE core's IOVA space: another core's buffers are not in it */
static struct simbo *sim_find(struct r88_core *c, uint64_t iova, size_t len)
{
	for (unsigned i = 0; i < c->nsb; i++)
		if (iova >= c->sb[i].iova && iova + len <= c->sb[i].iova + c->sb[i].size)
			return &c->sb[i];
	return NULL;
}

struct sim_job {
	struct r88_core *c;
	const struct charsiu_joblist *job;
};

static int in_list(const uint32_t *h, unsigned n, uint32_t want)
{
	for (unsigned i = 0; i < n; i++)
		if (h[i] == want)
			return 1;
	return 0;
}

/* a range the job may touch: inside one buffer, and that buffer listed */
static void *sim_resolve(void *ctx, uint32_t iova, size_t len, int write)
{
	struct sim_job *sj = ctx;
	struct simbo *b = sim_find(sj->c, iova, len);

	if (!b)
		return NULL;
	if (write ? !in_list(sj->job->out_handles, sj->job->out_count, b->handle)
		  : !in_list(sj->job->in_handles, sj->job->in_count, b->handle) &&
		    !in_list(sj->job->out_handles, sj->job->out_count, b->handle))
		return NULL;
	return (uint8_t *)b->map + (iova - b->iova);
}
#endif

static int hw_alloc(struct npu3588 *r, struct r88_core *c, size_t size,
		    struct charsiu_bo *bo)
{
	memset(bo, 0, sizeof(*bo));
#ifdef CHARSIU_RK3588_SIM
	if (r->sim) {
		/* 64 KiB apart, so a read past one buffer is not inside the next */
		size_t span = ALIGN_UP(size, 65536) + 65536;
		struct simbo *sb;

		if (c->next_iova + span > (1ull << 32))
			return -1;
		if (c->nsb == c->capsb) {
			unsigned cap = c->capsb ? c->capsb * 2 : 64;
			struct simbo *nb = realloc(c->sb, cap * sizeof(*nb));

			if (!nb)
				return -1;
			c->sb = nb;
			c->capsb = cap;
		}
		sb = &c->sb[c->nsb];
		sb->map = calloc(1, ALIGN_UP(size, 4096));
		if (!sb->map)
			return -1;
		sb->handle = ++c->next_handle;
		sb->iova = c->next_iova;
		sb->size = size;
		c->next_iova += span;
		c->nsb++;
		bo->handle = sb->handle;
		bo->dma_address = sb->iova;
		bo->size = size;
		bo->map = sb->map;
		return 0;
	}
#endif
	(void)r;
	if (charsiu_bo_alloc(c->dev, size, bo))
		return -1;
	/* every address in the stream is 32 bits */
	if (bo->dma_address + size > (1ull << 32)) {
		charsiu_bo_free(c->dev, bo);
		memset(bo, 0, sizeof(*bo));
		return -1;
	}
	return 0;
}

static void hw_free(struct npu3588 *r, struct r88_core *c, struct charsiu_bo *bo)
{
	if (!bo->handle)
		return;
#ifdef CHARSIU_RK3588_SIM
	if (r->sim) {
		for (unsigned i = 0; i < c->nsb; i++)
			if (c->sb[i].handle == bo->handle) {
				free(c->sb[i].map);
				c->sb[i] = c->sb[--c->nsb];
				break;
			}
		memset(bo, 0, sizeof(*bo));
		return;
	}
#endif
	(void)r;
	charsiu_bo_free(c->dev, bo);
	memset(bo, 0, sizeof(*bo));
}

/* CPU ownership, and for the output the wait for the job */
static int hw_prep(struct npu3588 *r, struct r88_core *c, struct charsiu_bo *bo,
		   int64_t timeout)
{
	if (r->sim)
		return 0;
	return charsiu_bo_prep(c->dev, bo, timeout);
}

static void hw_fini(struct npu3588 *r, struct r88_core *c, struct charsiu_bo *bo)
{
	if (!r->sim)
		charsiu_bo_fini(c->dev, bo);
}

/* queue the job on core c's fd; the simulator runs it at the wait */
static int hw_submit(struct npu3588 *r, struct r88_core *c,
		     const struct charsiu_joblist *job, const char **why)
{
#ifdef CHARSIU_RK3588_SIM
	if (r->sim) {
		c->pending = job;
		return 0;
	}
#endif
	(void)r;
	*why = "the submit failed";
	return charsiu_submit_jobs(c->dev, job, 1);
}

/* the wait for core c's job, and CPU ownership of its output */
static int hw_wait(struct npu3588 *r, struct r88_core *c, const char **why)
{
#ifdef CHARSIU_RK3588_SIM
	if (r->sim) {
		const struct charsiu_joblist *job = c->pending;
		struct sim_job sj = { c, job };

		c->pending = NULL;
		if (!job) {
			*why = "a wait with no job submitted";
			return -1;
		}
		struct rk3588_sim_cbuf cb = { 0 };

		for (unsigned i = 0; i < job->task_count; i++) {
			const struct charsiu_task *t = &job->tasks[i];
			struct simbo *b = sim_find(c, t->regcmd, (size_t)t->regcmd_count * 8);

			if (!b) {
				*why = "a task's register stream is outside every buffer";
				return -1;
			}
			/* a reuse bit only on what the previous task of THIS job left */
			if (rk3588_sim_reuse((const uint64_t *)((uint8_t *)b->map +
								(t->regcmd - b->iova)),
					     t->regcmd_count, &cb, why))
				return -1;
			if (rk3588_sim_task((const uint64_t *)((uint8_t *)b->map +
							       (t->regcmd - b->iova)),
					    t->regcmd_count, sim_resolve, &sj, why))
				return -1;
		}
		/* the output is written, and the job still reports a failure */
		if (r->fail_core == (int)(c - r->core) && c->jobs + 1 == r->fail_job) {
			*why = "a failure injected by CHARSIU_NPU3588_SIM_FAIL";
			return -1;
		}
		return 0;
	}
#endif
	*why = "the wait for the output timed out";
	if (r->flagwait && c->flag.handle) {
		/*
		 * The flag page is an output of the same job, so its fence is the
		 * job's: poll it (a one-page sync a poll) for up to
		 * CHARSIU_NPU_SPIN_US, sleep on it past that, and then take out,
		 * whose fence has already signalled: one whole-out sync.
		 */
		double t0 = now_ms();
		int done = 0;

		while (r->spin_us > 0) {
			int rc = charsiu_bo_poll(c->dev, &c->flag);

			if (!rc) {
				done = 1;
				break;
			}
			if (rc != -EBUSY && rc != -EINTR)
				break;
			if ((now_ms() - t0) * 1e3 > (double)r->spin_us)
				break;
		}
		if (!done && charsiu_bo_prep(c->dev, &c->flag, WAIT_NS))
			return -1;
	}
	if (r->prof) {
		double t0 = now_ms();
		int rc = charsiu_bo_prep(c->dev, &c->out, WAIT_NS);
		unsigned b = c->out.size < (64u << 10) ? 0 : c->out.size < (1u << 20) ? 1 : 2;

		r->osync[b] += now_ms() - t0;
		r->nosync[b]++;
		return rc;
	}
	return charsiu_bo_prep(c->dev, &c->out, WAIT_NS);
}

/* ---- open, close --------------------------------------------------------- */

static int env_on(const char *name)
{
	const char *e = getenv(name);

	return e && *e && *e != '0';
}

/* the reason the whole backend stays shut, or NULL */
static const char *env_refuses(void)
{
	if ((env_on("CHARSIU_NPU_W4") || env_on("CHARSIU_NPU_W4V")) &&
	    !charsiu_env_flag("CHARSIU_NPU3588_W4", 0))
		return "int4 (CHARSIU_NPU_W4/W4V) needs CHARSIU_NPU3588_W4=1 on this "
		       "backend; CHARSIU_NPU_W4V=0 runs w8a8";
	if (!env_on("CHARSIU_NPU_QUANT"))
		return "CHARSIU_NPU_QUANT is not set, so no tensor is quantised for it";
	if (env_on("CHARSIU_NO_QACT"))
		return "CHARSIU_NO_QACT leaves the activation unquantised";
	if (charsiu_env_flag("CHARSIU_NPU_A16", 0))
		return "CHARSIU_NPU_A16 is a float activation";
	if (charsiu_env_flag("CHARSIU_NPU_W4_MIDRISE", 0))
		return "CHARSIU_NPU_W4_MIDRISE adds a half step the NPU does not";
	if (getenv("CHARSIU_CALIB"))
		return "CHARSIU_CALIB has to see every activation on the CPU";
	return NULL;
}

/* CHARSIU_NPU3588_CORES: unset or empty is 1, 1 .. NPU3588_CORES_MAX is itself */
static unsigned cores_from_env(void)
{
	const char *e = getenv("CHARSIU_NPU3588_CORES");
	char *end;
	unsigned long v;

	if (!e || !*e)
		return 1;
	v = strtoul(e, &end, 10);
	if (*end || e[0] < '0' || e[0] > '9' || v < 1 || v > NPU3588_CORES_MAX) {
		fprintf(stderr, "charsiu: CHARSIU_NPU3588_CORES=%s refused: it must be "
			"1 to %u; using 1 core\n", e, NPU3588_CORES_MAX);
		return 1;
	}
	return (unsigned)v;
}

enum { LAY_H, LAY_W, LAY_WH };

/*
 * CHARSIU_NPU3588_LAYOUT: unset, empty or "w" is LAY_W; "h" is LAY_H; "wh" is
 * LAY_WH at height 4 and "whN" at height N (1 to 64). Anything else is refused
 * on stderr and read as "w". W is the default since r442: on a TaishanPi 4M a
 * Qwen3-1.7B 164-token prompt took 1210-1244 ms against h's 1274-1494 (three
 * reps, same boot), Qwen3-0.6B tied, and every layout gave the CPU's hashes.
 */
static void layout_from_env(struct npu3588 *r)
{
	const char *e = getenv("CHARSIU_NPU3588_LAYOUT");

	r->lay = LAY_W;
	r->lay_hh = 0;
	if (!e || !*e || !strcmp(e, "w"))
		return;
	if (!strcmp(e, "h")) {
		r->lay = LAY_H;
		return;
	}
	if (!strncmp(e, "wh", 2)) {
		char *end;
		unsigned long v = e[2] ? strtoul(e + 2, &end, 10) : 4;

		if (!e[2] || (e[2] >= '0' && e[2] <= '9' && !*end && v >= 1 && v <= 64)) {
			r->lay = LAY_WH;
			r->lay_hh = (unsigned)v;
			return;
		}
	}
	fprintf(stderr, "charsiu: CHARSIU_NPU3588_LAYOUT=%s refused: it must be h, w, wh "
		"or whN (N 1 to 64); using w\n", e);
}

/*
 * An unsigned knob: unset or empty is dflt; lo .. hi and a multiple of mult is
 * itself; anything else is refused on stderr and read as dflt.
 */
static unsigned env_uint(const char *name, unsigned dflt, unsigned lo, unsigned hi,
			 unsigned mult)
{
	const char *e = getenv(name);
	char *end;
	unsigned long v;

	if (!e || !*e)
		return dflt;
	v = strtoul(e, &end, 10);
	if (*end || e[0] < '0' || e[0] > '9' || v < lo || v > hi || v % mult) {
		fprintf(stderr, "charsiu: %s=%s refused: it must be %u to %u, a multiple of %u; "
			"using %u\n", name, e, lo, hi, mult, dflt);
		return dflt;
	}
	return (unsigned)v;
}

static void lay_dims(const struct npu3588 *r, int batched, unsigned m,
		     unsigned *w, unsigned *h);

/* a fraction in [0, 1] from the environment; anything else is said and dflt */
static double env_frac(const char *name, double dflt)
{
	const char *e = getenv(name);
	char *end;
	double v;

	if (!e || !*e)
		return dflt;
	v = strtod(e, &end);
	if (*end || !(v >= 0.0 && v <= 1.0)) {
		fprintf(stderr, "charsiu: %s=%s refused: it must be a number from 0 to 1; "
			"using %g\n", name, e, dflt);
		return dflt;
	}
	return v;
}

/* the int8 dot product instruction (SDOT, FEAT_DotProd): A76 and A55, not A72/A53 */
static int cpu_has_dot(void)
{
#if defined(__aarch64__) && defined(__linux__)
	return charsiu_env_flag("CHARSIU_NPU3588_CPU_SDOT", 1)
		&& (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
	return 0;
#endif
}

/* whether a call of this kind streams its weights (CHARSIU_NPU3588_STREAM) */
static unsigned streams(const struct npu3588 *r, int batched)
{
	return (unsigned)(r->stream >= (batched ? 2 : 1));
}

/* the same for a call of m rows: a short batched call too (STREAM_ROWS) */
static unsigned streams_m(const struct npu3588 *r, int batched, unsigned m)
{
	if (batched && r->stream >= 1 && m <= r->stream_rows)
		return 1;
	return streams(r, batched);
}

/*
 * The rows of a batched job: NPU3588_MMAX, or fewer when a K slice wider than
 * 1024 leaves a 128-row input no room beside one tile (or one streamed atom),
 * the most rows, a multiple of four, whose slice still makes a task. 0 if
 * none does.
 */
static unsigned rows_a_job(const struct npu3588 *r)
{
	for (unsigned rows = NPU3588_MMAX; rows >= 4; rows -= 4) {
		unsigned w, h;
		struct rk3588_mm mm = { .k = r->kslice, .n = 32, .out_i32 = 1, .in_slack = 1,
					.stream = streams(r, 1) };

		lay_dims(r, 1, rows, &w, &h);
		mm.w = w;
		mm.h = h;
		if (rk3588_max_tile_n(&mm))
			return rows;
	}
	return 0;
}

static const char *layout_name(const struct npu3588 *r, char *buf, size_t len)
{
	if (r->lay == LAY_W)
		return "w (M on the width, h = 1)";
	if (r->lay == LAY_WH) {
		snprintf(buf, len, "wh%u (h = %u, the rest of M on the width)", r->lay_hh,
			 r->lay_hh);
		return buf;
	}
	return "h (M on the height, w = 1)";
}

struct npu3588 *npu3588_open(void)
{
	const char *why = env_refuses();
	struct npu3588 *r;

	if (why) {
		fprintf(stderr, "charsiu: rk3588 NPU not used -- %s; staying on the CPU\n", why);
		return NULL;
	}
	r = calloc(1, sizeof(*r));
	if (!r)
		return NULL;
	r->ncores = cores_from_env();
	r->prof = charsiu_env_flag("CHARSIU_NPU3588_PROF", 0);
	r->lean = charsiu_env_flag("CHARSIU_NPU3588_LEAN_SYNC", 1);
	r->sized = charsiu_env_flag("CHARSIU_NPU3588_SIZED", 1);   /* r476 */
	layout_from_env(r);
	r->stream = (int)env_uint("CHARSIU_NPU3588_STREAM", 1, 0, 2, 1);
	r->stream_nt = env_uint("CHARSIU_NPU3588_STREAM_NT", RK3588_STREAM_NMAX, 32,
				RK3588_STREAM_NMAX, 32);
	/* 0 is off: the four-row cube decode ran before r443, the same as 4 */
	r->dec_h = env_uint("CHARSIU_NPU3588_DECODE_H", 1, 0, 4, 1);
	if (r->dec_h == 0)
		r->dec_h = 4;
	if (r->dec_h != 1 && r->dec_h != 4) {
		fprintf(stderr, "charsiu: CHARSIU_NPU3588_DECODE_H=%u refused: it must be 1, or 4 "
			"(0); using 1\n", r->dec_h);
		r->dec_h = 1;
	}
	r->kslice = env_uint("CHARSIU_NPU3588_KSLICE", NPU3588_KSLICE, 32, 8192, 32);
	r->regcache = charsiu_env_flag("CHARSIU_NPU3588_REGCACHE", 1);
	r->flagwait = charsiu_env_flag("CHARSIU_NPU3588_FLAG_WAIT", 1);
	/*
	 * r447 (TSPI 4M, performance governor, NPU IRQs on cpu7, three reps
	 * interleaved in one boot, every arm the same text): the K diagonal
	 * cost Qwen3-1.7B 5.7% of its decode (12.3 -> 11.6 tok/s) and moved
	 * 0.6B by nothing; fuse moved neither; the host pool took 0.6B
	 * 26.9 -> 27.4 and 1.7B 12.3 -> 12.4 with the prompt unchanged. So the
	 * pool is on and the other two stay opt-in.
	 */
	r->kdiag = charsiu_env_flag("CHARSIU_NPU3588_KDIAG", 0);
	r->hostpool = charsiu_env_flag("CHARSIU_NPU3588_HOST_POOL", 1);
	r88_neon = charsiu_env_flag("CHARSIU_NPU3588_NEON", 1);
	r->fuse_deq = charsiu_env_flag("CHARSIU_NPU3588_FUSE_DEQ", 1);
	r->data_reuse = charsiu_env_flag("CHARSIU_NPU3588_DATA_REUSE", 1);
	r->attn = charsiu_env_flag("CHARSIU_NPU3588_ATTN", 0);
	r->fuse = charsiu_env_flag("CHARSIU_NPU3588_FUSE", 0);
	/*
	 * Batched calls of up to 8 rows (speculation's passes, a prompt's
	 * last chunk) stream like decode. r447: speculation's passes on 0.6B
	 * went 67.2 -> 73.2 tok/s (k=5, "explain") and 51.4 -> 55.2 (k=5,
	 * "copy"); exact on three models with token and --batch, and with
	 * --verify at chunk widths 2, 4 and 6. 0 turns it off.
	 */
	r->stream_rows = env_uint("CHARSIU_NPU3588_STREAM_ROWS", 8, 0, 16, 1);
	/* r462: 0.35 of the layers, none of the head (see the struct) */
	r->cpu_frac = env_frac("CHARSIU_NPU3588_CPU_FRAC", 0.35);
	r->cpu_frac_head = env_frac("CHARSIU_NPU3588_CPU_FRAC_HEAD", 0.0);
	r->hyb_dot = cpu_has_dot();
	{
		const char *e = getenv("CHARSIU_NPU_SPIN_US");

		r->spin_us = e ? atol(e) : 200;
	}
	r->mmax = rows_a_job(r);
	if (!r->mmax) {
		fprintf(stderr, "charsiu: CHARSIU_NPU3588_KSLICE=%u leaves no batched job a row; "
			"using %u\n", r->kslice, NPU3588_KSLICE);
		r->kslice = NPU3588_KSLICE;
		r->mmax = rows_a_job(r);
	}
	/*
	 * CHARSIU_NPU3588_W4: a token of an int4 round is two int4 rows, and the
	 * board has run 128 of them a job (r479, 64 tokens), so a batched job is
	 * half the rows -- for every round, so a prompt chunk is one size
	 * whichever widths its tensors have. The int8 rounds' bits do not
	 * depend on the chunk.
	 */
	r->w4 = charsiu_env_flag("CHARSIU_NPU3588_W4", 0);
	/*
	 * THE CPU SHARE UNDER W4 IS 0.25, NOT 0.35: an int4 round reads half the
	 * bytes, so the NPU's side of a decode call finishes sooner and the CPU
	 * should take less of it. r491, TaishanPi 4M, Qwen3-0.6B W4 (the default
	 * mix): 46.8-46.9 tok/s at 0.25 against 44.7-45.0 at 0.35, same text and
	 * the same ppl fnv64; 0.45 loses 2%. 1.7B at 0.25 not yet measured. A
	 * CHARSIU_NPU3588_CPU_FRAC the caller set wins.
	 */
	if (r->w4 && !getenv("CHARSIU_NPU3588_CPU_FRAC"))
		r->cpu_frac = 0.25;
	if (r->w4)
		r->mmax = r->mmax / 2 / 2 * 2;
#ifdef CHARSIU_RK3588_SIM
	r->sim = 1;
	r->fail_core = -1;
	{
		const char *f = getenv("CHARSIU_NPU3588_SIM_FAIL");
		int fc;
		unsigned long fj;

		if (f && sscanf(f, "%d,%lu", &fc, &fj) == 2) {
			r->fail_core = fc;
			r->fail_job = fj;
		}
	}
	/* every core's IOVA space starts where the others' do, as rocket's do */
	for (unsigned i = 0; i < r->ncores; i++)
		r->core[i].next_iova = 0x00100000;
	fprintf(stderr, "charsiu: rk3588 NPU SIMULATED on the host (a CHARSIU_RK3588_SIM "
		"build): w8a8, int32 out, K sliced at %u on the host, %u core%s "
		"(CHARSIU_NPU3588_CORES), one job a core a call, each core packing only "
		"its own output channels (weights take one copy in all, not one a core); "
		"int4 and the fp16 attention mirror stay on the CPU\n",
		r->kslice, r->ncores, r->ncores == 1 ? "" : "s");
#else
	for (unsigned i = 0; i < r->ncores; i++) {
		r->core[i].dev = charsiu_open_rk3588(NULL);
		if (!r->core[i].dev) {
			fprintf(stderr, "charsiu: rk3588 NPU could not be opened (fd %u of %u); "
				"staying on the CPU\n", i + 1, r->ncores);
			npu3588_close(r);
			return NULL;
		}
	}
	/*
	 * ONE LINE IN A CONVERSATION. That the NPU is on, and on how many
	 * cores, is what a person at the prompt is owed; the geometry and the
	 * knobs below are a board log's.
	 */
	if (charsiu_diag())
		fprintf(stderr, "charsiu: rk3588 NPU open: w8a8, int32 out, K sliced at %u "
			"on the host, %u core%s (CHARSIU_NPU3588_CORES), one fd and one job a "
			"core a call, each core packing only its own output channels (weights "
			"take one copy in all, not one a core); int4 and the fp16 attention "
			"mirror stay on the CPU\n",
			r->kslice, r->ncores, r->ncores == 1 ? "" : "s");
	else
		fprintf(stderr, "charsiu: NPU on, %u core%s\n",
			r->ncores, r->ncores == 1 ? "" : "s");
	clock_hold(r);
	if (charsiu_env_flag("CHARSIU_CPU_HOLD", 1))
		cpuhold_take(&r->cpuhold, 1 + charsiu_diag());
#endif
	if (!charsiu_diag())
		return r;
	if (r->lay != LAY_H || r->lean) {
		char lb[64];

		fprintf(stderr, "charsiu: rk3588 NPU batched layout %s (CHARSIU_NPU3588_LAYOUT), "
			"lean sync %s (CHARSIU_NPU3588_LEAN_SYNC); decode stays w = 1\n",
			layout_name(r, lb, sizeof(lb)), r->lean ? "on" : "off");
	}
	fprintf(stderr, "charsiu: rk3588 NPU decode knobs: stream %s (task width up to %u), "
		"decode h = %u, K slice %u (batched rows a job %u), register cache %s, "
		"flag wait %s, K diagonal %s, host pool %s, fuse %s, batched calls of up to %u "
		"rows stream\n",
		r->stream == 2 ? "decode and batched" : r->stream ? "decode" : "off",
		r->stream_nt, r->dec_h, r->kslice, r->mmax, r->regcache ? "on" : "off",
		r->flagwait ? "on" : "off", r->kdiag ? "on" : "off", r->hostpool ? "on" : "off",
		r->fuse ? "on" : "off", r->stream ? r->stream_rows : 0);
	if (r->w4)
		fprintf(stderr, "charsiu: rk3588 NPU int4 arm on (CHARSIU_NPU3588_W4): int4 "
			"tensors as int4 x int4 with the int8 activation split into two "
			"nibble rows, int16 out, one K slice of %u a scale group; a slice "
			"whose partial sums could leave int16 keeps its tensor on the CPU; "
			"%u tokens a batched job\n", r->kslice, r->mmax);
	return r;
}

/*
 * A server sits at accept() between requests: the CPU and NPU clock holds
 * are for a request, not for the process (charsiu_npu_idle on the RK3576).
 */
void npu3588_idle(struct npu3588 *r, int idle)
{
	if (!r)
		return;
	(void)idle;
#ifndef CHARSIU_RK3588_SIM
	if (idle) {
		clock_release(r);
		cpuhold_give(&r->cpuhold);
	} else {
		clock_hold(r);
		if (charsiu_env_flag("CHARSIU_CPU_HOLD", 1))
			cpuhold_take(&r->cpuhold, 0);
	}
#endif
}

void npu3588_close(struct npu3588 *r)
{
	if (!r)
		return;
#ifndef CHARSIU_RK3588_SIM
	clock_release(r);
	cpuhold_give(&r->cpuhold);
#endif
	for (unsigned i = 0; i < r->ne; i++) {
		for (unsigned c = 0; c < r->ncores; c++)
			if (!r->e[i].sub[c])
				hw_free(r, &r->core[c], &r->e[i].w[c]);
		free(r->e[i].wsum4);
		free(r->e[i].sc4);
		free(r->e[i].bad);
		free(r->e[i].isbad);
	}
	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *k = &r->core[c];

		hw_free(r, k, &k->in);
		hw_free(r, k, &k->out);
		hw_free(r, k, &k->reg);
		for (unsigned p = 0; p < 2; p++) {
			hw_free(r, k, &k->ain[p]);
			hw_free(r, k, &k->aw[p]);
			hw_free(r, k, &k->aout[p]);
			hw_free(r, k, &k->areg[p]);
		}
		for (unsigned a = 0; a < SZ_CLASSES; a++) {
			hw_free(r, k, &k->bin[a]);
			hw_free(r, k, &k->bout[a]);
		}
		for (unsigned a = 0; a < SCR_ALT; a++) {
			hw_free(r, k, &k->alt[a].in);
			hw_free(r, k, &k->alt[a].out);
			hw_free(r, k, &k->alt[a].reg);
		}
		free(k->tasks);
		for (unsigned i = 0; i < k->nrc; i++)
			free(k->rc[i].tasks);
		free(k->rc);
		for (unsigned i = 0; i < k->narena; i++)
			hw_free(r, k, &k->arena[i]);
		for (unsigned i = 0; i < k->nslab; i++)
			hw_free(r, k, &k->slab[i].bo);
		hw_free(r, k, &k->flag);
#ifdef CHARSIU_RK3588_SIM
		for (unsigned i = 0; i < k->nsb; i++)
			free(k->sb[i].map);
		free(k->sb);
#endif
		if (k->dev)
			charsiu_close(k->dev);
	}
	free(r->e);
	free(r->q1);
	free(r->pend);
	free(r->d1);
	free(r->acc);
	free(r);
}

void npu3588_report(const struct npu3588 *r)
{
	char line[256];
	size_t at = 0;

	/* commentary, like the rk3576 report: see charsiu_diag() */
	if (!r || !charsiu_diag())
		return;
	fprintf(stderr, "charsiu: rk3588 NPU%s: %lu calls, %lu rows, %lu tasks, "
		"%lu tensors packed, %lu refused to the CPU, %.1f ms on the device%s\n",
		r->sim ? " (simulated)" : "", r->calls, r->rows, r->ntasks,
		r->packed, r->refused, r->dev_ms, r->dead ? ", OFF after a failure" : "");
	/*
	 * Tensor-calls against rounds: a round is one job a core, one submit
	 * and one wait a core, and q/k/v and gate/up share one when grouped.
	 */
	fprintf(stderr, "charsiu: rk3588 NPU rounds: %lu tensor-calls in %lu rounds "
		"(%lu of them grouped, %lu tensors in those)", r->calls, r->rounds,
		r->grouped, r->gcalls);
	if (r->tokens)
		fprintf(stderr, "; per token over %lu tokens: %.1f tensor-calls, %.1f rounds",
			r->tokens, (double)r->calls / r->tokens, (double)r->rounds / r->tokens);
	fprintf(stderr, "\n");
	fprintf(stderr, "charsiu: rk3588 NPU packing: %lu tensors in %.0f ms, %lu of them "
		"at load (%.0f ms), %lu on first use (%.0f ms)\n", r->packed, r->pack_ms,
		r->packed_open, r->pack_open_ms, r->packed - r->packed_open,
		r->pack_ms > r->pack_open_ms ? r->pack_ms - r->pack_open_ms : 0.0);
	/*
	 * THE PROMPT PIPELINE (CHARSIU_PREFILL_PIPE): its rounds, the host time
	 * in their begins and ends (quantise, pack, submit; wait, sums, dequant),
	 * and of that the wait alone -- the device time the CPU work placed
	 * between a begin and its end did not cover. dev_ms counts these rounds
	 * from submit to the end of the wait, so it includes the covered part.
	 */
	if (r->async_jobs || r->pend_refused)
		fprintf(stderr, "charsiu: rk3588 NPU prompt pipeline: %lu rounds, %.1f ms in "
			"their begins and ends, %.1f ms of it waiting on the device; %lu calls "
			"refused while one was in flight\n", r->async_jobs, r->async_ms,
			r->async_wait_ms, r->pend_refused);
	if (r->w4)
		fprintf(stderr, "charsiu: rk3588 NPU int4 arm (CHARSIU_NPU3588_W4): %lu int4 "
			"tensors packed, %lu left on the CPU (int16 not certified), %lu channels "
			"of packed ones on the CPU (int16 not certified), %lu extra rounds for "
			"groups of two widths\n", r->w4_tensors, r->w4_uncert, r->w4_badch,
			r->w4_split_rounds);
	if (r->data_reuse)
		fprintf(stderr, "charsiu: rk3588 NPU DATA_REUSE on %lu of %lu tasks emitted\n",
			r->reuse_tasks, r->emitted_tasks);
	if (r->attn)
		fprintf(stderr, "charsiu: rk3588 NPU fp16 attention: %lu layer calls, %lu rows, "
			"%.1f ms, %lu refused to the CPU; ms kv pack %.1f, kv copy %.1f, q pack %.1f, "
			"scores %.1f, softmax %.1f, values %.1f, unpack %.1f\n", r->attn_calls,
			r->attn_rows, r->attn_ms, r->attn_refused, r->attn_pt[0], r->attn_pt[1],
			r->attn_pt[2], r->attn_pt[3], r->attn_pt[4], r->attn_pt[5], r->attn_pt[6]);
	if (r->prof && r->calls)
		fprintf(stderr, "charsiu: rk3588 NPU per call, us: prep %.1f, input+streams %.1f, "
			"fini %.1f, submit %.1f, wait %.1f, sums+fini %.1f (%lu calls)\n",
			r->pt[0] * 1e3 / r->calls, r->pt[1] * 1e3 / r->calls,
			r->pt[2] * 1e3 / r->calls, r->pt[3] * 1e3 / r->calls,
			r->pt[4] * 1e3 / r->calls, r->pt[5] * 1e3 / r->calls, r->calls);
	if (r->cpu_frac > 0.0 || r->cpu_frac_head > 0.0)
		fprintf(stderr, "charsiu: rk3588 CPU share of decode calls (CHARSIU_NPU3588_CPU_FRAC "
			"%g, head %g, %s): %lu calls, %lu rows, %.1f ms, %.1f us a call\n",
			r->cpu_frac, r->cpu_frac_head, r->hyb_dot ? "SDOT" : "no SDOT",
			r->cpu_calls, r->cpu_rows_done, r->cpu_ms,
			r->cpu_calls ? r->cpu_ms * 1e3 / r->cpu_calls : 0.0);
	if (r->prof)
		for (unsigned b = 0; b < 3; b++)
			if (r->nosync[b])
				fprintf(stderr, "charsiu: rk3588 NPU out prep at the end of a wait, "
					"out %s: %lu, %.1f us each, %.1f ms in all\n",
					b == 0 ? "< 64 KiB" : b == 1 ? "< 1 MiB" : ">= 1 MiB",
					r->nosync[b], r->osync[b] * 1e3 / r->nosync[b], r->osync[b]);
	if (r->prof)
		fprintf(stderr, "charsiu: rk3588 NPU sync bytes (whole BOs, all cores): out prep "
			"%.1f MiB, in fini %.1f MiB; sized batched scratch %s "
			"(CHARSIU_NPU3588_SIZED)\n", r->syncb[0] / 1048576.0,
			r->syncb[1] / 1048576.0, r->sized ? "on" : "off");
	if (r->prof) {
		/* the wait by tensor shape (n x k), summed over tensors of that shape */
		struct { unsigned n, k; double w; unsigned long c, t; } sh[32];
		unsigned ns = 0;

		for (unsigned i = 0; i < r->ne; i++) {
			const struct r88_ent *e = &r->e[i];
			unsigned j;

			if (!e->pcalls)
				continue;
			for (j = 0; j < ns; j++)
				if (sh[j].n == e->n && sh[j].k == e->k)
					break;
			if (j == ns) {
				if (ns == 32)
					continue;
				sh[ns].n = e->n;
				sh[ns].k = e->k;
				sh[ns].w = 0;
				sh[ns].c = sh[ns].t = 0;
				ns++;
			}
			sh[j].w += e->pwait;
			sh[j].c += e->pcalls;
			sh[j].t += e->ptasks;
		}
		for (unsigned j = 0; j < ns; j++)
			fprintf(stderr, "charsiu: rk3588 NPU wait by shape: n %u k %u: %lu calls, "
				"%.1f tasks a call, %.1f us a call\n", sh[j].n, sh[j].k, sh[j].c,
				(double)sh[j].t / sh[j].c, sh[j].w * 1e3 / sh[j].c);
	}
	if (r->regcache)
		fprintf(stderr, "charsiu: rk3588 NPU register cache: %lu rounds from the cache, "
			"%lu emitted\n", r->rc_hits, r->rc_miss);
	if (r->fuse) {
		/* what the slabs hold against what they took: the cost of FUSE */
		size_t got = 0, used = 0;
		unsigned n = 0;

		for (unsigned c = 0; c < r->ncores; c++)
			for (unsigned i = 0; i < r->core[c].nslab; i++, n++) {
				got += r->core[c].slab[i].bo.size;
				used += r->core[c].slab[i].used;
			}
		fprintf(stderr, "charsiu: rk3588 NPU weight slabs (CHARSIU_NPU3588_FUSE): %u of %u MiB "
			"(%.1f MiB), %.1f MiB packed in them; given to the device %lu times "
			"at the end of staging, %lu at a submit\n", n, SLAB_BYTES >> 20,
			(double)got / 1048576.0, (double)used / 1048576.0,
			r->slab_fini_flush, r->slab_fini_submit);
	}
	if (r->prof) {
		char lb[64];

		fprintf(stderr, "charsiu: rk3588 NPU batched layout %s, lean sync %s; stream %d "
			"(width %u), decode h %u, K slice %u, register cache %d, flag wait %d\n",
			layout_name(r, lb, sizeof(lb)), r->lean ? "on" : "off", r->stream,
			r->stream_nt, r->dec_h, r->kslice, r->regcache, r->flagwait);
		for (unsigned c = 0; c < r->ncores; c++) {
			const struct r88_core *k = &r->core[c];

			fprintf(stderr, "charsiu: rk3588 NPU core %u scratch KiB (in/out/reg): "
				"decode %zu/%zu/%zu, big %zu/%zu/%zu, batched %zu/%zu/%zu\n", c,
				k->in.size >> 10, k->out.size >> 10, k->reg.size >> 10,
				k->alt[SCR_BIG].in.size >> 10, k->alt[SCR_BIG].out.size >> 10,
				k->alt[SCR_BIG].reg.size >> 10, k->alt[SCR_BATCH].in.size >> 10,
				k->alt[SCR_BATCH].out.size >> 10, k->alt[SCR_BATCH].reg.size >> 10);
		}
	}
	line[0] = 0;
	for (unsigned c = 0; c < r->ncores && at < sizeof(line); c++) {
		int n = snprintf(line + at, sizeof(line) - at, "%score %u %lu jobs %lu tasks",
				 c ? ", " : "", c, r->core[c].jobs, r->core[c].tasks_run);

		if (n < 0)
			break;
		at += (size_t)n;
	}
	fprintf(stderr, "charsiu: rk3588 NPU per core (%u of %u): %s\n",
		r->ncores, NPU3588_CORES_MAX, line);
}

int npu3588_core_stats(const struct npu3588 *r, unsigned core,
		       unsigned long *jobs, unsigned long *tasks)
{
	if (!r || core >= r->ncores)
		return -1;
	if (jobs)
		*jobs = r->core[core].jobs;
	if (tasks)
		*tasks = r->core[core].tasks_run;
	return 0;
}

/* ---- the weights --------------------------------------------------------- */

const char *npu3588_refuses(const struct npu_tensor *t)
{
	if (!t || !t->q || !t->scale || !t->n || !t->k)
		return "an empty tensor";
	/*
	 * int4 codes only under CHARSIU_NPU3588_W4, and only with the plain
	 * arithmetic npu_matvec gives them: no rotation (its activation is
	 * rotated per call on the CPU, desk only) and no output step. Whether
	 * the scale groups are the K slices is ent_pack's question, since the
	 * slice is the backend's.
	 */
	if (t->packed) {
		if (!charsiu_env_flag("CHARSIU_NPU3588_W4", 0))
			return "int4 codes (CHARSIU_NPU3588_W4=1 takes them)";
		if (t->rot)
			return "a rotated K (CHARSIU_NPU_ROT)";
		if (npu_out8_mode() > 0)
			return "an int4 tensor under CHARSIU_NPU_OUT8";
	}
	if (t->kscale)
		return "a k factor (AWQ)";
	if (!t->packed && t->kgroup && t->kgroup != t->k)
		return "more than one scale a row";
	if (t->n > 0x7fffffffu || t->k > 0xffffu)
		return "a shape the stream cannot express";
	{
		/*
		 * CHARSIU_NPU3588_MAXN: a tensor wider than this stays on the
		 * CPU (unset: none). 4096 keeps the output projection there.
		 */
		const char *mx = getenv("CHARSIU_NPU3588_MAXN");

		if (mx && *mx && t->n > strtoul(mx, NULL, 0))
			return "wider than CHARSIU_NPU3588_MAXN";
	}
	return NULL;
}

static unsigned slice_k0(const struct r88_ent *e, unsigned s) { return s * e->kslice; }

static unsigned slice_kw(const struct r88_ent *e, unsigned s)
{
	unsigned k0 = slice_k0(e, s);

	return e->k - k0 < e->kslice ? e->k - k0 : e->kslice;
}

static unsigned slice_kp(const struct r88_ent *e, unsigned s)
{
	return ALIGN_UP(slice_kw(e, s), e->w4 ? RK3588_W4_KALIGN : RK3588_I32_KALIGN);
}

/* the bytes n channels of slice s take in a pack: a byte a code, or half */
static size_t slice_wbytes(const struct r88_ent *e, unsigned n, unsigned s)
{
	return e->w4 ? (size_t)n * slice_kp(e, s) / 2 : (size_t)n * slice_kp(e, s);
}

/* the channel group the shares, the tiles and the CPU share are cut in */
static unsigned ent_cgroup(const struct r88_ent *e)
{
	return e->w4 ? RK3588_W4_NALIGN : 32;
}

/* where slice s starts in core c's weight buffer, which holds cn[c] channels */
static size_t slice_woff(const struct r88_ent *e, unsigned c, unsigned s)
{
	size_t off = 0;

	for (unsigned i = 0; i < s; i++)
		off += slice_wbytes(e, e->cn[c], i);
	return off;
}

/* a tensor this wide takes CHARSIU_NPU3588_CPU_FRAC_HEAD: the output head */
#define CPU_HEAD_N 32768u

/*
 * Each core's decode share against the CPU's (CHARSIU_NPU3588_CPU_FRAC): the
 * core keeps the first dn[c] channels of its share, the CPU takes the rest,
 * in whole groups of 32 so the core's tiles still start where the pack put
 * them (a group of 32 channels is 32 * kp contiguous bytes, see ent_pack).
 * Channels past n are padding and nobody computes them.
 */
static void ent_split_cpu(const struct npu3588 *r, struct r88_ent *e)
{
	double f = e->n > CPU_HEAD_N ? r->cpu_frac_head : r->cpu_frac;
	unsigned cg = ent_cgroup(e);

	for (unsigned c = 0; c < r->ncores; c++) {
		unsigned g = e->cn[c] / cg, gc = (unsigned)(g * f + 0.5);

		if (gc > g)
			gc = g;
		e->dn[c] = (g - gc) * cg;
	}
}

/* the cores' shares of np, in groups of 32 (int4: 64), as even as the groups allow */
static void ent_split(const struct npu3588 *r, struct r88_ent *e)
{
	unsigned cg = ent_cgroup(e), g = e->np / cg;

	for (unsigned c = 0; c < r->ncores; c++) {
		unsigned a = g * c / r->ncores, b = g * (c + 1) / r->ncores;

		e->c0[c] = a * cg;
		e->cn[c] = (b - a) * cg;
	}
	ent_split_cpu(r, e);
}

/*
 * ---- THE INT4 ARM (CHARSIU_NPU3588_W4) ------------------------------------
 *
 * WHAT IT COMPUTES. npu_matvec's int4 answer is, per output channel n,
 * y = (float)((sum over groups g of (double)dot_g * scale[n * ngrp + g]) * d1),
 * dot_g the int32 sum of codes times q1 over group g's columns. The chip has
 * int4 x int4 and no int4 x int8 (RK3588 TRM precision code 6), so q1 goes in
 * as two int4 rows a token: hi = floor(a / 16) and lo = (a mod 16) - 8, both
 * in [-8, 7], with a = 16 hi + lo + 8 exactly for every int8 a. Then
 *   dot_g = 16 * sum w hi + sum w lo + 8 * sum w,
 * an identity in int32, so with the K slice equal to the scale group the
 * host takes the chip's two partials a slice, adds 8 wsum4[s][n], and runs
 * npu_matvec's expression in npu_matvec's order: the same bits, which is the
 * oracle (tests/npu3588_w4_host.c, charsiu_ppl_r88sim's fnv64).
 *
 * WHAT THE BOARD SAID (r479, TaishanPi 4M): nibble order hh (the even value
 * in the high nibble, input and weights), int16 out exact, int32 out NOT
 * exact. So the output is int16 and each (channel, slice) kernel must be
 * certified by rk3588_w4_bound_ok before a tensor is packed; one that is not
 * keeps the whole tensor on the CPU, where npu_matvec computes the same
 * answer (Qwen3-0.6B: every kernel certifies at 1024, desk scan).
 *
 * THE CUBE is the one the probe ran: the 2m rows on the width, padded to 4,
 * h = 1, whatever CHARSIU_NPU3588_LAYOUT and DECODE_H say for int8.
 */
static inline int w4_code(const int8_t *row, unsigned i)
{
	unsigned v = (uint8_t)row[i >> 1];

	v = (i & 1) ? v >> 4 : v & 15u;
	return v >= 8 ? (int)v - 16 : (int)v;
}

/* the bytes of a packed int4 row (charsiu_llm.h: (k + 1) / 2) */
static size_t w4_stride(const struct r88_ent *e)
{
	return ((size_t)e->k + 1) / 2;
}

/*
 * One group of 64 kernels of slice s: (K / 32, 64, 16 bytes), kernel o's 32
 * codes of K group c1 in atom c1 * 64 + o, value 2i in the high nibble of
 * byte i (hh). charsiu's packed row has value 2i in the LOW nibble of byte
 * i, so a whole atom of real columns is its 16 source bytes with the nibbles
 * swapped. Rows past n and columns past kw are zero codes.
 */
static void w4_pack_group(const int8_t *q, size_t stride, unsigned nrows, unsigned k0,
			  unsigned kw, unsigned kp, const unsigned char *isbad, uint8_t *dst)
{
	unsigned kg = kp / 32;

	for (unsigned o = 0; o < 64; o++) {
		const uint8_t *row = o < nrows && !(isbad && isbad[o])
			? (const uint8_t *)q + (size_t)o * stride : NULL;

		for (unsigned c1 = 0; c1 < kg; c1++) {
			uint8_t *atom = dst + ((size_t)c1 * 64 + o) * 16;
			unsigned col = c1 * 32;

			if (!row || col >= kw) {
				memset(atom, 0, 16);
				continue;
			}
			if (col + 32 <= kw && !((k0 + col) & 1)) {
				const uint8_t *b = row + (k0 + col) / 2;

				for (unsigned i = 0; i < 16; i++)
					atom[i] = (uint8_t)((b[i] << 4) | (b[i] >> 4));
				continue;
			}
			for (unsigned i = 0; i < 16; i++) {
				unsigned j = col + 2 * i;
				int a = j < kw ? w4_code((const int8_t *)row, k0 + j) : 0;
				int b = j + 1 < kw ? w4_code((const int8_t *)row, k0 + j + 1) : 0;

				atom[i] = (uint8_t)((((unsigned)a & 15u) << 4) | ((unsigned)b & 15u));
			}
		}
	}
}

/* the same bytes through rk3588_w4_pack_weights, the packer the probe ran (PACK_REF) */
static void w4_pack_group_ref(const int8_t *q, size_t stride, unsigned nrows,
			      unsigned k0, unsigned kw, unsigned kp, const unsigned char *isbad,
			      uint8_t *dst)
{
	struct rk3588_mm mm = { .w = 1, .h = 1, .k = kp, .n = 64, .out_i32 = 1, .w4 = 1 };
	int8_t *B = calloc((size_t)64 * kp, 1);

	if (!B)
		abort();
	for (unsigned o = 0; o < nrows; o++)
		for (unsigned i = 0; i < kw && !(isbad && isbad[o]); i++)
			B[(size_t)o * kp + i] = (int8_t)w4_code(q + (size_t)o * stride, k0 + i);
	rk3588_w4_pack_weights(&mm, B, kp, dst);
	free(B);
}

/*
 * Per channel, per slice: the code sum (wsum4) and the int16 certificate.
 * One item a channel; bad counts the kernels that fail.
 */
struct w4sum_ctx {
	const struct r88_ent *e;
	int32_t *wsum4;
	unsigned char *isbad;    /* n */
	unsigned long bad;
};

static void w4sum_items(void *v, uint64_t i0, uint64_t n)
{
	struct w4sum_ctx *x = v;
	const struct r88_ent *e = x->e;
	size_t stride = w4_stride(e);
	int8_t codes[8192];
	unsigned long bad = 0;

	for (uint64_t o = i0; o < i0 + n; o++) {
		const int8_t *row = e->t->q + (size_t)o * stride;

		for (unsigned s = 0; s < e->ks; s++) {
			unsigned k0 = slice_k0(e, s), kw = slice_kw(e, s);
			int32_t sum = 0;

			for (unsigned i = 0; i < kw; i++) {
				codes[i] = (int8_t)w4_code(row, k0 + i);
				sum += codes[i];
			}
			x->wsum4[(size_t)s * e->np + o] = sum;
			if (!rk3588_w4_bound_ok(codes, kw)) {
				bad++;
				x->isbad[o] = 1;
			}
		}
	}
	/* items run on the pool and share this count */
	__atomic_add_fetch(&x->bad, bad, __ATOMIC_RELAXED);
}

/* the items of one tensor's pack: (core, slice, group of 32), all cores */
struct wpack_ctx {
	const struct r88_ent *e;
	const int8_t *q;
	unsigned ncores;
	uint64_t first[NPU3588_CORES_MAX + 1];   /* item index where core c starts */
	int ref;                                 /* CHARSIU_NPU3588_PACK_REF */
};

static void wpack_items(void *v, uint64_t i0, uint64_t n)
{
	const struct wpack_ctx *p = v;
	const struct r88_ent *e = p->e;
	uint8_t *B = NULL;

	for (uint64_t it = i0; it < i0 + n; it++) {
		unsigned c = 0, gpc, s, g, row0, nrows, k0, kw, kp;
		uint8_t *dst;

		while (it >= p->first[c + 1])
			c++;
		gpc = e->cn[c] / ent_cgroup(e);
		s = (unsigned)((it - p->first[c]) / gpc);
		g = (unsigned)((it - p->first[c]) % gpc) * ent_cgroup(e);
		k0 = slice_k0(e, s);
		kw = slice_kw(e, s);
		kp = slice_kp(e, s);
		row0 = e->c0[c] + g;
		dst = (uint8_t *)e->w[c].map + slice_woff(e, c, s) + slice_wbytes(e, g, s);
		if (e->w4) {
			size_t st = w4_stride(e);
			const int8_t *q = p->q + (size_t)row0 * st;

			nrows = row0 >= e->n ? 0 : e->n - row0 < 64 ? e->n - row0 : 64;
			const unsigned char *ib = e->isbad ? e->isbad + row0 : NULL;

			if (p->ref)
				w4_pack_group_ref(q, st, nrows, k0, kw, kp, ib, dst);
			else
				w4_pack_group(q, st, nrows, k0, kw, kp, ib, dst);
			continue;
		}
		nrows = row0 >= e->n ? 0 : e->n - row0 < 32 ? e->n - row0 : 32;
		if (!p->ref) {
			rk3588_pack_group(nrows ? p->q + (size_t)row0 * e->k : NULL,
					  e->k, nrows, k0, kw, kp, dst);
			continue;
		}
		/* the control: the reference packer, a group at a time, as before */
		{
			struct rk3588_mm mm = { .w = 1, .h = 4, .k = kp, .n = 32, .out_i32 = 1 };

			if (!B && !(B = malloc((size_t)32 * e->kslice)))
				abort();
			for (unsigned o = 0; o < 32; o++) {
				uint8_t *b = B + (size_t)o * kp;

				if (o < nrows) {
					const int8_t *q = p->q + (size_t)(row0 + o) * e->k + k0;

					for (unsigned i = 0; i < kw; i++)
						b[i] = (uint8_t)(q[i] + 0x80);
					memset(b + kw, 0x80, kp - kw);
				} else {
					memset(b, 0x80, kp);
				}
			}
			rk3588_pack_weights(&mm, B, dst);
		}
	}
	free(B);
}

/*
 * Pack once, a core's share on that core's fd. Slice s holds columns
 * k0 .. k0 + kw of the core's rows, zero padded to kp and N padded to np with
 * zero rows, in rocket-userspace's tile layout. A group of 32 output channels
 * is 32 * kp contiguous bytes there, so a tile of any multiple of 32 channels
 * at local channel n0 is the range starting n0 * kp: which tile width a call
 * picks does not move a byte. rk3588_pack_group writes a group; the groups of
 * every core and slice fan out over the host pool, each to its own bytes.
 * CHARSIU_NPU3588_PACK_REF=1 is the control: rk3588_pack_weights, the packer
 * the layout test holds to rocket-userspace's positions, over a memset buffer.
 */
static int ent_pack(struct npu3588 *r, struct r88_ent *e, const char **why)
{
	const struct npu_tensor *t = e->t;
	struct wpack_ctx wp;
	static int ref = -1;

	if (ref < 0)
		ref = charsiu_env_flag("CHARSIU_NPU3588_PACK_REF", 0);
	*why = "its weights would not fit a buffer";
	e->w4 = t->packed ? 1u : 0u;
	e->n = (unsigned)t->n;
	e->k = (unsigned)t->k;
	e->np = ALIGN_UP(e->n, ent_cgroup(e));
	e->kslice = r->kslice;
	e->ks = (e->k + e->kslice - 1) / e->kslice;
	if (e->w4) {
		/*
		 * A slice must be exactly one scale group: the host applies a
		 * group's step to a slice's partial sum. One group a row is
		 * fine when the row is one slice.
		 */
		uint64_t kg = t->kgroup ? t->kgroup : t->k;
		struct w4sum_ctx wc;

		if (!(kg == e->kslice || (kg >= e->k && e->k <= e->kslice)) || e->ks > 64) {
			*why = "an int4 scale group that is not the K slice "
			       "(CHARSIU_NPU_W4_GROUP must equal CHARSIU_NPU3588_KSLICE)";
			return -1;
		}
		e->wsum4 = calloc((size_t)e->np * e->ks, sizeof(*e->wsum4));
		if (!e->wsum4)
			return -1;
		memset(&wc, 0, sizeof(wc));
		wc.e = e;
		wc.wsum4 = e->wsum4;
		wc.isbad = e->isbad = calloc(e->n, 1);
		if (!wc.isbad) {
			free(e->wsum4);
			e->wsum4 = NULL;
			return -1;
		}
		charsiu_parallel_for(w4sum_items, &wc, e->n);
		for (unsigned o = 0; o < e->n; o++)
			e->nbad += e->isbad[o];
		/*
		 * A few uncertified channels (Qwen3-1.7B blk.2.ffn_up: 1 of 6144)
		 * go to the CPU one by one; a tensor with more than one in 64
		 * goes there whole.
		 */
		if (e->nbad > e->n / 64) {
			fprintf(stderr, "charsiu: %s stays on the CPU on the rk3588: %u of %u "
				"channels have an int4 K slice (of %u) that could take an int16 "
				"partial sum out of range, and int32 out is not exact (r479)\n",
				t->name, e->nbad, e->n, e->kslice);
			r->w4_uncert++;
			free(e->wsum4);
			e->wsum4 = NULL;
			free(e->isbad);
			e->isbad = NULL;
			e->nbad = 0;
			*why = "an int4 tensor with too many uncertified channels";
			return -1;
		}
		if (e->nbad) {
			unsigned j = 0;

			e->bad = malloc(e->nbad * sizeof(*e->bad));
			if (!e->bad) {
				free(e->wsum4);
				e->wsum4 = NULL;
				free(e->isbad);
				e->isbad = NULL;
				e->nbad = 0;
				return -1;
			}
			for (unsigned o = 0; o < e->n; o++)
				if (e->isbad[o])
					e->bad[j++] = o;
			r->w4_badch += e->nbad;
			fprintf(stderr, "charsiu: %s: %u of %u channels have an int4 K slice "
				"that could leave int16; the NPU gets zero codes there and the CPU "
				"computes those channels (r479: int32 out is not exact)\n",
				t->name, e->nbad, e->n);
		} else {
			free(e->isbad);
			e->isbad = NULL;
		}
		e->sc4 = calloc((size_t)e->np * e->ks, sizeof(*e->sc4));
		if (!e->sc4) {
			free(e->wsum4);
			e->wsum4 = NULL;
			return -1;
		}
		for (unsigned o = 0; o < e->n; o++)
			for (unsigned sl = 0; sl < e->ks; sl++)
				e->sc4[(size_t)sl * e->np + o] = t->scale[(size_t)o * e->ks + sl];
	}
	ent_split(r, e);
	memset(&wp, 0, sizeof(wp));
	wp.e = e;
	wp.q = t->q;
	wp.ncores = r->ncores;
	wp.ref = ref;
	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *core = &r->core[c];
		size_t total = 0;

		wp.first[c + 1] = wp.first[c] + (uint64_t)(e->cn[c] / ent_cgroup(e)) * e->ks;
		if (!e->cn[c])
			continue;
		for (unsigned s = 0; s < e->ks; s++)
			total += slice_wbytes(e, e->cn[c], s);
		/* int4 never fuses (fuse_ok), so it never needs a slab */
		if (r->fuse && !e->w4 && total + IN_MARGIN <= SLAB_BYTES / 3) {
			/*
			 * Only shares of at most a third of a slab: a larger one
			 * (the head) is never a group member, has a buffer of its
			 * own, and leaves no slab mostly empty behind it.
			 *
			 * The next range of the core's last slab, with no gap, or a
			 * new slab; the slab keeps IN_MARGIN free at its end. The
			 * device never writes a slab, so the CPU writes it without a
			 * prep and it is given to the device (FINI) before the first
			 * job that reads it (run_job_on, at the submit).
			 */
			struct r88_slab *sl = core->nslab ? &core->slab[core->nslab - 1] : NULL;

			if (!sl || sl->used + total + IN_MARGIN > sl->bo.size) {
				if (core->nslab == SLAB_MAX)
					goto fail;
				sl = &core->slab[core->nslab];
				memset(sl, 0, sizeof(*sl));
				if (hw_alloc(r, core, SLAB_BYTES, &sl->bo))
					goto fail;
				core->nslab++;
			}
			e->w[c].handle = sl->bo.handle;
			e->w[c].dma_address = sl->bo.dma_address + sl->used;
			e->w[c].size = total;
			e->w[c].map = (uint8_t *)sl->bo.map + sl->used;
			e->sub[c] = 1;
			e->slab[c] = (short)(sl - core->slab);
			sl->used += total;
			sl->dirty = 1;
		} else {
			if (hw_alloc(r, core, total + IN_MARGIN, &e->w[c]))
				goto fail;
			if (hw_prep(r, core, &e->w[c], WAIT_NS))
				goto fail;
		}
		if (ref)
			memset(e->w[c].map, 0, e->w[c].size);
	}
	charsiu_parallel_for(wpack_items, &wp, wp.first[r->ncores]);
	for (unsigned c = 0; c < r->ncores; c++)
		if (e->cn[c] && !e->sub[c])
			hw_fini(r, &r->core[c], &e->w[c]);
	r->packed++;
	r->w4_tensors += e->w4;
	return 0;
fail:
	for (unsigned c = 0; c < r->ncores; c++) {
		if (e->sub[c])
			memset(&e->w[c], 0, sizeof(e->w[c]));
		else
			hw_free(r, &r->core[c], &e->w[c]);
		e->sub[c] = 0;
	}
	free(e->wsum4);
	e->wsum4 = NULL;
	free(e->sc4);
	e->sc4 = NULL;
	free(e->bad);
	e->bad = NULL;
	free(e->isbad);
	e->isbad = NULL;
	e->nbad = 0;
	return -1;
}

static struct r88_ent *ent_get(struct npu3588 *r, const struct npu_tensor *t)
{
	struct r88_ent *e;
	const char *why;

	if (r->last < r->ne && r->e[r->last].t == t)
		e = &r->e[r->last];
	else {
		e = NULL;
		for (unsigned i = 0; i < r->ne; i++)
			if (r->e[i].t == t) {
				e = &r->e[i];
				r->last = i;
				break;
			}
	}
	if (!e) {
		if (r->ne == r->cape) {
			unsigned cap = r->cape ? r->cape * 2 : 256;
			struct r88_ent *ne = realloc(r->e, cap * sizeof(*ne));

			if (!ne)
				return NULL;
			r->e = ne;
			r->cape = cap;
		}
		e = &r->e[r->ne];
		memset(e, 0, sizeof(*e));
		e->t = t;
		r->last = r->ne++;
		why = npu3588_refuses(t);
		if (!why) {
			double t0 = now_ms();

			if (ent_pack(r, e, &why) == 0)
				why = NULL;
			r->pack_ms += now_ms() - t0;
		}
		e->state = why ? -1 : 1;
		if (why) {
			static int said;

			/* quiet, the load counts these in one line instead */
			if (charsiu_diag() && !said++)
				fprintf(stderr, "charsiu: %s stays on the CPU on the rk3588 -- "
					"%s (said once)\n", t->name, why);
		}
	}
	return e->state > 0 ? e : NULL;
}

/* ---- one job ------------------------------------------------------------- */

static int grow(struct npu3588 *r, struct r88_core *c, struct charsiu_bo *bo, size_t need)
{
	if (bo->handle && bo->size >= need)
		return 0;
	hw_free(r, c, bo);
	return hw_alloc(r, c, need + need / 4, bo);
}

/*
 * How m rows lie on the input cube: w x h = the padded M. Decode (batched = 0)
 * is always w = 1: by default (CHARSIU_NPU3588_DECODE_H=1, r443) h = m itself
 * (decode's m is 1: a 1 x 1 cube), or under DECODE_H=0 or 4 h = m padded to
 * four, the shape that ran from day one to r443. For the 1 x 1 cube,
 * rocket-userspace reports M 1 to 17 exact on the height, and the stream is
 * register-identical to theirs at M = 1 (tools/rk3588_rku_diff.sh);
 * a batched call takes CHARSIU_NPU3588_LAYOUT. M is padded to a multiple of 4
 * in every batched layout (the board's w > 1 rows pass from M = 4), and for
 * LAY_WH to a multiple of the height as well.
 */
static void lay_dims(const struct npu3588 *r, int batched, unsigned m,
		     unsigned *w, unsigned *h)
{
	unsigned mp = ALIGN_UP(m, 4u);

	if (!batched && r->dec_h == 1) {
		*w = 1;
		*h = m;
	} else if (!batched || r->lay == LAY_H) {
		*w = 1;
		*h = mp;
	} else if (r->lay == LAY_W) {
		*w = mp;
		*h = 1;
	} else {
		mp = ALIGN_UP(mp, r->lay_hh);
		*w = mp / r->lay_hh;
		*h = r->lay_hh;
	}
}

/*
 * The slice-s problem of a w x h call over n channels, addresses not yet set.
 * The CBUF split (rk3588_max_tile_n) reads the input's bytes, w * h * K, and
 * not how they lie, so the tile width is the same in every layout.
 */
static struct rk3588_mm slice_mm(const struct r88_ent *e, unsigned s, unsigned w,
				 unsigned h, unsigned n, unsigned stream)
{
	struct rk3588_mm mm = {
		.w = w, .h = h, .k = slice_kp(e, s), .n = n,
		.out_i32 = 1, .in_slack = 1, .stream = stream, .w4 = e->w4,
	};

	return mm;
}

/*
 * The cube of a round whose first member is e0, m tokens: lay_dims for int8;
 * for int4 (CHARSIU_NPU3588_W4) the 2m nibble rows on the width padded to 4,
 * h = 1, the cube r479 ran on the board for decode and for 64-token chunks.
 */
static void round_dims(const struct npu3588 *r, const struct r88_ent *e0, int batched,
		       unsigned m, unsigned *w, unsigned *h)
{
	if (e0->w4) {
		*w = ALIGN_UP(2 * m, 4u);
		*h = 1;
		return;
	}
	lay_dims(r, batched, m, w, h);
}

/*
 * The task width for a slice: the widest that fits one task, and when the
 * weights stream, no wider than CHARSIU_NPU3588_STREAM_NT (a width that fits
 * whole is never cut by it). 0 if none fits.
 */
static unsigned tile_n(const struct npu3588 *r, const struct rk3588_mm *mm)
{
	unsigned nt = rk3588_max_tile_n(mm);

	if (mm->stream && nt > r->stream_nt) {
		struct rk3588_mm whole = *mm;
		unsigned nw;

		whole.stream = 0;
		nw = rk3588_max_tile_n(&whole);
		nt = r->stream_nt > nw ? r->stream_nt : nw;
	}
	if (mm->w4)
		nt -= nt % RK3588_W4_NALIGN;
	return nt;
}

/* give back CPU ownership of the inputs and streams of the cores in mask busy, below upto */
static void fini_inputs(struct npu3588 *r, unsigned busy, unsigned upto)
{
	for (unsigned c = 0; c < upto; c++)
		if (busy & (1u << c)) {
			if (r->core[c].use_reg)
				hw_fini(r, &r->core[c], &r->core[c].reg);
			hw_fini(r, &r->core[c], &r->core[c].in);
			r->syncb[1] += (double)r->core[c].in.size;
		}
}

/*
 * THE INPUT, PACKED STRAIGHT FROM q1. rk3588_pack_input lays row r, channel ch
 * of a slice at ((ch / 16) * mp + r) * 16 + ch % 16, as A[r][ch] - 0x80; the
 * backend handed it q + 0x80, so the byte is q itself, and 0 for a padded
 * column (kw .. kp) or a padded row (m .. mp). This writes those bytes sixteen
 * at a time, one item a (slice, channel group), into every busy core's in at
 * once, where the old path packed a byte at a time into one core and copied.
 * The simulator reads the input where the stream says rk3588_pack_input puts
 * it, so tests/npu3588_host.c's ragged K (1000: columns 1000 .. 1024 padded)
 * and odd M (7, 130) hold these bytes to that packer's.
 */
struct pack_ctx {
	const struct r88_ent *e;
	const int8_t *q1;
	size_t stride;
	unsigned m, mp;
	const size_t *inoff;
	uint8_t *dst[NPU3588_CORES_MAX];
	unsigned ndst;
};

static void pack_items(void *v, uint64_t i0, uint64_t n)
{
	const struct pack_ctx *p = v;
	const unsigned gps = p->e->kslice / 16;    /* channel groups a whole slice */

	for (uint64_t it = i0; it < i0 + n; it++) {
		unsigned s = (unsigned)(it / gps), g = (unsigned)(it % gps);
		unsigned kw = slice_kw(p->e, s), c0 = g * 16;
		unsigned take = c0 >= kw ? 0 : kw - c0 < 16 ? kw - c0 : 16;
		size_t base = p->inoff[s] + (size_t)g * p->mp * 16;

		for (unsigned y = 0; y < p->mp; y++) {
			uint8_t b[16];

			memset(b, 0, sizeof(b));
			if (y < p->m && take)
				memcpy(b, p->q1 + (size_t)y * p->stride + slice_k0(p->e, s) + c0, take);
			for (unsigned d = 0; d < p->ndst; d++)
				memcpy(p->dst[d] + base + (size_t)y * 16, b, 16);
		}
	}
}

/* the items of pack_items: every slice's kp / 16 groups, the last slice's last */
static uint64_t pack_count(const struct r88_ent *e)
{
	return (uint64_t)(e->ks - 1) * (e->kslice / 16) + slice_kp(e, e->ks - 1) / 16;
}

/*
 * THE INT4 INPUT (CHARSIU_NPU3588_W4), from q1 as well: token y is rows 2y
 * (hi = floor(a / 16)) and 2y + 1 (lo = (a mod 16) - 8) of the int4 cube,
 * C2 = 32 values a 16-byte atom, atom (c1 * mp + p) of a slice holding
 * columns c1 * 32 .. of row p, value 2i in the high nibble of byte i (hh,
 * r479). hi's nibble is a's top four bits and lo's its bottom four with bit 3
 * flipped, so a byte is two shifts and masks of two codes. Padded columns
 * and padded rows are zero codes. One item a (slice, 32 columns), every
 * physical row of it, into every busy core's in.
 */
static void pack_items_w4(void *v, uint64_t i0, uint64_t n)
{
	const struct pack_ctx *p = v;
	const unsigned gps = ALIGN_UP(p->e->kslice, RK3588_W4_KALIGN) / 32;

	for (uint64_t it = i0; it < i0 + n; it++) {
		unsigned s = (unsigned)(it / gps), c1 = (unsigned)(it % gps);
		unsigned kw = slice_kw(p->e, s), col = c1 * 32;
		unsigned take = col >= kw ? 0 : kw - col < 32 ? kw - col : 32;
		size_t base = p->inoff[s] + (size_t)c1 * p->mp * 16;

		for (unsigned y = 0; y < p->mp / 2; y++) {
			uint8_t hb[16], lb[16];

			memset(hb, 0, sizeof(hb));
			memset(lb, 0, sizeof(lb));
			if (y < p->m && take) {
				const uint8_t *a = (const uint8_t *)p->q1 + (size_t)y * p->stride +
						   slice_k0(p->e, s) + col;

				if (take == 32) {
					for (unsigned i = 0; i < 16; i++) {
						uint8_t x0 = a[2 * i], x1 = a[2 * i + 1];

						hb[i] = (uint8_t)((x0 & 0xf0u) | (x1 >> 4));
						lb[i] = (uint8_t)((((x0 & 15u) ^ 8u) << 4) | ((x1 & 15u) ^ 8u));
					}
				} else {
					for (unsigned j = 0; j < take; j++) {
						unsigned sh = (j & 1) ? 0 : 4;

						hb[j / 2] |= (uint8_t)((a[j] >> 4) << sh);
						lb[j / 2] |= (uint8_t)(((a[j] & 15u) ^ 8u) << sh);
					}
				}
			}
			for (unsigned d = 0; d < p->ndst; d++) {
				memcpy(p->dst[d] + base + (size_t)(2 * y) * 16, hb, 16);
				memcpy(p->dst[d] + base + (size_t)(2 * y + 1) * 16, lb, 16);
			}
		}
	}
}

/* the items of pack_items_w4: every slice's kp / 32 groups of columns */
static uint64_t pack_count_w4(const struct r88_ent *e)
{
	uint64_t n = 0;

	for (unsigned s = 0; s < e->ks; s++)
		n += slice_kp(e, s) / 32;
	return n;
}

/*
 * The diagonal cube's input (diag_ok): ks pixels on the height, pixel s being
 * slice s of decode's one row, so byte ((ch / 16) * ks + s) * 16 + ch % 16 is
 * q1[s * kslice + ch], rk3588_pack_input's place for row s of a ks-row A.
 * Every slice is full, so there is no padded column.
 */
static void pack_diag(const struct pack_ctx *p)
{
	const struct r88_ent *e = p->e;
	unsigned ks = e->ks, gps = e->kslice / 16;

	for (unsigned g = 0; g < gps; g++)
		for (unsigned sl = 0; sl < ks; sl++)
			for (unsigned d = 0; d < p->ndst; d++)
				memcpy(p->dst[d] + p->inoff[0] + ((size_t)g * ks + sl) * 16,
				       p->q1 + (size_t)sl * e->kslice + (size_t)g * 16, 16);
}

/* the one-task problem of the diagonal: ks pixels, ks * cn kernels of K = kslice */
static struct rk3588_mm diag_mm(const struct r88_ent *e, unsigned cn)
{
	struct rk3588_mm mm = {
		.w = 1, .h = e->ks, .k = e->kslice, .n = e->ks * cn,
		.out_i32 = 1, .in_slack = 1, .stream = 1,
	};

	return mm;
}

/*
 * THE SLICE SUMS, IN THE ORDER THE OUTPUT LIES. The int32 cube is channel group
 * (four channels) major: group g's rows are mp atoms of 16 bytes, one after
 * another, at ((g * mp) + y) * 4 int32 -- pixel (y, x) of a w x h cube is row
 * y * w + x, so that index holds in every layout. Walking a group's rows reads
 * memory in order, where walking a row's channels jumps mp * 16 bytes every
 * four. One item is one group of four channels of one member on one core:
 * those channels of every row, each the sum of its slices in slice order, as
 * int64 and then int32, the expression the old row-major loop used. Items are
 * disjoint in acc, so a batched call fans them over the pool.
 */
struct sum_seg {
	const struct r88_ent *e;
	const int32_t *raw;      /* this member's output on this core */
	size_t slice_words;      /* one slice of it: mp rows of the core's cn channels */
	int32_t *acc;            /* the member's m x np sums */
	unsigned c0;             /* the core's first channel */
	uint64_t first;          /* the first item of this segment */
	float *y;                /* fused: the member's Y at row 0, else NULL */
};

struct sum_ctx {
	struct sum_seg seg[NPU3588_CORES_MAX * NPU3588_GROUP_MAX];
	unsigned nseg, m, mp;
	const float *d1;         /* fused: each row's activation scale */
};

#if defined(__aarch64__)
/*
 * Four outputs: y = (float)((0.0 + (double)dot * scale) * ad), in double, the
 * scalar loop's operations in its order (SCVTF is exact for an int32, FCVTN
 * rounds to nearest like the cast), so the bits are the scalar loop's, the
 * sign of a zero included.
 */
static inline void deq4(int32x4_t d, const float *scale, float ad, float *y)
{
	const float64x2_t z = vdupq_n_f64(0.0), a = vdupq_n_f64((double)ad);
	float32x4_t sc = vld1q_f32(scale);
	float64x2_t lo = vmulq_f64(vaddq_f64(z, vmulq_f64(
			vcvtq_f64_s64(vmovl_s32(vget_low_s32(d))),
			vcvt_f64_f32(vget_low_f32(sc)))), a);
	float64x2_t hi = vmulq_f64(vaddq_f64(z, vmulq_f64(
			vcvtq_f64_s64(vmovl_high_s32(d)),
			vcvt_high_f64_f32(sc))), a);

	vst1q_f32(y, vcvt_high_f32_f64(vcvt_f32_f64(lo), hi));
}
#endif

/*
 * AN INT4 ITEM: eight channels (one atom of the int16 cube) of one member on
 * one core, every token, straight into Y. Channel o's partials for token y in
 * slice s are rows 2y (hi) and 2y + 1 (lo) of the slice's cube; the slice's
 * dot is 16 hi + lo + 8 wsum4, the int32 npu_matvec's qdot gives that group,
 * and y is npu_matvec's expression over the slices in slice order.
 */
static void w4_item(const struct sum_ctx *x, const struct sum_seg *g, unsigned grp)
{
	const struct r88_ent *e = g->e;
	const int16_t *raw = (const int16_t *)g->raw;
	const float *sc = e->t->scale;
	unsigned o0 = g->c0 + grp * 8, lanes = e->n - o0 < 8 ? e->n - o0 : 8;

	for (unsigned y = 0; y < x->m; y++) {
		float *yr = g->y + (size_t)y * e->n;

#if defined(__aarch64__)
		/*
		 * Eight lanes at once: the int32 dot as above (no overflow, so
		 * shifts and adds in any order are the same integer), SCVTF
		 * exact, then per slice a multiply and an add in double from
		 * 0.0, no fused multiply-add, and FCVTN to nearest: the scalar
		 * loop's operations in its order, so its bits, a zero's sign
		 * included. sc4 is the steps laid out [s][np] for the loads.
		 */
		if (lanes == 8 && r88_neon) {
			float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0, ad;

			for (unsigned s = 0; s < e->ks; s++) {
				const int16_t *at = raw + g->slice_words * s +
						    ((size_t)grp * x->mp + 2 * y) * 8;
				const int32_t *ws = e->wsum4 + (size_t)s * e->np + o0;
				const float *sv = e->sc4 + (size_t)s * e->np + o0;
				int16x8_t h = vld1q_s16(at), l = vld1q_s16(at + 8);
				int32x4_t d0 = vaddq_s32(vaddq_s32(vshlq_n_s32(vmovl_s16(vget_low_s16(h)), 4),
								   vmovl_s16(vget_low_s16(l))),
							 vshlq_n_s32(vld1q_s32(ws), 3));
				int32x4_t d1 = vaddq_s32(vaddq_s32(vshlq_n_s32(vmovl_high_s16(h), 4),
								   vmovl_high_s16(l)),
							 vshlq_n_s32(vld1q_s32(ws + 4), 3));
				float32x4_t s0 = vld1q_f32(sv), s1 = vld1q_f32(sv + 4);

				a0 = vaddq_f64(a0, vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(d0))),
							     vcvt_f64_f32(vget_low_f32(s0))));
				a1 = vaddq_f64(a1, vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(d0)),
							     vcvt_high_f64_f32(s0)));
				a2 = vaddq_f64(a2, vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(d1))),
							     vcvt_f64_f32(vget_low_f32(s1))));
				a3 = vaddq_f64(a3, vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(d1)),
							     vcvt_high_f64_f32(s1)));
			}
			ad = vdupq_n_f64((double)x->d1[y]);
			vst1q_f32(yr + o0, vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a0, ad)),
							   vmulq_f64(a1, ad)));
			vst1q_f32(yr + o0 + 4, vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a2, ad)),
							       vmulq_f64(a3, ad)));
			continue;
		}
#endif
		for (unsigned l = 0; l < lanes; l++) {
			unsigned o = o0 + l;
			double acc = 0.0;

			for (unsigned s = 0; s < e->ks; s++) {
				const int16_t *at = raw + g->slice_words * s +
						    ((size_t)grp * x->mp + 2 * y) * 8 + l;
				int32_t dot = 16 * (int32_t)at[0] + (int32_t)at[8] +
					      8 * e->wsum4[(size_t)s * e->np + o];
				double part = (double)dot;

				acc += part * sc[(size_t)o * e->ks + s];
			}
			yr[o] = (float)(acc * x->d1[y]);
		}
	}
}

static void sum_items(void *v, uint64_t i0, uint64_t n)
{
	const struct sum_ctx *x = v;
	unsigned sg = 0;

	for (uint64_t it = i0; it < i0 + n; it++) {
		const struct sum_seg *g;
		const struct r88_ent *e;
		unsigned grp, o0, lanes;
		int32_t *acc;

		while (sg + 1 < x->nseg && it >= x->seg[sg + 1].first)
			sg++;
		g = &x->seg[sg];
		e = g->e;
		acc = g->acc;
		grp = (unsigned)(it - g->first);
		if (e->w4) {
			w4_item(x, g, grp);
			continue;
		}
		o0 = g->c0 + grp * 4;
		lanes = e->n - o0 < 4 ? e->n - o0 : 4;
		if (g->y) {
			/*
			 * FUSED: each row's four sums into the dequant at once,
			 * dequant_row's expression for those outputs (deq_span,
			 * or its scalar tail), straight into Y.
			 */
			const float *sc = e->t->scale;

			for (unsigned y = 0; y < x->m; y++) {
				const int32_t *at = g->raw + ((size_t)grp * x->mp + y) * 4;
				int32_t v4[4];
				float *yr = g->y + (size_t)y * e->n;

#if defined(__aarch64__)
				if (lanes == 4 && r88_neon) {
					int32x4_t v = vld1q_s32(at);

					for (unsigned s = 1; s < e->ks; s++)
						v = vaddq_s32(v, vld1q_s32(at + g->slice_words * s));
					deq4(v, sc + o0, x->d1[y], yr + o0);
					continue;
				}
#endif
				for (unsigned l = 0; l < lanes; l++) {
					int64_t sum = 0;

					for (unsigned s = 0; s < e->ks; s++)
						sum += at[g->slice_words * s + l];
					v4[l] = (int32_t)sum;
				}
				for (unsigned l = 0; l < lanes; l++) {
					double acc = 0.0;
					double part = (double)v4[l];

					acc += part * sc[o0 + l];
					yr[o0 + l] = (float)(acc * x->d1[y]);
				}
			}
			continue;
		}
#if defined(__aarch64__)
		/*
		 * Four lanes at once: int32 addition wraps, so the vector sum is
		 * bit for bit the int64 sum cast to int32 the loop below takes.
		 */
		if (lanes == 4 && r88_neon) {
			for (unsigned y = 0; y < x->m; y++) {
				const int32_t *at = g->raw + ((size_t)grp * x->mp + y) * 4;
				int32x4_t v = vld1q_s32(at);

				for (unsigned s = 1; s < e->ks; s++)
					v = vaddq_s32(v, vld1q_s32(at + g->slice_words * s));
				vst1q_s32(acc + (size_t)y * e->np + o0, v);
			}
			continue;
		}
#endif
		for (unsigned y = 0; y < x->m; y++) {
			const int32_t *at = g->raw + ((size_t)grp * x->mp + y) * 4;

			for (unsigned l = 0; l < lanes; l++) {
				int64_t sum = 0;

				for (unsigned s = 0; s < e->ks; s++)
					sum += at[g->slice_words * s + l];
				acc[(size_t)y * e->np + o0 + l] = (int32_t)sum;
			}
		}
	}
}

/*
 * m rows of q1 (stride bytes apart, m <= NPU3588_MMAX) through ne tensors that
 * share k (ne = 1 is the plain call): one job a core with a share of any of
 * them, every member's slices and tiles of that share tasks of that one job,
 * every job submitted before any is waited on, the int32 sums of member i in
 * r->acc at r->accoff[i] as m x np. batched picks the layout and the scratch
 * set, and lets the host work fan over the pool. 0 on success.
 */
static int run_job_on(struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
		      const int8_t *q1, size_t stride, unsigned m, int batched);

/* a decode call this many items wide does its host side on the pool */
#define HOST_POOL_ITEMS 4096u

/* output bytes a decode call may write on one core before it gets the big scratch */
#define BIG_OUT (256u << 10)
/* and a batched call, whose own set is sized by batched calls (not the head) */
#define BIG_OUT_BATCH (16u << 20)

/* swap set a's in, out and reg into the core's, for one call, and back */
static void swap_set(struct npu3588 *r, unsigned a)
{
	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *k = &r->core[c];
		struct charsiu_bo t;

		t = k->in; k->in = k->alt[a].in; k->alt[a].in = t;
		t = k->out; k->out = k->alt[a].out; k->alt[a].out = t;
		t = k->reg; k->reg = k->alt[a].reg; k->alt[a].reg = t;
	}
}

/*
 * THE K DIAGONAL (CHARSIU_NPU3588_KDIAG). A core's pack of a tensor is its K
 * slices one after another, each slice its cn channels in groups of 32, each
 * group 32 x kp (slice_woff). When every slice is the same width kp, that is
 * byte for byte the pack of ONE cube of ks * cn kernels of K = kp: kernel
 * s * cn + j is channel j of slice s. So one task can stream every slice:
 * give it an input of ks pixels, pixel s being slice s of x, and it computes
 * every pixel against every kernel. The answer wanted is the diagonal, pixel
 * s against the kernels of slice s, summed over s on the host in slice order
 * as before; the other products are computed and never read. At M = 1 the
 * extra MACs and the ks-fold output are small, and the weights are read once,
 * by one task a core where there were ks. The pack is unchanged, so a batched
 * call still takes its slices one at a time, at full width.
 *
 * Decode only, streamed only (a cube of ks * cn kernels is far past the
 * weight banks), and only when every slice is full (k % kslice == 0); any
 * other call runs as before.
 */
static int diag_ok(const struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
		   int batched)
{
	if (!r->kdiag || batched || !streams(r, 0) || es[0]->ks < 2 || es[0]->w4)
		return 0;
	for (unsigned i = 0; i < ne; i++)
		if (es[i]->k % es[i]->kslice || es[i]->ks != es[0]->ks)
			return 0;
	return 1;
}

/*
 * THE FUSED GROUP (CHARSIU_NPU3588_FUSE). A group's members each cut their own
 * channels over the cores and pack them on their own; with the slabs, core
 * c's share of member i + 1 begins where member i's ends, so on that core the
 * members' packs are one pack of all their channels (a group of 32 is 32 x kp
 * contiguous bytes, slice_woff), and their outputs, back to back by ooff, are
 * where that pack's output lies. One pass of tasks over every channel then
 * computes every member, and each member's answer is still its own channels,
 * summed and dequantised as alone. Decode only; one K slice (ks = 1) only, so
 * a member's output is one block; and only when every core's shares really
 * are back to back, which a slab boundary between two members breaks.
 */
static int fuse_ok(const struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
		   int batched)
{
	if (!r->fuse || batched || ne < 2 || es[0]->w4)
		return 0;
	for (unsigned i = 0; i < ne; i++)
		if (es[i]->ks != 1 || es[i]->k != es[0]->k)
			return 0;
	for (unsigned c = 0; c < r->ncores; c++) {
		const struct r88_ent *prev = NULL;

		for (unsigned i = 0; i < ne; i++) {
			const struct r88_ent *e = es[i];

			if (!e->cn[c])
				continue;
			if (!e->sub[c])
				return 0;
			if (prev && (prev->w[c].handle != e->w[c].handle ||
				     prev->w[c].dma_address + (size_t)prev->cn[c] * slice_kp(prev, 0) !=
				     e->w[c].dma_address))
				return 0;
			prev = e;
		}
	}
	return 1;
}

/* member e's int32 output on core c: per slice, or the ks x ks diagonal cube */
static size_t out_bytes(const struct r88_ent *e, unsigned cn, unsigned mp, int diag)
{
	if (e->w4)
		return (size_t)mp * cn * 2 * e->ks;      /* int16, C2 = 8 */
	return diag ? (size_t)e->ks * e->ks * cn * 4
		    : (size_t)mp * cn * 4 * e->ks;
}

/*
 * The scratch set a round of these members at m rows runs in, or -1 for the
 * default one. run_job swaps it in and out around the round; the prompt
 * pipeline (npu3588_group_begin / _end) swaps it in at the start and back at
 * the finish, so between the two the in-flight job owns the set it was packed
 * into.
 */
static int run_job_set(struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
		       unsigned m, int batched)
{
	int diag = diag_ok(r, es, ne, batched);
	size_t most = 0;
	unsigned w, h;

	round_dims(r, es[0], batched, m, &w, &h);
	for (unsigned c = 0; c < r->ncores; c++) {
		size_t o = 0;

		for (unsigned i = 0; i < ne; i++)
			o += out_bytes(es[i], es[i]->cn[c], w * h, diag);
		if (o > most)
			most = o;
	}
	if (most > (batched ? BIG_OUT_BATCH : (size_t)BIG_OUT * w * h / 4))
		return SCR_BIG;
	return batched ? SCR_BATCH : -1;
}

/*
 * CHARSIU_NPU3588_SIZED: the class of a buffer that must hold need bytes,
 * and that class's size. Class i is SZ_BASE * 2^(i / 2), times sqrt(2) for
 * an odd i, rounded up to a page: half octaves, so a call's buffer is at
 * most 1.42 times what it needs, and the sync it pays with it. -1 past the
 * last class (the call keeps the batched set).
 */
static size_t sized_bytes(unsigned i)
{
	size_t b = (size_t)SZ_BASE << (i / 2);

	if (i & 1)
		b = (size_t)((double)b * 1.4142135623730951);
	return ALIGN_UP(b, 4096);
}

static int sized_class(size_t need)
{
	for (unsigned i = 0; i < SZ_CLASSES; i++)
		if (need <= sized_bytes(i))
			return (int)i;
	return -1;
}

static void sized_swap(struct r88_core *k, const struct r88_sets *sw, unsigned c)
{
	struct charsiu_bo t;

	if (sw->ci[c] >= 0) {
		t = k->in; k->in = k->bin[sw->ci[c]]; k->bin[sw->ci[c]] = t;
	}
	if (sw->co[c] >= 0) {
		t = k->out; k->out = k->bout[sw->co[c]]; k->bout[sw->co[c]] = t;
	}
}

/*
 * The scratch of a round of these members at m rows, swapped in: the set of
 * run_job_set, and under CHARSIU_NPU3588_SIZED=1, for a batched round in the
 * batched set, each core's in and out of the class its own bytes fall in, in
 * place of the batched set's, which grow to the largest batched round (gate +
 * up of a full chunk) and charge that size to every batched sync: the out prep
 * that ends each wait and the in fini after packing (rocket's PREP_BO and
 * FINI_BO take a handle and sync the whole BO). The bytes the job reads and
 * writes, and where in the buffer, are the same either way; only the buffers'
 * addresses change, and a batched round's streams are emitted every call (the
 * register cache is decode's), so nothing keeps an old address. Each class is
 * allocated at its full size once and never regrown, so run_job_start's grow
 * never moves it. The needs are run_job_start's: its in_need and out_need for
 * a batched round (no diagonal, no CPU share). run_job and the prompt
 * pipeline (npu3588_group_begin / _end) both bracket a round with
 * sets_enter / sets_leave, so a round in flight owns what it was packed into.
 */
static void sets_enter(struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
		       unsigned m, int batched, struct r88_sets *sw)
{
	sw->set = run_job_set(r, es, ne, m, batched);
	for (unsigned c = 0; c < NPU3588_CORES_MAX; c++)
		sw->ci[c] = sw->co[c] = -1;
	if (sw->set >= 0)
		swap_set(r, (unsigned)sw->set);
	if (r->sized && sw->set == SCR_BATCH && ne && es[0]->ks <= 64) {
		unsigned stream = streams_m(r, batched, m), w, h;
		size_t in_need = 0;

		round_dims(r, es[0], batched, m, &w, &h);
		for (unsigned s = 0; s < es[0]->ks; s++) {
			struct rk3588_mm mm = slice_mm(es[0], s, w, h, es[0]->np, stream);

			in_need += ALIGN_UP(rk3588_input_bytes(&mm), 256);
		}
		for (unsigned c = 0; c < r->ncores; c++) {
			struct r88_core *k = &r->core[c];
			size_t o = 0;
			int a = sized_class(in_need + IN_MARGIN), b;

			for (unsigned i = 0; i < ne; i++)
				if (es[i]->cn[c])
					o += out_bytes(es[i], es[i]->cn[c], w * h, 0);
			b = sized_class(o + OUT_MARGIN);
			if (a >= 0 && !k->bin[a].handle &&
			    hw_alloc(r, k, sized_bytes((unsigned)a), &k->bin[a]))
				a = -1;
			if (b >= 0 && !k->bout[b].handle &&
			    hw_alloc(r, k, sized_bytes((unsigned)b), &k->bout[b]))
				b = -1;
			sw->ci[c] = a;
			sw->co[c] = b;
			sized_swap(k, sw, c);
		}
	}
}

static void sets_leave(struct npu3588 *r, const struct r88_sets *sw)
{
	for (unsigned c = 0; c < r->ncores; c++)
		sized_swap(&r->core[c], sw, c);
	if (sw->set >= 0)
		swap_set(r, (unsigned)sw->set);
}

static int run_job(struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
		   const int8_t *q1, size_t stride, unsigned m, int batched)
{
	struct r88_sets sw;
	int ret;

	sets_enter(r, es, ne, m, batched, &sw);
	ret = run_job_on(r, es, ne, q1, stride, m, batched);
	sets_leave(r, &sw);
	return ret;
}

/* ---- the register cache (CHARSIU_NPU3588_REGCACHE) ---------------------- */

static int rc_match(const struct r88_rc *x, struct r88_ent *const *es, unsigned ne,
		    unsigned w, unsigned h, unsigned stream, const struct r88_core *k)
{
	if (x->ne != ne || x->w != w || x->h != h || x->stream != stream ||
	    x->in_dma != k->in.dma_address || x->out_dma != k->out.dma_address)
		return 0;
	for (unsigned i = 0; i < ne; i++)
		if (x->t[i] != es[i]->t)
			return 0;
	return 1;
}

/* the cached round for this key on core k, or NULL; rounds come in order */
static struct r88_rc *rc_find(struct r88_core *k, struct r88_ent *const *es, unsigned ne,
			      unsigned w, unsigned h, unsigned stream)
{
	if (k->rc_next < k->nrc && rc_match(&k->rc[k->rc_next], es, ne, w, h, stream, k))
		return &k->rc[k->rc_next++];
	for (unsigned i = 0; i < k->nrc; i++)
		if (rc_match(&k->rc[i], es, ne, w, h, stream, k)) {
			k->rc_next = i + 1;
			return &k->rc[i];
		}
	return NULL;
}

/*
 * Room for nk streams in an arena of core k: the address the first goes at,
 * and its CPU mapping, or NULL when the cache is full (the call then emits
 * into reg, as without the cache).
 */
static uint8_t *rc_room(struct npu3588 *r, struct r88_core *k, unsigned nk, uint64_t *dma)
{
	size_t need = (size_t)nk * TASK_BYTES;
	struct charsiu_bo *a;

	if (k->nrc >= RC_ENTRIES_MAX || need > RC_ARENA_BYTES)
		return NULL;
	if (!k->narena || k->arena_used + need > k->arena[k->narena - 1].size) {
		if (k->narena == RC_ARENAS_MAX)
			return NULL;
		if (hw_alloc(r, k, RC_ARENA_BYTES, &k->arena[k->narena]))
			return NULL;
		k->narena++;
		k->arena_used = 0;
	}
	a = &k->arena[k->narena - 1];
	*dma = a->dma_address + k->arena_used;
	return (uint8_t *)a->map + k->arena_used;
}

/* a new cached round of core k, its streams at the arena's current end */
static struct r88_rc *rc_add(struct r88_core *k, struct r88_ent *const *es, unsigned ne,
			     unsigned w, unsigned h, unsigned stream, unsigned nk)
{
	struct r88_rc *x;

	if (k->nrc == k->caprc) {
		unsigned cap = k->caprc ? k->caprc * 2 : 128;
		struct r88_rc *n = realloc(k->rc, cap * sizeof(*n));

		if (!n)
			return NULL;
		k->rc = n;
		k->caprc = cap;
	}
	x = &k->rc[k->nrc];
	memset(x, 0, sizeof(*x));
	x->tasks = malloc(nk * sizeof(*x->tasks));
	if (!x->tasks)
		return NULL;
	x->ne = ne;
	for (unsigned i = 0; i < ne; i++)
		x->t[i] = es[i]->t;
	x->w = w;
	x->h = h;
	x->stream = stream;
	x->in_dma = k->in.dma_address;
	x->out_dma = k->out.dma_address;
	return x;
}

/*
 * THE CPU'S SHARE OF A DECODE CALL (CHARSIU_NPU3588_CPU_FRAC). Channels
 * [c0 + dn, c0 + cn) of core c's share, below n, from the tensor's own int8
 * rows (t->q, row major, k a row: what ent_pack packed from) against the
 * call's q1, into acc where the slice sums would have put them, so the
 * caller's dequant reads every channel the same way. The int32 dot product of
 * the same codes is exact in any order, which is what makes it the NPU's.
 *
 * WHY: a decode round's wait is a fixed ~40-80 us (submit, the cores
 * starting, the interrupt) plus the bytes at ~29 GB/s, and during the fixed
 * part nothing reads DRAM while the A76s sit blocked on the fence. Round 371
 * measured this split dead on the RK3576 (CHARSIU_NPU_CPU_FRAC: one A72
 * thread unpacking int4 was sixteen times slower a row than the NPU); here
 * the rows are int8, the CPU has SDOT and four A76 on the pool, and
 * llama.cpp's Q4_0 decode on the same board moves 23 GB/s on them.
 */
struct cpu_seg {
	const struct r88_ent *e;
	unsigned o0, o1;         /* channels o0 .. o1 - 1 of the tensor */
	int32_t *acc;            /* the member's np sums (m = 1) */
	uint64_t first;          /* the first item of this segment */
	float *y;                /* int4: the member's Y, written here */
};

struct cpu_ctx {
	struct cpu_seg seg[NPU3588_CORES_MAX * NPU3588_GROUP_MAX];
	unsigned nseg;
	const int8_t *q1;
	int dot;
	float d1;                /* int4: the token's activation scale */
};

/* channels a pool item: a few rows, so a 1024-row share is ~40 items */
#define CPU_ITEM 8u

#if defined(__aarch64__)
/* SDOT through asm: GCC 12's arm_neon.h will not inline vdotq_s32 into a
 * function whose target attribute adds dotprod, so the instruction is
 * written out and the assembler told the extension is there. Only reached
 * when HWCAP_ASIMDDP says the CPU has it. */
#define SDOT(acc, a, b) \
	__asm__(".arch armv8.2-a+dotprod\n\tsdot %0.4s, %1.16b, %2.16b" \
		: "+w"(acc) : "w"(a), "w"(b))
static void dot_rows_sdot(const int8_t *w, size_t stride, unsigned nr,
			  const int8_t *x, unsigned k, int32_t *out)
{
	for (unsigned r = 0; r < nr; r++, w += stride) {
		int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
		unsigned i = 0;
		int32_t s;

		for (; i + 64 <= k; i += 64) {
			SDOT(a0, vld1q_s8(w + i), vld1q_s8(x + i));
			SDOT(a1, vld1q_s8(w + i + 16), vld1q_s8(x + i + 16));
			SDOT(a2, vld1q_s8(w + i + 32), vld1q_s8(x + i + 32));
			SDOT(a3, vld1q_s8(w + i + 48), vld1q_s8(x + i + 48));
		}
		for (; i + 16 <= k; i += 16)
			SDOT(a0, vld1q_s8(w + i), vld1q_s8(x + i));
		s = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
		for (; i < k; i++)
			s += (int32_t)w[i] * (int32_t)x[i];
		out[r] = s;
	}
}
#endif

/* the same sums without SDOT: |w|, |x| <= 128, so a product fits int16 */
static void dot_rows_plain(const int8_t *w, size_t stride, unsigned nr,
			   const int8_t *x, unsigned k, int32_t *out)
{
	for (unsigned r = 0; r < nr; r++, w += stride) {
		unsigned i = 0;
		int32_t s = 0;
#if defined(__aarch64__)
		int32x4_t a = vdupq_n_s32(0);

		for (; i + 16 <= k; i += 16) {
			int8x16_t wv = vld1q_s8(w + i), xv = vld1q_s8(x + i);

			a = vpadalq_s16(a, vmull_s8(vget_low_s8(wv), vget_low_s8(xv)));
			a = vpadalq_s16(a, vmull_high_s8(wv, xv));
		}
		s = vaddvq_s32(a);
#endif
		for (; i < k; i++)
			s += (int32_t)w[i] * (int32_t)x[i];
		out[r] = s;
	}
}

/*
 * THE INT4 CPU SHARE (CHARSIU_NPU3588_W4): the int32 sum of one slice of a
 * packed int4 row (value 2i in the low nibble of byte i) against q1, the
 * qdot of npu_matvec. lo is a slice start, so even. The nibbles are sign
 * extended by shifts and zipped back into column order, then SDOT or the
 * widening multiply-accumulate; |w| <= 8 and |x| <= 127, exact either way.
 */
static int32_t w4_dot(const int8_t *row, const int8_t *x, unsigned lo, unsigned len, int sdot)
{
	unsigned i = lo, hi = lo + len;
	int32_t s = 0;
#if defined(__aarch64__)
	int32x4_t a = vdupq_n_s32(0);

	for (; i + 16 <= hi; i += 16) {
		int8x8_t b = vreinterpret_s8_u8(vld1_u8((const uint8_t *)row + (i >> 1)));
		int8x8x2_t z = vzip_s8(vshr_n_s8(vshl_n_s8(b, 4), 4), vshr_n_s8(b, 4));
		int8x16_t w = vcombine_s8(z.val[0], z.val[1]), xv = vld1q_s8(x + i);

		if (sdot) {
			SDOT(a, w, xv);
		} else {
			a = vpadalq_s16(a, vmull_s8(vget_low_s8(w), vget_low_s8(xv)));
			a = vpadalq_s16(a, vmull_high_s8(w, xv));
		}
	}
	s = vaddvq_s32(a);
#else
	(void)sdot;
#endif
	for (; i < hi; i++)
		s += (int32_t)w4_code(row, i) * (int32_t)x[i];
	return s;
}

/* channel o of an int4 tensor on the CPU: npu_matvec's expression, exactly */
static float w4_cpu_channel(const struct r88_ent *e, unsigned o, const int8_t *q1, float d1,
			    int sdot)
{
	const int8_t *row = e->t->q + (size_t)o * w4_stride(e);
	double acc = 0.0;

	for (unsigned s = 0; s < e->ks; s++) {
		double part = (double)w4_dot(row, q1, slice_k0(e, s), slice_kw(e, s), sdot);

		acc += part * e->t->scale[(size_t)o * e->ks + s];
	}
	return (float)(acc * d1);
}

static void cpu_items_w4(const struct cpu_ctx *x, const struct cpu_seg *g, unsigned o,
			 unsigned nr)
{
	for (unsigned r = o; r < o + nr; r++)
		g->y[r] = w4_cpu_channel(g->e, r, x->q1, x->d1, x->dot);
}

static void cpu_items(void *v, uint64_t i0, uint64_t n)
{
	const struct cpu_ctx *x = v;
	unsigned sg = 0;

	for (uint64_t it = i0; it < i0 + n; it++) {
		const struct cpu_seg *g;
		const struct r88_ent *e;
		unsigned o, nr;

		while (sg + 1 < x->nseg && it >= x->seg[sg + 1].first)
			sg++;
		g = &x->seg[sg];
		e = g->e;
		o = g->o0 + (unsigned)(it - g->first) * CPU_ITEM;
		nr = g->o1 - o < CPU_ITEM ? g->o1 - o : CPU_ITEM;
		if (e->w4) {
			cpu_items_w4(x, g, o, nr);
			continue;
		}
#if defined(__aarch64__)
		if (x->dot) {
			dot_rows_sdot(e->t->q + (size_t)o * e->k, e->k, nr, x->q1, e->k,
				      g->acc + o);
			continue;
		}
#endif
		dot_rows_plain(e->t->q + (size_t)o * e->k, e->k, nr, x->q1, e->k, g->acc + o);
	}
}

/* every member's CPU channels of a decode call, on the pool; how many rows */
static unsigned long cpu_rows(struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
			      const int8_t *q1)
{
	struct cpu_ctx cc;
	uint64_t items = 0;
	unsigned long rows = 0;

	cc.nseg = 0;
	cc.q1 = q1;
	cc.dot = r->hyb_dot;
	cc.d1 = r->dec_d1;
	for (unsigned c = 0; c < r->ncores; c++)
		for (unsigned i = 0; i < ne; i++) {
			const struct r88_ent *e = es[i];
			unsigned o0 = e->c0[c] + e->dn[c], o1 = e->c0[c] + e->cn[c];
			struct cpu_seg *g = &cc.seg[cc.nseg];

			if (o1 > e->n)
				o1 = e->n;
			if (o0 >= o1)
				continue;
			g->e = e;
			g->o0 = o0;
			g->o1 = o1;
			g->acc = r->acc + r->accoff[i];
			g->y = r->fys[i];
			g->first = items;
			items += (o1 - o0 + CPU_ITEM - 1) / CPU_ITEM;
			rows += o1 - o0;
			cc.nseg++;
		}
	if (items)
		charsiu_parallel_for(cpu_items, &cc, items);
	return rows;
}

/* acc room for ne members of m rows; accoff set. 0 on success */
static int acc_room(struct npu3588 *r, struct r88_ent *const *es, unsigned ne, unsigned m)
{
	size_t need = 0;

	for (unsigned i = 0; i < ne; i++) {
		r->accoff[i] = need;
		need += (size_t)m * es[i]->np;
	}
	if (need > r->acccap) {
		int32_t *na = realloc(r->acc, need * sizeof(*na));

		if (!na)
			return -1;
		r->acc = na;
		r->acccap = need;
	}
	return 0;
}

/* a member's channels on core c this call: all of its share, or the NPU's part */
#define CN(e, c) (hyb ? (e)->dn[c] : (e)->cn[c])

/*
 * ONE ROUND IN TWO HALVES: run_job_start packs the input, writes the streams
 * and submits every busy core's job; run_job_finish waits for them and sums
 * the slices. run_job_on is the two back to back, which is every call but the
 * prompt pipeline's (npu3588_group_begin / _end), where the CPU does other
 * work between them. What crosses from one half to the other is in r88_pend,
 * and nothing else may touch this backend in between: the job owns every
 * busy core's in, out and reg, and the round's fuse_now and fys.
 */
struct r88_pend {
	struct r88_ent *es[NPU3588_GROUP_MAX];
	const struct r88_ent *e0;
	unsigned ne, m, mp, busy, nsub, failcore;
	unsigned mtask[NPU3588_GROUP_MAX];
	size_t ooff[NPU3588_CORES_MAX][NPU3588_GROUP_MAX];
	int failed, diag, batched, hyb;
	const int8_t *q1;
	size_t stride;
	const char *why;
	double t0, tq;
};

static int run_job_start(struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
			 const int8_t *q1, size_t stride, unsigned m, int batched,
			 struct r88_pend *p)
{
	const struct r88_ent *e0;
	unsigned w, h, mp, first = r->ncores, busy = 0;
	unsigned nsub = 0, failcore = 0;
	unsigned mtask[NPU3588_GROUP_MAX];
	unsigned stream = streams_m(r, batched, m);
	int diag = diag_ok(r, es, ne, batched);
	int fused = fuse_ok(r, es, ne, batched);
	/* CHARSIU_NPU3588_CPU_FRAC: a decode call shares its channels with the CPU */
	int hyb = !batched && m == 1 && !diag && !fused
		&& (r->cpu_frac > 0.0 || r->cpu_frac_head > 0.0);
	/* the register cache tells a diagonal or fused round from a sliced one */
	unsigned rkey = stream | (unsigned)diag << 2 | (unsigned)fused << 3;
	size_t in_need = 0, inoff[64];
	/* member i's output on core c starts at ooff[c][i] in that core's out */
	size_t ooff[NPU3588_CORES_MAX][NPU3588_GROUP_MAX];
	/* core c's tasks this call: a cached round's, or the ones emitted now */
	struct charsiu_task *jt[NPU3588_CORES_MAX];
	struct r88_rc *hit[NPU3588_CORES_MAX], *fresh[NPU3588_CORES_MAX];
	unsigned nkc[NPU3588_CORES_MAX];
	const char *why = NULL;
	int failed = 0;
	double t0, tq = now_ms();

	if (!ne || ne > NPU3588_GROUP_MAX)
		return -1;
	e0 = es[0];
	if (e0->ks > 64)
		return -1;
	/*
	 * One input for every member: the input's layout is k's and m's alone,
	 * and the width's: an int4 round's input is the nibble rows, so a
	 * round is all int4 or all int8 (the group entries split by width).
	 */
	for (unsigned i = 1; i < ne; i++)
		if (es[i]->k != e0->k || es[i]->kslice != e0->kslice || es[i]->w4 != e0->w4)
			return -1;
	round_dims(r, e0, batched, m, &w, &h);
	mp = w * h;
	for (unsigned i = 0; i < ne; i++)
		mtask[i] = 0;
	if (diag) {
		struct rk3588_mm mm = diag_mm(e0, 0);

		inoff[0] = 0;
		in_need = ALIGN_UP(rk3588_input_bytes(&mm), 256);
	} else {
		for (unsigned s = 0; s < e0->ks; s++) {
			struct rk3588_mm mm = slice_mm(e0, s, w, h, e0->np, stream);

			inoff[s] = in_need;
			in_need += ALIGN_UP(rk3588_input_bytes(&mm), 256);
		}
	}
	/* each core's task count, and its scratch grown to fit */
	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *k = &r->core[c];
		size_t out_need = 0;
		unsigned nk = 0;

		k->ntask = 0;
		k->use_reg = 0;
		hit[c] = fresh[c] = NULL;
		jt[c] = k->tasks;
		nkc[c] = 0;
		for (unsigned i = 0; i < ne; i++) {
			const struct r88_ent *e = es[i];

			ooff[c][i] = out_need;
			if (!CN(e, c))
				continue;
			out_need += out_bytes(e, CN(e, c), mp, diag);
			if (fused) {
				/* the pass is counted once, at the first member with channels */
				unsigned all = 0, nt;
				struct rk3588_mm mm;

				for (unsigned j = 0; j < ne; j++)
					all += CN(es[j], c);
				if (nk)
					continue;
				mm = slice_mm(e, 0, w, h, all, stream);
				nt = tile_n(r, &mm);
				if (!nt)
					return -1;
				nk += (all + nt - 1) / nt;
				continue;
			}
			if (diag) {
				struct rk3588_mm mm = diag_mm(e, CN(e, c));
				unsigned nt = tile_n(r, &mm);

				if (!nt)
					return -1;
				nk += (mm.n + nt - 1) / nt;
				continue;
			}
			for (unsigned s = 0; s < e->ks; s++) {
				struct rk3588_mm mm = slice_mm(e, s, w, h, CN(e, c), stream);
				unsigned nt = tile_n(r, &mm);

				if (!nt)
					return -1;
				nk += (CN(e, c) + nt - 1) / nt;
			}
		}
		if (!nk)
			continue;
		busy |= 1u << c;
		if (first == r->ncores)
			first = c;
		nkc[c] = nk;
		if (grow(r, k, &k->in, in_need + IN_MARGIN) ||
		    grow(r, k, &k->out, out_need + OUT_MARGIN))
			return -1;
		if (r->flagwait && !k->flag.handle && hw_alloc(r, k, 4096, &k->flag))
			return -1;
		/* the key reads in and out's addresses, so only after they are grown */
		if (r->regcache && !batched)
			hit[c] = rc_find(k, es, ne, w, h, rkey);
		if (hit[c]) {
			jt[c] = hit[c]->tasks;
			k->ntask = hit[c]->ntask;
			for (unsigned i = 0; i < ne; i++)
				mtask[i] += hit[c]->mtask[i];
			r->rc_hits++;
			continue;
		}
		if (r->regcache && !batched)
			r->rc_miss++;
		if (nk > k->taskcap) {
			struct charsiu_task *nt = realloc(k->tasks, nk * sizeof(*nt));

			if (!nt)
				return -1;
			k->tasks = nt;
			k->taskcap = nk;
			jt[c] = nt;
		}
		if (grow(r, k, &k->reg, (size_t)nk * TASK_BYTES))
			return -1;
		k->use_reg = 1;
	}
	if (first == r->ncores && !hyb)
		return -1;
	/*
	 * CPU ownership of in and reg. PREP_BO takes a handle and nothing else
	 * (include/uapi/drm/rocket_accel.h: handle, reserved, timeout_ns) and
	 * syncs the whole BO, so the cost is the buffer's size, not the bytes
	 * written; the lean mode skips it (see struct npu3588). A core whose
	 * streams come from the cache does not write reg at all.
	 */
	for (unsigned c = 0; c < r->ncores && !r->lean; c++) {
		struct r88_core *k = &r->core[c];

		if (!(busy & (1u << c)))
			continue;
		if (hw_prep(r, k, &k->in, WAIT_NS)) {
			fini_inputs(r, busy, c);
			return -1;
		}
		if (k->use_reg && hw_prep(r, k, &k->reg, WAIT_NS)) {
			hw_fini(r, k, &k->in);
			fini_inputs(r, busy, c);
			return -1;
		}
	}

	if (r->prof) {
		double t = now_ms();
		r->pt[0] += t - tq;
		tq = t;
	}
	/* the input, every slice, into every busy core's in at that core's IOVA */
	{
		struct pack_ctx pc = {
			.e = e0, .q1 = q1, .stride = stride, .m = m, .mp = mp,
			.inoff = inoff,
		};
		uint64_t items = e0->w4 ? pack_count_w4(e0) : pack_count(e0);

		for (unsigned c = 0; c < r->ncores; c++)
			if (busy & (1u << c))
				pc.dst[pc.ndst++] = r->core[c].in.map;
		if (e0->w4) {
			if (batched)
				charsiu_parallel_for(pack_items_w4, &pc, items);
			else
				pack_items_w4(&pc, 0, items);
		} else if (diag)
			pack_diag(&pc);
		else if (batched)
			charsiu_parallel_for(pack_items, &pc, items);
		else
			pack_items(&pc, 0, items);
	}
	/*
	 * Each core's tiles, member by member and in each member slice by
	 * slice, over that member's own share: the order the outputs lie in
	 * the core's out, so a later task never writes below an earlier one's
	 * range. Into reg, or under the register cache into a new place in an
	 * arena, kept for the next round with the same key.
	 */
	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *k = &r->core[c];
		uint8_t *rbase = k->reg.map;
		uint64_t rdma = k->reg.dma_address;
		unsigned cm[NPU3588_GROUP_MAX];

		if (!(busy & (1u << c)) || hit[c])
			continue;
		if (r->regcache && !batched) {
			uint64_t adma = 0;
			uint8_t *a = rc_room(r, k, nkc[c], &adma);

			if (a && (r->lean || !hw_prep(r, k, &k->arena[k->narena - 1], WAIT_NS))) {
				fresh[c] = rc_add(k, es, ne, w, h, rkey, nkc[c]);
				if (fresh[c]) {
					rbase = a;
					rdma = adma;
					jt[c] = fresh[c]->tasks;
				} else if (!r->lean) {
					hw_fini(r, k, &k->arena[k->narena - 1]);
				}
			}
		}
		unsigned fall = 0;
		int fdone = 0;
		/* what this core's previous task read: input address, k, w, h, banks */
		struct rk3588_mm last = { 0 };
		int have_last = 0;

		for (unsigned i = 0; i < ne; i++)
			fall += CN(es[i], c);
		for (unsigned i = 0; i < ne; i++)
			cm[i] = 0;
		for (unsigned i = 0; i < ne; i++) {
			const struct r88_ent *e = es[i];
			size_t out_slice = (size_t)mp * CN(e, c) * (e->w4 ? 2 : 4);

			if (!CN(e, c) || fdone)
				continue;
			/*
			 * A diagonal round is one pass over every slice's kernels;
			 * a fused one, one pass over every member's channels from
			 * the first member's place (fuse_ok).
			 */
			fdone = fused;
			for (unsigned s = 0; s < (diag ? 1 : e->ks); s++) {
				unsigned kp = diag ? e->kslice : slice_kp(e, s);
				struct rk3588_mm mm = diag ? diag_mm(e, CN(e, c))
						    : slice_mm(e, s, w, h, fused ? fall : CN(e, c), stream);
				unsigned nt = tile_n(r, &mm), nall = mm.n;

				mm.input_addr = (uint32_t)(k->in.dma_address + inoff[s]);
				mm.weight_addr = (uint32_t)(e->w[c].dma_address +
							    slice_woff(e, c, s));
				mm.output_addr = (uint32_t)(k->out.dma_address + ooff[c][i] +
							    out_slice * s);
				for (unsigned n0 = 0; n0 < nall; n0 += nt) {
					struct rk3588_tile tile = {
						.n0 = n0,
						.n = nall - n0 < nt ? nall - n0 : nt,
						.woff = e->w4 ? (size_t)n0 * kp / 2 : (size_t)n0 * kp,
					};
					struct rk3588_mm sub;
					size_t nw;

					rk3588_tile_mm(&mm, &tile, &sub);
					sub.data_reuse = r->data_reuse && have_last &&
						sub.input_addr == last.input_addr &&
						sub.k == last.k && sub.w == last.w && sub.h == last.h &&
						sub.in_slack == last.in_slack && sub.stream == last.stream &&
						sub.out_i32 == last.out_i32 && sub.w4 == last.w4;
					last = sub;
					have_last = 1;
					r->reuse_tasks += sub.data_reuse;
					r->emitted_tasks++;
					nw = rk3588_emit_matmul(&sub,
								(uint64_t *)(rbase +
									     (size_t)k->ntask * TASK_BYTES),
								TASK_WORDS);
					if (!nw) {
						if (fresh[c]) {
							free(fresh[c]->tasks);
							hw_fini(r, k, &k->arena[k->narena - 1]);
						}
						fini_inputs(r, busy, r->ncores);
						return -1;
					}
					jt[c][k->ntask].regcmd = (uint32_t)(rdma +
									     (size_t)k->ntask * TASK_BYTES);
					jt[c][k->ntask].regcmd_count = (uint32_t)nw;
					k->ntask++;
					mtask[i]++;
					cm[i]++;
				}
			}
		}
		if (fresh[c]) {
			/* the arena goes to the device once, now; later rounds only read it */
			struct r88_rc *x = fresh[c];

			x->ntask = k->ntask;
			for (unsigned i = 0; i < ne; i++)
				x->mtask[i] = cm[i];
			k->nrc++;
			k->rc_next = k->nrc;
			k->arena_used += (size_t)k->ntask * TASK_BYTES;
			hw_fini(r, k, &k->arena[k->narena - 1]);
		}
	}
	if (r->prof) {
		double t = now_ms();
		r->pt[1] += t - tq;
		tq = t;
	}
	fini_inputs(r, busy, r->ncores);
	if (hyb && acc_room(r, es, ne, m))
		return -1;

	/* every job submitted, then every job waited on */
	t0 = now_ms();
	if (r->prof) {
		r->pt[2] += t0 - tq;
		tq = t0;
	}
	for (unsigned c = 0; c < r->ncores && !failed; c++) {
		struct r88_core *k = &r->core[c];
		unsigned nin = 1;

		if (!(busy & (1u << c)))
			continue;
		k->ins[0] = k->in.handle;
		for (unsigned i = 0; i < ne; i++) {
			const struct r88_ent *e = es[i];
			int seen = 0;

			if (!CN(e, c))
				continue;
			/* a slab the CPU wrote goes to the device before its first job */
			if (e->sub[c] && k->slab[e->slab[c]].dirty) {
				hw_fini(r, k, &k->slab[e->slab[c]].bo);
				k->slab[e->slab[c]].dirty = 0;
				r->slab_fini_submit++;
			}
			/* members in one slab share a handle, and a job lists it once */
			for (unsigned j = 1; j < nin; j++)
				seen |= k->ins[j] == e->w[c].handle;
			if (!seen)
				k->ins[nin++] = e->w[c].handle;
		}
		k->outs[0] = k->out.handle;
		k->outs[1] = k->flag.handle;
		k->job.tasks = jt[c];
		k->job.task_count = k->ntask;
		k->job.in_handles = k->ins;
		k->job.in_count = nin;
		k->job.out_handles = k->outs;
		k->job.out_count = r->flagwait ? 2 : 1;
		if (hw_submit(r, k, &k->job, &why)) {
			failed = 1;
			failcore = c;
			break;
		}
		nsub = c + 1;
	}
	if (r->prof) {
		double t = now_ms();
		r->pt[3] += t - tq;
		tq = t;
	}
	for (unsigned i = 0; i < ne; i++) {
		p->es[i] = es[i];
		p->mtask[i] = mtask[i];
		for (unsigned c = 0; c < r->ncores; c++)
			p->ooff[c][i] = ooff[c][i];
	}
	p->e0 = e0;
	p->ne = ne;
	p->m = m;
	p->mp = mp;
	p->busy = busy;
	p->nsub = nsub;
	p->failcore = failcore;
	p->failed = failed;
	p->diag = diag;
	p->batched = batched;
	p->hyb = hyb;
	p->q1 = q1;
	p->stride = stride;
	p->why = why;
	p->t0 = t0;
	p->tq = tq;
	return 0;
}

static int run_job_finish(struct npu3588 *r, struct r88_pend *p)
{
	struct r88_ent *const *es = p->es;
	const struct r88_ent *e0 = p->e0;
	unsigned ne = p->ne, m = p->m, mp = p->mp, busy = p->busy, nsub = p->nsub;
	unsigned failcore = p->failcore, nwaited = 0, ntask = 0;
	unsigned *mtask = p->mtask;
	size_t (*ooff)[NPU3588_GROUP_MAX] = p->ooff;
	int failed = p->failed, diag = p->diag, batched = p->batched, hyb = p->hyb;
	const int8_t *q1 = p->q1;
	const char *why = p->why;
	double t0 = p->t0, tq = p->tq, tw = now_ms();

	/*
	 * The CPU's channels while the cores run theirs. Not after a failed
	 * submit: the call is about to fail as a whole and nothing of it is read.
	 */
	if (hyb && !failed) {
		double tc = now_ms();
		unsigned long rows = cpu_rows(r, es, ne, q1);

		if (rows) {
			r->cpu_rows_done += rows;
			r->cpu_calls++;
		}
		r->cpu_ms += now_ms() - tc;
		if (r->prof)
			tq = now_ms();
	}
	/*
	 * Every core that took a job is waited on, even after another failed,
	 * so no buffer of a running job is handed back. nsub is one past the
	 * last core submitted; nwaited is the mask of cores whose output the
	 * CPU now owns.
	 */
	for (unsigned c = 0; c < nsub; c++) {
		const char *wy = NULL;

		if (!(busy & (1u << c)))
			continue;
		if (hw_wait(r, &r->core[c], &wy)) {
			if (!failed) {
				failed = 1;
				failcore = c;
				why = wy;
			}
			continue;
		}
		nwaited |= 1u << c;
		r->syncb[0] += (double)r->core[c].out.size;
	}
	r->last_wait_ms = now_ms() - tw;
	if (failed) {
		/*
		 * A WAIT THAT TIMES OUT DOES NOT FALL THROUGH, and it does not
		 * retry either: the backend is off from here and every
		 * projection takes the CPU, this one included, and no core's
		 * output of this call is read. On the RK3576 a resubmit loop
		 * after a timeout wedged the board until it was power cycled.
		 */
		for (unsigned c = 0; c < nsub; c++)
			if (nwaited & (1u << c))
				hw_fini(r, &r->core[c], &r->core[c].out);
		r->dead = 1;
		fprintf(stderr, "charsiu: rk3588 NPU job of %u tasks on %s%s failed on core %u "
			"of %u (%s); the NPU is off for the rest of this run, everything is "
			"on the CPU\n", r->core[failcore].ntask, e0->t->name,
			ne > 1 ? " and the rest of its group" : "", failcore,
			r->ncores, why ? why : "the wait for the output timed out");
		return -1;
	}
	r->dev_ms += now_ms() - t0;
	if (r->prof) {
		double t = now_ms(), wt = t - tq;
		unsigned all = 0;

		/* a group's wait is shared out by each member's task count */
		for (unsigned i = 0; i < ne; i++)
			all += mtask[i];
		r->pt[4] += wt;
		for (unsigned i = 0; i < ne; i++) {
			es[i]->pwait += all ? wt * mtask[i] / all : wt / ne;
			es[i]->pcalls++;
			es[i]->ptasks += mtask[i];
		}
		tq = t;
	}
	for (unsigned c = 0; c < r->ncores; c++)
		if (busy & (1u << c)) {
			r->core[c].jobs++;
			r->core[c].tasks_run += r->core[c].ntask;
			ntask += r->core[c].ntask;
		}
	r->ntasks += ntask;
	r->rounds++;
	if (ne > 1) {
		r->grouped++;
		r->gcalls += ne;
	}

	/*
	 * Each channel from the one core that owns it, the slices summed in
	 * slice order; an int32 sum is exact in any order.
	 */
	{
		size_t need = 0;
		struct sum_ctx sc;
		uint64_t items = 0;

		for (unsigned i = 0; i < ne; i++) {
			r->accoff[i] = need;
			need += (size_t)m * es[i]->np;
		}
		if (need > r->acccap) {
			int32_t *na = realloc(r->acc, need * sizeof(*na));

			if (!na) {
				for (unsigned c = 0; c < r->ncores; c++)
					if (busy & (1u << c))
						hw_fini(r, &r->core[c], &r->core[c].out);
				return -1;
			}
			r->acc = na;
			r->acccap = need;
		}
		sc.nseg = 0;
		sc.m = m;
		sc.d1 = batched ? r->d1 : &r->dec_d1;
		/* the diagonal's pixel s of kernel s * cn + j: see diag_ok */
		sc.mp = diag ? e0->ks : mp;
		for (unsigned c = 0; c < r->ncores; c++) {
			if (!(busy & (1u << c)))
				continue;
			for (unsigned i = 0; i < ne; i++) {
				const struct r88_ent *e = es[i];
				unsigned end = e->c0[c] + CN(e, c) < e->n ? e->c0[c] + CN(e, c) : e->n;
				struct sum_seg *g = &sc.seg[sc.nseg];

				if (!CN(e, c) || end <= e->c0[c])
					continue;
				g->e = e;
				g->raw = (const int32_t *)((const uint8_t *)r->core[c].out.map +
							   ooff[c][i]);
				g->slice_words = diag ? (size_t)CN(e, c) * e->ks + 4 : (size_t)mp * CN(e, c);
				g->acc = r->acc + r->accoff[i];
				g->c0 = e->c0[c];
				g->first = items;
				/* int4 always writes Y (w4_item); its slice_words are int16 */
				g->y = r->fuse_now || e->w4 ? r->fys[i] : NULL;
				items += e->w4 ? (end - e->c0[c] + 7) / 8 : (end - e->c0[c] + 3) / 4;
				sc.nseg++;
			}
		}
		/*
		 * A batched call, or a decode call as wide as the head
		 * (CHARSIU_NPU3588_HOST_POOL, see struct npu3588), fans the items
		 * over the pool: each writes only its own channels of acc.
		 */
		if (batched || (r->hostpool && items >= HOST_POOL_ITEMS))
			charsiu_parallel_for(sum_items, &sc, items);
		else
			sum_items(&sc, 0, items);
		/*
		 * An int4 member's uncertified channels (ent_pack): the NPU had
		 * zero codes there, so their Y is recomputed here, every row,
		 * whichever side of the CPU share they fell on (the CPU share's
		 * answer is this same expression, so writing it twice is exact).
		 */
		for (unsigned i = 0; i < ne; i++) {
			const struct r88_ent *e = es[i];

			if (!e->w4 || !e->nbad)
				continue;
			for (unsigned y = 0; y < m; y++) {
				const int8_t *row = q1 + (size_t)y * p->stride;
				float d = batched ? r->d1[y] : r->dec_d1;
				float *yr = r->fys[i] + (size_t)y * e->n;

				for (unsigned j = 0; j < e->nbad; j++)
					yr[e->bad[j]] = w4_cpu_channel(e, e->bad[j], row, d, r->hyb_dot);
			}
		}
		for (unsigned c = 0; c < r->ncores && !r->lean; c++)
			if (busy & (1u << c))
				hw_fini(r, &r->core[c], &r->core[c].out);
	}
	if (r->prof)
		r->pt[5] += now_ms() - tq;
	return 0;
}

#undef CN

static int run_job_on(struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
		      const int8_t *q1, size_t stride, unsigned m, int batched)
{
	struct r88_pend p;

	if (run_job_start(r, es, ne, q1, stride, m, batched, &p))
		return -1;
	return run_job_finish(r, &p);
}

/*
 * npu_matvec's dequant for int8 with one scale a row, expression for
 * expression: acc starts at 0.0 and takes part * scale, y is acc * ad in
 * double, then float.
 */
/*
 * Outputs o0 .. o1 - 1 of one row: y = (float)((0.0 + (double)dot * scale) * ad).
 * The vector arm does the same double operations in the same order (SCVTF is
 * exact for an int32, FCVTN rounds to nearest like the cast), so every output
 * has the bits the scalar loop gives it, the sign of a zero included.
 */
static unsigned deq_span(const int32_t *dot, const float *scale, float ad, float *y,
			 unsigned o0, unsigned o1)
{
	unsigned o = o0;
#if defined(__aarch64__)
	if (!r88_neon)
		return o;
	for (; o + 4 <= o1; o += 4)
		deq4(vld1q_s32(dot + o), scale + o, ad, y + o);
#else
	(void)dot; (void)scale; (void)ad; (void)y; (void)o1;
#endif
	return o;
}

static void dequant_row(const struct r88_ent *e, const int32_t *dot, float ad, float *y)
{
	const struct npu_tensor *t = e->t;

	for (unsigned o = deq_span(dot, t->scale, ad, y, 0, e->n); o < e->n; o++) {
		double acc = 0.0;
		double part = (double)dot[o];

		acc += part * t->scale[o];
		y[o] = (float)(acc * ad);
	}
}

/*
 * dequant_row over one chunk of a wide decode output (CHARSIU_NPU3588_HOST_POOL):
 * output o is the same expression whichever thread computes it.
 */
#define DEQ1_CHUNK 2048u

struct deq1_ctx {
	const struct r88_ent *e;
	const int32_t *dot;
	float ad;
	float *y;
};

static void deq1_items(void *v, uint64_t i0, uint64_t n)
{
	const struct deq1_ctx *c = v;
	const struct npu_tensor *t = c->e->t;
	uint64_t o0 = i0 * DEQ1_CHUNK, o1 = (i0 + n) * DEQ1_CHUNK;

	if (o1 > c->e->n)
		o1 = c->e->n;
	for (uint64_t o = deq_span(c->dot, t->scale, c->ad, c->y, (unsigned)o0, (unsigned)o1);
	     o < o1; o++) {
		double acc = 0.0;
		double part = (double)c->dot[o];

		acc += part * t->scale[o];
		c->y[o] = (float)(acc * c->ad);
	}
}

/*
 * A ROUND IS IN FLIGHT (npu3588_group_begin without its _end): every other
 * entry refuses, which sends its caller to the CPU -- the same bits, since a
 * refused call is recomputed exactly as the CPU would -- and leaves the
 * in-flight job its buffers. The prompt pipeline never calls one in between;
 * pend_refused counts it if anything ever does.
 */
static int pend_busy(struct npu3588 *r)
{
	if (!r->pend_on)
		return 0;
	r->pend_refused++;
	return 1;
}

int npu3588_matvec(struct npu3588 *r, const struct npu_tensor *t,
		   const struct charsiu_act *a, float *y)
{
	struct r88_ent *e;

	if (!r || r->dead || !a || !a->q1_valid || pend_busy(r))
		return -1;
	e = ent_get(r, t);
	if (!e || a->n != (int)e->k) {
		r->refused++;
		return -1;
	}
	/*
	 * THE HEAD'S SUMS AND DEQUANT AS ONE PASS (CHARSIU_NPU3588_FUSE_DEQ,
	 * as a batched call has them). A call as wide as the head already sums
	 * on the pool (HOST_POOL), and at one K slice that "sum" is a copy of
	 * the output into acc, which a second pool pass then read back to
	 * dequantise. Fused, each group of four goes from the output through
	 * deq_span's expression straight into y: the same operations in the
	 * same order, so the same bits, one pool dispatch and one 600 KB copy
	 * fewer a token on Qwen3. A narrow call keeps its two serial passes.
	 */
	/*
	 * NOT WITH A CPU SHARE (CHARSIU_NPU3588_CPU_FRAC): the CPU's channels
	 * land in acc, which only the two-pass path reads, so a fused call
	 * would dequantise the NPU's channels and leave the CPU's as garbage.
	 * The head shares at CPU_FRAC_HEAD, and a layer as wide as 16384..32768
	 * (a 7B's ffn) at CPU_FRAC, whose default is not 0.
	 */
	r->fuse_now = r->fuse_deq && r->hostpool && e->n >= HOST_POOL_ITEMS * 4 &&
		      npu_out8_mode() <= 0 &&
		      (e->n > CPU_HEAD_N ? r->cpu_frac_head : r->cpu_frac) <= 0.0;
	r->fys[0] = y;
	r->dec_d1 = a->d1;
	if (run_job(r, &e, 1, a->q1, 0, 1, 0)) {
		r->fuse_now = 0;
		r->refused++;
		return -1;
	}
	if (r->fuse_now || e->w4) {
		/* y is written (an int4 round always writes it, w4_item) */
	} else if (r->hostpool && e->n >= HOST_POOL_ITEMS * 4) {
		struct deq1_ctx dc = { e, r->acc, a->d1, y };

		charsiu_parallel_for(deq1_items, &dc, (e->n + DEQ1_CHUNK - 1) / DEQ1_CHUNK);
	} else {
		dequant_row(e, r->acc, a->d1, y);
	}
	r->fuse_now = 0;
	r->calls++;
	r->rows++;
	return 0;
}

/*
 * The members this backend takes, in es and their places in idx; a refused
 * one, or one whose k is not the input's k, is left out (the caller computes
 * it). Returns how many were taken.
 */
static unsigned group_take(struct npu3588 *r, const struct npu_tensor *const *ts,
			   unsigned n, int k, struct r88_ent **es, unsigned *idx)
{
	unsigned ne = 0;

	for (unsigned i = 0; i < n; i++) {
		struct r88_ent *e = ent_get(r, ts[i]);

		if (!e || (int)e->k != k)
			continue;
		es[ne] = e;
		idx[ne++] = i;
	}
	return ne;
}

unsigned npu3588_matvec_group(struct npu3588 *r, const struct npu_tensor *const *ts,
			      unsigned n, const struct charsiu_act *a, float *const *ys)
{
	struct r88_ent *es[NPU3588_GROUP_MAX];
	unsigned idx[NPU3588_GROUP_MAX], ne, done = 0;

	if (!r || r->dead || !a || !a->q1_valid || !n || n > NPU3588_GROUP_MAX ||
	    pend_busy(r))
		return 0;
	ne = group_take(r, ts, n, a->n, es, idx);
	if (!ne)
		return 0;
	r->dec_d1 = a->d1;
	/*
	 * A round is one width (run_job_start), so a group that mixes int4 and
	 * int8 members (CHARSIU_NPU3588_W4 with CHARSIU_NPU_INT8_LAYERS naming
	 * some of q/k/v or gate/up) is two rounds: the first member's width,
	 * then the other. Each member's bits are its own either way.
	 */
	for (unsigned pass = 0; pass < 2; pass++) {
		struct r88_ent *ps[NPU3588_GROUP_MAX];
		unsigned pi[NPU3588_GROUP_MAX], np = 0;

		for (unsigned j = 0; j < ne; j++)
			if (es[j]->w4 == (es[0]->w4 ^ pass)) {
				ps[np] = es[j];
				pi[np++] = idx[j];
			}
		if (!np)
			continue;
		r->w4_split_rounds += pass;
		for (unsigned j = 0; j < np; j++)
			r->fys[j] = ys[pi[j]];
		if (run_job(r, ps, np, a->q1, 0, 1, 0)) {
			r->refused += np;
			continue;
		}
		for (unsigned j = 0; j < np; j++) {
			if (!ps[j]->w4)
				dequant_row(ps[j], r->acc + r->accoff[j], a->d1, ys[pi[j]]);
			done |= 1u << pi[j];
		}
		r->calls += np;
		r->rows += np;
	}
	return done;
}

/* room for NPU3588_MMAX rows of q1 at stride, and their d1; 0 on success */
static int q1_room(struct npu3588 *r, size_t stride)
{
	if ((size_t)NPU3588_MMAX * stride > r->q1cap) {
		int8_t *nq = realloc(r->q1, (size_t)NPU3588_MMAX * stride);
		float *nd = realloc(r->d1, NPU3588_MMAX * sizeof(*nd));

		if (nq) r->q1 = nq;
		if (nd) r->d1 = nd;
		if (!nq || !nd)
			return -1;
		r->q1cap = (size_t)NPU3588_MMAX * stride;
	}
	return 0;
}

/*
 * Rows r0 .. r0 + mc of X, each quantised alone, exactly as llama.c's matvec
 * would: one item a row, each writing only its own q1 row and d1, so the rows
 * fan over the pool.
 */
struct q1_ctx {
	struct npu3588 *r;
	const float *X;
	unsigned k, r0;
	size_t stride;
};

static void q1_items(void *v, uint64_t i0, uint64_t n)
{
	const struct q1_ctx *c = v;

	for (uint64_t y = i0; y < i0 + n; y++) {
		struct charsiu_act a;

		memset(&a, 0, sizeof(a));
		a.f = c->X + (size_t)(c->r0 + y) * c->k;
		a.n = (int)c->k;
		a.nb = (int)((c->k + 31) / 32);
		a.q1 = c->r->q1 + (size_t)y * c->stride;
		a.npu_ok = 1;
		charsiu_act_q1(&a);
		c->r->d1[y] = a.d1;
	}
}

static void q1_rows(struct npu3588 *r, const float *X, unsigned k, size_t stride,
		    unsigned r0, unsigned mc)
{
	struct q1_ctx c = { r, X, k, r0, stride };

	charsiu_parallel_for(q1_items, &c, mc);
}

/*
 * The dequant of a batched round, member j's row y one item: each writes its
 * own row of its own Y. npu_quantise_output (CHARSIU_NPU_OUT8 > 0) updates the
 * tensor's running statistics, which depend on the order of the rows, so with
 * it on the rows go one after another, as before.
 */
struct deq_ctx {
	struct npu3588 *r;
	struct r88_ent *const *es;
	float *const *ys;        /* member j's Y, already at row r0 */
	unsigned mc, mode;
};

static void deq_items(void *v, uint64_t i0, uint64_t n)
{
	const struct deq_ctx *c = v;

	for (uint64_t it = i0; it < i0 + n; it++) {
		unsigned j = (unsigned)(it / c->mc), y = (unsigned)(it % c->mc);
		const struct r88_ent *e = c->es[j];
		float *yr = c->ys[j] + (size_t)y * e->n;

		/* an int4 round wrote Y itself (w4_item), and OUT8 refuses int4 */
		if (e->w4)
			continue;
		dequant_row(e, c->r->acc + c->r->accoff[j] + (size_t)y * e->np,
			    c->r->d1[y], yr);
		npu_quantise_output((struct npu_tensor *)e->t, yr, e->n, (int)c->mode,
				    c->r->d1[y]);
	}
}

static void deq_rows(struct npu3588 *r, struct r88_ent *const *es, unsigned ne,
		     float *const *ys, unsigned mc)
{
	int mode = npu_out8_mode();
	struct deq_ctx c = { r, es, ys, mc, mode > 0 ? (unsigned)mode : 0 };

	if (mode > 0)
		deq_items(&c, 0, (uint64_t)ne * mc);
	else
		charsiu_parallel_for(deq_items, &c, (uint64_t)ne * mc);
}

int npu3588_matmul(struct npu3588 *r, const struct npu_tensor *t,
		   const float *X, unsigned m, float *Y)
{
	struct r88_ent *e;
	size_t stride;

	if (!r || r->dead || !m || pend_busy(r))
		return -1;
	e = ent_get(r, t);
	if (!e) {
		r->refused++;
		return -1;
	}
	/* charsiu_act_q1 writes nb * 32 codes a row */
	stride = ALIGN_UP((size_t)e->k, 32);
	if (q1_room(r, stride)) {
		r->refused++;
		return -1;
	}
	/*
	 * All of it or none of it: a chunk that fails leaves Y to the caller,
	 * whose fallback recomputes every row, so a half-written Y is never
	 * read as an answer.
	 */
	for (unsigned r0 = 0; r0 < m; r0 += r->mmax) {
		unsigned mc = m - r0 < r->mmax ? m - r0 : r->mmax;
		float *yr = Y + (size_t)r0 * e->n;

		q1_rows(r, X, e->k, stride, r0, mc);
		r->fuse_now = r->fuse_deq && npu_out8_mode() <= 0;
		r->fys[0] = yr;
		if (run_job(r, &e, 1, r->q1, stride, mc, 1)) {
			r->fuse_now = 0;
			r->refused++;
			return -1;
		}
		if (!r->fuse_now)
			deq_rows(r, &e, 1, &yr, mc);
		r->fuse_now = 0;
		r->rows += mc;
	}
	r->calls++;
	return 0;
}

unsigned npu3588_matmul_group(struct npu3588 *r, const struct npu_tensor *const *ts,
			      unsigned n, const float *X, unsigned m, float *const *Ys)
{
	struct r88_ent *es[NPU3588_GROUP_MAX];
	unsigned idx[NPU3588_GROUP_MAX], ne, done = 0;
	size_t stride;

	if (!r || r->dead || !m || !n || n > NPU3588_GROUP_MAX || !ts[0] ||
	    pend_busy(r))
		return 0;
	/* X is m rows of ts[0]->k: a member of another k is left out */
	ne = group_take(r, ts, n, (int)ts[0]->k, es, idx);
	if (!ne)
		return 0;
	stride = ALIGN_UP((size_t)es[0]->k, 32);
	if (q1_room(r, stride))
		return 0;
	/*
	 * All of it or none of it, as npu3588_matmul: the caller redoes every
	 * member. A group of two widths is two rounds a chunk, as in
	 * npu3588_matvec_group.
	 */
	for (unsigned r0 = 0; r0 < m; r0 += r->mmax) {
		unsigned mc = m - r0 < r->mmax ? m - r0 : r->mmax;

		q1_rows(r, X, es[0]->k, stride, r0, mc);
		for (unsigned pass = 0; pass < 2; pass++) {
			struct r88_ent *ps[NPU3588_GROUP_MAX];
			float *yr[NPU3588_GROUP_MAX];
			unsigned np = 0;

			for (unsigned j = 0; j < ne; j++)
				if (es[j]->w4 == (es[0]->w4 ^ pass)) {
					ps[np] = es[j];
					yr[np] = r->fys[np] = Ys[idx[j]] + (size_t)r0 * es[j]->n;
					np++;
				}
			if (!np)
				continue;
			r->w4_split_rounds += pass;
			r->fuse_now = r->fuse_deq && npu_out8_mode() <= 0;
			if (run_job(r, ps, np, r->q1, stride, mc, 1)) {
				r->fuse_now = 0;
				r->refused += ne;
				return 0;
			}
			if (!r->fuse_now)
				deq_rows(r, ps, np, yr, mc);
			r->fuse_now = 0;
		}
		r->rows += (unsigned long)mc * ne;
	}
	for (unsigned j = 0; j < ne; j++)
		done |= 1u << idx[j];
	r->calls += ne;
	return done;
}

/*
 * npu3588_matmul_group's round, split so the CPU can work while the device
 * runs it: _begin quantises the m rows, packs them and submits; _end waits,
 * sums and dequantises into the Ys _begin was given. m is one job's rows at
 * most (npu3588_rows_a_job), so a begin is exactly one round of the call
 * npu3588_matmul_group would make for these rows, and the outputs are its
 * bits. One round in flight at a time; X may be overwritten after _begin,
 * the Ys may not be read before _end.
 *
 * _begin returns the mask of members taken (as npu3588_matmul_group), 0 for
 * none -- nothing in flight, nothing written, the caller computes them. _end
 * returns 0 when every taken member's Y is written, and -1 when the round
 * failed: the backend is then off (r->dead) and the caller recomputes every
 * member it had handed over.
 */
unsigned npu3588_group_begin(struct npu3588 *r, const struct npu_tensor *const *ts,
			     unsigned n, const float *X, unsigned m, float *const *Ys)
{
	struct r88_ent *es[NPU3588_GROUP_MAX];
	unsigned idx[NPU3588_GROUP_MAX], ne, done = 0;
	size_t stride;
	double t0 = now_ms();

	if (!r || r->dead || r->pend_on || !m || m > r->mmax || !n ||
	    n > NPU3588_GROUP_MAX || !ts[0])
		return 0;
	if (!r->pend && !(r->pend = calloc(1, sizeof(*r->pend))))
		return 0;
	ne = group_take(r, ts, n, (int)ts[0]->k, es, idx);
	/*
	 * One round in flight, and a round is one width: the members of the
	 * first one's width go, the others are left to the caller (which
	 * computes them on the CPU while this round runs).
	 */
	{
		unsigned keep = 0;

		for (unsigned j = 0; j < ne; j++)
			if (es[j]->w4 == es[0]->w4) {
				es[keep] = es[j];
				idx[keep++] = idx[j];
			}
		ne = keep;
	}
	if (!ne)
		return 0;
	stride = ALIGN_UP((size_t)es[0]->k, 32);
	if (q1_room(r, stride))
		return 0;
	q1_rows(r, X, es[0]->k, stride, 0, m);
	for (unsigned j = 0; j < ne; j++)
		r->pend_ys[j] = r->fys[j] = Ys[idx[j]];
	r->fuse_now = r->fuse_deq && npu_out8_mode() <= 0;
	sets_enter(r, es, ne, m, 1, &r->pend_sets);
	if (run_job_start(r, es, ne, r->q1, stride, m, 1, r->pend)) {
		sets_leave(r, &r->pend_sets);
		r->fuse_now = 0;
		r->refused += ne;
		return 0;
	}
	for (unsigned j = 0; j < ne; j++)
		done |= 1u << idx[j];
	r->pend_on = 1;
	r->pend_fuse = r->fuse_now;
	r->pend_mc = m;
	r->pend_done = done;
	r->async_ms += now_ms() - t0;
	return done;
}

int npu3588_group_end(struct npu3588 *r)
{
	unsigned ne, mc;
	double t0 = now_ms();
	int rc;

	if (!r || !r->pend_on)
		return -1;
	r->pend_on = 0;
	ne = r->pend->ne;
	mc = r->pend_mc;
	rc = run_job_finish(r, r->pend);
	sets_leave(r, &r->pend_sets);
	if (rc) {
		r->fuse_now = 0;
		r->refused += ne;
		return -1;
	}
	if (!r->pend_fuse)
		deq_rows(r, r->pend->es, ne, r->pend_ys, mc);
	r->fuse_now = 0;
	r->rows += (unsigned long)mc * ne;
	r->calls += ne;
	r->async_jobs++;
	r->async_wait_ms += r->last_wait_ms;
	r->async_ms += now_ms() - t0;
	return 0;
}

int npu3588_prepare(struct npu3588 *r, const struct npu_tensor *t)
{
	unsigned before;
	double t0;

	if (!r || r->dead || !t || pend_busy(r))
		return -1;
	before = (unsigned)r->packed;
	t0 = now_ms();
	if (!ent_get(r, t))
		return -1;
	if (r->packed != before) {
		r->packed_open++;
		r->pack_open_ms += now_ms() - t0;
	}
	return 0;
}

void npu3588_flush(struct npu3588 *r)
{
	/* CHARSIU_NPU3588_SLAB_FLUSH=0 is the control: slabs given at a submit, as before */
	if (!r || r->dead || !charsiu_env_flag("CHARSIU_NPU3588_SLAB_FLUSH", 1))
		return;
	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *k = &r->core[c];

		for (unsigned i = 0; i < k->nslab; i++) {
			if (!k->slab[i].dirty)
				continue;
			hw_fini(r, k, &k->slab[i].bo);
			k->slab[i].dirty = 0;
			r->slab_fini_flush++;
		}
	}
}

unsigned npu3588_rows_a_job(const struct npu3588 *r)
{
	return r ? r->mmax : NPU3588_MMAX;
}

void npu3588_get_knobs(const struct npu3588 *r, struct npu3588_knobs *k)
{
	memset(k, 0, sizeof(*k));
	if (!r)
		return;
	k->stream = r->stream;
	k->stream_nt = r->stream_nt;
	k->dec_h = r->dec_h;
	k->kslice = r->kslice;
	k->rows = r->mmax;
	k->regcache = r->regcache;
	k->flagwait = r->flagwait;
	k->kdiag = r->kdiag;
	k->hostpool = r->hostpool;
	k->fuse = r->fuse;
	k->stream_rows = r->stream_rows;
}

void npu3588_count_tokens(struct npu3588 *r, unsigned long n)
{
	if (r)
		r->tokens += n;
}

/* ---- attention in fp16 (CHARSIU_NPU3588_ATTN) ----------------------------- */

/*
 * ONE LAYER OF A CHUNK'S ATTENTION ON THE NPU, IN fp16, THE WAY THE VENDOR
 * RUNS IT. Two rounds a row block, each one job a core over its share of the
 * heads (core c takes heads [c H / ncores, (c + 1) H / ncores)):
 *
 *   scores   head h: X = its q rows (Mp x hd), W = its kv head's keys (N =
 *            Tp positions, K = hd), Y = Mp x Tp fp32
 *   softmax  on the CPU pool, in place over [0, pos] of each row, scaled
 *            first, into fp16 probabilities laid out as the next input
 *   values   head h: X = those probabilities (Mp x Tp), W = its kv head's
 *            values transposed (N = hd, K = Tp), Y = Mp x hd fp32 -> out
 *
 * Tp is T = pos0 + m rounded up to 32 (the values' K), Mp the rows rounded up
 * to 4 (the fp16 arm's M; rocket-userspace: height 1 mis-computes). The
 * probabilities past a row's position are written as zero, so the padded
 * keys and values meet only zeros. Keys and values are packed from the float
 * cache once a call, the same bytes for every core.
 *
 * NOT BIT EXACT AGAINST THE CPU, AND NOT MEANT TO BE: the CPU carries the
 * whole of attention in fp32, this rounds q, k, v and the probabilities to
 * fp16. Tokens may differ where two logits are close; the measure is the ppl
 * on a fixed corpus, not the text hash. A shape that does not fit the CBUF
 * (both fp16 rules, rk3588_f16_fits) at four rows a block is refused and the
 * caller runs the CPU arm; so is a window layer.
 */

#define ATTN_HMAX 64

static uint16_t a_f2h(float f)
{
	__fp16 h = (__fp16)f;
	uint16_t u;

	memcpy(&u, &h, sizeof(u));
	return u;
}

static void a_f2h_n(const float *src, uint16_t *dst, unsigned n)
{
	unsigned i = 0;
#if defined(__aarch64__)
	for (; i + 4 <= n; i += 4)
		vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
#endif
	for (; i < n; i++)
		dst[i] = a_f2h(src[i]);
}

static int a_fits(unsigned h, unsigned k, unsigned n)
{
	struct rk3588_mm t = { .w = 1, .h = h, .k = k, .n = n, .f16 = 1 };

	return rk3588_f16_fits(&t);
}

struct a_core {
	unsigned h0, h1;                 /* its heads */
};

struct a_ctx {
	struct npu3588 *r;
	const struct npu3588_attn_job *a;
	struct a_core ac[NPU3588_CORES_MAX];
	unsigned Mp, Tp, rb, mb, gqa;
	const uint16_t *kpack, *vpack;  /* every kv head, packed once */
};

static unsigned a_core_of(const struct a_ctx *x, unsigned h)
{
	for (unsigned c = 0; c < x->r->ncores; c++)
		if (h >= x->ac[c].h0 && h < x->ac[c].h1)
			return c;
	return 0;
}

/* q rows of one head into the C2 = 8 cube, rows past mb zero */
static void a_pack_q(void *v, uint64_t i0, uint64_t n)
{
	const struct a_ctx *x = v;
	const struct npu3588_attn_job *a = x->a;
	unsigned hd = a->hd, Mp = x->Mp;
	float row[512];

	for (uint64_t h = i0; h < i0 + n; h++) {
		unsigned c = a_core_of(x, (unsigned)h), j = (unsigned)h - x->ac[c].h0;
		uint16_t *dst = (uint16_t *)x->r->core[c].ain[0].map + (size_t)j * Mp * hd;

		for (unsigned y = 0; y < Mp; y++) {
			uint16_t hrow[512];

			if (y < x->mb) {
				memcpy(row, a->q + (size_t)(x->rb + y) * a->qstride + (size_t)h * hd,
				       hd * sizeof(float));
				a_f2h_n(row, hrow, hd);
			} else {
				memset(hrow, 0, hd * 2);
			}
			for (unsigned cc = 0; cc < hd; cc++)
				dst[((size_t)(cc / 8) * Mp + y) * 8 + cc % 8] = hrow[cc];
		}
	}
}

/* one (head, row) of the softmax: fp32 scores in, fp16 probabilities out */
static void a_soft(void *v, uint64_t i0, uint64_t n)
{
	const struct a_ctx *x = v;
	const struct npu3588_attn_job *a = x->a;
	unsigned Mp = x->Mp, Tp = x->Tp;
	float e[4096];

	for (uint64_t it = i0; it < i0 + n; it++) {
		unsigned h = (unsigned)(it / Mp), y = (unsigned)(it % Mp);
		unsigned c = a_core_of(x, h), j = h - x->ac[c].h0;
		const float *S = (const float *)x->r->core[c].aout[0].map + (size_t)j * Mp * Tp;
		uint16_t *P = (uint16_t *)x->r->core[c].ain[1].map + (size_t)j * Mp * Tp;
		int pos = a->pos0 + (int)(x->rb + y);
		float mx = -3.0e38f, sum = 0.0f, inv;

		if (y >= x->mb) {
			for (unsigned t = 0; t < Tp; t++)
				P[((size_t)(t / 8) * Mp + y) * 8 + t % 8] = 0;
			continue;
		}
		/* score (y, t) is at ((t / 4) * Mp + y) * 4 + t % 4 */
		for (int t = 0; t <= pos; t++) {
			e[t] = S[((size_t)(t / 4) * Mp + y) * 4 + t % 4] * a->scale;
			if (e[t] > mx)
				mx = e[t];
		}
		for (int t = 0; t <= pos; t++) {
			e[t] = expf(e[t] - mx);
			sum += e[t];
		}
		inv = 1.0f / sum;
		for (unsigned t = 0; t < Tp; t++)
			P[((size_t)(t / 8) * Mp + y) * 8 + t % 8] =
				(int)t <= pos ? a_f2h(e[t] * inv) : 0;
	}
}

/* one head's output rows back into out */
static void a_unpack(void *v, uint64_t i0, uint64_t n)
{
	const struct a_ctx *x = v;
	const struct npu3588_attn_job *a = x->a;
	unsigned Mp = x->Mp, hd = a->hd;

	for (uint64_t h = i0; h < i0 + n; h++) {
		unsigned c = a_core_of(x, (unsigned)h), j = (unsigned)h - x->ac[c].h0;
		const float *O = (const float *)x->r->core[c].aout[1].map + (size_t)j * Mp * hd;

		for (unsigned y = 0; y < x->mb; y++) {
			float *dst = a->out + (size_t)(x->rb + y) * a->ostride + (size_t)h * hd;

			for (unsigned d = 0; d < hd; d++)
				dst[d] = O[((size_t)(d / 4) * Mp + y) * 4 + d % 4];
		}
	}
}

/* phase p's job on every busy core: emit, submit; 0 on success */
static int a_submit(struct a_ctx *x, unsigned p, const char **why)
{
	struct npu3588 *r = x->r;
	const struct npu3588_attn_job *a = x->a;
	unsigned Mp = x->Mp, Tp = x->Tp, hd = a->hd;

	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *k = &r->core[c];
		unsigned nh = x->ac[c].h1 - x->ac[c].h0;

		if (!nh)
			continue;
		for (unsigned j = 0; j < nh; j++) {
			unsigned h = x->ac[c].h0 + j, g = h / x->gqa;
			struct rk3588_mm mm = { .w = 1, .h = Mp, .f16 = 1 };
			size_t nw;

			if (p == 0) {
				mm.k = hd; mm.n = Tp;
				mm.input_addr = (uint32_t)(k->ain[0].dma_address + (size_t)j * Mp * hd * 2);
				mm.weight_addr = (uint32_t)(k->aw[0].dma_address + (size_t)g * Tp * hd * 2);
				mm.output_addr = (uint32_t)(k->aout[0].dma_address + (size_t)j * Mp * Tp * 4);
			} else {
				mm.k = Tp; mm.n = hd;
				mm.input_addr = (uint32_t)(k->ain[1].dma_address + (size_t)j * Mp * Tp * 2);
				mm.weight_addr = (uint32_t)(k->aw[1].dma_address + (size_t)g * hd * Tp * 2);
				mm.output_addr = (uint32_t)(k->aout[1].dma_address + (size_t)j * Mp * hd * 4);
			}
			nw = rk3588_emit_matmul(&mm, (uint64_t *)((uint8_t *)k->areg[p].map +
								   (size_t)j * TASK_BYTES), TASK_WORDS);
			if (!nw) {
				*why = "the fp16 emitter refused an attention shape";
				return -1;
			}
			k->atask[p][j].regcmd = (uint32_t)(k->areg[p].dma_address + (size_t)j * TASK_BYTES);
			k->atask[p][j].regcmd_count = (uint32_t)nw;
		}
		hw_fini(r, k, &k->areg[p]);
		hw_fini(r, k, &k->ain[p]);
		k->ains[p][0] = k->ain[p].handle;
		k->ains[p][1] = k->aw[p].handle;
		k->aouts[p][0] = k->aout[p].handle;
		k->ajob[p] = (struct charsiu_joblist){
			.tasks = k->atask[p], .task_count = nh,
			.in_handles = k->ains[p], .in_count = 2,
			.out_handles = k->aouts[p], .out_count = 1,
		};
		if (hw_submit(r, k, &k->ajob[p], why))
			return -1;
	}
	return 0;
}

/* phase p's outputs: wait, and CPU ownership; inputs back to the CPU */
static int a_wait(struct a_ctx *x, unsigned p, const char **why)
{
	struct npu3588 *r = x->r;
	int bad = 0;

	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *k = &r->core[c];

		if (x->ac[c].h1 == x->ac[c].h0)
			continue;
#ifdef CHARSIU_RK3588_SIM
		if (r->sim) {
			if (hw_wait(r, k, why))
				bad = 1;
		} else
#endif
		if (charsiu_bo_prep(k->dev, &k->aout[p], WAIT_NS)) {
			*why = "the wait for an attention output timed out";
			bad = 1;
		}
		/* the next writes to in and reg are the CPU's */
		hw_prep(r, k, &k->ain[p], WAIT_NS);
		hw_prep(r, k, &k->areg[p], WAIT_NS);
	}
	return bad ? -1 : 0;
}

static int a_grow(struct npu3588 *r, struct r88_core *k, struct charsiu_bo *bo, size_t need)
{
	int fresh = !bo->handle || bo->size < need;

	if (grow(r, k, bo, need))
		return -1;
	/* a new buffer starts device side: take it for the CPU */
	if (fresh)
		hw_prep(r, k, bo, WAIT_NS);
	return 0;
}

int npu3588_attn_on(const struct npu3588 *r)
{
	return r && !r->dead && r->attn;
}

int npu3588_attn(struct npu3588 *r, const struct npu3588_attn_job *a)
{
	struct a_ctx x = { 0 };
	unsigned H, hd, T, Tp, Mp, nkv, gqa;
	uint16_t *kp = NULL, *vp = NULL;
	const char *why = NULL;
	double t0 = now_ms();
	int rc = -1;

	if (!npu3588_attn_on(r) || !a || !a->m || pend_busy(r))
		return -1;
	H = a->n_head; hd = a->hd; nkv = a->nkv;
	T = (unsigned)a->pos0 + a->m;
	Tp = ALIGN_UP(T, 32u);
	gqa = nkv ? H / nkv : 0;
	if (!gqa || H % nkv || hd % 32 || hd > 512 || Tp > 4096 || H > ATTN_HMAX * r->ncores) {
		r->attn_refused++;
		return -1;
	}
	/* the largest row block both rounds take, a multiple of 4 */
	Mp = ALIGN_UP(a->m, 4u);
	while (Mp > 4 && !(a_fits(Mp, hd, Tp) && a_fits(Mp, Tp, hd)))
		Mp -= 4;
	if (!a_fits(Mp, hd, Tp) || !a_fits(Mp, Tp, hd)) {
		r->attn_refused++;
		return -1;
	}
	x.r = r; x.a = a; x.Tp = Tp; x.Mp = Mp; x.gqa = gqa;
	for (unsigned c = 0; c < r->ncores; c++) {
		x.ac[c].h0 = c * H / r->ncores;
		x.ac[c].h1 = (c + 1) * H / r->ncores;
		if (x.ac[c].h1 - x.ac[c].h0 > ATTN_HMAX) {
			r->attn_refused++;
			return -1;
		}
	}

	/* keys (N = Tp, K = hd) and values transposed (N = hd, K = Tp), every kv head */
	double tp = now_ms();
#define APT(i) do { double t_ = now_ms(); r->attn_pt[i] += t_ - tp; tp = t_; } while (0)

	kp = calloc((size_t)nkv * Tp * hd, 2);
	vp = calloc((size_t)nkv * hd * Tp, 2);
	if (!kp || !vp)
		goto out;
	for (unsigned g = 0; g < nkv; g++) {
		struct rk3588_mm km = { .w = 1, .h = 4, .k = hd, .n = Tp, .f16 = 1 };
		struct rk3588_mm vm = { .w = 1, .h = 4, .k = Tp, .n = hd, .f16 = 1 };
		uint16_t *K = calloc((size_t)Tp * hd, 2), *V = calloc((size_t)hd * Tp, 2);

		if (!K || !V) {
			free(K); free(V);
			goto out;
		}
		for (unsigned t = 0; t < T; t++) {
			const float *kr = a->k + (size_t)t * a->kvt + (size_t)g * a->kvh;
			const float *vr = a->v + (size_t)t * a->kvt + (size_t)g * a->kvh;

			a_f2h_n(kr, K + (size_t)t * hd, hd);
			for (unsigned d = 0; d < hd; d++)
				V[(size_t)d * Tp + t] = a_f2h(vr[d]);
		}
		rk3588_pack_weights_f16(&km, K, kp + (size_t)g * Tp * hd);
		rk3588_pack_weights_f16(&vm, V, vp + (size_t)g * hd * Tp);
		free(K); free(V);
	}
	APT(0);
	for (unsigned c = 0; c < r->ncores; c++) {
		struct r88_core *k = &r->core[c];
		size_t nh = x.ac[c].h1 - x.ac[c].h0;

		if (!nh)
			continue;
		if (a_grow(r, k, &k->ain[0], nh * Mp * hd * 2) ||
		    a_grow(r, k, &k->aw[0], (size_t)nkv * Tp * hd * 2) ||
		    a_grow(r, k, &k->aout[0], nh * Mp * Tp * 4) ||
		    a_grow(r, k, &k->areg[0], nh * TASK_BYTES) ||
		    a_grow(r, k, &k->ain[1], nh * Mp * Tp * 2) ||
		    a_grow(r, k, &k->aw[1], (size_t)nkv * hd * Tp * 2) ||
		    a_grow(r, k, &k->aout[1], nh * Mp * hd * 4) ||
		    a_grow(r, k, &k->areg[1], nh * TASK_BYTES))
			goto out;
		hw_prep(r, k, &k->aw[0], WAIT_NS);
		memcpy(k->aw[0].map, kp, (size_t)nkv * Tp * hd * 2);
		hw_fini(r, k, &k->aw[0]);
		hw_prep(r, k, &k->aw[1], WAIT_NS);
		memcpy(k->aw[1].map, vp, (size_t)nkv * hd * Tp * 2);
		hw_fini(r, k, &k->aw[1]);
	}

	for (unsigned rb = 0; rb < a->m; rb += Mp) {
		x.rb = rb;
		x.mb = a->m - rb < Mp ? a->m - rb : Mp;
		APT(1);
		charsiu_parallel_for(a_pack_q, &x, H);
		APT(2);
		if (a_submit(&x, 0, &why) || a_wait(&x, 0, &why))
			goto fail;
		APT(3);
		charsiu_parallel_for(a_soft, &x, (uint64_t)H * Mp);
		APT(4);
		if (a_submit(&x, 1, &why) || a_wait(&x, 1, &why))
			goto fail;
		APT(5);
		charsiu_parallel_for(a_unpack, &x, H);
		APT(6);
	}
	r->attn_calls++;
	r->attn_rows += a->m;
	r->attn_ms += now_ms() - t0;
	rc = 0;
	goto out;
fail:
	/* the same rule as a projection's: a failed job turns the NPU off */
	r->dead = 1;
	fprintf(stderr, "charsiu: rk3588 NPU fp16 attention failed (%s); the NPU is off for "
		"the rest of this run, everything is on the CPU\n", why ? why : "?");
out:
	if (rc)
		r->attn_refused++;
	free(kp);
	free(vp);
	return rc;
}
