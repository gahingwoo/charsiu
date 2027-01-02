// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * A projection, on the NPU, inside the decode loop.
 *
 * This is the substitution the whole project has been building towards, and it
 * is a substitution rather than a design because the CPU already computes the
 * same arithmetic:
 *
 *     acc[n] = sum_k a_q[k] * w_q[n][k]        <- npu_matvec, and now the DPU
 *     y[n]   = acc[n] * a_scale * w_scale[n]   <- always the CPU
 *
 * So the acceptance test is not "coherent text". It is BIT IDENTICAL TOKENS
 * against CHARSIU_NPU_QUANT=1 on the CPU, because both sides compute the same
 * integer sum and only the machine differs. Anything else is a defect with a
 * known reference to bisect against.
 *
 * The output comes back as the raw signed 32 bit accumulator (job.acc_out),
 * which board round 312 measured at a projection's shape: M=1 K=2048 N=1024,
 * 1024 of 1024 elements byte exact.
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <dirent.h>
#include <stdio.h>
#include <unistd.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "reusekey.h"
#include "argmaxrow.h"
#include "kslice.h"
#include "overlap.h"
#include "cpuhold.h"
#include "cpurows.h"
#include "charsiu.h"
#include "charsiu_llm.h"

/*
 * t->q IS NIBBLE PACKED FOR int4 AND THIS FILE IS ITS OTHER READER.
 *
 * The quantiser holds an int4 weight in HALF a byte -- 298.0 MB of q on
 * Qwen3-0.6B rather than 596.0, and 1861.2 rather than 3722.4 on Phi-3.5-mini
 * -- laid out row major, ((k + 1) / 2) bytes a row, low nibble first. The long
 * note over npu_q_packed in src/npuquant.c has the layout.
 *
 * IT IS t->packed NOW, NOT A PROCESS WIDE BOOL, and this paragraph used to
 * say the opposite and give the reason: two files disagreeing by a nibble
 * about the same buffer is a wrong answer that reads as a right one, and
 * this file only had t->name to decide with. The answer to that was not to
 * keep one global bool, it was to put the width on the TENSOR both files
 * already share -- so they cannot disagree, and a model with eight bits on
 * two layers stops paying a byte a code on the other fourteen.
 *
 * npu_q_packed() still exists and is still process wide. It answers a
 * different question -- what the quantiser is about to produce -- and
 * anything reading an EXISTING buffer wants npu_q_stride_t and t->packed.
 *
 * Declared here rather than in charsiu_llm.h because the width q is held at is
 * the quantiser's business and nothing outside these two files reads it.
 *
 * AND IT IS NOT THE SAME QUESTION AS g->w4. g->w4 is what the DEVICE was
 * opened as and decides which byte the packer is handed; npu_q_packed is how
 * the weights are stored on the way in. They come apart in a real case: a
 * vision tower forces charsiu_npu_open_mode(want_w4 = 0) so its batch is not
 * turned into one dispatch a row, while the quantiser still reads
 * CHARSIU_NPU_W4V from the runner's config and produces int4 codes. So every
 * reader below tests them separately.
 */
int npu_q_packed(void);
size_t npu_q_stride(uint64_t k);
size_t npu_q_stride_t(const struct npu_tensor *t);

/* one int4 code out of a packed row of t->q, by column */
static inline int q_code(const int8_t *row, uint64_t i)
{
	unsigned v = (unsigned)(uint8_t)row[i >> 1];

	v = (i & 1) ? (v >> 4) : (v & 0xfu);
	return v >= 8 ? (int)v - 16 : (int)v;
}

/*
 * One SLICE of a projection.
 *
 * Round 313 put every attention projection on the hardware and got tokens
 * identical to the CPU, then wedged the board on the feed forward: ffn_gate is
 * N = 8192 and ffn_down is K = 8192, and the largest shape anything had been
 * measured at was N = 1024, K = 2048. So a projection is cut into slices of a
 * shape that HAS been measured. acc_out is what makes that exact: a raw int32
 * sum means partial sums over a split K add with no rounding at all.
 *
 * AND THE SLICES OF ONE PROJECTION GO IN ONE SUBMIT. Round 316 ran all 112
 * projections correctly at 480 UNCHAINED submits a token, which is about 91 ms
 * of fixed cost and left the NPU slower than the CPU. Chaining is what the
 * measurement has been pointing at since round 165: break even is 2.2 MB of
 * weights a submit, and a whole ffn_gate is 16 MB.
 *
 * That needs every slice to write somewhere different, so each one gets its own
 * region of the output buffer and its own region of the input buffer, baked
 * into its register stream when it is built.
 */
struct npu_slot {
	struct charsiu_bo wt, coef, regcmd;
	struct charsiu_job job;
	unsigned nreg;
	unsigned n0, k0;           /* where this slice starts in the tensor */
	unsigned out_slot;         /* which output region it writes */
	unsigned di;               /* which device its buffers live on */
	/*
	 * THIS SLICE'S GROUP SCALES, ONE PER CHANNEL, LAID OUT AS THE SUM READS
	 * THEM.
	 *
	 * A grouped tensor keeps its scales as scale[channel * ngroups + group],
	 * so the read back walked them with a stride of ngroups: eight cache
	 * lines apart on the down projection, and unvectorisable everywhere.
	 * The values are the same values, gathered once when the tensor is
	 * staged rather than once a token for the life of the process.
	 *
	 * It costs what the scale array itself costs, 4.8 MB for this model,
	 * against 620 MB of weights.
	 */
	float *sc;
};

struct npu_entry {
	const struct npu_tensor *t;
	struct charsiu_bo out[2];  /* ITS OWN, one per device */
	/* CHARSIU_NPU_EARLY_DONE: bit d set while every word of this entry's
	 * output slots on device d holds the sentinel in DRAM */
	unsigned armed;
	/*
	 * THE STRIDE BETWEEN THIS ENTRY'S OUTPUT SLOTS, which used to be
	 * g->out_stride for every tensor in the model. See out_fit_stride.
	 */
	unsigned out_stride;
	unsigned first, count;     /* slots, n fastest */
	unsigned n_slices, k_slices;
	unsigned nw;               /* channels a slice of N holds, the last one
				    * the rest: g->nmax, or less (split_nw) */
	double weight_mb;
	/*
	 * THE ROWS THE CPU KEEPS, IF ANY.
	 *
	 * Round 370 measured what the memory controller has spare: the NPU
	 * alone pulls 10.46 GB/s, and with four threads reading DRAM beside it
	 * the pair reach 15.46, so about 5 GB/s is going unused. Decode is a
	 * dependency chain, so the only way to spend that is to give a second
	 * engine part of the SAME tensor -- and the cheapest second engine is
	 * the CPU, which is already here and is already BLOCKED in prep_bo for
	 * most of the fence.
	 *
	 * AND THE SPARE IS LARGER THAN THAT, MEASURED BOTH WAYS. Round 419 ran
	 * charsiu_membw against a decode instead of inferring the pair's total:
	 * eight reader threads get 11.92 GB/s alongside a 256 token decode
	 * against 11.93 alone, and the decode reads 20.82 tok/s against 20.79.
	 * One reader thread is 8.64 against 8.63. NEITHER SIDE LOSES ANYTHING,
	 * so the controller is not the binding constraint at decode's demand
	 * and the figure above understates what is there. Four threads is also
	 * a bad place to measure it from: the reader sweep is not monotone,
	 * because four threads land across the A72 and A53 clusters and reach
	 * 7.54 GB/s where one thread reaches 8.63.
	 *
	 * AND ROUND 371 RAN IT AND IT LOST, BADLY. This paragraph read as
	 * a live idea for forty rounds because the round that refuted it wrote
	 * the numbers into a board log and not into this file.
	 *
	 *   CHARSIU_NPU_CPU_FRAC   0      0.10    0.20    0.30
	 *   decode tok/s          12.33    7.20    3.98    2.76
	 *   the CPU's own share       0    8449   16388   24211 ms
	 *
	 * 845 ms a percent, dead linear, against a whole decode the hardware
	 * finishes in 5192 ms. The CPU is about sixteen times slower per row
	 * than the NPU here, so a tenth of the rows is more than the other nine
	 * tenths and the fence waits for the CPU every single call.
	 *
	 * THE THEORY WAS ABOUT BANDWIDTH AND cpu_rows IS COMPUTE BOUND. The
	 * 5 GB/s is real and it is still unused; what is not true is that this
	 * is the way to spend it. A second engine has to be fast enough that
	 * its share of the rows finishes inside the fence, and one CPU thread
	 * dequantising int4 is not. Anything that revives this has to price the
	 * CPU's rows FIRST, in us a row, against the hardware's -- not against
	 * the memory controller.
	 *
	 * The mechanism stays, default 0, because it is the instrument that
	 * measured this and the next candidate second engine will want it.
	 *
	 * THE NEXT CANDIDATE IS THE SAME CPU ON FOUR CORES. The RK3588's share
	 * paid (r462, +3..6%) only once it ran on the pool, and round 371 ran
	 * this one on the calling thread alone. cpu_rows_n now cuts the rows
	 * across the pool (CHARSIU_NPU_CPU_POOL, bit identical to one thread)
	 * and close prints the share's price in us a row;
	 * tests/board_cpu_share_3576.sh is the round that decides it. Two costs
	 * stay whatever it finds: a split tensor refuses the batched path (the
	 * prompt goes a row at a time, see batch_refused), and
	 * early done is off for it (ed_entry_ok).
	 *
	 * cq holds those rows' weights packed two to a byte, row major. It has
	 * to be packed, because the whole idea is bandwidth: reading rows at
	 * one byte a code would cost twice what the NPU pays for the same
	 * weights.
	 *
	 * t->q IS PACKED THE SAME WAY NOW, and identically -- same row major
	 * order, same ((k + 1) / 2) stride, same low-nibble-first. So on the
	 * int4 path this is a memcpy of the row rather than a gather and a
	 * shift, and cpu_rows below could read t->q directly. It is still kept
	 * as its own array: the CPU's rows want to be contiguous and warm
	 * rather than strided through a tensor whose other rows the NPU is
	 * streaming at the same time, which is the whole point of the split.
	 */
	unsigned n_npu;            /* rows [0, n_npu) go to the hardware */
	uint8_t *cq;               /* rows [n_npu, n), nibble packed */
	/*
	 * THE BATCHED GATHER HAS TO WAIT FOR THE LAST DEVICE, set at staging.
	 *
	 * batch_read_device is called a device at a time, device 0 first, and
	 * sums each device's slots in index order. That is ascending K for one
	 * n range only if the range's slices are dealt to non-decreasing
	 * devices. Where they are not -- K = 3072 dealt k0@d0 k1@d1 k2@d0 --
	 * the batched sum is (p0 + p2) + p1 where the m = 1 path computes
	 * (p0 + p1) + p2. Measured on the CM5, 2026-11-25, tools/npu_rowpure:
	 * blk.13.ffn_down of Qwen3-0.6B was the ONE tensor where batched !=
	 * m = 1, by up to 9.5e-07, and re-summing the hardware's own partials
	 * in m = 1 order gave m = 1 exactly; under CHARSIU_NPU_ONEDEV=1 every
	 * tensor was bit equal. That difference is what moved the text under
	 * speculative decoding. gmix = 1 makes the read of every device but
	 * gdev_last a no-op and has gdev_last's call gather ALL the slots in
	 * index order, each from its own device's buffer.
	 */
	int gmix;
	unsigned gdev_last;
	/*
	 * WHAT EACH DEVICE WAS GIVEN, WORKED OUT ONCE WHERE IT IS DECIDED.
	 *
	 * The slice to device assignment is fixed at staging and never moves,
	 * so the bytes and the task count a call will cost are known before the
	 * call happens. Summing them here rather than in the matvec keeps the
	 * per call accounting to a handful of adds over at most eight entries,
	 * which matters because the thing being measured is a 133 us fixed cost
	 * and an instrument that costs a microsecond of it is not an instrument.
	 *
	 * The two cores are submitted together and waited on together, so the
	 * call's wall clock follows whichever device got MORE -- see the fit on
	 * struct charsiu_npu. That is why both are kept per device rather than
	 * summed: max(d) is the quantity, not the total.
	 */
	double mb_dev[2];          /* weight megabytes, per device */
	unsigned nt_dev[2];        /* chained tasks, per device */
};

/*
 * THE BATCHED OUTPUT, SHARED BY GEOMETRY RATHER THAN OWNED BY A TENSOR.
 *
 * NOT ONE BUFFER FOR EVERYTHING, and that is the lesson decode already paid
 * for two hundred rounds ago: bo_prep and bo_fini are cache maintenance over a
 * WHOLE buffer object, so one buffer shared across every tensor has to be sized
 * for the widest and every call pays for all of it. Sized for nmax * m it
 * reached 35 MB a device with the head staged, and the chain that was supposed
 * to remove the fence spent more than it saved: 3.63x at m = 32 became 3.07x.
 *
 * BUT ONE BUFFER PER TENSOR WAS PAYING FOR THAT LESSON A HUNDRED TIMES
 * OVER. A buffer object is an ioctl, an mmap and an IOVA reservation, and the
 * board timed a pair of them at 2.9 ms: 225 of them at one m came to 652 ms.
 * That is 36% of an 1811 ms batched matmul, more than the gather, the packing
 * and the fence, and the largest single line item in a time to first token that
 * is four to five times the vendor's on the same silicon. The NPU is idle for
 * 91% of a batched matmul and this was the biggest single reason why.
 *
 * AND THIS FIX MADE BOTH OF THOSE NUMBERS STALE. The pool worked: measured
 * on the board across eight models, `prep` is 0.1% to 0.5% of a batched matmul
 * now, not 36%. The idle figure went with it -- the split reads about 44%
 * fence, 26% read, 26% pack, 2% submit, 0.2% prep, so the hardware is BUSY for
 * roughly 44% of the call and idle for 56%, not 91%. The paragraph above is
 * kept because it is the record of what this fix was worth. Do not quote the
 * 36% or the 91% as current; charsiu_pool_report_batch prints the live split.
 *
 * What the size depends on is not WHICH tensor it is. It is the widest slice,
 * how many slots the busier device gets, and m -- and a transformer has a
 * handful of those, not one per tensor. Llama-3.2-1B's 113 matmul tensors, at
 * nmax = 8192 and kmax = 4096, want exactly four buffers between them:
 *
 *   wide  slots   n  the tensors that want it       bytes a device at m = 32
 *    512     1   32  attn_k, attn_v                            69632
 *   2048     1   48  attn_q, attn_output, ffn_down            266240
 *   8192     1   32  ffn_gate, ffn_up                        1052672
 *   8192     8    1  the head, 128256 wide in 16 slices      8392704
 *
 * So 113 allocations become 4 and 57.1 MB a device becomes 9.8; Qwen3-0.6B is
 * 198 tensors, also 4, and 65.8 MB a device becomes 11.3. That second number
 * matters on its own and not only as time: this runtime peaks at 1068 MB on
 * Qwen3 where Rockchip's peaks at 513, and 109 MB of that peak was output
 * buffers, all but four of them the same size as one already sitting there.
 *
 * THE 225 IS PHI-3.5, NOT LLAMA, AND IT IS EXACTLY ONE PER TENSOR. The pass
 * that printed `alloc 652 x225` was board_w4_axis on Phi-3.5-mini, whose
 * tensors column reads 225 on the same line -- 32 layers of seven projections
 * plus the output head. gemma4's run says 277 and llama's says 113, and every
 * one of them matches its own tensor count. So the old cost was one allocation
 * per tensor with no second widening anywhere, and the new cost is one per
 * shape: 225 becomes four.
 *
 * AND EVERY TENSOR STILL PREPS EXACTLY THE BYTES IT NEEDS, which is what
 * keeps the lesson at the top of this comment paid rather than re-learned:
 * attn_output gets a 266 KB buffer and the head gets an 8 MB one, the same two
 * sizes they had when each owned its own.
 */
struct npu_outbuf {
	unsigned wide;             /* the widest slice, in output channels */
	unsigned slots;            /* what the busier of the two devices gets */
	unsigned m;                /* the rows it is sized for, 0 if unbuilt */
	unsigned busy;             /* a bit per device with a submit outstanding */
	/*
	 * SEPARATE, ONE PER DEVICE. A buffer object belongs to the file
	 * that created it, so the two cores -- which are two open files -- can
	 * never be handed the same one.
	 */
	struct charsiu_bo bo[2];
	/* this buffer still holds an answer nobody has gathered: a deferred
	 * read owns it until npu_flush_pending runs, and batch_outbuf must not
	 * hand it to another tensor before then */
	unsigned pending;
	/* sized for m <= CHARSIU_NPU_SMALL_M and handed only to such calls;
	 * see small_m() */
	unsigned small;
	/* the row block width of a tiled call (npu_mtile_run), 0 for every
	 * other call: a block's buffer is sized for the block, so its whole
	 * object prep and fini are not charged on the call's full m */
	unsigned tile;
};

/*
 * THE PARKED HALF OF THE BATCHED INPUT STATE, one field for every field of
 * struct charsiu_npu that is sized by the largest m the batched path has seen.
 * bank_select swaps the two sets whole; nothing reads this struct directly.
 */
struct npu_inbank {
	struct charsiu_bo *bin[2];
	unsigned bin_nks;
	struct charsiu_bo breg[2];
	unsigned bm, bnks, bnslots;
	size_t bd1_n, bin_stride;
	struct reuse_key bin_key[2];
	float *bscr;
	uint8_t *bq;
	float *bd1;
};

struct charsiu_npu {
	/*
	 * TWO DEVICES, BECAUSE TWO OPEN FILES ARE WHAT REACH TWO CORES.
	 *
	 * rocket gives every open DRM file its own drm_sched_entity, built over
	 * the list of every core, and an entity runs one job at a time. One file
	 * therefore never uses more than one core no matter how deep the queue.
	 *
	 * The two cores share the CBUF, so the two devices also carry different
	 * CBUF windows -- round 363: six concurrent processes on split windows,
	 * every one 1024 of 1024 exact, against three of four corrupt when they
	 * share a window.
	 *
	 * CHARSIU_NPU_ONEDEV puts it back to a single device, which is the
	 * control for every number this buys.
	 */
	struct charsiu_device *dev[2];
	unsigned ndev;
	/*
	 * /dev/cpu_dma_latency, held open for as long as the device is. See
	 * the note where it is opened: it is worth 24% of decode on this
	 * board and it is not a kernel patch. -1 when not held.
	 */
	int qos_fd;
	/* CHARSIU_CPU_HOLD: what cpuhold_take raised, see src/cpuhold.h */
	struct cpuhold cpuhold;
	struct charsiu_bo in[2];      /* one per device: they cannot be shared */
	unsigned in_stride, out_stride, max_slices, maxtask;
	/*
	 * WHAT THE OUTPUT INVALIDATE IS CHARGED ON, AND WHAT IT WOULD BE
	 * CHARGED ON IF THE STRIDE FITTED THE TENSOR.
	 *
	 * out_stride is nmax * 4, which is 32 KB whatever the tensor's own n
	 * is, and bo_prep works over a WHOLE buffer object. So a tensor of
	 * n = 2048 pays the invalidate on four times the bytes it wrote, and
	 * how much that costs depends on how many slices the deal gave this
	 * device -- which is not a number anybody had. These two count it.
	 */
	uint64_t outprep_b, outneed_b;
	unsigned long outprep_n;
	/*
	 * AND THE SAME QUESTION ON THE INPUT SIDE. Its prep is already off
	 * by default -- the device only reads that buffer -- but its FINI
	 * is not optional: the CPU wrote the activation and that clean is
	 * what makes the bytes visible to the hardware. It is charged on
	 * the whole shared buffer, sized for the widest k times every k
	 * slice a model can want, while a call touches only its own.
	 */
	uint64_t infini_b, inneed_b;
	unsigned long infini_n;
	uint8_t *scratch;
	int32_t *acc;
	/*
	 * CHARSIU_NPU_W4V, the int4 decode path. Rounds 344 to 351 settled that
	 * this hardware computes a real int4 by fp16 dot product into float32
	 * once CORE 0x3018, 0x301c and 0x3020 carry the vendor's values, and
	 * that it is 1.42 to 1.78 times faster than int8 at every shape swept.
	 *
	 * It is OPT IN. The int8 path here produces tokens identical to the CPU
	 * at 6.55 tok/s and is not going to be replaced by a path that has never
	 * decoded a sentence.
	 *
	 * The activation goes in as the REAL float, not the int8 quantised one,
	 * so this mode has no input zero point, no wsum correction and no d1 in
	 * the dequantisation -- and it skips charsiu_act's quantisation
	 * entirely, which is 10.1 ms of a 153 ms token on the CPU side.
	 */
	int w4;
	/*
	 * THE EIGHT BIT LAYERS OF A MIXED MODEL, ON A DEVICE OF THEIR OWN.
	 *
	 * CHARSIU_NPU_INT8_LAYERS keeps some blocks at eight bits on a model
	 * whose device is opened for four, and charsiu_npu_add refuses those
	 * tensors (see the note there: lifting the refusal on ONE device was
	 * tried on hardware and computed garbage). Refused, they ran on the
	 * CPU, one prompt row at a time: Llama-3.2-1B's two eight bit layers
	 * took its 124 token prompt from 926 ms to 2963 and its decode from
	 * 18.5 tok/s to 13.2, where their bytes are worth about 12%.
	 *
	 * So a four bit device opens a second one, `alt`, at eight bits, and
	 * stages there exactly the tensors it would have refused. An id from
	 * alt is handed out as NPU_ALT_ID + its own id, and every public entry
	 * that takes an id sends it to the device it belongs to.
	 *
	 * `exact8` IS WHAT MAKES THAT A SPEED CHANGE AND NOT A TEXT CHANGE.
	 * alt does the CPU fallback's arithmetic, not the int8 device's usual
	 * one: each row quantised ONCE over its whole K the way charsiu_act_q1
	 * does it (the batched pack normally takes a range per K slice), the K
	 * slices' raw int32 accumulators summed as integers, and the
	 * dequantise in double in npu_matvec's order, acc * scale * d1. Every
	 * step of that is exact or is the same rounding in the same order, so
	 * the answer is the answer the CPU gave, bit for bit -- and anything
	 * alt refuses still falls back to that same CPU code.
	 *
	 * CHARSIU_NPU_INT8_ALT=0 does not open it, which is the control: the
	 * refusal and the CPU path exactly as before, in the same binary.
	 */
	struct charsiu_npu *alt;
	int dev_shared;            /* dev[] is the main device's: not closed here */
	int exact8;
	unsigned in_ks;            /* K slices g->in has room for */
	float *bd1x;               /* exact8: each row's whole-K d1 */
	unsigned bd1x_n;
	unsigned bd1x_r0;          /* the row of that array this call's row 0
				    * is: a row tile's first row, else 0 */
	/* and each row's outlier channels, taken out of that scale and added
	 * back in float (charsiu_act's osplit); as many rows as bd1x */
	struct ex8_out {
		unsigned no;
		int oi[CHARSIU_ACT_OMAX];
		float ov[CHARSIU_ACT_OMAX];
	} *bout8;
	/*
	 * CHARSIU_NPU_W4_MIDRISE: the vendor's grid, w = (s + 0.5) * d, with no
	 * code for zero. The hardware still computes sum(s * a), so the half
	 * step is 0.5 * d * sum(a) -- one number per K slice per token, shared
	 * by every output channel, which is why it is nearly free here.
	 */
	int midrise;
	int awqshare;      /* a group may share one packed input when every
			    * tensor in it carries the SAME AWQ factor */
	double *asum;      /* per K slice, the sum of the activation */
	float *fscr;
	float *accf;
	uint8_t *wpack;
	double add_us, t_first;
	/*
	 * WHERE "pack and upload" GOES, a slot at a time: the three buffer
	 * objects (st_alloc), packing the codes (st_pack, from the allocations
	 * to the weight copy), the copy into the weight buffer with its syncs
	 * (st_copy), the coefficients (st_coef) and the register stream
	 * (st_reg). r507: 2.9 s of 0.6B staging and 5.1 s of 1.7B's were
	 * "pack and upload" with nothing finer. Timers only.
	 */
	double st_alloc, st_pack, st_copy, st_coef, st_reg;
	double st_cached;          /* both buffers copied from the packed cache */
	unsigned long st_bos;
	struct charsiu_task *tasks;
	uint32_t *handles;
	unsigned nmax, kmax, max_n;
	/*
	 * WHICH CORE THE NEXT SLICE GOES TO, CARRIED ACROSS TENSORS.
	 *
	 * A slice's device is fixed when the tensor is STAGED -- its weights,
	 * its coefficients and its register stream are three buffer objects on
	 * g->dev[di], and the input and output addresses baked into that stream
	 * are that device's -- so this is the only place the decision can be
	 * made. Nothing about the assignment reaches the arithmetic: the sum
	 * over slices reads e->out[s->di] by s->out_slot and is identical
	 * whichever way they are dealt.
	 *
	 * It used to be `di = (ki * ns + ni) & 1`, which restarts at 0 for
	 * every tensor. That balances the slices of ONE tensor and can do
	 * nothing for a call that carries several -- matvec_pair in src/llama.c
	 * sends q, k and v as one call and gate and up as another -- and it
	 * balances them by COUNT rather than by bytes. Both failures are real
	 * on models this tree ships against, and both are invisible on
	 * Llama-3.2-1B, which is why they survived: every one of its dimensions
	 * is a power of two, so every tensor cuts into an even number of equal
	 * slices and the index deal is already optimal.
	 *
	 *   Qwen3-0.6B    n_embd 1024, so q, k, v, gate and up are ONE K slice
	 *                 each at KMAX 1024. q, k and v all land on device 0
	 *                 and device 1 sits out the call; so do gate and up.
	 *   gemma-3-1b    n_embd 1152 cuts into 1024 + 128, so ki = 0 is always
	 *                 device 0 and ki = 1 always device 1. gate+up comes to
	 *                 2 tasks and 7.078 MB against 2 tasks and 0.885 MB --
	 *                 the counts are even and the bytes are eight to one.
	 *
	 * So the deal is least-loaded instead, over a running cost per device,
	 * and the cost is the board's own fitted line (see the fit on `calls`
	 * above). What each device is CHARGED for a slice is the two variable
	 * terms of that line; the per call intercept is paid by both and
	 * cancels.
	 *
	 * AND THE COUNTERS RESET WHEN K CHANGES, WHICH IS NOT A GUESS ABOUT
	 * LAYER STRUCTURE. charsiu_npu_matvec_group REFUSES a group whose
	 * entries do not share one K -- `if (g->ent[ids[i]].t->k != e0->t->k)
	 * return -1`, because a group shares one packed activation -- so two
	 * tensors of different K can never be in the same call. A change of K
	 * is therefore a guaranteed call boundary, and it is the only one
	 * staging can see: charsiu_npu_add is called one tensor at a time by
	 * charsiu_pool_get on first use, and nothing tells it that the tensor
	 * it is staging will be dispatched with the next two.
	 *
	 * Carrying a residue ACROSS that boundary is what a purely running
	 * counter gets wrong, and the offline geometry check priced it: without
	 * the reset the synthetic TinyLLAMA token comes out 8 us WORSE than the
	 * index deal and gemma4 leaves 415 us on the table, because a call that
	 * ended uneven pushes the next one off centre. With it, the deal lands
	 * on the per call optimum -- an exhaustive minimum over every
	 * two-colouring of the call's slices -- on all six models measured.
	 */
	double deal_load[2];
	uint64_t deal_k;
	int deal_index;            /* CHARSIU_NPU_DEAL_INDEX, the old deal */
	struct npu_slot *slot;
	unsigned n_slot, slot_cap;
	struct npu_entry *ent;
	unsigned n_ent, ent_cap;
	/*
	 * THE BATCHED PATH'S OWN BUFFERS, allocated on first use and never by
	 * a decode. A slice's weights and coefficients do not depend on m and
	 * are reused as staged; the register stream, the activation and the
	 * output all do, so the batched path brings its own rather than
	 * disturbing the ones decode has been reading for hundreds of rounds.
	 */
	/*
	 * ONE BUFFER OBJECT PER K SLICE, AND THE REASON IS AN IOCTL.
	 *
	 * This was one BO per device holding every K slice at bin_stride
	 * apart, and a call packed ONE slice into it and then called
	 * charsiu_bo_fini on the whole thing. rocket's FINI_BO is
	 * dma_sync_sgtable_for_device over the entire object -- there is no
	 * range in the uapi, both prep and fini take a bare handle -- so the
	 * flush was sized by the WIDEST tensor the model has and paid by every
	 * tensor whatever its own K.
	 *
	 * The board named it once the pool report was actually read
	 * (2026-09-07): of a "pack" line of 112.1 ms on Qwen3, 77.6 on Llama
	 * and 193.9 on gemma-3-1b, the FINI ioctls are 28.3, 17.3 and 71.4 --
	 * a fifth to a third of it, and on gemma3 that is 12% of the whole
	 * matmul entry. Llama's buffer is sized for ffn_down's EIGHT slices
	 * and every one of its other six tensors flushed all eight.
	 *
	 * Split, a slice's flush is its own bytes. The slices a device holds
	 * are already tracked -- `done_ki` for what was packed, and the slot
	 * walk for what will be read -- so nothing new has to be computed.
	 */
	struct charsiu_bo *bin[2];
	unsigned bin_nks;          /* how many the array holds, 0 if unbuilt */
	/*
	 * THE CONTROL, AND IT EXISTS BECAUSE THE FIRST MEASUREMENT OF THIS
	 * COULD NOT BE READ. The split's FINI saving is unambiguous -- 71.4 to
	 * 27.4 ms on gemma-3-1b -- but the matmul entry moved 607 to 620 ms in
	 * the same pair of runs, and those were two different sessions with the
	 * board 3% slower in the second (staging 4650 against 4592 ms on the
	 * same model). A change measured across sessions is a change measured
	 * against the thermal state, which has already cost this tree a round
	 * this week.
	 *
	 * CHARSIU_NPU_BIN_ONEBO=1 restores exactly what was here before: one
	 * buffer object a device holding every K slice at bin_stride apart,
	 * flushed whole. One binary, two arms, one session.
	 */
	int bin_one;               /* CHARSIU_NPU_BIN_ONEBO=1 */
	struct charsiu_bo breg[2];
	unsigned bm;               /* the m those are sized for, 0 if unbuilt */
	size_t bd1_n;              /* elements in bd1, for the deferred snapshot */
	unsigned bnks, bnslots;    /* and how many K slices and slots */
	/*
	 * What EACH DEVICE'S input BO holds right now, so a caller that
	 * declares its input unchanged (charsiu_npu_matmul_same) can skip the
	 * pack. The key is the pointer, the width, K and the zero point; the
	 * CONTENTS are the caller's word. Cleared whenever the BOs are rebuilt.
	 *
	 * PER DEVICE, BECAUSE THE FIRST VERSION WAS NOT AND THE BOARD SAID
	 * SO IN ONE ROUND: 6 of 9 models' batched prompts stopped matching
	 * their token loop. A tensor is packed only into the BOs of the
	 * devices its slots were dealt to, and a small projection -- Qwen2.5's
	 * k with two KV heads, gemma3's with one -- goes whole to ONE core.
	 * So q packed core 0, k was dealt to core 1, and k "reused" a BO on
	 * core 1 that held whatever the last tensor there had left. The three
	 * models that stayed right were the three whose every projection is
	 * wide enough to be split across both cores. One key for two buffers
	 * described neither.
	 */
	struct reuse_key bin_key[2];   /* the rule is in reusekey.h */
	/* the other input bank and which one is live: see bank_select */
	struct npu_inbank bank_other;
	/* the two input banks a row tiled call alternates between, swapped
	 * in and out around each block; see npu_mtile_run */
	struct npu_inbank bank_tile[2];
	unsigned long btile_calls, btile_blocks;
	/* the read order tables for two more widths than the live one: a tiled
	 * call reads at its block width, the head and anything untiled at m */
	struct bmap_park {
		uint32_t *bmap;
		unsigned m, n4, w4;
		int b4, b2;
	} bmap_park[2];
	unsigned bank_small;
	unsigned long bank_swaps;
	int reuse_ask;
	unsigned long reuse_hits, reuse_misses;
	/*
	 * WHY A MISS MISSED. Phase 9 on 2026-09-05 reported Phi-3.5 as
	 * "reused 0 times, packed anyway 2304 times when declared the same"
	 * while every other model reused, and that one number has four
	 * different fixes behind it. The four are counted apart so the next
	 * round does not have to guess which: dropped, a different X, a
	 * different shape, or this device not holding the K slices asked for.
	 */
	unsigned long reuse_why[5];   /* dropped, other X, other shape, slices,
				       * other AWQ factor */
	size_t bin_stride, bout_stride;
	/* the output buffers, one per geometry rather than one per tensor:
	 * see the comment on struct npu_outbuf */
	struct npu_outbuf *obuf;
	unsigned n_obuf, obuf_cap;
	/* the last batched call's buffer and tensor, for charsiu_npu_slot_word */
	struct npu_outbuf *last_ob;
	int last_id;
	float *bscr;               /* m rows of one slice's K, gathered */
	uint8_t *bq;               /* and quantised, for the int8 path */
	/*
	 * THE READ ORDER AS A TABLE, because charsiu_acc_index costs four
	 * integer divisions and the read back runs it once per output element:
	 * 23 million of them for one m = 32 pass over a 1B model, which on an
	 * A72 is most of a second. The mapping depends only on (m, n), so it is
	 * built once and looked up.
	 */
	/*
	 * BUILT ONCE, AT THE WIDEST SLICE THERE CAN BE.
	 *
	 * charsiu_acc_index costs four integer divisions and there is one
	 * output element per call of it, so it is a table. What made the table
	 * cost more than the loop it saved is that it was keyed on the tensor's
	 * width and so REBUILT for every tensor: 113 of them twice over, each
	 * m * n entries, which at m = 32 is most of the 283 ms the split
	 * charged to reading.
	 *
	 * charsiu_acc_index does not depend on n AT ALL -- it is
	 * (ni/32)*(m*32) + (mi/P)*(32P) + j, and n appears nowhere. So one
	 * table at nmax serves every tensor, and a narrower slice just uses
	 * fewer of each row's entries. It is rebuilt only when m changes.
	 *
	 * INDEX IT AT THE STRIDE IT WAS BUILT WITH, never at the slice's own
	 * width. Doing that cost exactly one tensor -- the head, whose last n
	 * slice is 5376 against 8192 -- and 3585 rows of 3616.
	 */
	uint32_t *bmap;
	unsigned bmap_m;
	unsigned bmap_n4;	/* the table is one entry per FOUR channels */
	/*
	 * THE WIDTH IS PART OF THE KEY. charsiu_acc_index takes the width,
	 * so this table is only valid for the width it was built at. While
	 * every tensor on a device shared one width that could not go wrong;
	 * once the width is a property of the TENSOR, a cache keyed on m alone
	 * hands an int8 tensor the map built for an int4 one, and a wrong
	 * accumulator index is read back without complaint and comes out as
	 * text. Added with the threading rather than after it, because this is
	 * the failure the refactor would otherwise ship.
	 */
	unsigned bmap_w4;
	/*
	 * Whether rows 4h..4h+3 of every channel quad sit at index, +4, +8,
	 * +12 in this table -- one 64-byte line -- which is what lets the read
	 * back take four rows off one line (read_rows4). Checked on the table
	 * itself whenever it is rebuilt, never assumed from the layout.
	 */
	int bmap4;
	int bmap2;   /* rows 2h, 2h+1 at index, +4: the two-row premise */
	/*
	 * WHAT THE BATCHED TIME IS MADE OF. It costs 135 ms at m = 2, which
	 * is 9.14 GB/s and the DRAM roof, and 754 at m = 32, which is 1.64. The
	 * extra is linear in the rows, about 20 ms a row, and a speedup against
	 * a one row loop cannot say whether that is the hardware computing more
	 * or this file preparing more, because both sides pay the CPU part.
	 */
	double bpack_us, bsub_us, bfence_us, bread_us;
	/*
	 * INSIDE bfence_us: THE HALF THAT IS NOT WAITING.
	 *
	 * rocket_ioctl_prep_bo is dma_resv_wait_timeout FOLLOWED BY
	 * dma_sync_sgtable_for_cpu over the WHOLE buffer, so "fence" has always
	 * been a wait and an invalidate added together, and every reading of it
	 * so far -- "the hardware is busy", "a fence removed is worth more than
	 * a submit removed" -- assumed it was all wait. That is the same shape
	 * as the three instruments this file corrected yesterday: a number true
	 * about something other than its label.
	 *
	 * A SECOND prep on a buffer whose fence has already signalled waits for
	 * nothing and invalidates everything, so it prices the invalidate on its
	 * own, with the same ioctl and the same bytes. CHARSIU_FENCE_SPLIT=1
	 * turns that second call on; it is a probe, not a path, because it
	 * really does invalidate the lines the read back is about to want.
	 *
	 * The bytes are counted beside the microseconds ON PURPOSE. A GB/s whose
	 * denominator holds something other than the transfer it names is how
	 * "2.36 GB/s of weights" got quoted as a fact about the silicon.
	 */
	double bfinval_us;
	uint64_t bfinval_bytes;
	unsigned bfinval_n;
	/*
	 * THE FENCE BY TENSOR WIDTH, WHICH IS THE ONE QUESTION LEFT.
	 *
	 * The fence is not the weight fetch -- doubling the chunk halves the
	 * weight passes and it does not move -- and it is not the two cores
	 * being serialised, which is worth 2.7x and is already taken. What is
	 * left is that the rate looks different on different MODELS: dividing
	 * each one's MACs a row by its fence gives 0.72 TMAC/s on Llama, whose
	 * widest tensor is 8192, 0.37 on Qwen3 at 3072 and 0.20 on SmolLM2 at
	 * 1536. That is what a FIXED PER DISPATCH COST looks like from outside:
	 * a wider tensor does more arithmetic for the same overhead.
	 *
	 * AND THREE MODELS THAT DIFFER IN EVERYTHING IS NOT A MEASUREMENT.
	 * They have different layer counts, different K, different numbers of
	 * KV heads. Today already killed one rule that fitted eleven points
	 * across four models and lost on the first arm chosen to contradict it.
	 *
	 * So this asks the same question INSIDE ONE RUN of ONE model, where the
	 * only thing that changes between buckets is the width: Llama's k and v
	 * are 512 wide, its q and o are 2048, its gate, up and down are 8192,
	 * and they all run in the same forward pass on the same silicon at the
	 * same clock. If the rate is flat across those the per dispatch story is
	 * wrong; if it climbs with width it is right, and the fence finally has
	 * a cause.
	 */
	struct { unsigned n; double us; uint64_t mac; unsigned calls; } bw[8];
	unsigned n_bw;
	/* inside bpack_us: the gather that copies a K slice's columns out of
	 * X, and the packer call that lays them out for the hardware. They are
	 * different repairs -- one is a memcpy loop over rows, the other is a
	 * vectorised walk -- so a single "pack" number cannot choose between
	 * them, which is the same mistake the entry split just fixed. */
	double bgather_us, bpackcall_us;
	/* the packer on the pool: 2 = by size, 1 = always, 0 = never */
	int packpool;
	unsigned packpool_min;
	unsigned long bpack_pooled, bpack_serial;
	/* CHARSIU_NPU_PACK2: the K slices each device was packed with in THIS
	 * call (bit ki), so the second device copies the first one's bytes
	 * instead of packing X again; and how many slices went each way */
	uint32_t bpk_mask[2];
	/* and the bytes of it a task can read, from the slice's start: what
	 * CHARSIU_NPU_BIN_CLEAN cleans */
	size_t bpk_used[2][32];
	unsigned long bpack_copied, bpack_direct;
	int readfuse;
	/* CHARSIU_NPU_GATHER_OLD=1: the batched gather in device order again,
	 * the timing control for the K order one. See npu_entry.gmix. */
	int gather_old;
	unsigned long bfused_groups, bfused_slices;
	/*
	 * PACK HAD NO PARTS. Phase 9 on the board, 2026-09-04, Qwen3 at chunk
	 * 80: "pack" was 2.0 ms a row, 0.8 ms a call, and the fp16 packer moves
	 * the 160 KB a call takes in about 7 us. Whatever the other 790 us are
	 * -- the register streams emitted per slot, the two FINI ioctls a
	 * device, the copies -- this splits them, so the next round can say.
	 */
	double bpack_emit_us, bpack_fini_us;
	/*
	 * THE DENOMINATOR, AND IT HAS TO LIVE HERE. The obvious one is
	 * charsiu_npu_pool::hw_ms, but that is only incremented by
	 * charsiu_pool_rows, which VISION AND WHISPER call and LLAMA DOES
	 * NOT -- llama calls charsiu_npu_matmul directly. Using it would
	 * have divided the five shares by zero on exactly the workload the
	 * split was added to explain. Timed at this entry instead, so every
	 * caller is covered and none has to remember.
	 */
	double bwall_us;
	double bprep_us;	/* buffers and the output zero, before any of it */
	/*
	 * THE TAIL SCALE, WHICH WAS 14 TO 17% OF THE ENTRY AND HAD NO
	 * NAME.
	 *
	 * An UNGROUPED tensor gets its per channel scale once, at the end,
	 * as a full m by n pass over Y. That pass sat after the device loop
	 * outside every counter, single threaded and scalar, so it landed in
	 * the report's `other` row -- 2.2 ms on Llama, which is grouped
	 * everywhere and never runs it, against 62.5 ms on Qwen3 and 110.0
	 * on gemma-3-1b, which run it on nearly every tensor.
	 *
	 * `ungrouped` is wider than it sounds: tensor_grouped wants
	 * kgroup < k, so a tensor whose K IS one group -- Qwen3's 1024 wide
	 * projections at group 1024 -- is on this path too, as is every
	 * tensor of a model npuquant put on one scale a row because its K
	 * divides no candidate width.
	 */
	double bscale_us;       /* the per channel scale an ungrouped tensor
				 * takes at the end, over the whole of Y */
	/* charsiu_npu_matmul_argmax: this call's own tail scale is left to
	 * the fused argmax pass, which charges bscale_us instead */
	int tail_skip;
	/*
	 * HOW MANY K slices of each n range of Y have been read back, not
	 * just whether one has: 0 is still "the first write assigns", and the
	 * count reaching the tensor's K slices is the LAST write, which is the
	 * one that can carry the tail scale (btailf; see tail_fuse_for).
	 */
	unsigned char *bseen;
	unsigned bseen_n;
	int btailf;		/* this call's tail scale rides on its last read */
	/*
	 * THE ONE TENSOR WHOSE ANSWER IS STILL IN A DEVICE BUFFER.
	 *
	 * A caller that has two INDEPENDENT matmuls in a row -- gate and up, q
	 * and k -- can let the first one's gather happen while the second one's
	 * job runs, which is 1.93 ms a row of CPU work moved into 1.82 ms a row
	 * of sleeping fence. Only one is ever outstanding: the flush is the
	 * first thing the next call does after its own submit.
	 *
	 * `bseen` is a SNAPSHOT and not a pointer, because the live array is
	 * reset per call and this read needs the deferred tensor's own.
	 */
	struct {
		/*
		 * AN INDEX AND NOT A POINTER. batch_outbuf reallocs
		 * g->obuf when it grows, and the deferral is what MAKES it
		 * grow: it skips an entry that still owes a gather, so the
		 * next tensor of the same shape allocates a new one. A stored
		 * pointer dangles exactly when this feature is doing its job.
		 *
		 * It passed on Llama-3.2-1B, whose distinct geometries fit
		 * inside the initial capacity of 8, and failed on five of nine
		 * models that cross it. tests/board_text_all.sh is what said
		 * so; the single model check could not.
		 */
		unsigned obi;
		const struct npu_entry *e;
		float *Y;
		unsigned m, dmask;
		unsigned char *bseen;
		unsigned bseen_n;
		int btailf;	/* the deferred tensor's own, as bseen is */
		/* how many entries of it are this tensor's own: g->bseen_n is
		 * a high water mark and can GROW between the defer and the
		 * flush, and copying that many would read past the snapshot */
		unsigned bseen_live;
		/*
		 * AND THE OUTPUT STRIDE, which is set PER CALL --
		 * g->bout_stride = wide * m * 4 -- and is what the read uses to
		 * find each slot's region. gate and up happen to share it, so
		 * the first version of this worked by luck; q and k do not.
		 * Anything else the deferred read takes off `g` rather than off
		 * `e` belongs here too.
		 */
		size_t bout_stride;
		/*
		 * AND int8's PER ROW ACTIVATION SCALE. The note over the
		 * allocation of g->bd1 says "a single array would hand every
		 * slice the last one's scales"; with a deferred gather the
		 * same sentence is one scope up, and it hands the deferred
		 * tensor the NEXT tensor's. r408's bisection put 4 of 9 model
		 * failures in the pack region on its own.
		 */
		float *bd1;
		size_t bd1_n;
		/*
		 * THE ORACLE. CHARSIU_NPU_DEFER_CHECK=1 gathers the answer
		 * TWICE: once at the moment of deferring, with the state the
		 * plain path would have used, into `shadow`; and once at the
		 * flush, the deferred way, into Y. Then it compares. A
		 * pass/fail count over a model suite says five of nine are
		 * wrong; this says which tensor, which row, which channel and
		 * by how much.
		 */
		float *shadow;
		size_t shadow_n;
		int live;
	} pend;
	unsigned long defer_bad, defer_cmp;
	unsigned long bdefer_n, bdefer_done;
	/* charsiu_npu_matmul_group: calls taken, their members, calls that
	 * returned -1 and left the members to the per-tensor path */
	unsigned long bgroup_n, bgroup_members, bgroup_fell;
	unsigned long bgroup_mixed;   /* refused by CHARSIU_NPU_GROUP_MIX */
	unsigned long split_n, bsplit_n;   /* groups run as one per device */
	double balloc_us;	/* the output BO allocation, inside prep */
	unsigned balloc_n;
	double bprewarm_us;	/* the same, done at staging by charsiu_npu_prewarm */
	unsigned bprewarm_n;
	float *bd1;                /* each row's own quantisation scale */
	unsigned long submits;
	double weight_mb;          /* summed over submits, for the report */
	/*
	 * Wall clock actually spent in the hardware path, submit and read back
	 * together. Three tokens per second predictions in a row were wrong
	 * because a cost was assumed rather than measured, so the split between
	 * the NPU and the CPU stops being an inference here.
	 */
	double busy_us;
	/*
	 * AND THE SAME SPLIT AGAIN, ONE FIELD OVER. busy_us is incremented
	 * in THREE places -- matvec, matvec_group and npu_matmul_inner -- and
	 * account_call, which feeds calls, tasks_hi, mb_hi and the whole
	 * normals fit, is called from only the first two. So the fit's fix,
	 * tsk and byt describe DECODE and busy_us describes decode AND
	 * PREFILL, and every line that divides one by the other reports a
	 * share diluted by whatever prompt the run had in it.
	 *
	 * The comment on the end to end figure above records this exact
	 * asymmetry being found and fixed for call_us. It was not fixed here,
	 * and "39% of the hardware path is dispatch" -- a number hand computed
	 * on 2026-08-31 from a five row stage table and quoted since -- is on
	 * the wrong side of it twice over: it is a share of the hardware path
	 * and not of a token, and the path it is a share of is this one.
	 *
	 * mv_busy_us is the SAME calls the fit sees, so the ratio has one
	 * meaning.
	 */
	double mv_busy_us;
	/*
	 * And what that time is MADE of. bo_prep is not a read: it WAITS for the
	 * job, so the fence and the copy have to be told apart or the 23 ms this
	 * leaves over stays a residual rather than a measurement.
	 *
	 * AND THE FENCE NUMBER IS NOT PURE WAITING. rocket_ioctl_prep_bo is a
	 * dma_resv_wait_timeout FOLLOWED BY dma_sync_sgtable_for_cpu, so the
	 * invalidate over the whole output buffer is charged to the fence, not
	 * to the read back. fini_bo is the other half of that pair, a
	 * dma_sync_sgtable_for_device, and it IS separable -- so it is separate
	 * here, because "13 ms reading back" and "13 ms cleaning a cache the CPU
	 * only read" ask for different fixes.
	 */
	double submit_us, fence_us, copy_us, fini_us;
	/*
	 * ON TOP OF busy_us, NOT INSIDE IT. Packing the activation happens
	 * before the timer that covers a submit, so round 368 left 10.6 ms a
	 * token between what the stage table charges to a projection and what
	 * this file measures inside one. This is the missing piece, measured
	 * rather than derived.
	 */
	double pack_us;
	/*
	 * And the CPU's share of the projections, which runs INSIDE the fence
	 * window rather than beside it: it is time the calling thread used to
	 * spend blocked. It is charged here so a round can see what it cost as
	 * well as what it bought.
	 */
	double cpu_us;
	/* the rows that share computed and the calls it ran in, for its price */
	unsigned long cpu_rows_done, cpu_calls;
	/*
	 * THE WHOLE CALL, entry to return, so the residue stops being a
	 * SUBTRACTION.
	 *
	 * The stage table's five NPU rows minus the hardware path minus the
	 * packing left 1.95 ms a token at 64 tokens and 7.22 at 384 -- and the
	 * hardware path itself was 3.16 ms a token FASTER at the longer
	 * context, which is time moving from inside these timers to outside
	 * them rather than any work being done. Two derived quantities have
	 * already been read wrong today. This one is measured.
	 *
	 * What is left over after THIS is only what llama.c does around the
	 * call: finding the tensor and quantising the output.
	 */
	double call_us;

	/*
	 * THE CALL IS THE UNIT OF WALL CLOCK AND `submits` IS NOT, WHICH
	 * MAKES THE LINE ABOVE IT IN THE REPORT HALF OF WHAT IT LOOKS LIKE.
	 *
	 * One call issues one submit PER DEVICE and then waits on both, so
	 * busy_us covers a window the two submits SHARED while g->submits
	 * counted two of them. Every "us a submit" this project has printed is
	 * therefore a call's wall clock divided by the core count, and the fit
	 * recorded in the old PLAN.md as `us a submit = 102.7 * MB + 112` is describing
	 * a call whose fixed cost is 224 us, not 112.
	 *
	 * ITS PRODUCT IS RIGHT, WHICH IS WORSE THAN BEING WRONG OUTRIGHT:
	 * 12632 submits x 112 us and 6316 calls x 224 us are the same 1418 ms,
	 * so the total looks checked while the per unit number it was read off
	 * is out by a factor of two. Anyone reaching for "112 us a submit" as
	 * the thing to attack is attacking half a cost.
	 *
	 * SO THE MODEL IS FITTED PER CALL, IN THREE TERMS, ON THE BOARD. Read
	 * off TinyLLAMA's five decode stages against the geometry this file
	 * cuts -- n_embd 2048, n_ff 5632, 22 layers, KMAX 1024, NMAX 8192, both
	 * cores, int4 -- the stages and the line through them are
	 *
	 *     q k v     1.311 MB  3 tasks   measured  392.7   fit  383.5
	 *     o         1.049     1         measured  276.4   fit  280.9
	 *     gate+up   5.767     2         measured  845.0   fit  836.9
	 *     down      3.146     3         measured  573.6   fit  585.4
	 *     head     16.777     4         measured 2100.0   fit 2122.1
	 *
	 *   us a call = 128.7 + 36.8 * tasks + 110.0 * MB   (busier core)
	 *
	 * inside 2.4% at all five. The stages are weighted as a token presents
	 * them -- twenty two of the first four and one head -- because that is
	 * what the accumulators below will see, and it moves the line by about
	 * 3% against fitting the five rows evenly.
	 *
	 * AND IT AGREES WITH A ROUND THAT NEVER SAW A MODEL. The 2026-08-15
	 * shape sweep fitted synthetic matmuls at 32 chained tasks and got 26.3
	 * us a task plus 172 us a submit plus 84.3 us a megabyte. Same three
	 * terms, same order, from different shapes on a different day.
	 *
	 * AND THE 39% BELOW IS WITHDRAWN AS A SHARE OF A TOKEN. It is a share
	 * of the DECODE HARDWARE PATH -- (11.5 + 7.4) / 48.0 -- and the token in the
	 * same paragraph is 58.4 ms, against which the same numerator is 32%, not 39%.
	 * Three further things are wrong with quoting it at all:
	 *
	 *   - the five stage times it was fitted from appear NOWHERE but this comment.
	 *     There is no board log for 2026-08-31 in either repository, so the run
	 *     behind it cannot be reproduced or checked;
	 *   - its per task coefficient, 36.8 us, was refuted eight days later by round
	 *     152, which measured a job at 16.85 us + 4.81 us a task on a matmul with
	 *     no arithmetic in it. tools/charsiu_shapes.c already says the two "disagree
	 *     by 8x on the task term and both cannot be right". With 4.81 the share is
	 *     26%, not 39%;
	 *   - the same fit was hand computed twice in this file on the same day, with
	 *     different assumed call and task counts, and printed 39 here and 40 in the
	 *     report block. They are the same quantity.
	 *
	 * What is quotable is what the counter prints, from the run in front of it.
	 * r412 reads 14.5% on gemma4 and 15.0% on gemma3: the per call term fell from
	 * 128.7 us to 43-51 across the qos hold, the v11 tree and the two rocket
	 * patches, so even the corrected 26% is a reading of a runtime that no longer
	 * exists.
	 *
	 * WHAT THAT SPLIT SAYS ABOUT THE ROOF. Per token it is 11.5 ms of
	 * per call cost, 7.4 ms of per task cost and 29.1 ms of weights. Those
	 * three add to the 48.0 ms stage total exactly, and that is arithmetic
	 * rather than agreement -- a least squares fit with an intercept always
	 * splits its own input exactly. What says the split is real is that a
	 * typical call sits 9 us off the line, 1.7% of a 540 us mean call. So
	 * 39% of what decode spends on the hardware is DISPATCH. The 550 MB a
	 * token over 58.4 ms that reads as "9.4 GB/s, the bandwidth roof" is an
	 * average over stages that run from 6.67 GB/s (q k v) to 15.60 (the
	 * head): a roof does not have a 2.3x spread across shapes, a fixed cost
	 * does. gate+up alone moves 253.8 MB a token in 18.59 ms, which is
	 * 13.65 GB/s across the two cores WITH its own dispatch still in it, so
	 * the streaming rate is strictly above that and decode is nowhere near
	 * it.
	 *
	 * WHICH IS ALSO THE ANSWER TO "THE VENDOR DOES 19.71 AND WE DO
	 * 17.39". 19.71 tok/s is 50.7 ms a token; take off the 10.4 ms this
	 * token spends outside the projections and the weights would have to
	 * move at 12.8 GB/s, which is BELOW the 13.65 our own gate+up stage
	 * already demonstrates. They do not need bandwidth we have not got.
	 * They need fewer of the 89 calls and 202 tasks a token costs.
	 *
	 * THIS IS AN INSTRUMENT, NOT A FIX. It is here because the numbers
	 * above had to be fitted by hand from a five row stage table and a
	 * spreadsheet of assumed shapes, which is not something the next round
	 * should have to repeat: the board has thousands of calls a run and can
	 * fit its own line, on its own shapes, for nine adds a call.
	 *
	 * AND THE OBVIOUS FIX IS STILL NOT FREE, FOR A SECOND REASON NOW.
	 * the old PLAN.md already records that raising KMAX to cut the task count
	 * coarsens int4, because the K slice must BE the quantisation group.
	 * The geometry said it also COSTS A CORE: slices were dealt as
	 * `di = (ki * ns + ni) & 1`, which restarts at 0 for every tensor, so a
	 * tensor that ends up with ONE slice landed entirely on device 0 and
	 * device 1 sat out the call. At KMAX = 2048 every one of TinyLLAMA's
	 * k = 2048 projections becomes a single slice: q, k and v all queued on
	 * core 0 and the group's busier core carried 2.621 MB in 3 tasks
	 * instead of 1.311 in 3, which by the line above is 527 us against 385.
	 *
	 * THAT HALF IS FIXED -- the deal is least-loaded across a call now,
	 * see g->deal_load -- AND RAISING KMAX IS STILL A LOSS. An offline walk
	 * of the real .gguf geometry, scored with the line above, priced both
	 * halves separately. It reproduces the five rows of the stage table
	 * from the shapes alone (383 / 281 / 837 / 585 / 2121 us against the
	 * measured 392.7 / 276.4 / 845.0 / 573.6 / 2100.0) and it reproduces
	 * the 527 above, so it is describing this hardware and not a model of
	 * it. A whole TinyLLAMA token, in microseconds of hardware path:
	 *
	 *   KMAX 1024   index deal 48012    least loaded 47969
	 *   KMAX 2048   index deal 68064    least loaded 50410
	 *
	 * The index deal's 68064 is the +42% that was measured as "37% slower"
	 * on the board, from geometry alone. Fixing the deal takes almost all
	 * of it back -- and 50410 is still 5.1% WORSE than staying at 1024.
	 *
	 * WHICH IS ARITHMETIC RATHER THAN A SURPRISE, AND IT CLOSES THE
	 * IDEA. Merging two K slices into one removes ONE task, worth 36.8 us at
	 * the withdrawn fit and 4.81 to 7.7 as measured, which only makes the
	 * case below stronger,
	 * and hands the surviving slice both halves' bytes -- which on a
	 * 1.05 MB slice is 115 us. The task term is only 7.4 ms of a token
	 * against the per call term's 11.5, and the per call term is untouched
	 * by KMAX: the number of CALLS is set by how many times llama.c comes
	 * in, 65 or 89 or 113 a token, and no slicing changes it. So there was
	 * never 11.5 ms in reach here, only some fraction of 7.4 ms, and the
	 * bytes it moves onto one core cost more than it saves.
	 *
	 * Across the five real models the same walk says KMAX 2048 is a win on
	 * two (gemma3 -8.9%, phi3 -5.1%, both because their K is not a multiple
	 * of 1024 and a coarser cut spends fewer runt slices) and a loss or a
	 * wash on the other three. There is no consistent win, and every one of
	 * them costs the quantiser: the K slice IS the int4 group, and one
	 * scale for a 2048 long row measured 0.1067 relative error against
	 * group 32's 0.0666. The coupling stays.
	 *
	 * ONE CLAUSE OF THAT IS TRUE ONLY OF THIS SLICER, AND IT IS THE ONE
	 * THAT SOUNDS LIKE A LAW. "The bytes it moves onto one core cost more
	 * than it saves" describes a cut with ONE GLOBAL KMAX and ONE GLOBAL
	 * NMAX, where a tensor that stops needing a K cut becomes a SINGLE
	 * slice and takes a whole core's share of the bytes with it. That is a
	 * property of the cut this file makes, not of a wider K. Cut N at the
	 * same time and the bytes do not move at all: a call whose slices come
	 * out even splits its weight bytes in half whatever the cut, so the
	 * megabyte term on the busier core is the SAME and only the task term
	 * falls.
	 *
	 * AND THE TABLE BELOW IS SCORED WITH THE WITHDRAWN COEFFICIENT, SO
	 * EVERY PERCENTAGE IN IT IS FIVE TO EIGHT TIMES TOO LARGE.
	 *
	 * "The line above" is the 2026-08-31 stage fit, and its task term is
	 * refuted; see the withdrawal beside busy_us and beside DEAL_US_TASK.
	 * The table is simply tasks_removed * 36.8: Llama's 48825 -> 45587 is
	 * 3238 us over the 88 tasks it names, which is 36.795 us each. At the
	 * measured 4.81 (round 152) or the 7.7 and 3.2 the r412 counter reads
	 * on two models, those same 88 tasks are 423 to 678 us, so Llama is
	 * -0.87% to -1.39% and not -6.6%.
	 *
	 * AND THE BOARD HAS ALREADY RUN THE EXPERIMENT. r411 cut slices
	 * 937 -> 486, a 37% drop in tasks, and bought 1.2% of the token. At
	 * 36.8 us a task that cut should have bought about 7%. The lever is
	 * measured dead; this table is the only thing still saying otherwise.
	 *
	 * The numbers are LEFT as they were scored, because they are a
	 * record of what that exercise computed. What is withdrawn is the
	 * conclusion drawn from them, and the closing sentence of this comment
	 * with it: "the reachable part of the 7.4 ms task term" is the
	 * withdrawn fit's own task term, and at 4.81 us over 202 tasks it is
	 * 1.0 ms, not 7.4.
	 *
	 * THIS IS THE SECOND HALF OF A PARAGRAPH THAT WAS HALF CORRECTED
	 * EARLIER THE SAME DAY. Thirty lines up, the same 36.8 was annotated
	 * where it CLOSES an idea, and a cheaper task only strengthens a
	 * refusal so the correction was easy to make and easy to stop at. Here
	 * the same number OPENS one, and the correction runs the other way.
	 * Withdrawing a number means sweeping every direction it points, not
	 * every place it is spelled.
	 *
	 * Scored with the line above over the real .gguf geometry, with the cut
	 * chosen freely PER TENSOR and capped at K <= 4096 and N <= 8192 (the
	 * widest of each that has ever run on this board -- see round 322 for
	 * why K = 8192 is not on the list), a decode token's hardware path:
	 *
	 *   Llama-3.2-1B    48825 -> 45587 us   -6.6%   tasks_hi 176 -> 88
	 *   Qwen3-0.6B      38417 -> 36678      -4.5%
	 *   gemma-3-1b      53556 -> 45958     -14.2%
	 *   gemma-4-E2B     76583 -> 70311      -8.2%
	 *   Phi-3.5-mini   142567 -> 123752    -13.2%
	 *
	 * Llama's MB_hi is 308.9 on both sides of that, which is the whole
	 * point: 88 tasks came off and not one byte moved.
	 *
	 * AND IT IS THE CEILING OF SOMETHING THAT CANNOT BE BUILT. Every one
	 * of those cuts wants a dispatch of K = 2048 or wider under a group of
	 * 1024, and one dispatch cannot cover K wider than one group -- see the
	 * long note above tensor_grouped(), which is now a measurement rather
	 * than an assertion. Pin K at 1024, keep the same free choice of N, and
	 * the whole of the win is 0.0% on Llama, +0.3% on Qwen3, -1.9% on
	 * gemma3 and -0.7% on gemma4. Only Phi-3.5 finds anything, -5.7%, and
	 * that is the deal balancing its very large tensors rather than fewer
	 * tasks: its task count goes UP while its MB_hi falls 1014.7 to 930.6.
	 *
	 * So the reachable part of the 7.4 ms task term, without touching the
	 * quantiser, is a couple of percent on four models and a deal fix on
	 * the fifth. The rest of it is behind the group.
	 */
	unsigned long calls;       /* matvec and matvec_group entries */
	unsigned long tasks_hi;    /* tasks on whichever device got more */
	double mb_hi;              /* and megabytes on that device */
	/*
	 * HOW OFTEN CORE 0 WOULD HAVE TO CHANGE IOMMU DOMAIN -- THE CEILING
	 * ON attach-once, COUNTED HERE INSTEAD OF IN THE KERNEL.
	 *
	 * r413 §8 said this number needed a debug patch and therefore a flash,
	 * and r413 §7 guessed the answer was "nearly every job, so attach-once
	 * is a LOSS". Both were wrong, and the second one was wrong because it
	 * stopped at "one entity spans all cores" without reading how the
	 * scheduler picks within it.
	 *
	 * drm_sched_pick_best takes the FIRST STRICT MINIMUM (sched_main.c:976,
	 * `num_score < min_score`), so a tie always goes to sched_list[0], which
	 * is core 0. rocket_job_push arms and pushes inside one guard on
	 * rdev->sched_lock, which is per DEVICE and not per file, so two
	 * sequential submits from this thread are strictly ordered and the
	 * first one's score is visible to the second. And this file submits
	 * both devices before waiting on either -- see the note over `sent` --
	 * so when both are sent, file 0 arms against (0,0) and takes core 0,
	 * and file 1 arms against (1,0) and takes core 1.
	 *
	 *   both devices sent  -> core 0 gets domain 0, core 1 gets domain 1
	 *   only device 0      -> core 0 gets domain 0, core 1 idle
	 *   only device 1      -> core 0 gets domain 1 (a tie), core 1 idle
	 *
	 * So CORE 1 NEVER CHANGES DOMAIN, structurally, and core 0 changes only
	 * across a boundary where one side was a device-1-only call. That is
	 * exactly the case the note over `sent` already describes as the least
	 * loaded deal's new common case, and it is a quantity this file knows:
	 * a device with no slices contributes no megabytes.
	 *
	 * THIS IS A MODEL OF THE SCHEDULER, NOT A READING FROM IT. It is
	 * arithmetic over charsiu's own submit shape plus the tie rule above,
	 * and it is printed as such. Two things it cannot see:
	 *
	 *  - the (1,1) case is a RACE, not a guarantee. If device 0's job
	 *    retires in the microseconds between the two ioctls, core 0's score
	 *    is back to zero and file 1 ties onto core 0 as well -- which is a
	 *    flip this count does not have. So core 0's figure is a LOWER
	 *    bound.
	 *  - it assumes the two opens are the only entities on these cores.
	 *
	 * The number still settles the question r413 could not: if it comes
	 * back near zero, attach-once removes nearly every attach and detach in
	 * the run, and it was never "a saving that was not available".
	 */
	unsigned long dev_both, dev_only0, dev_only1;
	unsigned long core0_flips;
	int core0_dom;             /* -1 until the first call */
	/*
	 * AND THE SAME CALLS' TOTAL, WHICH IS WHAT MAKES mb_hi READABLE.
	 *
	 * mb_hi on its own cannot say whether a call was balanced: 16 MB on the
	 * busier core is perfect if the other core also carried 16 and a wasted
	 * core if it carried none. mb_hi / (mb_all / ndev) is 1.0 when the deal
	 * is even and 2.0 when one core did all of it.
	 *
	 * NOT g->weight_mb, WHICH LOOKS LIKE THE SAME NUMBER AND IS NOT.
	 * charsiu_npu_matmul adds to weight_mb and never calls account_call, so
	 * a run with any prefill in it has weight_mb counting bytes mb_hi never
	 * saw. This is summed in account_call, over exactly the calls the ratio
	 * is about.
	 */
	double mb_all;
	/*
	 * The normal equations for y = A + B * tasks + C * MB, and f_yy so the
	 * fit can say how well it fits.
	 *
	 * THE THREE PARTS ADDING TO THE TOTAL PROVES NOTHING. The first
	 * normal equation IS `A * n + B * sum(tasks) + C * sum(MB) = sum(us)`,
	 * so a least squares fit with an intercept splits the hardware path
	 * exactly, always, however badly the line describes the calls. What
	 * says it describes them is the residual, which needs sum(us * us).
	 */
	double f_n, f_t, f_m, f_tt, f_tm, f_mm, f_y, f_ty, f_my, f_yy;

	/*
	 * A wedged block answers every submit with a driver side timeout and
	 * the ioctl still returns success, so the only reliable detector is the
	 * clock. Three slow submits and this path retires itself.
	 */
	double slow_us, min_gbs;
	/*
	 * AND HOW OFTEN, because the one-shot message on its own is a
	 * MISLEADING INSTRUMENT and it cost two rounds of wrong hypothesis.
	 *
	 * Rounds 373, 374 and 374's repeat each printed one notice, always at
	 * K=2048 N=2048, and only ever in a long context run. That looked like
	 * the NPU idling across attention's 16 to 38 ms gaps and paying to wake
	 * up. It is not, and arithmetic settles it without a board round:
	 *
	 *   - the floor is a RATE, so the stall needed to trip it scales with
	 *     the tensor. o_proj is 2.1 MB and trips on 1.0 ms; down is 8.4 MB
	 *     and needs 4.2; the output head is 131 MB and needs 65.7. o_proj
	 *     is simply the most sensitive thing being watched.
	 *   - the GROUPED path has no check at all, so q, k, v, gate and up can
	 *     never trip it. Only three tensors are watched and o_proj is the
	 *     smallest of them.
	 *   - and it cannot be per token: o_proj at 0.84 GB/s would take 98 ms
	 *     rather than 8, and the token would be 180 ms instead of 90.
	 *
	 * So it is a rare stall, and a long run trips it because it has six
	 * times as many submits, not because of the gaps. Counting them says
	 * that outright instead of leaving it to be re-guessed.
	 */
	unsigned long slow_n;
	double slow_worst;
	unsigned slow_worst_k, slow_worst_n;
	int strikes, dead, nochain, slowed, nofini, inprep, plain;
	unsigned long kparts_calls;   /* charsiu_npu_part_end, for the report */
	unsigned long in_user_cleans; /* CHARSIU_NPU_USER_CLEAN */
	int poolread_set, packpool_set;
	int gfit;         /* CHARSIU_NPU_W4_GROUP_FIT, see eff_kmax() */
	int kfit;
	int even_ks;      /* K slices of equal width, see slice_k() */
	/*
	 * WHETHER KFIT COULD FIRE AT ALL, which is not the same question
	 * as whether it helped. The `ks--` below needs a REMAINDER: a model
	 * whose every K is a multiple of kmax has none, so KFIT leaves the
	 * dispatch plan byte for byte identical and any measured difference
	 * belongs to the measurement. A board round scored two such models as
	 * losses and would have kept the switch off for it.
	 */
	unsigned kfit_hits, kfit_seen;
	/*
	 * THE BUFFERS WITHOUT THE SLICING -- the control that separates
	 * what KFIT COSTS from what it BUYS. Turning KFIT on does two
	 * independent things: it widens five buffers to 2 * kmax, and it
	 * makes the last slice absorb the remainder. The first happens
	 * UNCONDITIONALLY, on every model, including the ones where no
	 * tensor can fire -- and those models measured a small consistent
	 * LOSS across two board rounds while their dispatch plan was
	 * provably identical in both arms. This flag does the widening and
	 * not the slicing, so the two can be priced apart instead of
	 * argued about.
	 */
	int kwide_only;
	/*
	 * one message per REASON; the pointer identifies it, see whine()
	 *
	 * IT HAS TO BE BIGGER THAN THE NUMBER OF REASONS. whine() records a
	 * message only if there is room, and a message it could not record is
	 * one it can never recognise again -- so past the end of this table
	 * the dedupe stops and the reason prints on EVERY call, which on a
	 * prefill is a line per tensor per row. There were 8 slots against 28
	 * call sites, so the last twenty were only quiet by never being the
	 * first eight to fire. 32 covers every site with room to add.
	 */
	const char *whined[32];
	unsigned n_whined;
	int serialpack;
	/*
	 * POOLING THE READ BACK IS MEASURED SLOWER AND IS OFF. It is a
	 * parallelisation over disjoint rows and nothing else -- the text is
	 * identical on all eight models, so it is CORRECT -- and it lost on
	 * every one of them, 5% to 18% of the whole prefill, with the read
	 * itself exactly DOUBLING. See the note above read_rows.
	 */
	int poolread;              /* 0 never, 1 always, 2 when m * n >= poolread_min */
	unsigned poolread_min;
	unsigned long bread_pooled, bread_serial;   /* slots read each way */
	/*
	 * HOW MANY TIMES Y IS WALKED, AND HOW FEW IT COULD BE. Every slot's
	 * read is one pass over its own range of the caller's Y: the first
	 * assigns and the K slices after it add. Fusing the slices a device
	 * holds for one output range would make that one pass instead of
	 * several.
	 *
	 * IT WAS WRITTEN AND IT LOST. CHARSIU_NPU_READ_FUSE is 2.3% slower
	 * on Llama-3.2-1B and flat on Qwen3, because it trades s sequential Y
	 * round trips for s scattered source streams and this loop is already
	 * bandwidth bound; the note above read_rows has the numbers. This used
	 * to read "whether that is worth writing depends entirely on how the
	 * deal spread the slices... count the passes before touching the
	 * loop", and anyone following the counter back from the stderr line
	 * landed here and read an open road. r412 did exactly that.
	 *
	 * The counters stay because they are the answer if the deal or KMAX
	 * ever changes, not because the loop is worth touching.
	 */
	unsigned long bread_passes, bread_ranges;
	uint64_t bseen_dev;        /* (device, output range) pairs seen this call */
	int read4;      /* CHARSIU_NPU_READ4: four rows off one line, default on */
	/*
	 * What fraction of every projection's OUTPUT CHANNELS the CPU keeps.
	 * 0 is the hardware doing all of it, which is every round before 371 --
	 * AND every round since, because 371 measured the split and it lost 42%
	 * at the first rung. See the withdrawal beside npu_entry.n_npu.
	 */
	double cpu_frac, cpu_frac_head;
	float *afscr;              /* the activation, rounded through fp16 */
	unsigned long slices;
};

static double now_us(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static unsigned env_u(const char *name, unsigned dflt)
{
	const char *e = getenv(name);

	return e ? (unsigned)strtoul(e, NULL, 0) : dflt;
}

/*
 * Say why, out loud, the first time.
 *
 * Round 315 ran a whole ladder in which the hardware never engaged, and the
 * text was right every time because the CPU quietly did the work. A silent
 * fallback is worse than a loud failure: it produces a result that looks like
 * evidence.
 */
/*
 * GROUPED SCALES FOR FREE, when the K slice IS the quantisation group.
 *
 * charsiu already cuts K into slices and sums their accumulators, so if each
 * slice covers exactly one group of the quantiser, the group's scale can be
 * applied to that slice's contribution on the way in and nothing extra has to
 * run on the hardware. Round 352's int4 sentence was English, on topic and
 * repetitive, which is what ONE absmax scale for a whole 2048 long row does to
 * four bits: measured offline, per channel RTN is 0.1067 relative error against
 * group 32's 0.0666.
 *
 * Set CHARSIU_NPU_KMAX and CHARSIU_NPU_W4_GROUP to the same value. The
 * condition is deliberately strict -- the slice must BE the group -- because a
 * slice covering part of a group would need a scale per part and there is
 * nowhere to put one.
 */
/*
 * AND "NOWHERE TO PUT ONE" IS A PROPERTY OF THE BLOCK, NOT A CHOICE THIS
 * FILE MADE. ONE DISPATCH CANNOT COVER K WIDER THAN ONE QUANTISATION GROUP.
 *
 * The sentence above was an assertion for a long time, and the obvious idea it
 * blocks -- decouple KMAX from W4_GROUP, dispatch K = 4096 with four groups of
 * 1024 scales in the weights, halve the task count without coarsening the
 * quantiser -- is worth a re-read of the register map every time somebody
 * notices the coupling. So here is why it does not work, in the form that
 * closes it.
 *
 * A dispatch produces ONE number per output channel. The CNA and the CORE
 * reduce over every input channel the dispatch was handed, and everything that
 * can touch the result afterwards lives in the DPU: BS, BN, EW and the output
 * convert, in that order, every one of them indexed by OUTPUT channel and every
 * one of them running AFTER the reduction. Their operand surfaces come from the
 * DPU_RDMA, whose DATA_CUBE_CHANNEL at 0x5014 is the output channel count.
 * Nothing in the map segments the K reduction or writes a partial sum per range
 * of K -- DPU_SURFACE_ADD at 0x40c0 comes closest and it ADDS surfaces, with no
 * per-surface operand. So the limit is not the coefficient FORMAT, which is
 * only a table of ceil(n/8) 64 byte records plus one fp16 a channel and could
 * be widened in an afternoon. It is the accumulator, which cannot.
 *
 * On the int4 path charsiu does not even use the DPU's multiplier: acc_out
 * forces the whole vendor output stage on, the requant reads identity
 * (0x40ac/b0/b4 = 0, 1, 0), the raw accumulator comes back and the group scale
 * is applied on the CPU by scaled_add. That is why the gather in add_slice can
 * take ONE scale a channel for the slice and no more.
 *
 * Both ways round it close. A factor folded into the ACTIVATION has to be the
 * same for every output channel -- which is exactly why the per k AWQ factor in
 * npuquant.c is free, and exactly why a per (channel, group) scale is not.
 * Folding it into the WEIGHTS means multiplying a four bit code by a ratio and
 * rounding it back into four bits, which is per channel quantisation with extra
 * steps.
 *
 * AND THE VENDOR'S K = 4096 DISPATCH IS NOT DOING WHAT OURS WOULD HAVE TO.
 * That is the part worth having, because their compiled streams are the only
 * evidence available for what this block will accept, and the shape of their
 * cut -- 2 x K=2048 N=1024 for q and o, 2 x K=2048 N=4096 for gate and up,
 * 4 x K=4096 N=1024 for down, against our 1024 wide K pieces -- reads like a
 * demonstration that a wide K under a fine group runs. It is not one.
 *
 * Read out of Llama-3.2-1B-Instruct-rk3576-w4a16.rkllm with
 * tools/rkllm_regcmd.py, three things say so and they agree:
 *
 *   - the weight byte count in CNA 0x101c is EXACTLY ic * oc / 2. 0x100000 at
 *     K=2048 N=1024, 0x200000 at K=4096 N=1024. Nibbles and nothing else;
 *     there is no room beside them for a scale table;
 *   - the int4 convolution stream carries no DPU_RDMA registers at all, so no
 *     coefficient surface is fetched for it -- 0x5020 and 0x5024 are never
 *     written; and
 *   - its requant is the identity, 0x40ac/b0/b4 = 0, 1, 0, the same three
 *     values this file copies.
 *
 * So no per group scale enters their dispatch either. And the file says what
 * their group actually is, in the open: the scales are stored as contiguous
 * fp32 runs and the length of a run is the tensor's OUTPUT CHANNEL COUNT.
 * Layer 0 begins at byte 0x1fc77da0 and goes 2048, 512, 512, 2048, 8192, 8192,
 * 2048 -- q, k, v, o, gate, up, down -- each run followed by an equally long
 * run of integer valued floats, which is the zero point. That block repeats for
 * 16 layers, and the embedding and head share one run of 128256. 505088 scales
 * for 1235746816 weights.
 *
 * AND THE RUNS WERE IDENTIFIED RATHER THAN GUESSED, because a length on its
 * own could be a norm. Correlating each run ELEMENT BY ELEMENT against the per
 * row dynamic range of the matching tensor in the q8_0 copy of the same model
 * gives +0.93 for attn_q, +0.97 for attn_k, +0.91 for attn_v, +0.97 for
 * attn_output, +0.99 for ffn_gate, +0.84 for ffn_up and +0.98 for ffn_down.
 * Row r of the run is the scale of row r of that tensor. (The ratio of range to
 * scale is not the same constant across the seven -- 4.4 on attn_q against 15.2
 * on attn_output -- which is the other half of the point: their quantiser is
 * doing something to the weights before it rounds them, and getting quality out
 * of one scale a row is a quantiser result, not a dispatch one.)
 *
 * ONE SCALE AND ONE ZERO POINT PER ROW. Their group is the whole of K, 8192
 * long for down. A per row scale factors straight out of a K sum, so their K
 * cut is free the way an UNGROUPED tensor's K cut is free here, and they choose
 * 4096 because 8192 does not run (round 322 hit the same wall from the other
 * side: 0.65 GB/s and 131 job timeouts) and choose N to hand the second core an
 * equal share. Their wide K is not a finer group surviving a wide dispatch. It
 * is no group at all.
 *
 * WHICH ALSO PRICES THE ONLY DOOR LEFT, and it is a quantiser question rather
 * than a dispatch one: go where the vendor is, one scale a row, and pay for it
 * with a calibrated quantiser instead of RTN. Measured offline on the real
 * weights with this file's own rule (d = vmax / -8), relative Frobenius error
 * of the reconstruction, group 1024 against one scale a row: attn_q 0.1427 ->
 * 0.1518, attn_output 0.1622 -> 0.1783, ffn_down (K = 8192) 0.1402 -> 0.1707.
 * The per k AWQ factor takes most of that back on the K = 2048 tensors (attn_q
 * 0.1409, attn_output 0.1596, both BELOW the grouped number) and does not on
 * ffn_down, which is the one that would gain the most tasks. Weight error is
 * not the objective -- npuquant.c says why -- so that is a starting price, not
 * a verdict.
 */
/*
 * acc[j] += fo[j] * sc[j], AND BIT FOR BIT WHAT THE SCALAR LOOP DID.
 *
 * Two things make that claim checkable rather than hopeful. The elements are
 * independent -- each j lands in its own accumulator, so there is no reduction
 * whose order could change. And the product of two floats has at most 48
 * significant bits, which is exact in a double, so the scalar loop's
 * (float)((double)a * (double)b) is the correctly rounded float product and
 * nothing else.
 *
 * THE BARRIER IS LOAD BEARING. Without it the compiler fuses the multiply
 * and the add into fmla, which rounds ONCE where the source rounds twice, and
 * 460190 of 20.5 million accumulations came out different in the host check.
 * The cast in the scalar tail is the same barrier written in C.
 */
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
static void scaled_add(float *acc, const float *fo, const float *sc, unsigned n)
{
	unsigned j = 0;

	for (; j + 4 <= n; j += 4) {
		float32x4_t p = vmulq_f32(vld1q_f32(fo + j), vld1q_f32(sc + j));

		__asm__("" : "+w"(p));
		vst1q_f32(acc + j, vaddq_f32(vld1q_f32(acc + j), p));
	}
	for (; j < n; j++)
		acc[j] += (float)((double)fo[j] * (double)sc[j]);
}
#else
static void scaled_add(float *acc, const float *fo, const float *sc, unsigned n)
{
	for (unsigned j = 0; j < n; j++)
		acc[j] += (float)((double)fo[j] * (double)sc[j]);
}
#endif

/*
 * ---- ONE PASS FOR AN UNGROUPED int4 TENSOR OF ONE K SLICE ----
 *
 * CHARSIU_NPU_FAST_CONVERT (default on, =0 the control). q, k, v, gate, up
 * and the head of a K = 1024 model are ungrouped (one scale a row, kgroup ==
 * K) and one K slice each, and their gather was three passes: zero accf, add
 * the slice into it, then y = (float)(((double)accf + 0.0) * scale). On the
 * CM5 that was 38 us of gate+up's 50 us tail.
 *
 * It is one multiply. accf = 0.0f + fo is fo with -0 made +0; adding a double
 * +0.0 to that changes nothing; and the double product of two floats is EXACT
 * (24 + 24 significand bits < 53), so rounding it to float once is precisely
 * the correctly rounded float product -- including overflow to inf and a
 * subnormal result, since there is only the one rounding. So y = (0.0f + fo)
 * * scale in float, vectorised, gives the same bits, and the zero add stays
 * (behind a barrier the compiler cannot fold away).
 */
static int fast_convert_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_FAST_CONVERT", 1);
	return v;
}

static void convert_one(float *y, const float *fo, const float *sc, unsigned n)
{
	unsigned j = 0;
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	float32x4_t z = vdupq_n_f32(0.0f);

	__asm__("" : "+w"(z));
	for (; j + 4 <= n; j += 4) {
		float32x4_t a = vaddq_f32(z, vld1q_f32(fo + j));

		vst1q_f32(y + j, vmulq_f32(a, vld1q_f32(sc + j)));
	}
#endif
	for (; j < n; j++) {
		volatile float a = 0.0f + fo[j];

		y[j] = (float)((double)a * (double)sc[j]);
	}
}

/*
 * THE CPU'S SHARE OF A PROJECTION, run in the window the calling thread
 * currently spends BLOCKED in prep_bo.
 *
 * y[r] = sum over groups of scale[r][g] * sum over the group of code * a,
 * which is the same arithmetic the hardware does: the same int4 codes, the
 * same per group scale, and an activation rounded through fp16 first so both
 * halves of the split see the same numbers. The kernel is
 * charsiu_cpu_rows_w4 in cpurows.h.
 *
 * ONE THREAD WAS THE DESIGN, AND THE REASON GIVEN FOR IT WAS THE WRONG ONE.
 * Round 370 measured the CPU reading memory at 7.13 GB/s on one thread, 6.65
 * on two and 6.32 on four, and concluded that a fan out would buy nothing.
 * Round 371 then found the rows COMPUTE bound -- one A72 dequantising int4 is
 * about sixteen times slower a row than the NPU, at well under 1 GB/s -- so
 * the controller figure was never the limit. The RK3588's share (r462) only
 * paid once it ran on the pool's four cores.
 *
 * CHARSIU_NPU_CPU_POOL=1 (the default whenever there is a share at all, which
 * there is not unless CHARSIU_NPU_CPU_FRAC is set) cuts the rows across the
 * thread pool in items of CPU_POOL_GRAIN rows; =0 is the one thread control.
 * Rows are independent, so the bits are the same either way: see the note on
 * charsiu_cpu_rows_w4 and tests/cpu_rows_pool.c.
 */
#define CPU_POOL_GRAIN 8u
/* wider than this is the output head, for CHARSIU_NPU_CPU_FRAC_HEAD */
#define CPU_HEAD_N 32768u
/* charsiu_npu_matvec_group refuses a group of more than eight */
#define CPU_ROWS_MAXE 8u

static int cpu_pool_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_CPU_POOL", 1);
	return v;
}

/* the CPU's rows of up to a group's members, as one row space for the pool */
struct cpu_rows_job {
	unsigned ne;
	const struct npu_entry *e[CPU_ROWS_MAXE];
	float *y[CPU_ROWS_MAXE];
	unsigned base[CPU_ROWS_MAXE + 1];   /* prefix of the rows */
	const float *af;
};

static void cpu_rows_range(void *ctx, uint64_t r0, uint64_t nr)
{
	const struct cpu_rows_job *j = ctx;
	unsigned lo = (unsigned)r0, hi = (unsigned)(r0 + nr);

	for (unsigned m = 0; m < j->ne && lo < hi; m++) {
		unsigned b0 = j->base[m], b1 = j->base[m + 1];
		const struct npu_entry *e = j->e[m];
		const struct npu_tensor *t;
		unsigned a, z;

		if (hi <= b0 || lo >= b1)
			continue;
		t = e->t;
		a = (lo > b0 ? lo : b0) - b0;
		z = (hi < b1 ? hi : b1) - b0;
		charsiu_cpu_rows_w4(e->cq, t->scale, t->k,
				    t->kgroup ? t->kgroup : t->k, e->n_npu,
				    a, z, j->af, j->y[m]);
	}
}

/*
 * Every member of es[] that has a CPU share computes it: on the pool when
 * there is one and CHARSIU_NPU_CPU_POOL allows it, otherwise here. Returns
 * the rows done, for the price line at close.
 */
static unsigned long cpu_rows_n(const struct npu_entry *const *es,
				float **ys, unsigned n, const float *af)
{
	struct cpu_rows_job j;
	unsigned total = 0;

	j.ne = 0;
	j.af = af;
	for (unsigned i = 0; i < n && j.ne < CPU_ROWS_MAXE; i++) {
		const struct npu_entry *e = es[i];

		if (!e->cq || e->n_npu >= (unsigned)e->t->n)
			continue;
		j.e[j.ne] = e;
		j.y[j.ne] = ys[i];
		j.base[j.ne] = total;
		total += (unsigned)e->t->n - e->n_npu;
		j.ne++;
	}
	j.base[j.ne] = total;
	if (!total)
		return 0;
	if (cpu_pool_on() && charsiu_threads() > 1 && total > CPU_POOL_GRAIN)
		charsiu_parallel_for_grain(cpu_rows_range, &j, total,
					   CPU_POOL_GRAIN);
	else
		cpu_rows_range(&j, 0, total);
	return total;
}

/*
 * THE THRESHOLD IS RESOLVED ON FIRST USE, NOT AT OPEN.
 *
 * charsiu_pool_min needs the thread count and the pool does not exist when the
 * device is opened -- charsiu_run never calls charsiu_threads_start, so
 * charsiu_threads() returns 1 there and charsiu_pool_min says "never pool".
 * That shipped once and made prefill's read 4.3x slower.
 *
 * AND A SEPARATE FLAG, NOT A ZERO SENTINEL. The first version of this fix
 * read the env with a default of 0 and treated a zero field as "not resolved
 * yet" -- so CHARSIU_NPU_POOL_READ_MIN=0, which means "threshold zero, always
 * pool", got silently replaced by the derived value. That is the same disease
 * as the thirteen switches fixed this morning: `=0` not meaning what it says.
 */
static size_t poolread_min(struct charsiu_npu *g)
{
	if (!g->poolread_set) {
		const char *e = getenv("CHARSIU_NPU_POOL_READ_MIN");

		g->poolread_min = e && *e
			? (unsigned)strtoul(e, NULL, 0)
			: (unsigned)charsiu_pool_min(573.44, charsiu_threads());
		g->poolread_set = 1;
	}
	return g->poolread_min;
}

static unsigned packpool_min(struct charsiu_npu *g)
{
	if (!g->packpool_set) {
		const char *e = getenv("CHARSIU_NPU_PACK_POOL_MIN");

		g->packpool_min = e && *e
			? (unsigned)strtoul(e, NULL, 0)
			: (unsigned)charsiu_pool_min(1.12, charsiu_threads());
		g->packpool_set = 1;
	}
	return g->packpool_min;
}

/*
 * IS THIS TENSOR FOUR BITS ON THE WIRE?
 *
 * NOT THE SAME QUESTION AS g->w4, WHICH IS WHAT THE DEVICE WAS OPENED FOR.
 * A device holds one register program per slice, so the width can be a
 * property of the tensor rather than of the device, and CHARSIU_NPU_INT8_LAYERS
 * wants exactly that: eight bits for the first blocks and four for the rest,
 * on one open device, for int8's answer at int4's bandwidth.
 *
 * This step threads the tensor to every site that asks, and still returns the
 * device's answer, so it is bit identical. Changing WHAT it answers is the
 * next step and is this one function.
 *
 * The two directions are not symmetric and only one of them is new. An int8
 * DEVICE carrying int4 codes already works and every vision tower does it --
 * pack_rows UNPACKS them, one byte a code, so those weights go on the wire at
 * int8's width. That is int4's answer at int8's bandwidth, which is the
 * inverse of what the knob is for, and it is why opening a mixed model as int8
 * is not the cheap way round this.
 */
static int w4_for(const struct charsiu_npu *g, const struct npu_tensor *t)
{
	(void)t;
	return g->w4;
}

static int tensor_grouped(const struct charsiu_npu *g, const struct npu_tensor *t)
{
	return w4_for(g, t) && t->kgroup && t->kgroup < t->k &&
	       (t->k % t->kgroup) == 0 && t->kgroup <= (uint64_t)g->kmax;
}

/* see convert_one */
static int convert_one_for(const struct charsiu_npu *g,
			   const struct npu_entry *e)
{
	return fast_convert_on() && w4_for(g, e->t) && !tensor_grouped(g, e->t)
	       && !g->plain && !g->midrise && !g->exact8 && !e->cq &&
	       e->k_slices == 1 && e->n_npu == (unsigned)e->t->n;
}


/*
 * THE SLICE WIDTH FOR THIS TENSOR, which is not always KMAX.
 *
 * One dispatch cannot cover K wider than one quantisation group: the hardware
 * sums a whole slice into one accumulator per output channel and the CPU
 * multiplies by that slice's single scale afterwards, so a slice spanning two
 * groups would apply the first group's scale to both. That is why the
 * condition above used to be kgroup == kmax.
 *
 * It only ever needed kgroup <= kmax. A grouped tensor slices at its own
 * group; an ungrouped one, and every int8 one, slices at KMAX as before. Every
 * buffer in this file is sized by kmax_wide(), so a narrower slice fits what
 * is already allocated.
 *
 * With CHARSIU_NPU_W4_GROUP_FIT off, npuquant only ever emits kgroup == the
 * requested width or kgroup == k, so this returns exactly what it used to.
 */
static unsigned eff_kmax(const struct charsiu_npu *g, const struct npu_tensor *t)
{
	return tensor_grouped(g, t) ? (unsigned)t->kgroup : g->kmax;
}

/*
 * ONCE PER REASON, NOT ONCE PER RUN.
 *
 * This printed the first refusal and then went silent for the rest of the
 * process, which is exactly backwards: the first refusal is usually a tensor
 * nobody cares about and the interesting one comes later. A gemma3 run with
 * CHARSIU_NPU_MAXN=262144 staged 182 tensors of 183 -- the 128256 wide output
 * head, forty percent of its token, silently stayed on the CPU -- and the log
 * carried no reason at all because something earlier had already used up the
 * one message.
 *
 * A reason is a string literal here, so comparing the POINTER is enough to
 * tell two apart, and eight of them is more than this file has.
 */
static void whine(struct charsiu_npu *g, const char *what, unsigned k, unsigned n)
{
	unsigned i;

	/*
	 * NOT INTO A CONVERSATION. "NOT on the NPU -- int4 computes one row
	 * (K=2048 N=8192)" is exactly the line a board round needs and exactly
	 * the line somebody who typed a question should never see. It is not an
	 * error: the tensor took the CPU and the answer is correct.
	 */
	if (!charsiu_diag())
		return;
	for (i = 0; i < g->n_whined; i++)
		if (g->whined[i] == what)
			return;
	if (g->n_whined < sizeof(g->whined) / sizeof(*g->whined))
		g->whined[g->n_whined++] = what;
	fprintf(stderr, "charsiu: NOT on the NPU -- %s (K=%u N=%u)\n", what, k, n);
}

/*
 * THE WIDEST K A SINGLE SLICE CAN CARRY. Every buffer that holds one must
 * be sized by this and not by kmax.
 *
 * CHARSIU_NPU_KFIT makes the last K slice ABSORB the remainder instead of
 * being it -- the `ks--` in charsiu_npu_add -- so that slice runs from a kmax
 * boundary to the end of the tensor and is up to 2 * kmax - 1 wide.
 *
 * When KFIT was written, scratch and wpack were widened for it and the
 * BATCHED buffers were not: bin_stride, bscr and bq were all still kmax * m.
 * The batched packer gathers one slice's whole K into bscr, quantises it into
 * bq and packs it into bin at bin_stride, so all three overran by up to 2x.
 * bscr and bq are plain mallocs, so the board answered with
 *
 *     malloc(): corrupted top size
 *     Aborted
 *
 * on the first staged model, every time, on gemma-3-1b and gemma-4-E2B alike.
 *
 * AND NO HOST COULD SEE IT. With no /dev/accel the NPU never opens, nothing
 * is staged and no batched buffer is allocated, so KFIT measured "text
 * identical and slightly faster" on the desk while it aborted on the card.
 * The switch had sat in this tree described as written, legal and default
 * off, and the round that priced it repeated "already legal". Nothing had
 * ever run it.
 *
 * One function, so the fifth place that needs this bound cannot be the one
 * that gets forgotten.
 */
static size_t kmax_wide(const struct charsiu_npu *g)
{
	return (size_t)g->kmax * ((g->kfit || g->kwide_only) ? 2 : 1);
}

struct charsiu_npu *charsiu_npu_open(unsigned max_k, unsigned max_n,
				     unsigned max_tensors)
{
	return charsiu_npu_open_mode(max_k, max_n, max_tensors, -1);
}

/*
 * want_w4 = -1 ASKS THE ENVIRONMENT, 0 AND 1 DECIDE.
 *
 * A caller that batches cannot let the environment choose. w4a16 computes
 * exactly one row whatever it is asked for -- five rounds established that and
 * no register changes it -- so a vision tower whose device opened in int4
 * because the runner's config sets CHARSIU_NPU_W4V=1 would dispatch its 1024
 * patches ONE AT A TIME. It would still be correct, and it would be slower than
 * the CPU it was moved off.
 */
/* defined after charsiu_npu_close, where the hold is dropped too */
static void qos_hold(struct charsiu_npu *g, int say);
static void cpu_hold(struct charsiu_npu *g, int say);
static void cpu_release(struct charsiu_npu *g);

/*
 * A SECOND, EIGHT BIT DEVICE FOR CHARSIU_NPU_INT8_LAYERS (see `alt`), unless
 * CHARSIU_NPU_INT8_ALT=0. No eight bit layers (npu_int8_layers), no device.
 */
static int mixed_alt_wanted(void)
{
	/*
	 * AND NOT UNDER THE TWO SWITCHES THAT CHANGE npu_matvec's FORMULA FOR
	 * EVERY TENSOR: A16 dots the float activation, and the midrise grid
	 * adds a half step. exact8 reproduces the plain formula only.
	 */
	return npu_int8_layers() && charsiu_env_flag("CHARSIU_NPU_INT8_ALT", 1) &&
	       !charsiu_env_flag("CHARSIU_NPU_A16", 0) &&
	       !charsiu_env_flag("CHARSIU_NPU_W4_MIDRISE", 0);
}

/* an id alt handed out, as the main device hands it on; see `alt` */
#define NPU_ALT_ID 0x100000

/*
 * IS THIS ONE OF alt's IDS? Then it goes to alt, under alt's own number.
 *
 * A batched call that goes to alt first writes out the main device's deferred
 * gather, if it owes one. It reads another Y and another buffer, so this is
 * only earlier than the flush the caller already owes, never different.
 */
static int alt_id(const struct charsiu_npu *g, int id)
{
	return g && g->alt && id >= NPU_ALT_ID;
}

/*
 * exact8's dequantise, which is npu_matvec's for a tensor with one scale a
 * row, written the same way: acc = 0.0 + part * scale, then (float)(acc * d1).
 * The 0.0 is kept because npu_matvec starts its accumulator there, and
 * 0.0 + -0.0 is +0.0.
 */
static inline float exact8_y(int32_t acc, float scale, float d1)
{
	double v = 0.0;

	v += (double)acc * scale;
	return (float)(v * d1);
}

/*
 * THE FLOAT HALF OF A SPLIT ACTIVATION (charsiu_act's osplit). The int8 device
 * was packed zeros for the row's outlier channels, so y still owes
 * W[:, oi] * ov. npu_matvec adds it after its own dequantise, and so does
 * every path here, which keeps the token loop, the batch and the CPU
 * reference one arithmetic. SmolLM2-1.7B in eight bits does not talk without
 * it: one channel at the first token is a hundred times the vector's RMS.
 */
static void ex8_outliers(const struct charsiu_npu *g, const struct npu_entry *e,
			 const struct charsiu_act *a, float *y)
{
	if (!g->exact8 || !a->no)
		return;
	npu_outlier_prepare((struct npu_tensor *)e->t, (unsigned)a->no, a->oi);
	npu_outlier_add(e->t, (unsigned)a->no, a->oi, a->ov, y, 0, e->t->n);
}

int charsiu_npu_splits(const struct charsiu_npu *g)
{
	return g && (g->exact8 || g->alt);
}

static int alt_ids(const struct charsiu_npu *g, const int *ids, unsigned n)
{
	unsigned i, k = 0;

	for (i = 0; i < n; i++)
		k += alt_id(g, ids[i]) ? 1u : 0u;
	return k == 0 ? 0 : k == n ? 1 : -1;    /* -1: a group across both */
}

/*
 * A GROUP ACROSS THE TWO WIDTHS, AS A GROUP PER DEVICE.
 *
 * A group used to be refused whole when its members sat on both devices (an
 * eight bit attn_q beside four bit k and v), and the caller then paid one
 * submit and one fence per tensor. The members of one device still share an
 * input and still go as one call, so q | k v is two calls and not three. One
 * against one (gate | up) has nothing to join and keeps the caller's per
 * tensor calls, whose batched form also overlaps their reads.
 *
 * ONE DEVICE AFTER THE OTHER, never both in flight: each opens two files, so
 * two jobs with the SAME CBUF window could land on the two cores together,
 * which is the pair round 363 saw corrupt each other.
 *
 * Fills ord with the int4 members first, returns how many they are, or 0
 * when there is nothing to join. CHARSIU_NPU_GROUP_SPLIT=0 is the control.
 */
static unsigned alt_split(const struct charsiu_npu *g, const int *ids,
			  unsigned n, unsigned *ord)
{
	static int on = -1;
	unsigned na = 0, w = 0;

	if (on < 0)
		on = charsiu_env_flag("CHARSIU_NPU_GROUP_SPLIT", 1);
	if (!on || n < 3)
		return 0;
	for (unsigned i = 0; i < n; i++)
		if (!alt_id(g, ids[i]))
			ord[w++] = i;
	na = w;
	for (unsigned i = 0; i < n; i++)
		if (alt_id(g, ids[i]))
			ord[w++] = i;
	return na;
}

/*
 * CHARSIU_NPU_ALT_SHARE=1 (default with two files on a board of up to 8 GB,
 * whose memory cannot fill them): the eight bit
 * device uses the main device's open files instead of two of its own.
 *
 * rocket gives every open file an IOMMU domain. A kernel that keeps the
 * domain attached between jobs (Armbian's) still detaches and attaches it
 * when the next job on a core comes from another file, and a mixed model goes
 * from one device to the other and back in every layer that has both widths:
 * 42 times a token on Qwen3-0.6B's default mix. With the files shared there is
 * one domain a core for both. The jobs, their registers and the arithmetic are
 * the same; only the addresses move. The two devices' buffers then share each
 * file's 4 GB of device addresses, so a model near that limit must not use it.
 * TaishanPi 3M, the same text: Qwen2.5-0.5B Q4_0, a file with no step table,
 * 29.2 -> 31.1 tok/s, Qwen3-0.6B 27.4 -> 27.8.
 */
static const struct charsiu_npu *open_shares;

struct charsiu_npu *charsiu_npu_open_mode(unsigned max_k, unsigned max_n,
					  unsigned max_tensors, int want_w4)
{
	const struct charsiu_npu *share = open_shares;
	struct charsiu_npu *g = calloc(1, sizeof(*g));
	unsigned ns, ks;

	if (!g)
		return NULL;
	g->qos_fd = -1;
	g->dev_shared = share != NULL;
	g->dev[0] = share ? share->dev[0] : charsiu_open(NULL);
	g->ndev = 1;
	g->core0_dom = -1;   /* no call has landed yet; see core0_flips */
	/* charsiu_env_flag, NOT `!getenv`. As an existence test
	 * CHARSIU_NPU_ONEDEV=0 -- the spelling anybody reaching for two cores
	 * would write -- turned the second core OFF, and round 150 wants this
	 * variable as the named knob of a paired arm. Same shape as
	 * CHARSIU_NPU=0 opening the NPU. */
	if (share) {
		g->dev[1] = share->dev[1];
		g->ndev = share->ndev;
	} else if (g->dev[0] && !charsiu_env_flag("CHARSIU_NPU_ONEDEV", 0)) {
		g->dev[1] = charsiu_open(NULL);
		if (g->dev[1])
			g->ndev = 2;
		else
			fprintf(stderr, "charsiu: only one NPU file could be "
				"opened; the second core stays idle\n");
	}
	if (!g->dev[0]) {
		free(g);
		return NULL;
	}
	/*
	 * The defaults are the widest slice MEASURED to give identical tokens,
	 * not the narrowest that was ever verified.
	 *
	 * Round 321 swept them and the cost turned out to be per TASK rather
	 * than per submit -- round 319 had varied tasks per submit at a fixed
	 * 606 slices and got a flat line, so the two sweeps together say the
	 * submit is nearly free and the task is about 35 us:
	 *
	 *   slices  606    542    319    287
	 *   tok/s   5.55   5.62   5.83   5.90
	 *
	 * Round 322 pushed it further and found the limit is on K and not on N:
	 *
	 *   slices  287    192    144    128
	 *   tok/s   5.90   6.08   6.09   0.55 <- K=8192, 131 job timeouts
	 *
	 * N = 8192 DOES NOT WEDGE. That is the shape round 313 needed a power
	 * cycle to escape, so 313's hang was the requantised byte output or the
	 * 67 MB coefficient buffer, NOT the width. K = 8192 is the one that
	 * collapses, to 0.65 GB/s, and it collapses rather than hanging.
	 */
	/*
	 * NMAX CAN ONLY ACT WHILE IT IS BELOW CHARSIU_NPU_MAXN, and both
	 * default to 8192.
	 *
	 * MAXN is the pool's staging gate -- `w->ne[1] <= pool_maxn()` in
	 * npupool.c, above which the tensor never reaches this file at all --
	 * and NMAX slices the n of a tensor that did. So a slice needs
	 * NMAX < n <= MAXN, and at the library defaults that set is EMPTY:
	 * raising NMAX does nothing except enlarge `scratch` and `wpack`,
	 * which are sized by it.
	 *
	 * It is not inert in practice, because the board config raises MAXN to
	 * 262144 -- that is what lets NMAX 8192 cut a 128256 wide head into
	 * sixteen. But the two knobs bound the same quantity and the tighter
	 * one wins silently, which is the shape that hid a third of AWQ behind
	 * its clamp until 2026-09-10.
	 */
	g->nmax = env_u("CHARSIU_NPU_NMAX", 8192);
	/*
	 * 4096 IS THE CODE DEFAULT AND THE LANGUAGE MODEL NEVER USES IT.
	 * llama_auto_kmax() pins KMAX to 1024 before charsiu_npu_open, so every
	 * decode and every quality number in this tree is at 1024. This value
	 * is what a caller that does NOT go through that path gets, and there
	 * are two of them: the vision tower and the whisper encoder, which call
	 * charsiu_pool_init directly.
	 *
	 * SO THE TOWERS SLICE AT 4096 AND THE MODEL SLICES AT 1024, AND NO
	 * ROUND HAS COMPARED THEM. Round 418 established what kind of question
	 * that is, which is narrower than it looks: both towers pass want_w4=0,
	 * so they open int8, and tensor_grouped's first condition is w4_for --
	 * they are never grouped and the group width cannot reach them. int8
	 * also accumulates its slices as int32 rather than float, so the split
	 * is exact and the slice width cannot move their answer either.
	 *
	 * What is left is speed, and it is unmeasured. CHARSIU_NPU_KMAX moves
	 * it for a tower the same way it does for anything else.
	 */
	g->kmax = env_u("CHARSIU_NPU_KMAX", 4096);
	g->slow_us = (double)env_u("CHARSIU_NPU_SLOW_US", 100000);
	/*
	 * IT DOES NOT SPLIT THE SUBMIT. Whatever its name and its older
	 * comment suggested, the only thing that reads `nochain` scales the
	 * slow-job threshold by the chain length. Setting it changes what
	 * gets WARNED about, never what gets submitted.
	 */
	g->nochain = charsiu_env_flag("CHARSIU_NPU_NOCHAIN", 0);
	/*
	 * 0 is unlimited. A cap exists because the output head is 126 chained
	 * tasks and 253 buffer handles in one submit, and it reached only
	 * 4.2 GB/s where an eight task submit reaches 10.
	 */
	/*
	 * AND IT HAS NEVER CAPPED ANYTHING. `maxtask` is assigned here and
	 * read NOWHERE in this tree. The paragraph above describes the
	 * measurement that motivated it -- the head's 126 chained tasks at
	 * 4.2 GB/s against an eight task submit's 10 -- and that hypothesis
	 * has therefore never had a working control: every round that set
	 * CHARSIU_NPU_MAXTASK to test it measured its own baseline twice.
	 *
	 * CHARSIU_NPU_NOCHAIN is the same story with a smaller blast radius:
	 * it is read once, and only to scale the slow-job threshold, not to
	 * split the submit its own comment claims it splits.
	 *
	 * A variable that is read and then ignored is worse than one that does
	 * not exist, because a round can be built on it. It says so now, and
	 * it will keep saying so until something reads it.
	 */
	g->maxtask = env_u("CHARSIU_NPU_MAXTASK", 0);
	if (g->maxtask) {
		static int said;

		if (!said++)
			fprintf(stderr, "charsiu: CHARSIU_NPU_MAXTASK=%u is "
				"IGNORED -- nothing in this tree reads it, so "
				"this run is the same as one without it\n",
				g->maxtask);
	}
	/*
	 * THE RETIREMENT GUARD WAS BLIND TO A THIRTEEN FOLD SLOWDOWN.
	 *
	 * Round 322's K = 8192 rung ran at 0.65 GB/s with 131 driver timeouts
	 * and 3718 IOMMU errors, and nothing printed: the budget is 100 ms plus
	 * a millisecond a megabyte, which is 1 GB/s, and 0.65 sat just under it
	 * while every submit stayed inside the flat allowance.
	 *
	 * Retiring the path on that would be wrong -- the answers were still
	 * correct, it was only slow -- so this is a separate, non fatal notice.
	 * "It stopped answering" and "it is thirteen times slower than it has
	 * ever been" are different things and a run should say which.
	 */
	g->min_gbs = (double)env_u("CHARSIU_NPU_MIN_MBPS", 2000) / 1000.0;
	g->max_n = max_n;
	g->ent_cap = max_tensors;

	/*
	 * AN EMPTY VALUE MEANS OFF, and it did not. `!= NULL` makes
	 * CHARSIU_NPU_W4V= turn int4 ON, which is the opposite of what anybody
	 * types it for, and there is no other way to get int8 past a runner
	 * that sets the variable itself. A board round meant to measure the
	 * int8 batched path ran int4 and said so in its own report, which is
	 * the only reason it was caught.
	 *
	 * `*e != '0'` is what npu_mode() and act_set() in this tree already do.
	 */
	if (want_w4 >= 0) {
		g->w4 = want_w4 ? 1 : 0;
	} else {
		const char *e4 = getenv("CHARSIU_NPU_W4V");

		g->w4 = e4 && *e4 && *e4 != '0';
	}
	/*
	 * SKIP THE FLUSH ON A BUFFER THE CPU ONLY READ.
	 *
	 * fini_bo is dma_sync_sgtable_for_device, which on arm64 CLEANS every
	 * line of the buffer to the point of coherency. That is what a buffer
	 * the CPU WROTE needs -- the activation buffer does need it -- but an
	 * output buffer is only ever read here, so its lines are clean already
	 * and the walk writes nothing back. What makes skipping it safe is that
	 * the next read is preceded by prep_bo, whose sync_for_cpu invalidates
	 * those stale clean lines before the CPU can see them.
	 *
	 * ROUND 367 RAN IT: 3.4 ms a token of flush went to 0.02, the sentence
	 * came back word for word identical to the arm that kept the flush and
	 * to the one device control, and the run went 9.86 to 10.26 tok/s. So it
	 * is the default now, and CHARSIU_NPU_FINI puts the clean back.
	 */
	g->nofini = !charsiu_env_flag("CHARSIU_NPU_FINI", 0);
	/*
	 * AND THE SAME ARGUMENT ON THE OTHER SIDE, which round 367 did NOT run.
	 *
	 * prep_bo on the ACTIVATION buffer waits for a write fence and then
	 * invalidates. Neither is needed: the device only ever READS that
	 * buffer, so there is no write fence to wait for, and the CPU is about
	 * to overwrite every byte the next job will read, so there is nothing
	 * stale worth dropping first. Its fini stays -- the CPU wrote it, and
	 * that clean is what makes the bytes visible to the hardware.
	 *
	 * What makes it safe to write at all is the ORDER: the previous job on
	 * this buffer finished before this call, because its output prep waited
	 * on the fence that covers the whole job, reads included.
	 *
	 * It is 65 entries a token times two devices: 130 ioctls and 130 cache
	 * walks. CHARSIU_NPU_INPREP puts them back.
	 */
	g->inprep = charsiu_env_flag("CHARSIU_NPU_INPREP", 0);
	/* the control for the per-slice input buffers; see the field */
	g->bin_one = charsiu_env_flag("CHARSIU_NPU_BIN_ONEBO", 0);
	/*
	 * ONE SWITCH FOR THE THREE THINGS ROUND 369 CHANGED that have no
	 * behaviour of their own to show: the vectorised half conversion, the
	 * activation reaching the packer without a copy, and the sum landing in
	 * the caller's buffer instead of a staging one. All three are provably
	 * neutral -- the packer was compared byte for byte against the old loop
	 * at thirteen shapes -- so the control is not about whether they are
	 * right. It is so a round that comes out SLOWER can say which of them
	 * did it, which is the lesson round 368's attention arm taught.
	 */
	g->plain = charsiu_env_flag("CHARSIU_NPU_PLAIN", 0);
	/*
	 * THE LEGACY BIT PATTERN LAYOUT CANNOT BE SPLIT. It accumulates with
	 * |=, so two channels can share a byte and two threads would race for
	 * it. charsiu_pack_weights_rows does not implement that layout at all,
	 * which would silently produce the CURRENT one instead, so the check
	 * belongs here rather than in a comment.
	 */
	g->serialpack = g->plain || charsiu_env_flag("CHARSIU_W4_BITPAT", 0);
	{
		const char *e = getenv("CHARSIU_NPU_CPU_FRAC");

		g->cpu_frac = e ? atof(e) : 0.0;
		if (g->cpu_frac < 0.0)
			g->cpu_frac = 0.0;
		if (g->cpu_frac > 0.9)
			g->cpu_frac = 0.9;
		e = getenv("CHARSIU_NPU_CPU_FRAC_HEAD");
		g->cpu_frac_head = e ? atof(e) : g->cpu_frac;
		if (g->cpu_frac_head < 0.0)
			g->cpu_frac_head = 0.0;
		if (g->cpu_frac_head > 0.9)
			g->cpu_frac_head = 0.9;
	}
	g->midrise = g->w4 && charsiu_env_flag("CHARSIU_NPU_W4_MIDRISE", 0);
	/*
	 * Read once. getenv walks the environment with a strcmp an entry, and
	 * a group runs 65 times a token.
	 */
	g->awqshare = charsiu_env_flag("CHARSIU_NPU_AWQ_SHARE", 0);
	/*
	 * THE RUNT K SLICE, AND WHAT IT COSTS. ceil(k / KMAX) leaves the
	 * remainder in a slice of its own, and a slice costs about a task --
	 * round 321 measured 35 us of it -- whatever its width.
	 *
	 * Every llama dimension is a power of two and divides the 1024 slice
	 * exactly, so this never arose. gemma3 is n_embd 1152: q, k, v, gate
	 * and up all split 1024 + 128, which is five slices a layer that carry
	 * an ninth of a slice of work. Its board log reads 468 slices where 338
	 * would do, and 6.16 GB/s where llama reaches 10.3.
	 *
	 * KFIT lets the LAST slice absorb the remainder instead, so 1152 is one
	 * slice rather than two. A slice can then be up to 2 * KMAX - 1 wide,
	 * which is what the sizes below have to allow for.
	 *
	 * UNGROUPED TENSORS ONLY. A grouped tensor carries one scale per
	 * (channel, K group) and the gather in add_slice reads the group at
	 * k0 / kgroup, so a slice that spans two groups would apply the first
	 * group's scale to both. Ungrouped ones are scaled once at the end.
	 *
	 * IT SAID THEIR K SPLIT WAS FREE -- "acc_out sums int32 across the
	 * slices, so any split of the same K gives the same accumulator" --
	 * AND THAT IS AN int8 ARGUMENT ON AN int4 PATH. Read the accumulate
	 * itself: the branch above it is commented "int4 writes float32, int8
	 * the raw int32 accumulator", and the ungrouped int4 case does
	 * af[n0 + j] += fo[j] with fo a float. Only the int8 case below it
	 * takes const int32_t *out. Float addition is not associative, so a
	 * different number of slices is a different rounding, and int4 is what
	 * ships.
	 *
	 * THE BOARD AGREES, ROUND 415. gemma-3-1b's text MOVES with this on,
	 * reproducibly, three passes each way, and the two answers swap when
	 * KMAX does:
	 *
	 *   (KMAX 2048, KFIT 0) and (KMAX 1024, KFIT 1)  ->  one answer
	 *   (KMAX 2048, KFIT 1) and (KMAX 1024, KFIT 0)  ->  the other
	 *
	 * which is the signature of a split-dependent sum rather than of a
	 * bug in one arm. No other model of the ten moved, so this is the
	 * shape of a model sitting near a token boundary, not of gemma3 being
	 * special.
	 *
	 * AND IT IS NOT FASTER EITHER, which is the other half the paragraph
	 * asked for. Ten models, three readings an arm, one boot:
	 *
	 *   gemma-4-E2B  +1.3%   the only gain
	 *   Qwen2.5 -0.1  Qwen3 -0.1  Phi-3.5 -0.3  Llama-Q4 -0.3
	 *   SmolLM2-1.7B -0.6  Llama-Q8 -0.7  SmolLM2-135M -0.9
	 *   tinyllama -2.9  gemma-3-1b -3.1
	 *
	 * So: neither correct nor faster, and it stays off. An earlier arm in
	 * the same round read +7.3% on gemma3 and was a different baseline --
	 * it pinned KMAX to 1024 while llama_auto_kmax gives that model 2048.
	 *
	 * AND THE "UNGROUPED TENSORS ONLY" RESTRICTION COSTS IT NOTHING ON
	 * THE MODELS IT IS FOR, which is not obvious and is why it is written
	 * down. npuquant.c falls back to one scale a row whenever k % grp is
	 * nonzero -- `if (k % grp) grp = k;` -- so a tensor whose K does not
	 * divide the slice is ALREADY ungrouped, and a tensor whose K does
	 * divide it has no remainder for KFIT to absorb. The two conditions are
	 * complementary. gemma3 (K 1152 and 6912) and gemma4's q, k, v, gate
	 * and up (K 1536) are ungrouped today, so KFIT applies to every tensor
	 * it would help and is blocked on nothing but a board round.
	 *
	 * The offline walk over the fitted line prices it: gemma3 53556 ->
	 * 49347 us a token, -7.9%, and gemma4 76583 -> 73870, -3.5%. Llama,
	 * Qwen3 and Phi-3.5 are unchanged, all their K being multiples of 1024.
	 */
	g->kfit = charsiu_env_flag("CHARSIU_NPU_KFIT", 0);
	/*
	 * SAY IT OUT LOUD ON int4. The K split is answer preserving only where
	 * the cross slice sum is the int32 one, which is int8; int4 accumulates
	 * in float and a different split is a different rounding. Round 415
	 * watched gemma-3-1b's text move. Nobody should turn this on and find
	 * that out from the output.
	 */
	if (g->kfit && g->w4)
		fprintf(stderr, "charsiu: CHARSIU_NPU_KFIT changes the K split "
			"and int4 sums its slices in FLOAT, so the answer can "
			"move -- it did on gemma-3-1b in round 415\n");
	/*
	 * CHARSIU_NPU_W4_GROUP_FIT lets npuquant give a tensor whose K misses
	 * the requested group width the widest divisor of its K instead of no
	 * grouping at all, and eff_kmax() then slices that tensor at its own
	 * group. This flag is read here only so that the two things that
	 * depend on the slice width being KMAX can be handled.
	 */
	g->gfit = charsiu_env_flag("CHARSIU_NPU_W4_GROUP_FIT", 0);
	/*
	 * MIDRISE INDEXES asum BY k0 / kmax, which is a slice number only
	 * while every slice is kmax wide. Refuse the pair rather than read the
	 * wrong activation sum: both are off by default and nothing has ever
	 * asked for them together.
	 */
	if (g->gfit && charsiu_env_flag("CHARSIU_NPU_W4_MIDRISE", 0)) {
		fprintf(stderr, "charsiu: CHARSIU_NPU_W4_GROUP_FIT and "
			"CHARSIU_NPU_W4_MIDRISE cannot both be on -- midrise "
			"indexes the activation sums by k0 / KMAX, which is a "
			"slice number only while every slice is KMAX wide\n");
		g->gfit = 0;
		g->midrise = 0;
	}
	/*
	 * EQUAL K SLICES, AND WHAT MADE IT WORTH ASKING. slice_k() gives
	 * every slice KMAX and lets the last one take the remainder, so
	 * Phi-3.5's K = 3072 at KMAX 2048 is 2048 + 1024 and Qwen2.5's
	 * K = 8960 is 2048 x4 + 768. Two things follow from the unequal
	 * widths, and phase 9 on 2026-09-05 measured the second:
	 *
	 *   - the two cores get unequal work on every K sliced tensor, and
	 *     the fence waits for the wide one;
	 *   - deal_pick balances by accumulated load, so a wide slice and a
	 *     narrow one leave the loads uneven and the NEXT tensor gets the
	 *     opposite assignment. The map flips per tensor, so a follower's
	 *     slice is always on the device that does not hold it. Phi-3.5
	 *     reused its packed input 0 times out of 2304 asks and gemma4 0
	 *     of 528, and every one of those misses was counted as "the K
	 *     slices are on the other device".
	 *
	 * Equal slices cost deal_pick the same load twice, so the assignment
	 * is stable by construction and the two cores get equal work -- one
	 * change for both, without touching the dealer or the reuse key.
	 *
	 * OFF, AND THE BOARD IS WHY. Phase 2 is clean on nine models with it
	 * on, so it is correct; it is just not worth anything. gemma4's 528
	 * misses went to 0 and its prompt moved 30110 -> 29884 ms, which is
	 * inside the spread, and Phi-3.5 did not move at all because at the
	 * KMAX llama.c picks for it (1024) its slices were already even.
	 * kslice.h has the whole result.
	 */
	g->even_ks = charsiu_env_flag("CHARSIU_NPU_EVEN_KS", 0);
	/*
	 * 2026-09-05: THE POOLED READ IS ON, ABOVE A SIZE. The note below
	 * priced it when the read was 241 ms and the barrier 190 of that; at
	 * today's shapes the read is the largest share of a batched matmul
	 * (27 to 51%) and the work a dispatch is tens of times the barrier.
	 * Phase 9 with both arms, governor pinned, 916 tokens, text identical
	 * on all nine models: Phi-3.5 35618 -> 33620 ms, SmolLM2-1.7B 19066 ->
	 * 17370, gemma-3 14951 -> 13487, gemma-4 31360 -> 28919, tinyllama
	 * 13045 -> 12212, SmolLM2-135M 5894 -> 5391 -- and Qwen2.5 16441 ->
	 * 17219, Qwen3 12145 -> 13216. The two that lost have the narrowest
	 * tensors, which is the old note still being right for small work.
	 * So: pool a slot's rows when m * n reaches CHARSIU_NPU_POOL_READ_MIN
	 * elements, never below. CHARSIU_NPU_POOL_READ=1 pools always, =0
	 * never; both are arms.
	 *
	 * 2026-09-06: 262144 -> 32768, AND THE MODEL THAT LOST YESTERDAY
	 * GAINS THE MOST TODAY.
	 *
	 * The stage table learned to split the NPU entry and said the READ is
	 * 2.70 ms of a 5.26 ms row -- a third of the whole prompt, more than
	 * the attention. At a chunk of 80 rows only gate and up cleared
	 * 262144, so five of seven matmuls read back on one thread. Three
	 * models on the board, alternating, prompt time:
	 *
	 *   threshold          262144      32768        all
	 *   Llama-3.2-1B        4339 ms     4146        4113
	 *   Qwen3-0.6B         13717       12319       12381
	 *   SmolLM2-135M        4750        4418        4403
	 *
	 * Yesterday Qwen3 went 12145 -> 13216 with pool-all and that is why
	 * the threshold was high. Today it is the biggest winner. The thing
	 * that changed in between is that the batched path now runs four
	 * elementwise stages and the attention on the same pool, so its
	 * threads are warm when a read asks for them -- a HYPOTHESIS for the
	 * flip, not a measurement of it, and the reason it is written down is
	 * that it means yesterday's negatives may need re-running rather than
	 * trusting.
	 *
	 * DECODE WAS MEASURED SEPARATELY, because at m = 1 this lets the
	 * output head through where 262144 did not, and decode is the half
	 * that is already at parity: Llama 22.59, 22.48, 22.41, 22.49 tok/s
	 * across both arms and Qwen3 982, 988 against 987 ms -- unchanged.
	 * SmolLM2 generated nothing on that prompt, so decode is two models
	 * and not three.
	 */
	{
		const char *e = getenv("CHARSIU_NPU_POOL_READ");

		g->poolread = !e || !*e ? 2 : *e == '0' ? 0 : 1;   /* 2 = by size */
		/*
		 * ZERO MEANS "ASK LATER", AND IT HAS TO.
		 *
		 * charsiu_pool_min needs the thread count, and at open time
		 * there is not one: charsiu_run never calls
		 * charsiu_threads_start, so g_pool.n is 0 and
		 * charsiu_threads() returns 1 here. Computing the threshold
		 * now got `never pool` -- the read back stopped pooling and
		 * prefill's read went 0.94 -> 4.09 ms a row, a 1.8x slower
		 * prompt, committed and pushed.
		 *
		 * The host suites cannot see it. With no NPU the read back
		 * path is never taken at all, so arch_sanity and hostcheck
		 * both passed. Same class as every other "the host runs the
		 * order and not the arithmetic" miss in this tree.
		 */
		/* resolved on first use; see poolread_min() above */
	}
	/*
	 * The packer on the pool, by group count. 2 = by size, 1 = always,
	 * 0 = never; both extremes are arms, and the size is in GROUPS of 8 k
	 * because that is what the split is over.
	 */
	{
		const char *e = getenv("CHARSIU_NPU_PACK_POOL");

		g->packpool = !e || !*e ? 2 : *e == '0' ? 0 : 1;
		/* resolved on first use; see packpool_min() above */
	}
	/* one pass over Y for every K slice a device holds. OFF until the
	 * board prices it: it trades sequential Y round trips for several
	 * scattered source streams at once. */
	g->readfuse = charsiu_env_flag("CHARSIU_NPU_READ_FUSE", 0);
	g->gather_old = charsiu_env_flag("CHARSIU_NPU_GATHER_OLD", 0);
	/*
	 * OFF. The host said 1.4 to 2.2x faster and THE BOARD SAID 2.3x
	 * SLOWER, on every one of eight models, same night (phase 9,
	 * 2026-09-03: Qwen3 read 3234 ms with it against 1339 without, Phi-3.5
	 * 27770 against 12408, gemma4 18030 against 7071; pack and fence did
	 * not move, so the column isolates it). Four rows off one line means
	 * one read stream and FOUR write streams whose rows sit n floats
	 * apart -- 4 KB on Qwen3, 32 KB on the wide slices -- and the A72's
	 * L1 is 32 KB two way with a store buffer that does not merge four
	 * interleaved partial lines; the host's core does. The bytes argument
	 * that carried vision's attention across did not carry this: it
	 * changed which SIDE of the copy is scattered, and the board's side
	 * cost more. CHARSIU_NPU_READ4=1 is the probe; tools/bench_gather is
	 * the host number that was wrong about this board.
	 */
	/*
	 * 2 IS THE DEFAULT NOW: the PAIR form, two rows off one line.
	 *
	 * read_rows4 takes four and lost 2.3x to its four write streams, and
	 * the two-row form went in beside it and was never run -- its own
	 * comment said the question had not been asked. It has now: read 2.23
	 * -> 2.06 ms a row on Llama and 0.96 -> 0.92 on Qwen3 with the text md5
	 * unchanged, TTFT about 2.5% on the two models whose baseline repeats,
	 * and every architecture board_text_all.sh carries identical.
	 *
	 * 0 is the row-at-a-time control, 1 selects the four-row form.
	 */
	g->read4 = getenv("CHARSIU_NPU_READ4") ? atoi(getenv("CHARSIU_NPU_READ4")) : 2;
	if (g->read4 == 1)
		g->read4 = 4;
	/*
	 * =2 was the half step: two rows off one line, one read stream and TWO
	 * write streams. The board priced it 2026-09-04, phase 9: read slower
	 * on all eight models, +15% to +40% (Qwen3 1219 to 1558 ms, gemma4
	 * 6747 to 8382). One write stream is what this core wants; the row
	 * loop stays.
	 */
	g->kwide_only = !g->kfit && charsiu_env_flag("CHARSIU_NPU_KFIT_WIDE", 0);
	/*
	 * THE CONTROL FOR THE DEAL. `di = (ki * ns + ni) & 1` was the
	 * assignment every number in this file before round 391 was measured
	 * with, so it has to stay reachable in one boot beside its replacement
	 * -- see the long note on g->deal_load. It is exactly neutral on
	 * Llama-3.2-1B, whose dimensions are all powers of two, which is the
	 * cheapest way for a board round to check the switch itself works.
	 */
	g->deal_index = charsiu_env_flag("CHARSIU_NPU_DEAL_INDEX", 0);
	ns = (max_n + g->nmax - 1) / g->nmax;
	ks = (max_k + g->kmax - 1) / g->kmax;
	/*
	 * AND ROOM FOR A GROUP NARROWER THAN KMAX, which tensor_grouped has
	 * allowed since kgroup == kmax became kgroup <= kmax -- while this
	 * still sized the input buffer for K / KMAX slices. KMAX 1024 with
	 * CHARSIU_NPU_W4_GROUP=256 slices Llama's ffn_down into 32 and its
	 * activation was packed into an object that holds 8: the 2026-11-25
	 * arms with group 256 and 128 printed nothing at all. Unchanged
	 * whenever the group is KMAX, which is every default.
	 */
	{
		const char *ge = getenv("CHARSIU_NPU_W4_GROUP");
		unsigned grp = ge && *ge ? (unsigned)atoi(ge) : 0;

		if (g->w4 && grp > 0 && grp < g->kmax)
			ks = (max_k + grp - 1) / grp;
	}
	/*
	 * ROOM FOR A NARROWER SLICE. With CHARSIU_NPU_W4_GROUP_FIT a grouped
	 * tensor slices at its own group rather than at KMAX, so it can need
	 * more slots than this: the widest divisor of 5632 under 1024 is 512,
	 * which is eleven slices where KMAX gave six. Measured over the eight
	 * models in the zoo the worst ratio is 1.83, so two is enough and the
	 * "no slice slots left" refusal below is the backstop if a model ever
	 * needs more.
	 */
	if (charsiu_env_flag("CHARSIU_NPU_W4_GROUP_FIT", 0))
		ks *= 2;
	g->in_ks = ks;
	g->max_slices = ns * ks;
	g->slot_cap = max_tensors * g->max_slices;

	{
		unsigned kwide = (unsigned)kmax_wide(g);
		struct charsiu_matmul widest = { 1, kwide, g->nmax,
						 CHARSIU_INT8, CHARSIU_INT8 };

		g->in_stride = charsiu_entries_per_row(&widest) * 64;
		g->out_stride = g->nmax * 4;
		/* an fp16 activation is two bytes where an int8 one is one */
		if (g->w4)
			g->in_stride *= 2;
	}

	g->ent = calloc(g->ent_cap, sizeof(*g->ent));
	g->slot = calloc(g->slot_cap, sizeof(*g->slot));
	/* the widest a slice can be, which KFIT doubles -- see above */
	g->scratch = malloc((size_t)g->nmax * kmax_wide(g) + max_k);
	g->acc = calloc(max_n, sizeof(*g->acc));
	g->accf = calloc(max_n, sizeof(*g->accf));
	g->fscr = calloc(max_k ? max_k : 1, sizeof(*g->fscr));
	g->afscr = calloc(max_k ? max_k : 1, sizeof(*g->afscr));
	g->wpack = malloc((size_t)g->nmax * kmax_wide(g) + 4096);
	g->asum = calloc(ks ? ks : 1, sizeof(*g->asum));
	/* a GROUP can carry several tensors' slices, so four times over */
	g->tasks = calloc(4 * g->max_slices, sizeof(*g->tasks));
	/* ONE PER K SLICE at the front, not one: the batched call lists
	 * every input slice this device reads. max_slices bounds the K
	 * slices too, so the old 1 + 8n would have been short by n - 1. */
	g->handles = calloc(g->max_slices + 8 * g->max_slices + 8,
			    sizeof(*g->handles));
	if (!g->ent || !g->slot || !g->scratch || !g->acc || !g->accf ||
	    !g->fscr || !g->afscr || !g->wpack || !g->asum || !g->tasks || !g->handles)
		goto fail;

	/* one activation buffer per device: a buffer object belongs to the file
	 * that made it, so the two cannot share one */
	for (unsigned d = 0; d < g->ndev; d++)
		if (charsiu_bo_alloc(g->dev[d],
				     (size_t)g->in_stride * ks + 4096, &g->in[d]))
			goto fail;

	/*
	 * HOLD THE CPUs OUT OF DEEP IDLE WHILE THE NPU IS OPEN.
	 *
	 * rk3576.dtsi gives CPU_SLEEP an exit latency of 250 us. A decode step
	 * is about 150 calls, and each call is several wakeups -- the irq
	 * thread, the scheduler thread, the waiter, the CPU thread pool's
	 * workers -- on CPUs that had nothing to do for the 300 us the fence
	 * took and went to sleep. Phase 21 on the board, same prompt, same
	 * kernel, ondemand governor:
	 *
	 *   deep idle allowed         7.64 tok/s
	 *   CPU_SLEEP disabled        9.46 tok/s     +24%
	 *   spin on the fence only    8.06 tok/s     +5%   (the waiter's share)
	 *
	 * so most of it is paid by the kernel threads, not by the waiter, and
	 * a spinning waiter cannot buy it back. What can, from userspace, is
	 * the PM QoS interface: a process that writes a latency bound to
	 * /dev/cpu_dma_latency and keeps the file open forbids every idle
	 * state whose exit latency exceeds it, on every CPU, until it closes
	 * the file. Audio and network stacks do exactly this. 100 us allows
	 * WFI and forbids CPU_SLEEP; the fd goes away with the device, and
	 * with the process if it dies.
	 *
	 * CHARSIU_NPU_IDLE=1 leaves the CPUs alone (the control), and
	 * CHARSIU_NPU_DMA_LATENCY_US moves the bound. Needs root, which the
	 * board has; without it this says so once and carries on.
	 */
	qos_hold(g, 1);
	cpu_hold(g, 1);
	/* see the note over `alt` in struct charsiu_npu */
	if (g->w4 && mixed_alt_wanted()) {
		if (charsiu_env_flag("CHARSIU_NPU_ALT_SHARE", g->ndev == 2 &&
				     charsiu_mem_total() <= 8704ull << 20))
			open_shares = g;
		g->alt = charsiu_npu_open_mode(max_k, max_n, max_tensors, 0);
		open_shares = NULL;
		if (g->alt) {
			if (g->alt->dev_shared)
				fprintf(stderr, "charsiu NPU: the eight bit "
					"device shares the main device's files "
					"(CHARSIU_NPU_ALT_SHARE)\n");
			g->alt->exact8 = 1;
			g->alt->readfuse = 0;
		} else {
			fprintf(stderr, "charsiu: the eight bit device for "
				"CHARSIU_NPU_INT8_LAYERS would not open; those "
				"layers stay on the CPU\n");
		}
	}
	return g;

fail:
	charsiu_npu_close(g);
	return NULL;
}

/*
 * WILL A BATCH BE TAKEN, ASKED BEFORE ONE IS TRIED. A caller that has two
 * strategies has to choose before it acts: trying the batch and falling back
 * has already done the work of one of them.
 */
/* the pool's own device, so nothing else has to open the accel node twice */
struct charsiu_device *charsiu_npu_device(struct charsiu_npu *g)
{
	return g && g->ndev ? g->dev[0] : NULL;
}

int charsiu_npu_batches(const struct charsiu_npu *g)
{
	return g && !g->w4;
}

/*
 * Take the PM QoS hold described above charsiu_npu_open_mode's call, if it
 * is not held already and the control has not been asked for. `say` prints
 * the one line about it: the open says it, a server taking the hold back
 * before every request does not.
 */
static void qos_hold(struct charsiu_npu *g, int say)
{
	const char *e;
	int32_t us;
	int fd;

	if (g->qos_fd >= 0 || getenv("CHARSIU_NPU_IDLE"))
		return;
	e = getenv("CHARSIU_NPU_DMA_LATENCY_US");
	us = e ? (int32_t)atoi(e) : 100;
	fd = open("/dev/cpu_dma_latency", O_RDWR | O_CLOEXEC);
	if (fd >= 0 && write(fd, &us, sizeof(us)) == (ssize_t)sizeof(us)) {
		g->qos_fd = fd;
		if (say && charsiu_diag())
			fprintf(stderr, "charsiu NPU: holding the CPUs out of idle "
				"states deeper than %d us while the NPU is open "
				"(CHARSIU_NPU_IDLE=1 to allow them)\n", (int)us);
	} else {
		int err = errno;

		if (fd >= 0)
			close(fd);
		if (say)
			fprintf(stderr, "charsiu: could not hold "
				"/dev/cpu_dma_latency (%s), so deep idle stays "
				"allowed, which cost 6%% (TaishanPi 3M) to 19%% "
				"(CM5) of decode where measured. The "
				"60-charsiu-cpu-dma-latency udev rule from "
				"charsiu-install.sh gives it to group render; "
				"check this user is in render and run: sudo "
				"udevadm trigger --sysname-match=cpu_dma_latency\n",
				strerror(err));
	}
}

/* CHARSIU_CPU_HOLD, see src/cpuhold.h; on unless CHARSIU_CPU_HOLD=0 */
static void cpu_hold(struct charsiu_npu *g, int say)
{
	if (charsiu_env_flag("CHARSIU_CPU_HOLD", 1))
		cpuhold_take(&g->cpuhold, say ? 1 + charsiu_diag() : 0);
}

static void cpu_release(struct charsiu_npu *g)
{
	cpuhold_give(&g->cpuhold);
}

/*
 * A server holds the device for days and sits at accept() between requests;
 * the hold is for a request, not for the process. See charsiu_llm.h.
 */
void charsiu_npu_idle(struct charsiu_npu *g, int idle)
{
	if (!g)
		return;
	charsiu_npu_idle(g->alt, idle);
	if (idle) {
		if (g->qos_fd >= 0) {
			close(g->qos_fd);      /* the CPUs may sleep deeply again */
			g->qos_fd = -1;
		}
		cpu_release(g);
	} else {
		qos_hold(g, 0);
		cpu_hold(g, 0);
	}
}

static int npu_flush_pending(struct charsiu_npu *g);
static unsigned mtile_n(void);
static int mtile_sync(void);
static int defer_read_on(void);
static int defer_check(void);

/*
 * A VERIFY PASS PAID FOR THE PROMPT'S BUFFERS.
 *
 * Every batched buffer object is sized by the LARGEST m this pool has seen --
 * the input objects by batch_bufs, the output objects by batch_outbuf -- and
 * never shrinks. The per call costs on them are not per byte USED, they are
 * per byte OWNED: PREP_BO and FINI_BO take a handle and no range (see the note
 * on the output slot stride), and the f16 pack's edge memset zeroes from the
 * end of this call's rows to the end of the object. So after one 80 row
 * prefill chunk, a speculative verify pass of 6 rows invalidates, cleans and
 * zeroes buffers thirteen times larger than its own rows -- on every one of
 * the ~200 calls a pass makes. A --batch-probe at m = 6, whose buffers are
 * sized for 6, measured fence 35 and pack 17 ms against 64 and 27 in a real
 * pass on the board.
 *
 * So calls at m <= CHARSIU_NPU_SMALL_M (default 8; 0 restores one pool for
 * everything) get buffers of their own, sized by the largest SMALL m: a
 * second input bank, swapped in whole by bank_select, and output buffers
 * flagged `small` in the same geometry pool.
 *
 * IT CANNOT MOVE A VALUE. The layout inside each buffer is a function of the
 * call's own m and not of the buffer's size: bout_stride is wide * m * 4 per
 * call, the input slice sits at offset 0 with its rows packed at this m, and
 * the bytes past the data are zero up to the object's end plus the 4096 pad
 * either way. A small bank is exactly the geometry a process whose prompt
 * never went past 8 rows has always used -- a short prompt, or the probe.
 *
 * THE SWAP FLUSHES A DEFERRED GATHER FIRST. npu_flush_pending restores
 * pend.bd1 into g->bd1 only when pend.bd1_n covers g->bd1_n, and after a swap
 * g->bd1 is the OTHER bank's array: an int8 tensor's deferred read would get
 * the wrong per row scales, which is a fluent wrong answer. Flushing early is
 * always legal -- CHARSIU_NPU_DEFER_READ=2 does it on every call.
 */
static unsigned small_m(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_SMALL_M");

		v = e && *e ? atoi(e) : 8;
		if (v < 0)
			v = 0;
	}
	return (unsigned)v;
}

static unsigned is_small_m(unsigned m)
{
	return small_m() && m <= small_m();
}

#define BANK_SWAP_FIELD(f) do { __typeof__(g->f) t_ = g->f;           \
		g->f = o->f; o->f = t_; } while (0)
static void bank_swap_with(struct charsiu_npu *g, struct npu_inbank *o)
{
	for (unsigned d = 0; d < 2; d++) {
		BANK_SWAP_FIELD(bin[d]);
		BANK_SWAP_FIELD(breg[d]);
		BANK_SWAP_FIELD(bin_key[d]);
	}
	BANK_SWAP_FIELD(bin_nks);
	BANK_SWAP_FIELD(bm);
	BANK_SWAP_FIELD(bnks);
	BANK_SWAP_FIELD(bnslots);
	BANK_SWAP_FIELD(bd1_n);
	BANK_SWAP_FIELD(bin_stride);
	BANK_SWAP_FIELD(bscr);
	BANK_SWAP_FIELD(bq);
	BANK_SWAP_FIELD(bd1);
}
#undef BANK_SWAP_FIELD

static void bank_swap(struct charsiu_npu *g)
{
	bank_swap_with(g, &g->bank_other);
}

static int bank_select(struct charsiu_npu *g, unsigned m)
{
	unsigned want = is_small_m(m);

	if (want == g->bank_small)
		return 0;
	if (npu_flush_pending(g))
		return -1;
	bank_swap(g);
	g->bank_small = want;
	/* what the incoming bank's keys describe was packed before the other
	 * bank ran; the caller's "unchanged" was about the other bank */
	reuse_keys_drop(g->bin_key, 2);
	g->bank_swaps++;
	return 0;
}

/*
 * THE BISECTION. CHARSIU_NPU_DEFER_READ selects WHERE the previous tensor's
 * deferred gather is flushed, so the position can be moved without moving
 * anything else:
 *
 *   1  after this call's submit loop, which is the only position that overlaps
 *   2  at the end of the DEFERRING call, so the machinery runs at the moment
 *      the plain path would have -- 0 of 9 models differ here
 *   3  at the top of the next call, before any of its own state is touched
 *   4  after batch_outbuf, before the pack
 *   5  after the pack and the emit, before the submit
 *
 * =2 clean and =1 dirty says the fault is in what the next call CHANGES before
 * the flush, and 3, 4 and 5 say which part of it.
 */
static int flush_at(struct charsiu_npu *g, int pos)
{
	return defer_read_on() == pos ? npu_flush_pending(g) : 0;
}

static void ed_drop_all(const struct charsiu_npu *g);

void charsiu_npu_close(struct charsiu_npu *g)
{
	if (!g)
		return;
	charsiu_npu_close(g->alt);
	g->alt = NULL;
	cpu_release(g);
	/* a deferred gather owns a buffer this is about to free, and the
	 * caller's Y is still unwritten. Finish it before anything goes. */
	npu_flush_pending(g);
	/*
	 * AND A JOB WHOSE ANSWER WAS READ BEFORE ITS FENCE (early done) may
	 * still be in the kernel's completion path, holding no reference on
	 * the weight objects it named nowhere (lean handles). Its hardware
	 * finished, but nothing is freed until every fence has signalled.
	 */
	if (!g->dead)
		for (unsigned i = 0; i < g->n_ent; i++)
			for (unsigned d = 0; d < g->ndev; d++)
				if (g->ent[i].out[d].map)
					charsiu_bo_prep(g->dev[d],
							&g->ent[i].out[d],
							2000000000);
	ed_drop_all(g);
	/* ZERO AND NEVER RAN LOOK THE SAME, so say how many were compared */
	if (defer_check())
		fprintf(stderr, "charsiu: the deferred gather was compared on"
			" %lu tensors, %lu differed; %lu deferred, %lu"
			" flushed\n", g->defer_cmp, g->defer_bad,
			g->bdefer_n, g->bdefer_done);
	/* THE POSITIVE TELL that the grouped arm ran, since its text is meant
	 * to be identical to the control's. Only nonzero when llama.c was asked
	 * for groups, which it is unless CHARSIU_NPU_BATCH_GROUP=0. */
	if (g->btile_calls)
		fprintf(stderr, "charsiu: row tiles: %lu batched calls in %lu"
			" blocks (CHARSIU_NPU_MTILE=%u%s)\n", g->btile_calls,
			g->btile_blocks, mtile_n(),
			mtile_sync() ? ", each block fenced alone" : "");
	if (g->bgroup_n || g->bgroup_fell)
		fprintf(stderr, "charsiu: grouped batches: %lu calls of %lu"
			" members, %lu fell back to one tensor a call\n",
			g->bgroup_n, g->bgroup_members, g->bgroup_fell);
	if (g->bgroup_mixed)
		fprintf(stderr, "charsiu NPU: %lu grouped batches refused "
			"(CHARSIU_NPU_GROUP_MIX)\n", g->bgroup_mixed);
	if (g->split_n || g->bsplit_n)
		fprintf(stderr, "charsiu NPU: %lu decode groups and %lu "
			"batched ones held both widths and ran as one call a "
			"width (CHARSIU_NPU_GROUP_SPLIT)\n", g->split_n,
			g->bsplit_n);
	/* THE POSITIVE TELL for the small-m bank, under the stage clock only:
	 * zero swaps on a run that verified means every call shared one bank */
	if (charsiu_env_flag("CHARSIU_STAGES", 0) && small_m())
		fprintf(stderr, "charsiu: small-m buffers (m <= %u): %lu bank"
			" swaps\n", small_m(), g->bank_swaps);
	free(g->pend.shadow);
	free(g->pend.bseen);
	free(g->pend.bd1);
	g->pend.bd1 = NULL;
	g->pend.bd1_n = 0;
	g->pend.bseen = NULL;
	g->pend.bseen_n = 0;
	charsiu_npu_idle(g, 1);
	if (g->dev[0]) {
		for (unsigned i = 0; i < g->n_slot; i++) {
			unsigned d = g->slot[i].di;

			charsiu_bo_free(g->dev[d], &g->slot[i].wt);
			charsiu_bo_free(g->dev[d], &g->slot[i].coef);
			charsiu_bo_free(g->dev[d], &g->slot[i].regcmd);
		}
		for (unsigned i = 0; i < g->n_slot; i++)
			free(g->slot[i].sc);
		for (unsigned i = 0; i < g->n_ent; i++)
			free(g->ent[i].cq);
		for (unsigned i = 0; i < g->n_ent; i++)
			for (unsigned d = 0; d < g->ndev; d++)
			charsiu_bo_free(g->dev[d], &g->ent[i].out[d]);
		for (unsigned i = 0; i < g->n_obuf; i++)
			for (unsigned d = 0; d < g->ndev; d++)
			charsiu_bo_free(g->dev[d], &g->obuf[i].bo[d]);
		/* the parked input banks first, while the devices are open;
		 * the live one goes in the loop below as it always has */
		for (unsigned b = 0; b < 3; b++) {
			struct npu_inbank *o = b ? &g->bank_tile[b - 1]
						 : &g->bank_other;

			bank_swap_with(g, o);
			for (unsigned d = 0; d < g->ndev; d++) {
				for (unsigned ki = 0; ki < g->bin_nks; ki++)
					charsiu_bo_free(g->dev[d],
							&g->bin[d][ki]);
				free(g->bin[d]);
				g->bin[d] = NULL;
				charsiu_bo_free(g->dev[d], &g->breg[d]);
			}
			free(g->bscr);
			free(g->bq);
			free(g->bd1);
			g->bscr = NULL;
			g->bq = NULL;
			g->bd1 = NULL;
			bank_swap_with(g, o);
		}
		for (unsigned d = 0; d < g->ndev; d++) {
			charsiu_bo_free(g->dev[d], &g->in[d]);
			/* the batched path's, which a decode never allocates.
			 * Its output is in the geometry pool freed just above. */
			for (unsigned ki = 0; ki < g->bin_nks; ki++)
				charsiu_bo_free(g->dev[d], &g->bin[d][ki]);
			free(g->bin[d]);
			g->bin[d] = NULL;
			charsiu_bo_free(g->dev[d], &g->breg[d]);
			if (!g->dev_shared)
				charsiu_close(g->dev[d]);
		}
	}
	free(g->slot);
	free(g->ent);
	free(g->scratch);
	free(g->acc);
	free(g->accf);
	free(g->fscr);
	free(g->afscr);
	free(g->wpack);
	free(g->bscr);
	free(g->bq);
	free(g->bd1);
	free(g->bmap);
	free(g->bmap_park[0].bmap);
	free(g->bmap_park[1].bmap);
	free(g->obuf);
	free(g->bseen);
	free(g->asum);
	free(g->tasks);
	free(g->handles);
	free(g->bd1x);
	free(g->bout8);
	free(g);
}

unsigned long charsiu_npu_submits(const struct charsiu_npu *g)
{
	return g ? g->submits : 0;
}

/*
 * What the hardware actually did, printed whether it went well or not. A run
 * that cannot say how many jobs it submitted cannot be read as evidence about
 * the hardware, and round 315 was exactly that run.
 *
 * The megabytes per submit are here because that is the number the whole
 * chaining question turns on: break even against the fixed submit cost is 2.2.
 */
/*
 * Does the hardware path need the int8 activation? int4 takes the float one
 * and never looks at q1, so llama.c can skip realising it -- but only npudev
 * knows which mode it opened in, and duplicating the getenv in the caller is
 * how two switches drift apart.
 */
int charsiu_npu_needs_q1(const struct charsiu_npu *g)
{
	/* alt's tensors read q1 and llama.c asks this of the main device */
	return !g || !g->w4 || g->alt;
}

/*
 * THE SAME QUESTION FOR ONE TENSOR. With alt open the answer above is yes for
 * every call, and realising q1 for a four bit tensor that never reads it is a
 * pass over K per call for nothing.
 */
int charsiu_npu_needs_q1_id(const struct charsiu_npu *g, int id)
{
	return !g || !g->w4 || alt_id(g, id);
}

/*
 * THE THREE TERM SOLVE, AND WHY IT REFUSES RATHER THAN GUESSES.
 *
 * Gaussian elimination with partial pivoting on a 3x3, which is about as much
 * numerical work as this deserves. What matters is the refusal: a run that
 * presented only one shape -- a single tensor benchmark, a model whose every
 * projection happens to be the same size, or a run that made two calls -- has a
 * singular or nearly singular system, and the fit it produces would be three
 * numbers with no information in them that a reader would nonetheless quote.
 *
 * THE THRESHOLD IS RELATIVE. The entries span the call count, the megabytes
 * and their squares, so an absolute epsilon is meaningless: 1e-9 is small next
 * to a sum of squares over ten thousand calls and enormous next to one over
 * three. The pivot is compared against the largest entry the matrix started
 * with, which is scale free.
 */
static int solve3(double m[3][3], double *v, double *x)
{
	double big = 0.0;
	int i, j, r;

	for (i = 0; i < 3; i++)
		for (j = 0; j < 3; j++)
			if (fabs(m[i][j]) > big)
				big = fabs(m[i][j]);
	if (big <= 0.0)
		return -1;
	for (i = 0; i < 3; i++) {
		int piv = i;

		for (r = i + 1; r < 3; r++)
			if (fabs(m[r][i]) > fabs(m[piv][i]))
				piv = r;
		if (fabs(m[piv][i]) < 1e-12 * big)
			return -1;
		if (piv != i) {
			for (j = 0; j < 3; j++) {
				double t = m[i][j];

				m[i][j] = m[piv][j];
				m[piv][j] = t;
			}
			{
				double t = v[i];

				v[i] = v[piv];
				v[piv] = t;
			}
		}
		for (r = 0; r < 3; r++) {
			double f;

			if (r == i)
				continue;
			f = m[r][i] / m[i][i];
			for (j = i; j < 3; j++)
				m[r][j] -= f * m[i][j];
			v[r] -= f * v[i];
		}
	}
	for (i = 0; i < 3; i++)
		x[i] = v[i] / m[i][i];
	return 0;
}

static void cp_report(void);
static void ed_report(void);


void charsiu_npu_report(const struct charsiu_npu *g)
{
	/*
	 * FORTY LINES OF ACCOUNTING AFTER "/quit". This is a board log's
	 * reading and a conversation's noise; a device that stopped answering
	 * said so when it happened, which is the one thing here a user needs.
	 */
	if (!g)
		return;
	/*
	 * EXCEPT THE TENSORS LINE, which prints in quiet mode too: the
	 * runner's progress filter reads "charsiu NPU: N tensors," to catch a
	 * bar that reached 100% with weights left on the CPU, and the runner
	 * sets CHARSIU_DIAG=0 for every one-shot question.
	 */
	if (!charsiu_diag()) {
		fprintf(stderr, "charsiu NPU: %u tensors, %lu slices, %lu "
			"submits%s\n", g->n_ent, g->slices, g->submits,
			g->dead ? "  (RETIRED: it stopped answering)" : "");
		return;
	}
	/*
	 * SAY WHICH WEIGHT WIDTH THIS WAS. A tokens-per-second number is not
	 * comparable without it -- int4 moves half the bytes of int8 and this
	 * report is where a board log gets read from months later. Round 389's
	 * 16.39 tok/s could not be placed against the README's 14.70 because
	 * neither line said.
	 */
	fprintf(stderr, "charsiu NPU: weights are %s, %u devices\n",
		g->w4 ? "int4" : "int8", g->ndev);
	/* silent unless CHARSIU_NPU_SPIN_US asked for the poll */
	charsiu_spin_report();
	cp_report();
	ed_report();
	fprintf(stderr,
		"charsiu NPU: %u tensors, %lu slices, %lu submits, %.2f MB per "
		"submit%s\n",
		g->n_ent, g->slices, g->submits,
		g->submits ? g->weight_mb / (double)g->submits : 0.0,
		g->dead ? "  (RETIRED: it stopped answering)" : "");
	if (g->submits)
		fprintf(stderr,
			"charsiu NPU: %.0f ms in the hardware path, %.2f GB/s "
			"of weights, %.0f us a submit -- a call issues one per "
			"core and waits on both, so that is a CALL's wall "
			"clock over %u\n"
			"charsiu NPU: of that, %.0f ms submitting, %.0f ms "
			"waiting for the fence (the invalidate is in there), "
			"%.0f ms summing the slices, %.0f ms in the flush\n"
			"charsiu NPU: and %.0f ms packing the activation, "
			"which is ON TOP of the hardware path above; "
			"%.0f ms was the CPU's own share of the projections, "
			"inside the fence window\n"
			"charsiu NPU: %.0f ms in these calls end to end, so "
			"%.0f ms of them is neither hardware nor packing\n",
			g->busy_us / 1e3, g->weight_mb / g->busy_us * 1e3,
			g->busy_us / (double)g->submits, g->ndev,
			g->submit_us / 1e3, g->fence_us / 1e3,
			g->copy_us / 1e3, g->fini_us / 1e3, g->pack_us / 1e3,
			g->cpu_us / 1e3, (g->call_us + g->bwall_us) / 1e3,
			(g->call_us + g->bwall_us - g->busy_us
			 - g->pack_us - g->bpack_us) / 1e3);
	/*
	 * THE CPU SHARE'S PRICE, which round 371's note says must come first:
	 * us a row on the CPU, against what the hardware path pays a row.
	 * Both are wall clock of the calls the share ran in, so the second is
	 * the call's whole hardware time over the rows it left the NPU.
	 */
	if (g->cpu_calls && g->cpu_rows_done)
		fprintf(stderr,
			"charsiu NPU: CPU share (CHARSIU_NPU_CPU_FRAC %.3f, "
			"pool %s, %d threads): %lu rows in %lu calls, "
			"%.1f ms, %.3f us a row, %.0f us a call\n",
			g->cpu_frac, cpu_pool_on() ? "on" : "off",
			charsiu_threads(), g->cpu_rows_done, g->cpu_calls,
			g->cpu_us / 1e3, g->cpu_us / (double)g->cpu_rows_done,
			g->cpu_us / (double)g->cpu_calls);
	/*
	 * AND IT SAYS SO WHEN THE ACCOUNTING DOES NOT CLOSE.
	 *
	 * This block printed "-2438 ms of them is neither hardware nor
	 * packing" for a whole morning and nobody read the minus sign,
	 * including the person who then quoted the 2.36 GB/s beside it as a
	 * fact about the silicon. The cause: busy_us is incremented in THREE
	 * places -- matvec, matvec_group and npu_matmul_inner -- and call_us
	 * in only the first two. A batched prompt put every millisecond of its
	 * hardware into the numerator and none into the denominator.
	 *
	 * The end to end figure above is call_us + bwall_us now, which is the
	 * wall clock of BOTH entries, and the packing subtracted is both
	 * packs. A remainder that is still negative means some other counter
	 * covers a different set of calls, and that is worth a line of its own
	 * rather than a number nobody checks the sign of.
	 */
	/*
	 * AND "GB/s OF WEIGHTS" ABOVE IS NOT A RATE THE SILICON ACHIEVES.
	 *
	 * busy_us is the window from the first submit to the last fini, and on
	 * a batched call the READ BACK is most of it -- 1.0 to 2.2 ms a row of
	 * CPU gather against about 1.2 of fence. Dividing the weight bytes by
	 * that window gave 2.05 GB/s on a prompt and 9.73 on a decode heavy
	 * run of the same binary, and the first of those sent somebody looking
	 * for a hardware problem that is not there. It is the readback's share
	 * changing, not the silicon's rate.
	 *
	 * So the rate against the time actually spent submitting and waiting
	 * is printed underneath, from both entries' own counters. That one is
	 * about the hardware.
	 */
	{
		double hw = g->submit_us + g->fence_us + g->bsub_us
			  + g->bfence_us;

		if (hw > 0.0 && g->weight_mb > 0.0)
			fprintf(stderr, "charsiu NPU: of that, %.0f ms was"
				" submitting and waiting, and the weights move"
				" at %.2f GB/s against THAT -- the rest of the"
				" window is the read back\n", hw / 1e3,
				g->weight_mb / hw * 1e3);
	}
	if (g->call_us + g->bwall_us - g->busy_us - g->pack_us
	    - g->bpack_us < 0.0)
		fprintf(stderr, "charsiu NPU: that remainder is NEGATIVE, so"
			" the hardware path and the wall clock are counting"
			" different calls -- the rate above is not a fact"
			" about the hardware\n");
	/*
	 * WHERE THE TIME GOES, SPLIT THREE WAYS INSTEAD OF DIVIDED BY A
	 * SUBMIT COUNT THAT DOUBLE COUNTS THE CORES.
	 *
	 * The line above prints megabytes and microseconds "a submit", which is
	 * a call's wall clock over the number of cores it used -- see the
	 * comment on g->calls. This is the same run in the units the clock
	 * actually measured, and it separates the part that scales with the
	 * bytes from the part that does not.
	 *
	 * THE FIXED SHARE IS THE WHOLE POINT. If it is small then this
	 * hardware path is bandwidth bound and the only thing left is to move
	 * fewer bytes. If it is large then the tokens per second are being
	 * spent on dispatch, and the bytes per second figure above is an
	 * average across shapes rather than a roof anything is pressed against.
	 *
	 * THIS SAID "and on TinyLLAMA decode the offline fit puts it at 40%
	 * of the hardware path, 11.9 ms per call plus 7.3 ms per task against
	 * 28.8 ms of weights", and the SAME fit on the SAME day is written up
	 * as 39% with 11.5 / 7.4 / 29.1 in the comment beside busy_us. One
	 * quantity, hand computed twice from a spreadsheet of assumed call and
	 * task counts, two answers. Both are withdrawn there and the reasons
	 * are there too. What this block prints, from the run in front of it,
	 * is the answer.
	 *
	 * The GB/s here is the aggregate across the cores and it does NOT
	 * assume they were given equal shares: it is the whole run's weight
	 * megabytes over the time the fit attributes to weights, so an uneven
	 * split shows up as a lower rate rather than as an invisible one.
	 */
	if (g->calls > 3) {
		double m[3][3], v[3], x[3];

		m[0][0] = g->f_n;  m[0][1] = g->f_t;  m[0][2] = g->f_m;
		m[1][0] = g->f_t;  m[1][1] = g->f_tt; m[1][2] = g->f_tm;
		m[2][0] = g->f_m;  m[2][1] = g->f_tm; m[2][2] = g->f_mm;
		v[0] = g->f_y; v[1] = g->f_ty; v[2] = g->f_my;
		fprintf(stderr,
			"charsiu NPU: %lu calls, %lu tasks and %.0f MB on the "
			"busier core, %.0f us a call\n",
			g->calls, g->tasks_hi, g->mb_hi,
			g->busy_us / (double)g->calls);
		/*
		 * HOW LOPSIDED THE CALLS WERE, WHICH mb_hi ALONE CANNOT SAY.
		 *
		 * 1.00 is the two cores carrying the same bytes; 2.00 is one
		 * core doing all of it while the other waits on a fence for
		 * nothing. Before the least-loaded deal, Qwen3-0.6B ran its
		 * q/k/v call and its gate/up call at a flat 2.00 -- n_embd 1024
		 * is one K slice at KMAX 1024, so every one of those five
		 * tensors was a single slice and every single slice went to
		 * device 0. It is printed rather than derived because the ratio
		 * is the whole claim the deal makes, and a run that regressed
		 * should be able to say in one line whether the deal is why.
		 */
		if (g->ndev > 1 && g->mb_all > 0.0)
			fprintf(stderr,
				"charsiu NPU: the busier core carried %.2fx an "
				"even share of the weights (1.00 is balanced, "
				"2.00 is one core idle)%s\n",
				g->mb_hi / (g->mb_all / (double)g->ndev),
				g->deal_index
				? " -- CHARSIU_NPU_DEAL_INDEX is set, so this "
				  "is the old per tensor deal" : "");
		/*
		 * AND THE IOMMU DOMAIN CEILING, WHICH IS THE SAME DEAL READ
		 * FOR A DIFFERENT PURPOSE. See the note over g->core0_flips for
		 * why a device with no slices is the only thing that moves a
		 * core's domain, and for the two things this model cannot see.
		 */
		if (g->ndev > 1 && g->calls) {
			unsigned long used = g->dev_both + g->dev_only0
					   + g->dev_only1;

			fprintf(stderr,
				"charsiu NPU: of %lu calls %lu used both cores, "
				"%lu device 0 only, %lu device 1 only\n",
				used, g->dev_both, g->dev_only0, g->dev_only1);
			fprintf(stderr,
				"charsiu NPU: so core 0 would change IOMMU "
				"domain %lu times (%.2f%% of its jobs) and "
				"core 1 zero -- MODELLED from the submit shape "
				"and drm_sched_pick_best's tie, not read from "
				"the kernel, and core 0's is a LOWER bound\n",
				g->core0_flips,
				used ? 100.0 * (double)g->core0_flips
				       / (double)used : 0.0);
		}
		/*
		 * SAY WHEN THE FIT DECLINES. Phase 21's second arm printed
		 * the stage table and no cost-model line, and the phase could
		 * only report "no line": the fit had been refused silently.
		 * The normal matrix goes singular when every call has the same
		 * task count or the same weight size -- a run too short or too
		 * uniform to separate the three terms -- and saying so is the
		 * difference between a mystery and a shorter prompt.
		 */
		/*
		 * OUTSIDE THE COST MODEL'S BRANCH. This sat inside
		 * `if (!solve3(...))`, so the line that says whether the two
		 * cores ran together vanished on any run short or uniform
		 * enough that the three-term fit went singular -- which is
		 * every quick check somebody would make while asking exactly
		 * that question. The board printed it for a real prompt and
		 * printed nothing for `-p hi -n 4`.
		 */
		if (g->ndev > 1 && g->bwall_us > 0.0)
			fprintf(stderr, "charsiu NPU: batched calls, %s\n",
				charsiu_npu_overlap_note());
		/*
		 * THIS LINE USED TO END "so fusing the K slices a device
		 * holds would save N of them", and fusing HAS been built and
		 * measured: CHARSIU_NPU_READ_FUSE is 2.3% SLOWER on
		 * Llama-3.2-1B and flat on Qwen3, because it trades s
		 * sequential Y round trips for s scattered source streams and
		 * this loop is already bandwidth bound. The note beside
		 * read_rows says so at length.
		 *
		 * A runtime that keeps printing a suggestion the tree has
		 * refuted will have it taken up again, and it was -- by the
		 * round that read this very output. The count is still worth
		 * printing; the advice is not, so the line names the knob and
		 * says it lost.
		 */
		if (g->bread_passes)
			fprintf(stderr, "charsiu NPU: the read walked Y %lu times"
				" over %lu (device, output range) pairs"
				" (%lu of them are the K slices; fusing those"
				" is CHARSIU_NPU_READ_FUSE and it measured"
				" SLOWER, see read_rows)\n",
				g->bread_passes, g->bread_ranges,
				g->bread_passes - g->bread_ranges);
		/*
		 * THE OUTPUT INVALIDATE, ON WHAT IT IS CHARGED AND ON WHAT IT
		 * WOULD BE. npu_prep_cost measures cache maintenance alone at
		 * 13.8 GB/s with a 1.4 us floor an ioctl, so the difference
		 * between these two numbers can be priced without another
		 * board round. The saving is an UPPER bound: it assumes a
		 * stride that fits the tensor costs nothing else, and
		 * out_stride is read by the job's output address and by the
		 * read back, so making it per tensor is a change to both.
		 */
		if (g->infini_n)
			fprintf(stderr, "charsiu NPU: the activation clean was"
				" charged on %.1f MB over %lu finis; the slots a"
				" call touches are %.1f MB. Its PREP is already"
				" off (CHARSIU_NPU_INPREP) because the device only"
				" reads it; the clean is what makes the bytes"
				" visible, and DRM_ROCKET_FINI_BO takes a handle"
				" with no range\n",
				g->infini_b / 1e6, g->infini_n,
				g->inneed_b / 1e6);
		/*
		 * ONLY WHEN THERE IS AN EXCESS TO NAME. A call the early-done
		 * wait ends skips the invalidate but still counts the slots it
		 * wrote (r458: 122 preps against 381 MB written), and the unsigned
		 * difference printed "18446744073333.5 MB is out_stride" and a
		 * cost of 1.3e12 ms -- a priced hint for a saving that is not
		 * there.
		 */
		if (g->outprep_n && g->outprep_b <= g->outneed_b)
			fprintf(stderr, "charsiu NPU: the output invalidate was"
				" charged on %.1f MB over %lu preps, no more than"
				" the %.1f MB of slots written, so there is no"
				" out_stride excess to price\n",
				g->outprep_b / 1e6, g->outprep_n,
				g->outneed_b / 1e6);
		else if (g->outprep_n)
			fprintf(stderr, "charsiu NPU: the output invalidate was"
				" charged on %.1f MB over %lu preps; the slots"
				" actually written are %.1f MB, so %.1f MB is"
				" out_stride being nmax*4 rather than the"
				" tensor's n (about %.0f ms at npu_prep_cost's"
				" 13.8 GB/s, an upper bound)\n",
				g->outprep_b / 1e6, g->outprep_n,
				g->outneed_b / 1e6,
				(g->outprep_b - g->outneed_b) / 1e6,
				(double)(g->outprep_b - g->outneed_b) / 13.8e9
					* 1e3);
		if (g->bfused_groups)
			fprintf(stderr, "charsiu NPU: the fused read took %lu"
				" ranges carrying %lu slices, so Y was touched"
				" %lu times fewer\n", g->bfused_groups,
				g->bfused_slices,
				g->bfused_slices - g->bfused_groups);
		if (g->bpack_pooled + g->bpack_serial)
			fprintf(stderr, "charsiu NPU: packed %lu activations on"
				" the pool and %lu one thread (%s)\n",
				g->bpack_pooled, g->bpack_serial,
				g->packpool == 1 ? "CHARSIU_NPU_PACK_POOL=1, always" :
				g->packpool == 0 ? "CHARSIU_NPU_PACK_POOL=0, never" :
				"pooled from CHARSIU_NPU_PACK_POOL_MIN groups");
		if (g->bpack_copied + g->bpack_direct)
			fprintf(stderr, "charsiu NPU: pack2: %lu slices copied"
				" from the other device's object, %lu packed"
				" straight out of X with no gather\n",
				g->bpack_copied, g->bpack_direct);
		if (g->bread_pooled + g->bread_serial)
			fprintf(stderr, "charsiu NPU: read back %lu slots on the pool"
				" and %lu one thread (%s)\n",
				g->bread_pooled, g->bread_serial,
				g->poolread == 1 ? "CHARSIU_NPU_POOL_READ=1, always" :
				g->poolread == 0 ? "CHARSIU_NPU_POOL_READ=0, never" :
				"pooled from CHARSIU_NPU_POOL_READ_MIN elements of output");
		if (solve3(m, v, x))
			fprintf(stderr, "charsiu NPU: the cost model did not fit "
				"(the calls do not separate 'a task' from 'a "
				"MB': %lu calls, tasks summed %.0f, MB summed "
				"%.1f)\n", g->calls, g->f_t, g->f_m);
		if (!solve3(m, v, x)) {
			double fix = x[0] * (double)g->calls / 1e3;
			double tsk = x[1] * (double)g->tasks_hi / 1e3;
			double byt = x[2] * g->mb_hi / 1e3;

			fprintf(stderr,
				"charsiu NPU: us a call = %.0f + %.1f a task "
				"+ %.1f a MB (both on the busier core), so of "
				"%.0f ms in the hardware path %.0f ms is per "
				"call, %.0f ms is per task and %.0f ms is the "
				"weights at %.2f GB/s across %u core%s\n",
				x[0], x[1], x[2], g->mv_busy_us / 1e3, fix, tsk,
				byt, byt > 0.0 ? g->weight_mb / byt : 0.0,
				g->ndev, g->ndev == 1 ? "" : "s");
			/*
			 * THE RESIDUAL, NOT THE SUM. fix + tsk + byt is the
			 * hardware path to the last decimal by construction --
			 * see the comment on f_yy -- so the number that says
			 * whether to believe the split is how far a typical
			 * call sits off the line. On TinyLLAMA's five decode
			 * shapes that is 9 us against a 540 us mean call,
			 * 1.7%; anything much larger means the calls are not
			 * three terms and the megabyte figure above should not
			 * be quoted.
			 */
			if (g->mv_busy_us > 0.0) {
				double ss = g->f_yy - x[0] * g->f_y
					  - x[1] * g->f_ty - x[2] * g->f_my;
				double rms = ss > 0.0
					   ? sqrt(ss / (double)g->calls) : 0.0;

				/* SAY WHICH PATH, because "the hardware
				 * path" has meant two different totals in this
				 * file and the difference is every batched
				 * millisecond of the run. */
				fprintf(stderr,
					"charsiu NPU: %.0f%% of the %.0f ms "
					"DECODE hardware path is dispatch "
					"rather than bytes (the batched entry "
					"is not in this ratio), and a typical "
					"call sits %.0f us off that line, "
					"%.1f%% of the %.0f us it takes\n",
					100.0 * (fix + tsk) / (g->mv_busy_us / 1e3),
					g->mv_busy_us / 1e3,
					rms,
					100.0 * rms * (double)g->calls / g->f_y,
					g->f_y / (double)g->calls);
			}
		} else {
			fprintf(stderr,
				"charsiu NPU: too few distinct shapes to split "
				"that into a fixed and a per byte part\n");
		}
	}
	if (g->slow_n)
		fprintf(stderr,
			"charsiu NPU: %lu of %lu submits came in under %.1f "
			"GB/s, worst %.2f at K=%u N=%u\n"
			"charsiu NPU: the floor is a RATE, so the stall that "
			"trips it scales with the tensor -- and only the three "
			"UNGROUPED ones are watched at all, of which K=2048 "
			"N=2048 is the smallest and trips on a 1 ms hiccup\n",
			g->slow_n, g->submits, g->min_gbs, g->slow_worst,
			g->slow_worst_k, g->slow_worst_n);
	if (g->kfit)
		fprintf(stderr,
			"charsiu NPU: KFIT narrowed %u of %u staged tensors\n",
			g->kfit_hits, g->kfit_seen);
	if (g->kwide_only)
		fprintf(stderr,
			"charsiu NPU: KFIT narrowed 0 of 0 staged tensors "
			"(wide buffers only, no slicing)\n");
	if (!g->submits)
		fprintf(stderr,
			"charsiu NPU: NOTHING RAN ON THE HARDWARE. Every number "
			"in this run came from the CPU.\n");
	if (g->alt) {
		fprintf(stderr, "charsiu NPU: the eight bit layers "
			"(CHARSIU_NPU_INT8_LAYERS), on their own device, %u "
			"tensors:\n", g->alt->n_ent);
		charsiu_npu_report(g->alt);
	}
}

/*
 * One range of a slice's output channels: gather the quantised bytes into the
 * shape the packer wants, then pack them. Both are indexed by channel and both
 * write disjoint bytes, so the ranges do not meet.
 */
struct wrows {
	struct charsiu_npu *g;
	const struct npu_tensor *t;
	const struct charsiu_matmul *mm;
	unsigned n0, k0, k;
};

static void pack_rows(void *vw, uint64_t r0, uint64_t nr)
{
	const struct wrows *w = vw;
	struct charsiu_npu *g = w->g;
	/*
	 * TWO SEPARATE QUESTIONS, and they used to be one. pk is how the
	 * weight is STORED and g->w4 is what the device wants HANDED to it: an
	 * unsigned byte around a zero point of 128 for int8, or the signed code
	 * in the low nibble for int4, which is what two's complement already
	 * puts there for a value in [-8, 7]. Unpack first, then decide the
	 * byte, and the two are free to differ -- which they do whenever a
	 * caller forces int8 on the device while the quantiser is at four bits.
	 */
	const int pk = w->t->packed;
	const size_t stride = npu_q_stride_t(w->t);

	for (uint64_t r = r0; r < r0 + nr; r++) {
		const int8_t *src = w->t->q + (size_t)(w->n0 + r) * stride;
		uint8_t *dst = g->scratch + (size_t)r * w->k;

		for (unsigned c = 0; c < w->k; c++) {
			uint64_t i = (uint64_t)w->k0 + c;
			int v = pk ? q_code(src, i) : src[i];

			dst[c] = w4_for(g, w->t)
					? (uint8_t)((unsigned)v & 0xfu)
					: (uint8_t)(v + 128);
		}
	}
	charsiu_pack_weights_rows(w->mm, g->scratch, g->wpack,
				  (unsigned)r0, (unsigned)nr);
}

/*
 * THE ZERO POINT CORRECTION FOR ONE SLICE: the sum of this slice's codes,
 * channel by channel, which charsiu_build_coefs folds into the coefficient
 * buffer so the hardware's unsigned operand comes back to the signed one.
 *
 * ITS CALLER'S !g->w4 GATE IS NOT THE SAME QUESTION AS "q IS ONE BYTE A
 * CODE". This runs when the DEVICE is int8, and an int8 device does not make
 * the WEIGHTS int8: a tower that forced want_w4 = 0 -- which every batching
 * caller does, because w4a16 makes exactly one row -- under a config that sets
 * CHARSIU_NPU_W4V has int4 codes in a packed q and an int8 device reading them.
 * Summing the bytes there would add two codes at a time and put a wrong
 * correction into every coefficient, which the hardware applies without
 * complaint and which comes back as text.
 *
 * IT IS ALSO WHY THIS IS ITS OWN FUNCTION. Nothing here can be reached from a
 * host without an NPU -- add_slice needs three buffer objects before it gets
 * this far -- so the only way to check a reader of q against the layout it
 * reads is to be able to call it.
 */
static void slice_wsum(const struct npu_tensor *t, unsigned n0, unsigned n,
		       unsigned k0, unsigned k, int32_t *wsum)
{
	const int pk = t->packed;
	const size_t stride = npu_q_stride_t(t);

	for (unsigned r = 0; r < n; r++) {
		const int8_t *src = t->q + (size_t)(n0 + r) * stride;
		int32_t a = 0;

		for (unsigned c = 0; c < k; c++) {
			uint64_t i = (uint64_t)k0 + c;

			a += pk ? q_code(src, i) : src[i];
		}
		wsum[r] = a;
	}
}

/*
 * THE CPU'S ROWS, PACKED TWO WEIGHTS TO A BYTE: rows [n0, n) of t into cq,
 * ((k + 1) / 2) bytes each, low nibble first.
 *
 * WHICH IS BYTE FOR BYTE WHAT t->q ALREADY HOLDS on the int4 path, so that
 * case is a memcpy of the row and the loop underneath is what is left for a q
 * still held one byte a code. That is not dead code and the reason is worth
 * keeping: an int8 DEVICE never reaches here at all, because the whole split is
 * gated on g->w4 -- but an int4 device whose quantiser was narrowed by
 * CHARSIU_NPU_W4_ONLY does, and its q is not packed.
 */
static void cq_fill(const struct npu_tensor *t, unsigned n0, uint8_t *cq)
{
	const int pk = t->packed;
	const size_t stride = npu_q_stride_t(t);
	size_t per = ((size_t)t->k + 1) / 2;
	unsigned nc = (unsigned)t->n - n0;

	for (unsigned r = 0; r < nc; r++) {
		const int8_t *src = t->q + (size_t)(n0 + r) * stride;
		uint8_t *dst = cq + (size_t)r * per;
		uint64_t i;

		if (pk) {
			memcpy(dst, src, per);
			continue;
		}
		for (i = 0; i + 1 < t->k; i += 2)
			dst[i >> 1] = (uint8_t)((src[i] & 0xf) |
						((src[i + 1] & 0xf) << 4));
		if (i < t->k)
			dst[i >> 1] = (uint8_t)(src[i] & 0xf);
	}
}

/*
 * THE EXTENT OF ONE SLICE, IN ONE PLACE.
 *
 * charsiu_npu_add walks the (ki, ni) grid TWICE -- once to find out how many
 * slices each device is about to be given, so the output buffers can be sized
 * for what they will actually hold, and once to stage them. The two walks have
 * to agree exactly or a slice writes past the end of a buffer sized for fewer,
 * so the widths are computed here rather than written out twice.
 */
static unsigned slice_k0(const struct charsiu_npu *g,
			 const struct npu_tensor *t, uint64_t k, unsigned ks,
			 unsigned ki)
{
	return charsiu_slice_k0(k, ks, ki, eff_kmax(g, t), g->even_ks, g->kfit);
}

static unsigned slice_k(const struct charsiu_npu *g,
			const struct npu_tensor *t, uint64_t k, unsigned ks,
			unsigned ki)
{
	return charsiu_slice_kw(k, ks, ki, eff_kmax(g, t), g->even_ks, g->kfit);
}

/* output range ni of n_npu cut every nw channels (npu_entry.nw) */
static unsigned slice_n(unsigned nw, unsigned n_npu, unsigned ni)
{
	unsigned n0 = ni * nw;

	return (n_npu - n0) < nw ? (n_npu - n0) : nw;
}

/*
 * A TENSOR THAT IS A CALL OF ITS OWN SHOULD NOT SIT ON ONE CORE.
 *
 * The deal balances a call's slices over the two cores, and q against k + v,
 * or gate against up, comes out even. A width mix breaks those groups up:
 * attn_q alone in eight bits is ONE 2 MB slice, 286 us on one core with the
 * other idle, and an eight bit ffn_down of K 3072 is three slices, two to one
 * (TaishanPi 3M, Qwen3-0.6B). So a tensor with no partner of its own width,
 * whose K slices cannot be shared out evenly, is cut in two along N as well.
 *
 * WHERE IT IS EXACT ONLY. The eight bit device sums its slices as integers, so
 * their order cannot matter; at four bits the K slices are added in float in
 * the order the cores hold them, which one or two slices cannot change and
 * three can. So there: every tensor of the eight bit device, and a four bit
 * one of at most two K slices, in a mixed model, that lost its group. A model
 * with no mix is dealt as before.
 *
 * CHARSIU_NPU_NSPLIT=0 is the control.
 *
 * CHARSIU_NPU_NSPLIT_W4=1 (off until a board has timed it) cuts any lone four
 * bit tensor, three K slices and a model with no mix included: ffn_down of
 * Qwen3-0.6B is K 3072, two slices on one core and one on the other. The sum
 * keeps its order. charsiu_npu_matvec and the group call walk the slots K slice
 * major, whichever core holds them, and batch_read_device reads each output
 * range in ascending K (see npu_entry.gmix). Cut in two, a range sits whole on
 * one core. It is part of the packed cache's key, so the first start with it
 * writes that file again.
 */
static int lone_width(const char *name)
{
	static const char *const grp[2][3] = {
		{ ".attn_q.", ".attn_k.", ".attn_v." },
		{ ".ffn_gate.", ".ffn_up.", NULL },
	};
	unsigned bits = npu_weight_bits(name);

	for (unsigned a = 0; a < 2; a++)
		for (unsigned i = 0; i < 3 && grp[a][i]; i++) {
			const char *at = strstr(name, grp[a][i]);

			if (!at)
				continue;
			for (unsigned j = 0; j < 3 && grp[a][j]; j++) {
				char sib[96];

				if (j == i)
					continue;
				snprintf(sib, sizeof(sib), "%.*s%s%s",
					 (int)(at - name), name, grp[a][j],
					 at + strlen(grp[a][i]));
				if (npu_weight_bits(sib) == bits)
					return 0;
			}
			return 1;
		}
	return 1;       /* attn_output, ffn_down: always a call each */
}

static unsigned split_nw(const struct charsiu_npu *g,
			 const struct npu_tensor *t, unsigned n_npu, unsigned ks)
{
	double load[2] = { 0.0, 0.0 }, all;

	if (g->ndev < 2 || n_npu > g->nmax || n_npu < 128 ||
	    !charsiu_env_flag("CHARSIU_NPU_NSPLIT", 1))
		return g->nmax;
	if (!(g->exact8 || (g->alt && w4_for(g, t) && ks <= 2) ||
	      (w4_for(g, t) && charsiu_env_flag("CHARSIU_NPU_NSPLIT_W4", 0))))
		return g->nmax;
	if (!lone_width(t->name))
		return g->nmax;
	for (unsigned ki = 0; ki < ks; ki++)
		load[load[0] <= load[1] ? 0 : 1] += slice_k(g, t, t->k, ks, ki);
	all = load[0] + load[1];
	if (2.0 * (load[0] > load[1] ? load[0] : load[1]) <= 1.15 * all)
		return g->nmax;
	return (n_npu / 2 + 31) & ~31u;    /* the read order's group of 32 */
}

/*
 * THE OUTPUT SLOT STRIDE, AND WHY IT IS A KNOB RATHER THAN A FIX.
 *
 * g->out_stride is nmax * 4 -- 32 KB at the default 8192 -- whatever the
 * tensor's own n is, and charsiu_bo_prep invalidates a WHOLE buffer object:
 * DRM_ROCKET_PREP_BO takes a handle and has no offset or length, so the
 * kernel has no way to be told about a range. Counted on boot 1b50bcda, 32
 * tokens, four models:
 *
 *   model            charged   written   ratio
 *   Llama-3.2-1B     289.0 MB   78.1 MB   3.7
 *   gemma-3-1b       273.6      55.4      4.9
 *   Qwen3-0.6B       301.9      38.4      7.9
 *   Phi-3.5-mini     535.5     151.1      3.5
 *
 * At npu_prep_cost's 13.8 GB/s that difference is 15 to 28 ms of a run. Giving
 * each entry a stride of its own widest slice instead is the same change the
 * buffer SIZE makes, so the saving is real bytes and not an accounting trick:
 * on Llama the charge falls from 559.5 MB to 207.2 MB for the same 150.6 MB
 * written.
 *
 * IT IS THE DEFAULT, AND THE EVIDENCE IS BOTH HALVES. Boot 1b50bcda, 594 MHz,
 * performance governor, one binary, arms alternating, three readings each,
 * 128 generated tokens:
 *
 *   model            FIT=0 (range)     FIT=1 (range)     margin
 *   Llama-3.2-1B     21.18 (0.38%)     21.60 (0.19%)     +1.98%
 *   Qwen3-0.6B       26.21 (1.68%)     27.04 (0.55%)     +3.17%
 *   gemma-3-1b       20.21 (0.00%)     20.62 (0.34%)     +2.03%
 *   tinyllama-1.1b   22.03 (1.70%)     22.54 (0.27%)     +2.29%
 *
 * Every margin clears BOTH arms' own spread, and the text is identical on all
 * ten models the board holds, which is the bar board_text_all.sh sets. A
 * wrong stride is a wrong answer and not a slow one -- it moves the address
 * every slot writes to, the address the read back walks, and the bounds check
 * between them, and all three move together here.
 *
 * CHARSIU_NPU_OUT_FIT=0 puts the nmax-wide stride back.
 *
 * AND THE ANSWER WAS ALREADY IN THIS FILE, ON THE OTHER PATH. The BATCHED
 * output has been sized this way since the round that found 652 ms of a 1811
 * ms matmul in its allocations, and its comment gives the same reason in the
 * same words: "SIZED FOR THIS TENSOR'S OWN WIDEST SLICE, not for nmax. attn_q
 * is 2048 wide and the head is 8192; one buffer for both makes attn_q pay the
 * head's cache maintenance on every call." Prefill learned it and decode did
 * not, and nothing compared the two paths, so the decode side kept paying for
 * another forty rounds.
 *
 * AND THE BYTES DO NOT EXPLAIN THE WHOLE GAIN. 352 MB at 13.8 GB/s is 25 ms
 * of a 6042 ms run, 0.42%, against a measured 1.98% on that model. So
 * something besides the cache maintenance moved -- a smaller buffer is also
 * fewer pages to allocate and map, and this tree has measured an allocation
 * and called it a matmul before. That is an open attribution, not an
 * explanation, and the knob is what a round would use to close it.
 */
static unsigned out_fit_stride(const struct charsiu_npu *g, unsigned n_npu,
			       unsigned nw)
{
	unsigned w;

	if (!charsiu_env_flag("CHARSIU_NPU_OUT_FIT", 1))
		return g->out_stride;
	w = n_npu < nw ? n_npu : nw;
	/* the slots of one entry index by a single stride, so it is the widest
	 * slice's width; slice_n only ever returns less for the last one */
	return w * 4u;
}

/* the weight megabytes a slice costs the device it lands on, at its own width */
static double slice_mb(int w4, unsigned k, unsigned n)
{
	return (double)k * (double)n / (w4 ? 2.0 : 1.0) / 1e6;
}

/*
 * WHICH CORE THIS SLICE GOES TO -- the one decision point, control included.
 *
 * The two terms are the board's fitted line for a call, minus its intercept:
 *
 *     us a call = 128.7 + 36.8 * tasks + 110.0 * MB      (busier core)
 *
 * Both devices pay the 128.7 whatever this returns, so charging it here would
 * only add a constant to both sides of every comparison. What is left says a
 * task is worth a third of a megabyte, which is why the deal cannot be by bytes
 * alone: a run of tiny slices piled on one core costs real time.
 *
 * AND THAT FIT IS WITHDRAWN. Its per task term was, until round 414, the
 * only place in the tree where a withdrawn number was still RUNNING rather than
 * quoted. It is not any more -- see the round below the paragraph after next --
 * and what is left of the fit here is the megabyte term, which the same
 * withdrawal leaves standing.
 *
 * The line above is the 2026-08-31 hand computed stage fit. Its per task term
 * was refuted eight days later by round 152, which measured a job directly at
 * 16.85 us + 4.81 us a task on a matmul with no arithmetic in it, and r412's
 * counter reads 7.7 us a task on gemma4 and 3.2 on gemma3. See the withdrawal
 * beside busy_us for the whole of it.
 *
 * So "a task is worth a third of a megabyte" was 1/15 to 1/36 at the measured
 * coefficients, and this deal was charging a task five to twelve times what it
 * costs. The megabyte term is fine: 110.0 against a measured 114.3 to 116.7,
 * and it is the term that turned out to be deciding the deal anyway.
 *
 * THE BOARD ANSWERED THE BOARD QUESTION, ROUND 414. This stood as "left
 * alone on purpose -- changing it changes which core every slice lands on, and
 * that is a board question, not a desk one" for eight days, and it could not be
 * acted on because the only way to try the other value was to edit this file
 * and rebuild, and two binaries is the one thing a paired arm must not be.
 * CHARSIU_NPU_DEAL_US_TASK made it one environment variable and one round.
 *
 * One binary, one boot, four alternating pairs, performance governor,
 * tests/board_deal.sh:
 *
 *   model          36.8       4.81      margin   balance 36.8 -> 4.81
 *   gemma-4-E2B    9.58 t/s   9.55 t/s  -0.31%   1.03x -> 1.02x
 *   gemma-3-1b    21.68      21.66      -0.09%   1.08x -> 1.08x
 *   Qwen3-0.6B    30.62      30.70      +0.26%   1.06x -> 1.06x
 *
 * Every margin is inside its own arm's spread, and the text is identical across
 * both arms and all four repeats on all three models. The per task term does
 * not decide this deal on these shapes -- the megabyte term does -- and the one
 * place it moved anything, it moved gemma4 a hundredth TOWARDS balanced.
 *
 * So the default is the measured 4.81, which is also what npu_job_cost and
 * charsiu_shapes have used since round 155. The reason for keeping a refuted
 * number was that replacing it with an unmeasured one is no better. 4.81 is no
 * longer unmeasured here.
 *
 * THIS IS THREE MODELS, NOT NINE. It is level on the three that were run and
 * that is what the sentence above says; the nine model regression is what says
 * whether it is level on the rest.
 *
 * CHARSIU_NPU_DEAL_INDEX PUTS THE OLD DEAL BACK, and it has to be here
 * rather than at the call site because the sizing pass and the staging pass
 * both ask this question and a switch either of them missed would size a buffer
 * for one deal and fill it with another.
 *
 * THE COUNTERS COME IN AS A PARAMETER AND THAT IS DELIBERATE, WHICH IS ALSO
 * WHY g IS const HERE WHILE THIS FUNCTION STILL CHANGES STATE. The staging pass
 * hands it g->deal_load and moves the run along; the sizing pass hands it a
 * copy on the stack and asks the same question without disturbing anything. One
 * function, two callers, and no way for them to answer differently.
 */
#define DEAL_US_TASK    4.81
#define DEAL_US_MB    110.0

/*
 * THE KNOB THE PARAGRAPH ABOVE SAYS IS MISSING. "It is on the board list"
 * was true for eight days and could not be acted on, because the only way to
 * try 4.81 against 36.8 was to edit this file and rebuild -- which is a
 * different binary, and two binaries is the one thing a paired arm must not
 * be. Reading it from the environment makes both arms the same md5 and the
 * question a single board round.
 *
 * The default is still 36.8. A refuted number that ships is a bad thing; a
 * refuted number replaced by an unmeasured one is not an improvement, and the
 * measurement is what this knob is for.
 */
static double deal_us_task(void)
{
	static double v;
	static int set;

	if (!set) {
		const char *e = getenv("CHARSIU_NPU_DEAL_US_TASK");

		v = e && *e ? atof(e) : DEAL_US_TASK;
		set = 1;
	}
	return v;
}

static unsigned deal_pick(const struct charsiu_npu *g, double load[2],
			  int w4, unsigned ki, unsigned ni, unsigned ns,
			  unsigned k, unsigned n)
{
	unsigned d;

	if (g->ndev < 2)
		return 0;
	if (g->deal_index)
		return (ki * ns + ni) & 1;
	d = load[0] <= load[1] ? 0 : 1;
	load[d] += deal_us_task() + DEAL_US_MB * slice_mb(w4, k, n);
	return d;
}

/*
 * THE PACKED CACHE: what add_slice writes into a slice's weight and
 * coefficient buffers, kept beside the code cache as <CHARSIU_NPU_CACHE>.pk,
 * so a warm start copies those bytes into the buffers instead of unpacking
 * codes, packing them and building coefficients. r514 on the TaishanPi 3M,
 * warm code cache: 0.6B pack and upload 2.9 s, 1.7B 5.1 s, of which packing
 * 0.8 / 2.9 s and the copy 0.3 / 1.1 s.
 *
 * ONE SEQUENTIAL FILE, like the code cache: records in the order slices are
 * staged (both devices and the int8 alt device share the stream), each
 * checked against the slice asking for it -- tensor name, rows, columns,
 * weight type and both byte counts. A record that does not match stops the
 * reading and removes the file, so the next start writes it again.
 *
 * WHAT MAKES ITS BYTES THE SAME BYTES. They are a function of the codes and
 * of how this binary packs them under this environment, so the header holds
 * all three: the code cache's own header (model, variant, width, group), the
 * commit this was built from (pk_packer), and a
 * hash of every CHARSIU_ variable but the few that cannot touch staging. It
 * is read only while the code cache is being read (the codes are the cached
 * ones) and written whenever it does not match. The register streams
 * are NOT cached: they hold this run's buffer addresses, and cost 12 ms.
 *
 * CHARSIU_NPU_PACK_CACHE=0 turns it off with the code cache still on.
 */
#define PK_MAGIC 0x4b505343u     /* "CSPK" */
/*
 * 1 -> 2 (r517): a payload is stored without its trailing zero bytes (wlen,
 * clen), because a new buffer object is already zero: the coefficient
 * buffer is sized for what the DPU may read, not for what is written, and
 * was 156 MB of the 1.7B's 1016 MB file. And it is read with pread straight
 * into the buffer object's mapping, not copied out of a mapping of the file:
 * no page table for a 1 GB file, and the kernel was told at open to read the
 * whole file ahead (POSIX_FADV_WILLNEED) while the buffers are allocated.
 */
#define PK_FORMAT 2u

struct pk_head {
	uint32_t magic, format;
	uint64_t exe_size, exe_mtime, env_hash;
	unsigned char codes[128];       /* npu_wcache_ident(), zero padded */
};

struct pk_rec {
	char name[80];
	uint32_t n0, n, k0, k, wdtype, pad;
	uint64_t wbytes, cbytes;       /* the buffers' payload sizes: the key */
	uint64_t wlen, clen;           /* what is stored: the rest is zero */
};

static struct {
	int inited, mode;               /* mode: 0 off, 1 reading, 2 writing */
	FILE *f;
	unsigned char *map;
	size_t size, off;
	char path[1100], tmp[1200];
	unsigned long hits, written, missed;
} pk;

/* staging cannot see these, so a change in them must not rebuild the file */
static int pk_env_skip(const char *e)
{
	static const char *const skip[] = {
		"CHARSIU_DIAG=", "CHARSIU_THREADS=", "CHARSIU_WCACHE=",
		"CHARSIU_NPU_CACHE=", "CHARSIU_NPU_CACHE_STAMP=",
		"CHARSIU_NPU_PACK_CACHE=", "CHARSIU_CPUS=", "CHARSIU_STAGES=",
		"CHARSIU_RUN=", "CHARSIU_NPU_VERBOSE=", "CHARSIU_CPU_HOLD=",
		/* set by the scripts or by charsiu_serve, and no weight's */
		"CHARSIU_MODEL=", "CHARSIU_CONFIG=", "CHARSIU_LIB=",
		"CHARSIU_HOME=", "CHARSIU_POOL_CPUS=", "CHARSIU_SPEC=",
		"CHARSIU_NPU_SMALL_M=",
		/* what mem_budget found free for the attention mirror: another
		 * number at every start on a board short of memory */
		"CHARSIU_ATTN_NPU_MB=",
		/* a front door's; what it stands for is in INT8_LAYERS */
		"CHARSIU_ACCURATE=",
		"CHARSIU_MEM_SHARE=",
		/* the device layers' counters, this one's and the Windows
		 * port's: a run that only counts must start as the run it
		 * is compared with does, from the same file */
		"CHARSIU_DEV_STATS=", "CHARSIU_RKNPU_STATS=",
		/* host loops and cache maintenance, no weights */
		"CHARSIU_NPU_EX8_FAST=", "CHARSIU_NPU_EX8_TAIL=",
		"CHARSIU_NPU_BIN_CLEAN=",
	};

	for (size_t i = 0; i < sizeof(skip) / sizeof(skip[0]); i++)
		if (!strncmp(e, skip[i], strlen(skip[i])))
			return 1;
	return 0;
}

static int pk_cmpstr(const void *a, const void *b)
{
	return strcmp(*(const char *const *)a, *(const char *const *)b);
}

extern char **environ;

static uint64_t pk_env_hash(void)
{
	uint64_t h = 1469598103934665603ull;
	const char *v[512];
	unsigned n = 0;

	for (char **e = environ; e && *e && n < 512; e++)
		if (!strncmp(*e, "CHARSIU_", 8) && !pk_env_skip(*e))
			v[n++] = *e;
	qsort(v, n, sizeof(v[0]), pk_cmpstr);
	for (unsigned i = 0; i < n; i++) {
		for (const char *p = v[i]; *p; p++)
			h = (h ^ (unsigned char)*p) * 1099511628211ull;
		h = (h ^ 0xffu) * 1099511628211ull;
	}
	return h;
}

/*
 * NEVER IN PLACE, the code cache's rule (wcache_commit in npuquant.c): the
 * file is written as <path>.tmp.<pid> and renamed over <path> at exit, and
 * the only other thing done to <path> is unlink. Another process may be
 * copying out of its mapping.
 */
static void pk_drop(const char *why)
{
	if (pk.f)
		fclose(pk.f);
	pk.f = NULL;
	if (pk.mode == 2)
		remove(pk.tmp);
	else if (pk.mode == 1 && why)
		remove(pk.path);
	if (pk.mode && why)
		fprintf(stderr, "charsiu: packed cache %s: %s; removed, the "
			"next start writes it again\n", pk.path, why);
	pk.mode = 0;
	pk.map = NULL;       /* not unmapped: nothing points into it, cheap */
}

static void pk_atexit(void)
{
	if (pk.mode != 2 || !pk.f)
		return;
	if (fclose(pk.f) || rename(pk.tmp, pk.path))
		remove(pk.tmp);
	pk.f = NULL;
	pk.mode = 0;
}

void charsiu_model_cache_done(void)
{
	pk_atexit();
	npu_wcache_done();
}

/*
 * WHICH PACKER THIS IS. The executable's size and mtime said it, and with two
 * programs sharing a file (charsiu_run and charsiu_serve) each would find the
 * other's not its own. Programs of one clean commit pack alike, so the commit
 * names it; a build of a changed tree, or of none, still goes by the file.
 */
static void pk_packer(struct pk_head *h)
{
	static const char b[] = CHARSIU_BUILD;
	struct stat sb;

	if (!strstr(b, "dirty") && !strstr(b, "unknown")) {
		h->exe_size = 1469598103934665603ull;
		for (const char *p = b; *p; p++)
			h->exe_size = (h->exe_size ^ (unsigned char)*p) *
				      1099511628211ull;
	} else if (!stat("/proc/self/exe", &sb)) {
		h->exe_size = (uint64_t)sb.st_size;
		h->exe_mtime = (uint64_t)sb.st_mtime;
	}
}

static void pk_init(void)
{
	const char *cache = getenv("CHARSIU_NPU_CACHE");
	struct pk_head want, h;
	struct stat sb;
	const void *id;
	size_t idl;
	int ws;

	pk.inited = 1;
	if (!cache || !*cache || !charsiu_env_flag("CHARSIU_NPU_PACK_CACHE", 1))
		return;
	ws = npu_wcache_state();
	if (!ws)
		return;
	memset(&want, 0, sizeof(want));
	want.magic = PK_MAGIC;
	want.format = PK_FORMAT;
	pk_packer(&want);
	want.env_hash = pk_env_hash();
	id = npu_wcache_ident(&idl);
	memcpy(want.codes, id, idl < sizeof(want.codes) ? idl : sizeof(want.codes));
	snprintf(pk.path, sizeof(pk.path), "%s.pk", cache);

	if (ws == 1) {
		FILE *f = fopen(pk.path, "rb");

		if (f && fread(&h, sizeof(h), 1, f) == 1 &&
		    !memcmp(&h, &want, sizeof(h)) &&
		    !fstat(fileno(f), &sb) && sb.st_size > (off_t)sizeof(h)) {
			pk.f = f;
			pk.size = (size_t)sb.st_size;
			pk.off = sizeof(h);
			pk.mode = 1;
			/* the whole file, ahead, while buffers are allocated */
			posix_fadvise(fileno(f), 0, 0, POSIX_FADV_SEQUENTIAL);
			posix_fadvise(fileno(f), 0, 0, POSIX_FADV_WILLNEED);
			/* and the codes it replaces are not to be read ahead */
			npu_wcache_advise_random();
			if (charsiu_diag())
				fprintf(stderr, "charsiu: packed cache "
					"%s, reading\n", pk.path);
			return;
		}
		if (f)
			fclose(f);
		/* about the codes' size again, beside the old file until the
		 * new one is whole: the rule a first start has for both */
		if (!charsiu_cache_room(pk.path, stat(cache, &sb) ? 0 :
					(unsigned long long)sb.st_size / 5 * 6,
					1ull << 30))
			return;
	}
	snprintf(pk.tmp, sizeof(pk.tmp), "%s.tmp.%ld", pk.path, (long)getpid());
	pk.f = fopen(pk.tmp, "wb");
	if (!pk.f || fwrite(&want, sizeof(want), 1, pk.f) != 1) {
		if (pk.f)
			fclose(pk.f);
		pk.f = NULL;
		remove(pk.tmp);
		return;
	}
	atexit(pk_atexit);   /* pk_init runs once a process */
	pk.mode = 2;
	if (charsiu_diag())
		fprintf(stderr, "charsiu: packed cache %s, writing\n", pk.path);
}

static void pk_key(struct pk_rec *r, const struct npu_tensor *t,
		   unsigned n0, unsigned n, unsigned k0, unsigned k,
		   unsigned wdtype, size_t wb, size_t cb)
{
	memset(r, 0, sizeof(*r));
	snprintf(r->name, sizeof(r->name), "%s", t->name);
	r->n0 = n0; r->n = n; r->k0 = k0; r->k = k; r->wdtype = wdtype;
	r->wbytes = wb; r->cbytes = cb;
}

/* is the packed cache being read? (opens it on first asking) */
static int pk_reading(void)
{
	if (!pk.inited)
		pk_init();
	return pk.mode == 1;
}

/* the next record, if it is this slice's: its payloads read into the maps */
static int pk_take(const struct npu_tensor *t, unsigned n0, unsigned n,
		   unsigned k0, unsigned k, unsigned wdtype, size_t wb,
		   size_t cb, unsigned char *wmap, unsigned char *cmap)
{
	struct pk_rec want, r;
	int fd;

	if (!pk.inited)
		pk_init();
	if (pk.mode != 1)
		return 0;
	if (npu_wcache_state() != 1) {
		pk_drop("the code cache stopped being read");
		return 0;
	}
	pk_key(&want, t, n0, n, k0, k, wdtype, wb, cb);
	if (pk.size - pk.off < sizeof(r)) {
		pk.missed++;
		pk_drop("it ended early");
		return 0;
	}
	fd = fileno(pk.f);
	if (pread(fd, &r, sizeof(r), (off_t)pk.off) != (ssize_t)sizeof(r)) {
		pk.missed++;
		pk_drop("it could not be read");
		return 0;
	}
	want.wlen = r.wlen;
	want.clen = r.clen;
	if (memcmp(&r, &want, sizeof(r)) || r.wlen > wb || r.clen > cb ||
	    pk.size - pk.off - sizeof(r) < r.wlen + r.clen) {
		pk.missed++;
		pk_drop("a record does not match the slice asking for it");
		return 0;
	}
	/* the buffers are new, so zero past what is stored */
	if ((r.wlen && pread(fd, wmap, r.wlen, (off_t)(pk.off + sizeof(r)))
		       != (ssize_t)r.wlen) ||
	    (r.clen && pread(fd, cmap, r.clen,
			     (off_t)(pk.off + sizeof(r) + r.wlen))
		       != (ssize_t)r.clen)) {
		pk.missed++;
		pk_drop("a payload could not be read");
		return -1;
	}
	pk.off += sizeof(r) + r.wlen + r.clen;
	pk.hits++;
	return 1;
}

/* the length without trailing zero bytes */
static size_t pk_trim(const void *p, size_t n)
{
	const unsigned char *b = p;

	while (n && !b[n - 1])
		n--;
	return n;
}

static void pk_put(const struct npu_tensor *t, unsigned n0, unsigned n,
		   unsigned k0, unsigned k, unsigned wdtype,
		   const void *w, size_t wb, const void *c, size_t cb)
{
	struct pk_rec r;

	if (!pk.inited)
		pk_init();
	if (pk.mode != 2)
		return;
	/*
	 * BESIDE CODES THAT ARE READ AS WELL AS WRITTEN. The codes are the
	 * same either way, and asking for a cache being written meant that
	 * once the .wq was there a .pk of another program, build or setting
	 * was never replaced: every start opened a new one and dropped it.
	 */
	if (!npu_wcache_state()) {
		pk_drop("the code cache stopped being used");
		return;
	}
	pk_key(&r, t, n0, n, k0, k, wdtype, wb, cb);
	r.wlen = pk_trim(w, wb);
	r.clen = pk_trim(c, cb);
	if (fwrite(&r, sizeof(r), 1, pk.f) != 1 ||
	    fwrite(w, 1, r.wlen, pk.f) != r.wlen ||
	    fwrite(c, 1, r.clen, pk.f) != r.clen) {
		pk_drop("it could not be written");
		return;
	}
	pk.written++;
}

/*
 * THE INT8 DEVICE COUNTS TOO. r514's 0.6B line left 1.4 s of "pack and
 * upload" unaccounted and the 1.7B's nothing: the 0.6B's int8 mix tensors
 * are staged on g->alt (charsiu_npu_add recurses into it), whose counters
 * this did not print. Both devices' parts are summed now, and the alt
 * device's share is named.
 */
void charsiu_npu_stage_report(const struct charsiu_npu *g, FILE *out)
{
	const struct charsiu_npu *a;
	unsigned long bos;
	double al, pa, co, cf, rg, ca;

	if (!g)
		return;
	a = g->alt;
	bos = g->st_bos + (a ? a->st_bos : 0);
	al = g->st_alloc + (a ? a->st_alloc : 0);
	pa = g->st_pack + (a ? a->st_pack : 0);
	co = g->st_copy + (a ? a->st_copy : 0);
	cf = g->st_coef + (a ? a->st_coef : 0);
	rg = g->st_reg + (a ? a->st_reg : 0);
	ca = g->st_cached + (a ? a->st_cached : 0);
	fprintf(out, "charsiu: rk3576 pack and upload, by part: %lu buffer "
		"objects in %.0f ms (%.2f ms each), packing %.0f ms, the weight "
		"copy %.0f ms, coefficients %.0f ms, register streams %.0f ms, "
		"from the packed cache %.0f ms (%lu slices, %lu written)%s\n",
		bos, al / 1e3, bos ? al / 1e3 / (double)bos : 0.0,
		pa / 1e3, co / 1e3, cf / 1e3, rg / 1e3, ca / 1e3,
		pk.hits, pk.written, pk.missed ? ", it went out of step" : "");
	if (a)
		fprintf(out, "charsiu: of which the int8 device: %.0f ms in "
			"charsiu_npu_add (%lu buffer objects)\n",
			a->add_us / 1e3, a->st_bos);
}

/* One slice: rows [n0, n0+n) and columns [k0, k0+k) of t, writing region si. */
static int add_slice(struct charsiu_npu *g, unsigned di,
		     const struct npu_tensor *t,
		     unsigned n0, unsigned n, unsigned k0, unsigned k,
		     unsigned ki, unsigned si, uint32_t out_base,
		     unsigned ostride)
{
	struct npu_slot *s = &g->slot[g->n_slot];

	charsiu_note("staging a slice", (unsigned long)n, (unsigned long)k);
	int32_t *bias = NULL, *wsum = NULL;
	int rc = -1;
	double st0, st1;

	memset(s, 0, sizeof(*s));
	s->n0 = n0;
	s->k0 = k0;
	s->out_slot = si;
	s->di = di;
	/* the two cores share the CBUF, so the two devices take different
	 * windows -- see charsiu_job.cbuf_window */
	/*
	 * CHARSIU_CBUF_SWAP=1 GIVES DEVICE 0 WINDOW 1 AND DEVICE 1 WINDOW 0.
	 * The overlap fault's wrong word (row 16, channel 3, both cores in
	 * flight, 2026-09-04) sat in DEVICE 1's K slice in 48 of 48 element
	 * reads and never in device 0's. Device 1 is two things at once: the
	 * second fd, whose job rocket puts on whichever core is free, and
	 * CBUF window 1 (data at 0x1c00, weights at 0x2c00, the vendor's
	 * values off one capture). Swapping the windows keeps the fd and moves
	 * the window: if the wrong word moves to device 0, it is the window's;
	 * if it stays on device 1, it is the core's or the ordering's.
	 */
	s->job.cbuf_window = getenv("CHARSIU_CBUF_SWAP") ? di ^ 1u : di;
	s->job.mm.m = 1;
	s->job.mm.k = k;
	s->job.mm.n = n;
	s->job.mm.wdtype = w4_for(g, t) ? CHARSIU_INT4 : CHARSIU_INT8;
	s->job.mm.adtype = w4_for(g, t) ? CHARSIU_FP16 : CHARSIU_INT8;
	s->job.input_zero_point = 128;
	s->job.weight_zero_point = 128;
	s->job.output_zero_point = 0;
	s->job.input_scale = 1.0f;
	s->job.weight_scale = 1.0f;
	s->job.output_scale = 1.0f;
	s->job.acc_out = 1;

	st0 = now_us();
	if (charsiu_bo_alloc(g->dev[di], charsiu_weight_bytes(&s->job.mm) + 4096, &s->wt) ||
	    charsiu_bo_alloc(g->dev[di], charsiu_coef_bytes(&s->job.mm) + 4096, &s->coef) ||
	    charsiu_bo_alloc(g->dev[di], 4096, &s->regcmd)) {
		/*
		 * SAY WHICH BUFFER AND HOW BIG, because one of the three is
		 * enormous and it is not the weights.
		 *
		 * charsiu_coef_bytes bounds the coefficient surface by k*n,
		 * which makes it FOUR TIMES the weight buffer: 67 MB for an
		 * N=8192 slice. A 262144 wide output head is 32 such slices,
		 * so routing it asks for two gigabytes of coefficients on top
		 * of 150 MB of weights, and the allocation that fails is the
		 * reason a head worth forty percent of a gemma token stays on
		 * the CPU. The k*n bound is a guess nobody has measured -- see
		 * the comment on charsiu_coef_bytes -- and CHARSIU_COEF_ELEMS
		 * is how a board round finds the real one.
		 */
		fprintf(stderr, "charsiu: this slice wanted %.1f MB of weights "
			"and %.1f MB of coefficients\n",
			charsiu_weight_bytes(&s->job.mm) / 1e6,
			charsiu_coef_bytes(&s->job.mm) / 1e6);
		whine(g, "a buffer would not allocate", k, n);
		goto out;
	}
	st1 = now_us();
	g->st_alloc += st1 - st0;
	g->st_bos += 3;

	/*
	 * Gather this slice's scales into the order the sum wants. Only a
	 * grouped tensor has a scale per (channel, group); an ungrouped one is
	 * scaled once at the end, where the stride does not arise.
	 */
	if (tensor_grouped(g, t)) {
		uint64_t ng = t->k / t->kgroup;
		uint64_t gi = k0 / t->kgroup;

		s->sc = malloc((size_t)n * sizeof(float));
		if (!s->sc) {
			whine(g, "the scale gather would not allocate", k, n);
			goto out;
		}
		for (unsigned j = 0; j < n; j++)
			s->sc[j] = t->scale[(uint64_t)(n0 + j) * ng + gi];
	}

	/* its own slot in each shared buffer, baked into the stream */
	s->job.input_addr = (uint32_t)g->in[di].dma_address + ki * g->in_stride;
	s->job.output_addr = out_base + si * ostride;
	s->job.weight_addr = (uint32_t)s->wt.dma_address;
	s->job.coef_addr = (uint32_t)s->coef.dma_address;

	/*
	 * int8 wants unsigned bytes around a zero point of 128; int4 wants the
	 * signed code in the low nibble, which is what two's complement already
	 * puts there for a value in [-8, 7].
	 *
	 * AND THIS IS THE OTHER HALF OF A COLD START. Round 369's board log
	 * reads 4.4 seconds "adding" against 7.9 "quantising", and where the
	 * quantiser now splits over the pool this did not: 620 MB of nibbles
	 * gathered and packed on one core. Both steps index by output channel
	 * and write disjoint bytes, so a range of channels is a whole unit of
	 * work -- checked byte for byte against the whole matrix call at nine
	 * shapes and five split counts.
	 */
	{
		size_t wb = charsiu_weight_bytes(&s->job.mm);
		size_t cb = charsiu_coef_bytes(&s->job.mm);
		int got;

		if (!pk_reading())
			goto pack;
		st0 = now_us();
		g->st_pack += st0 - st1;
		charsiu_bo_prep(g->dev[di], &s->wt, 1000000000);
		charsiu_bo_prep(g->dev[di], &s->coef, 1000000000);
		got = pk_take(t, n0, n, k0, k, s->job.mm.wdtype, wb, cb,
			      s->wt.map, s->coef.map);
		if (got < 0) {
			/* part written: put the zeros back before packing */
			memset(s->wt.map, 0, wb);
			memset(s->coef.map, 0, cb);
		}
		if (got > 0) {
			charsiu_bo_fini(g->dev[di], &s->wt);
			charsiu_bo_fini(g->dev[di], &s->coef);
			st1 = now_us();
			g->st_cached += st1 - st0;
			st0 = st1;
			goto regs;
		}
		charsiu_bo_fini(g->dev[di], &s->wt);
		charsiu_bo_fini(g->dev[di], &s->coef);
		st1 = now_us();
	}
pack:
	{
		struct wrows wr = { g, t, &s->job.mm, n0, k0, k };

		memset(g->wpack, 0, charsiu_weight_bytes(&s->job.mm));
		if (g->serialpack)
			pack_rows(&wr, 0, n);
		else
			charsiu_parallel_for(pack_rows, &wr, n);
	}
	/*
	 * PACK INTO ORDINARY MEMORY AND THEN COPY, because the int4 layout
	 * writes STRIDED into the buffer -- sixteen consecutive bytes, then a
	 * jump of 256 -- and a buffer object's mapping does not absorb that the
	 * way a sequential write is absorbed. Round 352 spent 101 SECONDS
	 * staging 113 tensors this way against int8's 303 ms, at a steady
	 * second a tensor, and int8 only escapes it because its layout is
	 * nearly sequential. The copy afterwards is one sequential pass.
	 */
	st0 = now_us();
	g->st_pack += st0 - st1;
	charsiu_bo_prep(g->dev[di], &s->wt, 1000000000);
	memcpy(s->wt.map, g->wpack, charsiu_weight_bytes(&s->job.mm));
	charsiu_bo_fini(g->dev[di], &s->wt);
	st1 = now_us();
	g->st_copy += st1 - st0;

	bias = calloc(n, sizeof(*bias));
	wsum = calloc(n, sizeof(*wsum));
	if (!bias || !wsum)
		goto out;
	/* the weight sums this slice's K range accounts for, not the tensor's.
	 * int4 has no input zero point, so there is nothing for them to
	 * correct and they stay at zero. */
	if (!w4_for(g, t))
		slice_wsum(t, n0, n, k0, k, wsum);

	/*
	 * Zero bias and no lift, so the accumulator arrives unmodified. The
	 * lift clears a fused ReLU in the REQUANT domain and acc_out bypasses
	 * that domain, so adding it here would only corrupt the sum.
	 */
	setenv("CHARSIU_NO_LIFT", "1", 1);
	charsiu_bo_prep(g->dev[di], &s->coef, 1000000000);
	charsiu_build_coefs(&s->job, bias, wsum, s->coef.map);
	charsiu_bo_fini(g->dev[di], &s->coef);
	unsetenv("CHARSIU_NO_LIFT");
	pk_put(t, n0, n, k0, k, s->job.mm.wdtype,
	       g->wpack, charsiu_weight_bytes(&s->job.mm),
	       s->coef.map, charsiu_coef_bytes(&s->job.mm));
	st0 = now_us();
	g->st_coef += st0 - st1;

regs:
	charsiu_bo_prep(g->dev[di], &s->regcmd, 1000000000);
	s->nreg = (unsigned)charsiu_emit_job(&s->job, s->regcmd.map, 4096 / 8);
	charsiu_bo_fini(g->dev[di], &s->regcmd);
	g->st_reg += now_us() - st0;
	if (!s->nreg) {
		whine(g, "the register stream came back empty", k, n);
		goto out;
	}

	g->n_slot++;
	rc = 0;
out:
	free(bias);
	free(wsum);
	return rc;
}

int charsiu_npu_add(struct charsiu_npu *g, const struct npu_tensor *t)
{
	double t_add = now_us();
	struct npu_entry *e;
	unsigned e_n_npu, nw;

	/* start the clock on the FIRST tensor, not the first heartbeat, or
	 * the first sixteen are free and round 353's log said "0 ms". */
	if (g->t_first == 0.0)
		g->t_first = t_add;
	/*
	 * AWQ: THE FACTOR RIDES ON THE ACTIVATION, and only the
	 * single-tensor matvec applies it. Paths that cannot, refuse.
	 *
	 * npuquant folds the AWQ factor into the WEIGHTS and leaves t->kscale
	 * for the caller to apply to the ACTIVATION -- its own note says "on
	 * the board this is one multiply a k before the pack". That multiply
	 * does not exist here: `kscale` appears twelve times in npuquant.c and
	 * zero times in this file. So the weights are scaled and the input is
	 * not, and the answer is not approximate, it is wrong.
	 *
	 * Round 433, qwen3, 200 tokens of perplexity on the card:
	 *
	 *   CHARSIU_NPU_AWQ off                     75.17
	 *   CHARSIU_NPU_AWQ=0.5, column means      10755.75
	 *   CHARSIU_NPU_AWQ=0.5, real |x| stats  65233808
	 *
	 * The better the statistic, the worse the output -- which is the
	 * signature of an unapplied factor, since a truer |x| gives a more
	 * extreme factor and nothing undoes it.
	 *
	 * It has been reachable and default-off since it was written, so
	 * nothing shipped wrong; but "written, legal, default off" describes
	 * three things and only the last was ever certain.
	 */
	/*
	 * t->name IS A FIXED ARRAY INSIDE npu_tensor, not a stack buffer, so
	 * it is still readable from a signal handler after this frame is gone.
	 */
	charsiu_note(t->name, (unsigned long)t->n, (unsigned long)t->k);
	unsigned ns, ks, first = g->n_slot, si = 0;
	unsigned nslot[2];         /* what the deal gives each device */

	if (g->dead) {
		whine(g, "the hardware path is already retired", (unsigned)t->k,
		      (unsigned)t->n);
		return -1;
	}
	if (g->n_ent == g->ent_cap) {
		whine(g, "no tensor slots left", (unsigned)t->k, (unsigned)t->n);
		return -1;
	}
	if (t->n > g->max_n) {
		whine(g, "wider than the device was opened for", (unsigned)t->k,
		      (unsigned)t->n);
		return -1;
	}
	/*
	 * EIGHT BIT WEIGHTS ON A FOUR BIT DEVICE, WHICH IS NEW.
	 *
	 * The note over slice_wsum has the other direction and says it is
	 * handled: an int8 DEVICE reading int4 codes out of a packed q, which
	 * every batching caller creates. CHARSIU_NPU_INT8_LAYERS creates the
	 * direction nobody has: a tensor whose q is one byte a code staged onto
	 * a device opened for four, where the register program and the
	 * activation pack are both g->w4's.
	 *
	 * Nothing here can be reached from a host without an NPU, so this is
	 * refused rather than guessed at. Refusing puts those tensors on the
	 * CPU -- slow, and right. Dispatching a mixed model is a board round.
	 */
	/*
	 * AND IT WAS TRIED, ON HARDWARE, AND IT COMPUTES WRONGLY.
	 *
	 * 2026-09-11: fae4f88 made w4_for() answer t->packed behind
	 * CHARSIU_NPU_MIXED_WIDTH and lifted this refusal. The switch worked --
	 * the refusal stopped, the diag line fired, the tensors staged -- and
	 * the answer was garbage. board_text_all.sh, every model's BATCHED
	 * prompt against its own TOKEN LOOP, both arms carrying mixed width:
	 *
	 *   without mixing   9 models compared, 0 differing
	 *   with mixing      9 models compared, 9 differing
	 *
	 *   <s> 1 2 3 ... 31 32!!!!!!!!
	 *   <|begin_of_text|>1 2 3 ... 31 32oooooooo
	 *
	 * The prompt echoes correctly and then it emits filler, on all nine.
	 * So the threading in d8cbb73 is right and something the width also
	 * selects is not: the scales, the zero-point correction, the
	 * accumulator index, or the activation the group shares. It is reverted
	 * rather than left switched off, because a path known to be wrong is
	 * worse in the tree than one that refuses.
	 *
	 * THREE TEXT COMPARISONS BEFORE THAT ONE COULD NOT RULE ON IT, and
	 * all three failed the same way: they put a float path against an
	 * integer one. NPU-mixed against the CPU reference differs even with
	 * nothing mixed. int8-on-CPU against int8-on-hardware is the same
	 * confound wearing another hat. Only NPU against NPU decides, which is
	 * why board_text_all.sh compares the batched prompt to the token loop
	 * and not to anything on the host.
	 */
	if (g->w4 && !t->packed) {
		/*
		 * THE SECOND DEVICE TAKES THEM INSTEAD, when there is one --
		 * see `alt` in struct charsiu_npu. Only a tensor whose CPU
		 * arithmetic exact8 reproduces: one scale a row (npuquant
		 * writes that for every eight bit tensor) and no AWQ factor,
		 * which the CPU quantises its activation through.
		 */
		if (g->alt && !t->kscale &&
		    (!t->kgroup || t->kgroup >= t->k)) {
			int aid = charsiu_npu_add(g->alt, t);

			return aid < 0 ? -1 : aid + NPU_ALT_ID;
		}
		whine(g, "eight bit weights on a device opened for four",
		      (unsigned)t->k, (unsigned)t->n);
		return -1;
	}
	/*
	 * THE TWO SIDES MUST AGREE ABOUT GROUPING, and when they did not the
	 * answer was wrong rather than absent. The quantiser rounded a partial
	 * last group up and wrote scales as scale[row * ngrp + group];
	 * tensor_grouped() below refuses a remainder, so the consumer read the
	 * same array as scale[row] and every row took some other row's scale.
	 * Qwen2.5-1.5B (k 1536 and 8960 against a 1024 slice) decoded fluent
	 * nonsense on the board while the same file was correct on the CPU.
	 *
	 * The quantiser no longer emits that state. This is here so that if it
	 * ever does again, the tensor falls back to the CPU and says why,
	 * instead of returning numbers nobody can tell are wrong.
	 */
	/*
	 * AND THE TEST IS tensor_grouped ITSELF, NOT ONE OF ITS CLAUSES.
	 *
	 * This asked only about a partial group, which is one of the four
	 * things tensor_grouped() wants. It also wants g->w4 and it wants the
	 * group to BE the K slice, and each of those is a way for the two
	 * sides to disagree with no remainder in sight. The int8 one cost a
	 * board round: k 2048, group 1024, no remainder, w4 off -- so the
	 * guard passed, tensor_grouped said no, and the consumer read a
	 * [row][2] array as one scale a row. ppl 272369.
	 *
	 * Ask the consumer's own predicate. If the quantiser grouped the
	 * tensor and the consumer will not honour that grouping, the tensor
	 * goes to the CPU and says so, whatever the reason turns out to be.
	 */
	if (t->kgroup && t->kgroup < t->k && !tensor_grouped(g, t)) {
		whine(g, "a weight group the consumer cannot honour would be read as one scale a row",
		      (unsigned)t->k, (unsigned)t->n);
		return -1;
	}

	/*
	 * DECIDE THE SPLIT FIRST, because everything below is geometry over the
	 * hardware's share.
	 *
	 * Rounded DOWN to sixteen: sixteen output channels is the feature atom
	 * the int4 weight layout blocks by, and giving the hardware a ragged
	 * count to save the CPU a handful of rows is a bad trade. A tensor too
	 * narrow to split keeps all of it.
	 */
	e_n_npu = (unsigned)t->n;
	/*
	 * ONLY WHERE THE SUM ALREADY LANDS IN THE CALLER'S BUFFER. The split
	 * writes the CPU's rows into y before the fence, and the read back then
	 * fills the rest; that only works on the path where the hardware's rows
	 * go straight into y and the conversion at the end is skipped, which is
	 * grouped int4 with the vector paths on.
	 */
	/*
	 * THE OUTPUT HEAD HAS ITS OWN FRACTION, CHARSIU_NPU_CPU_FRAC_HEAD, for
	 * a tensor wider than CPU_HEAD_N (the RK3588's split, r462: the head at
	 * 0.2 added nothing there). Unset, it is CPU_FRAC, which is what this
	 * did before it existed.
	 */
	double frac = t->n > CPU_HEAD_N ? g->cpu_frac_head : g->cpu_frac;

	if (frac > 0.0 && w4_for(g, t) && !g->plain && tensor_grouped(g, t) &&
	    t->n >= 64) {
		unsigned keep = (unsigned)((double)t->n * (1.0 - frac));

		keep &= ~15u;
		if (keep < 16)
			keep = 16;
		if (keep < (unsigned)t->n)
			e_n_npu = keep;
	}

	ks = (unsigned)((t->k + eff_kmax(g, t) - 1) / eff_kmax(g, t));
	/* the last slice absorbs the remainder rather than being it */
	if (g->kfit) {
		g->kfit_seen++;
		if (ks > 1 && (t->k % g->kmax) && !tensor_grouped(g, t)) {
			ks--;
			g->kfit_hits++;
		}
	}
	nw = split_nw(g, t, e_n_npu, ks);
	ns = (e_n_npu + nw - 1) / nw;
	if (ns * ks > g->max_slices)       /* no room to split: whole again */
		ns = 1 + (e_n_npu - 1) / (nw = g->nmax);
	if (ns * ks > g->max_slices || first + ns * ks > g->slot_cap) {
		whine(g, "no slice slots left", (unsigned)t->k, (unsigned)t->n);
		return -1;
	}
	/* the backstop for the sizing at open: g->in holds in_ks slices.
	 * Asked only of a group narrower than KMAX, the case it was missing;
	 * nothing a default run stages can reach it. */
	if (ks > g->in_ks && tensor_grouped(g, t) && t->kgroup < g->kmax) {
		whine(g, "more K slices than the input buffer was opened for",
		      (unsigned)t->k, (unsigned)t->n);
		return -1;
	}

	/*
	 * A CHANGE OF K IS A CALL BOUNDARY, and it is the only one staging
	 * can see. charsiu_npu_matvec_group refuses a group whose entries do
	 * not share one K, so nothing that follows a K change can be in the
	 * same call as anything before it, and the running deal starts level.
	 * See the long note on g->deal_load for why carrying the residue across
	 * that line measures WORSE than not balancing at all.
	 */
	if (g->deal_k != t->k) {
		g->deal_load[0] = g->deal_load[1] = 0.0;
		g->deal_k = t->k;
	}

	/*
	 * DEAL FIRST, THEN SIZE THE BUFFERS FOR WHAT WAS DEALT.
	 *
	 * The old assignment alternated, so each device held ceil(count / 2)
	 * slices and the buffers could be sized from the count alone. A
	 * least-loaded deal does not: gemma4's q, k and v come out 2 slices on
	 * one core and 4 on the other, which is the point of it. So the walk
	 * below is the same walk that stages, run against a COPY of the
	 * counters, purely to learn how many output regions each device is
	 * about to be handed.
	 *
	 * The two walks share slice_k, slice_n and deal_pick, so they cannot
	 * disagree about geometry or about the deal. If they ever did, the
	 * bound check in the group read back -- `(s->out_slot + 1) *
	 * out_stride > e->out[s->di].size` -- is the net: it prints the slot
	 * and the buffer size and retires the path rather than writing past it.
	 */
	{
		double probe[2] = { g->deal_load[0], g->deal_load[1] };

		nslot[0] = nslot[1] = 0;
		for (unsigned ki = 0; ki < ks; ki++) {
			unsigned kw = slice_k(g, t, t->k, ks, ki);

			for (unsigned ni = 0; ni < ns; ni++)
				nslot[deal_pick(g, probe, w4_for(g, t), ki, ni, ns, kw,
						slice_n(nw, e_n_npu, ni))]++;
		}
	}

	e = &g->ent[g->n_ent];
	memset(e, 0, sizeof(*e));
	/*
	 * ITS OWN OUTPUT BUFFER, AND THIS IS NOT TIDINESS.
	 *
	 * One shared buffer had to be sized for the WIDEST tensor, and round
	 * 318 added the 128256 wide output head, which took it from 128 KB to
	 * 2.48 MB. charsiu_bo_prep and _fini are cache maintenance over a WHOLE
	 * buffer object, and every one of the 113 matvecs a token paid it: 280
	 * MB of cache operations a token where there had been 14. That is most
	 * of why routing the head made the model 18% SLOWER.
	 */
	/*
	 * SIZED FOR THE SLICES THIS DEVICE ACTUALLY GETS, not for all of them.
	 *
	 * Allocating both buffers at the full size doubled the cache
	 * maintenance a matvec pays: charsiu_bo_prep and _fini work over a WHOLE
	 * buffer object, and round 366 measured 13.4 ms a token in the readback
	 * against 11.6 on the one device build. The output head alone is 512 KB
	 * a buffer, so this is half a megabyte of cache operations a token
	 * bought back for nothing.
	 *
	 * AND IT IS THE DEAL'S OWN COUNT NOW, not ceil(ns * ks / 2). That
	 * expression was only ever true because the slices alternated; a
	 * least-loaded deal can give one device more than half of a tensor, and
	 * a buffer sized on the old assumption would be written past. It is
	 * also SMALLER wherever the deal is uneven, which is the same cache
	 * maintenance argument running the other way.
	 */
	e->out_stride = out_fit_stride(g, e_n_npu, nw);
	for (unsigned d = 0; d < g->ndev; d++) {
		size_t slots = (size_t)nslot[d] + 1;

		if (charsiu_bo_alloc(g->dev[d],
				     slots * e->out_stride + 4096,
				     &e->out[d])) {
			whine(g, "an output buffer would not allocate",
			      (unsigned)t->k, (unsigned)t->n);
			return -1;
		}
	}

	/*
	 * THE SLICES OF ONE TENSOR SPLIT TOO, not just the members of a
	 * group. Round 364 put the second core in and got only 7%, because the
	 * o_proj, the down_proj and the 128256 wide output head all go through
	 * the single projection path -- more than 40% of the weight traffic in
	 * tensors that were never grouped with anything. Splitting the SLICES
	 * gives those two cores as well.
	 *
	 * AND ACROSS TENSORS AS WELL AS WITHIN ONE, which is what g->deal_load
	 * carries and what an index that restarted per tensor could not do.
	 */
	{
	unsigned sid[2] = { 0, 0 };

	for (unsigned ki = 0; ki < ks; ki++) {
		unsigned k0 = slice_k0(g, t, t->k, ks, ki);
		unsigned k = slice_k(g, t, t->k, ks, ki);

		for (unsigned ni = 0; ni < ns; ni++, si++) {
			unsigned n0 = ni * nw;
			unsigned n = slice_n(nw, e_n_npu, ni);
			unsigned d = deal_pick(g, g->deal_load, w4_for(g, t),
					       ki, ni, ns,
					       k, n);

			if (add_slice(g, d, t, n0, n, k0, k, ki, sid[d]++,
				      (uint32_t)e->out[d].dma_address,
				      e->out_stride) < 0) {
				g->n_slot = first;
				return -1;
			}
			g->slices++;
		}
	}
	}

	e->t = t;
	e->first = first;
	e->count = ns * ks;
	e->n_slices = ns;
	e->nw = nw;
	e->k_slices = ks;
	e->n_npu = e_n_npu;
	/*
	 * WHAT EACH CORE ENDED UP WITH, counted where the assignment is made.
	 *
	 * THIS IS WHAT THE DEAL IS SCORED ON, so it is worth saying what it
	 * can and cannot fix. TinyLLAMA's down_proj cuts k = 5632 into five
	 * 1024 slices and one of 512, and no deal divides that evenly: the best
	 * two-colouring is 3.146 MB against 2.621, which is what the index deal
	 * already gave. What the least-loaded deal fixes is the case the index
	 * one could not see at all -- a call carrying several tensors, and a
	 * tensor whose slices are of different widths.
	 */
	for (unsigned i = 0; i < e->count; i++) {
		const struct npu_slot *sl = &g->slot[e->first + i];
		unsigned d = sl->di < 2 ? sl->di : 0;

		e->nt_dev[d]++;
		e->mb_dev[d] += (double)sl->job.mm.k * (double)sl->job.mm.n
			      / (w4_for(g, t) ? 2.0 : 1.0) / 1e6;
	}
	/*
	 * THE CPU'S ROWS, PACKED TWO WEIGHTS TO A BYTE.
	 *
	 * Reading the CPU's share at one byte a code would cost twice the bytes
	 * the hardware pays for the same weights, and bandwidth is the entire
	 * point of the split, so those rows get their own packed copy: low
	 * nibble first, row major, nothing scrambled. It is f * n * k / 2 bytes,
	 * 136 MB of this model at a quarter of the rows.
	 *
	 * ON THE int4 PATH IT IS A COPY NOW, because t->q is held in exactly
	 * this layout -- see cq_fill, which is where the packing went so that a
	 * host with no NPU can still drive it.
	 */
	if (e_n_npu < (unsigned)t->n) {
		unsigned nc = (unsigned)t->n - e_n_npu;
		size_t per = ((size_t)t->k + 1) / 2;

		e->cq = malloc((size_t)nc * per);
		if (!e->cq) {
			whine(g, "the CPU's share would not allocate",
			      (unsigned)t->k, (unsigned)t->n);
			e->n_npu = (unsigned)t->n;   /* fall back to all NPU */
		} else {
			cq_fill(t, e_n_npu, e->cq);
		}
	}
	/*
	 * BYTES, NOT ELEMENTS. This counted n*k for both precisions, so every
	 * "GB/s of weights" this project has printed for int4 was DOUBLE the
	 * real figure -- 13.4 GB/s in round 356's log is 6.7. int8 was right by
	 * accident, one byte an element. The honest comparison is int4 at 6.7
	 * GB/s against int8's 9.46, which is what it looked like from the
	 * outside and what the shape sweep said.
	 */
	e->weight_mb = (double)e_n_npu * (double)t->k
		     / (w4_for(g, t) ? 2.0 : 1.0) / 1e6;
	/*
	 * A HEARTBEAT WHILE THE WEIGHTS ARE STAGED. Round 352's int4 arm printed
	 * nothing for minutes and there was no way to tell a slow load from a
	 * wedge: charsiu_run's own output does not appear until the generation
	 * is done. Four lines for a 113 tensor model is not noise.
	 */
	/*
	 * THE HEARTBEAT SPLITS THE TIME NOW. Round 353 showed int4 staging at
	 * 102 s against int8's 16 s -- SIX times, not the three hundred I first
	 * read, because int8's own staging is 16 s and its "load 345 ms" line is
	 * only the gguf mmap. Packing into ordinary memory and copying did NOT
	 * move it, so the strided write to the buffer object was not the cause
	 * and I have no second guess. This measures instead: g->add_us is time
	 * inside charsiu_npu_add, and whatever is left of the wall clock between
	 * heartbeats belongs to npu_tensor_build, which is the quantiser.
	 */
	/* the deal is final here: add_slice is the only writer of s->di */
	for (unsigned ni = 0; ni < e->n_slices; ni++)
		for (unsigned ki = 0; ki < e->k_slices; ki++) {
			const struct npu_slot *s =
				&g->slot[e->first + ki * e->n_slices + ni];

			if (s->di > e->gdev_last)
				e->gdev_last = s->di;
			if (ki && s->di < g->slot[e->first + (ki - 1)
						   * e->n_slices + ni].di)
				e->gmix = 1;
		}
	g->add_us += now_us() - t_add;
	if ((g->n_ent % 16) == 15) {
		fprintf(stderr,
			"charsiu NPU: %u tensors staged, %.0f ms of which "
			"%.0f ms adding and %.0f ms quantising\n",
			g->n_ent + 1, (now_us() - g->t_first) / 1000.0,
			g->add_us / 1000.0,
			((now_us() - g->t_first) - g->add_us) / 1000.0);
	}
	return (int)g->n_ent++;
}

/*
 * ONE CALL'S GEOMETRY AND ONE CALL'S WALL CLOCK, INTO THE FIT.
 *
 * The three terms the report solves for -- a cost per call, a cost per chained
 * task and a cost per megabyte -- are not separable from any single run of the
 * decode loop, because a real model only ever presents five or six shapes and
 * each of them varies all three at once. They ARE separable across those five,
 * which is what least squares is for, so every call drops its (tasks, MB, us)
 * into the normal equations and the report solves them at the end.
 *
 * THE MAX, NOT THE SUM. The devices are submitted before either is waited
 * on, so a call ends when the SLOWER core finishes; charging it the total would
 * fit a line to a quantity the clock never measured.
 *
 * AND THE MEGABYTES ARE THE HARDWARE'S OWN. mb_dev is summed from the slices'
 * mm.k * mm.n at the device's own weight width, so the CPU's rows under
 * CHARSIU_NPU_CPU_FRAC are already out of it and int4 is already halved -- the
 * mistake that made every int4 GB/s in this project double the real figure for
 * three rounds.
 */
/*
 * ---- CHARSIU_NPU_CALLPROF: WHERE ONE DECODE CALL'S TIME GOES, BY SITE ----
 *
 * The fit on `calls` reads 131 us a call before a byte moves and its own
 * report calls the fit flaky, and every other figure for a call's overhead
 * in this tree is a residual. This measures it instead: for each decode call
 * it stamps the pack, each device's submit, and the moment each device's job
 * is SEEN complete -- by polling both devices in turn rather than waiting on
 * one and then asking the other, which would only bound the second -- then
 * the read back. Keyed by the first tensor's name with the layer stripped, so
 * q/k/v, o, gate/up, down and the head each get a line.
 *
 * DIAGNOSTIC ONLY. The poll replaces the waiter's spin for the duration of
 * the call; the bytes and the arithmetic are untouched (the same prep runs
 * afterwards and returns at once), so the text cannot move, but the timing of
 * the arm that turns it on is not the shipping timing. Off by default.
 */
#define CP_SITES 12
static struct cp_site {
	char name[40];
	unsigned long calls;
	double pack, sub[2], done[2], tail, total, gap, mb[2], spread, prep;
	unsigned long tasks[2], sent[2];
} cp_tab[CP_SITES];
static int cp_flag = -1;
static double cp_last_end, cp_tprep;

static int callprof(void)
{
	if (cp_flag < 0)
		cp_flag = (int)env_u("CHARSIU_NPU_CALLPROF", 0);
	return cp_flag;
}

static struct cp_site *cp_site(const char *tname)
{
	char nm[40];
	const char *p = tname;
	size_t l;
	unsigned i;

	if (!strncmp(p, "blk.", 4)) {
		p += 4;
		while (*p >= '0' && *p <= '9')
			p++;
		if (*p == '.')
			p++;
	}
	snprintf(nm, sizeof(nm), "%s", p);
	l = strlen(nm);
	if (l > 7 && !strcmp(nm + l - 7, ".weight"))
		nm[l - 7] = 0;
	for (i = 0; i < CP_SITES; i++) {
		if (!cp_tab[i].name[0]) {
			snprintf(cp_tab[i].name, sizeof(cp_tab[i].name), "%s", nm);
			return &cp_tab[i];
		}
		if (!strcmp(cp_tab[i].name, nm))
			return &cp_tab[i];
	}
	return NULL;
}

/* poll each sent device's first output until all have finished; done[d] is
 * the moment device d was seen complete */
static void cp_wait(struct charsiu_npu *g, unsigned sent,
		    struct charsiu_bo *const *bo, double *done)
{
	unsigned pend = sent;
	double t0 = now_us();

	while (pend) {
		for (unsigned d = 0; d < g->ndev; d++) {
			if (!(pend & (1u << d)))
				continue;
			int rc = charsiu_bo_poll(g->dev[d], bo[d]);

			if (!rc || (rc != -EBUSY && rc != -EINTR)) {
				done[d] = now_us();
				pend &= ~(1u << d);
			}
		}
		if (pend && now_us() - t0 > 2e6)
			break;     /* the ordinary prep below takes over */
	}
}

/*
 * CHARSIU_NPU_CALLPROF=2 ALSO ASKS THE MEMORY. Every output word of the call
 * is set to a NaN the hardware never writes and cleaned out to DRAM before the
 * submit; the wait then polls both the fence AND the words (clean+invalidate
 * from EL0, then read), and records when each device's words stopped being
 * the sentinel and when its fence was seen. The difference is what the
 * completion path -- interrupt, irq thread, IOMMU detach, fence signal, our
 * poll -- costs after the data is already there. Small tensors only (the head
 * would be 600 kB a poll).
 */
#define CP_SENT 0x7fbadbadu
#define CP_NREG 32
static struct { uint32_t *p; unsigned n, d; } cp_reg[CP_NREG];
static unsigned cp_nreg;
static double cp_memlead[2], cp_memlead_n[2], cp_memlate;

static void cp_fill(struct charsiu_npu *g, const int *ids, unsigned n)
{
	cp_nreg = 0;
	for (unsigned i = 0; i < n; i++) {
		struct npu_entry *e = &g->ent[ids[i]];
		unsigned used = 0;

		if (e->t->n > 16384)
			continue;
		for (unsigned j = 0; j < e->count && cp_nreg < CP_NREG; j++) {
			const struct npu_slot *sl = &g->slot[e->first + j];
			uint32_t *w = (uint32_t *)((uint8_t *)e->out[sl->di].map
				      + sl->out_slot * e->out_stride);

			for (unsigned q = 0; q < sl->job.mm.n; q++)
				w[q] = CP_SENT;
			cp_reg[cp_nreg].p = w;
			cp_reg[cp_nreg].n = sl->job.mm.n;
			cp_reg[cp_nreg].d = sl->di;
			cp_nreg++;
			used |= 1u << sl->di;
		}
		for (unsigned d = 0; d < g->ndev; d++)
			if (used & (1u << d))
				charsiu_bo_fini(g->dev[d], &e->out[d]);
	}
}

static int cp_mem_done(unsigned d)
{
	int any = 0;

	for (unsigned r = 0; r < cp_nreg; r++) {
		const uint32_t *w = cp_reg[r].p;

		if (cp_reg[r].d != d)
			continue;
		any = 1;
#if defined(__aarch64__)
		for (unsigned q = 0; q < cp_reg[r].n; q += 16)
			__asm__ volatile("dc civac, %0" :: "r"(w + q) : "memory");
		__asm__ volatile("dsb ish" ::: "memory");
#endif
		for (unsigned q = 0; q < cp_reg[r].n; q++)
			if (__atomic_load_n(&w[q], __ATOMIC_RELAXED) == CP_SENT)
				return 0;
	}
	return any;
}

static void cp_wait2(struct charsiu_npu *g, unsigned sent,
		     struct charsiu_bo *const *bo, double *done)
{
	unsigned pend = sent, mpend = sent;
	double tm[2] = { 0, 0 }, t0 = now_us();

	while (pend) {
		for (unsigned d = 0; d < g->ndev; d++) {
			if ((mpend & (1u << d)) && cp_mem_done(d)) {
				tm[d] = now_us();
				mpend &= ~(1u << d);
			}
			if (!(pend & (1u << d)))
				continue;
			int rc = charsiu_bo_poll(g->dev[d], bo[d]);

			if (!rc || (rc != -EBUSY && rc != -EINTR)) {
				done[d] = now_us();
				pend &= ~(1u << d);
			}
		}
		if (pend && now_us() - t0 > 2e6)
			break;
	}
	for (unsigned d = 0; d < g->ndev; d++) {
		if (!(sent & (1u << d)) || !cp_nreg)
			continue;
		if (mpend & (1u << d)) {
			/* the fence came first, check the words once more */
			if (!cp_mem_done(d))
				cp_memlate++;
			continue;
		}
		cp_memlead[d] += done[d] - tm[d];
		cp_memlead_n[d]++;
	}
}

static void cp_record(const char *tname, double tcall, double tpacked,
		      const double *sub0, const double *sub1,
		      const double *done, unsigned sent,
		      const unsigned *tasks, const double *mb, double tend)
{
	struct cp_site *c = cp_site(tname);
	double last = 0.0, first = 1e300;

	if (!c)
		return;
	c->calls++;
	c->pack += tpacked - tcall;
	for (unsigned d = 0; d < 2; d++) {
		if (!(sent & (1u << d)))
			continue;
		c->sent[d]++;
		c->sub[d] += sub1[d] - sub0[d];
		c->done[d] += done[d] - sub1[d];
		c->tasks[d] += tasks[d];
		c->mb[d] += mb[d];
		if (done[d] > last)
			last = done[d];
		if (done[d] < first)
			first = done[d];
	}
	if (last > 0.0) {
		c->tail += tend - last;
		if (cp_tprep > last)
			c->prep += cp_tprep - last;
		c->spread += last - first;
	}
	c->total += tend - tcall;
	if (cp_last_end > 0.0 && tcall - cp_last_end < 50000.0)
		c->gap += tcall - cp_last_end;
	cp_last_end = tend;
}

static void cp_report(void)
{
	if (callprof() <= 0)
		return;
	fprintf(stderr, "charsiu callprof (us a call; done = submit returned"
		" -> job seen complete, per device; tail = last done -> return;"
		" gap = CPU time since the previous call ended)\n");
	fprintf(stderr, "  %-18s %6s %6s %6s %6s %7s %7s %6s %6s %6s %6s %5s"
		" %5s %6s\n", "site", "calls", "gap", "pack", "sub0", "done0",
		"done1", "sub1", "spread", "tail", "total", "tsk0", "tsk1",
		"MB0/1 prep");
	if (callprof() == 2)
		fprintf(stderr, "  the words were all written %.1f us (core 0, %.0f"
			" calls) / %.1f us (core 1, %.0f) before the fence was seen;"
			" %.0f calls had words missing AFTER the fence\n",
			cp_memlead_n[0] ? cp_memlead[0] / cp_memlead_n[0] : 0.0,
			cp_memlead_n[0],
			cp_memlead_n[1] ? cp_memlead[1] / cp_memlead_n[1] : 0.0,
			cp_memlead_n[1], cp_memlate);
	for (unsigned i = 0; i < CP_SITES && cp_tab[i].name[0]; i++) {
		const struct cp_site *c = &cp_tab[i];
		double n = (double)c->calls;
		double n0 = c->sent[0] ? (double)c->sent[0] : 1.0;
		double n1 = c->sent[1] ? (double)c->sent[1] : 1.0;

		fprintf(stderr, "  %-18s %6lu %6.1f %6.1f %6.1f %7.1f %7.1f %6.1f"
			" %6.1f %6.1f %6.1f %5.2f %5.2f %.2f/%.2f %.1f\n", c->name,
			c->calls, c->gap / n, c->pack / n, c->sub[0] / n0,
			c->done[0] / n0, c->done[1] / n1, c->sub[1] / n1,
			c->spread / n, c->tail / n, c->total / n,
			c->tasks[0] / n0, c->tasks[1] / n1, c->mb[0] / n0,
			c->mb[1] / n1, c->prep / n);
	}
}

static void account_call(struct charsiu_npu *g, const int *ids, unsigned n,
			 double us)
{
	double mb[2] = { 0.0, 0.0 }, hm;
	double nt[2] = { 0.0, 0.0 }, ht;
	unsigned i;

	for (i = 0; i < n; i++) {
		const struct npu_entry *e = &g->ent[ids[i]];

		mb[0] += e->mb_dev[0];
		mb[1] += e->mb_dev[1];
		nt[0] += e->nt_dev[0];
		nt[1] += e->nt_dev[1];
	}
	hm = mb[0] > mb[1] ? mb[0] : mb[1];
	ht = nt[0] > nt[1] ? nt[0] : nt[1];

	g->calls++;
	g->tasks_hi += (unsigned long)ht;
	g->mb_hi += hm;
	g->mb_all += mb[0] + mb[1];

	/* the domain ceiling; see the note over g->core0_flips */
	if (g->ndev > 1) {
		int d0 = mb[0] > 0.0, d1 = mb[1] > 0.0;

		if (d0 && d1)
			g->dev_both++;
		else if (d0)
			g->dev_only0++;
		else if (d1)
			g->dev_only1++;
		if (d0 || d1) {
			int dom = d0 ? 0 : 1;

			if (g->core0_dom >= 0 && g->core0_dom != dom)
				g->core0_flips++;
			g->core0_dom = dom;
		}
	}

	g->f_n  += 1.0;
	g->f_t  += ht;
	g->f_m  += hm;
	g->f_tt += ht * ht;
	g->f_tm += ht * hm;
	g->f_mm += hm * hm;
	g->f_y  += us;
	g->f_ty += ht * us;
	g->f_my += hm * us;
	g->f_yy += us * us;
}

/*
 * ---- CHARSIU_NPU_EARLY_DONE: SEE THE ANSWER, NOT THE FENCE ----
 *
 * CHARSIU_NPU_CALLPROF=2 measured it: every output word of a decode call is
 * in DRAM 25.6 us (core 0) and 26.9 us (core 1) before the fence is seen,
 * over 14336 calls, and never once after. That is the completion path -- the
 * interrupt on CPU0, the irq thread, the IOMMU detach, dma_fence_signal, and
 * the poll that notices -- and it sits between the hardware finishing and the
 * CPU starting on every one of the 112 calls of a Qwen3-0.6B token.
 *
 * So the waiter watches the words. An armed entry's output slots hold a NaN
 * the hardware never writes (ED_SENT), cleaned out to DRAM; the wait cleans
 * and invalidates those lines from EL0 and reads them, and a device is done
 * when none of its words is the sentinel any more -- or when its fence is
 * seen, whichever is first, so a real output that happened to equal the
 * sentinel costs the old latency and nothing else. The prep_bo that would
 * have waited for the fence is skipped for a device finished this way: its
 * only other job is the invalidate, and the poll has just done that line by
 * line. The kernel's completion still runs, beside the CPU's next work; the
 * next job on that core queues behind its fence in the scheduler as before.
 *
 * WHAT MAKES IT EXACT is that a decode task writes each output word once,
 * with its final value -- the accumulation is inside the core -- so a word
 * that is not the sentinel is the answer. The bytes the gather reads are the
 * bytes prep_bo would have handed it, and the logits hash is the proof.
 *
 * RE-ARMING IS OFF THE CRITICAL PATH. After a call has read its outputs it
 * queues the entry; later waits write the sentinel back and clean it, a few
 * slots at a time, while they wait on their own hardware. An entry not yet
 * re-armed takes the ordinary prep path, so correctness never depends on
 * when the re-arm happens.
 *
 * Tensors up to CHARSIU_NPU_EARLY_DONE_MAXN rows (16384) are polled whole;
 * a wider one -- the output head -- slice by slice (CHARSIU_NPU_EARLY_BIG,
 * see ed_big).
 *
 * ON BY DEFAULT; CHARSIU_NPU_EARLY_DONE=0 is the control. CM5, Qwen3-0.6B,
 * 124 token prompt, 64 tokens, spec 0, stage clock, same boot: 41.6-42.1 ms a
 * token -> 38.0-38.2, every projection row shorter (q k v 7.3 -> 6.6, o 5.3 ->
 * 4.4, gate+up 9.0 -> 7.7, down 6.5 -> 5.8 ms a token), text identical, and
 * the logits fnv64 of Qwen3-0.6B, Llama-3.2-1B and Qwen3-1.7B over long.txt
 * -n 400 unchanged in the token loop (the only one of the three ppl modes
 * that reaches this path; --batch and --verify were run too).
 */
#define ED_SENT 0x7fbadbadu
#define ED_QMAX 16
static struct {
	struct charsiu_npu *g;
	int id;
	unsigned next, used;      /* slots armed so far, and their devices */
} ed_q[ED_QMAX];
static unsigned ed_nq;
static unsigned long ed_early[2], ed_fence[2], ed_plain;

/*
 * ---- THE ACTIVATION'S WAY IN, FOR A DECODE CALL ----
 *
 * CHARSIU_NPU_PACK_NEEDED (default on, =0 the control): pack into each
 * device's input object only the K
 * slices that device's tasks read, and skip a device with none. Every device
 * used to get every K slice, so o proj (two K slices, one a core) and down
 * (three, two and one) packed twice what their cores read. The bytes a task
 * reads are packed exactly as before, at the same offsets.
 *
 * CHARSIU_NPU_USER_CLEAN (default on, =0 the control): make those bytes
 * visible to the device with DC
 * CVAC over exactly the packed slices instead of DRM_ROCKET_FINI_BO, which is
 * an ioctl that cleans the WHOLE object (it takes a handle and no range).
 * The kernel's fini is dma_sync_sgtable_for_device, which on arm64 is the
 * same clean to the point of coherency followed by a dsb; EL0 may issue DC
 * CVAC (SCTLR_EL1.UCI), so this is the same maintenance on fewer lines with
 * no syscall.
 *
 * Together with CHARSIU_NPU_LEAN_HANDLES, on top of early done: 38.1 -> 37.7
 * ms a token (o proj 4.37 -> 4.15, down 5.85 -> 5.71), both rounds, text
 * identical.
 */
static int pack_needed_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_PACK_NEEDED", 1);
	return v;
}

static int user_clean_on(void)
{
	static int v = -1;

	if (v < 0) {
#if defined(__aarch64__)
		v = charsiu_env_flag("CHARSIU_NPU_USER_CLEAN", 1);
#else
		v = 0;
#endif
	}
	return v;
}

/*
 * CHARSIU_NPU_LEAN_HANDLES (default on, =0 the control): a decode submit
 * lists the input and output objects only. The weight and coefficient objects of every slice were in
 * the in list too, two a task, and the kernel looks each one up, locks its
 * reservation, reserves a fence slot and walks its fences for an implicit
 * dependency -- for objects nothing ever writes after staging and that this
 * process holds for its whole life. The register stream objects have never
 * been listed, which is the precedent: rocket maps an object into the fd's
 * IOMMU domain when it is created, not when a job names it. The weights are
 * held by this process until charsiu_npu_close, which waits on every fence
 * before freeing anything.
 */
static int submit_order_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_SUBMIT_ORDER", 1);
	return v;
}

static int lean_handles_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_LEAN_HANDLES", 1);
	return v;
}

/* the K slices of entry e that device d's tasks read, as a mask; all ones
 * when there are more K slices than bits */
static uint64_t kmask_for(const struct charsiu_npu *g,
			  const struct npu_entry *e, unsigned d)
{
	uint64_t m = 0;

	if (e->k_slices > 64 || !e->n_slices)
		return ~0ull;
	for (unsigned j = 0; j < e->count; j++)
		if (g->slot[e->first + j].di == d)
			m |= 1ull << (j / e->n_slices);
	return m;
}

/*
 * CLEAN [p, p + n) TO THE POINT OF COHERENCY, whole lines, without the
 * barrier: the caller issues one dc_done for everything it cleaned. A host
 * test that models the device's own view of memory defines both.
 */
#if !defined(CHARSIU_DC_HOOK) && defined(__aarch64__)
static void dc_clean(const void *p, size_t n)
{
	const char *q = (const char *)((uintptr_t)p & ~(uintptr_t)63);
	const char *end = (const char *)p + n;

	for (; q < end; q += 64)
		__asm__ volatile("dc cvac, %0" :: "r"(q) : "memory");
}

static void dc_done(void)
{
	__asm__ volatile("dsb sy" ::: "memory");
}
#endif

/* hand device d the K slices in mask m of its input object */
static void in_flush(struct charsiu_npu *g, unsigned d, uint64_t m,
		     unsigned k_slices)
{
#if defined(__aarch64__)
	if (m == ~0ull && k_slices < 64)
		m = (1ull << k_slices) - 1;
	if (user_clean_on() && m != ~0ull) {
		const char *base = (const char *)g->in[d].map;

		for (unsigned ki = 0; ki < k_slices; ki++) {
			if (m & (1ull << ki))
				dc_clean(base + (size_t)ki * g->in_stride,
					 g->in_stride);
		}
		dc_done();
		g->in_user_cleans++;
		return;
	}
#endif
	(void)m; (void)k_slices;
	charsiu_bo_fini(g->dev[d], &g->in[d]);
}

static int early_done_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_EARLY_DONE", 1);
	return v;
}

static unsigned early_done_maxn(void)
{
	static unsigned v;
	static int set;

	if (!set) {
		v = env_u("CHARSIU_NPU_EARLY_DONE_MAXN", 16384);
		set = 1;
	}
	return v;
}

static inline uint32_t *ed_region(const struct npu_entry *e,
				  const struct npu_slot *sl)
{
	return (uint32_t *)((uint8_t *)e->out[sl->di].map
			    + sl->out_slot * e->out_stride);
}

static inline void ed_civac(const void *p, size_t bytes)
{
#if defined(__aarch64__)
	const char *c = p;

	for (size_t o = 0; o < bytes; o += 64)
		__asm__ volatile("dc civac, %0" :: "r"(c + o) : "memory");
	__asm__ volatile("dsb ish" ::: "memory");
#else
	(void)p; (void)bytes;
#endif
}

/*
 * CHARSIU_NPU_EARLY_BIG (default on with early done, =0 the control): the
 * same for a tensor too wide to poll whole -- the output head. Its slices finish one at a time over 4.6 ms, so instead
 * of waiting for the last and then gathering 151936 rows, each slice is
 * watched on its own and gathered the moment its words are all there, in
 * the same order per output element (K slice ascending, into the same zeroed
 * accumulator, then the same conversion). At the end only the last slice is
 * left to add. Needs CHARSIU_NPU_EARLY_DONE. Qwen3-0.6B's head row 5.26 ->
 * 4.65 ms a token, both rounds.
 */
static int ed_big_ok(const struct charsiu_npu *g, const struct npu_entry *e)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_EARLY_BIG", 1);
	return v && w4_for(g, e->t) && !g->plain && !g->midrise &&
	       !g->exact8 && e->n_npu == (unsigned)e->t->n &&
	       e->count == e->k_slices * e->n_slices && e->n_slices <= 64 &&
	       e->k_slices <= 64;
}

static int ed_entry_ok(const struct charsiu_npu *g, const struct npu_entry *e)
{
#if defined(__aarch64__)
	return early_done_on() && g->ndev <= 2 && !e->cq &&
	       (e->t->n <= early_done_maxn() || ed_big_ok(g, e));
#else
	(void)g; (void)e;
	return 0;
#endif
}

/* the sentinel over one slot's words, cleaned to DRAM (no barrier) */
static size_t ed_arm_slot(struct npu_entry *e, const struct npu_slot *sl)
{
	uint32_t *w = ed_region(e, sl);
	size_t bytes = (size_t)sl->job.mm.n * 4u;

	for (unsigned q = 0; q < sl->job.mm.n; q++)
		w[q] = ED_SENT;
#if defined(__aarch64__)
	for (size_t o = 0; o < bytes; o += 64)
		__asm__ volatile("dc cvac, %0" :: "r"((char *)w + o) : "memory");
#endif
	return bytes;
}

/*
 * The queued re-arms, a few slots at a time, run while the caller waits on
 * something else. NEVER an entry of the call in flight: its device may be
 * writing those very words. ed_drop removes those first; the call queues them
 * again once it has read them. An entry is marked armed only when every slot
 * is done and the barrier has run, so a half armed entry takes the ordinary
 * path and is merely written over.
 */
static void ed_drop(struct charsiu_npu *g, const int *ids, unsigned n)
{
	unsigned w = 0;

	for (unsigned i = 0; i < ed_nq; i++) {
		int busy = 0;

		if (ed_q[i].g == g)
			for (unsigned k = 0; k < n; k++)
				if (ids[k] == ed_q[i].id)
					busy = 1;
		if (busy)
			g->ent[ed_q[i].id].armed = 0;
		else
			ed_q[w++] = ed_q[i];
	}
	ed_nq = w;
}

/* forget every queued re-arm of g, which is going away */
static void ed_drop_all(const struct charsiu_npu *g)
{
	unsigned w = 0;

	for (unsigned i = 0; i < ed_nq; i++)
		if (ed_q[i].g != g)
			ed_q[w++] = ed_q[i];
	ed_nq = w;
}

/* arm up to `budget` bytes of the queue; returns whether it is empty */
static int ed_step(size_t budget)
{
	size_t done = 0;

	while (ed_nq && done < budget) {
		struct charsiu_npu *g = ed_q[0].g;
		struct npu_entry *e = &g->ent[ed_q[0].id];

		while (ed_q[0].next < e->count && done < budget) {
			const struct npu_slot *sl =
				&g->slot[e->first + ed_q[0].next];

			done += ed_arm_slot(e, sl);
			ed_q[0].used |= 1u << sl->di;
			ed_q[0].next++;
		}
		if (ed_q[0].next < e->count)
			break;
#if defined(__aarch64__)
		__asm__ volatile("dsb ish" ::: "memory");
#endif
		e->armed = ed_q[0].used;
		memmove(&ed_q[0], &ed_q[1], (ed_nq - 1) * sizeof(ed_q[0]));
		ed_nq--;
	}
	return !ed_nq;
}

static void ed_queue(struct charsiu_npu *g, int id)
{
	if (!ed_entry_ok(g, &g->ent[id]))
		return;
	g->ent[id].armed = 0;
	for (unsigned i = 0; i < ed_nq; i++)
		if (ed_q[i].g == g && ed_q[i].id == id)
			return;
	if (ed_nq == ED_QMAX)
		return;          /* stays unarmed: the ordinary path */
	ed_q[ed_nq].g = g;
	ed_q[ed_nq].id = id;
	ed_q[ed_nq].next = 0;
	ed_q[ed_nq].used = 0;
	ed_nq++;
}

/* whether every word of the call's slots on device d is written */
static int ed_mem_done(const struct charsiu_npu *g, const int *ids,
		       unsigned n, unsigned d)
{
	/* the last line of every slot first: cheap, and the likely laggard */
	for (unsigned i = 0; i < n; i++) {
		const struct npu_entry *e = &g->ent[ids[i]];

		for (unsigned j = 0; j < e->count; j++) {
			const struct npu_slot *sl = &g->slot[e->first + j];
			const uint32_t *w;
			unsigned nw = sl->job.mm.n, q0;

			if (sl->di != d)
				continue;
			w = ed_region(e, sl);
			q0 = nw > 16 ? nw - 16 : 0;
			ed_civac(w + q0, (size_t)(nw - q0) * 4u);
			for (unsigned q = q0; q < nw; q++)
				if (__atomic_load_n(&w[q], __ATOMIC_RELAXED)
				    == ED_SENT)
					return 0;
		}
	}
	for (unsigned i = 0; i < n; i++) {
		const struct npu_entry *e = &g->ent[ids[i]];

		for (unsigned j = 0; j < e->count; j++) {
			const struct npu_slot *sl = &g->slot[e->first + j];
			const uint32_t *w;

			if (sl->di != d)
				continue;
			w = ed_region(e, sl);
			ed_civac(w, (size_t)sl->job.mm.n * 4u);
			for (unsigned q = 0; q < sl->job.mm.n; q++)
				if (__atomic_load_n(&w[q], __ATOMIC_RELAXED)
				    == ED_SENT)
					return 0;
		}
	}
	return 1;
}

/*
 * The wait for a call whose every entry is armed on every device it sent to.
 * Returns with each sent device either seen complete in memory (no prep, the
 * lines are already invalidated) or by its fence, in which case every BO of
 * the call on that device is prepped as before. Entries are disarmed either
 * way: their words are the answer now.
 */
static int ed_wait(struct charsiu_npu *g, const int *ids, unsigned n,
		   unsigned sent)
{
	unsigned pend = sent;
	double t0 = now_us();
	int drained = 0;

	ed_drop(g, ids, n);

	while (pend) {
		for (unsigned d = 0; d < g->ndev; d++) {
			const struct npu_entry *e0 = NULL;

			if (!(pend & (1u << d)))
				continue;
			if (ed_mem_done(g, ids, n, d)) {
				pend &= ~(1u << d);
				ed_early[d]++;
				continue;
			}
			for (unsigned i = 0; i < n && !e0; i++)
				if (g->ent[ids[i]].armed & (1u << d))
					e0 = &g->ent[ids[i]];
			if (e0 && !charsiu_bo_poll(g->dev[d],
					(struct charsiu_bo *)&e0->out[d])) {
				for (unsigned i = 0; i < n; i++)
					if (g->ent[ids[i]].armed & (1u << d))
						charsiu_bo_prep(g->dev[d],
							&g->ent[ids[i]].out[d],
							2000000000);
				pend &= ~(1u << d);
				ed_fence[d]++;
			}
		}
		if (pend && !drained)
			drained = ed_step(16384);
		if (pend && now_us() - t0 > 2e6) {
			/* the ordinary wait, with its own timeout */
			for (unsigned d = 0; d < g->ndev; d++)
				if (pend & (1u << d))
					for (unsigned i = 0; i < n; i++)
						if (charsiu_bo_prep(g->dev[d],
							&g->ent[ids[i]].out[d],
							2000000000))
							return -1;
			break;
		}
	}
	for (unsigned i = 0; i < n; i++)
		g->ent[ids[i]].armed = 0;
	return 0;
}

static void ed_report(void)
{
	if (early_done_on())
		fprintf(stderr, "charsiu NPU: early done: %lu+%lu device waits"
			" ended on the words, %lu+%lu on the fence, %lu calls"
			" took the ordinary wait (CHARSIU_NPU_EARLY_DONE)\n",
			ed_early[0], ed_early[1], ed_fence[0], ed_fence[1],
			ed_plain);
}

static int ed_slot_done(const struct npu_entry *e, const struct npu_slot *sl)
{
	const uint32_t *w = ed_region(e, sl);
	unsigned nw = sl->job.mm.n, q0 = nw > 16 ? nw - 16 : 0;

	ed_civac(w + q0, (size_t)(nw - q0) * 4u);
	for (unsigned q = q0; q < nw; q++)
		if (__atomic_load_n(&w[q], __ATOMIC_RELAXED) == ED_SENT)
			return 0;
	ed_civac(w, (size_t)q0 * 4u);
	for (unsigned q = 0; q < q0; q++)
		if (__atomic_load_n(&w[q], __ATOMIC_RELAXED) == ED_SENT)
			return 0;
	return 1;
}

/* wait for a big armed entry and gather it slice by slice into y */
static int ed_big(struct charsiu_npu *g, int id, float *y, unsigned sent)
{
	struct npu_entry *e = &g->ent[id];
	unsigned ns = e->n_slices, ks = e->k_slices, left = ns, fenced = 0;
	unsigned char nxt[64];
	int grp = tensor_grouped(g, e->t), drained = 0;
	int fastc = convert_one_for(g, e);
	float *af = grp ? y : g->accf;
	double hs = 0.0, t0 = now_us();

	ed_drop(g, &id, 1);
	memset(nxt, 0, sizeof(nxt));
	while (left) {
		int prog = 0;

		for (unsigned ni = 0; ni < ns; ni++) {
			while (nxt[ni] < ks) {
				const struct npu_slot *sl = &g->slot[e->first
						+ nxt[ni] * ns + ni];
				const float *fo;

				if (!(fenced & (1u << sl->di)) &&
				    !ed_slot_done(e, sl))
					break;
				fo = (const float *)ed_region(e, sl);
				if (fastc) {
					convert_one(y + sl->n0, fo,
						    e->t->scale + sl->n0,
						    sl->job.mm.n);
					nxt[ni]++;
					prog = 1;
					left--;
					continue;
				}
				if (nxt[ni] == 0)
					memset(af + sl->n0, 0,
					       (size_t)sl->job.mm.n * sizeof(*af));
				if (grp) {
					scaled_add(af + sl->n0, fo, sl->sc,
						   sl->job.mm.n);
				} else {
					for (unsigned q = 0; q < sl->job.mm.n; q++)
						af[sl->n0 + q] += fo[q];
				}
				nxt[ni]++;
				prog = 1;
				if (nxt[ni] < ks)
					continue;
				left--;
				if (!grp)
					for (unsigned q = sl->n0;
					     q < sl->n0 + sl->job.mm.n; q++)
						y[q] = (float)(((double)g->accf[q]
							+ hs) * e->t->scale[q]);
			}
		}
		if (!left || prog)
			continue;
		for (unsigned d = 0; d < g->ndev; d++)
			if ((sent & (1u << d)) && !(fenced & (1u << d)) &&
			    !charsiu_bo_poll(g->dev[d], &e->out[d])) {
				fenced |= 1u << d;
				ed_fence[d]++;
			}
		if (!drained)
			drained = ed_step(16384);
		if (now_us() - t0 > 2e6) {
			for (unsigned d = 0; d < g->ndev; d++)
				if ((sent & (1u << d)) && !(fenced & (1u << d))) {
					if (charsiu_bo_prep(g->dev[d], &e->out[d],
							    2000000000))
						return -1;
					fenced |= 1u << d;
				}
		}
	}
	for (unsigned d = 0; d < g->ndev; d++)
		if ((sent & (1u << d)) && !(fenced & (1u << d)))
			ed_early[d]++;
	e->armed = 0;
	return 0;
}

/* every entry armed on every device the call sends to */
static int ed_ready(const struct charsiu_npu *g, const int *ids, unsigned n,
		    unsigned sent)
{
	if (!early_done_on() || callprof() > 0)
		return 0;
	for (unsigned i = 0; i < n; i++) {
		const struct npu_entry *e = &g->ent[ids[i]];
		unsigned need = 0;

		if (!ed_entry_ok(g, e))
			return 0;
		for (unsigned j = 0; j < e->count; j++)
			need |= 1u << g->slot[e->first + j].di;
		if ((e->armed & need) != need || (need & ~sent))
			return 0;
	}
	return 1;
}

int charsiu_npu_matvec(struct charsiu_npu *g, int id,
		       const struct charsiu_act *a, float *y)
{
	struct npu_entry *e;
	struct charsiu_joblist jl = { 0 };
	const int32_t *out;
	unsigned nh = 0, i;
	double t0, tpack, tcall = now_us();
	double cp_s0[2] = { 0, 0 }, cp_s1[2] = { 0, 0 }, cp_d[2] = { 0, 0 };
	double cp_mb[2] = { 0, 0 }, tpacked = 0.0;
	unsigned cp_nt[2] = { 0, 0 };
	int big_done = 0;
	float *af;

	if (alt_id(g, id))
		return charsiu_npu_matvec(g->alt, id - NPU_ALT_ID, a, y);
	if (g->dead || id < 0 || (unsigned)id >= g->n_ent)
		return -1;
	charsiu_note("a matvec on one tensor", (unsigned long)id,
		     (unsigned long)a->n);
	e = &g->ent[id];
	if ((unsigned)a->n != e->t->k) {
		whine(g, "the activation is not this tensor's K", (unsigned)a->n,
		      (unsigned)e->t->n);
		return -1;
	}

	/* every K slice's activation, each in its own region */
	/*
	 * THE ACTIVATION GOES INTO EVERY DEVICE, and round 365 shipped without
	 * it. The slices of one tensor are spread across both devices now, so
	 * the ones on the other device read an input buffer nobody wrote --
	 * and the decode came back as word salad on BOTH int8 and int4 while
	 * the one device control was perfect. The grouped path had already been
	 * fixed for exactly this and the single path was not.
	 *
	 * A buffer object belongs to the file that created it, so there is no
	 * sharing one: it has to be packed twice. That is a few kilobytes
	 * against the megabytes of weights a submit fetches.
	 */
	tpack = now_us();
	for (unsigned d = 0; d < g->ndev; d++) {
	uint64_t kneed = pack_needed_on() ? kmask_for(g, e, d) : ~0ull;

	if (!kneed)
		continue;               /* no task of this tensor on d */
	if (g->inprep)
		charsiu_bo_prep(g->dev[d], &g->in[d], 1000000000);
	for (unsigned ki = 0; ki < e->k_slices; ki++) {
		const struct npu_slot *s = &g->slot[e->first + ki * e->n_slices];

		if (ki < 64 && !(kneed & (1ull << ki)))
			continue;
		if (w4_for(g, e->t)) {
			const float *src = a->f + s->k0;
			const float *ks = e->t->kscale;

			/*
			 * THE AWQ FACTOR, UNDONE ON THE INPUT -- the one
			 * multiply npuquant's note asks for and nothing did.
			 *
			 * It scaled this tensor's weights by kscale[k] before
			 * rounding them, so the product only survives if the
			 * activation carries the inverse. The stored factor IS
			 * that inverse, so this is a multiply: one pass over k,
			 * into the scratch midrise already allocated.
			 */
			if (ks) {
				for (i = 0; i < s->job.mm.k; i++)
					g->fscr[i] = src[i] * ks[s->k0 + i];
				src = g->fscr;
			}

			/*
			 * STRAIGHT FROM THE ACTIVATION, NO COPY. The packer
			 * reads src[kk] at m = 1, so the scratch buffer was
			 * 463 thousand float copies a token to hand it bytes
			 * it could already see. The running total is the
			 * midrise grid's half step, and midrise is off by
			 * default and measured worse when it was on, so it no
			 * longer costs a double add per element either.
			 */
			if (g->midrise || g->plain) {
				double as = 0.0;

				for (i = 0; i < s->job.mm.k; i++) {
					g->fscr[i] = src[i];
					as += (double)g->fscr[i];
				}
				g->asum[ki] = as;
				src = g->fscr;
			}
			charsiu_pack_input_f16(&s->job.mm, src,
					       (uint8_t *)g->in[d].map
					       + ki * g->in_stride,
					       g->in_stride);
		} else {
			for (i = 0; i < s->job.mm.k; i++)
				g->scratch[i] = (uint8_t)((int)a->q1[s->k0 + i]
							  + 128);
			charsiu_pack_input(&s->job.mm, g->scratch,
					   (uint8_t *)g->in[d].map
					   + ki * g->in_stride,
					   g->in_stride,
					   s->job.input_zero_point);
		}
	}
	in_flush(g, d, kneed, e->k_slices);
	g->infini_b += g->in[d].size;
	g->inneed_b += (uint64_t)e->k_slices * g->in_stride;
	g->infini_n++;
	}
	tpacked = now_us();
	g->pack_us += tpacked - tpack;
	/*
	 * WHICH DEVICES WERE ACTUALLY GIVEN WORK, because the sync below
	 * used to ask both regardless.
	 *
	 * The loop below skips a device with no slices of this entry -- `if
	 * (!nt) continue` -- but the prep and the fini that follow it ran over
	 * `g->ndev` unconditionally. So a core that was provably never written
	 * had its whole output buffer invalidated on the way in and cleaned on
	 * the way out, once per entry, once per token, for nothing.
	 *
	 * It is not a small nothing. rknn_core_0 and rknn_core_1 carry no
	 * dma-coherent in rk3576.dtsi, so these are real cache maintenance over
	 * the whole buffer object: rocket_ioctl_prep_bo takes a handle and
	 * nothing else -- no offset, no length, and its one spare word is
	 * checked to be zero -- and it does dma_sync_sgtable_for_cpu over the
	 * entire sgtable. Counted on the real gguf shapes that is 10.3 MB a
	 * token on Qwen3-0.6B alone, and Qwen3 is the model whose single-slice
	 * projections leave a device idle most often.
	 *
	 * AND IT GOT WORSE WITH THE LEAST LOADED DEAL, not better. The old
	 * index deal spread a tensor's slices across both cores by construction,
	 * so `nt` was rarely zero; a deal that puts a small tensor entirely on
	 * one core makes the other core's empty buffer the common case.
	 */
	unsigned sent = 0;

	/*
	 * ONE submit for the whole projection, unless a cap says otherwise.
	 *
	 * CHARSIU_NPU_NOCHAIN puts it back to a submit per slice, so a round can
	 * carry its own before and after in one boot. CHARSIU_NPU_MAXTASK caps
	 * the tasks per submit, which exists to test a specific suspicion: the
	 * output head is 126 chained tasks and 253 buffer handles in one submit
	 * and reached 4.2 GB/s, where an eight task submit reaches 10, so the
	 * driver's per handle work is a candidate for the difference.
	 */
	/*
	 * ONE JOBLIST PER DEVICE, BOTH ISSUED BEFORE EITHER IS WAITED ON. The
	 * slices of this tensor alternate between the devices, so a projection
	 * that is not part of a group still uses both cores.
	 */
	if (callprof() == 2)
		cp_fill(g, &id, 1);
	t0 = now_us();
	for (unsigned d = 0; d < g->ndev; d++) {
		unsigned nt = 0;

		nh = 0;
		g->handles[nh++] = g->in[d].handle;
		for (i = 0; i < e->count; i++) {
			const struct npu_slot *s = &g->slot[e->first + i];

			if (s->di != d)
				continue;
			g->tasks[nt].regcmd = (uint32_t)s->regcmd.dma_address;
			g->tasks[nt].regcmd_count = s->nreg;
			nt++;
			if (!lean_handles_on()) {
				g->handles[nh++] = s->wt.handle;
				g->handles[nh++] = s->coef.handle;
			}
			cp_mb[d] += slice_mb(w4_for(g, e->t), s->job.mm.k,
					     s->job.mm.n);
		}
		if (!nt)
			continue;
		sent |= 1u << d;
		cp_nt[d] = nt;
		cp_s0[d] = now_us();
		jl.tasks = g->tasks;
		jl.task_count = nt;
		jl.in_handles = g->handles;
		jl.in_count = nh;
		jl.out_handles = &e->out[d].handle;
		jl.out_count = 1;
		if (charsiu_submit_jobs(g->dev[d], &jl, 1)) {
			g->strikes = 3;
			break;
		}
		cp_s1[d] = now_us();
		g->submits++;
	}
	g->submit_us += now_us() - t0;

	/*
	 * THE CPU'S ROWS, WHILE THE HARDWARE HAS THE REST. The submit above is
	 * asynchronous, so from here until prep_bo the calling thread has
	 * nothing to do but block. Nothing is scheduled and nothing is waited
	 * on: the work simply fills a window that was already being spent.
	 */
	if (e->cq && e->n_npu < (unsigned)e->t->n) {
		double tc = now_us();

		const struct npu_entry *es1[1] = { e };
		float *ys1[1] = { y };

		for (uint64_t i = 0; i < e->t->k; i++)
			g->afscr[i] = charsiu_half_to_float(
					charsiu_float_to_half(a->f[i]));
		g->cpu_rows_done += cpu_rows_n(es1, ys1, 1, g->afscr);
		g->cpu_calls++;
		g->cpu_us += now_us() - tc;
	}

	if (g->strikes < 3) {
		double t1 = now_us();

		if (callprof() > 0) {
			struct charsiu_bo *cpb[2] = { &e->out[0], &e->out[1] };

			if (callprof() == 2)
				cp_wait2(g, sent, cpb, cp_d);
			else
				cp_wait(g, sent, cpb, cp_d);
		}
		if (ed_ready(g, &id, 1, sent)) {
			if (e->t->n > early_done_maxn()) {
				if (ed_big(g, id, y, sent))
					g->strikes = 3;
				else
					big_done = 1;
			} else if (ed_wait(g, &id, 1, sent)) {
				g->strikes = 3;
			}
		} else {
		if (early_done_on()) {
			ed_drop(g, &id, 1);
			e->armed = 0;
			ed_plain++;
			ed_step(65536);
		}
		for (unsigned d = 0; d < g->ndev; d++)
			if (sent & (1u << d)) {
				charsiu_bo_prep(g->dev[d], &e->out[d],
						2000000000);
				g->outprep_b += e->out[d].size;
				g->outprep_n++;
			}
		/* and what the same slots would need at their own widths,
		 * counted on the same calls as outprep_b: an early-done call
		 * adds to neither, or the excess line compared two sets */
		for (i = 0; i < e->count; i++) {
			const struct npu_slot *s_ = &g->slot[e->first + i];

			if (sent & (1u << s_->di))
				g->outneed_b += (uint64_t)s_->job.mm.n * 4u;
		}
		}
		g->fence_us += now_us() - t1;
		t1 = now_us();
		cp_tprep = t1;
		int grp = tensor_grouped(g, e->t);

		/*
		 * ONE OF THESE, NOT BOTH. int4 sums into accf and int8 into
		 * acc, and clearing the other one is 2 MB a token of writes
		 * for an array nothing will read: the 128256 wide head alone
		 * is half a megabyte of it.
		 *
		 * AND WHEN THE LAST STEP WOULD BE A COPY, SUM WHERE THE ANSWER
		 * GOES. A grouped int4 tensor applies its scale per slice on
		 * the way in, so the conversion at the end of this function is
		 * y[i] = accf[i] and nothing else: a staging buffer read and
		 * written for no reason.
		 */
		af = (w4_for(g, e->t) && grp && !g->plain) ? y : g->accf;
		if (big_done)
			goto gathered;
		if (convert_one_for(g, e)) {
			for (i = 0; i < e->count; i++) {
				const struct npu_slot *s = &g->slot[e->first + i];

				convert_one(y + s->n0, (const float *)((const
					    uint8_t *)e->out[s->di].map
					    + s->out_slot * e->out_stride),
					    e->t->scale + s->n0, s->job.mm.n);
			}
			goto gathered;
		}
		/* the hardware's rows only: the CPU's are already written */
		if (w4_for(g, e->t))
			memset(af, 0, (size_t)e->n_npu * sizeof(*af));
		else
			memset(g->acc, 0, (size_t)e->t->n * sizeof(*g->acc));
		for (i = 0; i < e->count; i++) {
			const struct npu_slot *s = &g->slot[e->first + i];
			const uint8_t *base = (const uint8_t *)e->out[s->di].map +
					      s->out_slot * e->out_stride;

			/* int4 writes float32, int8 the raw int32 accumulator */
			if (w4_for(g, e->t)) {
				const float *fo = (const float *)base;

				if (grp) {
					double hs = g->midrise
						  ? 0.5 * g->asum[s->k0 / g->kmax]
						  : 0.0;
					const float *sc = s->sc;

					/* non null whenever grp is: the two
					 * ask tensor_grouped the same
					 * question, and a gather that will not
					 * allocate fails the staging */
					if (hs == 0.0 && !g->plain) {
						scaled_add(af + s->n0, fo, sc,
							   s->job.mm.n);
						continue;
					}
					for (unsigned j = 0; j < s->job.mm.n; j++)
						af[s->n0 + j] +=
						  (float)((fo[j] + hs) * sc[j]);
				} else {
					for (unsigned j = 0; j < s->job.mm.n; j++)
						af[s->n0 + j] += fo[j];
				}
				continue;
			}
			out = (const int32_t *)base;
			for (unsigned j = 0; j < s->job.mm.n; j++)
				g->acc[s->n0 + j] += out[j];
		}
gathered:
		g->copy_us += now_us() - t1;
		t1 = now_us();
		/* the same mask: a buffer nobody prepped must not be finied,
		 * or the CPU hands back ownership of something it never took. */
		if (!g->nofini)
			for (unsigned d = 0; d < g->ndev; d++)
				if (sent & (1u << d))
					charsiu_bo_fini(g->dev[d],
							&e->out[d]);
		g->fini_us += now_us() - t1;
		g->weight_mb += e->weight_mb;

		/*
		 * The limit scales with what the submit fetches, or a legitimate
		 * big one is mistaken for a wedge. A millisecond a megabyte is
		 * ten times slower than this hardware has ever been.
		 */
		{
			double took = now_us() - t0;
			double gbs = e->weight_mb / took * 1e3;

			/*
			 * ONE CLOCK READ FEEDS BOTH. busy_us used to take its
			 * own a few hundred nanoseconds before this block took
			 * this one, which is nothing against a 400 us call and
			 * is still two different numbers for one quantity. The
			 * fit and the total have to be the SAME measurement or
			 * a residual between them means nothing.
			 */
			g->busy_us += took;
			g->mv_busy_us += took;
			account_call(g, &id, 1, took);

			if (took > g->slow_us * (g->nochain ? e->count : 1)
				  + e->weight_mb * 1000.0)
				g->strikes++;
			else
				g->strikes = 0;

			/*
			 * NOT ON A WARM UP. Round 323's first call to a
			 * tensor came in at 1.25 GB/s while the run averaged
			 * 9.35, so the notice fired on a cold buffer and said
			 * nothing true about the run. A warning that cries wolf
			 * on every boot is worse than none.
			 */
			if (gbs < g->min_gbs && g->submits > g->n_ent * 2) {
				g->slow_n++;
				if (g->slow_worst == 0.0 || gbs < g->slow_worst) {
					g->slow_worst = gbs;
					g->slow_worst_k = (unsigned)e->t->k;
					g->slow_worst_n = (unsigned)e->t->n;
				}
			}
			/*
			 * SUSTAINED, NOT ONE CALL. r458 (TaishanPi 3M): this
			 * printed on 20 of 72 runs from 0-75 slow submits of
			 * about 45k, while the runs averaged 9-10 GB/s; a
			 * 1 MB tensor trips the floor on a 0.3 ms CPU hiccup.
			 * Now it speaks once at least 16 submits, and one in
			 * 200 of them, have come in under the floor.
			 */
			if (!g->slowed && gbs < g->min_gbs &&
			    g->submits > g->n_ent * 2 && g->slow_n >= 16 &&
			    g->slow_n * 200 >= g->submits) {
				g->slowed = 1;
				fprintf(stderr,
					"charsiu: the NPU is SLOW, %lu of %lu "
					"submits under %.1f GB/s, the last %.2f "
					"at K=%u N=%u -- correct but degraded, "
					"and nothing is being retired\n",
					g->slow_n, g->submits, g->min_gbs, gbs,
					(unsigned)e->t->k, (unsigned)e->t->n);
			}
		}
	}

	if (g->strikes >= 3) {
		g->dead = 1;
		fprintf(stderr,
			"charsiu: the NPU stopped answering on a %u task submit "
			"(K=%u N=%u); everything from here runs on the CPU\n",
			e->count, (unsigned)e->t->k, (unsigned)e->t->n);
		return -1;
	}

	/*
	 * int4 took the REAL activation, so there is no d1 to undo: the block
	 * returns sum_k code(n,k) * a(k) in float and only the weight scale is
	 * left. int8 took a->q1 and needs both.
	 */
	if (callprof() > 0)
		cp_record(e->t->name, tcall, tpacked, cp_s0, cp_s1, cp_d, sent,
			  cp_nt, cp_mb, now_us());
	if (early_done_on())
		ed_queue(g, id);
	{
		int grp = tensor_grouped(g, e->t);
		double hs = 0.0;

		if ((w4_for(g, e->t) && grp && !g->plain) || big_done ||
		    convert_one_for(g, e)) {
			g->call_us += now_us() - tcall;
			charsiu_note("something outside the NPU code", 0, 0);
	return 0;              /* it was summed into y */
		}
		if (g->midrise && !grp)
			for (unsigned ki = 0; ki < e->k_slices; ki++)
				hs += 0.5 * g->asum[ki];
		if (g->exact8) {
			for (i = 0; i < (unsigned)e->t->n; i++)
				y[i] = exact8_y(g->acc[i], e->t->scale[i],
						a->d1);
			ex8_outliers(g, e, a, y);
		} else
		for (i = 0; i < (unsigned)e->t->n; i++)
			y[i] = w4_for(g, e->t)
			     ? (grp ? g->accf[i]
				    : (float)(((double)g->accf[i] + hs)
					      * e->t->scale[i]))
			     : (float)g->acc[i] * a->d1 * e->t->scale[i];
	}
	g->call_us += now_us() - tcall;
	charsiu_note("something outside the NPU code", 0, 0);
	return 0;
}

/*
 * ---- ONE PROJECTION IN TWO PARTS, EACH PART ONE CORE'S K SLICES ----
 *
 * The callprof table says what a decode layer spends between attention and
 * its output projection: attention is 220-260 us of CPU with both cores
 * idle, and then o proj is a 0.52 MB job on EACH core (K = 2048 at KMAX 1024
 * is two K slices, dealt one to a core) that cannot start until the last head
 * is written. But the first K slice only reads the first half of the heads.
 *
 * So this splits the call where the deal already split it: when every K
 * slice lives on one device and each device's slices are one contiguous run
 * of K, part 0 is the first device's run and part 1 the second's. The caller
 * finishes the heads part 0 reads, hands them over with charsiu_npu_part_go,
 * and that core streams its weights while the CPU computes the rest of the
 * heads; part 1 goes when they are done, and charsiu_npu_part_end waits and
 * sums.
 *
 * NOTHING ABOUT THE ARITHMETIC MOVES. Each device reads exactly the slices
 * of the activation it read before, packed by the same packer at the same
 * offsets; the jobs are the same register streams; and the gather below is
 * the gather in charsiu_npu_matvec, slot by slot in the same order into the
 * same zeroed accumulator, so every output element is summed over its K
 * slices in m1 order exactly as before. Only WHEN each core starts changes.
 *
 * Narrow on purpose: int4, grouped scales, no CPU rows, no midrise/plain
 * controls, one main device (no alt). Anything else answers 0 from
 * charsiu_npu_kparts and the caller takes the ordinary call.
 *
 * AND IT BUYS NOTHING, MEASURED. CM5, Qwen3-0.6B, two rounds: attention
 * 6.6 -> 8.6 ms a token and o proj 5.3 -> 3.2, the sum unchanged to 0.1 ms.
 * Only part 0's core is hidden behind the second half of the heads; part 1
 * still starts after the last head with its whole job latency ahead of it,
 * and the extra pack, submit and second fan-out of the heads eat what part 0
 * saved. CHARSIU_NPU_WO_PARTS stays off; it is the instrument, not a win.
 */
static struct {
	int id;                 /* the entry in flight, -1 when none */
	unsigned sent;          /* devices submitted */
	unsigned dev[2];        /* the device of part 0 and of part 1 */
	unsigned kcut;          /* the first K slice of part 1 */
	double tcall, t0;
} kp = { -1, 0, { 0, 0 }, 0, 0.0, 0.0 };

int charsiu_npu_kparts(const struct charsiu_npu *g, int id, unsigned *kcol)
{
	const struct npu_entry *e;
	unsigned ki, ni, cut = 0, d0;

	if (!g || g->dead || g->ndev != 2 || id < 0 || alt_id(g, id) ||
	    (unsigned)id >= g->n_ent)
		return 0;
	e = &g->ent[id];
	if (!w4_for(g, e->t) || !tensor_grouped(g, e->t) || g->plain ||
	    g->midrise || e->cq || e->t->kscale || e->k_slices < 2 ||
	    e->n_npu != (unsigned)e->t->n ||
	    e->count != e->k_slices * e->n_slices)
		return 0;
	d0 = g->slot[e->first].di;
	for (ki = 0; ki < e->k_slices; ki++) {
		unsigned dk = g->slot[e->first + ki * e->n_slices].di;

		for (ni = 1; ni < e->n_slices; ni++)
			if (g->slot[e->first + ki * e->n_slices + ni].di != dk)
				return 0;   /* a K slice split across cores */
		if (dk != d0 && !cut)
			cut = ki;
		if (cut && dk == d0)
			return 0;           /* not one run a device */
	}
	if (!cut)
		return 0;                   /* all on one core */
	if (kcol)
		*kcol = g->slot[e->first + cut * e->n_slices].k0;
	return 1;
}

int charsiu_npu_part_go(struct charsiu_npu *g, int id,
			const struct charsiu_act *a, unsigned part)
{
	struct npu_entry *e;
	struct charsiu_joblist jl = { 0 };
	unsigned d, ki, k_lo, k_hi, nt = 0, nh = 0, i;
	double tpack;

	if (part == 0) {
		unsigned kc;

		if (kp.id >= 0 || !charsiu_npu_kparts(g, id, &kc))
			return -1;
		e = &g->ent[id];
		if (early_done_on())
			ed_drop(g, &id, 1);
		kp.id = id;
		kp.sent = 0;
		kp.dev[0] = g->slot[e->first].di;
		kp.dev[1] = kp.dev[0] ^ 1u;
		for (ki = 0; ki < e->k_slices; ki++)
			if (g->slot[e->first + ki * e->n_slices].k0 == kc)
				break;
		kp.kcut = ki;
		kp.tcall = now_us();
	} else if (part != 1 || kp.id != id) {
		return -1;
	}
	e = &g->ent[id];
	if (g->dead || (unsigned)a->n != e->t->k)
		return -1;
	d = kp.dev[part];
	k_lo = part ? kp.kcut : 0;
	k_hi = part ? e->k_slices : kp.kcut;

	charsiu_note("a projection part: packing", (unsigned long)id,
		     (unsigned long)part);
	tpack = now_us();
	if (g->inprep)
		charsiu_bo_prep(g->dev[d], &g->in[d], 1000000000);
	for (ki = k_lo; ki < k_hi; ki++) {
		const struct npu_slot *s = &g->slot[e->first + ki * e->n_slices];

		charsiu_pack_input_f16(&s->job.mm, a->f + s->k0,
				       (uint8_t *)g->in[d].map
				       + ki * g->in_stride, g->in_stride);
	}
	{
		uint64_t km = 0;

		for (ki = k_lo; ki < k_hi && ki < 64; ki++)
			km |= 1ull << ki;
		in_flush(g, d, e->k_slices <= 64 ? km : ~0ull, e->k_slices);
	}
	g->infini_b += g->in[d].size;
	g->inneed_b += (uint64_t)(k_hi - k_lo) * g->in_stride;
	g->infini_n++;
	g->pack_us += now_us() - tpack;

	g->handles[nh++] = g->in[d].handle;
	for (i = 0; i < e->count; i++) {
		const struct npu_slot *s = &g->slot[e->first + i];

		if (s->di != d)
			continue;
		g->tasks[nt].regcmd = (uint32_t)s->regcmd.dma_address;
		g->tasks[nt].regcmd_count = s->nreg;
		nt++;
		if (!lean_handles_on()) {
			g->handles[nh++] = s->wt.handle;
			g->handles[nh++] = s->coef.handle;
		}
	}
	jl.tasks = g->tasks;
	jl.task_count = nt;
	jl.in_handles = g->handles;
	jl.in_count = nh;
	jl.out_handles = &e->out[d].handle;
	jl.out_count = 1;
	tpack = now_us();
	if (part == 0)
		kp.t0 = tpack;
	if (charsiu_submit_jobs(g->dev[d], &jl, 1)) {
		g->strikes = 3;
		return -1;
	}
	g->submit_us += now_us() - tpack;
	g->submits++;
	kp.sent |= 1u << d;
	return 0;
}

int charsiu_npu_part_end(struct charsiu_npu *g, int id, float *y)
{
	struct npu_entry *e;
	unsigned sent = kp.sent, i;
	int ok;
	double t1, took;

	if (kp.id != id || id < 0)
		return -1;
	e = &g->ent[id];
	kp.id = -1;
	kp.sent = 0;
	e->armed = 0;           /* the device has written over any sentinel */
	ok = sent == 3u && g->strikes < 3;

	/* WAIT FOR WHATEVER WENT, even on failure: the input buffers are
	 * about to be rewritten by the fallback */
	t1 = now_us();
	for (unsigned d = 0; d < g->ndev; d++)
		if (sent & (1u << d)) {
			if (charsiu_bo_prep(g->dev[d], &e->out[d], 2000000000))
				ok = 0;
			g->outprep_b += e->out[d].size;
			g->outprep_n++;
		}
	g->fence_us += now_us() - t1;
	if (!ok) {
		if (g->strikes >= 3 && !g->dead) {
			g->dead = 1;
			fprintf(stderr, "charsiu: the NPU stopped answering on a "
				"projection in parts (K=%u N=%u); everything from "
				"here runs on the CPU\n", (unsigned)e->t->k,
				(unsigned)e->t->n);
		}
		return -1;
	}

	/* the gather of charsiu_npu_matvec's grouped int4 branch, verbatim */
	t1 = now_us();
	memset(y, 0, (size_t)e->n_npu * sizeof(*y));
	for (i = 0; i < e->count; i++) {
		const struct npu_slot *s = &g->slot[e->first + i];
		const float *fo = (const float *)((const uint8_t *)
				  e->out[s->di].map + s->out_slot * e->out_stride);

		scaled_add(y + s->n0, fo, s->sc, s->job.mm.n);
	}
	g->copy_us += now_us() - t1;
	if (!g->nofini)
		for (unsigned d = 0; d < g->ndev; d++)
			charsiu_bo_fini(g->dev[d], &e->out[d]);
	g->weight_mb += e->weight_mb;
	took = now_us() - kp.t0;
	g->busy_us += took;
	g->mv_busy_us += took;
	account_call(g, &id, 1, took);
	g->strikes = 0;
	g->call_us += now_us() - kp.tcall;
	g->kparts_calls++;
	charsiu_note("something outside the NPU code", 0, 0);
	return 0;
}

/*
 * M ROWS THROUGH ONE SET OF WEIGHTS, which is the whole of prefill.
 *
 * The vendor dispatches every one of its 3328 int4 projections at M = 1, so it
 * re-streams all 487 MB of weights for every prompt token. At M = 32 the same
 * bytes serve thirty two rows.
 *
 * THIS DOES NOT TOUCH THE DECODE PATH. charsiu_npu_matvec is unchanged, and
 * the control for every board round here is that the sentence and the tok/s do
 * not move. A slice's weights and coefficients do not depend on m and are read
 * exactly as staged; what does depend on m is the register stream, the packed
 * activation and the output, so this brings its own buffers.
 *
 * ONE SUBMIT PER SLICE, deliberately. Decode chains a projection's slices
 * into one submit and that is worth having, but the first version of a path
 * that has never run has no business also being the first version of a chained
 * one. The weight bytes dominate either way.
 *
 * int4 ONLY for now. That is what CHARSIU_NPU_W4V selects and what the
 * runtime uses; int8 batched would need its own d1 handling and has no caller.
 */
/*
 * SIZED FOR A CHAIN, NOT FOR ONE SLICE.
 *
 * The first version submitted a slice and waited a full fence on it, which the
 * report priced: 5072 ms of 7448 was fence. Decode has chained a projection's
 * slices into one submit per device since round 321 for exactly this reason,
 * and the fence is what a chain removes.
 *
 * So every slice needs its own region rather than sharing one: its own packed
 * activation (by K slice, since slices of the same K share it), its own output,
 * and its own register stream. The three grow with m and with how many slices
 * land on a device, so they are reallocated when either does and never by a
 * decode, which uses none of them.
 */
/*
 * AN ODD BATCH WIDTH HAS NO EXPRESSION ON THIS SURFACE, and that is a
 * property of the layout rather than a pattern in the measurements.
 *
 * charsiu_acc_index -- the read order, in src/job.c -- was linked into a
 * standalone exhaustive checker and swept over m = 2..96 crossed with n = 512,
 * 2048 and 8192, asking four things of every (m, n): that every index lands in
 * range, that no two slots collide, that no slot is left unwritten, and that
 * the four consecutive slots the gather relies on stay consecutive. With no
 * exceptions at all:
 *
 *   m EVEN   a clean bijection, four in a row intact
 *   m ODD    a COLLISION, at every n
 *
 * And it cannot be repaired by fitting a constant. In the roleswap2 branch the
 * map covers 64 * P slots per group where the group needs 32 * m, so it fits
 * only when 64P == 32m, i.e. only when P == m/2 -- and no integer P exists for
 * an odd m. The surface is organised in PAIRS OF ROWS. An odd width is not a
 * width this arrangement can name.
 *
 * WHICH SEPARATES TWO FAULTS THAT WERE BEING READ AS ONE, and conflating
 * them is what made this take four rounds:
 *
 *   m = 31, odd          0 of 6975 rows on phi3, 0 of 8587 on gemma4. THE READ
 *                        ORDER, and now proven offline rather than inferred
 *                        from wrong text.
 *   m = 2, 4, 16, 32,    exact on the board, worst relative 1.6e-04 over 225
 *   48, 64, 80           to 277 real tensors. Even, as the proof requires.
 *   m = 8, even          871 rows of 904 with two cores and 904 of 904 under
 *                        CHARSIU_NPU_ONEDEV. NOT the read order -- the read
 *                        order is a bijection there. The core pair, which is
 *                        its own fault with its own refusal below.
 *
 * This also explains four models at once. Llama-3.2-1B's 65 token prompt used
 * to chunk to 32, 32 and a tail of 1, which is below the batching minimum and
 * went to the token loop, and its text has always been right. Phi-3.5's 87
 * tokens chunked to 32, 32, 23 and Gemma-4-E2B's 88 to 32, 32, 24 -- and only
 * the odd one produces wrong text. The fault was never the model, it was the
 * last chunk.
 *
 * AND THE REFUSAL IS THE SAFETY NET, NOT THE OPTIMISATION. A width this
 * says no to falls back to a row at a time, which is what int4 did before any
 * of the batched path existed and is correct. So the worst case of this
 * predicate being too narrow is SLOW, never wrong. What turns the law into
 * speed is the chunker in src/prompt.c, which only ever asks for widths
 * this accepts; if the two ever fall out of step the result is a refused chunk
 * run a row at a time -- a slower prefill and the same text.
 */
/*
 * AND THE RULE ITSELF IS charsiu_acc_width_ok, beside the map it comes from.
 * This used to spell `(m % 2) == 0` here, which meant the offline sweep in
 * tools/acc_index_check.c was asserting the map against its own copy of the
 * law and never against the gate that ships.
 */
static int w4_width_expressible(unsigned m)
{
	return charsiu_acc_width_ok(m);
}

/*
 * Both switches or neither. An int4 batch on the height axis is the wrong
 * answer at a very good speed, which is the one failure mode this tree has
 * already shipped once.
 *
 * AND "height" IS A THIRD VALUE, because the first board round's control was
 * VACUOUS. tests/board_w4_axis.sh ran the height axis as the arm that must
 * fail, and it did -- by hitting this refusal, which is a decision in software
 * and says nothing about the hardware. A control that cannot reach the thing
 * it is controlling for is not a control.
 *
 * CHARSIU_NPU_W4_BATCH=height is "yes, on the axis that is known wrong, I am
 * running the arm that must fail". Nothing else should ever set it.
 */
static const char *w4_batch_why_not(unsigned m)
{
	const char *b = getenv("CHARSIU_NPU_W4_BATCH");

	/* "height" is the board control deliberately reaching the arrangement
	 * that is known wrong; nothing else should ever set it */
	if (b && !strcmp(b, "height"))
		return NULL;
	if (b && *b == '0')
		return "int4 batching is switched off";
	if (!charsiu_m_axis_wide_for(1))
		return "int4 batches on the width axis and this asked for height";
	/*
	 * THE PROBE HAS TO BE ABLE TO ASK ABOUT THE WIDTHS THAT ARE
	 * REFUSED, because asking is how every line of the table above was
	 * measured and is the only way it will be re-measured. 23 and 31 are
	 * widths the runtime will never choose again, and they are precisely
	 * the widths the next round has to hand the hardware.
	 *
	 * CHARSIU_NPU_W4_ANYM=1 lifts the width rule entirely, m = 8 included,
	 * and nothing but a probe should ever set it. It does NOT lift the axis
	 * check above: the height axis is the arrangement five rounds proved
	 * writes one row, and reaching that deliberately has its own switch,
	 * for the same reason this one has its own name -- a round that sets a
	 * switch for one reason must not quietly get a second meaning with it.
	 */
	if (charsiu_env_flag("CHARSIU_NPU_W4_ANYM", 0))
		return NULL;
	/*
	 * TWO REFUSALS, TWO REASONS, AND THEY ARE NOT THE SAME FAULT. The
	 * odd widths are the accumulator read order and are proven wrong
	 * offline; m = 8 is the core pair and the read order is a clean
	 * bijection there. Giving them one shared string is exactly the
	 * conflation that cost four rounds -- a round reading "the width is
	 * refused" cannot tell which of the two it just hit.
	 */
	if (!w4_width_expressible(m))
		return "an odd batch width, which the accumulator read order "
		       "cannot express: the surface is organised in pairs of "
		       "rows, and 64*P slots per group can only equal the 32*m "
		       "it needs when m is even";
	/*
	 * m = 8 IS THE ONE WIDTH THAT IS STILL WRONG, and the board named
	 * it rather than leaving it as a count.
	 *
	 * Every other width the probe reaches is exact -- 2, 4, 16, 32, 48, 64
	 * and 80, worst relative 5.10e-05 across 113 tensors. m = 8 returns
	 * 871 rows of 904, and the 33 that miss are not scattered: they are
	 * ROW 0 of the n = 8192 tensors, every ffn_gate and ffn_up in the
	 * model, at that width and no other.
	 *
	 * One shape and one row is a small enough target to find. Until it is
	 * found this refuses the width, and the caller falls back to a row at
	 * a time for that chunk, which is correct and merely slower.
	 *
	 * IT NEEDS BOTH NUMBERS, AND THAT IS THE WHOLE SHAPE OF IT. m = 8
	 * is exact at n = 512 and n = 2048; n = 8192 is exact at m = 2, 4, 16,
	 * 32, 48, 64 and 80. Neither number is wrong on its own, so nothing
	 * that is a function of only one of them can be the cause -- which is
	 * most of this path, and a desktop round retired it:
	 *
	 *   the read order      A BIJECTION at all 32 (m, n) the probe runs,
	 *                       and it does not take n at all, so it cannot be
	 *                       n-selective. See charsiu_acc_index.
	 *   the input packing   a function of m and k. gate/up share k = 2048
	 *                       with attn_q, attn_o and the head, which are
	 *                       exact at m = 8.
	 *   the register stream SEPARABLE: emitted over m of 2..80 crossed with
	 *                       n of 512, 2048, 5376 and 8192, every one of its
	 *                       148 words moves with m or with n and none with
	 *                       both -- 0 joint entries. Stronger, NOT ONE WORD
	 *                       of the m=8 n=8192 stream is a word the board
	 *                       has not already run correctly at some other
	 *                       shape.
	 *   0x40b8              4*T - W on 3328 of 3328 vendor int4 streams,
	 *                       which is 3*M for a single chunk. Confirmed, not
	 *                       fitted.
	 *
	 * What is left is the OUTPUT SURFACE, the one object that is a function
	 * of m and n together. And even there the size is not it: (m=8,
	 * n=8192) and (m=32, n=2048) are both 262144 bytes and the second is
	 * exact, so the fault is not m*n -- it wants the two separately.
	 *
	 * TWO CONTROLS, EACH ONE ENVIRONMENT VARIABLE, EACH ABLE TO FAIL:
	 *
	 *   CHARSIU_NPU_ONEDEV=1   both K slices of a tensor go to one core
	 *                          instead of running concurrently on two.
	 *                          Round 362 measured two cores corrupting each
	 *                          other through the shared CBUF, and the
	 *                          batched path submits both before waiting on
	 *                          either -- concurrency is its design. If m=8
	 *                          comes back exact on one core the fault is
	 *                          the pair, not the shape.
	 *   CHARSIU_NPU_NMAX=4096  slice n = 8192 in two. The vendor's widest
	 *                          int4 dispatch in the whole .rkllm is 4096
	 *                          output channels -- ours is the only shape
	 *                          that asks for twice that. If m=8 comes back
	 *                          exact the fault is the width.
	 *
	 * BOTH ARMS HAVE RUN, 2026-08-29, and they agree. onedev is 904 of
	 * 904 at worst 0.00e+00. NMAX=4096 STILL MISSES -- blk.0.ffn_up onward,
	 * the same k=2048 n=8192 row 0 -- so the width is not it and the pair
	 * is. The nmax arm's result sat in ~/charsiu-board/w4-m8-nmax4096.txt
	 * unread for a week while this comment described it as an open question.
	 *
	 * The MISS line prints the TENSOR's n, 8192 either way, so it cannot
	 * show the knob engaged. What does: the miss SET moved (blk.0.ffn_gate
	 * and blk.5.ffn_up miss in the baseline and not under it) and the
	 * present-value count went 8192 of 8192 to 8189 of 8192.
	 *
	 * Both need this refusal lifted to say anything, and that is what
	 * CHARSIU_NPU_W4_M8=1 is for: its own name rather than a second meaning
	 * for CHARSIU_NPU_W4_BATCH, so a round that sets the batch switch for
	 * some other reason cannot quietly also let the broken width through.
	 * Nothing but a control should ever set it.
	 *
	 * AND THE READ ORDER LINE ABOVE IS NOW SETTLED RATHER THAN
	 * ARGUED. The exhaustive sweep of charsiu_acc_index over m = 2..96 and
	 * n = 512, 2048 and 8192 makes it a bijection at EVERY even width, m =
	 * 8 included, with the four-in-a-row property intact. So m = 8 is not
	 * the read order, and it is not the same fault as the odd widths
	 * refused above -- which is why it keeps its own reason string and its
	 * own switch.
	 */
	/*
	 * AND IT IS NOT ONLY m = 8. THE DENSE SWEEP FOUND m = 10 TOO, with
	 * the same signature, and this refusal was one width wide when it
	 * shipped.
	 *
	 * Llama-3.2-1B, first 8 staged tensors, both cores, widths 2..64:
	 *
	 *   2  16/16    4  32/32    6  48/48   12  96/96   14 112/112  ok
	 *   8  62/64   10  79/80                                       NOT
	 *   every odd width  0 of N                                    NOT
	 *
	 * and the misses at both 8 and 10 are ROW 0 of the n = 8192 tensors --
	 * blk.0.ffn_gate at m = 8, blk.0.ffn_up at m = 10. One shape, one row,
	 * two widths. So the second fault is not "m = 8"; it is something
	 * about row 0 of a wide output that fires at some small even widths,
	 * and 8 was simply the first one anybody asked about.
	 *
	 * WHICH MEANS THIS LIST IS A RECORD OF WHAT HAS BEEN MEASURED, NOT A
	 * RULE. A width missing from it has been measured exact; a width the
	 * board has never seen is trusted on the layout proof alone, and m =
	 * 10 is the standing evidence that the layout proof is not enough by
	 * itself. Widen it the moment a sweep names another.
	 *
	 * AND IT IS THE CORE PAIR, WITH THE DENSE SWEEP'S SECOND ARM AS THE
	 * PROOF RATHER THAN A GUESS.
	 *
	 *   m       two cores          one core (CHARSIU_NPU_ONEDEV=1)
	 *   8       62 of 64           64 of 64, worst 0.00e+00
	 *   10      79 of 80           80 of 80, worst 0.00e+00
	 *   12..62  exact              exact
	 *   odd     0 of N             0 of N   <- unchanged, so it is NOT this
	 *
	 * and the uncapped m = 8 pass over all 113 tensors: 33 MISS on two
	 * cores, ZERO on one. Every one of the 33 is k=2048 n=8192 row 0.
	 *
	 * So this is two cores stepping on row 0 of a wide output, at some
	 * small even widths, and nothing about the width itself. One core
	 * makes it bit identical. That is not the fix -- the pool opens one
	 * device for the whole run or two, so "one core for m = 8 only" is not
	 * a switch that exists -- but the chunker never emits 8 or 10 anyway,
	 * so this refusal is the net under a width that should never arrive.
	 */
	/*
	 * 2026-09-06: AND IT WAS THE RAIL, THE SAME RAIL AS WIDTH 24.
	 *
	 * The whole map above was measured on 2026-08-29, six days before
	 * overlap.h found that 786 MHz at the 750 mV U-Boot leaves gives 11 to
	 * 25 wrong words a pass and 800 mV gives none. Every arm of it ran at
	 * 750 mV, and its signature -- a few wrong words in thousands of rows,
	 * one core clean, two cores dirty -- is that fault's signature.
	 *
	 * board_w4_m8.sh, re-run unchanged with the rail reading 800000 uV:
	 *
	 *   arm         m=2          m=4          m=8            MISS lines
	 *   baseline    226 of 226   452 of 452   904 of 904     0
	 *   onedev      226 of 226   452 of 452   904 of 904     0
	 *   nmax4096    226 of 226   452 of 452   904 of 904     0
	 *
	 * against the same script's 871 of 904 and 33 MISS at 750 mV. The
	 * baseline is the arm that had to fail and it is exact, so m = 8 is not
	 * a second fault: it is the voltage margin seen at a different width.
	 *
	 * SO THE GATE IS THE ENVELOPE, NOT THE WIDTH. Refusing 8 and 10 on a
	 * board inside the vendor's OPP envelope refuses a width the hardware
	 * computes correctly; allowing them outside it returns the 33 misses.
	 * charsiu_npu_overlap_ok() already reads exactly that envelope and
	 * already decides whether the two cores may run together, which is the
	 * condition the fault needs -- so the two questions get one answer.
	 *
	 * What is NOT established, and why this stays conservative: nobody
	 * has measured m = 8 at 750 mV with the cores SERIALISED. onedev was
	 * clean there, but onedev is one core and half the draw, so it does not
	 * separate "needs two cores" from "needs the current". Off-envelope
	 * this refuses, which costs a fallback nobody will notice -- the
	 * chunker does not emit 8 or 10 for any prompt length yet measured.
	 */
	if ((m == 8 || m == 10) && !getenv("CHARSIU_NPU_W4_M8") &&
	    !charsiu_npu_overlap_ok(NULL, 0))
		return "int4 at m=8 and m=10 misses row 0 of the n=8192 "
		       "tensors when the NPU rail is below the vendor's OPP";
	return NULL;
}

/* which object a K slice lives in, and where inside it: the split path gives
 * every slice its own object at offset 0, the control puts them all in one. */
static unsigned bin_idx(const struct charsiu_npu *g, unsigned ki)
{
	return g->bin_one ? 0u : ki;
}

static size_t bin_off(const struct charsiu_npu *g, unsigned ki)
{
	return g->bin_one ? (size_t)ki * g->bin_stride : 0;
}

/*
 * CHARSIU_NPU_BIN_CLEAN=1: THE BATCHED PATH CLEANS WHAT IT PACKED AND NO MORE.
 * Off until a board has timed it and read its logits hash.
 *
 * A batched input object is sized for the widest slice and the widest m its
 * bank has held, and the register object for the most tasks, but
 * DRM_ROCKET_FINI_BO cleans the whole object. This is in_flush's DC CVAC over
 * each packed slice's own m rows of K, rounded up to the atom, and over each
 * task's own register stream.
 *
 * What is NOT cleaned is the zeros the packers write from there to the end of
 * the slice: no task is given those addresses, so the device may keep seeing
 * an earlier call's bytes there. The host test holds the device to the
 * addresses in its job; that the silicon stays inside them is for the board.
 */
static int bin_clean_on(void)
{
	static int v = -1;

	if (v < 0) {
#if defined(__aarch64__)
		/* not under the packer's two layout experiments, which put
		 * the same bytes elsewhere in the slice */
		v = charsiu_env_flag("CHARSIU_NPU_BIN_CLEAN", 0) &&
		    !getenv("CHARSIU_A_GRAN") && !getenv("CHARSIU_A_LAYOUT");
#else
		v = 0;
#endif
	}
	return v;
}

/* the bytes of a packed slice a task of mm reads */
static size_t bin_used_bytes(const struct charsiu_matmul *mm, size_t stride)
{
	enum charsiu_dtype eff = charsiu_effective_adtype(mm);
	unsigned atom = charsiu_feature_atom(eff);
	size_t n = (size_t)((mm->k + atom - 1) / atom) * atom * mm->m
		 * (eff == CHARSIU_INT8 ? 1 : 2);

	return n < stride ? n : stride;
}

static int bin_used(const struct charsiu_npu *g, unsigned ki, unsigned mask);

/* hand device d what this call wrote: the K slices in `done` of its input
 * object and the streams of its first nt tasks */
static void bin_flush(struct charsiu_npu *g, unsigned d, unsigned done,
		      unsigned nt)
{
#if defined(__aarch64__)
	/* one object for all slices, or more slices than the masks can say:
	 * the whole objects, as ever */
	if (bin_clean_on() && !g->bin_one && g->bin_nks <= 32) {
		for (unsigned ki = 0; ki < g->bin_nks; ki++)
			if ((done >> ki) & 1u)
				dc_clean(g->bin[d][ki].map, g->bpk_used[d][ki]);
		for (unsigned t = 0; t < nt; t++)
			dc_clean((const char *)g->breg[d].map + (size_t)t * 4096,
				 (size_t)g->tasks[t].regcmd_count * 8);
		dc_done();
		return;
	}
#endif
	(void)nt;
	for (unsigned ki = 0; done && ki < g->bin_nks; ki++)
		if (bin_used(g, ki, done))
			charsiu_bo_fini(g->dev[d], &g->bin[d][ki]);
	charsiu_bo_fini(g->dev[d], &g->breg[d]);
}

/* is this slice's object one the call must list or flush? In the control every
 * slice shares object 0, so object 0 is always both. */
static int bin_used(const struct charsiu_npu *g, unsigned ki, unsigned mask)
{
	return g->bin_one || ki >= 32 || ((mask >> ki) & 1u);
}

static int batch_bufs(struct charsiu_npu *g, unsigned m, unsigned nks,
		      unsigned nslots)
{
	size_t ins, regs;

	/* which bank first: everything below is about the live one */
	if (bank_select(g, m))
		return -1;
	if (g->bm >= m && g->bnks >= nks && g->bnslots >= nslots)
		return 0;
	reuse_keys_drop(g->bin_key, 2);   /* BOs replaced */
	if (m > g->bm)
		g->bm = m;
	if (nks > g->bnks)
		g->bnks = nks;
	if (nslots > g->bnslots)
		g->bnslots = nslots;
	m = g->bm; nks = g->bnks; nslots = g->bnslots;

	/* the f16 packer writes k * 2 bytes a row; int8 writes one */
	g->bin_stride = kmax_wide(g) * m * (g->w4 ? 2 : 1);
	/* THE PAD IS PER SLICE NOW, not once for the whole array: the CBUF
	 * reads past the end of the data it was given, and each slice is now
	 * its own object with its own end. */
	ins = g->bin_one ? g->bin_stride * nks + 4096 : g->bin_stride + 4096;
	regs = (size_t)nslots * 4096;

	/*
	 * TEAR DOWN EVERY DEVICE BEFORE BUILDING ANY, because bin_nks is
	 * ONE number describing BOTH arrays. Freeing and re-allocating device
	 * by device leaves a window where device 0's array is nks long and
	 * device 1's is still the old length, and the free path -- which walks
	 * every device with the single count -- runs off the end of one of
	 * them. calloc zeroes the entries and charsiu_bo_free guards on
	 * !bo->map, so publishing the count before the buffers exist is safe
	 * and a half-built array unwinds correctly.
	 */
	for (unsigned d = 0; d < g->ndev; d++) {
		for (unsigned ki = 0; ki < g->bin_nks; ki++)
			charsiu_bo_free(g->dev[d], &g->bin[d][ki]);
		free(g->bin[d]);
		g->bin[d] = NULL;
		charsiu_bo_free(g->dev[d], &g->breg[d]);
	}
	g->bin_nks = 0;
	for (unsigned d = 0; d < g->ndev; d++) {
		g->bin[d] = calloc(g->bin_one ? 1 : nks, sizeof(*g->bin[d]));
		if (!g->bin[d]) {
			whine(g, "the batch input buffers would not allocate",
			      g->kmax, g->nmax * m);
			g->bm = 0;
			return -1;
		}
	}
	g->bin_nks = g->bin_one ? 1u : nks;
	for (unsigned d = 0; d < g->ndev; d++) {
		int bad = 0;

		for (unsigned ki = 0; ki < g->bin_nks && !bad; ki++)
			bad = charsiu_bo_alloc(g->dev[d], ins, &g->bin[d][ki]);
		if (bad || charsiu_bo_alloc(g->dev[d], regs, &g->breg[d])) {
			fprintf(stderr, "charsiu: the batch buffers wanted "
				"%.1f MB and would not allocate\n",
				(double)(ins * g->bin_nks + regs) / 1e6);
			whine(g, "the batch buffers would not allocate",
			      g->kmax, g->nmax * m);
			g->bm = 0;
			return -1;
		}
	}
	free(g->bscr);
	free(g->bq);
	free(g->bd1);
	g->bscr = malloc(kmax_wide(g) * m * sizeof(*g->bscr));
	g->bq = malloc(kmax_wide(g) * m);
	/*
	 * ONE d1 PER SLOT PER ROW, not one per row. int8's activation scale
	 * is per row AND is recomputed over each K slice's own range, and the
	 * read back happens after every slice has been packed -- so a single
	 * array would hand every slice the last one's scales.
	 */
	g->bd1 = malloc((size_t)nks * m * sizeof(*g->bd1));
	/* and its length, because a deferred read needs its OWN copy: the
	 * sentence above is one scope up as soon as the gather can outlive the
	 * call that packed for it */
	g->bd1_n = (size_t)nks * m;
	if (!g->bscr || !g->bq || !g->bd1) {
		whine(g, "the batch scratch would not allocate", g->kmax, m);
		g->bm = 0;
		return -1;
	}
	return 0;
}

/*
 * THE SEGMENTS HAVE TO ADD UP, and for a while they did not.
 *
 * At m = 32 the four of them came to 451 ms of a 606 ms batched matmul and the
 * other 155 was unnamed -- 26%, four times the fence. Optimising a 44% share
 * while a 26% one has no name is how this tree has been caught before, so
 * `prep` is the fifth: everything from entry to the first packed byte, which
 * is batch_bufs, the output allocation and the memset of Y.
 *
 * AND IT WAS NOT MOSTLY THE PROBE, WHICH IS WHY THE COUNTER EXISTS. The
 * output buffer used to be allocated per tensor on `bout_m < m`, so a sweep
 * that walks m reallocated all 113 of them at every width while a real
 * prefill, whose chunk is one fixed 32, paid it once. It was not the sweep:
 * the counter said 225 allocations and 652 ms at ONE width, 36% of an 1811 ms
 * batched matmul, and that is what sent the buffers into a pool keyed on
 * geometry. It still counts, because a pool that quietly reallocates is the
 * same bug wearing a different name.
 */
void charsiu_npu_batch_gather_split(struct charsiu_npu *g, double *gather,
				    double *packcall, int reset)
{
	*gather = g->bgather_us / 1e3;
	*packcall = g->bpackcall_us / 1e3;
	if (reset)
		g->bgather_us = g->bpackcall_us = 0.0;
}

/*
 * The invalidate half of the fence, and the bytes it covered. Zero unless
 * CHARSIU_FENCE_SPLIT asked for it, and the caller has to say so rather than
 * printing a zero as though the invalidate were free.
 */
/*
 * The fence bucketed by the tensor's width: how long, how many calls, and how
 * much arithmetic each width's dispatches actually did. Returns how many
 * buckets were filled. The caller divides; this only counts.
 */
unsigned charsiu_npu_batch_fence_widths(struct charsiu_npu *g, unsigned *wide,
					double *ms, double *gmac,
					unsigned *calls, unsigned max,
					int reset)
{
	unsigned i, n = g->n_bw < max ? g->n_bw : max;

	for (i = 0; i < n; i++) {
		wide[i] = g->bw[i].n;
		ms[i] = g->bw[i].us / 1e3;
		gmac[i] = (double)g->bw[i].mac / 1e9;
		calls[i] = g->bw[i].calls;
	}
	if (reset)
		g->n_bw = 0;
	return n;
}

void charsiu_npu_batch_fence_split(struct charsiu_npu *g, double *inval,
				   double *gib, unsigned *calls, int reset)
{
	*inval = g->bfinval_us / 1e3;
	*gib = (double)g->bfinval_bytes / (1024.0 * 1024.0 * 1024.0);
	*calls = g->bfinval_n;
	if (reset) {
		g->bfinval_us = 0.0;
		g->bfinval_bytes = 0;
		g->bfinval_n = 0;
	}
}

void charsiu_npu_batch_split(struct charsiu_npu *g, double *pack, double *sub,
			     double *fence, double *read, int reset)
{
	*pack = g->bpack_us / 1e3;
	*sub = g->bsub_us / 1e3;
	*fence = g->bfence_us / 1e3;
	*read = g->bread_us / 1e3;
	if (reset)
		g->bpack_us = g->bsub_us = g->bfence_us = g->bread_us = 0.0;
	/* the wall below has alt's calls in it, so the shares have them too:
	 * without this an int8 layer mix read as half the entry unaccounted */
	if (g->alt) {
		double p, u, f, r;

		charsiu_npu_batch_split(g->alt, &p, &u, &f, &r, reset);
		*pack += p;
		*sub += u;
		*fence += f;
		*read += r;
	}
}

struct charsiu_npu *charsiu_npu_batch_alt(const struct charsiu_npu *g)
{
	return g ? g->alt : NULL;
}

/*
 * Wall clock across every charsiu_npu_matmul call. This is the denominator the
 * five shares are read against; see bwall_us for why the pool's hw_ms is not.
 */
void charsiu_npu_batch_pack_split(struct charsiu_npu *g, double *emit,
				  double *fini, int reset)
{
	*emit = g->bpack_emit_us / 1e3;
	*fini = g->bpack_fini_us / 1e3;
	if (reset)
		g->bpack_emit_us = g->bpack_fini_us = 0.0;
	if (g->alt) {
		double e, f;

		charsiu_npu_batch_pack_split(g->alt, &e, &f, reset);
		*emit += e;
		*fini += f;
	}
}

double charsiu_npu_batch_wall(struct charsiu_npu *g, int reset)
{
	/* alt's calls are inside the main device's callers' clocks too */
	double v = g->bwall_us / 1e3
		 + (g->alt ? charsiu_npu_batch_wall(g->alt, reset) : 0.0);

	if (reset)
		g->bwall_us = 0.0;
	return v;
}

double charsiu_npu_batch_prep(struct charsiu_npu *g, int reset)
{
	double v = g->bprep_us / 1e3
		 + (g->alt ? charsiu_npu_batch_prep(g->alt, reset) : 0.0);

	if (reset)
		g->bprep_us = 0.0;
	return v;
}

/* the tail per channel scale an ungrouped tensor pays; see bscale_us */
double charsiu_npu_batch_scale(struct charsiu_npu *g, int reset)
{
	double v = g->bscale_us / 1e3
		 + (g->alt ? charsiu_npu_batch_scale(g->alt, reset) : 0.0);

	if (reset)
		g->bscale_us = 0.0;
	return v;
}

double charsiu_npu_batch_prewarmed(const struct charsiu_npu *g, unsigned *n)
{
	if (n)
		*n = g ? g->bprewarm_n : 0;
	return g ? g->bprewarm_us / 1e3 : 0.0;
}

double charsiu_npu_batch_alloc(struct charsiu_npu *g, unsigned *n, int reset)
{
	unsigned an = 0;
	double v = g->balloc_us / 1e3
		 + (g->alt ? charsiu_npu_batch_alloc(g->alt, &an, reset) : 0.0);

	if (n)
		*n = g->balloc_n + an;
	if (reset) {
		g->balloc_us = 0.0;
		g->balloc_n = 0;
	}
	return v;
}

/*
 * HISTORY: serialised by default from 2026-08-30 to 2026-09-04, because the
 * overlapped default was wrong 13 runs in 16 -- and the reason turned out to
 * be the board's NPU voltage, see overlap_safe() below, which now decides.
 *
 * phi3 at width 24, sixteen repeats an arm, on a freshly booted board with no
 * NPU timeout anywhere in the round:
 *
 *   default (two cores, overlapped)     13 of 16 WRONG
 *   onedev  (one core)                   0 of 16
 *   serial  (two cores, never at once)   0 of 16
 *
 * The overlap is the fault. Serialising costs a batched projection's
 * parallelism and keeps decode's second core, which CHARSIU_NPU_ONEDEV does
 * not -- decode measured 14.70 tok/s on two cores against 9.71 on one, so
 * giving the core up for the whole process was never an acceptable answer.
 *
 * CHARSIU_NPU_BATCH_PARALLEL=1 puts the overlap back. It exists to price this
 * and to reproduce the fault, NOT as a configuration to run: it is the arm
 * that returns wrong text.
 */

static int batch_serial(void)
{
	static int z = -1;

	if (z < 0) {
		const char *e = getenv("CHARSIU_NPU_BATCH_PARALLEL");

		if (e && *e)
			z = *e == '0';
		else
			z = !overlap_safe(overlap_why, sizeof(overlap_why));
	}
	return z;
}

/* what batch_serial decided and why, for the report */
const char *charsiu_npu_overlap_note(void)
{
	static char note[160];
	const char *e = getenv("CHARSIU_NPU_BATCH_PARALLEL");

	if (e && *e)
		snprintf(note, sizeof(note), "the two cores %s by CHARSIU_NPU_BATCH_PARALLEL=%s",
			 batch_serial() ? "serialised" : "overlapped", e);
	else
		snprintf(note, sizeof(note), "the two cores %s: %s", batch_serial() ?
			 "serialised" : "overlapped", overlap_why);
	return note;
}

/*
 * THE FAULT HAS A WIDTH, and the map so far (phi3, 16 runs a cell,
 * attach-once kernel, 2026-09-03/04, CHARSIU_NPU_BATCH_PARALLEL=1):
 *
 *   full chunks of 24            3 to 15 of 16 WRONG (13 of 16 at KMAX 1024)
 *   full chunks of 22            1 of 16
 *   a TAIL of 24 (62 + 24)       1 of 16
 *   full chunks of 12, 14, 16, 18, 20, 26                    0 of 16 each
 *   full chunks of 28, 32, 42, 48, 56, 58, 62, 64, 72, 74, 80   0 of 16 each
 *   tails of 2, 4, 6, 12, 14, 16, 22, 28, 30                0 of 16 each
 *   m = 8 and m = 10, the dense sweep of 08-30              wrong
 *   24 at KMAX 4096 (one K slice for K = 3072)              0 of 16
 *
 * so the kernel was never the fix (the map is on the attach-once kernel),
 * "m mod 16 in {8, 10}" was a guess the 42/56/58/72/74 row killed, "small
 * full chunks" was the next guess and 12..20 and 26 killed that. There is
 * no width law: bad {8, 10, 22, 24}, clean either side of them, and the
 * fault gets WORSE with more K slices (KMAX 1024) and goes away with fewer
 * (KMAX 4096), which is the one lead the map left. CHARSIU_NPU_PARALLEL_MIN_M=N
 * overlaps the two cores for a call of m >= N rows and serialises below
 * it; 0, the default, never overlaps.
 *
 * 28 IS PRICED AND NOT SHIPPED. With N = 28 phase 2 was 9 of 9 identical
 * and phase 7 read TTFT 833/1218/3948/2905 ms against the serial default's
 * 1037/1565/5073/3604 (Qwen3/TinyLLAMA/Phi3/Gemma4): a fifth off the prompt.
 * What holds it back is the evidence, not the number: every width of 28 or
 * more is clean at 16 runs, on ONE model, and 16 clean runs bound a fault
 * rate at about one in six -- width 22 fails one in sixteen. A default that
 * returns wrong text one prompt in fifty is not a default. The element
 * probe (board_overlap_slots.sh) is what turns this into a mechanism, and a
 * mechanism is what makes 28 (or any N) safe rather than unobserved.
 *
 * AND THE ELEMENT PROBE HAS RUN. 2026-09-04 21:37, phi3, width 24, KMAX
 * 2048, 225 tensors a pass:
 *
 *   serial 1      5400 of 5400   worst 1.61e-04   0 MISS   4.24x   fence 409 ms
 *   parallel 1-4  5400 of 5400   worst 1.61e-04   0 MISS   5.7x    fence 164 ms
 *
 * Four overlapped passes, 21600 rows, not one wrong number -- at the width
 * whose TEXT is wrong 3 to 15 times in 16. The overlap engaged: the fence is
 * exactly what overlapping the cores cuts and it collapsed 409 to 164 ms while
 * the pass got a third faster, which is a behavioural signature rather than a
 * flag that was set.
 *
 * So "two cores stepping on row 0 of a wide output" is earned for m = 8 and
 * m = 10, where this same probe catches 33 misses, and is NOT earned for 22
 * and 24. --batch-probe never runs a norm, a rope table or a cache offset, so
 * a fault outside the matmul is invisible to it by construction -- which is
 * now the shape of what is left to find, and where the next round looks.
 * Speculative passes at m = 4 or 6 stay serial under any N above 6.
 */
static unsigned parallel_min_m(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_PARALLEL_MIN_M");

		v = e ? atoi(e) : 0;
		if (v < 0)
			v = 0;
	}
	return (unsigned)v;
}

/*
 * CHARSIU_NPU_SUBMIT_FIRST=1 submits device 1 before device 0 in a batched
 * call. rocket puts a job on the least loaded core, so the device submitted
 * first lands on core 0 and the second on core 1 whenever both are idle; the
 * probe that found the wrong word always in DEVICE 1's slice cannot tell the
 * fd from the physical core without this. With CHARSIU_CBUF_SWAP it separates
 * fd, core and CBUF window in three runs.
 */
static int submit_first(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_SUBMIT_FIRST");

		v = e ? atoi(e) == 1 : 0;
	}
	return v;
}

/* serialise the two cores for a call of m rows? */
static int batch_serial_for(unsigned m)
{
	if (!batch_serial())
		return 0;               /* CHARSIU_NPU_BATCH_PARALLEL=1: never */
	return !(parallel_min_m() && m >= parallel_min_m());
}

/*
 * THE SERIAL PAIR, PIPELINED ON THE CPU SIDE. CHARSIU_NPU_MM_PIPE=0 is the
 * old order.
 *
 * Serialised (batch_serial_for), a batched call used to run strictly in
 * series: pack d0 | hw d0 | pack d1 | hw d1 | read d0 | read d1 | scale.
 * The guard is about the two CORES never computing at the same time, and
 * says nothing about the CPU, so with this on it runs
 *
 *   pack d0 | hw d0              | hw d1                    |
 *           | pack d1 (CPU)      | read d0, scale d0-only   | read d1 | scale
 *
 * and device 1 is still not submitted until device 0's fence has returned.
 * Every read is the same batch_read_device on the same buffer with the same
 * first-write flags, in the same ascending device order, so the sums are the
 * same sums: this moves WHEN a read runs, never what it adds or in what
 * order. CHARSIU_NPU_SUBMIT_FIRST=1 reverses the submit order and would put
 * device 1's read before device 0's, so it keeps the old order.
 */
static int mm_pipe(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_MM_PIPE", 1);
	return v;
}

static int mm_pipe_for(const struct charsiu_npu *g, unsigned m)
{
	return g->ndev == 2 && batch_serial_for(m) && !submit_first() &&
	       mm_pipe();
}

/* CHARSIU_NPU_PACK_GATHER=1: gather every K slice into scratch before packing,
 * which is what this did before the stride, and the control for measuring it */
static int pack_gather(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_PACK_GATHER");

		v = e && *e != '0';
	}
	return v;
}

static int batch_zero(void)
{
	static int z = -1;

	if (z < 0) {
		const char *e = getenv("CHARSIU_NPU_BATCH_ZERO");

		z = e && *e != '0';
	}
	return z;
}

/*
 * THE OUTPUT BUFFER FOR ONE TENSOR, OUT OF THE POOL.
 *
 * The key is (widest slice, slots on the busier device), which is everything
 * the size depends on except m -- see the comment on struct npu_outbuf for what
 * that collapses to on a real model, and for why one buffer for everything is
 * the wrong answer to the same question.
 *
 * IT NEVER SHRINKS, and it did not before either: the per tensor version grew
 * on `bout_m < m` and kept whatever it had, so a prefill that runs 32, 32, 32,
 * 14 reallocates nothing on the short last chunk. What is new is that the 14
 * row chunk of ffn_gate and the 14 row chunk of ffn_up are now the SAME buffer,
 * because they are the same geometry, so neither of them allocates at all.
 *
 * GIVE THE OLD ONE BACK FIRST. charsiu_bo_alloc overwrites the handle and
 * the mapping in place, so widening leaked both -- an mmap, a GEM handle and
 * its IOVA, per tensor per device, every time m grew. The probe sweeps 2, 4, 8,
 * 16, 32, 48, 64, 80 over 113 tensors on two devices, and that was about 840 MB
 * of IOVA thrown away in one run, on top of 620 MB of weights, against a 32 bit
 * window the batched path narrows addresses into without checking. A pool of
 * four buffers makes the same sweep cost four widenings a step instead of 113,
 * but the free is still what keeps it honest.
 *
 * A BUFFER THAT WAS NEVER ALLOCATED HAS TO BE SAFE TO FREE, which is why the
 * pool is zeroed as it grows: charsiu_bo_free returns immediately on a NULL
 * map, and every path into the allocation below frees before it allocates.
 */
static struct npu_outbuf *batch_outbuf_t(struct charsiu_npu *g, unsigned wide,
					 unsigned slots, unsigned m,
					 unsigned tile);

static struct npu_outbuf *batch_outbuf(struct charsiu_npu *g, unsigned wide,
				       unsigned slots, unsigned m)
{
	return batch_outbuf_t(g, wide, slots, m, 0);
}

static struct npu_outbuf *batch_outbuf_t(struct charsiu_npu *g, unsigned wide,
					 unsigned slots, unsigned m,
					 unsigned tile)
{
	struct npu_outbuf *ob = NULL;
	double ta;
	size_t want;

	/*
	 * AND NOT ONE THAT STILL OWES A GATHER. gate and up are the same
	 * shape, so they land on the same entry -- which is exactly the pair
	 * whose overlap this is for. Skipping a pending entry makes the second
	 * one allocate its own rather than flushing the first before it has
	 * even submitted, which would be the whole saving given back.
	 */
	for (unsigned i = 0; i < g->n_obuf; i++)
		if (g->obuf[i].wide == wide && g->obuf[i].slots == slots &&
		    g->obuf[i].small == is_small_m(m) &&
		    g->obuf[i].tile == tile &&
		    !g->obuf[i].pending) {
			ob = &g->obuf[i];
			break;
		}
	if (!ob) {
		if (g->n_obuf == g->obuf_cap) {
			unsigned cap = g->obuf_cap ? g->obuf_cap * 2 : 8;
			struct npu_outbuf *t2 = realloc(g->obuf,
						(size_t)cap * sizeof(*t2));

			if (!t2) {
				whine(g, "the batched output pool would not grow",
				      wide, m);
				return NULL;
			}
			memset(t2 + g->obuf_cap, 0,
			       (size_t)(cap - g->obuf_cap) * sizeof(*t2));
			g->obuf = t2;
			g->obuf_cap = cap;
		}
		ob = &g->obuf[g->n_obuf++];
		ob->wide = wide;
		ob->slots = slots;
		ob->small = is_small_m(m);
		ob->tile = tile;
	}
	/*
	 * WAIT FOR ANYTHING STILL WRITING IT BEFORE HANDING IT ON.
	 *
	 * The normal path submits, fences and reads inside one call, so the
	 * hardware has finished with the buffer long before this function can be
	 * asked for it again -- there is no thread here and no second tensor in
	 * flight. The paths that are NOT normal are the ones that matter: an
	 * empty register stream on device 1 returns after device 0 has already
	 * been submitted, and the read order table failing to allocate returns
	 * between the two fences. Per tensor those left a job writing a buffer
	 * that only the same tensor could reach, and its next call fenced it.
	 * Shared, the next tensor of the same shape is a different caller, and
	 * it would submit over the top of a job that is still running.
	 *
	 * One prep is the whole of the fix -- it is a dma_resv wait -- and the
	 * fini hands ownership back so the next submit is reading a coherent
	 * buffer. It costs nothing in the normal path, where `busy` is cleared
	 * by the fence that was going to happen anyway.
	 */
	if (ob->busy) {
		for (unsigned d = 0; d < g->ndev; d++)
			if (ob->busy & (1u << d)) {
				charsiu_bo_prep(g->dev[d], &ob->bo[d], 2000000000);
				charsiu_bo_fini(g->dev[d], &ob->bo[d]);
			}
		ob->busy = 0;
	}
	if (ob->m >= m)
		return ob;

	ta = now_us();
	want = (size_t)wide * m * 4 * slots + 4096;
	for (unsigned d = 0; d < g->ndev; d++) {
		charsiu_bo_free(g->dev[d], &ob->bo[d]);
		if (charsiu_bo_alloc(g->dev[d], want, &ob->bo[d])) {
			whine(g, "the batched output would not allocate",
			      wide, m);
			ob->m = 0;
			return NULL;
		}
	}
	ob->m = m;
	g->balloc_us += now_us() - ta;
	g->balloc_n++;
	return ob;
}

/*
 * THE FENCE, AND THE PRICE OF THE INVALIDATE THAT RIDES ON IT.
 *
 * Every caller wants the same two things -- wait for the job, then own the
 * bytes -- and the driver gives them one ioctl that does both, so the only way
 * to tell them apart is to ask for the second one twice. The first call here is
 * the real fence and its time is charged where it always was. The second, under
 * the probe, has nothing left to wait for: dma_resv_wait_timeout returns at
 * once on a signalled fence, and what is left is dma_sync_sgtable_for_cpu over
 * the whole buffer plus one ioctl. That is the invalidate, priced by itself.
 *
 * THE PROBE PERTURBS THE READ, NOT THE FENCE. Invalidating a second time
 * leaves the lines cold that the gather is about to touch, so `read` gets
 * slower while the probe is on. The number this helper exists to produce -- the
 * first prep's own microseconds -- is untouched by it, which is the reason the
 * second call goes after the first rather than the measurement going anywhere
 * near it.
 */
/* the arithmetic this device's slots do for one call: sum over its slots of
 * m * k_slice * n_slice, which is what the fence for that device covers */
static uint64_t mac_for_dev(struct charsiu_npu *g, const struct npu_entry *e,
			    unsigned d, unsigned m)
{
	uint64_t mac = 0;
	unsigned i;

	for (i = 0; i < e->count; i++) {
		const struct npu_slot *s = &g->slot[e->first + i];

		if (s->di == d)
			mac += (uint64_t)m * s->job.mm.k * s->job.mm.n;
	}
	return mac;
}

static void fence_width(struct charsiu_npu *g, unsigned wide, double us,
			uint64_t mac)
{
	unsigned i;

	for (i = 0; i < g->n_bw; i++)
		if (g->bw[i].n == wide)
			break;
	if (i == g->n_bw) {
		if (g->n_bw == sizeof(g->bw) / sizeof(g->bw[0]))
			return;         /* more widths than room: do not guess */
		g->bw[i].n = wide;
		g->bw[i].us = 0.0;
		g->bw[i].mac = 0;
		g->bw[i].calls = 0;
		g->n_bw++;
	}
	g->bw[i].us += us;
	g->bw[i].mac += mac;
	g->bw[i].calls++;
}

static double fence_bo(struct charsiu_npu *g, unsigned d, struct charsiu_bo *bo)
{
	static int split = -1;
	double t0, waited;

	t0 = now_us();
	charsiu_bo_prep(g->dev[d], bo, 2000000000);
	waited = now_us() - t0;
	g->bfence_us += waited;

	if (split < 0) {
		const char *e = getenv("CHARSIU_FENCE_SPLIT");

		split = e ? atoi(e) : 0;
	}
	if (!split)
		return waited;
	t0 = now_us();
	charsiu_bo_prep(g->dev[d], bo, 2000000000);
	g->bfinval_us += now_us() - t0;
	g->bfinval_bytes += bo->size;
	g->bfinval_n++;
	return waited;
}

/*
 * ONE ROW IS A UNIT OF WORK, AND THE READ BACK NEVER USED THAT. Reading the
 * accumulators is 26% of a batched matmul measured across eight models on the
 * board -- 11.0 s of Phi-3.5's 33.8 s -- and it ran on one core while the pool
 * that llama_state_new starts sat idle. Before this, npudev.c contained exactly
 * one charsiu_parallel_for, on the weight pack at staging, and none on either
 * of the two hot batched loops.
 *
 * Rows are safe to split and slices are not: for a fixed slot every row writes
 * Y + r * n + s->n0, which is disjoint, while two K slices of the SAME slot
 * accumulate into the same elements and must stay ordered. So the slice loop
 * stays serial and the rows inside it go wide.
 *
 * firstw IS INVARIANT ACROSS THE ROWS and has to be, which is why it is
 * passed in rather than recomputed here. g->bseen is only set after the whole
 * row loop, so every row of a slot sees the same flag; reading it per row from
 * threads would add a race on top of a correctness bug.
 *
 * THE BODY BELOW IS THE ORIGINAL LOOP BODY VERBATIM, indentation included.
 * It is macro heavy, and the #undef block at its end is why: re-indenting it
 * broke the directives, and so did closing the function on the same line as
 * the last one.
 *
 * AND THE POOL LOST. Measured on the board over eight models, the whole
 * prefill got 5% to 18% SLOWER and the read share went from about 26% to about
 * 46% -- the read itself exactly doubled, on every model. The text is identical
 * in both arms, so the split is correct; it is the granularity that is wrong.
 *
 *     model            serial      pooled
 *     Phi-3.5-mini     97973 ms   109269 ms   +11.5%
 *     Qwen2.5-1.5B     44997 ms    53276 ms   +18.4%
 *     Qwen3-0.6B       40233 ms    42273 ms    +5.1%
 *     SmolLM2-1.7B     52831 ms    57827 ms    +9.5%
 *     SmolLM2-135M     15138 ms    16497 ms    +9.0%
 *     gemma-3-1b       26033 ms    30498 ms   +17.2%
 *     gemma-4-E2B      72244 ms    85228 ms   +18.0%
 *     tinyllama        41346 ms    47722 ms   +15.4%
 *
 * Two reasons, and both are about the size of the unit rather than the code:
 *
 *   - ONE DISPATCH PER SLICE. A dispatch is a broadcast, eight wakeups and two
 *     rounds of mutex, and the work it fans out is m = 32 rows of one slice --
 *     a few hundred microseconds. The pool costs more than that.
 *   - AN EVEN SPLIT OVER UNEVEN CORES. RK3576 is four A72 and four A53,
 *     sysconf gives 8, cpus_pin only acts if CHARSIU_CPUS is set, and the
 *     barrier waits for the A53s.
 *
 * Hoisting the dispatch out of the slice loop was the obvious next move and
 * the arithmetic does not support it: it multiplies the work per dispatch by
 * the slice count, about three, against an overhead that is already larger
 * than the work. Whisper and the vision tower got 3.3x from this same pool
 * because their ranges are whole tensors, not 32 rows.
 *
 * The read is m * n * ks, and ks is the number of K slices -- so the way to
 * make it smaller is fewer, wider slices, not more cores. That is KMAX, which
 * was measured 37% slower once and attributed to the index deal that has since
 * been fixed, and has not been re-measured against the deal that replaced it.
 */
/*
 * WHAT THE FIRST K SLICE OF A RANGE IS ADDED TO, and why it is not assigned.
 *
 * charsiu_npu_matvec clears its accumulator and adds every slice to it, so
 * its first slice lands as 0.0f + v, which is v except that -0 becomes +0
 * (and its accumulator is never -0 after that). The batched gather used to
 * ASSIGN the first slice and so kept a -0 the m = 1 path never produces.
 * Adding to +0 is the m = 1 arithmetic exactly. CHARSIU_NPU_GATHER_OLD=1
 * returns -0, and -0.0f + v is v bit for bit, so the old assign is back
 * without a second copy of every loop. One add an element of the first
 * slice only; the loops are bound by the scattered reads, not by adds.
 */
static inline float first_zero(const struct charsiu_npu *g)
{
	return g->gather_old ? -0.0f : 0.0f;
}

struct read_rows {
	struct charsiu_npu *g;
	const struct npu_entry *e;
	const struct npu_slot *s;
	const float *fo;
	const int32_t *io;
	float *Y;
	unsigned m, sn, ki;
	int grp, firstw;
	/* the last K slice of this range: y = (y + v) * ts[j] */
	int lastw;
	const float *ts;	/* e->t->scale + s->n0 when lastw */
};

/*
 * TWO ROWS OFF ONE LINE: rows 2h and 2h+1 of a channel quad sit at index and
 * index+4, 32 bytes of the same line. One read stream, two write streams.
 * The four-row form below lost 2.3x on the board to its four write streams;
 * whether two is on the right side of the A72's store buffer is a board
 * question, and CHARSIU_NPU_READ4=2 asks it. Same arithmetic per element.
 */
static int read_rows2(struct read_rows *c, uint64_t r0, uint64_t nr)
{
	struct charsiu_npu *g = c->g;
	const struct npu_entry *e = c->e;
	const struct npu_slot *s = c->s;
	const float *fo = c->fo;
	float *Y = c->Y;
	unsigned sn = c->sn, n4 = sn / 4, j;
	int firstw = c->firstw;
	const float z0 = first_zero(g);
	const float *sc = w4_for(g, e->t) && c->grp ? s->sc : NULL;

	if (g->read4 != 2 || !w4_for(g, e->t) || !g->bmap2 || r0 % 2 || nr % 2)
		return 0;
	for (unsigned r = (unsigned)r0; r < (unsigned)(r0 + nr); r += 2) {
		const uint32_t *mp = g->bmap + (size_t)r * g->bmap_n4;
		float *y0 = Y + (size_t)r * e->t->n + s->n0;
		float *y1 = y0 + e->t->n;

		/*
		 * THE LAST SLICE CARRIES THE TAIL SCALE: the same add the
		 * branch below does, then the same multiply tail_scale_rows
		 * would have done on the stored value, in that order and
		 * rounded at each step. Ungrouped only (sc is NULL), so the
		 * plain branch's `fp * 1.0f` is fp exactly.
		 */
		if (c->lastw && !sc) {
			const float *ts = c->ts;

			for (j = 0; j < n4; j++) {
				const float *fp = fo + mp[j];
				unsigned q = j * 4;

				if (firstw) {
					y0[q + 0] = (z0 + fp[0]) * ts[q + 0];
					y0[q + 1] = (z0 + fp[1]) * ts[q + 1];
					y0[q + 2] = (z0 + fp[2]) * ts[q + 2];
					y0[q + 3] = (z0 + fp[3]) * ts[q + 3];
					y1[q + 0] = (z0 + fp[4]) * ts[q + 0];
					y1[q + 1] = (z0 + fp[5]) * ts[q + 1];
					y1[q + 2] = (z0 + fp[6]) * ts[q + 2];
					y1[q + 3] = (z0 + fp[7]) * ts[q + 3];
				} else {
					y0[q + 0] = (y0[q + 0] + fp[0]) * ts[q + 0];
					y0[q + 1] = (y0[q + 1] + fp[1]) * ts[q + 1];
					y0[q + 2] = (y0[q + 2] + fp[2]) * ts[q + 2];
					y0[q + 3] = (y0[q + 3] + fp[3]) * ts[q + 3];
					y1[q + 0] = (y1[q + 0] + fp[4]) * ts[q + 0];
					y1[q + 1] = (y1[q + 1] + fp[5]) * ts[q + 1];
					y1[q + 2] = (y1[q + 2] + fp[6]) * ts[q + 2];
					y1[q + 3] = (y1[q + 3] + fp[7]) * ts[q + 3];
				}
			}
			for (j = n4 * 4; j < sn; j++) {
				unsigned base = mp[j / 4] + j % 4;
				float v0 = fo[base], v1 = fo[base + 4];

				if (firstw) {
					y0[j] = (z0 + v0) * ts[j];
					y1[j] = (z0 + v1) * ts[j];
				} else {
					y0[j] = (y0[j] + v0) * ts[j];
					y1[j] = (y1[j] + v1) * ts[j];
				}
			}
			continue;
		}

#define ROW2(OP, S0, S1, S2, S3)                                             \
		for (j = 0; j < n4; j++) {                                   \
			const float *fp = fo + mp[j];                        \
			unsigned q = j * 4;                                  \
			y0[q + 0] OP fp[0] * S0; y0[q + 1] OP fp[1] * S1;    \
			y0[q + 2] OP fp[2] * S2; y0[q + 3] OP fp[3] * S3;    \
			y1[q + 0] OP fp[4] * S0; y1[q + 1] OP fp[5] * S1;    \
			y1[q + 2] OP fp[6] * S2; y1[q + 3] OP fp[7] * S3;    \
		}
		if (sc) {
			if (firstw) { ROW2(= z0 +, sc[j * 4], sc[j * 4 + 1], sc[j * 4 + 2], sc[j * 4 + 3]) }
			else        { ROW2(+=, sc[j * 4], sc[j * 4 + 1], sc[j * 4 + 2], sc[j * 4 + 3]) }
		} else {
			if (firstw) { ROW2(= z0 +, 1.0f, 1.0f, 1.0f, 1.0f) }
			else        { ROW2(+=, 1.0f, 1.0f, 1.0f, 1.0f) }
		}
#undef ROW2
		for (j = n4 * 4; j < sn; j++) {
			unsigned base = mp[j / 4] + j % 4;
			float s0 = sc ? sc[j] : 1.0f;
			float v0 = fo[base] * s0, v1 = fo[base + 4] * s0;

			if (firstw) { y0[j] = z0 + v0; y1[j] = z0 + v1; }
			else        { y0[j] += v0; y1[j] += v1; }
		}
	}
	return 1;
}

/*
 * FOUR ROWS OFF ONE LINE, and why the last attempt at this loop was wrong
 * about where the time went.
 *
 * The comment inside read_rows below reasons that a 16-byte run out of a
 * 64-byte line costs the DRAM four times the surface. It does not: the other
 * three quarters of that line are rows r+1, r+2 and r+3 of the SAME channel
 * quad -- index, +4, +8, +12 in the w4a16 layout -- and the row-at-a-time
 * loop comes back for them on the next three row passes, a working set of
 * n/4 lines apart, which the L2 keeps. What it pays is one L2 round trip per
 * row per line instead of one per line, four times the load instructions and
 * four times the table reads.
 *
 * Measured on the host with tools/bench_gather, byte for byte the same Y:
 * walking the surface in order and scattering into Y, the fix that comment
 * proposes, is 4 to 10 times SLOWER (the scatter side gets the partial lines
 * and the TLB); taking the four rows off each line once is 1.4 to 2.2 times
 * faster at every shape from m = 32 by 1024 to m = 80 by 8192. The board is
 * the one that prices it -- the board is where a NEON form of the row loop
 * moved nothing -- and CHARSIU_NPU_READ4=0 is the row-at-a-time control.
 *
 * The premise is checked on the table when it is built (g->bmap4), the
 * arithmetic per element is the row loop's exactly (multiply, then assign
 * or add), and anything this cannot take -- int8, a width that is not a
 * multiple of four, a pooled range that is not four aligned -- goes through
 * the row loop unchanged.
 */
static int read_rows4(struct read_rows *c, uint64_t r0, uint64_t nr)
{
	struct charsiu_npu *g = c->g;
	const struct npu_entry *e = c->e;
	const struct npu_slot *s = c->s;
	const float *fo = c->fo;
	float *Y = c->Y;
	unsigned sn = c->sn, n4 = sn / 4, j;
	int firstw = c->firstw;
	const float z0 = first_zero(g);
	const float *sc = w4_for(g, e->t) && c->grp ? s->sc : NULL;

	if (g->read4 != 4 || !w4_for(g, e->t) || !g->bmap4 || r0 % 4 || nr % 4)
		return 0;
	/* the four row form has no fused tail; the row loop has one */
	if (c->lastw)
		return 0;
	for (unsigned r = (unsigned)r0; r < (unsigned)(r0 + nr); r += 4) {
		const uint32_t *mp = g->bmap + (size_t)r * g->bmap_n4;
		float *y0 = Y + (size_t)r * e->t->n + s->n0;
		float *y1 = y0 + e->t->n, *y2 = y1 + e->t->n, *y3 = y2 + e->t->n;

#define ROW4(OP, S0, S1, S2, S3)                                             \
		for (j = 0; j < n4; j++) {                                   \
			const float *fp = fo + mp[j];                        \
			unsigned q = j * 4;                                  \
			y0[q + 0] OP fp[0]  * S0; y0[q + 1] OP fp[1]  * S1;  \
			y0[q + 2] OP fp[2]  * S2; y0[q + 3] OP fp[3]  * S3;  \
			y1[q + 0] OP fp[4]  * S0; y1[q + 1] OP fp[5]  * S1;  \
			y1[q + 2] OP fp[6]  * S2; y1[q + 3] OP fp[7]  * S3;  \
			y2[q + 0] OP fp[8]  * S0; y2[q + 1] OP fp[9]  * S1;  \
			y2[q + 2] OP fp[10] * S2; y2[q + 3] OP fp[11] * S3;  \
			y3[q + 0] OP fp[12] * S0; y3[q + 1] OP fp[13] * S1;  \
			y3[q + 2] OP fp[14] * S2; y3[q + 3] OP fp[15] * S3;  \
		}
		if (sc) {
			if (firstw) { ROW4(= z0 +, sc[j * 4], sc[j * 4 + 1], sc[j * 4 + 2], sc[j * 4 + 3]) }
			else        { ROW4(+=, sc[j * 4], sc[j * 4 + 1], sc[j * 4 + 2], sc[j * 4 + 3]) }
		} else {
			if (firstw) { ROW4(= z0 +, 1.0f, 1.0f, 1.0f, 1.0f) }
			else        { ROW4(+=, 1.0f, 1.0f, 1.0f, 1.0f) }
		}
#undef ROW4
		/* the tail past the last whole quad, per row, as the row loop does */
		for (j = n4 * 4; j < sn; j++) {
			unsigned base = mp[j / 4] + j % 4;
			float s0 = sc ? sc[j] : 1.0f;
			float v0 = fo[base] * s0, v1 = fo[base + 4] * s0,
			      v2 = fo[base + 8] * s0, v3 = fo[base + 12] * s0;

			if (firstw) { y0[j] = z0 + v0; y1[j] = z0 + v1; y2[j] = z0 + v2; y3[j] = z0 + v3; }
			else        { y0[j] += v0; y1[j] += v1; y2[j] += v2; y3[j] += v3; }
		}
	}
	return 1;
}

/*
 * THE PACKER ON THE POOL, SPLIT BY GROUPS.
 *
 * The entry split put 1.20 ms a row in the pack on Llama-3.2-1B and 1.62 on
 * Qwen3-0.6B, and splitting THAT said the packer call is 0.61 and 1.11 of it
 * -- the largest piece, and on Qwen3 the largest piece of the whole entry.
 * The packer has been NEON since the width work; it has never been on more
 * than one core.
 *
 * BY GROUPS AND NOT BY ROWS. The packer walks groups of 8 k outermost
 * because the destination is a cold write back mapping -- PREP_BO invalidates
 * it immediately before -- and rows outermost measured 6.87 GB/s against
 * 24.57 on a cold buffer. A row split would hand every thread the slow order.
 * A group owns m * 16 contiguous bytes and no other group touches them.
 *
 * tests/pack_groups.c walks 707 shapes and splits, byte for byte against the
 * whole buffer entry, including uneven splits, a source stride wider than k,
 * and a k that is not a multiple of the atom.
 */
/*
 * ONE PASS OVER Y FOR ALL THE K SLICES A DEVICE HOLDS.
 *
 * The read is the largest piece of a batched matmul on this model -- 2.27 ms
 * of a 7.75 ms row -- and the note in read_rows already worked out why and
 * what would fix it: "the gather moves about 403 MB at m = 32 and 1007 at
 * m = 80 -- Y once per K slice, read and written ... it was never instruction
 * bound ... the only lever left is fewer BYTES."
 *
 * A K slice is a partial sum. Every slice of one output range accumulates into
 * the same columns of Y, so with s slices Y is read and written s times. This
 * sums them in one pass and touches Y once. On Llama-3.2-1B the counters say
 * 2240 slot reads over 1568 (device, range) pairs, so 672 round trips of
 * m * sn * 4 bytes each way go away.
 *
 * BIT EXACT, AND THAT IS THE WHOLE DESIGN. The unfused path computes
 * y = c0, then y += c1, then y += c2, each rounding to float. This computes
 * v = c0; v += c1; v += c2 in a float accumulator and stores once -- the same
 * additions in the same order with the same rounding. A double accumulator
 * would be more accurate and would NOT be this, so it is not used.
 *
 * OFF, AND THE BOARD SAID SO. Fusing trades s sequential Y round trips for
 * s scattered source streams live at once, and this loop is already bandwidth
 * bound with a 4x line amplification from 16 byte runs. The scattered side
 * costs more. Three pairs a model, alternating, governor pinned:
 *
 *     Llama-3.2-1B   plain 4070, 4062, 4082 ms   fused 4195, 4121, 4179
 *     Qwen3-0.6B     plain 12200, 12313, 12195   fused 12376, 12218, 12175
 *
 * 2.3% SLOWER on the first and flat on the second, and the entry split agrees:
 * read 2.24 -> 2.41 ms a row. It stays behind CHARSIU_NPU_READ_FUSE because
 * the code is correct and the next person to have this idea should be able to
 * run it rather than write it again.
 *
 * WITH READ4 -- whole lines, four rows at a time, measured 2.3x slower on
 * eight models -- that is BOTH of the levers read_rows' own note proposed for
 * getting the byte count down, and both are now measured. The read is at its
 * floor for this accumulator layout.
 *
 * AND THE FIRST CUT OF THIS WAS WRONG IN A WAY THE DERIVATION COULD NOT
 * SEE. Its commit said "bit exact by construction" about the ORDER OF THE
 * ADDITIONS and never checked the OPERANDS: a slot's scale is
 * t->scale[(n0 + j) * ng + k0 / kgroup], so every K slice has its own, and the
 * loop used the first slice's for all of them. Llama printed
 * "000alivherherher" and Qwen3 counted 251, 254, 256 for 257, 258, 259.
 * Neither faulted.
 */
struct read_fused {
	struct charsiu_npu *g;
	const struct npu_entry *e;
	const struct npu_slot *s0;      /* the first slice: n0, sn, the shape */
	const float *fo[8];
	/*
	 * ONE SCALE VECTOR PER SLICE, AND THE BOARD IS WHY THIS IS HERE.
	 *
	 * The first cut used the first slice's s->sc for all of them and its
	 * commit message said "bit exact by construction". It was not: the
	 * derivation was about the ORDER OF THE ADDITIONS and never checked
	 * the OPERANDS. A slot's scale is built as
	 *     s->sc[j] = t->scale[(n0 + j) * ng + k0 / kgroup]
	 * so it depends on the slice's own k0, and every K slice has a
	 * different one. Llama came back "000alivherherher" and Qwen3 counted
	 * 251, 254, 256 where it should have counted 257, 258, 259.
	 */
	const float *sc[8];
	unsigned ki[8], ns;
	float *Y;
	unsigned m, sn;
	int grp, firstw;
};

static void read_fused_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	struct read_fused *c = ctx;
	struct charsiu_npu *g = c->g;
	const struct npu_entry *e = c->e;
	unsigned sn = c->sn, n4 = sn / 4, j, t;
	int firstw = c->firstw;
	const float z0 = first_zero(g);

	for (unsigned r = (unsigned)r0; r < (unsigned)(r0 + nr); r++) {
		const uint32_t *mp = g->bmap + (size_t)r * g->bmap_n4;
		float *yr = c->Y + (size_t)r * e->t->n + c->s0->n0;

		for (j = 0; j < n4; j++) {
			float v0, v1, v2, v3;

			if (w4_for(g, e->t) && c->grp) {
				const float *fp = c->fo[0] + mp[j];
				const float *cp = c->sc[0] + j * 4;

				v0 = fp[0] * cp[0]; v1 = fp[1] * cp[1];
				v2 = fp[2] * cp[2]; v3 = fp[3] * cp[3];
				for (t = 1; t < c->ns; t++) {
					fp = c->fo[t] + mp[j];
					cp = c->sc[t] + j * 4;
					v0 += fp[0] * cp[0]; v1 += fp[1] * cp[1];
					v2 += fp[2] * cp[2]; v3 += fp[3] * cp[3];
				}
			} else if (w4_for(g, e->t)) {
				const float *fp = c->fo[0] + mp[j];

				v0 = fp[0]; v1 = fp[1]; v2 = fp[2]; v3 = fp[3];
				for (t = 1; t < c->ns; t++) {
					fp = c->fo[t] + mp[j];
					v0 += fp[0]; v1 += fp[1];
					v2 += fp[2]; v3 += fp[3];
				}
			} else {
				const int32_t *ip = (const int32_t *)c->fo[0]
						  + mp[j];
				float d1 = g->bd1[(size_t)c->ki[0] * c->m + r];

				v0 = (float)ip[0] * d1; v1 = (float)ip[1] * d1;
				v2 = (float)ip[2] * d1; v3 = (float)ip[3] * d1;
				for (t = 1; t < c->ns; t++) {
					ip = (const int32_t *)c->fo[t] + mp[j];
					d1 = g->bd1[(size_t)c->ki[t] * c->m + r];
					v0 += (float)ip[0] * d1;
					v1 += (float)ip[1] * d1;
					v2 += (float)ip[2] * d1;
					v3 += (float)ip[3] * d1;
				}
			}
			if (firstw) {
				yr[j * 4 + 0] = z0 + v0; yr[j * 4 + 1] = z0 + v1;
				yr[j * 4 + 2] = z0 + v2; yr[j * 4 + 3] = z0 + v3;
			} else {
				yr[j * 4 + 0] += v0; yr[j * 4 + 1] += v1;
				yr[j * 4 + 2] += v2; yr[j * 4 + 3] += v3;
			}
		}
		/* the tail a slice's width leaves over, the same way */
		for (j = n4 * 4; j < sn; j++) {
			float v = 0.0f;

			for (t = 0; t < c->ns; t++) {
				float u;

				if (w4_for(g, e->t) && c->grp)
					u = c->fo[t][mp[j / 4] + j % 4]
					  * c->sc[t][j];
				else if (w4_for(g, e->t))
					u = c->fo[t][mp[j / 4] + j % 4];
				else
					u = (float)((const int32_t *)c->fo[t])
						[mp[j / 4] + j % 4]
					  * g->bd1[(size_t)c->ki[t] * c->m + r];
				v = t ? v + u : u;
			}
			if (firstw)
				yr[j] = z0 + v;
			else
				yr[j] += v;
		}
	}
}

/*
 * CHARSIU_NPU_PACK2, THE SECOND ACTIVATION PACK. Default on; =0 is the pack
 * exactly as it was. The three parts have their own controls so one binary
 * can price each in one session (the board drifts between sessions):
 *
 *   CHARSIU_NPU_PACK2_COPY=0    the second device packs X again
 *   CHARSIU_NPU_PACK2_DIRECT=0  a cut tensor's slice is gathered into bscr
 *   CHARSIU_NPU_PACK2_ROWS=0    the pool splits the packer by groups
 *
 * Every one of them writes the same bytes into the input object; see
 * batch_pack_slice and tests/pack2.c.
 *
 * WHY THE OLD PACK MOVED 0.3 GB/s. Not the ioctls and not the pool: on the
 * CM5's A72 the integer fp16 converter alone tops out at 1.34 GB/s of halves
 * from a hot cache on one core, the group order read m rows a page apart for
 * every eight floats, and a cut tensor's slice was first copied into bscr and
 * read back. Qwen3-0.6B, 124 rows in one chunk, CHARSIU_STAGES ms a row,
 * three interleaved runs:
 *
 *   arm              gather   packer   pack (with emit, fini)
 *   final6           0.20     0.69-0.71   1.08-1.13
 *   PACK2=0          0.21     0.66-0.71   1.06-1.12
 *   PACK2            0.00     0.44-0.46   0.63-0.69
 *   PACK2_COPY=0     0.00     0.48-0.49   0.64-0.67
 *
 * The copy is the smallest part: with the cores overlapped most K slices
 * live on one device only (227 of 787 slices were copies).
 */
static int pack2_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_PACK2", 1);
	return v;
}

static int pack2_copy(void)
{
	static int v = -1;

	if (v < 0)
		v = pack2_on() ? charsiu_env_flag("CHARSIU_NPU_PACK2_COPY", 1)
			       : 0;
	return v;
}

static int pack2_direct(void)
{
	static int v = -1;

	if (v < 0)
		v = pack2_on() ? charsiu_env_flag("CHARSIU_NPU_PACK2_DIRECT", 1)
			       : 0;
	return v;
}

static int pack2_rows(void)
{
	static int v = -1;

	if (v < 0)
		v = pack2_on() ? charsiu_env_flag("CHARSIU_NPU_PACK2_ROWS", 1)
			       : 0;
	return v;
}

/* a new call: no device holds this call's X yet */
static void pack2_call_reset(struct charsiu_npu *g)
{
	g->bpk_mask[0] = g->bpk_mask[1] = 0;
}

struct pack_copy_job {
	const uint8_t *src;
	uint8_t *dst;
	size_t n;
};

#define PACK_COPY_CHUNK 16384

static void pack_copy_worker(void *ctx, uint64_t c0, uint64_t nc)
{
	const struct pack_copy_job *j = ctx;
	size_t a = (size_t)c0 * PACK_COPY_CHUNK;
	size_t b = (size_t)(c0 + nc) * PACK_COPY_CHUNK;

	if (b > j->n)
		b = j->n;
	memcpy(j->dst + a, j->src + a, b - a);
}

struct pack_groups_job {
	const struct charsiu_matmul *mm;
	const float *src;
	size_t stride;
	uint8_t *dst;
};

static void pack_groups_worker(void *ctx, uint64_t g0, uint64_t ng)
{
	struct pack_groups_job *j = ctx;

	charsiu_pack_input_f16_groups(j->mm, j->src, j->stride, j->dst,
				      (unsigned)g0, (unsigned)ng);
}

/*
 * int8's BATCHED ACTIVATION QUANTISER, AND WHY IT GOT ITS OWN FUNCTION.
 *
 * Round 146 read the prefill table with `scale` named for the first time and
 * the answer was somewhere else entirely: qwen3, 90 rows, ms a row --
 *
 *   int4   pack 0.86  submit 0.08  fence 1.29  read 1.30  scale 0.19
 *   int8   pack 2.66  submit 0.09  fence 0.93  read 0.97  scale 0.25
 *
 * int8's fence and read are BOTH SMALLER -- its hardware path really is
 * faster, which is what the old PLAN.md had claimed since March -- and pack alone,
 * 3.1x wider, eats the whole advantage and 1.08 ms a row more. The tail scale
 * everybody suspected is 0.06 of it.
 *
 * The cause is not subtle once the two are side by side: int4 packs through
 * pack_f16_pooled, which is pooled across groups, and int8 ran two scalar
 * passes over the slice, one thread, no NEON. Both passes are trivially
 * vectorisable and the rows are independent -- each has its own d1 -- so this
 * is the same shape as tail_scale_rows one screen down.
 *
 * BIT IDENTICAL, and the reason is worth stating rather than assuming.
 * vcvtnq_s32_f32 is round-to-nearest-even, which is lrintf's behaviour under
 * the default rounding mode, and the MULTIPLY by id1 is kept exactly where it
 * was: the note above this block records a board round lost to `x * (1/d)`
 * and `x / d` disagreeing on near-zero channels, and this must not reopen it.
 * The max is a max -- reassociating it cannot change the answer.
 *
 * CHARSIU_NPU_QPACK_PLAIN=1 is the loop exactly as it was, so one binary runs
 * both arms in one session. The board drifts 3% between sessions.
 */
struct qpack_job {
	const float *src;
	uint8_t *dst;
	float *d1out;
	unsigned sk;
	size_t stride;             /* src floats from row to row, 0 for sk */
};

/*
 * exact8: EACH ROW'S d1 OVER ITS WHOLE K, ONCE A CALL, as charsiu_act_q1
 * takes it for the row loop this replaces -- same comparison, same divide.
 * The pack below reads it for every K slice of the row.
 */
struct exact8_job {
	const float *X;
	float *d1;
	struct ex8_out *out;       /* NULL with the outlier split off */
	unsigned k;
};

static void exact8_rows_w(void *ctx, uint64_t r0, uint64_t nr)
{
	const struct exact8_job *j = ctx;

	for (uint64_t r = r0; r < r0 + nr; r++) {
		const float *x = j->X + (size_t)r * j->k;
		float amax = 0.0f;

		if (j->out) {
			struct charsiu_act a;

			memset(&a, 0, sizeof(a));
			a.f = x;
			a.n = (int)j->k;
			a.osplit = 1;
			j->d1[r] = charsiu_act_d1(&a);
			j->out[r].no = (unsigned)a.no;
			memcpy(j->out[r].oi, a.oi, sizeof(a.oi));
			memcpy(j->out[r].ov, a.ov, sizeof(a.ov));
			continue;
		}
		for (unsigned i = 0; i < j->k; i++) {
			float av = x[i] < 0.0f ? -x[i] : x[i];

			if (av > amax)
				amax = av;
		}
		j->d1[r] = amax / 127.0f;
	}
}

static int exact8_rows(struct charsiu_npu *g, const float *X, unsigned m,
		       unsigned k)
{
	struct exact8_job j;

	if (g->bd1x_n < m) {
		float *t = realloc(g->bd1x, (size_t)m * sizeof(*t));
		struct ex8_out *o;

		if (!t)
			return -1;
		g->bd1x = t;
		o = realloc(g->bout8, (size_t)m * sizeof(*o));
		if (!o)
			return -1;
		g->bout8 = o;
		g->bd1x_n = m;
	}
	j.X = X;
	j.d1 = g->bd1x;
	j.out = npu_osplit_on() ? g->bout8 : NULL;
	j.k = k;
	if (g->packpool && (size_t)m * k >= 65536)
		charsiu_parallel_for(exact8_rows_w, &j, m);
	else
		exact8_rows_w(&j, 0, m);
	return 0;
}

/*
 * CHARSIU_NPU_EX8_FAST=1 (default): THE INT8 DEVICE'S HOST LOOPS AS VECTORS, and its
 * codes taken straight out of X. Off until a board has timed it.
 *
 * The plain int8 pack (qpack_rows) has been vectorised for a long time; the
 * exact8 loops were written scalar, and the gather recomputes its index for
 * every element. Same bytes: the codes are one multiply and a round to
 * nearest even either way, the gather adds integers, and the dequantise is
 * exact8_y's operations in its order, in double. The copy into g->bscr is not
 * needed either: the row's scale is already known, so the pack is one pass.
 */
static int ex8_fast(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_EX8_FAST", 1);
	return v;
}

/*
 * CHARSIU_NPU_EX8_TAIL=1 (default): THE INT8 DEVICE'S LAST GATHER OF A RANGE DEQUANTISES
 * IT, where Y used to be walked once more for that (tail_fuse_for is the same
 * thing for the other tensors). The sum is complete at the last K slice and it
 * is an integer, so exact8_y gets the same argument; the outliers' float half
 * is still added after, by tail_scale_apply. Off until a board has timed it.
 */
static int ex8_tail_fuse(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_EX8_TAIL", 1);
	return v;
}

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
/* exact8_y four at a time, in double and with its 0.0 + */
static inline float32x4_t exact8_y4(int32x4_t v, float32x4_t s, float64x2_t d)
{
	const float64x2_t z = vdupq_n_f64(0.0);
	float64x2_t a = vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(v))),
				  vcvt_f64_f32(vget_low_f32(s)));
	float64x2_t b = vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(v)),
				  vcvt_high_f64_f32(s));

	a = vmulq_f64(vaddq_f64(z, a), d);
	b = vmulq_f64(vaddq_f64(z, b), d);
	return vcvt_high_f32_f64(vcvt_f32_f64(a), b);
}
#endif

/* and the codes, through charsiu_act_q1's reciprocal and lrintf */
static void exact8_qpack_w(void *ctx, uint64_t r0, uint64_t nr)
{
	const struct qpack_job *j = ctx;
	size_t stride = j->stride ? j->stride : j->sk;

	for (uint64_t r = r0; r < r0 + nr; r++) {
		const float *row = j->src + (size_t)r * stride;
		uint8_t *out = j->dst + (size_t)r * j->sk;
		float d = j->d1out[r];
		float id = d != 0.0f ? 1.0f / d : 0.0f;
		unsigned kk = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		/* not an infinite reciprocal: lrintf's long, cut to an int,
		 * is not what the saturating convert gives there */
		if (ex8_fast() && isfinite(id)) {
			const float32x4_t s4 = vdupq_n_f32(id);
			const int32x4_t hi = vdupq_n_s32(127);
			const int32x4_t lo = vdupq_n_s32(-127);

			for (; kk + 16 <= j->sk; kk += 16) {
				int32x4_t v[4];
				int8x16_t b;

				for (unsigned q = 0; q < 4; q++) {
					v[q] = vcvtnq_s32_f32(vmulq_f32(
						vld1q_f32(row + kk + q * 4), s4));
					v[q] = vmaxq_s32(vminq_s32(v[q], hi), lo);
				}
				b = vcombine_s8(
					vmovn_s16(vcombine_s16(vmovn_s32(v[0]),
							       vmovn_s32(v[1]))),
					vmovn_s16(vcombine_s16(vmovn_s32(v[2]),
							       vmovn_s32(v[3]))));
				vst1q_u8(out + kk, veorq_u8(
					vreinterpretq_u8_s8(b), vdupq_n_u8(0x80)));
			}
		}
#endif
		for (; kk < j->sk; kk++) {
			int v = (int)lrintf(row[kk] * id);

			if (v > 127) v = 127;
			if (v < -127) v = -127;
			out[kk] = (uint8_t)(v + 128);
		}
	}
}

static int qpack_plain(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_QPACK_PLAIN", 0);
	return v;
}

static void qpack_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	const struct qpack_job *j = ctx;
	unsigned sk = j->sk;

	for (uint64_t r = r0; r < r0 + nr; r++) {
		const float *row = j->src + (size_t)r * sk;
		uint8_t *out = j->dst + (size_t)r * sk;
		float mx = 0.0f, d1, id1;
		unsigned kk = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		{
			float32x4_t m4 = vdupq_n_f32(0.0f);

			for (; kk + 4 <= sk; kk += 4)
				m4 = vmaxq_f32(m4, vabsq_f32(vld1q_f32(row + kk)));
			mx = vmaxvq_f32(m4);
		}
#endif
		for (; kk < sk; kk++) {
			float v = fabsf(row[kk]);

			if (v > mx)
				mx = v;
		}
		d1 = mx > 0.0f ? mx / 127.0f : 1.0f;
		id1 = d1 != 0.0f ? 1.0f / d1 : 0.0f;
		j->d1out[r] = d1;

		kk = 0;
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		{
			const float32x4_t s4 = vdupq_n_f32(id1);
			const int32x4_t hi = vdupq_n_s32(127);
			const int32x4_t lo = vdupq_n_s32(-127);

			for (; kk + 16 <= sk; kk += 16) {
				int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + kk), s4));
				int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + kk + 4), s4));
				int32x4_t c = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + kk + 8), s4));
				int32x4_t e = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + kk + 12), s4));
				int16x8_t p, q;

				a = vmaxq_s32(vminq_s32(a, hi), lo);
				b = vmaxq_s32(vminq_s32(b, hi), lo);
				c = vmaxq_s32(vminq_s32(c, hi), lo);
				e = vmaxq_s32(vminq_s32(e, hi), lo);
				p = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
				q = vcombine_s16(vmovn_s32(c), vmovn_s32(e));
				/* +128 is an XOR of the sign bit on the byte */
				vst1q_u8(out + kk,
					 veorq_u8(vreinterpretq_u8_s8(
							  vcombine_s8(vmovn_s16(p),
								      vmovn_s16(q))),
						  vdupq_n_u8(0x80)));
			}
		}
#endif
		for (; kk < sk; kk++) {
			int q = (int)lrintf(row[kk] * id1);

			if (q > 127) q = 127;
			if (q < -127) q = -127;
			out[kk] = (uint8_t)(q + 128);
		}
	}
}

static void pack_rows_worker(void *ctx, uint64_t r0, uint64_t nr)
{
	struct pack_groups_job *j = ctx;

	charsiu_pack_input_f16_rows(j->mm, j->src, j->stride, j->dst,
				    (unsigned)r0, (unsigned)nr);
}

static void pack_f16_pooled(struct charsiu_npu *g,
			    const struct charsiu_matmul *mm,
			    const float *src, size_t stride,
			    uint8_t *dst, size_t dst_size)
{
	unsigned ng = charsiu_pack_input_f16_ngroups(mm);

	if (ng && (g->packpool == 1 ||
		   (g->packpool == 2 && ng >= packpool_min(g)))) {
		struct pack_groups_job pj = { mm, src, stride, dst };

		charsiu_pack_input_f16_edges(mm, src, stride, dst, dst_size);
		if (pack2_rows())
			charsiu_parallel_for_grain(pack_rows_worker, &pj,
						   mm->m, 4);
		else
			charsiu_parallel_for(pack_groups_worker, &pj, ng);
		g->bpack_pooled++;
		return;
	}
	charsiu_pack_input_f16_stride(mm, src, stride, dst, dst_size);
	g->bpack_serial++;
}

/*
 * exact8's gather: the K slices' raw accumulators summed AS INTEGERS, held in
 * Y's own bytes until tail_scale_apply, or the last slice's gather when
 * ex8_tail_fuse says so, turns each into exact8_y. Integer adds
 * do not round, so the order the slices arrive in cannot move the sum, and it
 * is the int32 npu_matvec's idot sums to. memcpy, not a cast: Y is float.
 */
static void read_rows_exact8(struct read_rows *c, uint64_t r0, uint64_t nr)
{
	struct charsiu_npu *g = c->g;
	const struct npu_entry *e = c->e;
	const struct npu_slot *s = c->s;
	unsigned sn = c->sn, j, r = (unsigned)r0;
	/* the rows' scales, which only a last slice uses (ex8_tail_fuse) */
	const float *d1 = g->bd1x + g->bd1x_r0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	/* two rows a pass, as read_rows2: a pair of rows shares its lines */
	for (; ex8_fast() && r + 2 <= (unsigned)(r0 + nr); r += 2) {
		const uint32_t *ma = g->bmap + (size_t)r * g->bmap_n4;
		const uint32_t *mb = ma + g->bmap_n4;
		float *ya = c->Y + (size_t)r * e->t->n + s->n0;
		float *yb = ya + e->t->n;
		unsigned n4 = sn / 4;
		const float64x2_t da = vdupq_n_f64((double)d1[r]);
		const float64x2_t db = vdupq_n_f64((double)d1[r + 1]);

		for (j = 0; j < n4; j++) {
			int32x4_t a = vld1q_s32(c->io + ma[j]);
			int32x4_t b = vld1q_s32(c->io + mb[j]);

			if (!c->firstw) {
				a = vaddq_s32(a, vreinterpretq_s32_f32(
					vld1q_f32(ya + j * 4)));
				b = vaddq_s32(b, vreinterpretq_s32_f32(
					vld1q_f32(yb + j * 4)));
			}
			if (c->lastw) {
				float32x4_t sc = vld1q_f32(c->ts + j * 4);

				vst1q_f32(ya + j * 4, exact8_y4(a, sc, da));
				vst1q_f32(yb + j * 4, exact8_y4(b, sc, db));
				continue;
			}
			vst1q_f32(ya + j * 4, vreinterpretq_f32_s32(a));
			vst1q_f32(yb + j * 4, vreinterpretq_f32_s32(b));
		}
		for (j = n4 * 4; j < sn; j++) {
			int32_t a = c->io[ma[j / 4] + j % 4], o;
			int32_t b = c->io[mb[j / 4] + j % 4];

			if (!c->firstw) {
				memcpy(&o, ya + j, sizeof(o));
				a += o;
				memcpy(&o, yb + j, sizeof(o));
				b += o;
			}
			if (c->lastw) {
				ya[j] = exact8_y(a, c->ts[j], d1[r]);
				yb[j] = exact8_y(b, c->ts[j], d1[r + 1]);
				continue;
			}
			memcpy(ya + j, &a, sizeof(a));
			memcpy(yb + j, &b, sizeof(b));
		}
	}
#endif
	for (; r < (unsigned)(r0 + nr); r++) {
		const uint32_t *mp = g->bmap + (size_t)r * g->bmap_n4;
		float *yr = c->Y + (size_t)r * e->t->n + s->n0;

		for (j = 0; j < sn; j++) {
			int32_t v = c->io[mp[j / 4] + j % 4], o;

			if (!c->firstw) {
				memcpy(&o, yr + j, sizeof(o));
				v += o;
			}
			if (c->lastw)
				yr[j] = exact8_y(v, c->ts[j], d1[r]);
			else
				memcpy(yr + j, &v, sizeof(v));
		}
	}
}

static void read_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	struct read_rows *c = ctx;
	struct charsiu_npu *g = c->g;
	const struct npu_entry *e = c->e;
	const struct npu_slot *s = c->s;

	if (g->exact8) {
		read_rows_exact8(c, r0, nr);
		return;
	}
	if (read_rows2(c, r0, nr) || read_rows4(c, r0, nr))
		return;
	const float *fo = c->fo;
	const int32_t *io = c->io;
	float *Y = c->Y;
	unsigned m = c->m, sn = c->sn, ki = c->ki;
	int grp = c->grp, firstw = c->firstw;
	const float z0 = first_zero(g);

	(void)m; (void)ki; (void)grp; (void)io; (void)fo;
	for (unsigned r = (unsigned)r0; r < (unsigned)(r0 + nr); r++) {
					const uint32_t *mp = g->bmap
							  + (size_t)r * g->bmap_n4;
					float *yr = Y + (size_t)r * e->t->n
						  + s->n0;
					unsigned n4 = sn / 4, j;

					/*
					 * FOUR AT A TIME OFF ONE INDEX. The
					 * tail is whatever a slice's width
					 * leaves over, and it recomputes its
					 * own base rather than reading a table
					 * entry that may not exist.
					 */
/*
					 * THE BRANCH IS OUTSIDE THE LOOP, and
					 * it cannot be a multiply by zero: Y is
					 * the caller's buffer and a bit pattern
					 * in untouched memory can be a NaN,
					 * which times zero is a NaN and not a
					 * zero.
					 *
					 * AND A NEON FORM OF THIS WAS
					 * WRITTEN, MEASURED AND TAKEN OUT.
					 *
					 * The four are one vector, so a run is
					 * vld1q from one index, vmulq, vst1q,
					 * and it was bit identical to this --
					 * checked, including the rounding,
					 * because the C here is a multiply then
					 * an add and an fmla rounds once where
					 * it rounds twice. On this toolchain
					 * mul-then-add differs from the C in 0
					 * of a million and fmla in 227529, so
					 * the C is not contracted and the
					 * vector form matched.
					 *
					 * The board moved by NOTHING: read was
					 * 223, 320, 555 ms at m of 32, 48 and
					 * 80 before it and 229, 337, 580 after.
					 *
					 * AND THE ARITHMETIC SAYS WHY, which
					 * is the part worth keeping. The gather
					 * moves about 403 MB at m = 32 and 1007
					 * at m = 80 -- Y once per K slice, read
					 * and written -- in 229 and 580 ms,
					 * which is 1.76 and 1.74 GB/s, the same
					 * rate at both. A run is 16 BYTES and a
					 * cache line is 64, and the runs are
					 * scattered, so the DRAM sees four
					 * times that: about 7 GB/s against this
					 * board's 9.4 roof, 75% of it.
					 *
					 * It was never instruction bound.
					 * Fewer instructions cannot help and
					 * the only lever left is fewer BYTES:
					 * walking the source sequentially and
					 * scattering into Y would use whole
					 * lines instead of a quarter of each.
					 */
#define GATHER4(OP, VAL)                                                     \
					for (j = 0; j < n4; j++) {           \
						float *yp = yr + j * 4;      \
						VAL;                         \
						yp[0] SC_##OP v0;            \
						yp[1] SC_##OP v1;            \
						yp[2] SC_##OP v2;            \
						yp[3] SC_##OP v3;            \
					}
#define GATHER4T(FIRST, VAL)                                                 \
					for (j = 0; j < n4; j++) {           \
						float *yp = yr + j * 4;      \
						const float *tq = ts + j * 4; \
						VAL;                         \
						yp[0] = ((FIRST ? z0 : yp[0]) + v0) * tq[0]; \
						yp[1] = ((FIRST ? z0 : yp[1]) + v1) * tq[1]; \
						yp[2] = ((FIRST ? z0 : yp[2]) + v2) * tq[2]; \
						yp[3] = ((FIRST ? z0 : yp[3]) + v3) * tq[3]; \
					}
#define SC_ASSIGN  = z0 +
#define SC_ADD     +=
#define W4G  const float *fp = fo + mp[j], *cp = s->sc + j * 4;              \
	     float v0 = fp[0]*cp[0], v1 = fp[1]*cp[1],                       \
		   v2 = fp[2]*cp[2], v3 = fp[3]*cp[3]
#define W4   const float *fp = fo + mp[j];                                   \
	     float v0 = fp[0], v1 = fp[1], v2 = fp[2], v3 = fp[3]
#define I8   const int32_t *ip = io + mp[j];                                 \
	     float v0 = (float)ip[0]*d1, v1 = (float)ip[1]*d1,               \
		   v2 = (float)ip[2]*d1, v3 = (float)ip[3]*d1
					if (w4_for(g, e->t) && grp) {
						const float *sc = s->sc;

						if (firstw) { GATHER4(ASSIGN, W4G) }
						else        { GATHER4(ADD, W4G) }
						for (j = n4 * 4; j < sn; j++) {
							float v = fo[mp[j / 4] + j % 4] * sc[j];

							if (firstw) yr[j] = z0 + v;
							else        yr[j] += v;
						}
					} else if (w4_for(g, e->t) && c->lastw) {
						/* (z0 + v) * ts, (y + v) * ts:
						 * the add, then the tail's
						 * multiply on the stored value */
						const float *ts = c->ts;

						if (firstw) { GATHER4T(1, W4) }
						else        { GATHER4T(0, W4) }
						for (j = n4 * 4; j < sn; j++) {
							float v = fo[mp[j / 4] + j % 4];

							yr[j] = ((firstw ? z0 : yr[j]) + v) * ts[j];
						}
					} else if (w4_for(g, e->t)) {
						if (firstw) { GATHER4(ASSIGN, W4) }
						else        { GATHER4(ADD, W4) }
						for (j = n4 * 4; j < sn; j++) {
							float v = fo[mp[j / 4] + j % 4];

							if (firstw) yr[j] = z0 + v;
							else        yr[j] += v;
						}
					} else if (c->lastw) {
						/* d1 inside v as always, the
						 * channel scale after the add:
						 * never d1 * ts premultiplied */
						const float *ts = c->ts;
						float d1 = g->bd1[(size_t)ki * m + r];

						if (firstw) { GATHER4T(1, I8) }
						else        { GATHER4T(0, I8) }
						for (j = n4 * 4; j < sn; j++) {
							float v = (float)io[mp[j / 4] + j % 4] * d1;

							yr[j] = ((firstw ? z0 : yr[j]) + v) * ts[j];
						}
					} else {
						float d1 = g->bd1[(size_t)ki * m + r];

						if (firstw) { GATHER4(ASSIGN, I8) }
						else        { GATHER4(ADD, I8) }
						for (j = n4 * 4; j < sn; j++) {
							float v = (float)io[mp[j / 4] + j % 4] * d1;

							if (firstw) yr[j] = z0 + v;
							else        yr[j] += v;
						}
					}
#undef GATHER4
#undef GATHER4T
#undef SC_ASSIGN
#undef SC_ADD
#undef W4G
#undef W4
#undef I8
	}
}

/*
 * THE BODY IS A STATIC INNER SO THE WALL CLOCK CANNOT BE FORGOTTEN. This
 * function has eleven return points and wrapping each of them is a bug waiting
 * for the twelfth. See bwall_us.
 */
static int tail_plain(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_TAIL_PLAIN", 0);
	return v;
}

/* Y[r][j] *= scale[j], the tail an ungrouped tensor pays. See bscale_us. */
struct tail_scale_job {
	float *Y;
	const float *scale;
	unsigned n;
};

static void tail_scale_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	const struct tail_scale_job *t = ctx;
	uint64_t r;

	for (r = r0; r < r0 + nr; r++) {
		float *y = t->Y + r * t->n;
		unsigned j = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		for (; j + 4 <= t->n; j += 4)
			vst1q_f32(y + j, vmulq_f32(vld1q_f32(y + j),
						   vld1q_f32(t->scale + j)));
#endif
		for (; j < t->n; j++)
			y[j] *= t->scale[j];
	}
}

/*
 * A TIMING ARM THAT RETURNS THE WRONG ANSWER, ON PURPOSE.
 *
 * CHARSIU_NPU_NO_READ=1 skips the gather entirely: the fence still runs, the
 * hardware still computes, and the caller's Y is left holding whatever was
 * there. The text is garbage and is MEANT to be.
 *
 * It exists because r407's next target is a projection otherwise. The gather
 * is 1.96 ms a row against 1.82 of fence, and the claim is that a pipeline
 * which hid it behind the next tensor's execution would take the matmul entry
 * from 4.65 to about 2.76 ms a row. That arithmetic is only as good as the
 * assumption that `read` is 1.96 ms of WALL CLOCK and not 1.96 ms of a counter
 * that overlaps something else already. This measures the ceiling directly:
 * with the gather gone the entry is pack + submit + fence, which is the floor
 * any pipeline can reach.
 *
 * IT IS NOT AN OPTIMISATION AND HAS NO CORRECT ARM. Every plan this project
 * has written for three months ended in a projection from a measured factor,
 * and two of those factors turned out not to be factors at all. A ceiling that
 * can be measured should be measured before the work that aims at it.
 */
static int npu_noread(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_NO_READ", 0);
	return v;
}

/*
 * THE TAIL SCALE ON THE LAST READ, NOT AS ITS OWN PASS.
 *
 * An ungrouped tensor's per channel scale was one more full read and write
 * of Y after the gather -- 'scale' in the stage table, 0.26 to 0.31 ms a row
 * on Qwen3-0.6B, where every k = 1024 projection is ungrouped. The gather
 * already holds each element in a register for its last add, so the multiply
 * rides on that store: y = (y + v) * scale[j] is exactly the add the read
 * did, rounded, then the multiply tail_scale_rows did on the stored value,
 * rounded -- -std=c11 does not contract it into an fma (the read's own note
 * measured that), and d1 * scale is never formed.
 *
 * ONLY THE LAST SLICE CARRIES IT, which is what bseen counting tells the
 * read: when a range's count reaches the tensor's K slices, that read is the
 * last. A cut that put the multiply on every pass made the read 118 -> 152
 * ms for nothing back. The count is order free -- device order, the pipe,
 * the K order read and the deferred flush all just add -- and the deferred
 * tensor keeps its own decision (pend.btailf) as it keeps its own bseen.
 *
 * NOT FUSED, the separate pass as before: grouped w4 (nothing to scale), the
 * fused verify argmax (tail_skip: its pass scales), READ_FUSE (its own loop,
 * off), the NO_READ ceiling, TAIL_PLAIN's control loop, and a grid the count
 * cannot hold. CHARSIU_NPU_TAIL_FUSE=0 is the control.
 */
static int tail_fuse_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_TAIL_FUSE", 1);
	return v;
}

static int tail_fuse_for(const struct charsiu_npu *g, const struct npu_entry *e)
{
	if (!tail_fuse_on() || g->tail_skip || g->readfuse || npu_noread() ||
	    tail_plain() || (g->exact8 && !ex8_tail_fuse()))
		return 0;
	if (w4_for(g, e->t) && tensor_grouped(g, e->t))
		return 0;
	if (!e->n_slices || e->count % e->n_slices ||
	    e->count / e->n_slices >= 255)
		return 0;
	return 1;
}

/*
 * THE READ ORDER TABLE for width m, built where the read first needs it or
 * earlier by charsiu_npu_prewarm. Keyed on m and the format alone; see the
 * notes inside.
 */
static int bmap_build(struct charsiu_npu *g, const struct npu_entry *e,
		      unsigned m)
{
	if (g->bmap_m != m ||
	    g->bmap_w4 != (unsigned)w4_for(g, e->t)) {
		unsigned n4 = (g->nmax + 3) / 4;
		/*
		 * A TABLE FOR ANOTHER WIDTH MAY BE PARKED. A row tiled call
		 * reads at its block width and anything untiled at the call's
		 * own, and one live table rebuilt between them would be built
		 * on every call. The tables are the same function of
		 * (m, w4) either way; parking only keeps them.
		 */
		struct bmap_park live = { g->bmap, g->bmap_m, g->bmap_n4,
					  g->bmap_w4, g->bmap4, g->bmap2 }, t;

		for (unsigned p = 0; p < 2; p++) {
			struct bmap_park *q = &g->bmap_park[p];

			if (q->bmap && q->m == m && q->n4 == n4 &&
			    q->w4 == (unsigned)w4_for(g, e->t)) {
				t = *q;
				*q = live;
				g->bmap = t.bmap;
				g->bmap_m = t.m;
				g->bmap_n4 = t.n4;
				g->bmap_w4 = t.w4;
				g->bmap4 = t.b4;
				g->bmap2 = t.b2;
				return 0;
			}
		}
		/* park the live one, and build into the oldest parked one's
		 * allocation */
		t = g->bmap_park[1];
		g->bmap_park[1] = g->bmap_park[0];
		g->bmap_park[0] = live;
		g->bmap = t.bmap;
		g->bmap_m = 0;
		g->bmap_w4 = 0;
		uint32_t *t2 = realloc(g->bmap,
			(size_t)m * n4 * sizeof(*t2));

		if (!t2) {
			whine(g, "the read order table would not allocate",
			      m, g->nmax);
			return -1;
		}
		g->bmap = t2;
		g->bmap_n4 = n4;
		/*
		 * CHARSIU_NPU_READ_FLAT=1 BUILDS THE IDENTITY,
		 * which is what this table would hold if the
		 * accumulator came back row major.
		 *
		 * The gather through this permutation is the largest
		 * single line in a prompt -- r407 put it at 1.96 ms a
		 * row against the 1.82 of fence it waits behind -- and
		 * every lever on the gather ITSELF is measured and
		 * lost. The note above says why that is not the end of
		 * it: "the read is at its floor FOR THIS ACCUMULATOR
		 * LAYOUT", and the fp16 path at the same m and n comes
		 * back FLAT.
		 *
		 * On the shipped stream reading flat is WRONG, and
		 * that is the positive control: it says the knob
		 * reaches the read. Paired with CHARSIU_W4_F16DPU it
		 * asks whether any register that differs between the
		 * fp16 and int4 output stages puts the answer there.
		 */
		{
			int flat = charsiu_env_flag(
				"CHARSIU_NPU_READ_FLAT", 0);

			for (unsigned r = 0; r < m; r++)
				for (unsigned j = 0; j < n4; j++)
					g->bmap[(size_t)r * n4 + j] =
					  flat
					  ? (uint32_t)((size_t)r
						* g->nmax + j * 4)
					  : (uint32_t)charsiu_acc_index(r, j * 4, m,
						w4_for(g, e->t) && charsiu_m_axis_wide_for(1));
		}
		g->bmap_m = m;
		g->bmap_w4 = (unsigned)w4_for(g, e->t);
		/* read_rows2's premise: rows 2h, 2h+1 at index, +4 */
		g->bmap2 = m % 2 == 0;
		for (unsigned r = 0; g->bmap2 && r < m; r += 2)
			for (unsigned j = 0; g->bmap2 && j < n4; j++)
				if (g->bmap[(size_t)(r + 1) * n4 + j] !=
				    g->bmap[(size_t)r * n4 + j] + 4) {
					g->bmap2 = 0;
					break;
				}
		/* read_rows4's premise, read off the table just built */
		g->bmap4 = m % 4 == 0;
		for (unsigned r = 0; g->bmap4 && r < m; r += 4)
			for (unsigned j = 0; g->bmap4 && j < n4; j++)
				for (unsigned lo = 1; lo < 4; lo++)
					if (g->bmap[(size_t)(r + lo) * n4 + j] !=
					    g->bmap[(size_t)r * n4 + j] + lo * 4) {
						g->bmap4 = 0;
						break;
					}
	}
	return 0;
}

/*
 * ONE DEVICE'S ANSWER, GATHERED OUT OF THE ACCUMULATOR -- AND IT IS A
 * FUNCTION SO THAT IT CAN RUN LATER THAN THE FENCE THAT RELEASED IT.
 *
 * r407 read the prefill's own stage table: the gather is the LARGEST line in
 * it, 1.93 ms a row against the 1.82 of fence it sits behind, larger than both
 * of attention's fences together. Every lever on the gather ITSELF has been
 * measured and lost -- pooling is already on by size, the four row form lost
 * 2.3x, READ_FUSE 2.3% -- and what none of them touched is WHEN it runs. The
 * fence is a SLEEPING ioctl (CHARSIU_NPU_SPIN_US was 0 by default when this
 * was written and is 200 since r411, so the thread polls first and falls back
 * to the sleep on the 19% of waits it does not win), so all four
 * cores are idle for it, and CHARSIU_NPU_NO_READ=1 measured the ceiling for
 * moving it: 5450/5422 ms against 6931/6933 at 852 tokens.
 *
 * IT READS g->bseen, WHICH IS PER CALL. A deferred gather runs inside the
 * NEXT tensor's call, which has already reset that array for its own slices,
 * so npu_flush_pending restores a snapshot first. Getting that wrong makes the
 * first K slice ACCUMULATE onto whatever was in Y instead of assigning it --
 * a wrong answer that still reads as fluent text.
 */
static int batch_read_device(struct charsiu_npu *g,
			     const struct npu_entry *e,
			     struct npu_outbuf *ob, unsigned d, float *Y,
			     unsigned m)
{
	double tf;
	unsigned ntd[2] = { 0, 0 };
	/*
	 * IN K ORDER, WHICHEVER DEVICE HOLDS WHICH SLICE. See npu_entry.gmix:
	 * for an entry whose deal is not monotone in K the reads of the earlier
	 * devices are put off to the last one, which walks every slot in index
	 * order -- K slice major, i = ki * n_slices + ni, so ascending K within
	 * each n range, the order charsiu_npu_matvec sums in -- reading each
	 * from its own device's buffer. Every caller fences each device before
	 * reading it and reads them in ascending order, so all the buffers are
	 * fenced by the time the last device is read. The fused pass is skipped
	 * for such an entry: it fuses one device's slices only.
	 */
	const int korder = e->gmix && !g->gather_old;
	unsigned finimask = 1u << d;

	if (korder) {
		if (d != e->gdev_last)
			return 0;   /* read, and finied, with the last device */
		finimask = 0;
		for (unsigned i = 0; i < e->count; i++)
			finimask |= 1u << g->slot[e->first + i].di;
	}
	tf = now_us();
	if (npu_noread()) {
		/* the ceiling arm: no gather, and Y is garbage */
	} else {
		/* THE KEY IS m ALONE and that is still right: the
		 * format and the axis are fixed for the life of a
		 * pool, so only the width can change under it. */
		/*
		 * ONE ENTRY PER FOUR CHANNELS, because the read
		 * order is FOUR CONSECUTIVE SLOTS and always has been.
		 *
		 * charsiu_acc_index(r, j+q) == charsiu_acc_index(r, j)
		 * + q for q of 1, 2 and 3 at every j that is a
		 * multiple of four: checked at 1503680 groups over
		 * both formats, m of 2 to 80 and n of 64 to 8192, with
		 * none broken. The `t % 4` term is the only one that
		 * moves inside a group of four and it moves by one.
		 *
		 * The table was a uint32 per output channel, so the
		 * gather below read FOUR BYTES OF INDEX FOR EVERY FOUR
		 * BYTES OF DATA -- half its memory traffic was the
		 * table. At m = 32 that gather is 368 ms of a 702 ms
		 * batched matmul and at m = 80 it is 933 of 1746: the
		 * dominant cost of a batched projection now that the
		 * hardware part is right.
		 */
		if (bmap_build(g, e, m))
			return -1;
		/*
		 * NOT ON THE POOL. THIS HAS BEEN TRIED TWICE AND
		 * LOST TWICE.
		 *
		 * Round one: 283 ms became 463, and I blamed the table
		 * being rebuilt inside every dispatch. Round two, with
		 * the table built once and nothing in the worker but
		 * the gather: 241 ms became 430. Same 190 ms either
		 * time, which is what says it is the pool and not the
		 * work -- 226 dispatches a pass, one per tensor per
		 * device, at about 0.84 ms of barrier each.
		 *
		 * The work per dispatch is one tensor's rows, and there
		 * is not enough of it to pay for a wakeup. Parallelism
		 * here would have to be at a coarser grain than a
		 * tensor, which means the caller's loop rather than
		 * this one.
		 */
		/*
		 * THE FUSED PASS FIRST, and it walks the slots in
		 * exactly the order the loop below would: n range
		 * outermost, K slice ascending inside it, which is
		 * what makes the sum bit identical. Anything it does
		 * not take -- READ4 on, more than 8 slices on one
		 * device, a range with a single slice to fuse -- falls
		 * through to the per slot loop untouched.
		 */
		unsigned fused_ni = 0;

		if (g->readfuse && !g->read4 && g->bmap && !korder) {
			unsigned ni;

			for (ni = 0; ni < e->n_slices; ni++) {
				struct read_fused c;
				unsigned i, cnt = 0, ntc = 0;

				c.g = g; c.e = e; c.Y = Y; c.m = m;
				c.s0 = NULL;
				for (i = 0; i < e->count; i++) {
					const struct npu_slot *s =
						&g->slot[e->first + i];

					if (s->di != d)
						continue;
					if (i % e->n_slices != ni) {
						ntc++;
						continue;
					}
					/*
					 * MORE THAN THE ARRAY HOLDS
					 * MEANS DO NOT FUSE AT ALL. An
					 * earlier cut kept the first
					 * eight and let the per slot
					 * loop skip the whole range,
					 * which DROPS every slice past
					 * the eighth -- a wrong answer
					 * with nothing reporting one.
					 */
					if (cnt >= 8) {
						cnt = 0;
						break;
					}
					c.fo[cnt] = (const float *)
						((uint8_t *)ob->bo[d].map
						 + (size_t)ntc
						 * g->bout_stride);
					c.sc[cnt] = s->sc;
					c.ki[cnt] = i / e->n_slices;
					if (!cnt) c.s0 = s;
					cnt++;
					ntc++;
				}
				if (cnt < 2 || !c.s0)
					continue;   /* nothing to fuse */
				c.ns = cnt;
				c.sn = c.s0->job.mm.n;
				c.grp = tensor_grouped(g, e->t);
				c.firstw = !g->bseen[c.s0->n0 / e->nw];
				g->bread_passes += cnt;
				if (!((g->bseen_dev >> (d * 16))
				      & (1u << (c.s0->n0 / e->nw))))
					g->bread_ranges++;
				g->bseen_dev |= (uint64_t)1
					<< (d * 16 + c.s0->n0 / e->nw);
				if (g->poolread == 1 ||
				    (g->poolread == 2 &&
				     (size_t)m * c.sn >= poolread_min(g)))
					charsiu_parallel_for(read_fused_rows,
							     &c, m);
				else
					read_fused_rows(&c, 0, m);
				g->bseen[c.s0->n0 / e->nw] += cnt;
				g->bfused_groups++;
				g->bfused_slices += cnt;
				fused_ni |= 1u << ni;
			}
		}
		for (unsigned i = 0; i < e->count; i++) {
			const struct npu_slot *s = &g->slot[e->first + i];
			unsigned sn = s->job.mm.n, ki = i / e->n_slices;

			if (s->di == d && ((fused_ni >> (i % e->n_slices)) & 1u)) {
				ntd[d]++;
				continue;   /* the fused pass took it */
			}
			const float *fo;
			const int32_t *io;
			int grp = tensor_grouped(g, e->t);

			if (s->di != d && !korder)
				continue;
			/* the slot's rank among ITS device's slots, which is
			 * where the submit put its output */
			fo = (const float *)((uint8_t *)ob->bo[s->di].map
					     + (size_t)ntd[s->di]
					       * g->bout_stride);
			io = (const int32_t *)fo;
			/*
			 * THE TABLE IS BUILT AT `wide` AND A SLICE
			 * CAN BE NARROWER -- the head's last one is
			 * 5376 against 8192. charsiu_acc_index does not
			 * depend on n at all, so the table is valid for
			 * any narrower slice, but only if the entries
			 * beyond its width are skipped rather than the
			 * stride being changed. Indexing it at sn
			 * instead cost exactly one tensor: 3585 rows of
			 * 3616.
			 */
			{
				unsigned ni = s->n0 / e->nw;
				struct read_rows rr = {
					g, e, s, fo, io, Y, m, sn, ki,
					grp, !g->bseen[ni],
					g->btailf && (unsigned)g->bseen[ni] + 1
						== e->count / e->n_slices,
					e->t->scale + s->n0
				};

				g->bread_passes++;
				if (!((g->bseen_dev >> (s->di * 16)) & (1u << ni)))
					g->bread_ranges++;
				g->bseen_dev |= (uint64_t)1 << (s->di * 16 + ni);
				if (g->poolread == 1 ||
				    (g->poolread == 2 &&
				     (size_t)m * sn >= poolread_min(g))) {
					/* THE PAIR FORM NEEDS EVEN
					 * RANGES, and before the grain
					 * it got them only where the
					 * chunk arithmetic happened to
					 * land even. See pool_arm. */
					/*
					 * THE GRAIN MUST MATCH THE FORM.
					 * read_rows4 refuses a range that is
					 * not four aligned and read_rows2 one
					 * that is not two, so `read4 == 2 ? 2
					 * : 1` gave the FOUR row form a grain
					 * of 1 and every worker fell through
					 * to the row loop: a knob that
					 * disabled the thing it selects.
					 *
					 * FIXED, AND IT CHANGED NOTHING:
					 * read 2.31/2.46 ms a row against the
					 * pair form's 2.04/2.46 and the row
					 * loop's 2.29/2.29. The four row form
					 * really is no better here, so the
					 * note above is confirmed rather than
					 * overturned.
					 *
					 * AND tools/bench_gather DISAGREES
					 * -- 1.26 to 1.33x FASTER for that
					 * form, the first time it has been run
					 * on the board rather than the desk.
					 * The difference is the POOL: the
					 * bench is one thread with four write
					 * streams, this is four threads with
					 * sixteen.
					 */
					charsiu_parallel_for_grain(
						read_rows, &rr, m,
						g->read4 == 4 ? 4
						: g->read4 == 2 ? 2 : 1);
					g->bread_pooled++;
				} else {
					read_rows(&rr, 0, m);
					g->bread_serial++;
				}
			}
			/* AFTER the row loop: every row of this slot
			 * shares the flag, and setting it inside would
			 * make row 0 assign and rows 1.. accumulate onto
			 * whatever was in the caller's buffer. A COUNT,
			 * so the last slice can be told from the rest. */
			g->bseen[s->n0 / e->nw]++;
			ntd[s->di]++;
		}
	}
	g->bread_us += now_us() - tf;
	if (!g->nofini)
		for (unsigned dd = 0; dd < g->ndev; dd++)
			if (finimask & (1u << dd))
				charsiu_bo_fini(g->dev[dd], &ob->bo[dd]);
	return 0;
}

/*
 * FINISH A GATHER THAT WAS PUT OFF, and restore the per call state it reads.
 */
/*
 * THIS USED TO RUN AT THE END OF npu_matmul_inner, DEFERRED OR NOT, AND
 * THAT IS WHY THE DEFERRED GATHER WAS WRONG ON FIVE MODELS OF NINE.
 *
 * An ungrouped tensor is scaled once per channel after the read; int8 always
 * is, because its d1 went in during the read. With `defer` the read has NOT
 * HAPPENED when this point is reached: the scale multiplied whatever Y held
 * from the previous call, and then the deferred gather overwrote Y with
 * values that never got scaled at all.
 *
 * Llama-3.2-1B Q4_0 is grouped w4 in every tensor, so this block is skipped
 * for it and it was correct in both arms -- which is why a single model check
 * could not see this and tests/board_text_all.sh could. Every model that has
 * ONE tensor the grouping does not cover pays it on that tensor.
 *
 * tensor_grouped depends on the tensor and on g->kmax, both fixed for the life
 * of the pool, so asking it again at flush time gives the same answer.
 */
/* exact8: the integers read_rows_exact8 left in Y, made floats in place */
struct exact8_tail_job {
	float *Y;
	const float *scale, *d1;
	unsigned n;
	const struct npu_tensor *t;
	const struct ex8_out *out;  /* NULL when no row has an outlier */
	int fused;                  /* floats already: only the outliers */
};

static void exact8_tail_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	const struct exact8_tail_job *j = ctx;

	for (uint64_t r = r0; r < r0 + nr; r++) {
		float *y = j->Y + (size_t)r * j->n;
		float d1 = j->d1[r];
		unsigned i = j->fused ? j->n : 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		if (ex8_fast()) {
			const float64x2_t d = vdupq_n_f64((double)d1);

			for (; i + 4 <= j->n; i += 4)
				vst1q_f32(y + i, exact8_y4(
					vreinterpretq_s32_f32(vld1q_f32(y + i)),
					vld1q_f32(j->scale + i), d));
		}
#endif
		for (; i < j->n; i++) {
			int32_t v;

			memcpy(&v, y + i, sizeof(v));
			y[i] = exact8_y(v, j->scale[i], d1);
		}
		if (j->out && j->out[r].no)
			npu_outlier_add(j->t, j->out[r].no, j->out[r].oi,
					j->out[r].ov, y, 0, j->n);
	}
}

static void tail_scale_apply(struct charsiu_npu *g,
			     const struct npu_entry *e, float *Y, unsigned m,
			     int fused)
{
	if (g->exact8) {
		struct exact8_tail_job tj = { Y, e->t->scale,
					      g->bd1x + g->bd1x_r0,
					      (unsigned)e->t->n, e->t, NULL,
					      fused };
		double ts = now_us();

		/* the columns copied out here, not on the pool: it writes t */
		for (unsigned r = 0; npu_osplit_on() && r < m; r++) {
			const struct ex8_out *o = g->bout8 + g->bd1x_r0 + r;

			if (!o->no)
				continue;
			npu_outlier_prepare((struct npu_tensor *)e->t, o->no,
					    o->oi);
			tj.out = g->bout8 + g->bd1x_r0;
		}
		if (fused && !tj.out) {
			g->bscale_us += now_us() - ts;
			return;
		}

		if (g->poolread == 1 ||
		    (g->poolread == 2 &&
		     (size_t)m * e->t->n >= poolread_min(g)))
			charsiu_parallel_for(exact8_tail_rows, &tj, m);
		else
			exact8_tail_rows(&tj, 0, m);
		g->bscale_us += now_us() - ts;
		return;
	}
	if (w4_for(g, e->t) && tensor_grouped(g, e->t))
		return;
	/* the last read of every range already multiplied; see tail_fuse_for */
	if (fused)
		return;
	{
		struct tail_scale_job tj = { Y, e->t->scale,
					     (unsigned)e->t->n };
		double ts = now_us();

		/*
		 * THE ROWS ARE INDEPENDENT, so the pool needs no grain and
		 * the order cannot change: element (r, j) is multiplied by
		 * scale[j] and by nothing else. The vector form below is the
		 * same IEEE single multiply four at a time -- there is no add
		 * for a compiler to fuse into an fma, which is the one way a
		 * rewrite like this has changed a value in this tree before.
		 */
		/* THE CONTROL, in the same binary: CHARSIU_NPU_TAIL_PLAIN=1
		 * is the loop exactly as it was, one thread and scalar, so the
		 * two arms can be interleaved in one session. The board drifts
		 * 3% between sessions and that is the size of what this
		 * measures. */
		if (tail_plain())
			for (unsigned r = 0; r < m; r++)
				for (unsigned j = 0; j < (unsigned)e->t->n; j++)
					Y[(size_t)r * e->t->n + j] *=
						e->t->scale[j];
		else if (g->poolread == 1 ||
			 (g->poolread == 2 &&
			  (size_t)m * e->t->n >= poolread_min(g)))
			charsiu_parallel_for(tail_scale_rows, &tj, m);
		else
			tail_scale_rows(&tj, 0, m);
		g->bscale_us += now_us() - ts;
	}
}

static int npu_flush_pending(struct charsiu_npu *g)
{
	unsigned char *save;
	float *d1save = NULL;
	unsigned d;
	int rc = 0, tailf_save;

	if (!g->pend.live)
		return 0;
	save = malloc(g->bseen_n ? g->bseen_n : 1);
	if (!save)
		return -1;
	{
		size_t stride = g->bout_stride;
		unsigned nb = g->pend.bseen_live;

		if (nb > g->bseen_n)
			nb = g->bseen_n;
		memcpy(save, g->bseen, g->bseen_n);
		memcpy(g->bseen, g->pend.bseen, nb);
		g->bout_stride = g->pend.bout_stride;
		tailf_save = g->btailf;
		g->btailf = g->pend.btailf;
		/* int8's read multiplies by this and the next tensor's pack
		 * has already overwritten the live one */
		if (g->bd1 && g->pend.bd1 && g->pend.bd1_n &&
		    g->pend.bd1_n >= g->bd1_n) {
			d1save = malloc(g->bd1_n * sizeof(*d1save));
			if (!d1save) {
				memcpy(g->bseen, save, g->bseen_n);
				free(save);
				return -1;
			}
			memcpy(d1save, g->bd1, g->bd1_n * sizeof(*d1save));
			memcpy(g->bd1, g->pend.bd1,
			       g->bd1_n * sizeof(*d1save));
		}
		for (d = 0; d < g->ndev; d++)
			if (g->pend.dmask & (1u << d))
				if (batch_read_device(g, g->pend.e,
						      &g->obuf[g->pend.obi], d,
						      g->pend.Y, g->pend.m))
					rc = -1;
		g->bout_stride = stride;
		g->btailf = tailf_save;
		if (d1save) {
			memcpy(g->bd1, d1save, g->bd1_n * sizeof(*d1save));
			free(d1save);
		}
	}
	memcpy(g->bseen, save, g->bseen_n);
	free(save);
	/* AND THE PER CHANNEL SCALE, which used to run at the end of the
	 * DEFERRING call with Y still unwritten. This is the moment it
	 * belongs at: the gather above has just filled Y. */
	tail_scale_apply(g, g->pend.e, g->pend.Y, g->pend.m, g->pend.btailf);
	if (defer_check() && g->pend.shadow) {
		size_t n = (size_t)g->pend.m * g->pend.e->t->n, i;

		if (n > g->pend.shadow_n)
			n = g->pend.shadow_n;
		g->defer_cmp++;
		for (i = 0; i < n; i++) {
			float a = g->pend.Y[i], b = g->pend.shadow[i];
			float d = a - b < 0 ? b - a : a - b;
			float s2 = (a < 0 ? -a : a) + (b < 0 ? -b : b);

			if (d > 1e-4f * (s2 > 1.0f ? s2 : 1.0f)) {
				if (g->defer_bad < 8)
					fprintf(stderr, "charsiu: the deferred"
						" gather differs at tensor"
						" k=%u n=%u, row %u channel"
						" %u: %g against %g\n",
						(unsigned)g->pend.e->t->k,
						(unsigned)g->pend.e->t->n,
						(unsigned)(i / g->pend.e->t->n),
						(unsigned)(i % g->pend.e->t->n),
						(double)a, (double)b);
				g->defer_bad++;
				break;
			}
		}
	}
	g->obuf[g->pend.obi].pending = 0;
	g->pend.live = 0;
	g->bdefer_done++;
	return rc;
}

/*
 * ONE K SLICE OF X PACKED INTO DEVICE d's INPUT OBJECT, lifted out of
 * npu_matmul_inner unchanged so a grouped call packs exactly as a single one
 * does. s is any slot of K slice ki on device d: the pack reads only its K
 * range and the zero point, which every slot of that K column shares.
 */
static void batch_pack_slice(struct charsiu_npu *g, const struct npu_entry *e,
			     const struct npu_slot *s, unsigned ki, unsigned d,
			     const float *X, unsigned m, const float *ks)
{
	unsigned sk = s->job.mm.k;
	struct charsiu_matmul mm = s->job.mm;
	uint8_t *dst = (uint8_t *)g->bin[d][bin_idx(g, ki)].map
		     + bin_off(g, ki);
	int direct;

	mm.m = m;
	if (ki < 32)
		g->bpk_used[d][ki] = bin_used_bytes(&mm, g->bin_stride);
	/*
	 * THE OTHER DEVICE ALREADY HOLDS THESE BYTES. Both cores read their
	 * own object, so a K slice both of them compute was packed twice out
	 * of the same X -- the gather, the convert and the strided read all
	 * paid a second time for bytes that come out identical. Every byte of
	 * [0, bin_stride) is a function of (X, m, the slice, ks, zp) alone --
	 * the data, then the tail memset or the fill -- and all of those are
	 * fixed for the call (a group shares K slicing and zp, and passes no
	 * ks), so copying the first object IS packing the second. int8's d1
	 * is per K slice and was written by the first pack; it is the same
	 * d1 the second would have computed.
	 *
	 * f16 copies only the data and its k % 8 row block and zeroes the rest,
	 * which is what the edges memset wrote there: a bank sized for a wider
	 * m than this call's would otherwise copy its zeros.
	 */
	if (pack2_copy() && g->ndev == 2 && ki < 32 &&
	    ((g->bpk_mask[d ^ 1u] >> ki) & 1u)) {
		double tc = now_us();
		const uint8_t *src = (const uint8_t *)
			g->bin[d ^ 1u][bin_idx(g, ki)].map + bin_off(g, ki);
		size_t n = g->bin_stride, used = n;

		if (w4_for(g, e->t)) {
			used = (size_t)(sk / 8) * m * 16
			     + (sk % 8 ? (size_t)m * 16 : 0);
			if (used > n)
				used = n;
		}
		if (g->packpool && used >= 4 * PACK_COPY_CHUNK) {
			struct pack_copy_job cj = { src, dst, used };

			charsiu_parallel_for(pack_copy_worker, &cj,
				(used + PACK_COPY_CHUNK - 1) / PACK_COPY_CHUNK);
		} else {
			memcpy(dst, src, used);
		}
		if (n > used)
			memset(dst + used, 0, n - used);
		g->bpk_mask[d] |= 1u << ki;
		g->bpack_copied++;
		g->bpackcall_us += now_us() - tc;
		return;
	}
	/*
	 * AND A CUT TENSOR'S SLICE IS PACKED STRAIGHT OUT OF X. The gather
	 * below copied columns [k0, k0 + sk) of every row into bscr so the
	 * packer read rows sk apart; the rows packer walks four rows from k0
	 * to the end, which is the same four sequential streams whatever the
	 * row stride is, so the copy buys nothing it reads. Same floats, so
	 * the same halves. Not with AWQ (ks): the scaled copy has to live
	 * somewhere, and that is the gather's other job.
	 */
	direct = pack2_direct() && pack2_rows() && w4_for(g, e->t) && !ks &&
		 !pack_gather() && sk != e->t->k;
	/*
	 * PACK OUT OF X ONLY WHEN THE SLICE IS THE WHOLE
	 * ROW, AND THE BOARD IS WHY.
	 *
	 * A K slice is columns [k0, k0 + sk) of every row, and
	 * this used to copy them into g->bscr so the packer
	 * could read contiguous rows: fourteen bytes moved per
	 * element packed. Handing the packer X and a row
	 * stride removes that round trip, and on a tensor whose
	 * K fits one slice it is free money -- Qwen2.5-1.5B,
	 * whose K is 1536 against a 2048 slice, went from 2628
	 * to 2215 ms of packing.
	 *
	 * On a tensor that is CUT it is a loss, and a large
	 * one. Phi-3.5's K is 3072, so a 2048 slice and a 1024
	 * slice, and the packer walks groups outermost with m
	 * strided reads a group. Reading X the stride is the
	 * whole row, so every line fetched carries columns the
	 * slice does not want and the working set is the whole
	 * activation; reading bscr the stride is the slice, the
	 * lines are all wanted, and the buffer was written
	 * sequentially a moment earlier. Measured on the board:
	 * packing 4384 ms with the gather, 6583 without it, and
	 * the whole matmul entry 21312 against 23724.
	 *
	 * So the gather stays wherever the tensor is sliced,
	 * and int8 keeps it always: it takes a per row maximum
	 * over the slice and quantises into g->bq, which is a
	 * pass over the slice either way.
	 */
	/*
	 * THE ARM, BECAUSE THE FIRST TWO ROUNDS OF THIS WERE
	 * NOISE. Three board runs of phase 9 disagreed by more
	 * than the change: Phi-3.5 packed 4384, 6583 and 3158
	 * ms on paths that should have been the same twice,
	 * and Qwen2.5 2628, 2215 and 3497. Phase 9 runs under
	 * the ondemand governor and packing is CPU work, so a
	 * build against a build measures the governor.
	 * CHARSIU_NPU_PACK_GATHER=1 forces the gather, so one
	 * binary can run both arms in one session.
	 */
	/*
	 * AND ALWAYS WHEN AWQ IS ON, because the scaled
	 * activation has to live somewhere and X is the
	 * caller's. This is the gather's other job: it is the
	 * only buffer on this path that the pack may write
	 * through, so the factor goes on as the columns are
	 * copied rather than in a pass of its own.
	 */
	if (!direct && !(g->exact8 && !ks && ex8_fast()) &&
	    (!w4_for(g, e->t) || sk != e->t->k || pack_gather() || ks)) {
		double tg = now_us();

		for (unsigned r = 0; r < m; r++) {
			const float *xr = X + (size_t)r * e->t->k
					+ s->k0;
			float *dr = g->bscr + (size_t)r * sk;

			if (!ks) {
				memcpy(dr, xr,
				       sk * sizeof(*dr));
				continue;
			}
			for (unsigned kk = 0; kk < sk; kk++)
				dr[kk] = xr[kk] * ks[s->k0 + kk];
		}
		g->bgather_us += now_us() - tg;
	}
	double tpc = now_us();
	if (!w4_for(g, e->t)) {
		/*
		 * int8's scale is per row and taken over THIS K
		 * slice's own range, so it is kept per K slice
		 * for the read back.
		 *
		 * AND IT MULTIPLIES BY THE RECIPROCAL BECAUSE
		 * charsiu_act_q1 DOES. x * (1/d) and x / d are
		 * not the same float: the reciprocal rounds
		 * once and the product rounds again, the divide
		 * rounds once, and a value sitting halfway
		 * between two codes comes out one code apart.
		 * This path divided and the row loop multiplied,
		 * so a batch and its own row-by-row reference
		 * disagreed on a handful of near-zero channels
		 * -- 127 of 49152 on the vision tower's own
		 * shape, one row of 64, mean got/want 1.0007.
		 * Small enough to look like noise and stable
		 * enough to look like structure, which is how it
		 * cost a board round to tell apart.
		 *
		 * THIS ONLY MAKES THE TWO IDENTICAL ON A SINGLE
		 * SLICE. q1's amax is over the whole row and this
		 * one is over sk, so a multi-slice int8 tensor is
		 * quantised FINER here on purpose and cannot
		 * match the row loop to 0.1% -- and should not
		 * be asked to.
		 */
		if (g->exact8) {
			/* d1 is the row's, from exact8_rows; the read back
			 * does not take it from bd1 at all */
			struct qpack_job qj = { g->bscr, g->bq,
						g->bd1x + g->bd1x_r0, sk, 0 };

			if (!ks && ex8_fast()) {
				qj.src = X + s->k0;
				qj.stride = e->t->k;
			}

			memcpy(g->bd1 + (size_t)ki * m, g->bd1x + g->bd1x_r0,
			       (size_t)m * sizeof(*g->bd1));
			if (g->packpool == 1 ||
			    (g->packpool == 2 && m > 1))
				charsiu_parallel_for(exact8_qpack_w, &qj, m);
			else
				exact8_qpack_w(&qj, 0, m);
			/* an outlier is the float half's: a zero here */
			for (unsigned r = 0; npu_osplit_on() && r < m; r++) {
				const struct ex8_out *o =
					g->bout8 + g->bd1x_r0 + r;

				for (unsigned j = 0; j < o->no; j++)
					if ((unsigned)o->oi[j] >= s->k0 &&
					    (unsigned)o->oi[j] < s->k0 + sk)
						g->bq[(size_t)r * sk
						      + (unsigned)o->oi[j]
						      - s->k0] = 128;
			}
		} else if (qpack_plain()) {
			for (unsigned r = 0; r < m; r++) {
				float mx = 0.0f, d1, id1;

				for (unsigned kk = 0; kk < sk; kk++) {
					float v = fabsf(g->bscr[(size_t)r * sk + kk]);

					if (v > mx)
						mx = v;
				}
				d1 = mx > 0.0f ? mx / 127.0f : 1.0f;
				id1 = d1 != 0.0f ? 1.0f / d1 : 0.0f;
				g->bd1[(size_t)ki * m + r] = d1;
				for (unsigned kk = 0; kk < sk; kk++) {
					int q = (int)lrintf(g->bscr[(size_t)r * sk + kk] * id1);

					if (q > 127) q = 127;
					if (q < -127) q = -127;
					g->bq[(size_t)r * sk + kk] = (uint8_t)(q + 128);
				}
			}
		} else {
			struct qpack_job qj = {
				g->bscr, g->bq,
				g->bd1 + (size_t)ki * m, sk, 0
			};

			/* the rows are independent -- each has
			 * its own d1 -- so the pool needs no
			 * grain and the order cannot change */
			if (g->packpool == 1 ||
			    (g->packpool == 2 && m > 1))
				charsiu_parallel_for(qpack_rows,
						     &qj, m);
			else
				qpack_rows(&qj, 0, m);
		}
		charsiu_pack_input(&mm, g->bq, dst,
				   g->bin_stride, s->job.input_zero_point);
	} else if (direct) {
		pack_f16_pooled(g, &mm, X + s->k0, e->t->k, dst,
				g->bin_stride);
		g->bpack_direct++;
	} else if (sk == e->t->k && !pack_gather() && !ks) {
		/* the slice is the whole row, so k0 is 0.
		 * !ks BECAUSE THIS IS NO LONGER THE
		 * COMPLEMENT OF THE GATHER ABOVE: with AWQ on
		 * the gather ran and wrote the scaled copy,
		 * and this branch would pack the caller's
		 * unscaled X straight past it. */
		pack_f16_pooled(g, &mm, X, e->t->k,
				(uint8_t *)g->bin[d][bin_idx(g, ki)].map
				+ bin_off(g, ki),
				g->bin_stride);
	} else {
		pack_f16_pooled(g, &mm, g->bscr, mm.k,
				(uint8_t *)g->bin[d][bin_idx(g, ki)].map
				+ bin_off(g, ki),
				g->bin_stride);
	}
	g->bpackcall_us += now_us() - tpc;
	if (ki < 32)
		g->bpk_mask[d] |= 1u << ki;
}

/*
 * THE REFUSALS OF THE BATCHED PATH, lifted out of npu_matmul_inner unchanged
 * so that charsiu_npu_matmul_group can put every member of a group through
 * them before anything is packed or submitted. 0 means this tensor batches
 * at m rows; -1 means it does not, and the reason has been whined.
 */
static int batch_refused(struct charsiu_npu *g, int id, unsigned m)
{
	const struct npu_entry *e = &g->ent[id];

	/*
	 * int8 IS THE PATH THAT DOES MORE THAN ONE ROW, and that is not a
	 * preference, it is the only thing on this board with evidence.
	 *
	 * npu_gemm_test is EXACT on the int8 accumulator at m = 1, 2, 4 and 8
	 * and at every N from 32 to 2048. w4a16 produces ONE row and no
	 * register makes it produce two: fed the same activation twice, row 1
	 * comes back matching row 0 in 1 of 2048, and every word that differs
	 * between the two streams has been put back one at a time -- the DPU
	 * and RDMA blocks are identical to begin with, the CNA differences are
	 * datatype scaling, CORE 0x301c is inert and 0x3018 is the arithmetic
	 * switch.
	 *
	 * THE LAST SENTENCE OF THIS USED TO BE "the vendor never batches a
	 * weight matmul at all, so there is no M > 1 int4 stream anywhere to
	 * copy", AND IT IS FALSE. It came from reading M off the row count.
	 * The vendor's Llama-3.2-1B .rkllm holds 3328 int4 streams and 2816 of
	 * them -- 85% -- are batched, at M of 16, 24, 32, 40, 48, 64 and 80.
	 * They read as one row because the int4 path carries M on the WIDTH,
	 * so its row count is 1 whatever M is; its fp16 streams put M on the
	 * height, where rows and pixels agree, which is why the two axes were
	 * never told apart. tools/cmp_vendor.py compares on the pixel count now.
	 *
	 * The largest int4 M they emit is 80, which is also where this board's
	 * batched prefill stops being exact -- but that is NOT the same fact
	 * twice: ours is int8 on the height axis and theirs is int4 on the
	 * width. Their int8 head runs 128 rows, one row high like the rest, so
	 * they put M on the width for both weight formats and use the height
	 * for nothing but fp16 attention. Our 80 is therefore a property of an
	 * arrangement they never use, and board_rows_sweep.sh now asks both.
	 *
	 * So every word of the paragraph above is about the HEIGHT axis, which
	 * is the one that produces a single row. What has never run on this
	 * board is the width axis, and that is now the only form of this the
	 * vendor is known to use.
	 *
	 * Batching amortises the weight bytes over m rows, which is exactly
	 * what makes int8's extra byte cheap: at m = 32 the same weights serve
	 * thirty two rows either way.
	 */
	/*
	 * int4 PRODUCES ONE ROW AND MUST REFUSE, and this guard was removed
	 * by the commit that taught this function int8.
	 *
	 * w4a16 computes exactly one row whatever it is asked for. Five rounds
	 * established that: fed the SAME activation twice, row 1 comes back
	 * matching row 0 in 1 of 2048, the DPU and RDMA blocks are identical to
	 * a stream that does two rows, and every CNA word that differs was put
	 * back one at a time. Adding int8 replaced the refusal with a comment
	 * about int8 being the path with evidence, and left nothing stopping
	 * int4 from taking it.
	 *
	 * The board said so immediately and in the only way that counts. An
	 * int4 prompt came back "ITES  (un- a- -  ( -  ' \ l'" at a very
	 * respectable 37.46 tok/s, which is the speed of a wrong answer, and
	 * the default config passes CHARSIU_NPU_W4V=1 -- so this was every
	 * int4 model with a prompt of two tokens or more.
	 *
	 * The caller falls back to a row at a time, which is correct and is
	 * what int4 did before any of this existed.
	 *
	 * CHARSIU_NPU_W4_BATCH=1 LIFTS IT, and only together with
	 * CHARSIU_M_AXIS=w. The height axis is the form five rounds proved
	 * writes one row, so letting it batch would just reproduce the wrong
	 * answer at 37 tok/s again. The width axis is what the vendor's own
	 * stream does and what charsiu now matches it on, and it has never been
	 * on this board -- so it is an experiment with a switch, not a default.
	 * llama_batch_probe checks every row before it times anything.
	 */
	/*
	 * THE INT8 DEVICE OF A WIDTH MIX HAS THE SAME SURFACE, IN PAIRS OF
	 * ROWS, and was never asked: a last chunk of 33 rows read ppl 42.23 on
	 * Qwen3-0.6B's default mix against 31.12 at 32. Only the width law is
	 * shared; the rest of w4_batch_why_not is the four bit format's own.
	 * An eight bit device opened on its own is left as it was, unmeasured.
	 */
	if (g->exact8 && !charsiu_acc_width_ok(m) &&
	    !charsiu_env_flag("CHARSIU_NPU_W4_ANYM", 0)) {
		whine(g, "an odd batch width, which the int8 device's surface "
			 "of row pairs cannot hold", (unsigned)e->t->k, m);
		return -1;
	}
	if (w4_for(g, e->t)) {
		const char *why = w4_batch_why_not(m);

		if (why) {
			whine(g, why, (unsigned)g->ent[id].t->k,
			      (unsigned)g->ent[id].t->n);
			return -1;
		}
	}
	/*
	 * AWQ'S FACTOR WAS NOT APPLIED ON THIS PATH, AND NOTHING SAID SO.
	 *
	 * npuquant scales the weights by kscale[k] and leaves the inverse for
	 * the caller to put on the ACTIVATION. Two places did it: the single
	 * matvec, and a group whose members share one factor. This one did
	 * not. `kscale` appeared exactly twice in this file and neither
	 * occurrence was here, so a batched prefill with CHARSIU_NPU_AWQ set
	 * multiplied scaled weights by an unscaled input.
	 *
	 * charsiu_npu_add's own note says "paths that cannot, refuse" and
	 * prices the failure -- ppl 75.17 off against 65233808 on. That
	 * refusal had never been written; it was written, and it cost the
	 * batch on every AWQ tensor.
	 *
	 * IT NOW APPLIES THE FACTOR INSTEAD, at the gather, which is the
	 * fix the refusal's own note asked for. Three things had to move:
	 *
	 *   - the gather is no longer optional when kscale is set, because
	 *     the packer reads X directly on the shipped w4 shape and there
	 *     is nowhere to put a scaled copy but bscr;
	 *   - the branch below that packs straight from X takes !ks, since
	 *     the condition it mirrors is no longer its complement;
	 *   - the reuse key carries kshash, because the bytes in a device's
	 *     BO are X times ONE TENSOR'S factor and every other field of
	 *     that key said hit. reusekey.h has the whole of that.
	 *
	 * CHARSIU_NPU_AWQ_BATCH=0 PUTS THE REFUSAL BACK, so one binary runs
	 * both arms. With AWQ off there is no kscale and neither arm does
	 * anything; the point of the switch is that the board can price the
	 * batch against a known-correct row-at-a-time fallback without a
	 * rebuild, and go back to it if prefill and decode disagree.
	 */
	if (g->ent[id].t->kscale && !charsiu_env_flag("CHARSIU_NPU_AWQ_BATCH", 1)) {
		whine(g, "AWQ's factor is applied a row at a time by request",
		      (unsigned)g->ent[id].t->k, (unsigned)g->ent[id].t->n);
		return -1;
	}
	/*
	 * THE INPUT SURFACE HAS A CEILING AND WE FOUND IT BY GOING OVER IT.
	 *
	 * On the width axis the surface is (k_slice / 32) * m CBUF entries.
	 * charsiu_emit_job splits the CBUF window above 4096 of them, a rule
	 * read off the vendor's own file -- and its LARGEST split sample is
	 * 5120, which is 2048 at m = 80. Above that nothing in that file says
	 * what the stream should look like, and the board says our guess is
	 * wrong. Nine cells, all of them:
	 *
	 *   surf 2560 3840 4096 5120   right    (1024x80, 1536x80, 4096x32, 2048x80)
	 *   surf 7680 10240            WRONG    (3072x80, 4096x80)
	 *   surf 1024 2048 3072        right    (1024x32, 2048x32, 3072x32)
	 *
	 * so the bound is in (5120, 7680] and 5120 is exactly where the
	 * evidence stops. A wider surface than that is extrapolation, and this
	 * refuses it rather than computing a wrong answer quietly.
	 *
	 * IT IS NOT A SIZE LIMIT ON K, which is what three earlier readings
	 * of this thought it was. K = 4096 is fine at m = 32 and wrong at
	 * m = 80; a single dispatch at K = 4096, N = 1536, m = 80 is EXACT
	 * (phase 15). Only the product moves it.
	 *
	 * AND THE FIX, IF SOMEBODY WANTS THESE WIDTHS, IS NOT A BIGGER
	 * NUMBER HERE. It is whatever the vendor emits above 5120, which is a
	 * third window state nothing on disk has ever shown -- so it has to be
	 * searched for, not derived.
	 *
	 * AND THERE IS NOTHING TO SEARCH FOR, at least not in this file.
	 * The census above quoted 5120 as "its LARGEST SPLIT SAMPLE", which is
	 * a sample and reads like one. The whole file, all 8808 convolutions
	 * of Llama-3.2-1B-rk3576-w4a16 (tools/rkllm_regcmd.py, 2026-09-05):
	 *
	 *   max input surface   5120
	 *   above 5120          0 dispatches
	 *
	 * and it holds that ceiling by LOWERING M AS K RISES, which is the
	 * same trade this guard forces on us and not a workaround for it:
	 *
	 *   K 2048  ->  m 80   surface 5120
	 *   K 4096  ->  m 40   surface 5120
	 *   K 3968  ->  m 33   surface 4092
	 *   K 3744  ->  m 35   surface 4095
	 *
	 * So 5120 is not a conservative reading of the vendor, it IS the
	 * vendor, and KMAX 2048 at a chunk of 80 is its widest configuration
	 * exactly. Whatever is above the line, the closed stack does not go
	 * there either.
	 *
	 * 5120 IS MEASURED, AND ITS CAUSE IS NOT KNOWN. Read it as a fence
	 * post, never as an explanation.
	 *
	 * Walking the surface directly, one slice, K held at 4096 so that it is
	 * 128 * m:
	 *
	 *     4096   exact        6144   WRONG
	 *     5120   exact        7168   WRONG
	 *                         8192   WRONG
	 *
	 * so the line is in (5120, 6144] and 5120 is the last value measured
	 * good. It is also, independently, the largest surface in the vendor's
	 * own file. Two lines of evidence landing on one number is why the
	 * guard sits there.
	 *
	 * FIVE EXPLANATIONS HAVE FITTED THIS AND DIED, in order: the CBUF
	 * split pair (already in job.c and already right), K on its own
	 * (K = 4096 is fine at m = 32), K * N at 2 MiB (killed by a single
	 * dispatch at 3072 KiB), the core pair (identical on one core), and
	 * window 1's base at 0x1c00 = 7168, which sat in the gap the data left
	 * and was killed by 6144 failing. Each fitted everything known when it
	 * was proposed. The bound has held and every story about it has not.
	 *
	 * AND TIGHTENING IT BUYS NOTHING. At 6144, the far end of the
	 * bracket, KMAX 3072 still needs a chunk of 53 and K at m = 80 still
	 * stops at 2457 -- no width becomes reachable that is not reachable
	 * now, and phase 11 measured a chunk of 96 tied with 80 anyway.
	 */
	{
		unsigned kw = 0, i;

		for (i = 0; i < e->count; i++) {
			unsigned sk = (unsigned)g->slot[e->first + i].job.mm.k;

			if (sk > kw)
				kw = sk;
		}
		/*
		 * AND IT ONLY MEANS ANYTHING ON THE WIDTH AXIS. (kw / 32) * m
		 * IS THE WIDTH AXIS'S SURFACE AND NOBODY ELSE'S: charsiu_emit_job
		 * sets inw = m only when wide, so on the height axis the input is
		 * one column of m rows and the surface is 1 * m -- three orders
		 * smaller and nowhere near any ceiling. job.c had already written
		 * down that a rule read off int4 must not reach int8, and this
		 * guard shipped without the gate and reached it anyway.
		 *
		 * IT COST THE VISION TOWER, which is the one caller that opens
		 * want_w4 = 0 with a wide K. SmolVLM-256M's ffn_down is K = 3072
		 * and charsiu_pool_rows batches 64 rows, so (3072 / 32) * 64 is
		 * 6144 -- the first cell in the int4 bracket above -- and all
		 * twelve of them plus the idefics3 projector were refused. The
		 * scoreboard's encoder went 5.57 s to 31.0 s, the pool reported
		 * "73 asked and 13 fell back", and 87.6% of the run was ffn
		 * matmuls with only 1287 ms of it on the hardware. Gated, the
		 * same board reads 5.37 s, 0 fell back, ffn 962 ms.
		 *
		 * 15.5 s IS THE WRONG BASELINE and I quoted it first: that is
		 * board_modalities' vision number from a different round, not
		 * this scoreboard's encoder.
		 *
		 * whisper opens want_w4 = 0 too and escaped only by being small:
		 * its widest K is 4 * n_audio_state, which is 2048 at base and
		 * 4096 entries at 64 rows, just under.
		 */
		/*
		 * AND THE HEIGHT AXIS HAS ITS OWN LINE. Phase 19 walked it on
		 * int8: (K / 32) * rows of 4096, 6144, 7680 and 8192 exact,
		 * 8960 and 10240 wrong on every row -- with K alone (128 at 32
		 * rows) and the output (122880 floats) both exact, so it is the
		 * input surface again, in (8192, 8960]. The same hatch lifts it
		 * for the probe that walks it.
		 */
		if (!charsiu_m_axis_wide_for(w4_for(g, e->t))) {
			if (!charsiu_env_flag("CHARSIU_NPU_ANY_SURFACE", 0) &&
			    (size_t)(kw / 32) * m > 8192) {
				whine(g, "the input surface on the height axis is "
				      "past 8192, where the board says every row "
				      "comes back wrong", kw, m);
				return -1;
			}
			kw = 0;
		}
		/*
		 * AND A PROBE HAS TO BE ABLE TO ASK ABOUT WHAT THIS
		 * REFUSES. w4_batch_why_not learned this already and says so
		 * above itself: asking is how every line of its table was
		 * measured and the only way any of it gets re-measured. This
		 * guard shipped without the hatch and the very next round --
		 * phase 16, one tensor sliced, the rung this fault has been
		 * missing all week -- came back with its two interesting cells
		 * REFUSED BY IT. Nothing but a probe should set this.
		 */
		if (!charsiu_env_flag("CHARSIU_NPU_ANY_SURFACE", 0) &&
		    (size_t)(kw / 32) * m > 5120) {
			/*
			 * CHARSIU_NPU_KFIT IS THE LIKELY WAY TO GET HERE, and
			 * the two are in direct conflict at the shipped width.
			 * KFIT widens the last slice to kmax + K % kmax, which
			 * at KMAX 2048 is 2816 on Qwen2.5 and gemma-3-1b and
			 * 3584 on tinyllama -- 7040 and 8960 entries at a chunk
			 * of 80, both past this. So turning KFIT on there does
			 * not make the batch faster, it makes there be no batch:
			 * this returns -1 and the caller falls back a row at a
			 * time. It was measured +7.3% on gemma-3-1b back when
			 * KMAX was 1024 and the widest it produced was 1792.
			 */
			whine(g, g->kfit
			      ? "KFIT widened a slice past the input surface "
				"ceiling, so this tensor is not batched at all"
			      : "the input surface is past the widest the "
				"vendor's own file ever splits", kw, m);
			return -1;
		}
	}
	if (e->n_npu != (unsigned)e->t->n) {
		/* a CPU share would have to be batched too, and is not */
		whine(g, "batched cannot split rows with the CPU",
		      (unsigned)e->t->k, (unsigned)e->t->n);
		return -1;
	}
	return 0;
}

/*
 * AN EARLY RETURN WITH A DEVICE STILL COMPUTING. The pipe leaves one device
 * submitted across the next device's pack and read; a fault in between must
 * not hand the next call an input buffer the hardware is still reading. One
 * prep is the wait; the fini hands the buffer back, as batch_outbuf does.
 */
static void pipe_drain_one(struct charsiu_npu *g, struct npu_outbuf *ob,
			   int d)
{
	if (d < 0 || !(ob->busy & (1u << d)))
		return;
	charsiu_bo_prep(g->dev[d], &ob->bo[d], 2000000000);
	charsiu_bo_fini(g->dev[d], &ob->bo[d]);
	ob->busy &= ~(1u << d);
}

static int npu_mtile_try(struct charsiu_npu *g, const int *ids, unsigned n,
			 const float *X, unsigned m, float *const *Ys);

static int npu_matmul_inner(struct charsiu_npu *g, int id, const float *X,
			    unsigned m, float *Y, int defer)
{
	struct npu_entry *e;
	struct npu_outbuf *ob;
	struct charsiu_joblist jl = { 0 };
	double t0, tprep = now_us();

	if (g->dead || id < 0 || (unsigned)id >= g->n_ent || m < 2)
		return -1;
	if (flush_at(g, 3))
		return -1;
	/* every refusal the batched path makes, in one place so a grouped
	 * call can ask the same questions of each member before it packs */
	if (batch_refused(g, id, m))
		return -1;
	e = &g->ent[id];
	/* exact8 packs every call from X and reads every call itself */
	if (g->exact8) {
		defer = 0;
		g->reuse_ask = 0;
	}
	/* ROW TILES, when asked and when this call can take them; 1 is a
	 * decline with nothing done. A deferred read keeps the untiled call:
	 * the deferral machinery is one tensor's one buffer. */
	if (!defer) {
		int tr = npu_mtile_try(g, &id, 1, X, m, &Y);

		if (tr <= 0)
			return tr;
	}
	if (g->exact8 && exact8_rows(g, X, m, (unsigned)e->t->k))
		return -1;
	/*
	 * AN int8 TENSOR MAY NOT DEFER ITS GATHER, and this cost two
	 * board rounds to find.
	 *
	 * The int8 read back multiplies each accumulator by g->bd1[ki*m + r],
	 * the per ROW activation scale that the same call's PACK computed --
	 * and `bd1` is one array on the pool, sized for one call. Defer the
	 * gather and the NEXT tensor's pack overwrites it before the deferred
	 * read gets there. The w4 branch of that same loop reads a per channel
	 * scale off the SLOT and does not care.
	 *
	 * It is a wrong answer with nothing reporting one, and it is data
	 * dependent: it bites only when the deferred tensor is the int8 kind,
	 * so tests/board_text_all.sh caught it at five models of nine while
	 * Llama-3.2-1B, whose tensors at these call sites are all w4, passed
	 * every single-model check.
	 *
	 * THE DIAGNOSTIC THAT NAMED IT: CHARSIU_NPU_DEFER_READ=2 records the
	 * deferral and then flushes it before returning, so the same
	 * record-and-restore machinery runs at the moment the plain path would
	 * have. 0 of 9 differing there against 5 of 9 at =1 -- which proved the
	 * machinery right and put the fault in what changes BETWEEN the two
	 * calls. After that the field is found by reading the list rather than
	 * by guessing.
	 */
	{
		unsigned nslots[2] = { 0, 0 }, wide = 0, most;

		for (unsigned i = 0; i < e->count; i++) {
			const struct npu_slot *s = &g->slot[e->first + i];

			nslots[s->di]++;
			if (s->job.mm.n > wide)
				wide = (unsigned)s->job.mm.n;
		}
		most = nslots[0] > nslots[1] ? nslots[0] : nslots[1];
		if (batch_bufs(g, m, e->k_slices, most))
			return -1;
		/*
		 * SIZED FOR THIS TENSOR'S OWN WIDEST SLICE, not for nmax.
		 * attn_q is 2048 wide and the head is 8192; one buffer for both
		 * makes attn_q pay the head's cache maintenance on every call.
		 */
		g->bout_stride = (size_t)wide * m * 4;
		/*
		 * AND SHARED WITH EVERY TENSOR OF THE SAME SHAPE, which is
		 * where 652 ms of a 1811 ms batched matmul went. The buffer this
		 * hands back is sized (wide, most, m) and nothing else, so the
		 * two lines above still decide its bytes -- what changed is that
		 * ffn_gate and ffn_up, and all 32 of them across the layers, now
		 * ask for one buffer between them instead of 32.
		 *
		 * AND THAT CLOSES `prep`. It was 26% of a batched matmul;
		 * removing the zero of Y, which was the whole of the hypothesis
		 * at the time, moved it 12%. The allocation was the other half,
		 * and it was the half nobody had counted.
		 *
		 * ONE TENSOR IS IN FLIGHT AT A TIME, which is what makes that
		 * safe. There is no thread in this path: llama.c's prefill calls
		 * matmul_rows for one projection at a time and charsiu_pool_rows
		 * walks its chunks in a loop, and this function does not return
		 * until it has fenced and read every device it submitted to.
		 * batch_outbuf holds the net under the paths where it returns
		 * early anyway.
		 */
		ob = batch_outbuf(g, wide, most, m);
		if (!ob)
			return -1;
		g->last_ob = ob;
		g->last_id = id;
	}
	if (flush_at(g, 4))
		return -1;

	/*
	 * THE ZERO OF Y WAS 26% OF A BATCHED MATMUL, and it was a whole
	 * extra pass over the output for nothing.
	 *
	 * The gather accumulates -- `yr[j] += ...` -- because a tensor's K
	 * slices each contribute a partial sum, so Y had to start at zero. At
	 * m = 32 on Llama-3.2-1B that is 64.6 MB zeroed and then 64.6 MB
	 * written, and the board measured the zero at 155 ms of a 600 ms
	 * matmul: 417 MB/s, the same rate at every width, which is what says
	 * it is the memset and not the allocation beside it.
	 *
	 * So the FIRST contribution to an output range assigns and the rest
	 * accumulate, and nothing is zeroed but a byte per n slice.
	 *
	 * THE FLAG IS PER OUTPUT RANGE, NOT PER K SLICE, and that is not a
	 * detail. The same output range's ki = 0 and ki = 1 can land on
	 * DIFFERENT devices -- deal_pick makes no promise at all about which,
	 * and the index deal it replaced did not either once ns was odd -- and
	 * the read loop walks devices outermost, so ki = 1 can be read first.
	 * "ki == 0 assigns" would have clobbered it.
	 */
	g->bseen_dev = 0;
	if (g->bseen_n < e->n_slices) {
		unsigned char *t2 = realloc(g->bseen, e->n_slices);

		if (!t2) {
			whine(g, "the first-write flags would not allocate",
			      e->n_slices, 0);
			return -1;
		}
		g->bseen = t2;
		g->bseen_n = e->n_slices;
	}
	memset(g->bseen, 0, e->n_slices);
	g->btailf = tail_fuse_for(g, e);
	/*
	 * THE CONTROL FOR ALL OF THE ABOVE, because assign-on-first-write
	 * is the one thing here that can hand back a caller's stale buffer.
	 *
	 * If an output range never gets a first write -- a slice skipped, a
	 * count off by one, a flag set for a range nothing covers -- then with
	 * the memset gone Y keeps whatever was in it, and what was in it is
	 * the PREVIOUS token's answer. That is invisible on a fresh buffer, it
	 * is invisible whenever the stale value happens to be close, and it
	 * looks exactly like the intermittent wrong text gemma4 and phi3 are
	 * producing: right ten runs, then a sentence about practicing.
	 *
	 * CHARSIU_NPU_BATCH_ZERO=1 puts the whole-buffer zero back. It costs
	 * the 26% this optimisation bought and it decides the question: if the
	 * text goes right and STAYS right, the first-write bookkeeping is
	 * wrong; if it stays wrong, this whole family is excluded and nobody
	 * has to think about it again.
	 */
	if (batch_zero())
		memset(Y, 0, (size_t)m * e->t->n * sizeof(*Y));
	g->bprep_us += now_us() - tprep;
	t0 = now_us();

	/*
	 * ONE SUBMIT PER DEVICE FOR THE WHOLE PROJECTION, and both issued
	 * before either is waited on, which is what decode does. The fence was
	 * 5072 ms of a 7448 ms report when this waited on every slice.
	 */
	/*
	 * REUSE IS DECIDED PER DEVICE. Each device's key says whether ITS
	 * input BO already holds this X at this width for this K; the caller's
	 * declaration says whether that is allowed to matter. Either alone
	 * packs that device. A device this tensor has no slot on is neither
	 * packed nor read, and its key is left describing what is there.
	 */
	uint8_t zp = g->slot[e->first].job.input_zero_point;
	/*
	 * AWQ's per-k factor, or NULL. It is a property of the TENSOR, so it
	 * is read once here and not per device or per slice; kshash is what
	 * the reuse key compares, and npuquant leaves it 0 when kscale is
	 * NULL, so the key needs no branch of its own.
	 */
	const float *ks = e->t->kscale;
	uint64_t ksh = e->t->kshash;

	/*
	 * A LEADER DROPS EVERY KEY FIRST, on the devices this tensor will
	 * not pack as much as on the ones it will: the caller not declaring
	 * its input unchanged means X is new everywhere. reusekey.h has the
	 * round that found out (phase 22: q on core 0, gate on core 1, up
	 * back on core 0 reading the attention input).
	 */
	if (!g->reuse_ask)
		reuse_keys_drop(g->bin_key, sizeof(g->bin_key) / sizeof(g->bin_key[0]));

	if (flush_at(g, 5))
		return -1;

	/* see mm_pipe: fly is the device submitted and not yet fenced, fenced
	 * and readd the devices the loop has already fenced and read */
	const int pipe = mm_pipe_for(g, m);
	int fly = -1;
	unsigned fenced = 0, readd = 0;

	pack2_call_reset(g);

	for (unsigned dd = 0; dd < g->ndev; dd++) {
		unsigned d = g->ndev == 2 && submit_first() ? dd ^ 1u : dd;
		unsigned nt = 0, nh = 0, done_ki = 0, use_ki = 0, need = 0;
		double tp = now_us();

		for (unsigned i = 0; i < e->count; i++)
			if (g->slot[e->first + i].di == d)
				need |= 1u << (i / e->n_slices);
		int reuse = g->reuse_ask &&
			    reuse_key_hit(&g->bin_key[d], X, m, e->t->k, zp,
					  need, ksh);

		if (g->reuse_ask) {
			const struct reuse_key *bk = &g->bin_key[d];

			if (reuse) {
				g->reuse_hits++;
			} else {
				g->reuse_misses++;
				if (!bk->valid)
					g->reuse_why[0]++;
				else if (bk->x != X)
					g->reuse_why[1]++;
				else if (bk->m != m || bk->k != e->t->k ||
					 bk->zp != zp)
					g->reuse_why[2]++;
				else if (bk->ksh != ksh)
					g->reuse_why[4]++;
				else
					g->reuse_why[3]++;
			}
		}
		if (!reuse)
			g->bin_key[d].valid = 0;   /* until this device's pack lands */
		/*
		 * NO PREP ON A BUFFER ONLY THE DEVICE READS, the way the row
		 * path already does with `in` (CHARSIU_NPU_INPREP puts it
		 * back). PREP_BO is a fence wait on WRITERS plus
		 * dma_sync_sgtable_for_cpu over the whole object, and neither
		 * does anything for a buffer the hardware never writes and the
		 * CPU is about to overwrite; the FINI that cleans the CPU's
		 * writes out to the device stays. Phase 20 priced the batched
		 * call's "pack" at 22 ms a pass for FOUR rows -- 150 us a call,
		 * which is not 16 KB of packing, it is the ioctls: two preps
		 * and two finis a device a call.
		 */
		/*
		 * AND BEYOND 32 SLICES THE BITMAP STOPS BEING A BITMAP.
		 *
		 * done_ki and use_ki are u32 and `1u << ki` is undefined past
		 * 31. That was harmless while one buffer held every slice and
		 * the flush covered all of them whatever the mask said; with a
		 * buffer per slice a lost bit is a MISSING FLUSH, which is
		 * wrong data rather than slow data. So a slice at or past 32 is
		 * treated as always present -- it flushes and it is listed --
		 * which costs nothing on any model this runtime has run
		 * (Phi-3.5's eight is the widest) and cannot be wrong.
		 */
		/*
		 * WHICH SLICES THIS DEVICE TOUCHES, computed from the slots
		 * rather than from done_ki, because a REUSING call packs
		 * nothing and still READS them. done_ki is what was written and
		 * decides the flush; use_ki is what the hardware will read and
		 * decides the handle list.
		 */
		for (unsigned i = 0; i < e->count; i++)
			if (g->slot[e->first + i].di == d &&
			    i / e->n_slices < 32)
				use_ki |= 1u << (i / e->n_slices);
		if (g->inprep) {
			if (!reuse)
				for (unsigned ki = 0; ki < g->bin_nks; ki++)
					if (bin_used(g, ki, use_ki))
						charsiu_bo_prep(g->dev[d],
							&g->bin[d][ki],
							1000000000);
			charsiu_bo_prep(g->dev[d], &g->breg[d], 1000000000);
		}
		for (unsigned ki = 0; ki < g->bin_nks; ki++)
			if (bin_used(g, ki, use_ki))
				g->handles[nh++] = g->bin[d][ki].handle;

		/*
		 * ONCE PER K SLICE, NOT ONCE PER SLOT.
		 *
		 * A tensor's slots are n_slices wide by k_slices deep, and every
		 * slot in a K column reads the SAME activation. Packing inside
		 * the slot loop packed it n_slices times over -- sixteen times
		 * for the output head -- and the time split says packing is 259
		 * ms of a 758 ms pass at m = 32. The regions were already
		 * indexed by K slice; this stops writing each one repeatedly.
		 */
		for (unsigned i = 0; i < e->count; i++) {
			const struct npu_slot *s = &g->slot[e->first + i];
			unsigned ki = i / e->n_slices;

			if (reuse || s->di != d || ((done_ki >> ki) & 1u))
				continue;
			done_ki |= 1u << ki;
			batch_pack_slice(g, e, s, ki, d, X, m, ks);
		}

		double tpe = now_us();

		for (unsigned i = 0; i < e->count; i++) {
			const struct npu_slot *s = &g->slot[e->first + i];
			unsigned ki = i / e->n_slices;
			struct charsiu_job job = s->job;
			size_t nreg;

			if (s->di != d)
				continue;
			job.mm.m = m;
			job.input_addr = (uint32_t)g->bin[d][bin_idx(g, ki)].dma_address
				       + (uint32_t)bin_off(g, ki);
			job.output_addr = (uint32_t)ob->bo[d].dma_address
					+ (uint32_t)(nt * g->bout_stride);
			nreg = charsiu_emit_job(&job,
					(uint64_t *)((uint8_t *)g->breg[d].map + (size_t)nt * 4096),
					4096 / 8);
			if (!nreg) {
				whine(g, "the batched register stream came back empty",
				      (unsigned)job.mm.k, (unsigned)job.mm.n);
				for (unsigned kj = 0; kj < g->bin_nks; kj++)
					if (bin_used(g, kj, done_ki))
						charsiu_bo_fini(g->dev[d],
							&g->bin[d][kj]);
				charsiu_bo_fini(g->dev[d], &g->breg[d]);
				pipe_drain_one(g, ob, fly);
				return -1;
			}
			g->tasks[nt].regcmd = (uint32_t)g->breg[d].dma_address
					    + (uint32_t)(nt * 4096);
			g->tasks[nt].regcmd_count = (unsigned)nreg;
			g->handles[nh++] = s->wt.handle;
			g->handles[nh++] = s->coef.handle;
			nt++;
			g->weight_mb += (double)charsiu_weight_bytes(&s->job.mm) / 1e6;
		}
		g->bpack_emit_us += now_us() - tpe;
		tpe = now_us();
		/* ONLY WHAT WAS WRITTEN. done_ki is the bitmap of K slices
		 * this call packed into this device; a slice nobody touched
		 * holds bytes the hardware already read and needs no flush. */
		bin_flush(g, d, reuse ? 0 : done_ki, nt);
		g->bpack_fini_us += now_us() - tpe;
		g->bpack_us += now_us() - tp;
		/*
		 * THIS device's BO now holds X -- but only if a slice was
		 * actually packed into it. A tensor with no slot here wrote
		 * nothing, and the key must not claim otherwise.
		 */
		if (!reuse && done_ki)
			reuse_key_set(&g->bin_key[d], X, m, e->t->k, zp,
				      done_ki, ksh);
		if (!nt)
			continue;
		/* THE PIPE: the other core finishes before this one starts,
		 * which is the guard below, only fenced after this device's
		 * pack instead of before it */
		if (pipe && fly >= 0) {
			double w = fence_bo(g, (unsigned)fly, &ob->bo[fly]);

			fence_width(g, (unsigned)(g->bout_stride
						  / ((size_t)m * 4)),
				    w, mac_for_dev(g, e, (unsigned)fly, m));
			ob->busy &= ~(1u << fly);
			fenced |= 1u << fly;
		}
		tp = now_us();
		jl.tasks = g->tasks;
		jl.task_count = nt;
		jl.in_handles = g->handles;
		jl.in_count = nh;
		jl.out_handles = &ob->bo[d].handle;
		jl.out_count = 1;
		if (charsiu_submit_jobs(g->dev[d], &jl, 1)) {
			g->strikes = 3;
			g->dead = 1;
			return -1;
		}
		g->submits++;
		/* from here the hardware owns this buffer, and batch_outbuf is
		 * the one that has to know it if this call returns before the
		 * fence below clears it again */
		ob->busy |= 1u << d;
		g->bsub_us += now_us() - tp;
		if (pipe) {
			/* and the fenced device is read while this one runs */
			if (fly >= 0 && !defer) {
				if (batch_read_device(g, e, ob, (unsigned)fly,
						      Y, m)) {
					pipe_drain_one(g, ob, (int)d);
					return -1;
				}
				readd |= 1u << fly;
			}
			fly = (int)d;
			continue;
		}
		/*
		 * THE CORE PAIR, AND THE ONE KNOB THAT REMOVES IT.
		 *
		 * Batched w4a16 is bit exact on ONE core and wrong on two, and
		 * the board has now said so three ways: m = 8 is 62 of 64 on two
		 * cores and 64 of 64 at worst 0.00e+00 on one; m = 10 is 79 of
		 * 80 against 80 of 80; and phi3 at width 24 is wrong 26 runs of
		 * 32 across two two-core arms and 0 of 16 on one core. The 33
		 * misses of the uncapped m = 8 pass are all ROW 0 of the n =
		 * 8192 tensors, and one core has none of them.
		 *
		 * The two cores share the CBUF and take different windows
		 * (charsiu_job.cbuf_window = di), so the collision is not the
		 * window index. What it IS has not been found, and the shape of
		 * the evidence says it does not have to be: the loop above puts
		 * both devices in flight at once, which is right for decode --
		 * m = 1 has never shown this -- and is the only thing a batched
		 * submit does that a single one does not.
		 *
		 * Waiting on each device before submitting the next means the
		 * two never run together. That is ON by default now: the board
		 * round that priced it found the overlapped default wrong 13 of
		 * 16 and the serialised one 0 of 16, on the same freshly booted
		 * card, in the same minute. CHARSIU_NPU_BATCH_PARALLEL=1 puts
		 * the overlap back, and returns wrong text when it does.
		 */
		if (batch_serial_for(m) && g->ndev > 1) {
			double w = fence_bo(g, d, &ob->bo[d]);

			/* bout_stride is wide * m * 4, and `wide` itself is
			 * scoped to the block that set it */
			fence_width(g, (unsigned)(g->bout_stride
						  / ((size_t)m * 4)),
				    w, mac_for_dev(g, e, d, m));
			ob->busy &= ~(1u << d);
		}
	}

	/*
	 * THE PREVIOUS TENSOR'S GATHER GOES HERE, BETWEEN THIS SUBMIT AND
	 * THIS FENCE, which is the only place in the call where the hardware is
	 * busy and the CPU is not.
	 *
	 * It is not a correctness hazard for THIS tensor: the deferred read
	 * writes a different Y and reads a different buffer object, and
	 * batch_outbuf has already refused to hand this call a buffer that owes
	 * one. What it does need is the deferred tensor's own g->bseen, which
	 * npu_flush_pending swaps in.
	 */
	if (flush_at(g, 1))
		return -1;

	/*
	 * both submitted, then both waited on: that is the point.
	 *
	 * AND THE GATHER MAY BE PUT OFF. `defer` means the caller has another
	 * INDEPENDENT matmul to issue next -- gate and up, or q and k, which
	 * multiply one RMSNorm output and are adjacent calls in llama.c -- so
	 * this tensor's answer can stay in its device buffer and be gathered
	 * while THAT job runs. npu_flush_pending does it, from just after the
	 * next call's submit; batch_outbuf refuses to hand out a buffer that
	 * still owes one.
	 */
	for (unsigned d = 0; d < g->ndev; d++) {
		if (!((fenced >> d) & 1u)) {
			double w = fence_bo(g, d, &ob->bo[d]);

			/* the WHOLE fence of this device is charged to this
			 * tensor's width; when the two devices are waited
			 * together the second one's wait is mostly already
			 * over, which is why the calls are counted too */
			fence_width(g, (unsigned)(g->bout_stride
						  / ((size_t)m * 4)),
				    w, mac_for_dev(g, e, d, m));
		}
		ob->busy &= ~(1u << d);
		if (!defer && !((readd >> d) & 1u) &&
		    batch_read_device(g, e, ob, d, Y, m))
			return -1;
	}
	/*
	 * THE REFERENCE GATHER, taken here because here is where the plain
	 * path would have taken it: same bseen, same bout_stride, same bd1,
	 * same everything. The flush compares its own answer against this one
	 * and names the first element that differs.
	 */
	if (defer && defer_check()) {
		size_t want = (size_t)m * e->t->n;
		unsigned char *sv = malloc(g->bseen_n ? g->bseen_n : 1);

		if (sv && g->pend.shadow_n < want) {
			float *t4 = realloc(g->pend.shadow,
					    want * sizeof(*t4));

			if (t4) {
				g->pend.shadow = t4;
				g->pend.shadow_n = want;
			}
		}
		if (sv && g->pend.shadow_n >= want) {
			unsigned d2;

			memcpy(sv, g->bseen, g->bseen_n);
			/* START FROM WHAT Y HOLDS. The gather assigns on
			 * the first write to a range and accumulates after,
			 * so anything no range covers stays whatever was
			 * there -- and Y will keep the same stale bytes. A
			 * shadow that started from zero would differ there
			 * for a reason that is not the bug. */
			memcpy(g->pend.shadow, Y, want * sizeof(float));
			for (d2 = 0; d2 < g->ndev; d2++)
				batch_read_device(g, e, ob, d2,
						  g->pend.shadow, m);
			tail_scale_apply(g, e, g->pend.shadow, m, g->btailf);
			memcpy(g->bseen, sv, g->bseen_n);
		}
		free(sv);
	}
	if (defer) {
		/* A SNAPSHOT, not a pointer: the next call resets g->bseen */
		if (g->bseen_n > g->pend.bseen_n) {
			unsigned char *t2 = realloc(g->pend.bseen, g->bseen_n);

			if (!t2)
				defer = 0;
			else {
				g->pend.bseen = t2;
				g->pend.bseen_n = g->bseen_n;
			}
		}
		if (defer) {
			memcpy(g->pend.bseen, g->bseen, g->bseen_n);
			g->pend.bseen_live = g->bseen_n;
			if (g->bd1 && g->bd1_n) {
				if (g->pend.bd1_n < g->bd1_n) {
					float *t3 = realloc(g->pend.bd1,
						g->bd1_n * sizeof(*t3));

					if (t3) {
						g->pend.bd1 = t3;
						g->pend.bd1_n = g->bd1_n;
					}
				}
				/* NOT `defer = 0` HERE: this block is already
				 * inside `if (defer)`, so clearing it does not
				 * stop pend.live being set two lines down. A
				 * snapshot that did not happen would then be
				 * restored over the live array. Mark it absent
				 * instead and let the flush skip the swap. */
				if (g->pend.bd1_n >= g->bd1_n)
					memcpy(g->pend.bd1, g->bd1,
					       g->bd1_n * sizeof(*g->bd1));
				else
					g->pend.bd1_n = 0;
			}
			g->pend.obi = (unsigned)(ob - g->obuf);
			g->pend.e = e; g->pend.Y = Y;
			g->pend.m = m;
			g->pend.bout_stride = g->bout_stride;
			g->pend.btailf = g->btailf;
			g->pend.dmask = (1u << g->ndev) - 1u;
			g->pend.live = 1;
			ob->pending = 1;
			g->bdefer_n++;
			/*
			 * =2 IS THE DIAGNOSTIC ARM: record the deferral and
			 * then flush it before returning, so the gather runs
			 * through exactly the same record-and-restore
			 * machinery but at the same moment the plain path
			 * would have run it. If the text is right here and
			 * wrong at =1, the fault is in what changes BETWEEN
			 * the two calls, not in the machinery.
			 */
			if (defer == 2 && npu_flush_pending(g))
				return -1;
		} else {
			for (unsigned d = 0; d < g->ndev; d++)
				if (batch_read_device(g, e, ob, d, Y, m))
					return -1;
		}
	}

	g->busy_us += now_us() - t0;

	/* NOT WHEN THE READ HAS NOT HAPPENED. npu_flush_pending applies it
	 * after the deferred gather instead; see tail_scale_apply. */
	if (!defer && !g->tail_skip)
		tail_scale_apply(g, e, Y, m, g->btailf);
	return 0;
}

/*
 * A LEADER THAT THIS DEVICE NEVER SEES IS STILL A LEADER (reusekey.h). The
 * caller's next "same input as the call before" is about ITS last call, and
 * under a width mix that one may have gone to the int8 device, or to the CPU.
 * The keys here then still described an older X at the same address. It takes
 * a leader whose buffer and K are also those of this device's LAST call: with
 * attn_q in eight bits that is layer 0 after an all-rows output head (both
 * read s->bxb), so gemma-3-1b multiplied layer 0's k and v by the previous
 * chunk's final hidden states, ppl 2.9e8. gate after attn_output, and q after
 * ffn_down, met another buffer and repacked. So a leader drops the keys
 * wherever it runs: every leading entry below, and llama.c for a tensor that
 * has no id at all.
 */
void charsiu_npu_new_input(struct charsiu_npu *g)
{
	if (g)
		reuse_keys_drop(g->bin_key, 2);
}

/* a batched call on the int8 device, which neither defers nor reuses; the
 * main device's deferred gather goes out first */
static int alt_matmul(struct charsiu_npu *g, int id, const float *X,
		      unsigned m, float *Y)
{
	return npu_flush_pending(g) ? -1
	     : charsiu_npu_matmul(g->alt, id - NPU_ALT_ID, X, m, Y);
}

int charsiu_npu_matmul(struct charsiu_npu *g, int id, const float *X,
		       unsigned m, float *Y)
{
	double t0 = now_us();
	int rc;

	charsiu_npu_new_input(g);
	if (alt_id(g, id))
		return alt_matmul(g, id, X, m, Y);
	g->reuse_ask = 0;
	rc = npu_matmul_inner(g, id, X, m, Y, 0);
	g->bwall_us += now_us() - t0;
	return rc;
}

/*
 * THE OUTPUT HEAD OF A GREEDY VERIFY PASS: the index of each row's maximum,
 * and Y left holding the UNSCALED, UNCAPPED read back -- scratch, not logits.
 * argmaxrow.h has why the index is bit identical to scale, softcap, then
 * llama_argmax over the stored rows.
 *
 * THE SKIP IS THIS CALL'S TAIL AND NOTHING ELSE. npu_matmul_inner can flush
 * an EARLIER tensor's deferred gather, and that one's tail_scale_apply runs
 * inside npu_flush_pending, which tail_skip does not reach: only the line at
 * the end of the inner call reads it.
 */
struct argmax_job {
	const float *Y;
	const float *scale;
	unsigned n;
	float cap;
	int32_t *best;
};

static void argmax_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	const struct argmax_job *a = ctx;
	uint64_t r;

	for (r = r0; r < r0 + nr; r++)
		a->best[r] = charsiu_argmax_scaled(a->Y + r * a->n, a->scale,
						   a->n, a->cap);
}

int charsiu_npu_matmul_argmax(struct charsiu_npu *g, int id, const float *X,
			      unsigned m, float *Y, float cap, int32_t *best)
{
	double t0 = now_us();
	int rc;

	/* exact8 converts in the tail this skips; and it is never the head */
	if (alt_id(g, id) || g->exact8)
		return -1;
	g->reuse_ask = 0;
	g->tail_skip = 1;
	rc = npu_matmul_inner(g, id, X, m, Y, 0);
	g->tail_skip = 0;
	if (!rc) {
		const struct npu_entry *e = &g->ent[id];
		/* the same condition tail_scale_apply returns early on */
		struct argmax_job aj = {
			Y, w4_for(g, e->t) && tensor_grouped(g, e->t)
			   ? NULL : e->t->scale,
			(unsigned)e->t->n, cap, best
		};
		double ts = now_us();

		/* rows are independent and a row is one thread's whole
		 * scan, so the pool cannot change an index */
		if (g->poolread == 1 ||
		    (g->poolread == 2 &&
		     (size_t)m * e->t->n >= poolread_min(g)))
			charsiu_parallel_for(argmax_rows, &aj, m);
		else
			argmax_rows(&aj, 0, m);
		g->bscale_us += now_us() - ts;
	}
	g->bwall_us += now_us() - t0;
	return rc;
}

/*
 * ON, AND IT WAS OFF FOR A DAY BECAUSE OF THE BOARD. Input reuse shipped
 * twice in one day and phase 2 stopped the round both times: first 6 of 9
 * models, with one key for two devices; then, with a key per device, still
 * Phi-3.5 and gemma4-E2B. The host cannot see either fault (no NPU: the
 * batched path falls back to the row loop), and two rounds of guessing was
 * the budget before this went back to being a probe.
 *
 * Phase 22 then bisected it by site: Phi-3.5 broke on k after q, gemma4 on
 * up after gate, Qwen3 on nothing. The second fault was a key with no
 * expiry -- a leader packing one core left the other core's key naming the
 * same buffer with the old contents (reusekey.h). "Views of a fused tensor"
 * and "per-layer embeddings", the two guesses, were wrong. With the leader
 * drop phase 22 read identical on all 15 cells (2026-09-02), and the drop
 * can only turn a hit into a miss, so nothing that was right before it can
 * be wrong after it. CHARSIU_NPU_REUSE=0 turns it off; phase 22 is the
 * bisect if phase 2 ever stops on it again.
 */
static int reuse_enabled(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_REUSE");

		v = !(e && *e == '0');
	}
	return v;
}

/*
 * THE SAME MATMUL, BUT LEAVE THE ANSWER IN THE DEVICE BUFFER.
 *
 * Y is NOT written when this returns. It is written by the next
 * charsiu_npu_matmul* call on this pool, from just after that call's submit,
 * or by charsiu_npu_flush -- whichever comes first. So a caller may only use
 * it when the VERY NEXT thing it does is another matmul that does not read Y,
 * and it must flush before anything reads Y.
 *
 * A MISSED FLUSH IS FLUENT WRONG TEXT, not a crash. The two call sites
 * that qualify are the ones llama.c already marks as sharing an input: q/k/v
 * and gate/up, which multiply one RMSNorm output and are adjacent. Anything
 * else should use charsiu_npu_matmul.
 *
 * CHARSIU_NPU_DEFER_READ=0 makes this the plain call, which is the control.
 */
/* the oracle beside the deferral; see the note over pend.shadow */
static int defer_check(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_DEFER_CHECK", 0);
	return v;
}

static int defer_read_on(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_DEFER_READ");

		/*
		 * DEFAULT ON SINCE r411. The five of nine was one line:
		 * the per channel tail scale ran at the end of the deferring
		 * call with Y still unwritten. With it moved into
		 * npu_flush_pending, tests/board_text_all.sh is 9 of 9
		 * identical with this on and 9 of 9 with it off, and the
		 * board puts it at 326 ms of an 852 token prompt -- 6355 ms
		 * against 6029, text byte identical.
		 *
		 * ITS SPREAD IS WIDER THAN THE ARMS AROUND IT: 5999..6375
		 * against base's 6352..6361. The gather now races the
		 * hardware for memory, so a run where the fence finishes
		 * early pays for it.
		 */
		v = e ? atoi(e) : 1;
	}
	return v;
}

int charsiu_npu_matmul_defer(struct charsiu_npu *g, int id, const float *X,
			     unsigned m, float *Y)
{
	double t0 = now_us();
	int rc;

	/* exact8 neither defers nor reuses: the plain call */
	charsiu_npu_new_input(g);
	if (alt_id(g, id))
		return alt_matmul(g, id, X, m, Y);
	g->reuse_ask = 0;
	rc = npu_matmul_inner(g, id, X, m, Y, defer_read_on());
	g->bwall_us += now_us() - t0;
	return rc;
}

int charsiu_npu_matmul_same_defer(struct charsiu_npu *g, int id,
				  const float *X, unsigned m, float *Y)
{
	double t0 = now_us();
	int rc;

	/* exact8 neither defers nor reuses: the plain call. NOT a leader:
	 * what the main device holds is still this X */
	if (alt_id(g, id))
		return alt_matmul(g, id, X, m, Y);
	g->reuse_ask = reuse_enabled();
	rc = npu_matmul_inner(g, id, X, m, Y, defer_read_on());
	g->bwall_us += now_us() - t0;
	return rc;
}

/* every deferred answer written out; safe to call when there are none */
int charsiu_npu_flush(struct charsiu_npu *g)
{
	if (g && g->alt && npu_flush_pending(g->alt))
		return -1;
	return g ? npu_flush_pending(g) : 0;
}

int charsiu_npu_matmul_same(struct charsiu_npu *g, int id, const float *X,
			    unsigned m, float *Y)
{
	double t0 = now_us();
	int rc;

	/* exact8 neither defers nor reuses: the plain call. NOT a leader:
	 * what the main device holds is still this X */
	if (alt_id(g, id))
		return alt_matmul(g, id, X, m, Y);
	g->reuse_ask = reuse_enabled();
	rc = npu_matmul_inner(g, id, X, m, Y, 0);
	g->reuse_ask = 0;
	g->bwall_us += now_us() - t0;
	return rc;
}

/*
 * A GROUPED BATCHED MATMUL: q/k/v, or gate/up, for m rows in ONE call.
 *
 * ON BY DEFAULT since the board A/B of 2026-11-24. llama.c calls this unless
 * CHARSIU_NPU_BATCH_GROUP=0; with that every batched projection goes through
 * npu_matmul_inner one tensor at a time, exactly as before.
 *
 * WHY. A speculative verify pass is m = 2..8 rows, and at those widths
 * Qwen3-0.6B's q, k, v, gate and up are each ONE slot (KMAX = W4 group =
 * 1024, NMAX 8192), which runs on ONE core. One call per tensor therefore
 * keeps one of the two cores busy at a time and pays a fence and a pack per
 * tensor: r-verify measured ~64 ms of fence and ~27 of pack for a ~6 row
 * pass, against ~35 and ~17 for the same work as single calls in
 * --batch-probe. Decode (m = 1) already groups these in
 * charsiu_npu_matvec_group; this is the same shape for m > 1:
 *
 *   - every member is put through batch_refused FIRST, and a group with
 *     any refused member, or members that do not share K, the K slicing or
 *     the zero point, or any AWQ factor, returns -1 having touched nothing
 *     -- the caller then runs its per-tensor calls, so a refused shape
 *     behaves exactly as it did;
 *   - a deferred gather from an earlier call is flushed before anything is
 *     allocated: this call defers nothing and owes no flush of its own;
 *   - X is packed ONCE PER DEVICE per K slice (batch_pack_slice, the same
 *     code the single call runs), for the K slices any member's slot on that
 *     device reads;
 *   - the slots keep the device the staging deal gave them (deal_pick over
 *     g->deal_load, across tensors), so q on one core and k on the other
 *     now run together, one submit per device;
 *   - each member has its OWN output buffer out of the pool. k and v (and
 *     gate and up) are the same geometry and batch_outbuf would hand both
 *     the same one, so each is claimed with `pending` while the others are
 *     taken and released before the submit;
 *   - each member is gathered into its own Y with its own first-write flags,
 *     which are per member and carried across the two devices' reads.
 *
 * THE OVERLAP GUARD HOLDS. When batch_serial_for(m) says the two cores must
 * not run together, each device's submit is fenced before the next device
 * is submitted, as in npu_matmul_inner -- the group just makes it two
 * submits a group instead of two a tensor.
 *
 * NOT RUN ON THE DESK: the desk has no NPU and llama.c never gets an id to
 * pass. Everything here is the board's to price and to check.
 */
#define NPU_GROUP_MAX 4

/* one member's read of one device, with that member's own first-write flags
 * swapped in and out of g->bseen around it */
static int group_read_member(struct charsiu_npu *g, const struct npu_entry *e,
			     struct npu_outbuf *ob, unsigned d, float *Y,
			     unsigned m, unsigned char *seen, uint64_t *sdev,
			     size_t stride)
{
	int bad, tailf = g->btailf;

	memcpy(g->bseen, seen, e->n_slices);
	g->bseen_dev = *sdev;
	g->bout_stride = stride;
	/* the member's own: its tail_scale_apply asks the same question */
	g->btailf = tail_fuse_for(g, e);
	bad = batch_read_device(g, e, ob, d, Y, m);
	g->btailf = tailf;
	memcpy(seen, g->bseen, e->n_slices);
	*sdev = g->bseen_dev;
	return bad;
}

/*
 * ROW TILES: PACK ONE BLOCK OF ROWS WHILE THE NPU COMPUTES ANOTHER.
 *
 * A batched call is pack | submit | fence | read, and the two halves on the
 * CPU never run beside the hardware except across the two devices. Rows are
 * independent (tools/npu_rowpure: a batched row is a pure function of that
 * row), so the call's m rows can go as T blocks, each its own job on the same
 * slots, and the order becomes
 *
 *   pack 0 | pack 1      | read 0 , pack 2 | read 1 | ...
 *          | hw 0        | hw 1            | hw 2   |
 *
 * Every block is a whole call of its own width: its input bank (two of
 * them, alternated, swapped in whole like the small bank), its output
 * buffers (keyed by the block width so the whole object prep and fini are
 * charged on the block, not on m), its own first-write counts, and its rows
 * of Y. The sums in a block are the sums of the untiled call's rows, slice
 * by slice in the same order, because the read of a block is
 * group_read_member over the same slots in the same ascending device order.
 *
 * NOT ROWSPLIT (llama.c), which deferred only the read and fenced each half
 * before packing the next, and lost to per call costs this does not have
 * (the f16 pack zeroes to the end of a bank sized for the block; the read
 * order table for the block width is parked, not rebuilt).
 *
 * Each block re-streams every weight it touches, so the hardware does more
 * work; CHARSIU_NPU_MTILE_SYNC=1 fences and reads each block before the next
 * is packed, which prices exactly that. CHARSIU_NPU_MTILE=1 is the untiled
 * call. Not with the cores serialised (the pair must not overlap and the
 * tile pipeline overlaps them), not with AWQ, a deferred read, the fused
 * verify argmax, or a block that would be small enough for the small bank.
 */
#define MTILE_MAX 4

static unsigned mtile_n(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_MTILE");

		v = e && *e ? atoi(e) : 3;
		if (v < 1)
			v = 1;
		if (v > MTILE_MAX)
			v = MTILE_MAX;
	}
	return (unsigned)v;
}

static unsigned mtile_min(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_MTILE_MIN");

		v = e && *e ? atoi(e) : 38;
		if (v < 2)
			v = 2;
	}
	return (unsigned)v;
}

static int mtile_sync(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_MTILE_SYNC", 0);
	return v;
}

/*
 * EVEN BLOCKS, AS EQUAL AS EVEN ALLOWS, WIDEST FIRST: w4 refuses an odd
 * width, and the pair read wants even ranges. 124 in three is 42 + 42 + 40,
 * 140 is 48 + 46 + 46. Returns the block count, 1 for untiled.
 *
 * THE DEFAULT IS THREE BLOCKS, NONE NARROWER THAN 38 ROWS, stepping down to
 * two when three would be narrower (CM5, Qwen3-0.6B, final10 2026-11-26,
 * interleaved, text identical in every rep). Wins: three blocks of 38 to 46
 * rows (prompts of 115 to 139 tokens) 404-449 against 438-540 ms untiled;
 * two of 42 and 40 (82 tokens) 287-303 against 312-334; and in board_arms
 * the 244, 397 and 1406 token prompts of Llama-3.2-1B and Qwen3-1.7B
 * 1.05-1.13x. Losses, which 38 excludes: three blocks of 34/32/32 (98
 * tokens) 449 against 383, two of 34/32 (66 tokens) 313 against 260. Not
 * stepping down at all (a build of this note's first draft) kept the
 * losses away but gave back every board_arms win above.
 */
static unsigned mtile_plan(unsigned m, unsigned *rows)
{
	unsigned t = mtile_n(), p, extra;

	if (m % 2)
		return 1;
	while (t > 1 && m / t < mtile_min())
		t--;
	if (t < 2)
		return 1;
	p = m / 2;              /* pairs of rows */
	extra = p % t;
	for (unsigned b = 0; b < t; b++)
		rows[b] = 2 * (p / t + (b < extra ? 1u : 0u));
	return t;
}

struct mtile_blk {
	unsigned r0, mb, bank, live, claimed;
	unsigned obi[NPU_GROUP_MAX];
	uint64_t sdev[NPU_GROUP_MAX];
	size_t stride[NPU_GROUP_MAX];
	unsigned char *seen;
};

struct mtile_call {
	struct charsiu_npu *g;
	struct npu_entry *const *es;
	unsigned n;
	const float *X;
	float *const *Ys;
	unsigned nsl[NPU_GROUP_MAX][2], wide[NPU_GROUP_MAX];
	size_t soff[NPU_GROUP_MAX], stot;
	unsigned nslots[2], mbmax;
	int cur;                /* the tile bank swapped in, or -1 */
};

static void mtile_bank_in(struct mtile_call *c, unsigned bank)
{
	bank_swap_with(c->g, &c->g->bank_tile[bank]);
	c->cur = (int)bank;
}

static void mtile_bank_out(struct mtile_call *c)
{
	if (c->cur >= 0)
		bank_swap_with(c->g, &c->g->bank_tile[c->cur]);
	c->cur = -1;
}

static int mtile_issue(struct mtile_call *c, struct mtile_blk *B)
{
	struct charsiu_npu *g = c->g;
	struct npu_entry *const *es = c->es;
	const float *Xb = c->X + (size_t)B->r0 * es[0]->t->k;
	struct charsiu_joblist jl = { 0 };
	unsigned i, j;

	mtile_bank_in(c, B->bank);
	g->bd1x_r0 = B->r0;
	for (i = 0; i < c->n; i++) {
		unsigned mo = c->nsl[i][0] > c->nsl[i][1] ? c->nsl[i][0]
							  : c->nsl[i][1];
		struct npu_outbuf *ob = batch_outbuf_t(g, c->wide[i], mo,
						       B->mb, c->mbmax);

		if (!ob)
			return -1;
		B->obi[i] = (unsigned)(ob - g->obuf);
		ob->pending = 1;
		B->claimed = i + 1;
		B->stride[i] = (size_t)c->wide[i] * B->mb * 4;
		B->sdev[i] = 0;
	}
	/* the bank holds rows the caller never declared anything about */
	reuse_keys_drop(g->bin_key, 2);
	pack2_call_reset(g);
	for (unsigned d = 0; d < g->ndev; d++) {
		unsigned nt = 0, nh = 0, no = 0, done_ki = 0, use_ki = 0;
		uint32_t outh[NPU_GROUP_MAX];
		double tp = now_us(), tpe;

		if (!c->nslots[d])
			continue;
		for (i = 0; i < c->n; i++)
			for (j = 0; j < es[i]->count; j++)
				if (g->slot[es[i]->first + j].di == d)
					use_ki |= 1u << (j / es[i]->n_slices);
		for (unsigned ki = 0; ki < g->bin_nks; ki++)
			if (bin_used(g, ki, use_ki))
				g->handles[nh++] = g->bin[d][ki].handle;
		for (i = 0; i < c->n; i++)
			for (j = 0; j < es[i]->count; j++) {
				const struct npu_slot *s =
					&g->slot[es[i]->first + j];
				unsigned ki = j / es[i]->n_slices;

				if (s->di != d || ((done_ki >> ki) & 1u))
					continue;
				done_ki |= 1u << ki;
				batch_pack_slice(g, es[i], s, ki, d, Xb, B->mb,
						 NULL);
			}
		tpe = now_us();
		for (i = 0; i < c->n; i++) {
			struct npu_outbuf *ob = &g->obuf[B->obi[i]];
			unsigned nti = 0;

			for (j = 0; j < es[i]->count; j++) {
				const struct npu_slot *s =
					&g->slot[es[i]->first + j];
				unsigned ki = j / es[i]->n_slices;
				struct charsiu_job job = s->job;
				size_t nreg;

				if (s->di != d)
					continue;
				job.mm.m = B->mb;
				job.input_addr = (uint32_t)g->bin[d][bin_idx(g, ki)].dma_address
					       + (uint32_t)bin_off(g, ki);
				job.output_addr = (uint32_t)ob->bo[d].dma_address
						+ (uint32_t)(nti * B->stride[i]);
				nreg = charsiu_emit_job(&job,
					(uint64_t *)((uint8_t *)g->breg[d].map
						     + (size_t)nt * 4096),
					4096 / 8);
				if (!nreg) {
					whine(g, "the batched register stream "
					      "came back empty",
					      (unsigned)job.mm.k,
					      (unsigned)job.mm.n);
					return -1;
				}
				g->tasks[nt].regcmd = (uint32_t)g->breg[d].dma_address
						    + (uint32_t)(nt * 4096);
				g->tasks[nt].regcmd_count = (unsigned)nreg;
				g->handles[nh++] = s->wt.handle;
				g->handles[nh++] = s->coef.handle;
				nt++;
				nti++;
				g->weight_mb += (double)charsiu_weight_bytes(&s->job.mm) / 1e6;
			}
			if (nti)
				outh[no++] = ob->bo[d].handle;
		}
		/* ONE HANDLE ONCE: rocket drops a job that lists a BO twice */
		{
			unsigned w = 0;

			for (unsigned a = 0; a < nh; a++) {
				unsigned b;

				for (b = 0; b < w; b++)
					if (g->handles[b] == g->handles[a])
						break;
				if (b == w)
					g->handles[w++] = g->handles[a];
			}
			nh = w;
		}
		g->bpack_emit_us += now_us() - tpe;
		tpe = now_us();
		bin_flush(g, d, done_ki, nt);
		g->bpack_fini_us += now_us() - tpe;
		g->bpack_us += now_us() - tp;
		if (!nt)
			continue;
		tp = now_us();
		jl.tasks = g->tasks;
		jl.task_count = nt;
		jl.in_handles = g->handles;
		jl.in_count = nh;
		jl.out_handles = outh;
		jl.out_count = no;
		if (charsiu_submit_jobs(g->dev[d], &jl, 1)) {
			g->strikes = 3;
			g->dead = 1;
			return -1;
		}
		g->submits++;
		B->live = 1;
		for (i = 0; i < c->n; i++)
			if (c->nsl[i][d])
				g->obuf[B->obi[i]].busy |= 1u << d;
		g->bsub_us += now_us() - tp;
	}
	mtile_bank_out(c);
	return 0;
}

/* fence and read one block, device by device in ascending order, then its
 * scale; the bank goes back in first because an int8 read takes its row
 * scales out of the bank's d1 (exact8's come from bd1x, at the block's row) */
static int mtile_complete(struct mtile_call *c, struct mtile_blk *B)
{
	struct charsiu_npu *g = c->g;
	unsigned i;

	mtile_bank_in(c, B->bank);
	g->bd1x_r0 = B->r0;
	for (unsigned d = 0; d < g->ndev; d++)
		for (i = 0; i < c->n; i++) {
			struct npu_outbuf *ob = &g->obuf[B->obi[i]];
			double w;

			if (!c->nsl[i][d])
				continue;
			w = fence_bo(g, d, &ob->bo[d]);
			fence_width(g, c->wide[i], w,
				    mac_for_dev(g, c->es[i], d, B->mb));
			ob->busy &= ~(1u << d);
			if (group_read_member(g, c->es[i], ob, d,
					      c->Ys[i] + (size_t)B->r0
							 * c->es[i]->t->n,
					      B->mb, B->seen + c->soff[i],
					      &B->sdev[i], B->stride[i]))
				return -1;
		}
	for (i = 0; i < c->n; i++)
		tail_scale_apply(g, c->es[i],
				 c->Ys[i] + (size_t)B->r0 * c->es[i]->t->n,
				 B->mb, tail_fuse_for(g, c->es[i]));
	B->live = 0;
	for (i = 0; i < B->claimed; i++)
		g->obuf[B->obi[i]].pending = 0;
	B->claimed = 0;
	mtile_bank_out(c);
	return 0;
}

/*
 * 1 when it declined and did nothing (the caller runs its untiled call), 0
 * when every member's Y is written, -1 on a fault. Every refusal comes before
 * the first side effect; past that, a fault drains every block still in
 * flight and releases every buffer it claimed.
 */
static int npu_mtile_try(struct charsiu_npu *g, const int *ids, unsigned n,
			 const float *X, unsigned m, float *const *Ys)
{
	struct npu_entry *es[NPU_GROUP_MAX];
	struct mtile_blk blk[MTILE_MAX];
	struct mtile_call c;
	unsigned rows[MTILE_MAX], T, i, j, most, maxns = 0;
	unsigned char *seen = NULL;
	double t0, tprep = now_us();
	int rc = -1;

	if (mtile_n() < 2 || n < 1 || n > NPU_GROUP_MAX || g->ndev > 2 ||
	    g->tail_skip || (g->ndev > 1 && batch_serial_for(m)))
		return 1;
	T = mtile_plan(m, rows);
	if (T < 2 || is_small_m(rows[T - 1]))
		return 1;
	memset(&c, 0, sizeof(c));
	c.g = g; c.es = es; c.n = n; c.X = X; c.Ys = Ys; c.cur = -1;
	c.mbmax = rows[0];
	for (i = 0; i < n; i++) {
		es[i] = &g->ent[ids[i]];
		if (es[i]->t->kscale || es[i]->k_slices > 32)
			return 1;
		/* every block width must batch on its own; asked once a
		 * width, and the plan has at most two */
		if (batch_refused(g, ids[i], rows[0]) ||
		    (rows[T - 1] != rows[0] &&
		     batch_refused(g, ids[i], rows[T - 1])))
			return 1;
		c.wide[i] = 0;
		for (j = 0; j < es[i]->count; j++) {
			const struct npu_slot *s = &g->slot[es[i]->first + j];

			c.nsl[i][s->di]++;
			c.nslots[s->di]++;
			if (s->job.mm.n > c.wide[i])
				c.wide[i] = (unsigned)s->job.mm.n;
		}
		if (es[i]->n_slices > maxns)
			maxns = es[i]->n_slices;
		c.soff[i] = c.stot;
		c.stot += es[i]->n_slices;
	}
	most = c.nslots[0] > c.nslots[1] ? c.nslots[0] : c.nslots[1];
	if (most > 4 * g->max_slices ||
	    (size_t)es[0]->k_slices + 2 * (size_t)most >
	    (size_t)9 * g->max_slices + 8)
		return 1;

	/* from here nothing declines */
	if (npu_flush_pending(g))
		return -1;
	/*
	 * THE EIGHT BIT DEVICE'S ROW SCALES, for every row of the call, and
	 * then each block reads its own (g->bd1x_r0). The tiles shipped
	 * without this: a group tiled before exact8_rows had run, so it packed
	 * and dequantised with the scales the PREVIOUS untiled call had left,
	 * and blocks past the first with rows 0.. of those -- ppl 1766.78 for
	 * 36.44 on Qwen3-0.6B (r528). It looked like "past one chunk" because
	 * a tile needs an even width of 76 rows: r514's one chunk was 255.
	 */
	if (g->exact8 && exact8_rows(g, X, m, (unsigned)es[0]->t->k))
		return -1;
	/* the large bank live, so neither swap below crosses the small one */
	if (bank_select(g, m))
		return -1;
	for (unsigned b = 0; b < 2; b++) {
		int bad;

		mtile_bank_in(&c, b);
		bad = batch_bufs(g, c.mbmax, es[0]->k_slices, most);
		mtile_bank_out(&c);
		if (bad)
			return -1;
	}
	if (g->bseen_n < maxns) {
		unsigned char *t2 = realloc(g->bseen, maxns);

		if (!t2)
			return -1;
		g->bseen = t2;
		g->bseen_n = maxns;
	}
	seen = calloc((size_t)T * (c.stot ? c.stot : 1), 1);
	if (!seen)
		return -1;
	memset(blk, 0, sizeof(blk));
	for (unsigned b = 0, r0 = 0; b < T; b++) {
		blk[b].r0 = r0;
		blk[b].mb = rows[b];
		blk[b].bank = b & 1u;
		blk[b].seen = seen + (size_t)b * c.stot;
		r0 += rows[b];
	}
	/* the main bank's keys describe an X this call may be overwriting the
	 * meaning of: a later "unchanged" must not match them */
	reuse_keys_drop(g->bin_key, 2);
	g->last_ob = NULL;
	if (batch_zero())
		for (i = 0; i < n; i++)
			memset(Ys[i], 0, (size_t)m * es[i]->t->n * sizeof(float));
	g->bprep_us += now_us() - tprep;
	t0 = now_us();

	if (mtile_sync()) {
		for (unsigned b = 0; b < T; b++)
			if (mtile_issue(&c, &blk[b]) ||
			    mtile_complete(&c, &blk[b]))
				goto out;
	} else {
		if (mtile_issue(&c, &blk[0]) || mtile_issue(&c, &blk[1]))
			goto out;
		for (unsigned b = 0; b < T; b++) {
			if (mtile_complete(&c, &blk[b]))
				goto out;
			if (b + 2 < T && mtile_issue(&c, &blk[b + 2]))
				goto out;
		}
	}
	g->busy_us += now_us() - t0;
	g->btile_calls++;
	g->btile_blocks += T;
	rc = 0;
out:
	g->bd1x_r0 = 0;
	mtile_bank_out(&c);
	for (unsigned b = 0; b < T; b++) {
		for (i = 0; i < blk[b].claimed; i++) {
			struct npu_outbuf *ob = &g->obuf[blk[b].obi[i]];

			for (unsigned d = 0; d < g->ndev; d++)
				pipe_drain_one(g, ob, (int)d);
			ob->pending = 0;
		}
		blk[b].claimed = 0;
	}
	free(seen);
	return rc;
}

static int npu_matmul_group_inner(struct charsiu_npu *g, const int *ids,
				  unsigned n, const float *X, unsigned m,
				  float *const *Ys)
{
	struct npu_entry *es[NPU_GROUP_MAX];
	struct npu_outbuf *obs[NPU_GROUP_MAX];
	unsigned obi[NPU_GROUP_MAX], wide[NPU_GROUP_MAX];
	unsigned nsl[NPU_GROUP_MAX][2];
	size_t stride[NPU_GROUP_MAX], soff[NPU_GROUP_MAX], stot = 0;
	uint64_t sdev[NPU_GROUP_MAX];
	unsigned nslots[2] = { 0, 0 }, most, maxns = 0, i, j;
	unsigned char *seen = NULL;
	struct charsiu_joblist jl = { 0 };
	double t0, tprep = now_us();
	uint8_t zp;
	int rc = -1, pipe = 0, fly = -1;
	unsigned rd[NPU_GROUP_MAX], scaled = 0;

	if (!g || g->dead || n < 2 || n > NPU_GROUP_MAX || m < 2 ||
	    g->ndev > 2)
		return -1;
	for (i = 0; i < n; i++) {
		if (ids[i] < 0 || (unsigned)ids[i] >= g->n_ent)
			return -1;
		for (j = 0; j < i; j++)
			if (ids[j] == ids[i] || Ys[j] == Ys[i])
				return -1;
	}
	/*
	 * EVERY REFUSAL BEFORE ANY WORK. Nothing below this block may refuse
	 * a shape: past it a -1 is a fault, and the caller's fallback still
	 * rewrites every Y, but a refusal found halfway would have flushed
	 * and packed for nothing.
	 */
	for (i = 0; i < n; i++) {
		if (batch_refused(g, ids[i], m))
			return -1;
		es[i] = &g->ent[ids[i]];
	}
	for (i = 0; i < n; i++) {
		const struct npu_entry *e = es[i];

		/* AWQ's factor goes on in the pack, per tensor: the single
		 * call carries it and a shared pack would have to prove the
		 * factors equal. Not worth it here; the members run alone. */
		if (e->t->kscale) {
			whine(g, "a grouped batch does not carry AWQ factors, "
			      "so its members run one at a time",
			      (unsigned)e->t->k, (unsigned)e->t->n);
			return -1;
		}
		/* done_ki / use_ki are u32 bitmaps, see npu_matmul_inner */
		if (e->k_slices > 32 || e->k_slices != es[0]->k_slices ||
		    e->t->k != es[0]->t->k) {
			whine(g, "a grouped batch needs one K and one K "
			      "slicing across its members",
			      (unsigned)e->t->k, (unsigned)e->t->n);
			return -1;
		}
		/* ONE PACK SERVES ALL OF THEM ONLY IF EVERY K COLUMN IS THE
		 * SAME COLUMNS OF X with the same zero point; slice_k can
		 * depend on the tensor (KFIT), so ask the slots */
		for (unsigned ki = 0; ki < e->k_slices; ki++) {
			const struct npu_slot *a = &g->slot[e->first +
							    ki * e->n_slices];
			const struct npu_slot *b = &g->slot[es[0]->first +
							    ki * es[0]->n_slices];

			if (a->k0 != b->k0 || a->job.mm.k != b->job.mm.k ||
			    a->job.input_zero_point != b->job.input_zero_point) {
				whine(g, "a grouped batch needs its members' K "
				      "slices to cover the same columns",
				      (unsigned)e->t->k, (unsigned)e->t->n);
				return -1;
			}
		}
		nsl[i][0] = nsl[i][1] = 0;
		wide[i] = 0;
		for (j = 0; j < e->count; j++) {
			const struct npu_slot *s = &g->slot[e->first + j];

			nsl[i][s->di]++;
			nslots[s->di]++;
			if (s->job.mm.n > wide[i])
				wide[i] = (unsigned)s->job.mm.n;
		}
		if (e->n_slices > maxns)
			maxns = e->n_slices;
		soff[i] = stot;
		stot += e->n_slices;
	}
	most = nslots[0] > nslots[1] ? nslots[0] : nslots[1];
	/* what g->tasks and g->handles were sized for at open: one tensor's
	 * worth of slices times a margin, which a group can exceed */
	if (most > 4 * g->max_slices ||
	    (size_t)es[0]->k_slices + 2 * (size_t)most >
	    (size_t)9 * g->max_slices + 8) {
		whine(g, "a grouped batch has more slots than one submit "
		      "has room for", (unsigned)es[0]->t->k, most);
		return -1;
	}

	/* ROW TILES: every member checked above, so the tiled run asks only
	 * its own questions; 1 is a decline with nothing done */
	{
		int tr = npu_mtile_try(g, ids, n, X, m, Ys);

		if (tr < 0)
			return -1;
		if (!tr) {
			g->bgroup_n++;
			g->bgroup_members += n;
			return 0;
		}
	}
	/* from here nothing refuses. An earlier call's deferred answer is
	 * written out first: this call reuses its buffer pool and its g->bseen,
	 * and owes the caller no deferral of its own. */
	if (npu_flush_pending(g))
		return -1;
	/* the members share X and K, so one set of row scales serves all */
	if (g->exact8 && exact8_rows(g, X, m, (unsigned)es[0]->t->k))
		return -1;
	if (batch_bufs(g, m, es[0]->k_slices, most))
		return -1;
	/*
	 * ONE OUTPUT BUFFER PER MEMBER. Claimed with `pending` so the next
	 * member of the same geometry is handed a different one, and kept as
	 * INDICES while the pool may still grow: batch_outbuf reallocs
	 * g->obuf, which would leave an earlier member's pointer dangling.
	 * The claims are released before anything can return, since nothing
	 * after the loop asks the pool for a buffer.
	 */
	for (i = 0; i < n; i++) {
		unsigned mo = nsl[i][0] > nsl[i][1] ? nsl[i][0] : nsl[i][1];
		struct npu_outbuf *ob = batch_outbuf(g, wide[i], mo, m);

		if (!ob)
			break;
		obi[i] = (unsigned)(ob - g->obuf);
		ob->pending = 1;
	}
	for (j = 0; j < i; j++)
		g->obuf[obi[j]].pending = 0;
	if (i < n)
		return -1;
	for (i = 0; i < n; i++) {
		obs[i] = &g->obuf[obi[i]];
		stride[i] = (size_t)wide[i] * m * 4;
		sdev[i] = 0;
	}
	g->last_ob = obs[n - 1];
	g->last_id = ids[n - 1];

	/* the first-write flags, one set per member, and g->bseen big enough
	 * to hold any one of them while it is read */
	seen = calloc(stot ? stot : 1, 1);
	if (!seen)
		return -1;
	if (g->bseen_n < maxns) {
		unsigned char *t2 = realloc(g->bseen, maxns);

		if (!t2)
			goto out;
		g->bseen = t2;
		g->bseen_n = maxns;
	}
	if (batch_zero())
		for (i = 0; i < n; i++)
			memset(Ys[i], 0, (size_t)m * es[i]->t->n * sizeof(float));
	g->bprep_us += now_us() - tprep;
	t0 = now_us();

	zp = g->slot[es[0]->first].job.input_zero_point;
	/* a LEADER: X is new everywhere, whatever the keys say (reusekey.h) */
	reuse_keys_drop(g->bin_key, sizeof(g->bin_key) / sizeof(g->bin_key[0]));

	/* see mm_pipe; rd[i] is the devices member i has been read from */
	pipe = mm_pipe_for(g, m);
	for (i = 0; i < n; i++)
		rd[i] = 0;
	pack2_call_reset(g);

	for (unsigned dd = 0; dd < g->ndev; dd++) {
		unsigned d = g->ndev == 2 && submit_first() ? dd ^ 1u : dd;
		unsigned nt = 0, nh = 0, no = 0, done_ki = 0, use_ki = 0;
		uint32_t outh[NPU_GROUP_MAX];
		double tp = now_us();

		if (!nslots[d])
			continue;
		for (i = 0; i < n; i++)
			for (j = 0; j < es[i]->count; j++)
				if (g->slot[es[i]->first + j].di == d)
					use_ki |= 1u << (j / es[i]->n_slices);
		if (g->inprep) {
			for (unsigned ki = 0; ki < g->bin_nks; ki++)
				if (bin_used(g, ki, use_ki))
					charsiu_bo_prep(g->dev[d],
							&g->bin[d][ki],
							1000000000);
			charsiu_bo_prep(g->dev[d], &g->breg[d], 1000000000);
		}
		for (unsigned ki = 0; ki < g->bin_nks; ki++)
			if (bin_used(g, ki, use_ki))
				g->handles[nh++] = g->bin[d][ki].handle;
		/* ONCE PER K SLICE FOR THE WHOLE GROUP: that is the point */
		for (i = 0; i < n; i++)
			for (j = 0; j < es[i]->count; j++) {
				const struct npu_slot *s =
					&g->slot[es[i]->first + j];
				unsigned ki = j / es[i]->n_slices;

				if (s->di != d || ((done_ki >> ki) & 1u))
					continue;
				done_ki |= 1u << ki;
				batch_pack_slice(g, es[i], s, ki, d, X, m,
						 NULL);
			}

		double tpe = now_us();

		for (i = 0; i < n; i++) {
			unsigned nti = 0;   /* this member's region on d */

			for (j = 0; j < es[i]->count; j++) {
				const struct npu_slot *s =
					&g->slot[es[i]->first + j];
				unsigned ki = j / es[i]->n_slices;
				struct charsiu_job job = s->job;
				size_t nreg;

				if (s->di != d)
					continue;
				job.mm.m = m;
				job.input_addr = (uint32_t)g->bin[d][bin_idx(g, ki)].dma_address
					       + (uint32_t)bin_off(g, ki);
				/* the SAME rank batch_read_device walks:
				 * the slot's position among this member's
				 * slots on this device */
				job.output_addr = (uint32_t)obs[i]->bo[d].dma_address
						+ (uint32_t)(nti * stride[i]);
				nreg = charsiu_emit_job(&job,
					(uint64_t *)((uint8_t *)g->breg[d].map
						     + (size_t)nt * 4096),
					4096 / 8);
				if (!nreg) {
					whine(g, "the batched register stream "
					      "came back empty",
					      (unsigned)job.mm.k,
					      (unsigned)job.mm.n);
					for (unsigned kj = 0; kj < g->bin_nks; kj++)
						if (bin_used(g, kj, done_ki))
							charsiu_bo_fini(g->dev[d],
								&g->bin[d][kj]);
					charsiu_bo_fini(g->dev[d], &g->breg[d]);
					goto out;
				}
				g->tasks[nt].regcmd = (uint32_t)g->breg[d].dma_address
						    + (uint32_t)(nt * 4096);
				g->tasks[nt].regcmd_count = (unsigned)nreg;
				g->handles[nh++] = s->wt.handle;
				g->handles[nh++] = s->coef.handle;
				nt++;
				nti++;
				g->weight_mb += (double)charsiu_weight_bytes(&s->job.mm) / 1e6;
			}
			if (nti)
				outh[no++] = obs[i]->bo[d].handle;
		}
		g->bpack_emit_us += now_us() - tpe;
		tpe = now_us();
		bin_flush(g, d, done_ki, nt);
		g->bpack_fini_us += now_us() - tpe;
		g->bpack_us += now_us() - tp;
		if (done_ki)
			reuse_key_set(&g->bin_key[d], X, m, es[0]->t->k, zp,
				      done_ki, 0);
		if (!nt)
			continue;
		/* THE PIPE: the device in flight is fenced only now, after
		 * this one's pack, and still before this one is submitted */
		if (pipe && fly >= 0)
			for (i = 0; i < n; i++) {
				if (!nsl[i][fly])
					continue;
				double w = fence_bo(g, (unsigned)fly,
						    &obs[i]->bo[fly]);

				fence_width(g, wide[i], w,
					    mac_for_dev(g, es[i],
							(unsigned)fly, m));
				obs[i]->busy &= ~(1u << fly);
			}
		tp = now_us();
		jl.tasks = g->tasks;
		jl.task_count = nt;
		jl.in_handles = g->handles;
		jl.in_count = nh;
		jl.out_handles = outh;
		jl.out_count = no;
		if (charsiu_submit_jobs(g->dev[d], &jl, 1)) {
			g->strikes = 3;
			g->dead = 1;
			goto out;
		}
		g->submits++;
		for (i = 0; i < n; i++)
			if (nsl[i][d])
				obs[i]->busy |= 1u << d;
		g->bsub_us += now_us() - tp;
		if (pipe) {
			/* the fenced device's members are read while this one
			 * computes, and a member that device finished is
			 * scaled too: its sum is complete */
			if (fly >= 0)
				for (i = 0; i < n; i++) {
					if (!nsl[i][fly])
						continue;
					if (group_read_member(g, es[i], obs[i],
							(unsigned)fly, Ys[i], m,
							seen + soff[i], &sdev[i],
							stride[i]))
						goto out;
					rd[i] |= 1u << fly;
					if (!nsl[i][d]) {
						tail_scale_apply(g, es[i],
								 Ys[i], m,
								 tail_fuse_for(g, es[i]));
						scaled |= 1u << i;
					}
				}
			fly = (int)d;
			continue;
		}
		/* THE CORE PAIR: see npu_matmul_inner. Serialised, this
		 * device finishes before the other is submitted. */
		if (batch_serial_for(m) && g->ndev > 1)
			for (i = 0; i < n; i++) {
				if (!nsl[i][d])
					continue;
				double w = fence_bo(g, d, &obs[i]->bo[d]);

				fence_width(g, wide[i], w,
					    mac_for_dev(g, es[i], d, m));
				obs[i]->busy &= ~(1u << d);
			}
	}

	/*
	 * FENCE A DEVICE, GATHER EVERY MEMBER IT HOLDS, THEN THE NEXT, so the
	 * first device's gather runs while the second is still computing. One
	 * job covers all of a device's members: the first member's fence
	 * carries the wait and the rest find it signalled (and still pay the
	 * whole-buffer invalidate of their own buffer, as a single call would).
	 * A member with no slot on a device is neither fenced nor read there.
	 */
	for (unsigned d = 0; d < g->ndev; d++)
		for (i = 0; i < n; i++) {
			if (!nsl[i][d] || ((rd[i] >> d) & 1u))
				continue;
			{
				double w = fence_bo(g, d, &obs[i]->bo[d]);

				fence_width(g, wide[i], w,
					    mac_for_dev(g, es[i], d, m));
			}
			obs[i]->busy &= ~(1u << d);
			if (group_read_member(g, es[i], obs[i], d, Ys[i], m,
					      seen + soff[i], &sdev[i],
					      stride[i]))
				goto out;
		}
	g->busy_us += now_us() - t0;
	for (i = 0; i < n; i++)
		if (!((scaled >> i) & 1u))
			tail_scale_apply(g, es[i], Ys[i], m,
					 tail_fuse_for(g, es[i]));
	g->bgroup_n++;
	g->bgroup_members += n;
	rc = 0;
out:
	/* a fault with a device still computing: see pipe_drain_one */
	if (rc)
		for (i = 0; i < n; i++)
			for (unsigned d = 0; d < g->ndev; d++)
				pipe_drain_one(g, obs[i], (int)d);
	free(seen);
	return rc;
}

/*
 * THE INT8 DEVICE'S GROUP (r528, r533), refused for a while and now fixed.
 *
 * TaishanPi 3M, Qwen3-0.6B Q8_0 with its default int8 mix (0-6:ffn_down,
 * 14-27:attn on the int8 device g->alt): charsiu_ppl --batch over 320 tokens
 * in chunks of 160 read ppl 1766.78 against 36.44 with
 * CHARSIU_NPU_BATCH_GROUP=0. The cause was the row tiles, which ran before
 * exact8_rows: see npu_mtile_try. tests/exact8_tiles.c holds it.
 *
 * CHARSIU_NPU_GROUP_MIX: "on" (the default) groups on either device; "alt"
 * refuses the int8 device's groups, "off" every group on a model with an
 * int8 device. Both remain as the controls.
 */
static int group_mix(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_GROUP_MIX");

		v = e && !strcmp(e, "off") ? 0
		  : e && !strcmp(e, "alt") ? 1 : 2;
	}
	return v;
}

int charsiu_npu_matmul_group(struct charsiu_npu *g, const int *ids,
			     unsigned n, const float *X, unsigned m,
			     float *const *Ys)
{
	double t0 = now_us();
	int rc, where;

	if (!g)
		return -1;
	where = alt_ids(g, ids, n);
	if (g->alt && (group_mix() == 0 || (group_mix() == 1 && where))) {
		g->bgroup_mixed++;
		return -1;
	}
	if (where) {
		int aids[NPU_GROUP_MAX];

		if (n > NPU_GROUP_MAX || npu_flush_pending(g))
			return -1;
		charsiu_npu_new_input(g);
		if (where < 0) {
			unsigned ord[NPU_GROUP_MAX];
			unsigned na = alt_split(g, ids, n, ord);

			if (!na)
				return -1;
			for (unsigned at = 0; at < n; at = at ? n : na) {
				unsigned c = at ? n - na : na;
				float *py[NPU_GROUP_MAX];

				for (unsigned i = 0; i < c; i++) {
					aids[i] = ids[ord[at + i]];
					py[i] = Ys[ord[at + i]];
				}
				if (c == 1 ? charsiu_npu_matmul(g, aids[0], X, m, py[0])
					   : charsiu_npu_matmul_group(g, aids, c, X, m, py))
					return -1;
			}
			g->bsplit_n++;
			return 0;
		}
		for (unsigned i = 0; i < n; i++)
			aids[i] = ids[i] - NPU_ALT_ID;
		return charsiu_npu_matmul_group(g->alt, aids, n, X, m, Ys);
	}
	g->reuse_ask = 0;
	rc = npu_matmul_group_inner(g, ids, n, X, m, Ys);
	if (rc)
		g->bgroup_fell++;
	g->bwall_us += now_us() - t0;
	return rc;
}

int charsiu_npu_reuse_on(void)
{
	return reuse_enabled();
}

/* the widest K one dispatch carries: a tensor wider than this is sliced */
unsigned charsiu_npu_kmax(const struct charsiu_npu *g)
{
	return g ? g->kmax : 4096;
}

/*
 * Slot i of tensor id, as the deal left it: the device it ran on, its K slice
 * index, and the output channels [n0, n1) it wrote. Slots are n fastest, so
 * the first n_slices of them are K slice 0. -1 past the last slot.
 *
 * THIS IS WHAT TURNS A WRONG ROW INTO A CORE. The overlap fault (both
 * cores in flight, width 24, phi3) was mapped for four days by TEXT -- right
 * or wrong, 16 runs a width -- which can say a width is bad and nothing about
 * where. A miss in the batch probe knows its channels; with this it knows
 * which slot covered them and which core that slot was dealt to.
 */
int charsiu_npu_slot_deal(const struct charsiu_npu *g, int id, unsigned i,
			  unsigned *di, unsigned *ki, unsigned *n0, unsigned *n1)
{
	const struct npu_entry *e;
	const struct npu_slot *s;

	if (alt_id(g, id))
		return charsiu_npu_slot_deal(g->alt, id - NPU_ALT_ID, i, di, ki,
					     n0, n1);
	if (!g || id < 0 || (unsigned)id >= g->n_ent)
		return -1;
	e = &g->ent[id];
	if (i >= e->count)
		return -1;
	s = &g->slot[e->first + i];
	*di = s->di;
	*ki = i / e->n_slices;
	*n0 = s->n0;
	*n1 = s->n0 + s->job.mm.n;
	return 0;
}

/*
 * The word slot i of tensor id wrote for (r, c) in the LAST batched call, and
 * what the gather added for it: raw is the bit pattern (a float on the int4
 * path, an int32 on int8), contrib is that word scaled the way read_rows
 * scales it, and final is the per channel scale applied after the sum (1.0
 * when the group scale already did it). Sum contrib over the slots covering
 * c, times final, and that is Y[r][c] as the gather computed it.
 *
 * fresh = 1 INVALIDATES THE CPU'S CACHE OF THE BUFFER FIRST -- a PREP on a
 * job that has already finished is just the dma_sync -- so a word that changes
 * between a stale read and a fresh one was a line the CPU held, not a number
 * the hardware wrote. That is the one question the overlap fault has left:
 * (row 16, channel 3) is wrong one time in fifty at width 24 with both cores
 * in flight, and text, rows and even the slot cannot say which side of the
 * bus the wrong word came from. -1 when the last call was not this tensor,
 * or (r, c) is not in slot i.
 */
int charsiu_npu_slot_word(struct charsiu_npu *g, int id, unsigned i, unsigned r,
			  unsigned c, int fresh, uint32_t *raw, float *contrib,
			  float *final)
{
	const struct npu_entry *e;
	const struct npu_slot *s;
	const uint8_t *base;
	unsigned nt = 0, d, cc, idx, ki;

	if (alt_id(g, id))
		return charsiu_npu_slot_word(g->alt, id - NPU_ALT_ID, i, r, c,
					     fresh, raw, contrib, final);
	if (!g || id < 0 || (unsigned)id >= g->n_ent || !g->last_ob ||
	    g->last_id != id || !g->bmap)
		return -1;
	e = &g->ent[id];
	if (i >= e->count || r >= g->bmap_m)
		return -1;
	s = &g->slot[e->first + i];
	if (c < s->n0 || c >= s->n0 + s->job.mm.n)
		return -1;
	d = s->di;
	ki = i / e->n_slices;
	/* the region index is this slot's rank among the device's slots */
	for (unsigned j = 0; j < i; j++)
		if (g->slot[e->first + j].di == d)
			nt++;
	if (fresh)
		charsiu_bo_prep(g->dev[d], &g->last_ob->bo[d], 2000000000);
	base = (const uint8_t *)g->last_ob->bo[d].map + (size_t)nt * g->bout_stride;
	cc = c - s->n0;
	idx = g->bmap[(size_t)r * g->bmap_n4 + cc / 4] + cc % 4;
	*raw = ((const uint32_t *)base)[idx];
	if (w4_for(g, e->t)) {
		float v = ((const float *)base)[idx];
		int grp = tensor_grouped(g, e->t);

		*contrib = grp ? v * s->sc[cc] : v;
		*final = grp ? 1.0f : e->t->scale[c];
	} else {
		*contrib = (float)((const int32_t *)base)[idx]
			 * g->bd1[(size_t)ki * g->bmap_m + r];
		*final = e->t->scale[c];
	}
	return 0;
}

void charsiu_npu_reuse_stats(const struct charsiu_npu *g, unsigned long *hits,
			     unsigned long *misses, unsigned long why[5])
{
	*hits = g ? g->reuse_hits : 0;
	*misses = g ? g->reuse_misses : 0;
	for (unsigned i = 0; i < 5; i++)
		why[i] = g ? g->reuse_why[i] : 0;
}

/*
 * SEVERAL PROJECTIONS, ONE SUBMIT AND ONE FENCE.
 *
 * q, k and v all multiply the SAME RMSNorm output, and so do gate and up. They
 * are independent of each other, so there is no reason to wait for one before
 * starting the next -- and round 321 measured the fence at 94% of the hardware
 * path, so a fence removed is worth more than a submit removed.
 *
 * 113 fences a token becomes 65. Whether that is worth anything is what the
 * round measures; the arithmetic is unchanged either way, so the tokens must
 * stay identical.
 */
int charsiu_npu_matvec_group(struct charsiu_npu *g, const int *ids, unsigned n,
			     const struct charsiu_act *a, float **ys)
{
	/*
	 * A GROUP SHARES ONE PACKED INPUT, AND AN AWQ FACTOR IS PER TENSOR.
	 *
	 * That is the whole point of this entry: q, k and v read the same
	 * activation, so it is packed once. npuquant's factor is a property of
	 * the WEIGHTS it was folded into, so two tensors with different factors
	 * need two different inputs and the sharing is gone.
	 *
	 * Refusing here is not a fallback to the CPU: matvec_pair's caller
	 * drops to charsiu_npu_matvec per tensor, which applies the factor.
	 * The cost is the sharing, not the hardware.
	 *
	 * BUT THE FACTORS IN A GROUP ARE THE SAME FACTOR. The sentence above
	 * says two tensors with DIFFERENT factors cannot share, and q, k and v
	 * do not have different ones: the factor is built from mean |x_k| over
	 * a calibration run, they read one activation, and their recorded
	 * statistics are byte-identical -- checked on this model's own
	 * calibration file, all sixteen layers, and gate against up as well.
	 * So the group can pack once and apply the shared factor once, which is
	 * what the vendor gets for free by folding it into the RMSNorm ahead of
	 * the projection instead of scaling the activation at all.
	 *
	 * SHAPE IS NOT THE TEST. attn_output has the same k as attn_q and a
	 * completely different input, so the comparison is on the factor's
	 * VALUES -- via a hash computed once at staging, because memcmp of
	 * 32 KB a tensor a call is 16 MB a token.
	 *
	 * DEFAULT OFF. This path exists only on the board and the host
	 * cannot exercise it, so it is written, legal and switched off until a
	 * round says the tokens are identical.
	 */

	struct npu_entry *e0;
	struct charsiu_joblist jl = { 0 };
	uint32_t outh[8];
	unsigned nh = 0, ntask = 0, i, j;
	double t0, t1, tpack, fspent = 0.0, tcall = now_us();
	double cp_s0[2] = { 0, 0 }, cp_s1[2] = { 0, 0 }, cp_d[2] = { 0, 0 };
	double cp_mb[2] = { 0, 0 }, tpacked = 0.0;
	unsigned cp_nt[2] = { 0, 0 }, cp_sent = 0;
	struct charsiu_bo *cpb[2] = { NULL, NULL };

	if (alt_ids(g, ids, n)) {
		int aids[8];

		if (n > 8)
			return -1;
		if (alt_ids(g, ids, n) < 0) {
			unsigned ord[8], na = alt_split(g, ids, n, ord);

			if (!na)
				return -1;
			for (unsigned at = 0; at < n; at = at ? n : na) {
				unsigned c = at ? n - na : na;
				float *py[8];

				for (i = 0; i < c; i++) {
					aids[i] = ids[ord[at + i]];
					py[i] = ys[ord[at + i]];
				}
				if (c == 1 ? charsiu_npu_matvec(g, aids[0], a, py[0])
					   : charsiu_npu_matvec_group(g, aids, c, a, py))
					return -1;
			}
			g->split_n++;
			return 0;
		}
		for (i = 0; i < n; i++)
			aids[i] = ids[i] - NPU_ALT_ID;
		return charsiu_npu_matvec_group(g->alt, aids, n, a, ys);
	}
	if (g->dead || !n || n > 8)
		return -1;
	for (i = 0; i < n; i++)
		if (ids[i] < 0 || (unsigned)ids[i] >= g->n_ent)
			return -1;

	const struct npu_tensor *gt0 = g->ent[ids[0]].t;
	const float *gks = gt0->kscale;

	/*
	 * ALL OR NONE. The first version let a group through when entry 0
	 * carried a factor and entry 1 did not: entry 1's weights were never
	 * scaled, so multiplying the shared input by entry 0's factor would
	 * have corrupted it. A mixed group has to be refused from either side.
	 */
	for (unsigned gi = 1; gi < n; gi++) {
		const struct npu_tensor *ti = g->ent[ids[gi]].t;

		if ((ti->kscale != NULL) != (gks != NULL)) {
			whine(g, "a group where only some tensors carry an AWQ "
				 "factor cannot share one packed input",
			      (unsigned)gt0->k, (unsigned)gt0->n);
			return -1;
		}
		if (gks && ti->kshash != gt0->kshash) {
			whine(g, "a group whose AWQ factors differ cannot "
				 "share one packed input",
			      (unsigned)gt0->k, (unsigned)gt0->n);
			return -1;
		}
	}
	/*
	 * AND IT SAYS SO. This refusal was SILENT, and a board arm that
	 * measures CHARSIU_NPU_AWQ_SHARE=0 against =1 has no way to tell "the
	 * knob did nothing because sharing was refused for another reason"
	 * from "the knob did nothing because it changes nothing" -- the tokens
	 * are identical either way and that is the whole result being claimed.
	 *
	 * tests/board_awq.sh reads these lines as the positive tell that the
	 * arm ran at all. A silent refusal is exactly what made AWQ's two
	 * wrong-answer paths invisible for as long as they were there.
	 */
	if (gks && !g->awqshare) {
		whine(g, "a tensor with an AWQ factor does not share a packed "
			 "input unless CHARSIU_NPU_AWQ_SHARE=1",
		      (unsigned)gt0->k, (unsigned)gt0->n);
		return -1;
	}
	charsiu_note("a group: checking the entries", (unsigned long)n,
		     (unsigned long)a->n);
	e0 = &g->ent[ids[0]];
	for (i = 1; i < n; i++)
		if (g->ent[ids[i]].t->k != e0->t->k)
			return -1;       /* a group shares one activation */
	if ((unsigned)a->n != e0->t->k)
		return -1;

	/*
	 * The activation, once for every K slice, INTO EVERY DEVICE THE GROUP
	 * USES. A group shares one input vector but its entries may sit on
	 * different devices, and a buffer object belongs to the file that
	 * created it. Packing it twice is a few kilobytes against the megabytes
	 * of weights each submit fetches.
	 */
	{
	unsigned nd = 0;

	tpack = now_us();
	for (unsigned d = 0; d < g->ndev; d++) {
		uint64_t kneed = ~0ull;

		if (pack_needed_on()) {
			kneed = 0;
			for (unsigned gi = 0; gi < n; gi++)
				kneed |= kmask_for(g, &g->ent[ids[gi]], d);
			if (!kneed)
				continue;
		}
		nd++;
	charsiu_note("a group: packing the activation", (unsigned long)d,
		     (unsigned long)e0->k_slices);
	if (g->inprep)
		charsiu_bo_prep(g->dev[d], &g->in[d], 1000000000);
	for (unsigned ki = 0; ki < e0->k_slices; ki++) {
		const struct npu_slot *s = &g->slot[e0->first + ki * e0->n_slices];

		if (ki < 64 && !(kneed & (1ull << ki)))
			continue;

		if (w4_for(g, e0->t)) {
			const float *src = a->f + s->k0;

			/*
			 * STRAIGHT FROM THE ACTIVATION, NO COPY. The packer
			 * reads src[kk] at m = 1, so the scratch buffer was
			 * 463 thousand float copies a token to hand it bytes
			 * it could already see. The running total is the
			 * midrise grid's half step, and midrise is off by
			 * default and measured worse when it was on, so it no
			 * longer costs a double add per element either.
			 */
			if (g->midrise || g->plain || gks) {
				double as = 0.0;

				for (i = 0; i < s->job.mm.k; i++) {
					g->fscr[i] = gks
						? src[i] * gks[s->k0 + i]
						: src[i];
					as += (double)g->fscr[i];
				}
				g->asum[ki] = as;
				src = g->fscr;
			}
			charsiu_pack_input_f16(&s->job.mm, src,
					       (uint8_t *)g->in[d].map
					       + ki * g->in_stride,
					       g->in_stride);
		} else {
			for (i = 0; i < s->job.mm.k; i++)
				g->scratch[i] = (uint8_t)((int)a->q1[s->k0 + i]
							  + 128);
			charsiu_pack_input(&s->job.mm, g->scratch,
					   (uint8_t *)g->in[d].map
					   + ki * g->in_stride,
					   g->in_stride,
					   s->job.input_zero_point);
		}
	}
	in_flush(g, d, kneed, e0->k_slices);
	}
	tpacked = now_us();
	g->pack_us += tpacked - tpack;
	(void)nd;
	}

	/*
	 * ONE JOBLIST PER DEVICE, BOTH SUBMITTED BEFORE EITHER IS WAITED ON.
	 *
	 * This is the whole point of the second file. Submitting is a queueing
	 * ioctl and the fence is waited separately, so issuing device 0's work
	 * and then device 1's leaves both cores running at once without a
	 * thread anywhere.
	 *
	 * Round 356 put 89 ms of a 117 ms token inside the fence, so this is
	 * the only place in the decode where a second core can be worth
	 * anything.
	 */
	if (callprof() == 2)
		cp_fill(g, ids, n);
	/*
	 * CHARSIU_NPU_SUBMIT_ORDER (default on, =0 the control): the core
	 * with more to do goes first. The
	 * second submit starts its core about 10 us after the first, and on
	 * Qwen3-0.6B's q/k/v it is core 1 that carries two tasks (k and v)
	 * against core 0's one (q) -- so the call waited on the late starter.
	 * Which core starts first changes nothing either core computes.
	 * Measured +0.4..1.3% decode in three paired rounds, every pair the
	 * same sign -- inside the arm's own 3% spread, so it is on because it
	 * cannot be worse, not because it is proven better.
	 */
	unsigned sorder[2] = { 0, 1 };

	if (g->ndev == 2 && submit_order_on()) {
		double c[2] = { 0.0, 0.0 };

		for (i = 0; i < n; i++) {
			const struct npu_entry *e = &g->ent[ids[i]];

			for (j = 0; j < e->count; j++) {
				const struct npu_slot *sl = &g->slot[e->first + j];

				c[sl->di] += 25.0 + 115.0 * slice_mb(w4_for(g, e->t),
						sl->job.mm.k, sl->job.mm.n);
			}
		}
		if (c[1] > c[0]) {
			sorder[0] = 1;
			sorder[1] = 0;
		}
	}
	t0 = now_us();
	for (unsigned dd = 0; dd < g->ndev; dd++) {
		unsigned d = g->ndev == 2 ? sorder[dd] : dd;
		unsigned no = 0;

		charsiu_note("a group: building the joblist", (unsigned long)d,
			     (unsigned long)n);
		nh = 0;
		ntask = 0;
		g->handles[nh++] = g->in[d].handle;
		for (i = 0; i < n; i++) {
			struct npu_entry *e = &g->ent[ids[i]];
			unsigned any = 0;

			for (j = 0; j < e->count; j++) {
				const struct npu_slot *s =
					&g->slot[e->first + j];

				/* filter by the SLICE's device, not the
				 * entry's: since round 365 a tensor's slices
				 * are spread across both. */
				if (s->di != d)
					continue;
				if (ntask >= 4 * g->max_slices)
					return -1;
				g->tasks[ntask].regcmd =
					(uint32_t)s->regcmd.dma_address;
				g->tasks[ntask].regcmd_count = s->nreg;
				ntask++;
				if (!lean_handles_on()) {
					g->handles[nh++] = s->wt.handle;
					g->handles[nh++] = s->coef.handle;
				}
				cp_mb[d] += slice_mb(w4_for(g, e->t),
						     s->job.mm.k, s->job.mm.n);
				any = 1;
			}
			if (any) {
				if (!cpb[d])
					cpb[d] = &e->out[d];
				outh[no++] = e->out[d].handle;
			}
		}
		if (!no)
			continue;
		cp_sent |= 1u << d;
		cp_nt[d] = ntask;
		cp_s0[d] = now_us();
		jl.tasks = g->tasks;
		jl.task_count = ntask;
		jl.in_handles = g->handles;
		jl.in_count = nh;
		jl.out_handles = outh;
		jl.out_count = no;
		charsiu_note("a group: submitting", (unsigned long)ntask,
			     (unsigned long)nh);
		if (charsiu_submit_jobs(g->dev[d], &jl, 1)) {
			g->strikes = 3;
			g->dead = 1;
			fprintf(stderr, "charsiu: a %u task group submit "
				"failed on device %u\n", ntask, d);
			return -1;
		}
		cp_s1[d] = now_us();
		g->submits++;
	}
	g->submit_us += now_us() - t0;

	/*
	 * The group's CPU rows, in the same window. A group shares one
	 * activation, so it is rounded through fp16 once for all of them.
	 */
	{
		unsigned any = 0;

		for (i = 0; i < n; i++)
			if (g->ent[ids[i]].cq)
				any = 1;
		if (any) {
			double tc = now_us();

			charsiu_note("a group: the CPU's own rows",
				     (unsigned long)n, (unsigned long)e0->t->k);
			for (uint64_t q = 0; q < e0->t->k; q++)
				g->afscr[q] = charsiu_half_to_float(
					charsiu_float_to_half(a->f[q]));
			{
				const struct npu_entry *es[CPU_ROWS_MAXE];

				for (i = 0; i < n; i++)
					es[i] = &g->ent[ids[i]];
				g->cpu_rows_done += cpu_rows_n(es, ys, n,
							       g->afscr);
			}
			g->cpu_calls++;
			g->cpu_us += now_us() - tc;
		}
	}

	t1 = now_us();
	if (callprof() == 2)
		cp_wait2(g, cp_sent, cpb, cp_d);
	else if (callprof() > 0)
		cp_wait(g, cp_sent, cpb, cp_d);
	if (ed_ready(g, ids, n, cp_sent)) {
		if (ed_wait(g, ids, n, cp_sent)) {
			g->dead = 1;
			return -1;
		}
	} else {
	if (early_done_on()) {
		ed_drop(g, ids, n);
		for (i = 0; i < n; i++)
			g->ent[ids[i]].armed = 0;
		ed_plain++;
		ed_step(65536);
	}
	for (i = 0; i < n; i++)
		for (unsigned d = 0; d < g->ndev; d++) {
			charsiu_note("a group: waiting on the fence",
				     (unsigned long)i, (unsigned long)d);
			charsiu_bo_prep(g->dev[d], &g->ent[ids[i]].out[d],
					2000000000);
		}
	}
	g->fence_us += now_us() - t1;

	t1 = now_us();
	cp_tprep = t1;
	for (i = 0; i < n; i++) {
		struct npu_entry *e = &g->ent[ids[i]];
		const int32_t *out;

		int grp = tensor_grouped(g, e->t);
		float *af = (w4_for(g, e->t) && grp && !g->plain) ? ys[i] : g->accf;

		/*
		 * ONE OF THESE, NOT BOTH. int4 sums into accf and int8 into
		 * acc, and clearing the other one is 2 MB a token of writes
		 * for an array nothing will read: the 128256 wide head alone
		 * is half a megabyte of it.
		 *
		 * AND WHEN THE LAST STEP WOULD BE A COPY, SUM WHERE THE ANSWER
		 * GOES. A grouped int4 tensor applies its scale per slice on
		 * the way in, so the conversion below is ys[i][q] = accf[q]
		 * and nothing else.
		 */
		/* the hardware's rows only: the CPU's are already written */
		int fastc = convert_one_for(g, e);

		charsiu_note("a group: clearing the accumulator",
			     (unsigned long)e->t->n, (unsigned long)e->n_npu);
		if (fastc)
			;       /* convert_one writes every row once */
		else if (w4_for(g, e->t))
			memset(af, 0, (size_t)e->n_npu * sizeof(*af));
		else
			memset(g->acc, 0, (size_t)e->t->n * sizeof(*g->acc));
		for (j = 0; j < e->count; j++) {
			charsiu_note("a group: reading a slice back",
				     (unsigned long)i, (unsigned long)e->count);
			const struct npu_slot *s = &g->slot[e->first + j];
			const uint8_t *base;

			/*
			 * THE TWO NUMBERS THAT CAN MAKE THE NEXT LINE A NULL
			 * DEREFERENCE. e->out is an array of ndev buffers, so
			 * a slot whose di is not a device index reads past it
			 * and takes whatever .map happens to be there. Naming
			 * them here costs one store and turns a segfault into
			 * a sentence.
			 */
			charsiu_note("a group: a slice's device and out slot",
				     (unsigned long)s->di,
				     (unsigned long)s->out_slot);
			if (s->di >= g->ndev || !e->out[s->di].map) {
				fprintf(stderr, "charsiu: slice %u of tensor "
					"%u has device %u of %u and map %p\n",
					j, i, s->di, g->ndev,
					s->di < g->ndev ? e->out[s->di].map
							: NULL);
				g->dead = 1;
				return -1;
			}
			base = (const uint8_t *)e->out[s->di].map +
			       s->out_slot * e->out_stride;

			/*
			 * THE SLICE'S OWN WIDTH AND OFFSET, which decide how
			 * far the two loops below walk. The guard above proved
			 * the base pointer is a real mapping; a garbage n or n0
			 * walks off the end of it, or off the accumulator, and
			 * looks exactly the same from outside.
			 */
			charsiu_note("a group: a slice's width and offset",
				     (unsigned long)s->job.mm.n,
				     (unsigned long)s->n0);
			if (s->n0 + s->job.mm.n > g->max_n ||
			    s->job.mm.n > g->nmax ||
			    (s->out_slot + 1) * (size_t)e->out_stride
				    > e->out[s->di].size) {
				fprintf(stderr, "charsiu: slice %u of tensor "
					"%u wants n0 %u + n %u of %u, slot %u "
					"of a %zu byte buffer\n",
					j, i, s->n0, s->job.mm.n, g->max_n,
					s->out_slot, (size_t)e->out[s->di].size);
				g->dead = 1;
				return -1;
			}

			if (w4_for(g, e->t)) {
				const float *fo = (const float *)base;

				if (fastc) {
					convert_one(ys[i] + s->n0, fo,
						    e->t->scale + s->n0,
						    s->job.mm.n);
					continue;
				}
				if (grp) {
					double hs = g->midrise
						  ? 0.5 * g->asum[s->k0 / g->kmax]
						  : 0.0;
					const float *sc = s->sc;

					/* non null whenever grp is: the two
					 * ask tensor_grouped the same
					 * question, and a gather that will not
					 * allocate fails the staging */
					if (hs == 0.0 && !g->plain) {
						scaled_add(af + s->n0, fo, sc,
							   s->job.mm.n);
						continue;
					}
					for (unsigned q = 0; q < s->job.mm.n; q++)
						af[s->n0 + q] +=
						  (float)((fo[q] + hs) * sc[q]);
				} else {
					for (unsigned q = 0; q < s->job.mm.n; q++)
						af[s->n0 + q] += fo[q];
				}
				continue;
			}
			charsiu_note("a group: summing an int8 slice",
				     (unsigned long)s->job.mm.n,
				     (unsigned long)s->n0);
			out = (const int32_t *)base;
			for (unsigned q = 0; q < s->job.mm.n; q++)
				g->acc[s->n0 + q] += out[q];
		}
		{
			double tf = now_us();

			if (!g->nofini)
				for (unsigned d = 0; d < g->ndev; d++)
					charsiu_bo_fini(g->dev[d], &e->out[d]);
			fspent += now_us() - tf;
		}
		if (af != ys[i] && !fastc) {
			double hsu = 0.0;

			charsiu_note("a group: converting to the caller's rows",
				     (unsigned long)e->t->n,
				     (unsigned long)(uintptr_t)e->t->scale);

			if (g->midrise && !grp)
				for (unsigned ki = 0; ki < e->k_slices; ki++)
					hsu += 0.5 * g->asum[ki];
			/*
			 * grp STILL HAS TO BE ASKED HERE. This branch is
			 * reached with CHARSIU_NPU_PLAIN, and a grouped tensor
			 * has already had a scale applied per slice on the way
			 * in: multiplying by the row scale as well would give
			 * the control a wrong answer, which is worse than
			 * having no control.
			 */
			if (g->exact8) {
				for (unsigned q = 0; q < (unsigned)e->t->n; q++)
					ys[i][q] = exact8_y(g->acc[q],
							    e->t->scale[q],
							    a->d1);
				ex8_outliers(g, e, a, ys[i]);
			} else
			for (unsigned q = 0; q < (unsigned)e->t->n; q++)
				ys[i][q] = w4_for(g, e->t)
					 ? (grp ? g->accf[q]
					        : (float)(((double)g->accf[q]
						   + hsu) * e->t->scale[q]))
					 : (float)g->acc[q] * a->d1
					   * e->t->scale[q];
		}
		g->weight_mb += e->weight_mb;
	}
	g->copy_us += now_us() - t1 - fspent;
	g->fini_us += fspent;
	{
		/*
		 * THE GROUP IS ONE CALL, and that is the whole reason it
		 * exists: q, k and v share a submit and a fence, so charging
		 * the fit three calls' fixed cost for one fence would say
		 * grouping bought nothing. account_call sums the three entries
		 * per device and takes the busier one, which is exactly what
		 * the clock below measured.
		 */
		double took = now_us() - t0;

		g->busy_us += took;
		g->mv_busy_us += took;
		account_call(g, ids, n, took);
	}
	g->call_us += now_us() - tcall;
	if (early_done_on())
		for (i = 0; i < n; i++)
			ed_queue(g, ids[i]);
	if (callprof() > 0)
		cp_record(e0->t->name, tcall, tpacked, cp_s0, cp_s1, cp_d,
			  cp_sent, cp_nt, cp_mb, now_us());
	/*
	 * CLEAR THE BREADCRUMB ON THE WAY OUT, or it outlives the function
	 * and every crash in the CALLER is reported against the last thing
	 * this did. Round 385 spent a board run on "a slice's width and offset
	 * (512, 0)" where both numbers were legal and every bound around them
	 * held -- which is exactly what a stale note looks like.
	 */
	charsiu_note("something outside the NPU code", 0, 0);
	return 0;
}

/*
 * THE FIRST PROMPT PAID FOR THE BUFFERS, AND THE VENDOR'S DOES NOT.
 *
 * Every batched geometry allocates its output objects, the input objects and
 * the scratch on its first call, and the stage table counted it: 13 batch
 * buffer allocations, 11.5 ms, inside `prep` of a 124 token Qwen3-0.6B
 * prompt, plus the page faults the first CPU touch of each mapping takes
 * inside `read` and `pack`, plus the read order table for the new width.
 * rkllm does all of that in rkllm_init, before its prompt clock starts.
 *
 * So a tensor that is staged while a batched chunk of m rows is running gets
 * them here, at m, inside the staging clock -- the same buffers, the same
 * pool and the same keys batch_outbuf and batch_bufs would have built a
 * moment later, so the first call finds them and allocates nothing. Two
 * output buffers a geometry when the gather may be deferred, because gate
 * and up are the same geometry and the second one would otherwise allocate
 * its own while the first still owes a read (see batch_outbuf).
 *
 * IT MOVES THE COST, it does not remove it: a one shot run pays it in
 * `staging` instead of `prompt`. Nothing about the arithmetic changes; the
 * buffers are read only after the hardware writes them, the touch below is a
 * READ (a dirty CPU line over an output object would be written back over
 * the device's answer), and the prep before every read invalidates.
 *
 * CHARSIU_NPU_PREWARM=0 is the control.
 */
static int prewarm_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_PREWARM", 1);
	return v;
}

static void prewarm_touch(const struct charsiu_bo *bo)
{
	const volatile uint8_t *p = bo->map;
	uint8_t sink = 0;

	if (!p)
		return;
	for (size_t o = 0; o < bo->size; o += 4096)
		sink ^= p[o];
	(void)sink;
}

int charsiu_npu_prewarm(struct charsiu_npu *g, int id, unsigned m)
{
	const struct npu_entry *e;
	unsigned nslots[2] = { 0, 0 }, wide = 0, most, need, got = 0, a_n;
	unsigned claimed[2];
	double a_us;

	if (alt_id(g, id))
		return charsiu_npu_prewarm(g->alt, id - NPU_ALT_ID, m);
	if (!g || g->dead || !prewarm_on() || id < 0 ||
	    (unsigned)id >= g->n_ent || m < 2 || is_small_m(m))
		return 0;
	e = &g->ent[id];
	if (batch_refused(g, id, m))
		return 0;
	for (unsigned i = 0; i < e->count; i++) {
		const struct npu_slot *s = &g->slot[e->first + i];

		nslots[s->di]++;
		if (s->job.mm.n > wide)
			wide = (unsigned)s->job.mm.n;
	}
	most = nslots[0] > nslots[1] ? nslots[0] : nslots[1];
	if (batch_bufs(g, m, e->k_slices, most))
		return -1;
	need = defer_read_on() ? 2 : 1;
	/* charged to its own counter: batch_outbuf adds to balloc, which the
	 * stage table prints as "inside prep" -- and this is not */
	a_us = g->balloc_us;
	a_n = g->balloc_n;
	while (got < need) {
		struct npu_outbuf *ob = batch_outbuf(g, wide, most, m);

		if (!ob)
			break;
		for (unsigned d = 0; d < g->ndev; d++)
			prewarm_touch(&ob->bo[d]);
		claimed[got++] = (unsigned)(ob - g->obuf);
		ob->pending = 1;
	}
	for (unsigned i = 0; i < got; i++)
		g->obuf[claimed[i]].pending = 0;
	g->bprewarm_us += g->balloc_us - a_us;
	g->bprewarm_n += g->balloc_n - a_n;
	g->balloc_us = a_us;
	g->balloc_n = a_n;
	for (unsigned d = 0; d < g->ndev; d++) {
		for (unsigned ki = 0; ki < g->bin_nks; ki++)
			prewarm_touch(&g->bin[d][ki]);
		prewarm_touch(&g->breg[d]);
	}
	/*
	 * AND THE ROW TILES' OWN, when this width will be tiled: both tile
	 * banks at the widest block, four output buffers per geometry at the
	 * block width (two blocks in flight, and gate and up -- or k and v --
	 * share a geometry), and the read order table for each block width,
	 * parked. The m table is built last so it is the live one, as before.
	 */
	if (mtile_n() > 1 && !e->t->kscale &&
	    !(g->ndev > 1 && batch_serial_for(m))) {
		unsigned rows[MTILE_MAX], T = mtile_plan(m, rows);

		if (T > 1 && !is_small_m(rows[T - 1])) {
			unsigned tc[4], tg = 0;

			for (unsigned b = 0; b < 2; b++) {
				int bad;

				bank_swap_with(g, &g->bank_tile[b]);
				bad = batch_bufs(g, rows[0], e->k_slices, most);
				if (!bad)
					for (unsigned d = 0; d < g->ndev; d++) {
						for (unsigned ki = 0;
						     ki < g->bin_nks; ki++)
							prewarm_touch(&g->bin[d][ki]);
						prewarm_touch(&g->breg[d]);
					}
				bank_swap_with(g, &g->bank_tile[b]);
				if (bad)
					return -1;
			}
			a_us = g->balloc_us;
			a_n = g->balloc_n;
			while (tg < 4) {
				struct npu_outbuf *ob = batch_outbuf_t(g, wide,
						most, rows[0], rows[0]);

				if (!ob)
					break;
				for (unsigned d = 0; d < g->ndev; d++)
					prewarm_touch(&ob->bo[d]);
				tc[tg++] = (unsigned)(ob - g->obuf);
				ob->pending = 1;
			}
			for (unsigned i = 0; i < tg; i++)
				g->obuf[tc[i]].pending = 0;
			g->bprewarm_us += g->balloc_us - a_us;
			g->bprewarm_n += g->balloc_n - a_n;
			g->balloc_us = a_us;
			g->balloc_n = a_n;
			if (bmap_build(g, e, rows[T - 1]) ||
			    bmap_build(g, e, rows[0]))
				return -1;
		}
	}
	return bmap_build(g, e, m);
}
