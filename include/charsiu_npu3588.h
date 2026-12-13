// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 w8a8 backend: llama.c's projections on the RK3588 int32-out
 * program (job_rk3588.c, rk3588_mm.out_i32), and nothing else.
 *
 * WHAT IT COMPUTES, AND WHAT IT MUST EQUAL. The answer is npu_matvec's
 * (src/npuquant.c), the CPU w8a8 reference, BIT FOR BIT: the same int8
 * weights (npu_tensor_build's, one scale a row), the same int8 activation
 * (charsiu_act_q1), the same int32 dot product, and the same dequant,
 * (float)(((double)dot * scale[o]) * d1). The NPU only replaces the int32
 * dot, which is exact in any order, so equality is the oracle and there is
 * no tolerance anywhere.
 *
 *   weights   packed ONCE, at load (llama.c's r88_stage_all) or else on the
 *             tensor's first use: N padded to a multiple
 *             of 32 and cut by output channel into one share a core
 *             (CHARSIU_NPU3588_CORES, 1 to 3, default 1), each share one
 *             buffer on its core's fd; K cut into slices of 1024 on the host
 *             (each padded to a multiple of 32), each slice in
 *             rocket-userspace's tile layout so a tile of output channels is
 *             a contiguous range of it. The shares are disjoint, so the
 *             weights take one copy in all, however many cores
 *   a call    M rows (decode M = 1) padded to a multiple of 4, every slice and
 *             every tile of a core's share one task of ONE job on that core's
 *             fd, every job submitted before any wait, the int32 slices
 *             summed in slice order, dequantised as above
 *   a group   tensors that read the same input (q, k, v; gate, up): one
 *             round, every member's tasks in the one job a core, the input
 *             packed once; each member keeps its own split and its own
 *             answer, which is the answer it gives alone
 *
 * WHAT IT REFUSES, and the caller then takes the CPU path, which is the
 * reference itself: int4 (packed or CHARSIU_NPU_W4/W4V), a k factor (AWQ), a
 * grouped int8 scale, CHARSIU_NPU_A16, the midrise grid, CHARSIU_NO_QACT. The
 * fp16 attention mirror and speculation are never opened on this SoC.
 *
 * The device is the real one (charsiu_open_rk3588) or, in a build with
 * CHARSIU_RK3588_SIM defined, the desk simulator (src/npu3588_sim.c), which
 * executes the emitted register stream against the buffer contents. The
 * production build has no simulator in it at all.
 */
#ifndef CHARSIU_NPU3588_H
#define CHARSIU_NPU3588_H

#include <stddef.h>
#include <stdint.h>

struct npu3588;
struct npu_tensor;
struct charsiu_act;

/*
 * The K slice and the row ceiling of one job; M above it is chunked. 128 is
 * a silicon limit, not a tuning choice: r448 (TaishanPi 4M) ran 160, 192 and
 * 256 rows a job and a 157-token prompt (one 160-row chunk) came out as
 * garbage text on Qwen3-0.6B, Llama-3.2-1B and Qwen3-1.7B, while 128 matched
 * the CPU w8a8 path exactly. The simulator was exact at every ceiling, and
 * charsiu_ppl --batch never makes a chunk over 128 rows, so neither sees it.
 */
#define NPU3588_KSLICE 1024u
#define NPU3588_MMAX   128u
/* the most tensors one grouped call carries (q, k, v; gate, up) */
#define NPU3588_GROUP_MAX 4u

/*
 * NULL, said once on stderr, when the environment asks for something this
 * backend does not do or there is no RK3588 NPU. The caller has already
 * checked the SoC.
 */
struct npu3588 *npu3588_open(void);
void npu3588_close(struct npu3588 *r);
/* 1: give the CPU and NPU clock holds back (a server between requests); 0: take them again */
void npu3588_idle(struct npu3588 *r, int idle);
/*
 * Two lines on stderr: calls, rows, tasks, refusals, time on the device; then
 * the jobs and tasks each core ran.
 */
void npu3588_report(const struct npu3588 *r);
/*
 * CHARSIU_SCHED's decode call shape i (src/sched.h): its members' names, the
 * CPU share settled for each core in sixteenths of that core's channels, and
 * whether it is frozen. Returns how many shapes there are; fin and the rest
 * are written only when i is below that.
 */
int npu3588_sched_shape(const struct npu3588 *r, unsigned i, unsigned *fin, const char **name,
			int *frozen);
/* core's job and task counts so far; -1 for a core the backend did not open */
int npu3588_core_stats(const struct npu3588 *r, unsigned core,
		       unsigned long *jobs, unsigned long *tasks);

/* the reason t stays on the CPU, or NULL if this backend takes it */
const char *npu3588_refuses(const struct npu_tensor *t);

/*
 * y = W x for one activation whose q1 form is already valid (charsiu_act_q1).
 * 0 on success; anything else means y is untouched and the caller computes it
 * on the CPU.
 */
int npu3588_matvec(struct npu3588 *r, const struct npu_tensor *t,
		   const struct charsiu_act *a, float *y);

/*
 * Y = X W^T for m rows of X (m x t->k floats), each row quantised exactly as
 * the CPU path would quantise it alone. 0 on success, as above.
 */
int npu3588_matmul(struct npu3588 *r, const struct npu_tensor *t,
		   const float *X, unsigned m, float *Y);

/*
 * Several tensors that multiply THE SAME INPUT (q, k and v; gate and up) in
 * one round: one job a core holding every member's tasks, one submit and one
 * wait a core. Each member keeps its own per-core split and its own packed
 * weights, and each output is bit for bit what npu3588_matvec/_matmul gives
 * for that tensor alone. All members must have the same k.
 *
 * Returns the mask of members done (bit i: ys[i] written). A member this
 * backend refuses is left out of the round, its bit is clear and the caller
 * computes it, as it would after a refused npu3588_matvec; it is not counted
 * as refused here, the caller's own call does that. 0 means nothing was done.
 */
unsigned npu3588_matvec_group(struct npu3588 *r, const struct npu_tensor *const *ts,
			      unsigned n, const struct charsiu_act *a, float *const *ys);
unsigned npu3588_matmul_group(struct npu3588 *r, const struct npu_tensor *const *ts,
			      unsigned n, const float *X, unsigned m, float *const *Ys);

/*
 * npu3588_matmul_group's round in two halves, so the CPU can work while the
 * device runs it (the prompt pipeline). _begin quantises m rows of X (m at
 * most npu3588_rows_a_job, one round), packs and submits them, and returns
 * the mask of members taken, 0 for none (nothing in flight, nothing written).
 * _end waits, sums and dequantises into the Ys given to _begin, bit for bit
 * npu3588_matmul_group's, and returns 0; -1 means the round failed, the
 * backend is off and the caller recomputes every member taken. One round in
 * flight at a time; every other entry refuses until its _end.
 */
unsigned npu3588_group_begin(struct npu3588 *r, const struct npu_tensor *const *ts,
			     unsigned n, const float *X, unsigned m, float *const *Ys);
int npu3588_group_end(struct npu3588 *r);
/*
 * _group_end's wait without its sums (CHARSIU_NPU3588_DEFER, default on,
 * exact): 1 when the round was waited for and its sums deferred to
 * npu3588_group_complete, which the caller runs before it reads the Ys
 * (after it has begun the next round, so the sums run under that round's
 * device time); 0 when the round was finished here as _group_end would
 * (it could not be deferred); -1 as _group_end's failure. Any other entry
 * of the backend completes a deferred round first.
 */
int npu3588_group_end_defer(struct npu3588 *r);
int npu3588_group_complete(struct npu3588 *r);

/*
 * Pack t now (at load) rather than on its first call. 0 if it is packed,
 * -1 if this backend refuses it; either way a later call behaves as it would
 * have. The time goes to the open column of the close() summary.
 */
int npu3588_prepare(struct npu3588 *r, const struct npu_tensor *t);
/* 1 while the backend still reads t->q after the pack (the CPU share, int4
 * uncertified channels), so the host copy must stay; see src/membudget.c */
int npu3588_host_reads(const struct npu3588 *r, const struct npu_tensor *t);
/*
 * Give the device every weight slab the CPU has written and not given it yet
 * (CHARSIU_NPU3588_FUSE). The staging calls it once after npu3588_prepare of
 * every tensor, so the cache maintenance of a whole slab (the sync is charged
 * on the whole buffer) is paid in the staging and not by the first prompt.
 * Without it each slab is given at the first submit that reads it, as before;
 * a slab written later (a tensor packed on first use) still is. No-op without
 * FUSE, and with CHARSIU_NPU3588_SLAB_FLUSH=0 (the control).
 */
void npu3588_flush(struct npu3588 *r);
/*
 * The rows one batched job carries: NPU3588_MMAX, or fewer when
 * CHARSIU_NPU3588_KSLICE leaves a 128-row input no room. A batched call of m
 * rows is ceil(m / this) rounds.
 */
unsigned npu3588_rows_a_job(const struct npu3588 *r);
/*
 * The decode knobs as the backend read them at open, so a test can hold each
 * value it sets (and each default) to what the backend runs.
 */
struct npu3588_knobs {
	int stream;              /* 0 off, 1 decode, 2 decode and batched */
	unsigned stream_nt, dec_h, kslice, rows;
	int regcache, flagwait, kdiag, hostpool, fuse;
	unsigned stream_rows;    /* batched calls of up to this many rows stream */
};
void npu3588_get_knobs(const struct npu3588 *r, struct npu3588_knobs *k);
/* the forward passes' tokens, for the per-token figures in the summary */
void npu3588_count_tokens(struct npu3588 *r, unsigned long n);

/*
 * One layer of a prompt chunk's attention on the NPU, in fp16
 * (CHARSIU_NPU3588_ATTN=1, off by default; npu3588.c says what it rounds).
 * Row r of the chunk is at position pos0 + r and sees positions 0 .. pos0 + r
 * (no window). Query head h reads kv head h / (n_head / nkv). 0 on success,
 * with out written; -1 leaves out to the caller's CPU arm.
 */
struct npu3588_attn_job {
	unsigned m, n_head, nkv, hd;
	int pos0;
	float scale;
	const float *q;          /* row r, head h at q + r * qstride + h * hd */
	size_t qstride;
	const float *k, *v;      /* position t, kv head g at k + t * kvt + g * kvh */
	size_t kvt, kvh;
	float *out;              /* row r, head h at out + r * ostride + h * hd */
	size_t ostride;
};
int npu3588_attn_on(const struct npu3588 *r);
int npu3588_attn(struct npu3588 *r, const struct npu3588_attn_job *a);

/*
 * THE LONG-PROMPT ATTENTION (CHARSIU_NPU3588_LATTN=1, off by default, NOT
 * EXACT): one layer of a prompt chunk whose context T = pos0 + m reaches
 * CHARSIU_NPU3588_LATTN_MIN, on the NPU over an fp16 mirror of the cache kept
 * in key blocks across chunks (npu3588.c says what it rounds and why).
 * `layer` and `n_layer` name the mirror, `n_ctx` bounds it. The same contract
 * as npu3588_attn: 0 with out written, -1 leaves out to the CPU arm.
 */
int npu3588_lattn_wants(const struct npu3588 *r, unsigned T);
int npu3588_lattn(struct npu3588 *r, const struct npu3588_attn_job *a,
		  unsigned layer, unsigned n_layer, unsigned n_ctx);
/* the cache ends at pos: no mirrored position at or above it is valid */
void npu3588_lattn_truncate(struct npu3588 *r, int pos);

/*
 * ONE DECODE ROW'S ATTENTION FOR KV HEADS [g0, g1) ON THE NPU (NOT EXACT),
 * over the long-prompt arm's fp16 mirror, in three steps so the caller can run
 * the CPU's attention over the other heads in between: begin (mirror the new
 * position, pack q, submit the scores), mid (softmax, submit the values), end
 * (out written for those heads). a->m must be 1. begin returns -1 to leave
 * every head to the CPU with nothing in flight; once begin returned 0, a -1
 * from mid or end means the NPU failed and is off, and the CPU must compute
 * heads [g0, g1) as well. No other NPU call may run between begin and end.
 */
int npu3588_dattn_begin(struct npu3588 *r, const struct npu3588_attn_job *a,
			unsigned layer, unsigned n_layer, unsigned n_ctx,
			unsigned g0, unsigned g1);
int npu3588_dattn_mid(struct npu3588 *r);

/*
 * THE GATE AND UP JOINED IN THE BACKEND (CHARSIU_NPU3588_JOIN, exact): the
 * next npu3588_matmul_group or npu3588_group_begin of exactly two members,
 * ts[0] and ts[1], leaves Ys[0] = join(Ys[0], Ys[1]) row by row, join being
 * the caller's elementwise function (llama's silu_mul), applied in the sum
 * items while the outputs are in cache when the two members lie alike and no
 * row has an outlier half, and after the outlier fix otherwise.
 * npu3588_join_took says whether the last call (or _group_end) did it for
 * every row; when it says 0 the caller joins as before. Ys[1] is written as
 * well in both cases.
 */
void npu3588_join_next(struct npu3588 *r, void (*join)(float *, const float *, uint32_t));
int npu3588_join_took(struct npu3588 *r);
int npu3588_dattn_end(struct npu3588 *r);

/* ---- the simulator's side, present only under CHARSIU_RK3588_SIM ---- */

/*
 * One task's register stream, executed on the CPU. `res` turns an IOVA range
 * into host memory and returns NULL for a range outside every buffer the job
 * may touch (write != 0: an output buffer of the job). Returns 0, or -1 with
 * the reason in *why for a stream it cannot or will not execute.
 */
typedef void *(*rk3588_sim_resolve)(void *ctx, uint32_t iova, size_t len, int write);
struct rk3588_sim_cbuf {
	uint32_t in[4], wt[5];
	int have, wt_whole;
};
int rk3588_sim_reuse(const uint64_t *words, size_t n, struct rk3588_sim_cbuf *st,
		     const char **why);
int rk3588_sim_task(const uint64_t *words, size_t n, rk3588_sim_resolve res,
		    void *ctx, const char **why);

#endif
