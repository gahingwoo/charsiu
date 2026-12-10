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
 *   weights   packed ONCE, on the tensor's first use: N padded to a multiple
 *             of 32, and on each core (CHARSIU_NPU3588_CORES, 1 to 3,
 *             default 1) the channels a call can give it, one buffer on its
 *             core's fd; K cut into slices of 1024 on the host (each padded
 *             to a multiple of 32), each slice in rocket-userspace's tile
 *             layout so a tile of output channels is a contiguous range of
 *             it. One copy of the weights, plus up to a tile of overlap at
 *             each boundary between two cores
 *   a call    M rows (decode M = 1) padded to a multiple of 4, N cut into the
 *             tiles one core would run and the cores given even runs of
 *             them, every slice and every tile of a core's share one task of
 *             ONE job on that core's fd, every job submitted before any
 *             wait, the int32 slices summed in slice order, dequantised as
 *             above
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

/* the K slice and the row ceiling of one job; M above it is chunked */
#define NPU3588_KSLICE 1024u
#define NPU3588_MMAX   128u

/*
 * NULL, said once on stderr, when the environment asks for something this
 * backend does not do or there is no RK3588 NPU. The caller has already
 * checked the SoC.
 */
struct npu3588 *npu3588_open(void);
void npu3588_close(struct npu3588 *r);
/*
 * Two lines on stderr: calls, rows, tasks, refusals, time on the device; then
 * the jobs and tasks each core ran and the weight bytes it holds.
 */
void npu3588_report(const struct npu3588 *r);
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

/* ---- the simulator's side, present only under CHARSIU_RK3588_SIM ---- */

/*
 * One task's register stream, executed on the CPU. `res` turns an IOVA range
 * into host memory and returns NULL for a range outside every buffer the job
 * may touch (write != 0: an output buffer of the job). Returns 0, or -1 with
 * the reason in *why for a stream it cannot or will not execute.
 */
typedef void *(*rk3588_sim_resolve)(void *ctx, uint32_t iova, size_t len, int write);
int rk3588_sim_task(const uint64_t *words, size_t n, rk3588_sim_resolve res,
		    void *ctx, const char **why);

#endif
