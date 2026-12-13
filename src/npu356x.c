// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3566/RK3568 prompt backend: llama.c's batched projections (the
 * feed forward of a prompt chunk) as fp16 matmuls on the RK356x fp16 program
 * (job_rk3588.c, rk3588_mm.f16 with .rk356x), and nothing else.
 *
 * WHY fp16 AND NOT charsiu's w8a8. The RK3566's convolution has no int32
 * output a board run has found (job_rk3588.c, THE RK356x int32 CUBE), and
 * its vendor compiler refuses w8a16 and w4a16, so the operands are fp16 and
 * so is the output. This is not bit-exact against any CPU path: a cell is
 * the fp16 rounding of a sum of fp16 products, within 2^-10 of sum |a b| on
 * the board (rk3588_gemm_test --rk356x --f16). The gates for using it are
 * perplexity and chat quality, as for the RK3576's w4a16.
 *
 * WHY THE PROMPT ONLY. A decode token reads every weight once; at fp16 that
 * is twice the gguf's Q8_0 bytes through a ~3-4 GB/s NPU memory path, which
 * the four A55s beat (5.5 tok/s CPU on Qwen3-0.6B Q8_0). A prompt chunk reads
 * the weights once for all its rows, and there the NPU's MACs win.
 *
 * THE WEIGHTS ARE CONVERTED PER CALL by default: the 1M has 2 GB, and an fp16
 * copy of a model's feed forward beside its mapped gguf does not fit with
 * room to spare. CHARSIU_NPU356X_CACHE=1 keeps every tensor's fp16 pack on
 * the device after its first call instead (faster, for a model that fits).
 *
 * A CALL is one job: every (row tile, channel tile, K slice) task, each with
 * its own input, weight and output region, run in order by rocket; the K
 * slices' fp16 outputs are summed on the host in fp32. Anything that fails
 * turns the backend off for the process and the caller takes the CPU path.
 *
 *   CHARSIU_NPU356X=0     off
 *   CHARSIU_NPU356X_MIN   the fewest rows a call takes (default 8)
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_rk3588.h"
#include "charsiu_npu356x.h"

static unsigned KSLICE = 1024;   /* K a task, at most (CHARSIU_NPU356X_KSLICE) */
#define MTILE    32u     /* rows a task */
#define NTILE    64u     /* channels a task (fits the CBUF beside 32 x 1024) */
#define TASK_WORDS 160
#define WAIT_NS  20000000000LL  /* a whole call, every job of it */
#define JOB_TASKS 128         /* about 13 ms of tasks: far under rocket's 500 ms a job */

struct cache_ent {
	const struct gguf_tensor *w;
	struct charsiu_bo bo;
};

struct npu356x {
	struct charsiu_device *dev;
	struct charsiu_bo in, wt, out, bias, reg;
	unsigned min_rows;
	int dead, cache;
	struct cache_ent *ce;
	unsigned nce, cap;
	float *row;              /* one dequantised weight row */
	unsigned rowcap;
	unsigned long calls, rows, tasks;
	double ms_dev, ms_pack;
};

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static uint16_t f2h(float f)
{
	__fp16 h = (__fp16)f;
	uint16_t u;

	memcpy(&u, &h, 2);
	return u;
}

static float h2f(uint16_t u)
{
	__fp16 h;

	memcpy(&h, &u, 2);
	return (float)h;
}

struct npu356x *npu356x_open(void)
{
	struct npu356x *r;
	const char *e;

	if (!charsiu_env_flag("CHARSIU_NPU356X", 1))
		return NULL;
	r = calloc(1, sizeof(*r));
	if (!r)
		return NULL;
	r->dev = charsiu_open_rk356x(NULL);
	if (!r->dev) {
		free(r);
		return NULL;
	}
	e = getenv("CHARSIU_NPU356X_MIN");
	r->min_rows = e && *e ? (unsigned)atoi(e) : 8;
	r->cache = charsiu_env_flag("CHARSIU_NPU356X_CACHE", 0);
	e = getenv("CHARSIU_NPU356X_KSLICE");
	if (e && *e && atoi(e) >= 16 && atoi(e) % 16 == 0 && atoi(e) <= 1024)
		KSLICE = (unsigned)atoi(e);
	return r;
}

static void bo_drop(struct npu356x *r, struct charsiu_bo *bo)
{
	if (bo->handle)
		charsiu_bo_free(r->dev, bo);
	memset(bo, 0, sizeof(*bo));
}

void npu356x_close(struct npu356x *r)
{
	if (!r)
		return;
	if (r->calls)
		fprintf(stderr, "charsiu: rk356x NPU prompt: %lu calls, %lu rows, %lu tasks, "
			"%.0f ms on the device, %.0f ms packing\n",
			r->calls, r->rows, r->tasks, r->ms_dev, r->ms_pack);
	for (unsigned i = 0; i < r->nce; i++)
		bo_drop(r, &r->ce[i].bo);
	free(r->ce);
	bo_drop(r, &r->in);
	bo_drop(r, &r->wt);
	bo_drop(r, &r->out);
	bo_drop(r, &r->bias);
	bo_drop(r, &r->reg);
	free(r->row);
	charsiu_close(r->dev);
	free(r);
}

/* bo at least need bytes; its contents are not kept */
static int grow(struct npu356x *r, struct charsiu_bo *bo, size_t need)
{
	if (bo->handle && bo->size >= need)
		return 0;
	bo_drop(r, bo);
	return charsiu_bo_alloc(r->dev, need + 4096, bo);
}

static unsigned ks_count(unsigned k)
{
	return (k + KSLICE - 1) / KSLICE;
}

static unsigned ks_width(unsigned k, unsigned s)
{
	unsigned k0 = s * KSLICE;

	return k - k0 < KSLICE ? k - k0 : KSLICE;
}

/* the one-task problem of a (rows, channels, slice) tile, addresses 0 */
static struct rk3588_mm tile_mm(unsigned mt, unsigned nt, unsigned kw)
{
	struct rk3588_mm mm = { .w = 1, .h = mt, .k = kw, .n = nt, .f16 = 1, .rk356x = 1 };

	return mm;
}

/* bytes of one channel tile's pack at slice width kw */
static size_t wtile_bytes(unsigned nt, unsigned kw)
{
	struct rk3588_mm mm = tile_mm(MTILE, nt, kw);

	return (rk3588_f16_weight_bytes(&mm) + 255) & ~(size_t)255;
}

/* the offset of channel tile j, slice s in a tensor's pack */
static size_t wpack_off(unsigned n, unsigned k, unsigned j, unsigned s)
{
	unsigned nts = (n + NTILE - 1) / NTILE, kss = ks_count(k);
	size_t off = 0;

	for (unsigned jj = 0; jj < nts; jj++)
		for (unsigned ss = 0; ss < kss; ss++) {
			unsigned nt = n - jj * NTILE < NTILE ? n - jj * NTILE : NTILE;

			if (jj == j && ss == s)
				return off;
			off += wtile_bytes(nt, ks_width(k, ss));
		}
	return off;
}

static size_t wpack_bytes(unsigned n, unsigned k)
{
	return wpack_off(n, k, (n + NTILE - 1) / NTILE, 0);
}

/* the whole tensor into dst, tile by tile: fp16 of gguf_row_f32 */
static int pack_weights(struct npu356x *r, const struct gguf_tensor *w, uint8_t *dst)
{
	unsigned k = (unsigned)w->ne[0], n = (unsigned)w->ne[1];
	unsigned nts = (n + NTILE - 1) / NTILE, kss = ks_count(k);
	uint16_t *tile = malloc((size_t)NTILE * KSLICE * 2);

	if (!tile)
		return -1;
	if (r->rowcap < k) {
		free(r->row);
		r->row = malloc((size_t)k * sizeof(float));
		r->rowcap = r->row ? k : 0;
		if (!r->row) {
			free(tile);
			return -1;
		}
	}
	for (unsigned j = 0; j < nts; j++) {
		unsigned nt = n - j * NTILE < NTILE ? n - j * NTILE : NTILE;

		for (unsigned s = 0; s < kss; s++) {
			unsigned kw = ks_width(k, s);
			struct rk3588_mm mm = tile_mm(MTILE, nt, kw);

			for (unsigned o = 0; o < nt; o++) {
				gguf_row_f32(w, (uint64_t)j * NTILE + o, r->row);
				for (unsigned c = 0; c < kw; c++)
					tile[(size_t)o * kw + c] = f2h(r->row[(size_t)s * KSLICE + c]);
			}
			rk3588_pack_weights_f16(&mm, tile, (uint16_t *)(dst + wpack_off(n, k, j, s)));
		}
	}
	free(tile);
	return 0;
}

static struct charsiu_bo *cached(struct npu356x *r, const struct gguf_tensor *w)
{
	for (unsigned i = 0; i < r->nce; i++)
		if (r->ce[i].w == w)
			return &r->ce[i].bo;
	return NULL;
}

int npu356x_matmul(struct npu356x *r, const struct gguf_tensor *w,
		   const float *X, unsigned m, float *Y)
{
	unsigned k, n, mts, nts, kss, ntask = 0;
	size_t in_tile, out_tile, nregw;
	struct charsiu_bo *wbo;
	struct charsiu_task *tasks = NULL;
	uint16_t *hx = NULL, *ho = NULL;
	double t0;
	int rc = -1;

	if (!r || r->dead || m < r->min_rows || w->n_dims < 2)
		return -1;
	if (w->type != GGML_Q8_0 && w->type != GGML_Q4_0 && w->type != GGML_F16)
		return -1;
	k = (unsigned)w->ne[0];
	n = (unsigned)w->ne[1];
	if (k % 16 || n % 16)
		return -1;
	mts = (m + MTILE - 1) / MTILE;
	nts = (n + NTILE - 1) / NTILE;
	kss = ks_count(k);
	{
		struct rk3588_mm mm = tile_mm(MTILE, NTILE, KSLICE);

		in_tile = (rk3588_f16_input_bytes(&mm) + 255) & ~(size_t)255;
		out_tile = (rk3588_f16_output_bytes(&mm) + 255) & ~(size_t)255;
		if (!rk3588_f16_fits(&mm))
			return -1;
	}

	/* the weights: cached, or packed into the scratch buffer now */
	t0 = now_ms();
	wbo = r->cache ? cached(r, w) : NULL;
	if (!wbo) {
		struct charsiu_bo *dst = &r->wt;

		if (r->cache) {
			struct cache_ent *ce;

			if (r->nce == r->cap) {
				unsigned cap = r->cap ? r->cap * 2 : 64;
				struct cache_ent *g = realloc(r->ce, cap * sizeof(*g));

				if (!g)
					goto off;
				r->ce = g;
				r->cap = cap;
			}
			ce = &r->ce[r->nce];
			memset(ce, 0, sizeof(*ce));
			if (charsiu_bo_alloc(r->dev, wpack_bytes(n, k) + 4096, &ce->bo))
				goto off;
			ce->w = w;
			r->nce++;
			dst = &ce->bo;
		} else if (grow(r, dst, wpack_bytes(n, k))) {
			goto off;
		}
		if (charsiu_bo_prep(r->dev, dst, WAIT_NS))
			goto off;
		if (pack_weights(r, w, dst->map)) {
			charsiu_bo_fini(r->dev, dst);
			goto off;
		}
		charsiu_bo_fini(r->dev, dst);
		wbo = dst;
	}

	/* the input: each row tile, each K slice, its own region */
	if (grow(r, &r->in, in_tile * mts * kss) ||
	    grow(r, &r->out, out_tile * mts * nts * kss) ||
	    grow(r, &r->bias, NTILE * 4) ||
	    grow(r, &r->reg, (size_t)mts * nts * kss * TASK_WORDS * 8))
		goto off;
	hx = malloc((size_t)MTILE * KSLICE * 2);
	tasks = malloc((size_t)mts * nts * kss * sizeof(*tasks));
	if (!hx || !tasks)
		goto off;
	if (charsiu_bo_prep(r->dev, &r->in, WAIT_NS))
		goto off;
	for (unsigned i = 0; i < mts; i++) {
		unsigned mt = m - i * MTILE < MTILE ? m - i * MTILE : MTILE;

		for (unsigned s = 0; s < kss; s++) {
			unsigned kw = ks_width(k, s);
			struct rk3588_mm mm = tile_mm(mt, NTILE, kw);

			for (unsigned y = 0; y < mt; y++)
				for (unsigned c = 0; c < kw; c++)
					hx[(size_t)y * kw + c] =
						f2h(X[(size_t)(i * MTILE + y) * k + s * KSLICE + c]);
			rk3588_pack_input_f16(&mm, hx,
					      (uint16_t *)((uint8_t *)r->in.map +
							   (i * kss + s) * in_tile));
		}
	}
	charsiu_bo_fini(r->dev, &r->in);
	if (charsiu_bo_prep(r->dev, &r->bias, WAIT_NS))
		goto off;
	memset(r->bias.map, 0, r->bias.size);
	charsiu_bo_fini(r->dev, &r->bias);

	/* the streams, one task a tile */
	if (charsiu_bo_prep(r->dev, &r->reg, WAIT_NS))
		goto off;
	for (unsigned i = 0; i < mts; i++) {
		unsigned mt = m - i * MTILE < MTILE ? m - i * MTILE : MTILE;

		for (unsigned j = 0; j < nts; j++) {
			unsigned nt = n - j * NTILE < NTILE ? n - j * NTILE : NTILE;

			for (unsigned s = 0; s < kss; s++) {
				struct rk3588_mm mm = tile_mm(mt, nt, ks_width(k, s));
				size_t slot = (size_t)ntask * TASK_WORDS;

				mm.input_addr = (uint32_t)r->in.dma_address +
						(uint32_t)((i * kss + s) * in_tile);
				mm.weight_addr = (uint32_t)wbo->dma_address +
						 (uint32_t)wpack_off(n, k, j, s);
				mm.output_addr = (uint32_t)r->out.dma_address +
						 (uint32_t)(((size_t)(i * nts + j) * kss + s) * out_tile);
				mm.bias_addr = (uint32_t)r->bias.dma_address;
				nregw = rk3588_emit_matmul(&mm, (uint64_t *)r->reg.map + slot, TASK_WORDS);
				if (!nregw) {
					charsiu_bo_fini(r->dev, &r->reg);
					goto off;
				}
				tasks[ntask].regcmd = (uint32_t)r->reg.dma_address +
						      (uint32_t)(slot * 8);
				tasks[ntask].regcmd_count = (uint32_t)nregw;
				ntask++;
			}
		}
	}
	charsiu_bo_fini(r->dev, &r->reg);
	r->ms_pack += now_ms() - t0;

	t0 = now_ms();
	{
		/*
		 * At most JOB_TASKS tasks a job: rocket times a JOB out after
		 * 500 ms, not a task, and an output head of 151936 channels is
		 * thousands of tasks. The jobs run in order.
		 */
		uint32_t ins[4] = { r->in.handle, wbo->handle, r->bias.handle, r->reg.handle };
		uint32_t outs[1] = { r->out.handle };
		unsigned njobs = (ntask + JOB_TASKS - 1) / JOB_TASKS;
		struct charsiu_joblist *jobs = calloc(njobs, sizeof(*jobs));

		if (!jobs)
			goto off;
		for (unsigned j = 0; j < njobs; j++) {
			jobs[j].tasks = tasks + (size_t)j * JOB_TASKS;
			jobs[j].task_count = ntask - j * JOB_TASKS < JOB_TASKS ? ntask - j * JOB_TASKS
									  : JOB_TASKS;
			jobs[j].in_handles = ins;
			jobs[j].in_count = 4;
			jobs[j].out_handles = outs;
			jobs[j].out_count = 1;
		}
		if (charsiu_submit_jobs(r->dev, jobs, njobs)) {
			free(jobs);
			goto off;
		}
		free(jobs);
	}
	if (charsiu_bo_prep(r->dev, &r->out, WAIT_NS)) {
		fprintf(stderr, "charsiu: rk356x NPU prompt job timed out; the NPU is off for this run\n");
		goto off;
	}
	r->ms_dev += now_ms() - t0;

	/* the K slices summed in fp32, slice order */
	ho = malloc((size_t)MTILE * NTILE * 2);
	if (!ho) {
		charsiu_bo_fini(r->dev, &r->out);
		goto off;
	}
	memset(Y, 0, (size_t)m * n * sizeof(float));
	for (unsigned i = 0; i < mts; i++) {
		unsigned mt = m - i * MTILE < MTILE ? m - i * MTILE : MTILE;

		for (unsigned j = 0; j < nts; j++) {
			unsigned nt = n - j * NTILE < NTILE ? n - j * NTILE : NTILE;

			for (unsigned s = 0; s < kss; s++) {
				struct rk3588_mm mm = tile_mm(mt, nt, ks_width(k, s));

				rk356x_unpack_output_f16(&mm, (const uint16_t *)((const uint8_t *)r->out.map +
						((size_t)(i * nts + j) * kss + s) * out_tile), ho);
				for (unsigned y = 0; y < mt; y++)
					for (unsigned o = 0; o < nt; o++)
						Y[(size_t)(i * MTILE + y) * n + j * NTILE + o] +=
							h2f(ho[(size_t)y * nt + o]);
			}
		}
	}
	charsiu_bo_fini(r->dev, &r->out);
	r->calls++;
	r->rows += m;
	r->tasks += ntask;
	rc = 0;
	goto out;
off:
	r->dead = 1;
out:
	free(hx);
	free(ho);
	free(tasks);
	return rc;
}
