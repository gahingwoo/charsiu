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
 *   CHARSIU_NPU356X_MIN   the fewest rows a call takes (default I8_MIN_ROWS in
 *                         int8, 8 in fp16); a shorter chunk is the CPU's
 *
 * THE int8 ARM (the default; CHARSIU_NPU356X_INT8=0 is fp16, with k, v and up
 * on the CPU, and CHARSIU_NPU356X_PIPE=0 implies it): w8a8 with an fp16 output (rk3588_mm
 * rk356x_out_f16, every shape exact on a TaishanPi 1M, r544), half the
 * weight bytes of the fp16 arm. Scales are per (row, K slice) on both
 * sides, which the K slicing gives for free: each slice is its own task
 * with its own input, and the host sums the slices in fp32 anyway. So a
 * weight row of a K = 3072 tensor has three scales, an activation row one
 * per slice of CHARSIU_NPU356X_I8_KSLICE (default 1024; 256 gives four on a
 * 1024-wide input, at four times the tasks). Codes are symmetric, in
 * [-127, 127]: no zero point, so the program needs no bias (f16o reads
 * none). The accumulator goes through OUT_CVT's shift before the fp16
 * conversion (r544: the shift applies first, an integer shift), so a cell
 * loses up to 2^shift of |acc| and overflows past 65504 * 2^shift. The
 * shift is CHARSIU_NPU356X_I8_SHIFT, default log2(kw / 64) for a slice of
 * kw (4 at 1024): |acc| up to about 1M, a loss of 16 against a typical
 * |acc| in the tens of thousands. A call with an inf or a NaN in its output
 * is given back to the CPU (counted, not fatal).
 *
 * CHARSIU_NPU356X_KVUP (default 1 in int8, 0 in fp16): llama.c names k, v and up as calls
 * whose input is the previous call's (q's and gate's), and that entry never
 * reached this backend, so those three, a third of a layer's weights on
 * Qwen3-0.6B, ran on the CPU a row at a time in every measurement up to r545
 * (its 224 calls over two 28-layer prompts are 4 a layer: q, o, gate, down).
 * 1 sends them here too, in the same arithmetic; 0 leaves them on the CPU. In
 * fp16 that stopped paying once the CPU repacked its weights.
 *
 * CHARSIU_NPU356X_PIPE=1 (the default; 0 is the code above it): the same
 * tasks' arithmetic with the host side rewritten; see THE PIPELINE below. Same
 * bits as without it, but for a row with an inf or a NaN (_BADROWS).
 */
#define _DEFAULT_SOURCE       /* mincore */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_rk3588.h"
#include "charsiu_npu356x.h"
#ifdef CHARSIU_RK356X_SIM
#include "charsiu_npu356x_sim.h"   /* the device calls, simulated */
#endif

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
#define P356_NEON 1
#endif

static unsigned KSLICE = 1024;   /* K a task, at most (CHARSIU_NPU356X_KSLICE) */
#define MTILE    32u     /* rows a task */
#define NTILE    64u     /* channels a task (fits the CBUF beside 32 x 1024) */
#define TASK_WORDS 160
#define WAIT_NS  20000000000LL  /* a whole call, every job of it */
#define JOB_TASKS 128         /* about 13 ms of tasks: far under rocket's 500 ms a job */

struct cache_ent {
	const struct gguf_tensor *w;
	struct charsiu_bo bo;
	float *ws;               /* int8 arm: n * slices weight scales */
};

/* CHARSIU_NPU356X_I8_TOP: an activation the CPU multiplies */
struct topx {
	float x;                 /* 0: none */
	unsigned c;              /* its column, then its index in ucol */
};

/* THE PACK FILE: its header, one entry a chunk, then the chunks */
#define PF_MAGIC  0x46503335u    /* "53PF" */
#define PF_FORMAT 1u             /* bump when the pack, its scales or its order change */
#define PF_PAGE   4096u
struct pf_head {
	uint32_t magic, format, ks, nt, chunk_kb, count;
	uint64_t size;           /* of the whole file */
	char stamp[72];          /* the model's size and mtime, from the runner */
};
struct pf_ent {
	char name[80];
	uint32_t type, k, n0, nch;
	uint64_t off, ws, bytes; /* the pack, its scales, the pack's length */
};
struct pf_seen {
	const struct gguf_tensor *w;
	unsigned n0, nch;
};

/* CHARSIU_NPU356X_PIPE: one chunk of channel tiles in flight */
#define PIPE_RING 3
struct pipe_slot {
	struct charsiu_bo wt, out, reg;
	float *ws;               /* int8, uncached: this chunk's weight scales */
	size_t wscap;
	struct charsiu_task *tasks;
	unsigned taskcap;
	const float *use_ws;
	int8_t *wc;              /* CHARSIU_NPU356X_I8_TOP: [column][channel] codes */
	size_t wccap;
	int wc_done;
	unsigned n0, n1;         /* the channels it computes */
	int busy;
};

struct pipe_cent {               /* a cached chunk of a tensor's pack */
	const struct gguf_tensor *w;
	unsigned n0;
	struct charsiu_bo bo;
	float *ws;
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
	int i8;                  /* CHARSIU_NPU356X_INT8 */
	unsigned i8_kslice;
	int i8_shift;            /* -1: log2(kw / 64) */
	float *ws;               /* int8 arm, uncached: this call's weight scales */
	size_t wscap;
	unsigned long ovf;       /* int8 calls given back for an inf or NaN */

	int kvup;                /* CHARSIU_NPU356X_KVUP */
	int pipe, wreuse;        /* CHARSIU_NPU356X_PIPE, _WREUSE */
	unsigned mt, nt, ks;     /* the pipeline's tile: rows, channels, K */
	size_t chunk, cache_max, cache_now;
	int cache_full;
	struct pipe_slot ring[PIPE_RING];
	struct pipe_cent *pc;
	unsigned npc, pccap;
	float *as;               /* int8: a scale per (row, slice) */
	size_t ascap;
	const float *in_x;       /* what the input buffer holds, NULL: nothing */
	unsigned in_m, in_k;
	double ms_in, ms_out, ms_top;

	const char *pf_path;     /* THE PACK FILE */
	const uint8_t *pf;       /* its mapping, or NULL */
	size_t pf_size;
	unsigned pf_next;        /* where the next chunk probably is */
	struct pf_seen *seen;    /* the chunks this process packed, to write it */
	unsigned nseen, seencap;
	unsigned long pf_hits, pf_cold;
	unsigned long ucols;
	unsigned long in_reused, wtasks;
	int badrows;             /* CHARSIU_NPU356X_BADROWS */
	int lean;                /* CHARSIU_NPU356X_LEAN */
	unsigned top;            /* CHARSIU_NPU356X_I8_TOP */
	struct topx *tx;         /* top of them a (row, slice) */
	size_t txcap;
	unsigned *ucol, nu;      /* the distinct columns among them */
	int *umap;               /* column -> its index in ucol, or -1 */
	unsigned ucap;
	uint8_t *rowbad;         /* a flag per row of this call */
	unsigned *badlist, nbad, rowbadcap;
	unsigned long bad_total;
	unsigned long long fetched;  /* weight bytes the tasks read from DRAM */
};

static int pipe_open(struct npu356x *r);
static void pipe_close(struct npu356x *r);
static int pipe_matmul(struct npu356x *r, const struct gguf_tensor *w,
		       const float *X, unsigned m, float *Y, int same);

/*
 * The rows from which int8 beats the four A55 with their repacked weights.
 * Packing costs the same for any number of rows, so there is one: on a
 * TaishanPi 1M Qwen3-0.6B takes about 0.74 s + 16 ms a token in int8 and
 * 56 ms a token on the CPU at 28 tokens (Q4_0), which meet near 19.
 */
#define I8_MIN_ROWS 24u
#define I8_NTILE 128u   /* int8 channels a task: the fp16 tile's weight bytes */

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
	int pipe;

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
	r->min_rows = e && *e ? (unsigned)atoi(e) : 0;
	r->cache = charsiu_env_flag("CHARSIU_NPU356X_CACHE", 0);
	e = getenv("CHARSIU_NPU356X_KSLICE");
	if (e && *e && atoi(e) >= 16 && atoi(e) % 16 == 0 && atoi(e) <= 1024)
		KSLICE = (unsigned)atoi(e);
	pipe = charsiu_env_flag("CHARSIU_NPU356X_PIPE", 1);
	r->i8 = charsiu_env_flag("CHARSIU_NPU356X_INT8", pipe);
	r->i8_kslice = 1024;
	e = getenv("CHARSIU_NPU356X_I8_KSLICE");
	if (e && *e && atoi(e) >= 32 && atoi(e) % 32 == 0 && atoi(e) <= 1024)
		r->i8_kslice = (unsigned)atoi(e);
	r->i8_shift = -1;
	e = getenv("CHARSIU_NPU356X_I8_SHIFT");
	if (e && *e && atoi(e) >= 0 && atoi(e) <= 15)
		r->i8_shift = atoi(e);
	if (!r->min_rows)
		r->min_rows = r->i8 ? I8_MIN_ROWS : 8;
	/* fp16 keeps what was measured with it: k, v and up on the CPU */
	r->kvup = charsiu_env_flag("CHARSIU_NPU356X_KVUP", r->i8);
	if (pipe && pipe_open(r)) {
		npu356x_close(r);
		return NULL;
	}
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
	if (r->calls || r->ovf)
		fprintf(stderr, "charsiu: rk356x NPU prompt (%s): %lu calls, %lu rows, %lu tasks, "
			"%.0f ms on the device, %.0f ms packing%s",
			r->i8 ? "int8, fp16 out" : "fp16",
			r->calls, r->rows, r->tasks, r->ms_dev, r->ms_pack, r->i8 ? "" : "\n");
	if (r->i8 && (r->calls || r->ovf))
		fprintf(stderr, ", K slice %u, %lu calls with an inf or NaN\n",
			r->i8_kslice, r->ovf);
	for (unsigned i = 0; i < r->nce; i++) {
		bo_drop(r, &r->ce[i].bo);
		free(r->ce[i].ws);
	}
	free(r->ws);
	free(r->ce);
	pipe_close(r);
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

static int f16_matmul(struct npu356x *r, const struct gguf_tensor *w,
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

/* ---- the int8 arm ------------------------------------------------------- */

static unsigned i8_kss(const struct npu356x *r, unsigned k)
{
	return (k + r->i8_kslice - 1) / r->i8_kslice;
}

static unsigned i8_kw(const struct npu356x *r, unsigned k, unsigned s)
{
	unsigned k0 = s * r->i8_kslice;

	return k - k0 < r->i8_kslice ? k - k0 : r->i8_kslice;
}

static unsigned i8_shift(const struct npu356x *r, unsigned kw)
{
	unsigned sh = 0;

	if (r->i8_shift >= 0)
		return (unsigned)r->i8_shift;
	while ((64u << sh) < kw)
		sh++;
	return sh;
}

static struct rk3588_mm i8_mm(const struct npu356x *r, unsigned mt, unsigned nt, unsigned kw)
{
	struct rk3588_mm mm = {
		.w = 1, .h = mt, .k = kw, .n = nt, .rk356x = 1,
		.rk356x_out_f16 = 1, .rk356x_out_shift = i8_shift(r, kw),
		.input_zp = 0x80, .weight_zp = 0x80, .output_zp = 0x80,
		.input_scale = 1.0f, .weight_scale = 1.0f, .output_scale = 1.0f,
	};

	return mm;
}

static size_t i8_wtile_bytes(const struct npu356x *r, unsigned nt, unsigned kw)
{
	struct rk3588_mm mm = i8_mm(r, MTILE, nt, kw);

	return (rk3588_weight_bytes(&mm) + 255) & ~(size_t)255;
}

static size_t i8_wpack_off(const struct npu356x *r, unsigned n, unsigned k, unsigned j, unsigned s)
{
	unsigned nts = (n + I8_NTILE - 1) / I8_NTILE, kss = i8_kss(r, k);
	size_t off = 0;

	for (unsigned jj = 0; jj < nts; jj++)
		for (unsigned ss = 0; ss < kss; ss++) {
			unsigned nt = n - jj * I8_NTILE < I8_NTILE ? n - jj * I8_NTILE : I8_NTILE;

			if (jj == j && ss == s)
				return off;
			off += i8_wtile_bytes(r, nt, i8_kw(r, k, ss));
		}
	return off;
}

/* symmetric int8 of x[0..kw), codes as the packers take them (0x80 + q) */
static float i8_quant(const float *x, unsigned kw, uint8_t *q)
{
	float amax = 0, sc, inv;

	for (unsigned c = 0; c < kw; c++)
		amax = fabsf(x[c]) > amax ? fabsf(x[c]) : amax;
	sc = amax > 0 ? amax / 127.0f : 1.0f;
	inv = 1.0f / sc;
	for (unsigned c = 0; c < kw; c++) {
		long v = lrintf(x[c] * inv);

		q[c] = (uint8_t)(0x80 + (v > 127 ? 127 : v < -127 ? -127 : v));
	}
	return sc;
}

/* the whole tensor: int8 codes into dst, a scale per (row, slice) into ws */
static int i8_pack_weights(struct npu356x *r, const struct gguf_tensor *w, uint8_t *dst,
			   float *ws)
{
	unsigned k = (unsigned)w->ne[0], n = (unsigned)w->ne[1];
	unsigned nts = (n + I8_NTILE - 1) / I8_NTILE, kss = i8_kss(r, k);
	/* one channel tile, every slice: [slice][row][kw] */
	uint8_t *tile = malloc((size_t)kss * I8_NTILE * r->i8_kslice);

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
		unsigned nt = n - j * I8_NTILE < I8_NTILE ? n - j * I8_NTILE : I8_NTILE;

		for (unsigned o = 0; o < nt; o++) {
			uint64_t row = (uint64_t)j * I8_NTILE + o;

			gguf_row_f32(w, row, r->row);
			for (unsigned s = 0; s < kss; s++) {
				unsigned kw = i8_kw(r, k, s);

				ws[row * kss + s] =
					i8_quant(r->row + (size_t)s * r->i8_kslice, kw,
						 tile + ((size_t)s * I8_NTILE + o) * r->i8_kslice);
			}
		}
		for (unsigned s = 0; s < kss; s++) {
			unsigned kw = i8_kw(r, k, s);
			struct rk3588_mm mm = i8_mm(r, MTILE, nt, kw);
			uint8_t *src = tile + (size_t)s * I8_NTILE * r->i8_kslice;

			/* the packer reads [nt][kw]: close the rows up when kw < the slice */
			if (kw < r->i8_kslice)
				for (unsigned o = 1; o < nt; o++)
					memmove(src + (size_t)o * kw, src + (size_t)o * r->i8_kslice, kw);
			rk3588_pack_weights(&mm, src, dst + i8_wpack_off(r, n, k, j, s));
		}
	}
	free(tile);
	return 0;
}

static int i8_matmul(struct npu356x *r, const struct gguf_tensor *w,
		     const float *X, unsigned m, float *Y)
{
	unsigned k = (unsigned)w->ne[0], n = (unsigned)w->ne[1];
	unsigned mts = (m + MTILE - 1) / MTILE, nts = (n + I8_NTILE - 1) / I8_NTILE;
	unsigned kss = i8_kss(r, k), ntask = 0;
	size_t in_tile, out_tile, nregw;
	struct charsiu_bo *wbo = NULL;
	struct charsiu_task *tasks = NULL;
	uint8_t *qx = NULL;
	uint16_t *ho = NULL;
	float *as = NULL, *ws = NULL;
	double t0;
	int rc = -1, bad = 0;

	{
		struct rk3588_mm mm = i8_mm(r, MTILE, I8_NTILE, r->i8_kslice);
		uint64_t probe[TASK_WORDS];

		in_tile = (rk3588_input_bytes(&mm) + 255) & ~(size_t)255;
		out_tile = (rk3588_output_bytes(&mm) + 255) & ~(size_t)255;
		if (!rk3588_emit_matmul(&mm, probe, TASK_WORDS))
			return -1;
	}

	/* the weights: cached (with their scales), or packed into scratch now */
	t0 = now_ms();
	if (r->cache)
		for (unsigned i = 0; i < r->nce; i++)
			if (r->ce[i].w == w) {
				wbo = &r->ce[i].bo;
				ws = r->ce[i].ws;
			}
	if (!wbo) {
		struct charsiu_bo *dst = &r->wt;
		size_t wbytes = i8_wpack_off(r, n, k, nts, 0);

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
			ce->ws = malloc((size_t)n * kss * sizeof(float));
			if (!ce->ws || charsiu_bo_alloc(r->dev, wbytes + 4096, &ce->bo)) {
				free(ce->ws);
				goto off;
			}
			ce->w = w;
			r->nce++;
			dst = &ce->bo;
			ws = ce->ws;
		} else {
			if (grow(r, dst, wbytes))
				goto off;
			if (r->wscap < (size_t)n * kss) {
				free(r->ws);
				r->ws = malloc((size_t)n * kss * sizeof(float));
				r->wscap = r->ws ? (size_t)n * kss : 0;
				if (!r->ws)
					goto off;
			}
			ws = r->ws;
		}
		if (charsiu_bo_prep(r->dev, dst, WAIT_NS))
			goto off;
		if (i8_pack_weights(r, w, dst->map, ws)) {
			charsiu_bo_fini(r->dev, dst);
			goto off;
		}
		charsiu_bo_fini(r->dev, dst);
		wbo = dst;
	}

	/* the input: a scale per (row, slice), each (row tile, slice) its own region */
	if (grow(r, &r->in, in_tile * mts * kss) ||
	    grow(r, &r->out, out_tile * mts * nts * kss) ||
	    grow(r, &r->reg, (size_t)mts * nts * kss * TASK_WORDS * 8))
		goto off;
	qx = malloc((size_t)MTILE * r->i8_kslice);
	as = malloc((size_t)m * kss * sizeof(float));
	tasks = malloc((size_t)mts * nts * kss * sizeof(*tasks));
	if (!qx || !as || !tasks)
		goto off;
	if (charsiu_bo_prep(r->dev, &r->in, WAIT_NS))
		goto off;
	for (unsigned i = 0; i < mts; i++) {
		unsigned mt = m - i * MTILE < MTILE ? m - i * MTILE : MTILE;

		for (unsigned s = 0; s < kss; s++) {
			unsigned kw = i8_kw(r, k, s);
			struct rk3588_mm mm = i8_mm(r, mt, I8_NTILE, kw);

			for (unsigned y = 0; y < mt; y++) {
				unsigned row = i * MTILE + y;

				as[(size_t)row * kss + s] =
					i8_quant(X + (size_t)row * k + (size_t)s * r->i8_kslice, kw,
						 qx + (size_t)y * kw);
			}
			rk3588_pack_input(&mm, qx, (uint8_t *)r->in.map + (i * kss + s) * in_tile);
		}
	}
	charsiu_bo_fini(r->dev, &r->in);

	/* the streams, one task a tile */
	if (charsiu_bo_prep(r->dev, &r->reg, WAIT_NS))
		goto off;
	for (unsigned i = 0; i < mts; i++) {
		unsigned mt = m - i * MTILE < MTILE ? m - i * MTILE : MTILE;

		for (unsigned j = 0; j < nts; j++) {
			unsigned nt = n - j * I8_NTILE < I8_NTILE ? n - j * I8_NTILE : I8_NTILE;

			for (unsigned s = 0; s < kss; s++) {
				struct rk3588_mm mm = i8_mm(r, mt, nt, i8_kw(r, k, s));
				size_t slot = (size_t)ntask * TASK_WORDS;

				mm.input_addr = (uint32_t)r->in.dma_address +
						(uint32_t)((i * kss + s) * in_tile);
				mm.weight_addr = (uint32_t)wbo->dma_address +
						 (uint32_t)i8_wpack_off(r, n, k, j, s);
				mm.output_addr = (uint32_t)r->out.dma_address +
						 (uint32_t)(((size_t)(i * nts + j) * kss + s) * out_tile);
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
		/* at most JOB_TASKS tasks a job, as the fp16 arm */
		uint32_t ins[3] = { r->in.handle, wbo->handle, r->reg.handle };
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
			jobs[j].in_count = 3;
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

	/* dequantise: fp16 cell * 2^shift * a_scale * w_scale, slices summed in fp32 */
	ho = malloc((size_t)MTILE * I8_NTILE * 2);
	if (!ho) {
		charsiu_bo_fini(r->dev, &r->out);
		goto off;
	}
	memset(Y, 0, (size_t)m * n * sizeof(float));
	for (unsigned i = 0; i < mts && !bad; i++) {
		unsigned mt = m - i * MTILE < MTILE ? m - i * MTILE : MTILE;

		for (unsigned j = 0; j < nts && !bad; j++) {
			unsigned nt = n - j * I8_NTILE < I8_NTILE ? n - j * I8_NTILE : I8_NTILE;

			for (unsigned s = 0; s < kss && !bad; s++) {
				struct rk3588_mm mm = i8_mm(r, mt, nt, i8_kw(r, k, s));
				float p2 = ldexpf(1.0f, (int)mm.rk356x_out_shift);

				rk356x_unpack_output_f16(&mm, (const uint16_t *)((const uint8_t *)r->out.map +
						((size_t)(i * nts + j) * kss + s) * out_tile), ho);
				for (unsigned y = 0; y < mt && !bad; y++) {
					unsigned row = i * MTILE + y;
					float a = as[(size_t)row * kss + s] * p2;

					for (unsigned o = 0; o < nt; o++) {
						float v = h2f(ho[(size_t)y * nt + o]);
						unsigned col = j * I8_NTILE + o;

						if (!isfinite(v)) {
							bad = 1;
							break;
						}
						Y[(size_t)row * n + col] += v * a * ws[(size_t)col * kss + s];
					}
				}
			}
		}
	}
	charsiu_bo_fini(r->dev, &r->out);
	if (bad) {
		r->ovf++;          /* the CPU computes this one; the backend stays on */
		goto out;
	}
	r->calls++;
	r->rows += m;
	r->tasks += ntask;
	rc = 0;
	goto out;
off:
	r->dead = 1;
out:
	free(qx);
	free(as);
	free(ho);
	free(tasks);
	return rc;
}

/* ---- THE PIPELINE (CHARSIU_NPU356X_PIPE, on by default) ------------------------------- */
/*
 * The same tasks as above (fp16, or int8 with CHARSIU_NPU356X_INT8=1) and the
 * same sums in the same order, so the same bits when the tile is the same.
 * What changes is who waits for whom:
 *
 *   - the scalar host loops are NEON and run on the thread pool: the weight
 *     packs, the input pack, the output's sum. r545: packing 5 to 9 s and the
 *     device 0.9 s of a 141-token prompt's int8 arm;
 *   - a call is cut into chunks of channel tiles (CHARSIU_NPU356X_CHUNK_KB of
 *     weights, default 1024), each its own job with its own output and
 *     stream. The CPU packs chunk c + 1 and sums chunk c - 1 while the NPU
 *     runs chunk c, PIPE_RING of them at most;
 *   - an input the caller says is unchanged (k and v after q, up after gate)
 *     is not packed again;
 *   - int8 packs are placed at their real size: rk3588_weight_bytes is Mesa's
 *     allocation, twice what the CNA reads.
 *
 *   CHARSIU_NPU356X_MTILE   rows a task (8..256, a multiple of 8; default 32)
 *   CHARSIU_NPU356X_NTILE   channels a task (a multiple of 16; default 64 for
 *                           fp16, 128 for int8). Shrunk until a task fits
 *   CHARSIU_NPU356X_WREUSE  1: CNA_CBUF_CON0 WEIGHT_REUSE on a task whose
 *                           weights the task before it in the job left in the
 *                           CBUF, under one bank split. The vendor's rk3566
 *                           compiler does this between the row splits of a
 *                           convolution (0x17 then 0x2017)
 *   CHARSIU_NPU356X_BADROWS=0  a call with an inf or a NaN in it goes back to the
 *                           CPU whole, as without the pipeline. By default only
 *                           the rows that hold one do (npu356x_bad_rows): r545's
 *                           shift overflows on a prompt's outlier tokens, one or
 *                           two rows of 144, and the whole call on the CPU cost
 *                           more than the NPU saved there
 *   CHARSIU_NPU356X_I8_TOP  int8: the N (0..8, default 4) largest activations of
 *                           every (row, K slice) leave the int8 code and are
 *                           multiplied on the CPU in fp32, so the scale is the
 *                           next one's. int8 has one scale for 1024 inputs, and
 *                           a few outliers set it. The weights stay the pack's
 *                           int8 codes and scales
 *   CHARSIU_NPU356X_LEAN    1 (default 0): no PREP_BO before the CPU fills a
 *                           buffer whole and no FINI_BO after it has only read
 *                           one. Each walks every cache line of the buffer on
 *                           one core. PREP_BO waits for writers only, so it
 *                           never held back the packing of a buffer a job
 *                           still reads; the order of this file does that
 *   --cache, CHARSIU_WCACHE=1  int8: the packs on disk, see THE PACK FILE
 *   CHARSIU_NPU356X_CACHE=1 keeps the packs, here too; _CACHE_MB caps them
 *                           (0: no cap), and what does not fit is packed a call
 *
 * NOT RUN ON A BOARD: any tile taller than 32 rows, WEIGHT_REUSE, and jobs in
 * flight while the CPU touches other buffers. tests/npu356x_host.c holds all
 * of it to the loops above through a simulator, which says nothing about the
 * silicon.
 */
#define ROWBLK 8u    /* rows a host block: eight 8-byte atoms are a cache line */

static unsigned con0_get(const uint64_t *w, size_t n)
{
	for (size_t i = 0; i < n; i++)
		if ((w[i] & 0xffff) == 0x1040 && (w[i] >> 48) == 0x0201)
			return (unsigned)((w[i] >> 16) & 0xffffffffu);
	return 0;
}

static void con0_set(uint64_t *w, size_t n, unsigned v)
{
	for (size_t i = 0; i < n; i++)
		if ((w[i] & 0xffff) == 0x1040 && (w[i] >> 48) == 0x0201)
			w[i] = (0x0201ull << 48) | ((uint64_t)v << 16) | 0x1040;
}

static struct rk3588_mm pipe_mm(const struct npu356x *r, unsigned mt, unsigned nt, unsigned kw)
{
	return r->i8 ? i8_mm(r, mt, nt, kw) : tile_mm(mt, nt, kw);
}

/* the bytes the CNA reads, CNA_WEIGHT_SIZE0 */
static size_t pipe_wbytes(const struct npu356x *r, unsigned nt, unsigned kw)
{
	return (size_t)nt * kw * (r->i8 ? 1 : 2);
}

static size_t pipe_wslot(const struct npu356x *r, unsigned nt, unsigned kw)
{
	return (pipe_wbytes(r, nt, kw) + 255) & ~(size_t)255;
}

static unsigned pipe_kw(const struct npu356x *r, unsigned k, unsigned s)
{
	return k - s * r->ks < r->ks ? k - s * r->ks : r->ks;
}

/* channel tile j (from the chunk's first), slice s, of a chunk of nch channels */
static size_t pipe_woff(const struct npu356x *r, unsigned k, unsigned nch, unsigned j, unsigned s)
{
	unsigned kss = (k + r->ks - 1) / r->ks, nt = nch - j * r->nt;
	size_t off = 0, full = 0;

	if (nt > r->nt)
		nt = r->nt;
	for (unsigned t = 0; t < kss; t++) {
		full += pipe_wslot(r, r->nt, pipe_kw(r, k, t));
		if (t < s)
			off += pipe_wslot(r, nt, pipe_kw(r, k, t));
	}
	return off + j * full;
}

static size_t pipe_wtotal(const struct npu356x *r, unsigned k, unsigned nch)
{
	unsigned kss = (k + r->ks - 1) / r->ks, j = (nch - 1) / r->nt;

	return pipe_woff(r, k, nch, j, kss - 1) +
	       pipe_wslot(r, nch - j * r->nt, pipe_kw(r, k, kss - 1));
}

static unsigned env_tile(const char *name, unsigned def, unsigned lo, unsigned hi, unsigned step)
{
	const char *e = getenv(name);
	int v = e && *e ? atoi(e) : 0;

	if (!e || !*e)
		return def;
	if (v < (int)lo || v > (int)hi || v % (int)step) {
		fprintf(stderr, "charsiu: %s=%s is not a multiple of %u in %u..%u; using %u\n",
			name, e, step, lo, hi, def);
		return def;
	}
	return (unsigned)v;
}

static void pf_open(struct npu356x *r);
static void pf_close(struct npu356x *r);

static int pipe_open(struct npu356x *r)
{
	uint64_t probe[TASK_WORDS];
	unsigned nt;

	r->pipe = 1;
	r->ks = r->i8 ? r->i8_kslice : KSLICE;
	r->mt = env_tile("CHARSIU_NPU356X_MTILE", MTILE, ROWBLK, 256, ROWBLK);
	nt = env_tile("CHARSIU_NPU356X_NTILE", r->i8 ? I8_NTILE : NTILE, 16, 1024, 16);
	r->chunk = (size_t)env_tile("CHARSIU_NPU356X_CHUNK_KB", 1024, 64, 65536, 1) << 10;
	r->cache_max = (size_t)env_tile("CHARSIU_NPU356X_CACHE_MB", 0, 0, 65536, 1) << 20;
	r->wreuse = charsiu_env_flag("CHARSIU_NPU356X_WREUSE", 0);
	r->badrows = charsiu_env_flag("CHARSIU_NPU356X_BADROWS", 1);
	r->lean = charsiu_env_flag("CHARSIU_NPU356X_LEAN", 0);
	r->top = r->i8 ? env_tile("CHARSIU_NPU356X_I8_TOP", 4, 0, 8, 1) : 0;
	for (r->nt = nt; r->nt >= 16; r->nt -= 16) {
		struct rk3588_mm mm = pipe_mm(r, r->mt, r->nt, r->ks);

		if (rk3588_emit_matmul(&mm, probe, TASK_WORDS))
			break;
	}
	if (r->nt < 16) {
		fprintf(stderr, "charsiu: rk356x: no task of %u rows by K %u fits the CBUF; "
			"staying on the CPU\n", r->mt, r->ks);
		return -1;
	}
	pf_open(r);
	if (charsiu_diag())
		fprintf(stderr, "charsiu: rk356x NPU pipeline: %s, %u rows x %u channels x K %u a "
			"task%s\n", r->i8 ? "int8" : "fp16", r->mt, r->nt, r->ks,
			r->wreuse ? ", weight reuse" : "");
	return 0;
}

static void pipe_close(struct npu356x *r)
{
	if (!r->pipe)
		return;
	if (r->calls)
		fprintf(stderr, "charsiu: rk356x NPU pipeline: %u x %u x %u a task, %.0f ms waiting, "
			"%.0f weights, %.0f inputs, %.0f outputs; %lu inputs reused, %.1f MB of "
			"weights fetched by %lu of %lu tasks, %.0f MB cached, %lu rows given back\n",
			r->mt, r->nt, r->ks, r->ms_dev, r->ms_pack, r->ms_in, r->ms_out,
			r->in_reused, r->fetched / 1e6, r->wtasks, r->tasks, r->cache_now / 1e6, r->bad_total);
	if (r->calls && r->top)
		fprintf(stderr, "charsiu: rk356x NPU pipeline: the %u largest inputs a slice on the CPU: "
			"%.0f ms gathering %lu weight columns\n", r->top, r->ms_top, r->ucols);
	for (unsigned i = 0; i < r->npc; i++) {
		bo_drop(r, &r->pc[i].bo);
		free(r->pc[i].ws);
	}
	free(r->pc);
	for (unsigned i = 0; i < PIPE_RING; i++) {
		struct pipe_slot *sl = &r->ring[i];

		bo_drop(r, &sl->wt);
		bo_drop(r, &sl->out);
		bo_drop(r, &sl->reg);
		free(sl->ws);
		free(sl->wc);
		free(sl->tasks);
	}
	pf_close(r);
	free(r->tx);
	free(r->ucol);
	free(r->umap);
	free(r->as);
	free(r->rowbad);
	free(r->badlist);
}

/* --- the kernels: each the scalar loop above, the same bits --- */

static void row_f2h(uint16_t *d, const float *x, unsigned n)
{
	unsigned i = 0;
#ifdef P356_NEON
	for (; i + 8 <= n; i += 8)
		vst1q_u16(d + i, vreinterpretq_u16_f16(
			vcombine_f16(vcvt_f16_f32(vld1q_f32(x + i)),
				     vcvt_f16_f32(vld1q_f32(x + i + 4)))));
#endif
	for (; i < n; i++)
		d[i] = f2h(x[i]);
}

#ifdef P356_NEON
/* round to even, clamp to [-127, 127]: every narrowing saturates */
static inline int8x16_t codes16(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d)
{
	int16x8_t lo = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(a)), vcvtnq_s32_f32(b));
	int16x8_t hi = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(c)), vcvtnq_s32_f32(d));

	return vmaxq_s8(vqmovn_high_s16(vqmovn_s16(lo), hi), vdupq_n_s8(-127));
}

/*
 * The 32 codes of a gguf block: Q8_0 (34 bytes) has them as they are, Q4_0
 * (18) as nibbles plus 8, the first 16 in the low halves.
 */
#define Q8_BLK 34u
#define Q4_BLK 18u
static inline int8x16x2_t blk_codes(const uint8_t *b, unsigned bs)
{
	int8x16x2_t q;

	if (bs == Q8_BLK) {
		q.val[0] = vld1q_s8((const int8_t *)b + 2);
		q.val[1] = vld1q_s8((const int8_t *)b + 18);
	} else {
		uint8x16_t v = vld1q_u8(b + 2);

		q.val[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(15))), vdupq_n_s8(8));
		q.val[1] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), vdupq_n_s8(8));
	}
	return q;
}

/*
 * Q8_0 and Q4_0 straight from their blocks (fp16 scale, 32 codes) into the pack, without
 * the float row between: the same d * q that gguf_row_f32 rounds, then the
 * same conversion. The largest |d q| of a block is d times its largest |q|,
 * so int8's scale needs no product per weight. d32 is the step in bytes from
 * one 32-channel atom of a kernel to its next.
 */
static float q8_pack_i8(uint8_t *out, size_t d32, const uint8_t *blk, unsigned nb, unsigned bs)
{
	float amax = 0, sc, inv;

	for (unsigned b = 0; b < nb; b++) {
		int8x16x2_t q = blk_codes(blk + b * bs, bs);
		/* vabs of -128 is 128 read unsigned */
		unsigned mq = vmaxvq_u8(vmaxq_u8(vreinterpretq_u8_s8(vabsq_s8(q.val[0])),
						 vreinterpretq_u8_s8(vabsq_s8(q.val[1]))));
		uint16_t h;
		float v;

		memcpy(&h, blk + b * bs, 2);
		v = fabsf(h2f(h) * (float)mq);
		amax = v > amax ? v : amax;
	}
	sc = amax > 0 ? amax / 127.0f : 1.0f;
	inv = 1.0f / sc;
	for (unsigned b = 0; b < nb; b++) {
		int8x16x2_t q = blk_codes(blk + b * bs, bs);
		uint16_t h;
		float32x4_t d, vi = vdupq_n_f32(inv);

		memcpy(&h, blk + b * bs, 2);
		d = vdupq_n_f32(h2f(h));
		for (unsigned i = 0; i < 32; i += 16) {
			int8x16_t v = q.val[i / 16];
			int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_high_s8(v);
#define P356_F(e) vmulq_f32(vmulq_f32(d, vcvtq_f32_s32(e)), vi)
			vst1q_s8((int8_t *)out + b * d32 + i,
				 codes16(P356_F(vmovl_s16(vget_low_s16(lo))), P356_F(vmovl_high_s16(lo)),
					 P356_F(vmovl_s16(vget_low_s16(hi))), P356_F(vmovl_high_s16(hi))));
#undef P356_F
		}
	}
	return sc;
}

/* d16: the step in bytes from one 16-channel fp16 atom of a kernel to its next */
static void q8_pack_f16(uint8_t *out, size_t d16, const uint8_t *blk, unsigned nb, unsigned bs)
{
	for (unsigned b = 0; b < nb; b++) {
		int8x16x2_t q = blk_codes(blk + b * bs, bs);
		uint16_t h;
		float32x4_t d;

		memcpy(&h, blk + b * bs, 2);
		d = vdupq_n_f32(h2f(h));
		for (unsigned i = 0; i < 2; i++) {
			uint16_t *o = (uint16_t *)(out + (b * 2 + i) * d16);
			int8x16_t v = q.val[i];
			int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_high_s8(v);
#define P356_F(e) vmulq_f32(d, vcvtq_f32_s32(e))
			vst1q_u16(o, vreinterpretq_u16_f16(vcvt_high_f16_f32(
				vcvt_f16_f32(P356_F(vmovl_s16(vget_low_s16(lo)))),
				P356_F(vmovl_high_s16(lo)))));
			vst1q_u16(o + 8, vreinterpretq_u16_f16(vcvt_high_f16_f32(
				vcvt_f16_f32(P356_F(vmovl_s16(vget_low_s16(hi)))),
				P356_F(vmovl_high_s16(hi)))));
#undef P356_F
		}
	}
}
#endif

/* i8_quant without its 0x80: the signed code, as the device reads it */
static float row_quant(int8_t *q, const float *x, unsigned n)
{
	float amax = 0, sc, inv;
	unsigned i = 0;
#ifdef P356_NEON
	float32x4_t mx = vdupq_n_f32(0);

	/* maxnm drops a NaN, as the scalar comparison does */
	for (; i + 4 <= n; i += 4)
		mx = vmaxnmq_f32(mx, vabsq_f32(vld1q_f32(x + i)));
	amax = vmaxnmvq_f32(mx);
#endif
	for (; i < n; i++)
		amax = fabsf(x[i]) > amax ? fabsf(x[i]) : amax;
	sc = amax > 0 ? amax / 127.0f : 1.0f;
	inv = 1.0f / sc;
	i = 0;
#ifdef P356_NEON
	{
		const float32x4_t vi = vdupq_n_f32(inv);

		for (; i + 16 <= n; i += 16)
			vst1q_s8(q + i, codes16(vmulq_f32(vld1q_f32(x + i), vi),
						vmulq_f32(vld1q_f32(x + i + 4), vi),
						vmulq_f32(vld1q_f32(x + i + 8), vi),
						vmulq_f32(vld1q_f32(x + i + 12), vi)));
	}
#endif
	for (; i < n; i++) {
		long v = lrintf(x[i] * inv);

		q[i] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
	}
	return sc;
}

struct wpack_job {
	const struct npu356x *r;
	const struct gguf_tensor *w;
	unsigned n0, nch, k, kss, grp;
	uint8_t *dst;
	float *ws;               /* [slice][channel of the chunk] */
	int8_t *wc;              /* the split-off columns too, or NULL */
	int fail;
};

/*
 * The split-off columns of channel c of a chunk of nch, read back from the
 * int8 pack (rk3588_pack_weights' rk356x order: 16 kernels by 32 channels).
 */
static void row_cols(const struct npu356x *r, int8_t *wc, const uint8_t *pack,
		     unsigned k, unsigned nch, unsigned c)
{
	unsigned t = c / r->nt, o = c % r->nt, s0 = ~0u, kw = 0;
	const int8_t *d = NULL;

	for (unsigned u = 0; u < r->nu; u++) {
		unsigned s = r->ucol[u] / r->ks, i = r->ucol[u] % r->ks;

		if (s != s0) {
			s0 = s;
			kw = pipe_kw(r, k, s);
			d = (const int8_t *)pack + pipe_woff(r, k, nch, t, s) +
			    (size_t)(o / 16) * 16 * kw + (size_t)(o % 16) * 32;
		}
		wc[(size_t)u * nch + c] = d[(size_t)(i / 32) * 512 + i % 32];
	}
}

/* kernel groups g0 .. g0 + ng of the chunk */
static void wpack_rows(void *ctx, uint64_t g0, uint64_t ng)
{
	struct wpack_job *j = ctx;
	const struct npu356x *r = j->r;
	unsigned grp = j->grp, cg = r->i8 ? 32 : 16, es = r->i8 ? 1 : 2;
	float *row = malloc((size_t)j->k * sizeof(float));
	uint8_t *code = malloc((size_t)r->ks * es);

	if (!row || !code) {
		__atomic_store_n(&j->fail, 1, __ATOMIC_RELAXED);
		goto out;
	}
	for (unsigned c = (unsigned)g0 * grp; c < (unsigned)(g0 + ng) * grp && c < j->nch; c++) {
		unsigned t = c / r->nt, o = c % r->nt;

#ifdef P356_NEON
		if ((j->w->type == GGML_Q8_0 || j->w->type == GGML_Q4_0) &&
		    r->ks % 32 == 0 && j->k % 32 == 0) {
			const unsigned bs = j->w->type == GGML_Q8_0 ? Q8_BLK : Q4_BLK;
			const uint8_t *blk = (const uint8_t *)j->w->data +
					     ((size_t)j->n0 + c) * (j->k / 32) * bs;

			for (unsigned s = 0; s < j->kss; s++) {
				unsigned kw = pipe_kw(r, j->k, s);
				const uint8_t *b = blk + (size_t)s * (r->ks / 32) * bs;
				uint8_t *d = j->dst + pipe_woff(r, j->k, j->nch, t, s) +
					     (size_t)(o / grp) * grp * kw * es +
					     (size_t)(o % grp) * cg * es;

				if (r->i8)
					j->ws[(size_t)s * j->nch + c] =
						q8_pack_i8(d, (size_t)grp * cg, b, kw / 32, bs);
				else
					q8_pack_f16(d, (size_t)grp * cg * es, b, kw / 32, bs);
			}
			if (j->wc)              /* while the row is in the cache */
				row_cols(r, j->wc, j->dst, j->k, j->nch, c);
			continue;
		}
#endif
		gguf_row_f32(j->w, (uint64_t)j->n0 + c, row);
		for (unsigned s = 0; s < j->kss; s++) {
			unsigned kw = pipe_kw(r, j->k, s);
			uint8_t *d = j->dst + pipe_woff(r, j->k, j->nch, t, s) +
				     (size_t)(o / grp) * grp * kw * es +
				     (size_t)(o % grp) * cg * es;

			if (r->i8)
				j->ws[(size_t)s * j->nch + c] =
					row_quant((int8_t *)code, row + (size_t)s * r->ks, kw);
			else
				row_f2h((uint16_t *)code, row + (size_t)s * r->ks, kw);
			for (unsigned b = 0; b < kw / cg; b++)
				memcpy(d + (size_t)b * grp * cg * es, code + (size_t)b * cg * es, cg * es);
		}
		if (j->wc)
			row_cols(r, j->wc, j->dst, j->k, j->nch, c);
	}
out:
	free(row);
	free(code);
}

/* the same alone, for a chunk whose pack was cached: channels c0 .. c0 + nc */
struct wcol_job {
	const struct npu356x *r;
	const uint8_t *pack;     /* the job reads it too, nobody writes it */
	unsigned k, nch;
	int8_t *wc;
};

static void wcol_rows(void *ctx, uint64_t c0, uint64_t nc)
{
	struct wcol_job *j = ctx;

	for (uint64_t c = c0; c < c0 + nc; c++)
		row_cols(j->r, j->wc, j->pack, j->k, j->nch, (unsigned)c);
}

struct ipack_job {
	const struct npu356x *r;
	const float *X;
	unsigned m, k, kss;
	size_t in_tile;
	uint8_t *dst;
	float *as;
	int fail;
};

/* the n largest |x| of a slice, out of x (zeroed there) and into t */
static void row_top(float *x, unsigned kw, unsigned c0, unsigned n, struct topx *t)
{
	/* the largest of each 32: after the first pass only one block changes */
	float bm[1024 / 32];
	unsigned nb = kw / 32;

	for (unsigned e = 0; e <= n; e++) {
		float amax = 0;
		unsigned at = 0, i;

		for (unsigned b = e ? t[e - 1].c / 32 : 0; b < (e ? t[e - 1].c / 32 + 1 : nb); b++) {
			const float *v = x + (size_t)b * 32;
			float m = 0;
#ifdef P356_NEON
			float32x4_t mx = vdupq_n_f32(0);

			for (i = 0; i < 32; i += 4)
				mx = vmaxnmq_f32(mx, vabsq_f32(vld1q_f32(v + i)));
			m = vmaxnmvq_f32(mx);
#else
			for (i = 0; i < 32; i++)
				m = fabsf(v[i]) > m ? fabsf(v[i]) : m;
#endif
			bm[b] = m;
		}
		if (e == n)
			break;
		for (unsigned b = 0; b < nb; b++)
			if (bm[b] > amax) {
				amax = bm[b];
				at = b * 32;
			}
		t[e] = (struct topx){ 0, 0 };
		if (!(amax > 0) || isinf(amax))
			continue;
		for (i = at; fabsf(x[i]) != amax; i++)
			;
		t[e] = (struct topx){ x[i], i };
		x[i] = 0;
	}
	for (unsigned e = 0; e < n; e++)
		t[e].c += c0;
}

/* row blocks b0 .. b0 + nb; a tile's last block writes its padding pixels */
static void ipack_rows(void *ctx, uint64_t b0, uint64_t nb)
{
	struct ipack_job *j = ctx;
	const struct npu356x *r = j->r;
	unsigned es = r->i8 ? 1 : 2, c2 = 8 / es;       /* 8-byte atoms */
	uint8_t *code = malloc((size_t)ROWBLK * r->ks * (es + sizeof(float)));
	float *tmp = code ? (float *)(code + (size_t)ROWBLK * r->ks * es) : NULL;

	if (!code) {
		__atomic_store_n(&j->fail, 1, __ATOMIC_RELAXED);
		return;
	}
	for (unsigned b = (unsigned)b0; b < (unsigned)(b0 + nb); b++) {
		unsigned r0 = b * ROWBLK, i = r0 / r->mt, y0 = r0 % r->mt;
		unsigned mt = j->m - i * r->mt < r->mt ? j->m - i * r->mt : r->mt;
		unsigned nr = mt - y0 < ROWBLK ? mt - y0 : ROWBLK;
		unsigned spx = (mt + 3) & ~3u, np = spx - y0 < ROWBLK ? spx - y0 : ROWBLK;

		for (unsigned s = 0; s < j->kss; s++) {
			unsigned kw = pipe_kw(r, j->k, s);
			uint8_t *d = j->dst + ((size_t)i * j->kss + s) * j->in_tile;

			memset(code, 0, (size_t)ROWBLK * kw * es);
			for (unsigned y = 0; y < nr; y++) {
				const float *x = j->X + (size_t)(r0 + y) * j->k + (size_t)s * r->ks;
				uint8_t *q = code + (size_t)y * kw * es;

				if (r->i8 && r->top) {
					memcpy(tmp, x, kw * sizeof(float));
					row_top(tmp, kw, s * r->ks, r->top,
						r->tx + ((size_t)(r0 + y) * j->kss + s) * r->top);
					x = tmp;
				}
				if (r->i8)
					j->as[(size_t)(r0 + y) * j->kss + s] =
						row_quant((int8_t *)q, x, kw);
				else
					row_f2h((uint16_t *)q, x, kw);
			}
			for (unsigned u = 0; u < kw / c2; u++)
				for (unsigned y = 0; y < np; y++)
					memcpy(d + ((size_t)u * spx + y0 + y) * 8,
					       code + ((size_t)y * kw + u * c2) * es, 8);
		}
	}
	free(code);
}

struct osum_job {
	const struct npu356x *r;
	const struct pipe_slot *sl;
	unsigned m, n, k, kss;
	size_t out_tile;
	float *Y;
};

/* slices summed in fp32, slice order, from zero, as the loops above */
static void osum_rows(void *ctx, uint64_t b0, uint64_t nb)
{
	struct osum_job *j = ctx;
	const struct npu356x *r = j->r;
	const struct pipe_slot *sl = j->sl;
	unsigned nch = sl->n1 - sl->n0, nts = (nch + r->nt - 1) / r->nt;
	unsigned mts = (j->m + r->mt - 1) / r->mt;

	for (unsigned b = (unsigned)b0; b < (unsigned)(b0 + nb); b++) {
		unsigned r0 = b * ROWBLK, i = r0 / r->mt, y0 = r0 % r->mt;
		unsigned mt = j->m - i * r->mt < r->mt ? j->m - i * r->mt : r->mt;
		unsigned nr = mt - y0 < ROWBLK ? mt - y0 : ROWBLK;
		unsigned spx = (mt + 3) & ~3u;
		unsigned bad[ROWBLK] = { 0 };

		for (unsigned t = 0; t < nts; t++) {
			unsigned nt = nch - t * r->nt < r->nt ? nch - t * r->nt : r->nt;

			for (unsigned s = 0; s < j->kss; s++) {
				const uint16_t *raw = (const uint16_t *)((const uint8_t *)sl->out.map +
					(((size_t)t * j->kss + s) * mts + i) * j->out_tile);
				float p2 = r->i8 ? ldexpf(1.0f, (int)i8_shift(r, pipe_kw(r, j->k, s))) : 1;

				for (unsigned u = 0; u < nt / 4; u++) {
					const float *ws = r->i8 ? sl->use_ws + (size_t)s * nch +
							  t * r->nt + u * 4 : NULL;

					for (unsigned y = 0; y < nr; y++) {
						const uint16_t *h = raw + ((size_t)u * spx + y0 + y) * 4;
						float *o = j->Y + (size_t)(r0 + y) * j->n + sl->n0 +
							   t * r->nt + u * 4;
						float a = r->i8 ? r->as[(size_t)(r0 + y) * j->kss + s] * p2 : 1;
#ifdef P356_NEON
						uint16x4_t hv = vld1_u16(h);
						uint16x4_t ex = vdup_n_u16(0x7c00);
						float32x4_t v = vcvt_f32_f16(vreinterpret_f16_u16(hv));
						float32x4_t acc = s ? vld1q_f32(o) : vdupq_n_f32(0);

						bad[y] |= vmaxv_u16(vceq_u16(vand_u16(hv, ex), ex));
						if (r->i8)
							v = vmulq_f32(vmulq_n_f32(v, a), vld1q_f32(ws));
						vst1q_f32(o, vaddq_f32(acc, v));
#else
						for (unsigned c = 0; c < 4; c++) {
							float v = h2f(h[c]);

							bad[y] |= (h[c] & 0x7c00) == 0x7c00;
							if (r->i8)
								v = v * a * ws[c];
							o[c] = (s ? o[c] : 0.0f) + v;
						}
#endif
					}
				}
			}
		}
		for (unsigned y = 0; r->nu && y < nr; y++) {
			const struct topx *t = r->tx + (size_t)(r0 + y) * j->kss * r->top;
			float *o = j->Y + (size_t)(r0 + y) * j->n + sl->n0;


			for (unsigned s = 0; s < j->kss; s++, t += r->top) {
				const float *ws = sl->use_ws + (size_t)s * nch;
				const int8_t *wc[8];
				float tx[8];
				unsigned ne = 0, c = 0;

				for (unsigned e = 0; e < r->top; e++)
					if (t[e].x != 0) {
						wc[ne] = sl->wc + (size_t)t[e].c * nch;
						tx[ne++] = t[e].x;
					}
				if (!ne)
					continue;
#ifdef P356_NEON
				for (; c + 8 <= nch; c += 8) {
					float32x4_t a = vdupq_n_f32(0), b = a;

					for (unsigned i = 0; i < ne; i++) {
						int16x8_t v = vmovl_s8(vld1_s8(wc[i] + c));

						a = vaddq_f32(a, vmulq_n_f32(vcvtq_f32_s32(
							vmovl_s16(vget_low_s16(v))), tx[i]));
						b = vaddq_f32(b, vmulq_n_f32(vcvtq_f32_s32(
							vmovl_high_s16(v)), tx[i]));
					}
					vst1q_f32(o + c, vaddq_f32(vld1q_f32(o + c),
								   vmulq_f32(a, vld1q_f32(ws + c))));
					vst1q_f32(o + c + 4, vaddq_f32(vld1q_f32(o + c + 4),
								   vmulq_f32(b, vld1q_f32(ws + c + 4))));
				}
#endif
				for (; c < nch; c++) {
					float a = 0;

					for (unsigned i = 0; i < ne; i++)
						a = a + (float)wc[i][c] * tx[i];
					o[c] = o[c] + a * ws[c];
				}
			}
		}
		for (unsigned y = 0; y < nr; y++)       /* a row is one worker's */
			if (bad[y])
				r->rowbad[r0 + y] = 1;
	}
}

/* the CPU is about to fill bo, which no job writes and none still reads */
static int pipe_fill(struct npu356x *r, struct charsiu_bo *bo)
{
	return r->lean ? 0 : charsiu_bo_prep(r->dev, bo, WAIT_NS);
}

/*
 * THE PACK FILE. Packing Qwen3-0.6B's int8 weights takes 1.1 s of a 127-token
 * prompt's 2.8, in every process. With --cache or CHARSIU_WCACHE=1 the packs
 * are written once, when the state is closed and the answer is out, to the
 * file the runner names in CHARSIU_NPU_CACHE; later runs copy them from it.
 *
 * ONLY WHAT IS IN THE PAGE CACHE IS USED. A TaishanPi 1M reads its eMMC at
 * 182 MB/s, so 440 MB would take 2.4 s, twice the packing it replaces. A chunk
 * with a page missing is packed from the gguf, which decode needs in memory
 * anyway. So the first run after a boot packs, and its close reads the file
 * in for the next one.
 *
 * NOT FOR A MODEL TOO BIG TO SIT BESIDE ITS FILE: when the packs and the
 * weights they come from are over half of the memory, neither is written nor
 * read, because they would push each other out.
 *
 * The header names the model (the runner's stamp), the format and the tile; an
 * entry its tensor, type and channels. Anything else than an equal header, or
 * a file shorter than it says, is a file to write again. It is written under a
 * temporary name and renamed, never in place: another process may map it.
 */
static const char *pf_stamp(void)
{
	const char *e = getenv("CHARSIU_NPU_CACHE_STAMP");

	return e && *e ? e : "unstamped";
}

static struct pf_head pf_want(const struct npu356x *r)
{
	struct pf_head h = { PF_MAGIC, PF_FORMAT, r->ks, r->nt, (uint32_t)(r->chunk >> 10), 0, 0, "" };

	snprintf(h.stamp, sizeof(h.stamp), "%s", pf_stamp());
	return h;
}

static void pf_open(struct npu356x *r)
{
	const char *p = getenv("CHARSIU_NPU_CACHE");
	struct pf_head h, want = pf_want(r);
	struct stat sb;
	void *m;
	int fd;

	if (!r->i8 || r->cache || !p || !*p)
		return;
	r->pf_path = p;
	fd = open(p, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return;
	if (fstat(fd, &sb) || (size_t)sb.st_size < sizeof(h) ||
	    pread(fd, &h, sizeof(h), 0) != (ssize_t)sizeof(h))
		goto out;
	want.count = h.count;
	want.size = h.size;
	if (memcmp(&h, &want, sizeof(h)) || h.size != (uint64_t)sb.st_size ||
	    h.count > (h.size - sizeof(h)) / sizeof(struct pf_ent))
		goto out;
	m = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
	if (m != MAP_FAILED) {
		r->pf = m;
		r->pf_size = (size_t)sb.st_size;
	}
out:
	close(fd);
}

/* every page of [off, off + len) in memory? */
static int pf_resident(const struct npu356x *r, uint64_t off, size_t len)
{
	size_t pg = (size_t)sysconf(_SC_PAGESIZE);
	size_t a = off / pg * pg, n = (off + len - a + pg - 1) / pg;
	unsigned char v[256];

	while (n) {
		size_t c = n < sizeof(v) ? n : sizeof(v);

		if (mincore((void *)(uintptr_t)(r->pf + a), c * pg, v))
			return 0;
		for (size_t i = 0; i < c; i++)
			if (!(v[i] & 1))
				return 0;
		a += c * pg;
		n -= c;
	}
	return 1;
}

static const struct pf_ent *pf_find(struct npu356x *r, const struct gguf_tensor *w,
				    unsigned n0, unsigned nch, size_t need, size_t nws)
{
	const struct pf_head *h = (const void *)r->pf;
	const struct pf_ent *e = (const void *)(r->pf + sizeof(*h));

	if (!r->pf)
		return NULL;
	for (unsigned i = 0; i < h->count; i++) {
		const struct pf_ent *x = &e[(r->pf_next + i) % h->count];

		if (x->n0 != n0 || x->nch != nch || x->k != w->ne[0] || x->type != w->type ||
		    strncmp(x->name, w->name, sizeof(x->name)))
			continue;
		if (x->bytes != need || x->off % 16 || x->ws % 16 ||
		    x->off > r->pf_size || need > r->pf_size - x->off ||
		    x->ws > r->pf_size || nws * sizeof(float) > r->pf_size - x->ws)
			return NULL;
		r->pf_next = (unsigned)(x - e) + 1;
		if (!pf_resident(r, x->ws, nws * sizeof(float)) || !pf_resident(r, x->off, need)) {
			r->pf_cold++;
			return NULL;
		}
		return x;
	}
	return NULL;
}

struct pf_copy {
	uint8_t *dst;
	const uint8_t *src;
	size_t n;
};
#define PF_PIECE 65536u

static void pf_copy_rows(void *ctx, uint64_t p0, uint64_t np)
{
	struct pf_copy *j = ctx;
	size_t a = p0 * PF_PIECE, b = (p0 + np) * PF_PIECE;

	memcpy(j->dst + a, j->src + a, (b < j->n ? b : j->n) - a);
}

/* remember a chunk packed from the gguf, for pf_write */
static void pf_note(struct npu356x *r, const struct gguf_tensor *w, unsigned n0, unsigned nch)
{
	if (!r->pf_path || r->pf)
		return;
	for (unsigned i = 0; i < r->nseen; i++)
		if (r->seen[i].w == w && r->seen[i].n0 == n0)
			return;
	if (r->nseen == r->seencap) {
		unsigned cap = r->seencap ? r->seencap * 2 : 512;
		struct pf_seen *g = realloc(r->seen, cap * sizeof(*g));

		if (!g)
			return;          /* a file with fewer chunks */
		r->seen = g;
		r->seencap = cap;
	}
	r->seen[r->nseen++] = (struct pf_seen){ w, n0, nch };
}

static int pf_put(int fd, const void *p, size_t n)
{
	while (n) {
		ssize_t w = write(fd, p, n);

		if (w <= 0)
			return -1;
		p = (const char *)p + w;
		n -= (size_t)w;
	}
	return 0;
}

static void pf_write(struct npu356x *r)
{
	struct pf_head h = pf_want(r);
	struct pf_ent *e = calloc(r->nseen, sizeof(*e));
	uint64_t at = (sizeof(h) + r->nseen * sizeof(*e) + PF_PAGE - 1) / PF_PAGE * PF_PAGE, in = 0;
	uint64_t mem = (uint64_t)sysconf(_SC_PHYS_PAGES) * (uint64_t)sysconf(_SC_PAGESIZE);
	uint8_t *buf = NULL;
	size_t cap = 0;
	char tmp[600];
	double t0 = now_ms();
	int fd = -1, ok = 0;

	if (!e)
		return;
	h.count = r->nseen;
	for (unsigned i = 0; i < r->nseen; i++) {
		const struct pf_seen *v = &r->seen[i];
		unsigned k = (unsigned)v->w->ne[0], kss = (k + r->ks - 1) / r->ks;
		size_t ws = ((size_t)v->nch * kss * sizeof(float) + PF_PAGE - 1) / PF_PAGE * PF_PAGE;
		size_t need = pipe_wtotal(r, k, v->nch);
		size_t whole = ws + (need + PF_PAGE - 1) / PF_PAGE * PF_PAGE;

		snprintf(e[i].name, sizeof(e[i].name), "%s", v->w->name);
		e[i].type = v->w->type;
		e[i].k = k;
		e[i].n0 = v->n0;
		e[i].nch = v->nch;
		e[i].ws = at;
		e[i].off = at + ws;
		e[i].bytes = need;
		at += whole;
		cap = whole > cap ? whole : cap;
		in += v->w->nbytes / v->w->ne[1] * v->nch;
	}
	h.size = at;
	if (at + in > mem / 2)
		goto out;
	snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", r->pf_path, (long)getpid());
	fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	buf = malloc(cap > PF_PAGE ? cap : PF_PAGE);
	if (fd < 0 || !buf || pf_put(fd, &h, sizeof(h)) || pf_put(fd, e, r->nseen * sizeof(*e)))
		goto out;
	memset(buf, 0, PF_PAGE);
	if (pf_put(fd, buf, (PF_PAGE - (sizeof(h) + r->nseen * sizeof(*e)) % PF_PAGE) % PF_PAGE))
		goto out;
	r->nu = 0;
	for (unsigned i = 0; i < r->nseen; i++) {
		const struct pf_seen *v = &r->seen[i];
		size_t ws = e[i].off - e[i].ws;
		struct wpack_job j = { .r = r, .w = v->w, .n0 = v->n0, .nch = v->nch, .k = e[i].k,
				       .kss = (e[i].k + r->ks - 1) / r->ks, .grp = 16,
				       .dst = buf + ws, .ws = (float *)buf };

		memset(buf, 0, cap);
		charsiu_parallel_for(wpack_rows, &j, (v->nch + 15) / 16);
		if (j.fail || pf_put(fd, buf, ws + (e[i].bytes + PF_PAGE - 1) / PF_PAGE * PF_PAGE))
			goto out;
	}
	ok = 1;
out:
	if (fd >= 0) {
		if (close(fd))
			ok = 0;
		if (!ok || rename(tmp, r->pf_path))
			remove(tmp);
		else if (charsiu_diag())
			fprintf(stderr, "charsiu: rk356x NPU: wrote %.0f MB of packed weights to %s "
				"in %.0f ms\n", (double)at / 1e6, r->pf_path, now_ms() - t0);
	}
	free(buf);
	free(e);
}

static void pf_close(struct npu356x *r)
{
	if (r->pf) {
		if (r->calls)
			fprintf(stderr, "charsiu: rk356x NPU pipeline: %lu chunks from the pack file, "
				"%lu not in memory\n", r->pf_hits, r->pf_cold);
		/* read what was missing, for the next run; the kernel does it after us */
		if (r->pf_cold)
			posix_madvise((void *)(uintptr_t)r->pf, r->pf_size, POSIX_MADV_WILLNEED);
		munmap((void *)(uintptr_t)r->pf, r->pf_size);
	} else if (r->pf_path && r->nseen && !r->dead) {
		pf_write(r);
	}
	free(r->seen);
}

/* the weights of chunk [n0, n0 + nch), cached or packed into the slot */
static struct charsiu_bo *pipe_weights(struct npu356x *r, struct pipe_slot *sl,
				       const struct gguf_tensor *w, unsigned n0, unsigned nch)
{
	unsigned k = (unsigned)w->ne[0], kss = (k + r->ks - 1) / r->ks;
	size_t need = pipe_wtotal(r, k, nch), nws = r->i8 ? (size_t)nch * kss : 0;
	struct wpack_job j = { .r = r, .w = w, .n0 = n0, .nch = nch, .k = k, .kss = kss,
			       .grp = r->i8 ? 16 : 8 };
	struct charsiu_bo *bo = &sl->wt;
	const struct pf_ent *pe;
	int keep = 0;

	if (r->cache) {
		for (unsigned i = 0; i < r->npc; i++)
			if (r->pc[i].w == w && r->pc[i].n0 == n0) {
				sl->use_ws = r->pc[i].ws;
				return &r->pc[i].bo;
			}
		if (r->cache_max && r->cache_now + need > r->cache_max)
			r->cache_full = 1;
		if (!r->cache_full && r->npc == r->pccap) {
			unsigned cap = r->pccap ? r->pccap * 2 : 256;
			struct pipe_cent *g = realloc(r->pc, cap * sizeof(*g));

			if (g) {
				r->pc = g;
				r->pccap = cap;
			} else {
				r->cache_full = 1;
			}
		}
		if (!r->cache_full) {
			struct pipe_cent *ce = &r->pc[r->npc];

			memset(ce, 0, sizeof(*ce));
			if (nws)
				ce->ws = malloc(nws * sizeof(float));
			if ((nws && !ce->ws) || charsiu_bo_alloc(r->dev, need + 4096, &ce->bo)) {
				/* no room is not a failure: the rest is packed a call */
				free(ce->ws);
				r->cache_full = 1;
			} else {
				ce->w = w;
				ce->n0 = n0;
				bo = &ce->bo;
				j.ws = ce->ws;
				keep = 1;
			}
		}
	}
	if (!keep) {
		if (grow(r, bo, need))
			return NULL;
		if (sl->wscap < nws) {
			free(sl->ws);
			sl->ws = malloc(nws * sizeof(float));
			sl->wscap = sl->ws ? nws : 0;
			if (!sl->ws)
				return NULL;
		}
		j.ws = sl->ws;
	}
	if (pipe_fill(r, bo))
		goto fail;
	j.dst = bo->map;
	if (r->nu) {
		j.wc = sl->wc;
		sl->wc_done = 1;
	}
	pe = pf_find(r, w, n0, nch, need, nws);
	if (pe) {
		struct pf_copy c = { bo->map, r->pf + pe->off, need };

		charsiu_parallel_for(pf_copy_rows, &c, (need + PF_PIECE - 1) / PF_PIECE);
		memcpy(j.ws, r->pf + pe->ws, nws * sizeof(float));
		sl->wc_done = 0;         /* the columns are read from the pack */
		r->pf_hits++;
	} else {
		charsiu_parallel_for(wpack_rows, &j, (nch + j.grp - 1) / j.grp);
		pf_note(r, w, n0, nch);
	}
	charsiu_bo_fini(r->dev, bo);
	if (j.fail)
		goto fail;
	if (keep) {
		r->npc++;        /* only a whole pack is ever found again */
		r->cache_now += need;
	}
	sl->use_ws = j.ws;
	return bo;
fail:
	if (keep) {
		bo_drop(r, bo);
		free(j.ws);
	}
	return NULL;
}

/* wait for a slot's job and sum its output */
static int pipe_finish(struct npu356x *r, struct pipe_slot *sl, const struct gguf_tensor *w,
		       unsigned m, float *Y, size_t out_tile)
{
	unsigned k = (unsigned)w->ne[0];
	struct osum_job j = { .r = r, .sl = sl, .m = m, .n = (unsigned)w->ne[1], .k = k,
			      .kss = (k + r->ks - 1) / r->ks, .out_tile = out_tile, .Y = Y };
	double t0 = now_ms();

	sl->busy = 0;
	if (charsiu_bo_prep(r->dev, &sl->out, WAIT_NS)) {
		fprintf(stderr, "charsiu: rk356x NPU prompt job timed out; the NPU is off for this run\n");
		return -1;
	}
	r->ms_dev += now_ms() - t0;
	t0 = now_ms();
	charsiu_parallel_for(osum_rows, &j, (m + ROWBLK - 1) / ROWBLK);
	if (!r->lean)            /* nothing here writes it */
		charsiu_bo_fini(r->dev, &sl->out);
	r->ms_out += now_ms() - t0;
	return 0;
}

/* number the distinct columns the rows split off, and point the rows at them */
static int top_columns(struct npu356x *r, size_t n, unsigned k)
{
	if (r->ucap < k) {
		free(r->ucol);
		free(r->umap);
		r->ucol = malloc(k * sizeof(*r->ucol));
		r->umap = malloc(k * sizeof(*r->umap));
		r->ucap = r->ucol && r->umap ? k : 0;
		if (!r->ucap)
			return -1;
	}
	for (unsigned c = 0; c < k; c++)
		r->umap[c] = -1;
	r->nu = 0;
	for (size_t i = 0; i < n; i++) {
		unsigned c = r->tx[i].c;

		if (r->tx[i].x == 0)
			continue;
		if (r->umap[c] < 0) {
			r->umap[c] = (int)r->nu;
			r->ucol[r->nu++] = c;
		}
		r->tx[i].c = (unsigned)r->umap[c];
	}
	return 0;
}

static int pipe_matmul(struct npu356x *r, const struct gguf_tensor *w,
		       const float *X, unsigned m, float *Y, int same)
{
	unsigned k = (unsigned)w->ne[0], n = (unsigned)w->ne[1];
	unsigned kss = (k + r->ks - 1) / r->ks, mts = (m + r->mt - 1) / r->mt;
	struct rk3588_mm full = pipe_mm(r, r->mt, r->nt, r->ks);
	size_t in_tile = ((r->i8 ? rk3588_input_bytes(&full) : rk3588_f16_input_bytes(&full)) + 255) &
			 ~(size_t)255;
	size_t out_tile = ((r->i8 ? rk3588_output_bytes(&full) : rk3588_f16_output_bytes(&full)) + 255) &
			  ~(size_t)255;
	size_t tile_bytes = pipe_wtotal(r, k, r->nt);
	unsigned per, nchunk;
	double t0;

	if (r->rowbadcap < m) {
		free(r->rowbad);
		free(r->badlist);
		r->rowbad = malloc(m);
		r->badlist = malloc(m * sizeof(*r->badlist));
		r->rowbadcap = r->rowbad && r->badlist ? m : 0;
		if (!r->rowbadcap)
			goto off;
	}
	memset(r->rowbad, 0, m);

	/* channel tiles a chunk */
	per = (unsigned)(r->chunk / tile_bytes);
	per = per ? per : 1;
	nchunk = (n + per * r->nt - 1) / (per * r->nt);

	t0 = now_ms();
	if (same && r->in_x == X && r->in_m == m && r->in_k == k) {
		r->in_reused++;
	} else {
		struct ipack_job j = { .r = r, .X = X, .m = m, .k = k, .kss = kss, .in_tile = in_tile };

		r->in_x = NULL;
		if (grow(r, &r->in, in_tile * mts * kss))
			goto off;
		if (r->i8 && r->ascap < (size_t)m * kss) {
			free(r->as);
			r->as = malloc((size_t)m * kss * sizeof(float));
			r->ascap = r->as ? (size_t)m * kss : 0;
			if (!r->as)
				goto off;
		}
		if (r->top && r->txcap < (size_t)m * kss * r->top) {
			free(r->tx);
			r->tx = malloc((size_t)m * kss * r->top * sizeof(*r->tx));
			r->txcap = r->tx ? (size_t)m * kss * r->top : 0;
			if (!r->tx)
				goto off;
		}
		if (pipe_fill(r, &r->in))
			goto off;
		j.dst = r->in.map;
		j.as = r->as;
		charsiu_parallel_for(ipack_rows, &j, (m + ROWBLK - 1) / ROWBLK);
		charsiu_bo_fini(r->dev, &r->in);
		if (j.fail || (r->top && top_columns(r, (size_t)m * kss * r->top, k)))
			goto off;
		r->in_x = X;
		r->in_m = m;
		r->in_k = k;
	}
	if (!r->i8 && !r->bias.handle) {
		if (grow(r, &r->bias, (size_t)r->nt * 4) || charsiu_bo_prep(r->dev, &r->bias, WAIT_NS))
			goto off;
		memset(r->bias.map, 0, r->bias.size);
		charsiu_bo_fini(r->dev, &r->bias);
	}
	r->ms_in += now_ms() - t0;

	for (unsigned c = 0; c < nchunk; c++) {
		struct pipe_slot *sl = &r->ring[c % PIPE_RING];
		unsigned n0 = c * per * r->nt, nch = n - n0 < per * r->nt ? n - n0 : per * r->nt;
		unsigned nts = (nch + r->nt - 1) / r->nt, ntask = nts * kss * mts, at = 0;
		struct charsiu_bo *wbo;
		uint32_t ins[4], outs[1];
		struct charsiu_joblist jobs[8], *jl = jobs;
		unsigned njobs = (ntask + JOB_TASKS - 1) / JOB_TASKS;

		if (sl->busy && pipe_finish(r, sl, w, m, Y, out_tile))
			goto off;
		t0 = now_ms();
		sl->wc_done = 0;
		if (r->nu && sl->wccap < (size_t)r->nu * nch) {
			free(sl->wc);
			sl->wc = malloc((size_t)r->nu * nch);
			sl->wccap = sl->wc ? (size_t)r->nu * nch : 0;
			if (!sl->wc)
				goto off;
		}
		wbo = pipe_weights(r, sl, w, n0, nch);
		if (!wbo || grow(r, &sl->out, out_tile * ntask) ||
		    grow(r, &sl->reg, (size_t)ntask * TASK_WORDS * 8))
			goto off;
		if (sl->taskcap < ntask) {
			free(sl->tasks);
			sl->tasks = malloc(ntask * sizeof(*sl->tasks));
			sl->taskcap = sl->tasks ? ntask : 0;
			if (!sl->tasks)
				goto off;
		}
		if (pipe_fill(r, &sl->reg))
			goto off;
		/* the row tiles of one weight tile back to back */
		for (unsigned t = 0; t < nts; t++) {
			unsigned nt = nch - t * r->nt < r->nt ? nch - t * r->nt : r->nt;

			for (unsigned s = 0; s < kss; s++) {
				unsigned kw = pipe_kw(r, k, s), con0 = 0;

				for (unsigned i = 0; i < mts; i++, at++) {
					unsigned mt = m - i * r->mt < r->mt ? m - i * r->mt : r->mt;
					struct rk3588_mm mm = pipe_mm(r, mt, nt, kw);
					uint64_t *words = (uint64_t *)sl->reg.map + (size_t)at * TASK_WORDS;
					int reuse = r->wreuse && i && at % JOB_TASKS;
					size_t nw;

					mm.input_addr = (uint32_t)(r->in.dma_address +
								   ((size_t)i * kss + s) * in_tile);
					mm.weight_addr = (uint32_t)(wbo->dma_address +
								    pipe_woff(r, k, nch, t, s));
					mm.output_addr = (uint32_t)(sl->out.dma_address + at * out_tile);
					mm.bias_addr = r->i8 ? 0 : (uint32_t)r->bias.dma_address;
					nw = rk3588_emit_matmul(&mm, words, TASK_WORDS);
					if (!nw) {
						charsiu_bo_fini(r->dev, &sl->reg);
						goto off;
					}
					/*
					 * One bank split for the row tiles of a
					 * weight tile, the first (tallest) one's, or
					 * a short last tile would move the weight
					 * banks under the weights it reuses.
					 */
					if (!i)
						con0 = con0_get(words, nw);
					if (r->wreuse)
						con0_set(words, nw, con0 | (reuse ? 1u << 13 : 0));
					if (!reuse) {
						r->fetched += pipe_wbytes(r, nt, kw);
						r->wtasks++;
					}
					sl->tasks[at].regcmd = (uint32_t)(sl->reg.dma_address +
									  (size_t)at * TASK_WORDS * 8);
					sl->tasks[at].regcmd_count = (uint32_t)nw;
				}
			}
		}
		charsiu_bo_fini(r->dev, &sl->reg);
		sl->n0 = n0;
		sl->n1 = n0 + nch;
		ins[0] = r->in.handle;
		ins[1] = wbo->handle;
		ins[2] = sl->reg.handle;
		ins[3] = r->bias.handle;
		outs[0] = sl->out.handle;
		if (njobs > 8 && !(jl = malloc(njobs * sizeof(*jl))))
			goto off;
		for (unsigned j = 0; j < njobs; j++)
			jl[j] = (struct charsiu_joblist){
				.tasks = sl->tasks + (size_t)j * JOB_TASKS,
				.task_count = ntask - j * JOB_TASKS < JOB_TASKS ? ntask - j * JOB_TASKS
										: JOB_TASKS,
				.in_handles = ins, .in_count = r->i8 ? 3 : 4,
				.out_handles = outs, .out_count = 1,
			};
		r->ms_pack += now_ms() - t0;
		if (charsiu_submit_jobs(r->dev, jl, njobs)) {
			if (jl != jobs)
				free(jl);
			goto off;
		}
		if (jl != jobs)
			free(jl);
		sl->busy = 1;
		if (r->nu && !sl->wc_done) {     /* cached: while the job runs */
			struct wcol_job j = { .r = r, .pack = wbo->map, .k = k, .nch = nch,
					      .wc = sl->wc };

			t0 = now_ms();
			charsiu_parallel_for(wcol_rows, &j, nch);
			r->ms_top += now_ms() - t0;
		}
		r->ucols += r->nu;
		r->tasks += ntask;
	}
	for (unsigned c = nchunk > PIPE_RING ? nchunk - PIPE_RING : 0; c < nchunk; c++)
		if (pipe_finish(r, &r->ring[c % PIPE_RING], w, m, Y, out_tile))
			goto off;
	for (unsigned y = 0; y < m; y++)
		if (r->rowbad[y])
			r->badlist[r->nbad++] = y;
	r->bad_total += r->nbad;
	/* the CPU computes these rows, or the call; the backend stays on */
	if (r->nbad)
		r->ovf++;
	if (r->nbad && (!r->badrows || r->nbad * 4 > m)) {
		r->nbad = 0;
		return -1;
	}
	r->calls++;
	r->rows += m;
	return 0;
off:
	for (unsigned i = 0; i < PIPE_RING; i++)
		r->ring[i].busy = 0;
	r->in_x = NULL;
	r->dead = 1;
	return -1;
}

static int matmul_any(struct npu356x *r, const struct gguf_tensor *w,
		      const float *X, unsigned m, float *Y, int same)
{
	if (!r)
		return -1;
	/* a new input, whether or not this call is taken: what `same` may
	 * reuse is only ever the call before it */
	if (!same)
		r->in_x = NULL;
	r->nbad = 0;
	if (r->dead || m < r->min_rows || w->n_dims < 2)
		return -1;
	if (w->type != GGML_Q8_0 && w->type != GGML_Q4_0 && w->type != GGML_F16)
		return -1;
	if (r->i8 && (w->ne[0] % 32 || w->ne[1] % 16))
		return -1;
	if (r->pipe)
		return w->ne[0] % 16 || w->ne[1] % 16 ? -1 : pipe_matmul(r, w, X, m, Y, same);
	return r->i8 ? i8_matmul(r, w, X, m, Y) : f16_matmul(r, w, X, m, Y);
}

int npu356x_matmul(struct npu356x *r, const struct gguf_tensor *w,
		   const float *X, unsigned m, float *Y)
{
	return matmul_any(r, w, X, m, Y, 0);
}

int npu356x_matmul_same(struct npu356x *r, const struct gguf_tensor *w,
			const float *X, unsigned m, float *Y)
{
	return r && r->kvup ? matmul_any(r, w, X, m, Y, 1) : -1;
}

unsigned npu356x_bad_rows(const struct npu356x *r, const unsigned **rows)
{
	*rows = r ? r->badlist : NULL;
	return r ? r->nbad : 0;
}

unsigned long npu356x_file_hits(const struct npu356x *r)
{
	return r ? r->pf_hits : 0;
}
