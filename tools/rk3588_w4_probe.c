// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * Does the RK3588 NPU compute int4 x int4 the way struct rk3588_mm.w4 says,
 * and what does a W4A8 matmul cost against the int8 one?
 *
 *   rk3588_w4_probe [--k K] [--n N] [--m M] [--cores C] [--kslice KS]
 *                   [--stream NT] [--reps R] [--slack S]
 *                   [--nib hh|ll|hl|lh] [--out 16|32] [--wdist q4|q3|max] [--reuse 0|1]
 *                   [--hh H]
 *
 *   M   tokens; each is an int8 activation row, split into two int4 rows
 *       (rk3588_w4_split), so a job has 2 M rows, padded to 4, on the
 *       width (h = 1, the backend's layout w)
 *   KS  the K slice, a multiple of 128 (default 1024); each slice is its
 *       own set of tasks and its own int16 output, summed on the host
 *   NT  stream tasks up to NT channels wide (default 4096; 0 is resident)
 *   --nib  the nibble orders the packers write, input then weights: hh
 *       (value 2i in the high nibble on both sides, the order read from the
 *       vendor-driver project), ll, hl or lh. hh and ll are the same
 *       question (a swap on both sides cancels in the dot product); hl and
 *       lh are the ones that tell the chip's input and weight orders apart
 *   --out  the DPU's output precision: 16 (that project's) or 32
 *   --wdist q3: weights uniform in [-4, 3], so every kernel's int16 bound
 *       holds at any K slice up to 1024 (sum |w| 8 <= 32767 needs a mean |w|
 *       of 4 or less, and q4's mean is about 4: r526 had every q4 case
 *       refused for two kernels in 4096); the shape question, not the
 *       weights', for jobs past 128 rows
 *   --wdist q4: weights uniform in [-8, 7], activations uniform in
 *       [-127, 127]; max: weights all 7 and activations all 127, so every
 *       hi and lo partial is 49 K, past int16 from K = 669 on: with --out 32
 *       an exact answer says the int4 accumulator is wider than 16 bits
 *   --reuse 1: DATA_REUSE on every tile after a slice's first (the
 *       backend's default for int8); 0, the default here, fetches the input
 *       for every task, so a first contact has one variable fewer
 *   --hh H: the 2 M rows as a cube H pixels high and 2 M / H wide (default
 *       1, the backend's width layout). Pixel (y, x) is row y * w + x, so the
 *       bytes are the same at every H; only the register program differs.
 *       M goes to 256 tokens (512 rows): r448 saw int8 jobs above 128 rows
 *       come out as garbage text in the width layout, and this asks the same
 *       of int4 at each height, a cell at a time against the CPU
 *
 * THE CHECK. The first run's output, every slice unpacked and recombined
 * (16 hi + lo + 8 sum w), must EQUAL the CPU's int32 sum of the int8
 * activations times the int4 weights in every cell, carry enough distinct
 * values, and the same output scored against the weights rotated by one row
 * must come out mostly wrong. A slice whose int16 partials cannot be
 * certified (rk3588_w4_bound_ok) is refused before the board sees it unless
 * --out 32. One line starting "w4probe", PASS or FAIL.
 *
 * WHAT IS TIMED. As rk3588_gemm_bench: everything packed once, then R times
 * the same jobs, submit + wait (the output's PREP_BO) on every core. "weights
 * GB/s" is the int4 bytes (N K / 2) over the median. rk3588_gemm_bench at the
 * same --k --n --m --kslice --stream --layout w is the int8 arm of the same
 * shape (at M rows, not 2 M).
 *
 * In a CHARSIU_RK3588_SIM build the NPU is src/npu3588_sim.c: the check runs
 * against the layouts the host side assumes, the times mean nothing.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu.h"
#include "charsiu_rk3588.h"
#include "charsiu_npu3588.h"

#define CORES_MAX   3
#define SLICES_MAX  64u
#define TASK_WORDS  128
#define TASK_BYTES  (TASK_WORDS * 8)
#define MARGIN      32768
#define WAIT_NS     2000000000LL
#define ALIGN_UP(v, a) (((v) + (a) - 1) / (a) * (a))

#ifdef CHARSIU_RK3588_SIM
struct simbo {
	uint32_t handle;
	uint64_t iova;
	size_t size;
	void *map;
};
#define SIMBO_MAX 8
#endif

struct core {
	struct charsiu_device *dev;
	struct charsiu_bo in, wt, out, reg;
	struct charsiu_task *tasks;
	unsigned ntask;
	uint32_t ins[2], outs[1];
	struct charsiu_joblist job;
	unsigned c0, cn;
	size_t out_slice;               /* one slice's output bytes */
#ifdef CHARSIU_RK3588_SIM
	struct simbo sb[SIMBO_MAX];
	unsigned nsb;
	uint64_t next_iova;
	const struct charsiu_joblist *pending;
#endif
};

#ifdef CHARSIU_RK3588_SIM
struct sim_job {
	struct core *c;
	const struct charsiu_joblist *job;
};

static int listed(const uint32_t *h, unsigned n, uint32_t want)
{
	for (unsigned i = 0; i < n; i++)
		if (h[i] == want)
			return 1;
	return 0;
}

static struct simbo *sim_find(struct core *c, uint64_t iova, size_t len)
{
	for (unsigned i = 0; i < c->nsb; i++)
		if (iova >= c->sb[i].iova && iova + len <= c->sb[i].iova + c->sb[i].size)
			return &c->sb[i];
	return NULL;
}

static void *sim_resolve(void *ctx, uint32_t iova, size_t len, int write)
{
	struct sim_job *sj = ctx;
	struct simbo *b = sim_find(sj->c, iova, len);

	if (!b)
		return NULL;
	if (write ? !listed(sj->job->out_handles, sj->job->out_count, b->handle)
		  : !listed(sj->job->in_handles, sj->job->in_count, b->handle) &&
		    !listed(sj->job->out_handles, sj->job->out_count, b->handle))
		return NULL;
	return (uint8_t *)b->map + (iova - b->iova);
}
#endif

static int dev_open(struct core *c)
{
#ifdef CHARSIU_RK3588_SIM
	c->next_iova = 0x00100000;
	return 0;
#else
	c->dev = charsiu_open_rk3588(NULL);
	return c->dev ? 0 : -1;
#endif
}

static int dev_alloc(struct core *c, size_t size, struct charsiu_bo *bo)
{
	memset(bo, 0, sizeof(*bo));
#ifdef CHARSIU_RK3588_SIM
	{
		size_t span = ALIGN_UP(size, 65536) + 65536;
		struct simbo *sb;

		if (c->nsb == SIMBO_MAX || c->next_iova + span > (1ull << 32))
			return -1;
		sb = &c->sb[c->nsb];
		sb->map = calloc(1, ALIGN_UP(size, 4096));
		if (!sb->map)
			return -1;
		sb->handle = c->nsb + 1;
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
#else
	if (charsiu_bo_alloc(c->dev, size, bo))
		return -1;
	return bo->dma_address + size > (1ull << 32) ? -1 : 0;
#endif
}

static int dev_prep(struct core *c, struct charsiu_bo *bo)
{
#ifdef CHARSIU_RK3588_SIM
	(void)c; (void)bo;
	return 0;
#else
	return charsiu_bo_prep(c->dev, bo, WAIT_NS);
#endif
}

static void dev_fini(struct core *c, struct charsiu_bo *bo)
{
#ifdef CHARSIU_RK3588_SIM
	(void)c; (void)bo;
#else
	charsiu_bo_fini(c->dev, bo);
#endif
}

static int dev_submit(struct core *c)
{
#ifdef CHARSIU_RK3588_SIM
	c->pending = &c->job;
	return 0;
#else
	return charsiu_submit_jobs(c->dev, &c->job, 1);
#endif
}

static int dev_wait(struct core *c, const char **why)
{
#ifdef CHARSIU_RK3588_SIM
	const struct charsiu_joblist *job = c->pending;
	struct sim_job sj = { c, job };

	c->pending = NULL;
	if (!job) {
		*why = "no job";
		return -1;
	}
	for (unsigned i = 0; i < job->task_count; i++) {
		const struct charsiu_task *t = &job->tasks[i];
		struct simbo *b = sim_find(c, t->regcmd, (size_t)t->regcmd_count * 8);

		if (!b) {
			*why = "a register stream outside every buffer";
			return -1;
		}
		if (rk3588_sim_task((const uint64_t *)((uint8_t *)b->map + (t->regcmd - b->iova)),
				    t->regcmd_count, sim_resolve, &sj, why))
			return -1;
	}
	return 0;
#else
	*why = "the wait for the output timed out";
	return charsiu_bo_prep(c->dev, &c->out, WAIT_NS);
#endif
}

static uint32_t xs = 0x9e3779b9u;

static unsigned rnd(unsigned mod)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return xs % mod;
}

static double now_us(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static int cmp_d(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

static int cmp_i(const void *a, const void *b)
{
	int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;

	return x < y ? -1 : x > y;
}

static void usage(void)
{
	fprintf(stderr, "usage: rk3588_w4_probe [--k K] [--n N] [--m M] [--cores 1-3] [--kslice KS]\n"
		"                       [--stream NT] [--reps R] [--slack S]\n"
		"                       [--nib hh|ll|hl|lh] [--out 16|32] [--wdist q4|q3|max] [--reuse 0|1]\n");
}

int main(int argc, char **argv)
{
	unsigned k = 1024, n = 1024, m = 1, ncores = 1, ks = 1024, snt = 4096, reps = 50;
	unsigned slack = 1, out32 = 0, niblo = 0, wmax = 0, reuse = 0, wq3 = 0;
	unsigned rows, mp, nsl, hh = 1;
	struct core cores[CORES_MAX];
	int8_t *A, *B, *S;
	int32_t *Y, *R, *T;
	int64_t *wsum;
	double *t_sw;
	char tl[64] = "";
	unsigned long tasks_all = 0;
	int rc = 1;
	static const char *const nibs[4] = { "hh", "lh", "hl", "ll" };

	for (int i = 1; i < argc; i++) {
		const char *v = i + 1 < argc ? argv[i + 1] : NULL;

		if (!strcmp(argv[i], "--version")) {
			printf("%s\n", CHARSIU_BUILD);
			return 0;
		}
		if (!v) {
			usage();
			return 2;
		}
		if (!strcmp(argv[i], "--k")) k = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--n")) n = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--m")) m = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--cores")) ncores = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--kslice")) ks = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--stream")) snt = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--reps")) reps = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--slack")) slack = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--reuse")) reuse = (unsigned)atoi(v) != 0;
		else if (!strcmp(argv[i], "--hh")) hh = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--nib") && strlen(v) == 2 &&
			 strchr("hl", v[0]) && strchr("hl", v[1]))
			niblo = (v[0] == 'l') | (v[1] == 'l') << 1;
		else if (!strcmp(argv[i], "--out") && (!strcmp(v, "16") || !strcmp(v, "32")))
			out32 = v[0] == '3';
		else if (!strcmp(argv[i], "--wdist") &&
			 (!strcmp(v, "q4") || !strcmp(v, "q3") || !strcmp(v, "max"))) {
			wmax = v[0] == 'm';
			wq3 = !strcmp(v, "q3");
		}
		else {
			usage();
			return 2;
		}
		i++;
	}
	if (!k || k % RK3588_W4_KALIGN || !n || n % RK3588_W4_NALIGN || !m || m > 256 ||
	    ncores < 1 || ncores > CORES_MAX || !ks || ks % RK3588_W4_KALIGN ||
	    snt % 64 || snt > RK3588_STREAM_NMAX || !reps) {
		fprintf(stderr, "K a multiple of 128, N of 64, M 1..256 (2 M rows a job), "
			"KS a multiple of 128, NT of 64 up to %u\n", RK3588_STREAM_NMAX);
		usage();
		return 2;
	}
	if (ks > k)
		ks = k;
	if (k % ks) {
		fprintf(stderr, "K %u is not a whole number of %u slices\n", k, ks);
		return 2;
	}
	nsl = k / ks;
	if (nsl > SLICES_MAX)
		return 2;
	rows = 2 * m;
	mp = ALIGN_UP(rows, 4u);
	if (!hh || mp % hh || (mp / hh) % 4) {
		fprintf(stderr, "--hh %u: the %u padded rows must be H rows of a multiple of 4\n",
			hh, mp);
		return 2;
	}

	A = malloc((size_t)m * k);
	B = malloc((size_t)n * k);
	S = calloc((size_t)mp * k, 1);
	Y = calloc((size_t)m * n, sizeof(*Y));
	R = malloc((size_t)m * n * sizeof(*R));
	T = malloc((size_t)mp * n * sizeof(*T));
	wsum = calloc(n, sizeof(*wsum));
	t_sw = malloc(reps * sizeof(*t_sw));
	if (!A || !B || !S || !Y || !R || !T || !wsum || !t_sw) {
		fprintf(stderr, "out of memory\n");
		return 1;
	}
	for (size_t i = 0; i < (size_t)m * k; i++)
		A[i] = wmax ? 127 : (int8_t)((int)rnd(255) - 127);
	for (size_t i = 0; i < (size_t)n * k; i++)
		B[i] = wmax ? 7 : wq3 ? (int8_t)((int)rnd(8) - 4) : (int8_t)((int)rnd(16) - 8);
	for (unsigned o = 0; o < n; o++)
		for (unsigned i = 0; i < k; i++)
			wsum[o] += B[(size_t)o * k + i];
	rk3588_w4_split(A, m, k, S);           /* rows 2m .. mp stay zero */

	/* every (row, slice) kernel must be certified before an int16 run */
	if (!out32) {
		unsigned long bad = 0;

		for (unsigned o = 0; o < n; o++)
			for (unsigned s = 0; s < nsl; s++)
				bad += !rk3588_w4_bound_ok(B + (size_t)o * k + (size_t)s * ks, ks);
		if (bad) {
			printf("w4probe K=%u N=%u M=%u kslice=%u REFUSED: %lu of %u kernels "
			       "could overflow int16 (use a narrower slice or --out 32)\n",
			       k, n, m, ks, bad, n * nsl);
			return 1;
		}
	}

	printf("K=%u N=%u M=%u (%u int4 rows, padded to %u), %u core%s, %u slice%s of %u, "
	       "stream %u, nibbles (in, w) %s, out int%u, %s\n", k, n, m, rows, mp, ncores,
	       ncores > 1 ? "s" : "", nsl, nsl > 1 ? "s" : "", ks, snt,
	       nibs[niblo], out32 ? 32 : 16, wmax ? "max" : wq3 ? "q3" : "q4");

	memset(cores, 0, sizeof(cores));
	for (unsigned c = 0; c < ncores; c++) {
		struct core *co = &cores[c];
		unsigned g = n / 64, a = g * c / ncores, b = g * (c + 1) / ncores;
		struct rk3588_mm base = { .w = mp / hh, .h = hh, .k = ks, .out_i32 = 1,
					  .in_slack = slack, .stream = snt != 0,
					  .w4 = 1, .w4_out32 = out32, .w4_nib_lo = niblo };
		struct rk3588_tile tile[256];
		unsigned nt, ntile, nk;
		size_t wslice = 0, in_slice;

		co->c0 = a * 64;
		co->cn = (b - a) * 64;
		if (dev_open(co)) {
			fprintf(stderr, "no RK3588 NPU: fd %u of %u would not open\n", c + 1, ncores);
			return 1;
		}
		if (!co->cn)
			continue;
		base.n = co->cn;
		nt = rk3588_max_tile_n(&base);
		if (snt && nt > snt)
			nt = snt / 64 * 64;
		ntile = nt ? rk3588_plan_tiles(&base, nt, tile, 256, &wslice) : 0;
		if (!ntile) {
			printf("w4probe K=%u N=%u M=%u kslice=%u cores=%u REFUSED: no tile fits "
			       "the CBUF\n", k, n, m, ks, ncores);
			return 1;
		}
		nk = ntile * nsl;
		in_slice = ALIGN_UP(rk3588_input_bytes(&base), 256);
		co->out_slice = ALIGN_UP((size_t)mp * co->cn * (out32 ? 4 : 2), 256);
		co->tasks = calloc(nk, sizeof(*co->tasks));
		if (!co->tasks ||
		    dev_alloc(co, in_slice * nsl + MARGIN, &co->in) ||
		    dev_alloc(co, wslice * nsl + MARGIN, &co->wt) ||
		    dev_alloc(co, co->out_slice * nsl + MARGIN, &co->out) ||
		    dev_alloc(co, (size_t)nk * TASK_BYTES, &co->reg)) {
			fprintf(stderr, "core %u: a buffer would not allocate\n", c);
			return 1;
		}
		if (dev_prep(co, &co->in) || dev_prep(co, &co->wt) || dev_prep(co, &co->reg))
			return 1;
		memset(co->reg.map, 0, co->reg.size);
		for (unsigned s = 0; s < nsl; s++) {
			struct rk3588_mm sm = base;

			rk3588_w4_pack_input(&sm, S + (size_t)s * ks, k,
					     (uint8_t *)co->in.map + in_slice * s);
			for (unsigned t = 0; t < ntile; t++) {
				struct rk3588_mm wm = sm, sub;
				size_t nw;

				wm.n = tile[t].n;
				rk3588_w4_pack_weights(&wm, B + (size_t)(co->c0 + tile[t].n0) * k +
						       (size_t)s * ks, k,
						       (uint8_t *)co->wt.map + wslice * s + tile[t].woff);
				sm.input_addr = (uint32_t)(co->in.dma_address + in_slice * s);
				sm.weight_addr = (uint32_t)(co->wt.dma_address + wslice * s);
				sm.output_addr = (uint32_t)(co->out.dma_address + co->out_slice * s);
				rk3588_tile_mm(&sm, &tile[t], &sub);
				/* the same input as the task before it on this core */
				sub.data_reuse = reuse && t > 0;
				nw = rk3588_emit_matmul(&sub, (uint64_t *)((uint8_t *)co->reg.map +
						       (size_t)co->ntask * TASK_BYTES), TASK_WORDS);
				if (!nw) {
					printf("w4probe REFUSED: the emitter refuses a tile\n");
					return 1;
				}
				co->tasks[co->ntask].regcmd = (uint32_t)(co->reg.dma_address +
						(size_t)co->ntask * TASK_BYTES);
				co->tasks[co->ntask].regcmd_count = (uint32_t)nw;
				co->ntask++;
			}
		}
		dev_fini(co, &co->reg);
		dev_fini(co, &co->wt);
		dev_fini(co, &co->in);
		if (dev_prep(co, &co->out))
			return 1;
		memset(co->out.map, 0x5a, co->out.size);
		dev_fini(co, &co->out);
		co->ins[0] = co->in.handle;
		co->ins[1] = co->wt.handle;
		co->outs[0] = co->out.handle;
		co->job.tasks = co->tasks;
		co->job.task_count = co->ntask;
		co->job.in_handles = co->ins;
		co->job.in_count = 2;
		co->job.out_handles = co->outs;
		co->job.out_count = 1;
		tasks_all += co->ntask;
		snprintf(tl + strlen(tl), sizeof(tl) - strlen(tl), "%s%u", c ? "," : "", co->ntask);
	}

	/* ---- the first run, scored ---- */
	for (unsigned c = 0; c < ncores; c++)
		if (cores[c].cn && dev_submit(&cores[c])) {
			printf("w4probe K=%u N=%u M=%u FAIL: the submit failed\n", k, n, m);
			return 1;
		}
	for (unsigned c = 0; c < ncores; c++) {
		struct core *co = &cores[c];
		const char *why = NULL;

		if (!co->cn)
			continue;
		if (dev_wait(co, &why)) {
			printf("w4probe K=%u N=%u M=%u kslice=%u nib=%s out=%u FAIL: core %u: %s\n",
			       k, n, m, ks, nibs[niblo], out32 ? 32 : 16, c, why ? why : "?");
			return 1;
		}
		for (unsigned s = 0; s < nsl; s++) {
			struct rk3588_mm um = { .w = mp / hh, .h = hh, .k = ks, .n = co->cn,
						.w4 = 1, .w4_out32 = out32 };

			rk3588_w4_unpack_output(&um, (const uint8_t *)co->out.map +
						co->out_slice * s, T);
			for (unsigned t = 0; t < m; t++)
				for (unsigned o = 0; o < co->cn; o++)
					Y[(size_t)t * n + co->c0 + o] +=
						16 * T[(size_t)2 * t * co->cn + o] +
						T[(size_t)(2 * t + 1) * co->cn + o];
		}
		dev_fini(co, &co->out);
	}
	for (unsigned t = 0; t < m; t++)
		for (unsigned o = 0; o < n; o++)
			Y[(size_t)t * n + o] += (int32_t)(8 * wsum[o]);
	{
		size_t cells = (size_t)m * n, wrong = 0, rwrong = 0, distinct = 0;
		size_t floor = cells / 2 < 32 ? cells / 2 : 32;
		int32_t *D = malloc(cells * sizeof(*D));

		for (unsigned rot = 0; rot < 2; rot++) {
			for (unsigned t = 0; t < m; t++)
				for (unsigned o = 0; o < n; o++) {
					const int8_t *x = A + (size_t)t * k;
					const int8_t *w = B + (size_t)((o + rot) % n) * k;
					int32_t acc = 0;

					for (unsigned i = 0; i < k; i++)
						acc += (int32_t)x[i] * w[i];
					R[(size_t)t * n + o] = acc;
				}
			for (size_t i = 0; i < cells; i++)
				*(rot ? &rwrong : &wrong) += Y[i] != R[i];
		}
		if (D) {
			memcpy(D, Y, cells * sizeof(*D));
			qsort(D, cells, sizeof(*D), cmp_i);
			for (size_t i = 0; i < cells; i++)
				distinct += !i || D[i] != D[i - 1];
			free(D);
		}
		printf("exact: %zu of %zu cells wrong, %zu distinct, rotated reference %zu wrong\n",
		       wrong, cells, distinct, rwrong);
		/* --wdist max is one value everywhere: the distinct and rotation
		 * checks cannot apply, the cells must simply all be 49 K */
		if (wrong || (!wmax && (distinct < floor || rwrong * 2 <= cells))) {
			printf("w4probe K=%u N=%u M=%u hh=%u kslice=%u stream=%u cores=%u nib=%s out=%u "
			       "wdist=%s tasks=%s FAIL: %s\n", k, n, m, hh, ks, snt, ncores,
			       nibs[niblo], out32 ? 32 : 16, wmax ? "max" : wq3 ? "q3" : "q4", tl,
			       wrong ? "the output is not the CPU's" :
			       distinct < floor ? "too few distinct values to tell" :
			       "the rotated reference does not fail, the check is void");
			return 1;
		}
	}

	/* ---- the timed runs ---- */
	for (unsigned r = 0; r < reps; r++) {
		double t0 = now_us();

		for (unsigned c = 0; c < ncores; c++)
			if (cores[c].cn && dev_submit(&cores[c]))
				return 1;
		for (unsigned c = 0; c < ncores; c++) {
			const char *why = NULL;

			if (cores[c].cn && dev_wait(&cores[c], &why)) {
				printf("w4probe FAIL: a timed wait failed on core %u: %s\n", c,
				       why ? why : "?");
				return 1;
			}
		}
		t_sw[r] = now_us() - t0;
		for (unsigned c = 0; c < ncores; c++)
			if (cores[c].cn)
				dev_fini(&cores[c], &cores[c].out);
	}
	qsort(t_sw, reps, sizeof(*t_sw), cmp_d);
	printf("w4probe K=%u N=%u M=%u hh=%u kslice=%u stream=%u cores=%u nib=%s out=%u wdist=%s "
	       "reuse=%u tasks=%s PASS submit+wait med %.0f min %.0f us, weights %.2f GB/s (int4 bytes), "
	       "%.1f us a task%s\n", k, n, m, hh, ks, snt, ncores, nibs[niblo],
	       out32 ? 32 : 16, wmax ? "max" : wq3 ? "q3" : "q4", reuse, tl, t_sw[reps / 2], t_sw[0],
	       (double)n * k / 2 / t_sw[reps / 2] / 1e3,
	       t_sw[reps / 2] * ncores / (double)tasks_all,
#ifdef CHARSIU_RK3588_SIM
	       " SIMULATED, times mean nothing"
#else
	       ""
#endif
	       );
	rc = 0;
	free(A); free(B); free(S); free(Y); free(R); free(T); free(wsum); free(t_sw);
	for (unsigned c = 0; c < ncores; c++) {
		free(cores[c].tasks);
#ifdef CHARSIU_RK3588_SIM
		for (unsigned i = 0; i < cores[c].nsb; i++)
			free(cores[c].sb[i].map);
#else
		if (cores[c].dev)
			charsiu_close(cores[c].dev);
#endif
	}
	return rc;
}
