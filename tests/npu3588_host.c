// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 w8a8 backend, whole, with the NPU replaced by the simulator.
 *
 * WHAT IS UNDER TEST is everything src/npu3588.c does between a float
 * activation and a float answer: the packing of npu_tensor_build's int8
 * weights into K slices of 1024 and tiles of 32, the activation quantised by
 * charsiu_act_q1 and padded to M % 4 == 0, the job of chained tasks with
 * every address taken from the emitted stream (src/npu3588_sim.c executes
 * that stream against the buffer contents, and refuses a range outside the
 * job's buffers), the int32 slices summed, and the dequant.
 *
 * THE ORACLE IS npu_matvec, the CPU w8a8 reference the board's output has to
 * equal, and the rule is EQUALITY OF THE FLOAT BITS, every output of every
 * row. No tolerance: the only difference between the two paths is where the
 * int32 dot product is computed, and an int32 dot is exact.
 *
 * THE REFERENCE'S ACTIVATION IS llama.c's: osplit = npu_osplit_on(), so
 * the outliers act_value plants (one value in 256 at twelve times) are split
 * out on both sides and their float half is part of what has to be equal. A
 * batched call quantises its own rows by that policy (q1_items); a reference
 * that left osplit 0 compared the device against an activation llama.c never
 * builds. CHARSIU_NPU_ASPLIT=0 runs the old arithmetic on both sides.
 *
 * AND IT MUST BE ABLE TO FAIL. Every shape also scores the backend against
 * the reference with its outputs shifted by one channel, which has to come
 * out mostly different, and the outputs must carry many distinct values, so
 * a row of zeros or a constant cannot pass.
 *
 * Shapes are Llama-3.2-1B's and Qwen3-0.6B's projections (N x K), a 4096-row
 * slab of Qwen3's 151936 x 1024 head at every M and the whole head at M = 1
 * and 4, plus a ragged one (N and K not multiples of 32) and M = 130, which
 * is two jobs. Decode, M = 1, goes through npu3588_matvec, the decode entry;
 * every M, 1 included, through npu3588_matmul, the batched one.
 *
 * THE CORE SPLIT (CHARSIU_NPU3588_CORES 2 and 3) runs again on a fresh
 * backend each, every shape at M = 1, 4 and 124 plus N = 30, whose one group
 * of 32 leaves all but one core with nothing. Each core has its own buffers
 * and IOVA space in the simulator, and every core that should have a job must
 * have run one, so a split that put everything on one core fails. Then a
 * core's job is made to fail (CHARSIU_NPU3588_SIM_FAIL): the call must be
 * refused, and so must the next one, because the backend is off.
 *
 * THE DECODE KNOBS (streamed weights, the 1 x 1 decode cube, the K slice,
 * the register cache, the flag wait) are run last, each off (=0) and on,
 * alone and together, each set's knob state read back; see the block in
 * main. Since r443 four of them are on by default, so everything above runs
 * with them on and the old path is the =0 sets.
 *
 * GROUPS (npu3588_matvec_group, npu3588_matmul_group) at 1, 2 and 3 cores:
 * Qwen3-0.6B's q, k, v and gate, up as one round, every member held to its own
 * reference, the same bits as alone; one job a core per round (counted); a
 * gate+up round at M = 16 whose output passes the big-scratch line while each
 * member alone does not, followed by single calls that must still be right;
 * and a group with one member refused (a k factor) and one of another k, both
 * left out with their outputs untouched while the rest still go as a group.
 *
 * LAYOUTS (CHARSIU_NPU3588_LAYOUT h, w, wh, wh8, wh1) at 1 and 3 cores, with the
 * worker pool started so the host side fans out (the input packing, the
 * slice sums, the quantisation and the dequant): the batched calls lay M on
 * the width, decode stays w = 1. The simulator places pixel (y, x) of a w x h
 * cube at row y * w + x from the program's own width and strides, so a
 * backend that disagreed about the order of the pixels, or about which call
 * gets which layout, fails here. A K of 3072 (three slices), a ragged K, odd
 * M and a two-chunk M = 130 run in every layout, and a gate+up+head-slab
 * group.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_npu3588.h"

static uint32_t xs = 0x6a09e667u;

static float frand(void)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return (float)(xs >> 8) / 16777216.0f * 2.0f - 1.0f;
}

/* roughly bell shaped, with an outlier now and then, like a real activation */
static float act_value(void)
{
	float v = frand() + frand() + frand();

	if ((xs & 255) == 7)
		v *= 12.0f;
	return v;
}

static int cmp_f(const void *a, const void *b)
{
	float x = *(const float *)a, y = *(const float *)b;

	return x < y ? -1 : x > y;
}

static size_t distinct(const float *y, size_t n)
{
	float *t = malloc(n * sizeof(*t));
	size_t d = 0;

	if (!t)
		return 0;
	memcpy(t, y, n * sizeof(*t));
	qsort(t, n, sizeof(*t), cmp_f);
	for (size_t i = 0; i < n; i++)
		d += !i || t[i] != t[i - 1];
	free(t);
	return d;
}

/* the tensor through the real quantiser, from float weights */
static int build(struct npu_tensor *t, unsigned n, unsigned k)
{
	struct gguf_tensor w;
	float *f = malloc((size_t)n * k * sizeof(*f));
	int rc;

	if (!f)
		return -1;
	for (size_t i = 0; i < (size_t)n * k; i++)
		f[i] = frand() * 0.05f;
	memset(&w, 0, sizeof(w));
	snprintf(w.name, sizeof(w.name), "test.%ux%u", n, k);
	w.n_dims = 2;
	w.ne[0] = k;
	w.ne[1] = n;
	w.type = GGML_F32;
	w.data = f;
	w.nbytes = (uint64_t)n * k * sizeof(*f);
	memset(t, 0, sizeof(*t));
	rc = npu_tensor_build(t, &w);
	free(f);
	return rc;
}

/*
 * The same structure npu_tensor_build leaves for int8 -- one scale a row,
 * kgroup = k, unpacked -- written directly, for the whole head, whose float
 * copy would be 622 MB.
 */
static int build_direct(struct npu_tensor *t, unsigned n, unsigned k)
{
	memset(t, 0, sizeof(*t));
	snprintf(t->name, sizeof(t->name), "test.head.%ux%u", n, k);
	t->n = n;
	t->k = k;
	t->kgroup = k;
	t->q = malloc((size_t)n * k);
	t->scale = malloc((size_t)n * sizeof(float));
	t->wsum = calloc(n, sizeof(int32_t));
	if (!t->q || !t->scale || !t->wsum)
		return -1;
	for (size_t i = 0; i < (size_t)n * k; i++) {
		int v = (int)(frand() * 128.0f);

		t->q[i] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
	}
	for (unsigned o = 0; o < n; o++)
		t->scale[o] = 0.0005f + 0.0004f * frand();
	return 0;
}

static int fails;

/* the reference rows, then the backend through both entries */
static void one(struct npu3588 *r, const struct npu_tensor *t, unsigned m, int via_matvec)
{
	unsigned n = (unsigned)t->n, k = (unsigned)t->k, nb = (k + 31) / 32;
	size_t cells = (size_t)m * n, diff = 0, rot = 0, d;
	float *X = malloc((size_t)m * k * sizeof(*X));
	float *R = malloc(cells * sizeof(*R)), *Y = malloc(cells * sizeof(*Y));
	int8_t *q1 = malloc((size_t)m * nb * 32);
	struct charsiu_act a;
	int rc = 0;

	if (!X || !R || !Y || !q1) {
		printf("  out of memory\n");
		fails++;
		goto out;
	}
	for (size_t i = 0; i < (size_t)m * k; i++)
		X[i] = act_value();
	/* the reference, a row at a time, exactly as llama.c's CPU path runs it */
	for (unsigned y = 0; y < m; y++) {
		memset(&a, 0, sizeof(a));
		a.f = X + (size_t)y * k;
		a.n = (int)k;
		a.nb = (int)nb;
		a.q1 = q1 + (size_t)y * nb * 32;
		a.npu_ok = 1;
		a.osplit = npu_osplit_on();     /* as llama.c's s->act */
		charsiu_act_q1(&a);
		npu_matvec(t, &a, R + (size_t)y * n, 0, n);
		if (via_matvec) {
			/* poison first, so an untouched y cannot pass */
			memset(Y + (size_t)y * n, 0x5a, (size_t)n * sizeof(*Y));
			rc |= npu3588_matvec(r, t, &a, Y + (size_t)y * n);
		}
	}
	if (!via_matvec) {
		memset(Y, 0x5a, cells * sizeof(*Y));
		rc = npu3588_matmul(r, t, X, m, Y);
	}
	if (rc) {
		printf("  N=%-6u K=%-5u M=%-3u %-7s REFUSED\n", n, k, m,
		       via_matvec ? "matvec" : "matmul");
		fails++;
		goto out;
	}
	for (size_t i = 0; i < cells; i++) {
		diff += memcmp(&Y[i], &R[i], sizeof(float)) != 0;
		rot += memcmp(&Y[i], &R[i - i % n + (i % n + 1) % n], sizeof(float)) != 0;
	}
	d = distinct(Y, cells);
	printf("  N=%-6u K=%-5u M=%-3u %-7s %zu of %zu differ from the CPU w8a8 reference, "
	       "%zu distinct, shifted reference %zu differ  %s\n",
	       n, k, m, via_matvec ? "matvec" : "matmul", diff, cells, d, rot,
	       !diff && rot * 2 > cells && d * 2 > cells ? "BIT-IDENTICAL" : "FAIL");
	if (diff || rot * 2 <= cells || d * 2 <= cells)
		fails++;
out:
	free(X); free(R); free(Y); free(q1);
}

/*
 * ng tensors as one group, m rows; want is the mask of members the backend
 * must take. Each taken member against its own reference, the others
 * untouched; core 0 must have run exactly one job a round.
 */
static void grp(struct npu3588 *r, const struct npu_tensor *const *g, unsigned ng,
		unsigned m, int via_matvec, unsigned want, const char *label)
{
	unsigned k = (unsigned)g[0]->k, nb = (k + 31) / 32, got = 0, rounds;
	float *X = malloc((size_t)m * k * sizeof(*X));
	int8_t *q1 = malloc((size_t)m * nb * 32);
	float *R[NPU3588_GROUP_MAX] = { 0 }, *Y[NPU3588_GROUP_MAX] = { 0 };
	unsigned long j0 = 0, j1 = 0;
	struct charsiu_act a;
	int bad = 0;

	for (unsigned i = 0; i < ng; i++) {
		size_t cells = (size_t)m * g[i]->n;

		R[i] = malloc(cells * sizeof(float));
		Y[i] = malloc(cells * sizeof(float));
		if (!R[i] || !Y[i])
			bad = 1;
		else
			memset(Y[i], 0x5a, cells * sizeof(float));
	}
	if (!X || !q1 || bad) {
		printf("  out of memory\n");
		fails++;
		goto out;
	}
	for (size_t i = 0; i < (size_t)m * k; i++)
		X[i] = act_value();
	npu3588_core_stats(r, 0, &j0, NULL);
	for (unsigned y = 0; y < m; y++) {
		float *ys[NPU3588_GROUP_MAX];

		memset(&a, 0, sizeof(a));
		a.f = X + (size_t)y * k;
		a.n = (int)k;
		a.nb = (int)nb;
		a.q1 = q1 + (size_t)y * nb * 32;
		a.npu_ok = 1;
		a.osplit = npu_osplit_on();     /* as llama.c's s->act */
		charsiu_act_q1(&a);
		for (unsigned i = 0; i < ng; i++) {
			ys[i] = Y[i] + (size_t)y * g[i]->n;
			if ((want >> i) & 1)
				npu_matvec(g[i], &a, R[i] + (size_t)y * g[i]->n, 0, g[i]->n);
		}
		if (via_matvec == 1) {
			unsigned d = npu3588_matvec_group(r, g, ng, &a, ys);

			got = y ? got & d : d;
		}
	}
	if (!via_matvec)
		got = npu3588_matmul_group(r, g, ng, X, m, Y);
	/*
	 * THE SAME ROUNDS IN TWO HALVES (npu3588_group_begin / _end), one job's
	 * rows at a time, as the prompt pipeline runs them: the same bits as
	 * the reference, and every other entry refused while one is in flight.
	 */
	if (via_matvec == 2) {
		unsigned mj = npu3588_rows_a_job(r);

		for (unsigned r0 = 0; r0 < m; r0 += mj) {
			unsigned mc = m - r0 < mj ? m - r0 : mj, d;
			float *ys[NPU3588_GROUP_MAX];

			for (unsigned i = 0; i < ng; i++)
				ys[i] = Y[i] + (size_t)r0 * g[i]->n;
			d = npu3588_group_begin(r, g, ng, X + (size_t)r0 * k, mc, ys);
			if (d && npu3588_prepare(r, g[0]) == 0) {
				printf("    a call while a round is in flight was not refused  FAIL\n");
				fails++;
			}
			if (d && npu3588_group_end(r))
				d = 0;
			got = r0 ? got & d : d;
		}
	}
	npu3588_core_stats(r, 0, &j1, NULL);
	rounds = via_matvec == 1 ? m : (m + npu3588_rows_a_job(r) - 1) / npu3588_rows_a_job(r);
	printf("  group %-14s M=%-3u %-7s mask %#x (want %#x), core 0 ran %lu jobs for %u rounds  %s\n",
	       label, m, via_matvec == 1 ? "matvec" : via_matvec ? "async" : "matmul", got, want,
	       j1 - j0, rounds,
	       got == want && j1 - j0 == rounds ? "ok" : "FAIL");
	if (got != want || j1 - j0 != rounds)
		fails++;
	for (unsigned i = 0; i < ng; i++) {
		unsigned n = (unsigned)g[i]->n;
		size_t cells = (size_t)m * n, diff = 0, rot = 0, d;

		if (!((want >> i) & 1)) {
			uint32_t poison;

			memset(&poison, 0x5a, sizeof(poison));
			for (size_t c = 0; c < cells; c++)
				diff += memcmp(&Y[i][c], &poison, sizeof(poison)) != 0;
			printf("    member %u (N=%u K=%u) left out: %zu of %zu written  %s\n",
			       i, n, (unsigned)g[i]->k, diff, cells, diff ? "FAIL" : "untouched");
			if (diff)
				fails++;
			continue;
		}
		for (size_t c = 0; c < cells; c++) {
			diff += memcmp(&Y[i][c], &R[i][c], sizeof(float)) != 0;
			rot += memcmp(&Y[i][c], &R[i][c - c % n + (c % n + 1) % n],
				      sizeof(float)) != 0;
		}
		d = distinct(Y[i], cells);
		printf("    member %u (N=%u K=%u): %zu of %zu differ, %zu distinct, shifted %zu differ  %s\n",
		       i, n, k, diff, cells, d, rot,
		       !diff && rot * 2 > cells && d * 2 > cells ? "BIT-IDENTICAL" : "FAIL");
		if (diff || rot * 2 <= cells || d * 2 <= cells)
			fails++;
	}
out:
	for (unsigned i = 0; i < ng; i++) {
		free(R[i]);
		free(Y[i]);
	}
	free(X);
	free(q1);
}

int main(void)
{
	/* N x K, then the M to run */
	static const struct { unsigned n, k; } shapes[] = {
		{ 2048, 2048 },    /* Llama-3.2-1B q, o */
		{ 512, 2048 },     /* Llama-3.2-1B k, v */
		{ 8192, 2048 },    /* Llama-3.2-1B gate, up */
		{ 2048, 8192 },    /* Llama-3.2-1B down */
		{ 2048, 1024 },    /* Qwen3-0.6B q */
		{ 1024, 2048 },    /* Qwen3-0.6B o */
		{ 3072, 1024 },    /* Qwen3-0.6B gate, up */
		{ 1024, 3072 },    /* Qwen3-0.6B down */
		{ 4096, 1024 },    /* a slab of Qwen3-0.6B's 151936 x 1024 head */
		{ 100, 1000 },     /* ragged: N and K padded on the host */
	};
	static const unsigned ms[] = { 1, 4, 16, 124 };
	struct npu3588 *r;
	/*
	 * ONE npu_tensor EACH, ALL ALIVE TO THE END. The backend knows a tensor
	 * by its address, as the pool's are (stable for the life of the state);
	 * one struct reused for every shape would hand it the same address with
	 * new weights behind it, and it would answer from the old ones.
	 */
	static struct npu_tensor ts[sizeof(shapes) / sizeof(shapes[0]) + 1];

	setvbuf(stdout, NULL, _IOLBF, 0);
	setenv("CHARSIU_NPU_QUANT", "1", 1);
	unsetenv("CHARSIU_NPU_W4");
	unsetenv("CHARSIU_NPU_W4V");
	unsetenv("CHARSIU_NPU_A16");
	unsetenv("CHARSIU_NPU_W4_MIDRISE");
	unsetenv("CHARSIU_NPU_AWQ");
	unsetenv("CHARSIU_CALIB");
	unsetenv("CHARSIU_NPU3588_CORES");
	unsetenv("CHARSIU_NPU3588_SIM_FAIL");
	unsetenv("CHARSIU_NPU3588_LAYOUT");
	unsetenv("CHARSIU_NPU3588_STREAM");
	unsetenv("CHARSIU_NPU3588_STREAM_NT");
	unsetenv("CHARSIU_NPU3588_DECODE_H");
	unsetenv("CHARSIU_NPU3588_KSLICE");
	unsetenv("CHARSIU_NPU3588_REGCACHE");
	unsetenv("CHARSIU_NPU3588_FLAG_WAIT");
	unsetenv("CHARSIU_NPU3588_KDIAG");
	unsetenv("CHARSIU_NPU3588_HOST_POOL");
	printf("npu3588_host: the RK3588 w8a8 backend, NPU simulated, against npu_matvec\n");
	r = npu3588_open();
	if (!r) {
		printf("npu3588_host: the backend would not open\n");
		return 1;
	}
	for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
		struct npu_tensor *t = &ts[s];

		if (build(t, shapes[s].n, shapes[s].k)) {
			printf("  N=%u K=%u would not build\n", shapes[s].n, shapes[s].k);
			fails++;
			continue;
		}
		if (npu3588_refuses(t)) {
			printf("  N=%u K=%u refused: %s\n", shapes[s].n, shapes[s].k,
			       npu3588_refuses(t));
			fails++;
		}
		one(r, t, 1, 1);
		for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]); i++)
			one(r, t, ms[i], 0);
		if (s == 0 || s == 9) {
			one(r, t, 7, 0);       /* a pad of one row */
			one(r, t, 130, 0);     /* two jobs */
		}
	}
	/* the whole head, decode and its padded height */
	{
		struct npu_tensor *t = &ts[sizeof(shapes) / sizeof(shapes[0])];

		if (build_direct(t, 151936, 1024)) {
			printf("  the head would not build\n");
			fails++;
		} else {
			one(r, t, 1, 1);
			one(r, t, 4, 0);
		}
	}
	npu3588_report(r);
	npu3588_close(r);

	/* the same tensors, split over two and three cores */
	{
		static struct npu_tensor small;
		static const unsigned mms[] = { 4, 124 };
		const unsigned nts = sizeof(ts) / sizeof(ts[0]);

		if (build(&small, 30, 1000)) {
			printf("  N=30 K=1000 would not build\n");
			fails++;
		}
		for (unsigned nc = 2; nc <= 3; nc++) {
			char v[4];

			snprintf(v, sizeof(v), "%u", nc);
			setenv("CHARSIU_NPU3588_CORES", v, 1);
			printf("npu3588_host: %u cores\n", nc);
			r = npu3588_open();
			if (!r) {
				printf("npu3588_host: the backend would not open on %u cores\n", nc);
				fails++;
				continue;
			}
			for (unsigned s = 0; s < nts; s++) {
				if (!ts[s].q)
					continue;
				one(r, &ts[s], 1, 1);
				if (s == nts - 1) {
					one(r, &ts[s], 4, 0);    /* the head: 4 only */
					continue;
				}
				for (unsigned i = 0; i < sizeof(mms) / sizeof(mms[0]); i++)
					one(r, &ts[s], mms[i], 0);
			}
			if (small.q) {
				one(r, &small, 1, 1);
				one(r, &small, 7, 0);
			}
			for (unsigned c = 0; c < nc; c++) {
				unsigned long jobs = 0, tasks = 0;

				npu3588_core_stats(r, c, &jobs, &tasks);
				printf("  core %u of %u: %lu jobs, %lu tasks\n", c, nc, jobs, tasks);
				/* N = 30 is the last core's alone; every other shape is split */
				if (!jobs || !tasks) {
					printf("  core %u ran nothing: the split is not a split  FAIL\n", c);
					fails++;
				}
			}
			npu3588_report(r);
			npu3588_close(r);
		}

		/* a core that fails: this call and every later one go to the CPU */
		setenv("CHARSIU_NPU3588_CORES", "3", 1);
		setenv("CHARSIU_NPU3588_SIM_FAIL", "1,2", 1);
		r = npu3588_open();
		if (!r) {
			printf("npu3588_host: the backend would not open for the failure case\n");
			fails++;
		} else {
			unsigned n = (unsigned)ts[4].n, k = (unsigned)ts[4].k;
			float *X = malloc((size_t)4 * k * sizeof(*X));
			float *Y = malloc((size_t)4 * n * sizeof(*Y));
			int r1 = 0, r2 = 0, r3 = 0;

			if (!X || !Y) {
				fails++;
			} else {
				for (size_t i = 0; i < (size_t)4 * k; i++)
					X[i] = act_value();
				r1 = npu3588_matmul(r, &ts[4], X, 4, Y);   /* core 1's job 1 */
				r2 = npu3588_matmul(r, &ts[4], X, 4, Y);   /* core 1's job 2: fails */
				r3 = npu3588_matmul(r, &ts[4], X, 4, Y);   /* the backend is off */
				printf("  core 1 fails its second job: calls return %d, %d, %d  %s\n",
				       r1, r2, r3, !r1 && r2 && r3 ? "REFUSED AS IT MUST BE" : "FAIL");
				if (r1 || !r2 || !r3)
					fails++;
			}
			free(X);
			free(Y);
			npu3588_report(r);
			npu3588_close(r);
		}
		unsetenv("CHARSIU_NPU3588_SIM_FAIL");
		unsetenv("CHARSIU_NPU3588_CORES");
		npu_tensor_free(&small);
	}

	/* groups: Qwen3-0.6B's q, k, v and gate, up as one round */
	{
		static struct npu_tensor kk, vv, up, sq, sk, sv, sg, su;
		static float kdummy[1024];
		struct npu_tensor refused;

		/* and SmolVLM-256M's (llama): K = 576 is one slice of 18 atoms */
		if (build(&kk, 1024, 1024) || build(&vv, 1024, 1024) || build(&up, 3072, 1024) ||
		    build(&sq, 576, 576) || build(&sk, 192, 576) || build(&sv, 192, 576) ||
		    build(&sg, 1536, 576) || build(&su, 1536, 576)) {
			printf("  the group tensors would not build\n");
			fails++;
		} else {
			const struct npu_tensor *qkv[3] = { &ts[4], &kk, &vv };
			const struct npu_tensor *gu[2] = { &ts[6], &up };
			/* q refused (a k factor), k of another k (o: 1024 x 2048), v in */
			const struct npu_tensor *mixed[4] = { &refused, &ts[5], &kk, &vv };
			const struct npu_tensor *sqkv[3] = { &sq, &sk, &sv };
			const struct npu_tensor *sgu[2] = { &sg, &su };

			refused = ts[4];
			refused.kscale = kdummy;
			for (unsigned nc = 1; nc <= 3; nc++) {
				char v[4];

				snprintf(v, sizeof(v), "%u", nc);
				setenv("CHARSIU_NPU3588_CORES", v, 1);
				printf("npu3588_host: groups on %u core%s\n", nc, nc > 1 ? "s" : "");
				r = npu3588_open();
				if (!r) {
					printf("npu3588_host: the backend would not open\n");
					fails++;
					continue;
				}
				grp(r, qkv, 3, 1, 1, 0x7, "q,k,v");
				grp(r, qkv, 3, 4, 0, 0x7, "q,k,v");
				grp(r, qkv, 3, 130, 0, 0x7, "q,k,v");
				grp(r, qkv, 3, 130, 2, 0x7, "q,k,v");
				grp(r, qkv + 2, 1, 84, 2, 0x1, "v alone");
				grp(r, gu, 2, 1, 1, 0x3, "gate,up");
				grp(r, gu, 2, 16, 0, 0x3, "gate,up big");
				grp(r, gu, 2, 16, 2, 0x3, "gate,up big");
				/* single calls after the big round: the small scratch is back */
				one(r, &ts[4], 1, 1);
				one(r, &kk, 4, 0);
				grp(r, mixed, 4, 1, 1, 0xc, "refused+k");
				grp(r, mixed, 4, 4, 0, 0xc, "refused+k");
				grp(r, mixed, 4, 4, 2, 0xc, "refused+k");
				grp(r, sqkv, 3, 1, 1, 0x7, "smol q,k,v");
				grp(r, sqkv, 3, 7, 0, 0x7, "smol q,k,v");
				grp(r, sgu, 2, 1, 1, 0x3, "smol gate,up");
				grp(r, sgu, 2, 64, 0, 0x3, "smol gate,up");
				npu3588_report(r);
				npu3588_close(r);
			}
			unsetenv("CHARSIU_NPU3588_CORES");
		}
		npu_tensor_free(&kk);
		npu_tensor_free(&vv);
		npu_tensor_free(&up);
		npu_tensor_free(&sq);
		npu_tensor_free(&sk);
		npu_tensor_free(&sv);
		npu_tensor_free(&sg);
		npu_tensor_free(&su);
	}
	/* the batched layouts, with the pool running */
	{
		static const char *lays[] = { "h", "w", "wh", "wh8", "wh1" };
		static const unsigned lms[] = { 4, 7, 64, 124, 130 };
		const struct npu_tensor *g3[3] = { &ts[8], &ts[6], &ts[4] };
		/* by its name a group's first member: room is kept for the others */
		snprintf(ts[8].name, sizeof(ts[8].name), "test.attn_q.4096x1024");

		charsiu_threads_start(4);
		for (unsigned l = 0; l < sizeof(lays) / sizeof(lays[0]); l++)
			for (unsigned nc = 1; nc <= 3; nc += 2) {
				char v[4];

				snprintf(v, sizeof(v), "%u", nc);
				setenv("CHARSIU_NPU3588_CORES", v, 1);
				setenv("CHARSIU_NPU3588_LAYOUT", lays[l], 1);
				printf("npu3588_host: layout %s on %u core%s, pool of 4\n", lays[l],
				       nc, nc > 1 ? "s" : "");
				r = npu3588_open();
				if (!r) {
					printf("npu3588_host: the backend would not open\n");
					fails++;
					continue;
				}
				one(r, &ts[4], 1, 1);
				for (unsigned i = 0; i < sizeof(lms) / sizeof(lms[0]); i++)
					one(r, &ts[4], lms[i], 0);
				one(r, &ts[7], 64, 0);      /* K = 3072: three slices */
				one(r, &ts[7], 1, 1);
				one(r, &ts[9], 7, 0);       /* ragged N and K */
				one(r, &ts[9], 130, 0);
				grp(r, g3, 3, 64, 0, 0x7, "slab,gate,q");
				grp(r, g3, 3, 1, 1, 0x7, "slab,gate,q");
				npu3588_report(r);
				npu3588_close(r);
			}
		unsetenv("CHARSIU_NPU3588_LAYOUT");
		unsetenv("CHARSIU_NPU3588_CORES");
	}
	/*
	 * THE DECODE KNOBS (CHARSIU_NPU3588_STREAM, _STREAM_NT, _DECODE_H,
	 * _KSLICE, _REGCACHE, _FLAG_WAIT), each alone and all together, at one
	 * core and three, on a fresh backend each: every shape at M = 1 through
	 * the decode entry TWICE (the second from the register cache when it is
	 * on), batched M = 4, 64 and 130 through the shapes a K slice changes
	 * most, the q,gate,slab group at M = 1 twice and at 64, and for some the
	 * whole head. The simulator holds each task to the CBUF rules
	 * (src/npu3588_sim.c, cbuf_refuses), so a streamed task wider than the
	 * rules allow fails here as well as a wrong answer does.
	 */
	{
		/*
		 * Each set with the knob state it must produce: stream, decode h,
		 * K slice, register cache, flag wait. The defaults moved in r443
		 * (stream 1, h 1, cache and flag on), so every =0 is its own set
		 * here: a default that moves stops testing the path it left.
		 */
		static const struct {
			const char *env;
			int head, stream;
			unsigned dec_h, kslice;
			int regcache, flagwait, kdiag, hostpool, fuse;
			unsigned stream_rows;
		} knobs[] = {
			{ "", 1, 1, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_STREAM=0", 1, 0, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_DECODE_H=0", 1, 1, 4, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_DECODE_H=4", 0, 1, 4, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_REGCACHE=0", 0, 1, 1, 1024, 0, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_FLAG_WAIT=0", 0, 1, 1, 1024, 1, 0, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_STREAM=0 CHARSIU_NPU3588_DECODE_H=0 "
			  "CHARSIU_NPU3588_REGCACHE=0 CHARSIU_NPU3588_FLAG_WAIT=0", 1, 0, 4, 1024, 0, 0, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_STREAM=2", 0, 2, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_STREAM=2 CHARSIU_NPU3588_STREAM_NT=320", 0, 2, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_KSLICE=3072", 0, 1, 1, 3072, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_KSLICE=3072 CHARSIU_NPU3588_STREAM=0", 0, 0, 1, 3072, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_KSLICE=8192 CHARSIU_NPU3588_STREAM=2", 0, 2, 1, 8192, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_LEAN_SYNC=0 CHARSIU_NPU3588_LAYOUT=h", 0, 1, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_STREAM=0 CHARSIU_NPU3588_DECODE_H=0 "
			  "CHARSIU_NPU3588_REGCACHE=0 CHARSIU_NPU3588_FLAG_WAIT=0 "
			  "CHARSIU_NPU3588_LEAN_SYNC=0 CHARSIU_NPU3588_LAYOUT=h", 0, 0, 4, 1024, 0, 0, 0, 1, 1, 8 },
			/* the K diagonal and the host pool, and their off values */
			{ "CHARSIU_NPU3588_KDIAG=1", 1, 1, 1, 1024, 1, 1, 1, 1, 1, 8 },
			{ "CHARSIU_NPU3588_KDIAG=0", 0, 1, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_KDIAG=1 CHARSIU_NPU3588_DECODE_H=0 "
			  "CHARSIU_NPU3588_REGCACHE=0", 0, 1, 4, 1024, 0, 1, 1, 1, 1, 8 },
			{ "CHARSIU_NPU3588_KDIAG=1 CHARSIU_NPU3588_STREAM=0", 0, 0, 1, 1024, 1, 1, 1, 1, 1, 8 },
			{ "CHARSIU_NPU3588_KDIAG=1 CHARSIU_NPU3588_STREAM_NT=320", 0, 1, 1, 1024, 1, 1, 1, 1, 1, 8 },
			{ "CHARSIU_NPU3588_KDIAG=1 CHARSIU_NPU3588_KSLICE=512", 0, 1, 1, 512, 1, 1, 1, 1, 1, 8 },
			{ "CHARSIU_NPU3588_HOST_POOL=1", 1, 1, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_HOST_POOL=0", 0, 1, 1, 1024, 1, 1, 0, 0, 1, 8 },
			{ "CHARSIU_NPU3588_KDIAG=1 CHARSIU_NPU3588_HOST_POOL=1", 1, 1, 1, 1024, 1, 1, 1, 1, 1, 8 },
			/* the fused group, and its off value */
			{ "CHARSIU_NPU3588_FUSE=1", 1, 1, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_FUSE=0", 0, 1, 1, 1024, 1, 1, 0, 1, 0, 8 },
			{ "CHARSIU_NPU3588_FUSE=1 CHARSIU_NPU3588_STREAM=0", 0, 0, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_FUSE=1 CHARSIU_NPU3588_DECODE_H=0 "
			  "CHARSIU_NPU3588_REGCACHE=0", 0, 1, 4, 1024, 0, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_FUSE=1 CHARSIU_NPU3588_KDIAG=1 CHARSIU_NPU3588_HOST_POOL=1",
			  1, 1, 1, 1024, 1, 1, 1, 1, 1, 8 },
			{ "CHARSIU_NPU3588_FUSE=1 CHARSIU_NPU3588_KDIAG=1 CHARSIU_NPU3588_STREAM=2 "
			  "CHARSIU_NPU3588_LEAN_SYNC=0 CHARSIU_NPU3588_LAYOUT=h", 0, 2, 1, 1024, 1, 1, 1, 1, 1, 8 },
			/* both of r447's defaults off: the knobs as they were before it */
			{ "CHARSIU_NPU3588_HOST_POOL=0 CHARSIU_NPU3588_STREAM_ROWS=0", 0, 1, 1, 1024, 1, 1, 0, 0, 1, 0 },
			/* short batched calls streamed (a verify pass), and its off value */
			{ "CHARSIU_NPU3588_STREAM_ROWS=8", 1, 1, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_STREAM_ROWS=0", 0, 1, 1, 1024, 1, 1, 0, 1, 1, 0 },
			{ "CHARSIU_NPU3588_STREAM_ROWS=16 CHARSIU_NPU3588_LAYOUT=h", 0, 1, 1, 1024, 1, 1, 0, 1, 1, 16 },
			{ "CHARSIU_NPU3588_STREAM_ROWS=8 CHARSIU_NPU3588_STREAM=0", 0, 0, 1, 1024, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_STREAM_ROWS=8 CHARSIU_NPU3588_KSLICE=3072", 0, 1, 1, 3072, 1, 1, 0, 1, 1, 8 },
			{ "CHARSIU_NPU3588_STREAM_ROWS=8 CHARSIU_NPU3588_FUSE=1 CHARSIU_NPU3588_KDIAG=1 "
			  "CHARSIU_NPU3588_HOST_POOL=1", 1, 1, 1, 1024, 1, 1, 1, 1, 1, 8 },
		};
		static const char *names[] = {
			"CHARSIU_NPU3588_STREAM", "CHARSIU_NPU3588_STREAM_NT",
			"CHARSIU_NPU3588_DECODE_H", "CHARSIU_NPU3588_KSLICE",
			"CHARSIU_NPU3588_REGCACHE", "CHARSIU_NPU3588_FLAG_WAIT",
			"CHARSIU_NPU3588_LEAN_SYNC", "CHARSIU_NPU3588_LAYOUT",
			"CHARSIU_NPU3588_KDIAG", "CHARSIU_NPU3588_HOST_POOL", "CHARSIU_NPU3588_FUSE",
			"CHARSIU_NPU3588_STREAM_ROWS",
		};
		const struct npu_tensor *g3[3] = { &ts[8], &ts[6], &ts[4] };
		const unsigned nshape = sizeof(shapes) / sizeof(shapes[0]);

		for (unsigned q = 0; q < sizeof(knobs) / sizeof(knobs[0]); q++)
			for (unsigned nc = 1; nc <= 3; nc += 2) {
				char buf[256], v[4], *tok, *save = NULL;

				for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); i++)
					unsetenv(names[i]);
				snprintf(buf, sizeof(buf), "%s", knobs[q].env);
				for (tok = strtok_r(buf, " ", &save); tok;
				     tok = strtok_r(NULL, " ", &save)) {
					char *eq = strchr(tok, '=');

					if (!eq)
						continue;
					*eq = 0;
					setenv(tok, eq + 1, 1);
				}
				snprintf(v, sizeof(v), "%u", nc);
				setenv("CHARSIU_NPU3588_CORES", v, 1);
				printf("npu3588_host: %s on %u core%s\n",
				       *knobs[q].env ? knobs[q].env : "the defaults", nc,
				       nc > 1 ? "s" : "");
				r = npu3588_open();
				if (!r) {
					printf("npu3588_host: the backend would not open\n");
					fails++;
					continue;
				}
				{
					struct npu3588_knobs kn;
					int ok;

					npu3588_get_knobs(r, &kn);
					ok = kn.stream == knobs[q].stream && kn.dec_h == knobs[q].dec_h &&
					     kn.kslice == knobs[q].kslice &&
					     kn.regcache == knobs[q].regcache &&
					     kn.flagwait == knobs[q].flagwait &&
					     kn.kdiag == knobs[q].kdiag && kn.hostpool == knobs[q].hostpool &&
					     kn.fuse == knobs[q].fuse && kn.stream_rows == knobs[q].stream_rows;
					printf("  knobs read: stream %d, decode h %u, K slice %u, register "
					       "cache %d, flag wait %d, K diagonal %d, host pool %d, fuse %d, "
					       "stream rows %u  %s\n",
					       kn.stream, kn.dec_h, kn.kslice, kn.regcache, kn.flagwait,
					       kn.kdiag, kn.hostpool, kn.fuse, kn.stream_rows,
					       ok ? "as set" : "FAIL");
					if (!ok)
						fails++;
				}
				/*
				 * The K diagonal must be what ran, not only an exact answer:
				 * Qwen3-0.6B's down (K 3072) at M = 1 is ceil(ks * cn / 4096)
				 * tasks on core 0 with it and ks without (streamed, width
				 * 4096; core 0's share is 32 / nc groups of 32).
				 */
				/*
				 * Pack q, gate and the slab first and in that order, so
				 * under FUSE their shares lie back to back; on three
				 * cores, streamed, the group at M = 1 is then one task on
				 * core 0 (672 + 1024 + 1344 channels) and three without.
				 */
				for (unsigned i = 0; i < 3; i++)
					if (npu3588_prepare(r, g3[i])) {
						printf("  the group would not pack\n");
						fails++;
					}
				if (nc == 3 && knobs[q].stream >= 1 && !strstr(knobs[q].env, "STREAM_NT")) {
					/* a K of more slices keeps to the diagonal when that is on */
					unsigned want = knobs[q].fuse && !(knobs[q].kdiag &&
						knobs[q].kslice < 1024) ? 1 : 3;
					unsigned long t0 = 0, t1 = 0;

					npu3588_core_stats(r, 0, NULL, &t0);
					grp(r, g3, 3, 1, 1, 0x7, "slab,gate,q");
					npu3588_core_stats(r, 0, NULL, &t1);
					printf("  slab,gate,q at M = 1: core 0 ran %lu tasks, want %u  %s\n",
					       t1 - t0, want, t1 - t0 == want ? "ok" : "FAIL");
					if (t1 - t0 != want)
						fails++;
				}
				if (knobs[q].stream == 1 && !strstr(knobs[q].env, "STREAM_NT")) {
					unsigned ks = 3072 / knobs[q].kslice, cn0 = (32 / nc) * 32;
					unsigned want = knobs[q].kdiag ? (ks * cn0 + 4095) / 4096 : ks;
					unsigned long t0 = 0, t1 = 0;

					npu3588_core_stats(r, 0, NULL, &t0);
					one(r, &ts[7], 1, 1);
					npu3588_core_stats(r, 0, NULL, &t1);
					printf("  down at M = 1: core 0 ran %lu tasks, want %u  %s\n",
					       t1 - t0, want, t1 - t0 == want ? "ok" : "FAIL");
					if (t1 - t0 != want)
						fails++;
				}
				/*
				 * STREAM_ROWS must be what ran: the down (K 3072) at M = 4,
				 * batched, is one streamed task a K slice on core 0 when
				 * 4 rows stream, and more without (tiles of at most 128
				 * channels a slice). Both are exact; the count tells them
				 * apart. A narrower STREAM_NT splits the streamed call into
				 * more tasks a slice, so the count only holds at the
				 * default width.
				 */
				if (knobs[q].stream == 1 && knobs[q].kslice == 1024 &&
				    !strstr(knobs[q].env, "STREAM_NT")) {
					unsigned ks = 3072 / knobs[q].kslice;
					unsigned long t0 = 0, t1 = 0;
					int on = knobs[q].stream_rows >= 4;
					int good;

					npu3588_core_stats(r, 0, NULL, &t0);
					one(r, &ts[7], 4, 0);
					npu3588_core_stats(r, 0, NULL, &t1);
					good = on ? t1 - t0 == ks : t1 - t0 > ks;
					printf("  down at M = 4 (batched): core 0 ran %lu tasks, want %s%u  %s\n",
					       t1 - t0, on ? "" : "more than ", ks, good ? "ok" : "FAIL");
					if (!good)
						fails++;
				}
				for (unsigned s = 0; s < nshape; s++) {
					one(r, &ts[s], 1, 1);
					one(r, &ts[s], 1, 1);
				}
				one(r, &ts[3], 4, 0);       /* K = 8192 */
				one(r, &ts[7], 64, 0);      /* K = 3072 */
				one(r, &ts[7], 130, 0);
				one(r, &ts[9], 7, 0);       /* ragged N and K */
				grp(r, g3, 3, 1, 1, 0x7, "slab,gate,q");
				grp(r, g3, 3, 1, 1, 0x7, "slab,gate,q");
				grp(r, g3, 3, 64, 0, 0x7, "slab,gate,q");
				/* q and the slab, with gate packed between: not back to back */
				{
					const struct npu_tensor *g2[2] = { &ts[4], &ts[8] };

					grp(r, g2, 2, 1, 1, 0x3, "q,slab apart");
				}
				if (knobs[q].head && ts[nshape].q) {
					one(r, &ts[nshape], 1, 1);
					one(r, &ts[nshape], 1, 1);
				}
				npu3588_report(r);
				npu3588_close(r);
			}
		for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); i++)
			unsetenv(names[i]);
		unsetenv("CHARSIU_NPU3588_CORES");
	}
	for (unsigned i = 0; i < sizeof(ts) / sizeof(ts[0]); i++)
		npu_tensor_free(&ts[i]);
	printf("npu3588_host: %s\n", fails ? "FAILED" : "every projection bit-identical to the CPU w8a8 reference");
	return fails ? 1 : 0;
}
