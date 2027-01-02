// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 backend's int4 arm (CHARSIU_NPU3588_W4), whole, with the NPU
 * replaced by the simulator.
 *
 * WHAT IS UNDER TEST is everything src/npu3588.c does for an int4 tensor
 * between a float activation and a float answer: the K slice checked against
 * the scale group, the per-(channel, slice) code sums and int16 certificate,
 * the weights repacked from charsiu's nibble order into the int4 cube in
 * groups of 64 kernels, the activation split into two nibble rows a token on
 * a width-major cube, int16 partials a slice, and the recombine
 * 16 hi + lo + 8 wsum times each slice's step. The simulator executes the
 * emitted int4 program against the buffers and refuses any int16 overflow.
 *
 * THE ORACLE IS npu_matvec on the same packed tensor: the desk's CPU W4A8
 * reference, and the rule is EQUALITY OF THE FLOAT BITS. Every case also
 * scores against the reference shifted by one channel, which must come out
 * mostly different, and needs many distinct outputs, so zeros or a constant
 * cannot pass.
 *
 * Cases: Qwen3-0.6B's int4 shapes (N x K) plus a 20480-wide slab (the host
 * pool's sums), ragged N, and K below one slice; decode through
 * npu3588_matvec, every M through npu3588_matmul (M = 65 and 130 cross the
 * 64-token job); groups of int4 members, and groups mixing an int4 and an
 * int8 member (two rounds; the async entry takes the first width only);
 * cores 1 and 3; the CPU share off and on. Refusals: a tensor whose scale
 * group is not the K slice, one whose int16 partials are not certified, and
 * every int4 tensor with the knob off. The w8a8 path is tests/npu3588_host.c.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_npu3588.h"

static uint32_t xs = 0x3c6ef372u;
static int fails;

static float frand(void)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return (float)(xs >> 8) / 16777216.0f * 2.0f - 1.0f;
}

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

/*
 * Through the real quantiser. w4 = 1 builds int4 (CHARSIU_NPU_W4V=1, group
 * CHARSIU_NPU_W4_GROUP); 0 builds int8. Weights are bell shaped like a real
 * projection's; flat = 1 makes them all equal, so every code is the extreme
 * and no 1024-wide slice certifies; flat = 2 does that to every 97th row
 * only (rows 5, 102, ...), which the backend takes with those channels on
 * the CPU.
 */
static int build(struct npu_tensor *t, unsigned n, unsigned k, int w4, int flat)
{
	struct gguf_tensor w;
	float *f = malloc((size_t)n * k * sizeof(*f));
	int rc;

	if (!f)
		return -1;
	for (size_t i = 0; i < (size_t)n * k; i++)
		f[i] = flat == 1 || (flat == 2 && i / k % 97 == 5) ? 0.05f
		       : (frand() + frand() + frand()) * 0.02f;
	memset(&w, 0, sizeof(w));
	snprintf(w.name, sizeof(w.name), "w4test.%ux%u.%s", n, k, w4 ? "int4" : "int8");
	w.n_dims = 2;
	w.ne[0] = k;
	w.ne[1] = n;
	w.type = GGML_F32;
	w.data = f;
	w.nbytes = (uint64_t)n * k * sizeof(*f);
	memset(t, 0, sizeof(*t));
	if (w4)
		setenv("CHARSIU_NPU_W4V", "1", 1);
	else
		unsetenv("CHARSIU_NPU_W4V");
	rc = npu_tensor_build(t, &w);
	unsetenv("CHARSIU_NPU_W4V");
	free(f);
	return rc;
}

static void act_row(const float *x, unsigned k, int8_t *q1, struct charsiu_act *a)
{
	memset(a, 0, sizeof(*a));
	a->f = x;
	a->n = (int)k;
	a->nb = (int)((k + 31) / 32);
	a->q1 = q1;
	a->npu_ok = 1;
	/* llama.c's s->act splits outliers by this policy, and so does a
	 * batched call's own quantising (npu3588.c q1_items) */
	a->osplit = npu_osplit_on();
	charsiu_act_q1(a);
}

static int score(const char *label, const float *Y, const float *R, size_t cells,
		 unsigned n)
{
	size_t diff = 0, rot = 0, d;

	for (size_t i = 0; i < cells; i++) {
		diff += memcmp(&Y[i], &R[i], sizeof(float)) != 0;
		rot += memcmp(&Y[i], &R[i - i % n + (i % n + 1) % n], sizeof(float)) != 0;
	}
	d = distinct(Y, cells);
	printf("  %-40s %zu of %zu differ from the CPU W4A8 reference, %zu distinct, "
	       "shifted %zu differ  %s\n", label, diff, cells, d, rot,
	       !diff && rot * 2 > cells && d * 2 > cells ? "BIT-IDENTICAL" : "FAIL");
	if (diff || rot * 2 <= cells || d * 2 <= cells) {
		fails++;
		return 1;
	}
	return 0;
}

/* m rows through matvec (via_matvec) or matmul; want_refused: must say no */
static void one(struct npu3588 *r, const struct npu_tensor *t, unsigned m, int via_matvec,
		int want_refused)
{
	unsigned n = (unsigned)t->n, k = (unsigned)t->k, nb = (k + 31) / 32;
	size_t cells = (size_t)m * n;
	float *X = malloc((size_t)m * k * sizeof(*X));
	float *R = malloc(cells * sizeof(*R)), *Y = malloc(cells * sizeof(*Y));
	int8_t *q1 = malloc((size_t)nb * 32);
	struct charsiu_act a;
	char label[96];
	int rc = 0;

	if (!X || !R || !Y || !q1) {
		printf("  out of memory\n");
		fails++;
		goto out;
	}
	for (size_t i = 0; i < (size_t)m * k; i++)
		X[i] = act_value();
	memset(Y, 0x5a, cells * sizeof(*Y));
	for (unsigned y = 0; y < m; y++) {
		act_row(X + (size_t)y * k, k, q1, &a);
		npu_matvec(t, &a, R + (size_t)y * n, 0, n);
		if (via_matvec)
			rc |= npu3588_matvec(r, t, &a, Y + (size_t)y * n);
	}
	if (!via_matvec)
		rc = npu3588_matmul(r, t, X, m, Y);
	snprintf(label, sizeof(label), "N=%-6u K=%-5u M=%-3u %s", n, k, m,
		 via_matvec ? "matvec" : "matmul");
	if (want_refused || rc) {
		printf("  %-40s %s  %s\n", label, rc ? "refused" : "taken",
		       !!rc != !!want_refused ? "FAIL" : "ok");
		if (!!rc != !!want_refused)
			fails++;
		goto out;
	}
	score(label, Y, R, cells, n);
out:
	free(X); free(R); free(Y); free(q1);
}

/*
 * A group of ng tensors sharing k, m rows: via 0 matmul_group, 1
 * matvec_group, 2 the async pair. want is the mask that must be taken.
 */
/*
 * npu3588_join_next: grp joins its two members with this when set, and the
 * reference is joined with the same function row by row: the backend must
 * give exactly that, in the sum items or after the outlier fix.
 */
static void (*g_join)(float *, const float *, uint32_t);

static void join_silu(float *a, const float *b, uint32_t n)
{
	for (uint32_t i = 0; i < n; i++) {
		float g = a[i];

		g *= 1.0f / (1.0f + expf(-g));
		a[i] = g * b[i];
	}
}

static void grp(struct npu3588 *r, const struct npu_tensor *const *g, unsigned ng,
		unsigned m, int via, unsigned want, const char *what)
{
	int took = 1;

	unsigned k = (unsigned)g[0]->k, nb = (k + 31) / 32, got = 0;
	float *X = malloc((size_t)m * k * sizeof(*X));
	int8_t *q1 = malloc((size_t)nb * 32);
	float *R[NPU3588_GROUP_MAX] = { 0 }, *Y[NPU3588_GROUP_MAX] = { 0 };
	struct charsiu_act a;
	char label[96];

	for (unsigned i = 0; i < ng; i++) {
		R[i] = malloc((size_t)m * g[i]->n * sizeof(float));
		Y[i] = malloc((size_t)m * g[i]->n * sizeof(float));
		memset(Y[i], 0x5a, (size_t)m * g[i]->n * sizeof(float));
	}
	for (size_t i = 0; i < (size_t)m * k; i++)
		X[i] = act_value();
	for (unsigned y = 0; y < m; y++) {
		float *ys[NPU3588_GROUP_MAX];

		act_row(X + (size_t)y * k, k, q1, &a);
		for (unsigned i = 0; i < ng; i++) {
			ys[i] = Y[i] + (size_t)y * g[i]->n;
			npu_matvec(g[i], &a, R[i] + (size_t)y * g[i]->n, 0, g[i]->n);
		}
		if (via == 1) {
			unsigned d = npu3588_matvec_group(r, g, ng, &a, ys);

			got = y ? got & d : d;
		}
	}
	if (via == 0) {
		if (g_join)
			npu3588_join_next(r, g_join);
		got = npu3588_matmul_group(r, g, ng, X, m, Y);
		took = npu3588_join_took(r);
	}
	if (via == 2) {
		unsigned mj = npu3588_rows_a_job(r);

		for (unsigned r0 = 0; r0 < m; r0 += mj) {
			unsigned mc = m - r0 < mj ? m - r0 : mj, d;
			float *ys[NPU3588_GROUP_MAX];

			for (unsigned i = 0; i < ng; i++)
				ys[i] = Y[i] + (size_t)r0 * g[i]->n;
			if (g_join)
				npu3588_join_next(r, g_join);
			d = npu3588_group_begin(r, g, ng, X + (size_t)r0 * k, mc, ys);
			if (d && npu3588_group_end(r))
				d = 0;
			took &= npu3588_join_took(r);
			got = r0 ? got & d : d;
		}
	}
	printf("  group %-12s M=%-3u %-6s mask %#x (want %#x)  %s\n", what, m,
	       via == 1 ? "matvec" : via ? "async" : "matmul", got, want,
	       got == want ? "ok" : "FAIL");
	if (got != want)
		fails++;
	const char *pe = getenv("CHARSIU_NPU3588_W4_PAIR");
	int pair = pe && *pe && *pe != '0';

	if (g_join && ng == 2 && via != 1) {
		for (unsigned y = 0; y < m; y++)
			g_join(R[0] + (size_t)y * g[0]->n, R[1] + (size_t)y * g[1]->n,
			       (uint32_t)g[0]->n);
		printf("  joined by the backend: %s  %s\n", took ? "yes" : "no",
		       took ? "ok" : "FAIL");
		if (!took)
			fails++;
	}
	for (unsigned i = 0; i < ng; i++) {
		if (!((want >> i) & 1))
			continue;
		/* W4_PAIR joins in a block of its own and leaves the second
		 * member's Y as it was: nothing reads it after a join */
		if (i == 1 && g_join && ng == 2 && via != 1 && pair) {
			printf("    member 1 is not written under W4_PAIR\n");
			continue;
		}
		snprintf(label, sizeof(label), "  member %u N=%u K=%u %s", i,
			 (unsigned)g[i]->n, k, g[i]->packed ? "int4" : "int8");
		score(label, Y[i], R[i], (size_t)m * g[i]->n, (unsigned)g[i]->n);
	}
	for (unsigned i = 0; i < ng; i++) {
		free(R[i]);
		free(Y[i]);
	}
	free(X);
	free(q1);
}

int main(void)
{
	static const struct { unsigned n, k; } shapes[] = {
		{ 2048, 1024 },    /* Qwen3-0.6B q */
		{ 1024, 2048 },    /* Qwen3-0.6B o: two slices */
		{ 3072, 1024 },    /* Qwen3-0.6B gate, up */
		{ 1024, 3072 },    /* Qwen3-0.6B down: three slices */
		{ 20480, 1024 },   /* a head slab: the sums fan over the pool */
		{ 1000, 1024 },    /* ragged N: the last group of 64 is part padding */
		{ 200, 704 },      /* K below one slice, not a multiple of 128 */
	};
	static const unsigned ms[] = { 1, 3, 8, 65, 130 };
	static const char *const cores[] = { "1", "3" };
	static const char *const frac[] = { "0", "0.35" };
	static struct npu_tensor ts[sizeof(shapes) / sizeof(shapes[0])];
	static struct npu_tensor qkv[3], gu[2], mixed[2], badgrp, uncert, fewbad, fewbad2;
	static struct npu_tensor tail[4];
	struct npu3588 *r;

	setvbuf(stdout, NULL, _IOLBF, 0);
	setenv("CHARSIU_NPU_QUANT", "1", 1);
	setenv("CHARSIU_NPU_W4_GROUP", "1024", 1);
	setenv("CHARSIU_NPU3588_W4", "1", 1);
	unsetenv("CHARSIU_NPU_W4");
	unsetenv("CHARSIU_NPU_A16");
	unsetenv("CHARSIU_NPU_W4_MIDRISE");
	unsetenv("CHARSIU_NPU_INT8_LAYERS");
	unsetenv("CHARSIU_NPU_W4_ACLIP");
	unsetenv("CHARSIU_NPU_ROT");
	unsetenv("CHARSIU_CALIB");
	unsetenv("CHARSIU_NPU3588_SIM_FAIL");
	unsetenv("CHARSIU_NPU3588_KSLICE");
	charsiu_threads_start(3);
	printf("npu3588_w4_host: the RK3588 int4 arm, NPU simulated, against npu_matvec\n");

	for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
		if (build(&ts[s], shapes[s].n, shapes[s].k, 1, 0) || !ts[s].packed) {
			printf("  N=%u K=%u did not build as int4\n", shapes[s].n, shapes[s].k);
			return 1;
		}
	for (unsigned i = 0; i < 3; i++)
		build(&qkv[i], i ? 1024 : 2048, 1024, 1, 0);
	build(&gu[0], 3072, 1024, 1, 0);
	build(&gu[1], 3072, 1024, 1, 0);
	build(&mixed[0], 3072, 1024, 1, 0);
	build(&mixed[1], 1024, 1024, 0, 0);
	/* group 1024 does not divide 1536: the quantiser writes one scale a row */
	build(&badgrp, 512, 1536, 1, 0);
	build(&uncert, 128, 1024, 1, 1);
	build(&fewbad, 3072, 1024, 1, 2);    /* 32 of 3072 rows uncertified */
	build(&fewbad2, 1024, 3072, 1, 2);   /* 11 of 1024, three slices */
	/*
	 * CHARSIU_NPU_W4_GROUP_TAIL: group 1024 on a K it does not divide, the
	 * last group short (Qwen3-4B's 2560 and 9728). The last K slice is
	 * that group and carries its own step.
	 */
	setenv("CHARSIU_NPU_W4_GROUP_TAIL", "1", 1);
	build(&tail[0], 640, 2560, 1, 0);    /* 1024 + 1024 + 512 */
	build(&tail[1], 256, 9728, 1, 0);    /* nine slices + 512 */
	build(&tail[2], 384, 2560, 1, 0);    /* a group with tail[0] */
	build(&tail[3], 300, 1536, 1, 2);    /* 1024 + 512, ragged N, rows 5, 102, 199, 296 uncertified */
	unsetenv("CHARSIU_NPU_W4_GROUP_TAIL");
	for (unsigned i = 0; i < 4; i++)
		if (!tail[i].packed || tail[i].kgroup != 1024) {
			printf("  tail tensor %u: kgroup %llu, not a short last group of 1024\n",
			       i, (unsigned long long)tail[i].kgroup);
			return 1;
		}
	if (!qkv[2].packed || mixed[1].packed || !badgrp.packed || !uncert.packed) {
		printf("  the group tensors did not build at the widths asked\n");
		return 1;
	}

	for (unsigned ci = 0; ci < 2; ci++)
		for (unsigned fi = 0; fi < 2; fi++) {
			setenv("CHARSIU_NPU3588_CORES", cores[ci], 1);
			setenv("CHARSIU_NPU3588_CPU_FRAC", frac[fi], 1);
			printf("cores %s, CPU share %s\n", cores[ci], frac[fi]);
			r = npu3588_open();
			if (!r) {
				printf("  the backend would not open  FAIL\n");
				return 1;
			}
			for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
				one(r, &ts[s], 2, 1, 0);
				for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]); i++)
					if (shapes[s].n <= 4096 || ms[i] <= 8)
						one(r, &ts[s], ms[i], 0, 0);
			}
			{
				const struct npu_tensor *g3[3] = { &qkv[0], &qkv[1], &qkv[2] };
				const struct npu_tensor *g2[2] = { &gu[0], &gu[1] };
				const struct npu_tensor *gm[2] = { &mixed[0], &mixed[1] };
				const struct npu_tensor *gr[2] = { &mixed[1], &mixed[0] };

				grp(r, g3, 3, 2, 1, 7, "q,k,v");
				grp(r, g3, 3, 70, 0, 7, "q,k,v");
				grp(r, g2, 2, 2, 1, 3, "gate,up");
				grp(r, g2, 2, 70, 2, 3, "gate,up");
				grp(r, gm, 2, 2, 1, 3, "int4+int8");
				grp(r, gm, 2, 70, 0, 3, "int4+int8");
				grp(r, gr, 2, 9, 0, 3, "int8+int4");
				grp(r, gm, 2, 70, 2, 1, "int4+int8");
				grp(r, gr, 2, 9, 2, 1, "int8+int4");
			}
			one(r, &fewbad, 2, 1, 0);
			one(r, &fewbad, 70, 0, 0);
			one(r, &fewbad2, 2, 1, 0);
			one(r, &fewbad2, 9, 0, 0);
			{
				const struct npu_tensor *gb[2] = { &fewbad, &gu[0] };

				grp(r, gb, 2, 2, 1, 3, "fewbad,up");
				grp(r, gb, 2, 70, 2, 3, "fewbad,up");
			}
			for (unsigned i = 0; i < 4; i++) {
				one(r, &tail[i], 2, 1, 0);
				one(r, &tail[i], 9, 0, 0);
				one(r, &tail[i], 70, 0, 0);
			}
			{
				const struct npu_tensor *gt[2] = { &tail[0], &tail[2] };

				grp(r, gt, 2, 2, 1, 3, "tail 2560 pair");
				grp(r, gt, 2, 70, 2, 3, "tail 2560 pair");
			}
			one(r, &badgrp, 1, 1, 1);
			one(r, &uncert, 1, 1, 1);
			/* after two refusals the backend still answers */
			one(r, &ts[0], 1, 1, 0);
			npu3588_report(r);
			npu3588_close(r);
		}

	/*
	 * CHARSIU_NPU3588_W4_EO and _CPU_EARLY: the CPU's int4 rows by the
	 * even/odd kernel, and the submits as the pool's first item, one knob at
	 * a time and both, at shares up to 1, where no core has a channel and
	 * nothing is submitted. Every slice length the kernel's loops end on is
	 * here: 1024, 704 and a short 512; tests/w4_rows.c does the odd ones.
	 */
	{
		static const struct { const char *eo, *early, *f, *cores; } kn[] = {
			{ "1", "0", "0.35", "3" }, { "0", "1", "0.35", "3" },
			{ "1", "1", "0.35", "1" }, { "1", "1", "0.15", "3" },
			{ "1", "1", "0.6", "3" },  { "0", "0", "1", "3" },
			{ "1", "1", "1", "3" },
		};

		for (unsigned q = 0; q < sizeof(kn) / sizeof(kn[0]); q++) {
			const struct npu_tensor *g3[3] = { &qkv[0], &qkv[1], &qkv[2] };
			const struct npu_tensor *g2[2] = { &gu[0], &gu[1] };
			const struct npu_tensor *gm[2] = { &mixed[0], &mixed[1] };
			const struct npu_tensor *gb[2] = { &fewbad, &gu[0] };

			setenv("CHARSIU_NPU3588_W4_EO", kn[q].eo, 1);
			setenv("CHARSIU_NPU3588_CPU_EARLY", kn[q].early, 1);
			setenv("CHARSIU_NPU3588_CPU_FRAC", kn[q].f, 1);
			setenv("CHARSIU_NPU3588_CORES", kn[q].cores, 1);
			printf("W4_EO %s, CPU_EARLY %s, CPU share %s, cores %s\n",
			       kn[q].eo, kn[q].early, kn[q].f, kn[q].cores);
			r = npu3588_open();
			if (!r) {
				printf("  the backend would not open  FAIL\n");
				return 1;
			}
			for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
				one(r, &ts[s], 3, 1, 0);
			for (unsigned i = 0; i < 4; i++)
				one(r, &tail[i], 3, 1, 0);
			one(r, &fewbad2, 2, 1, 0);
			grp(r, g3, 3, 2, 1, 7, "q,k,v");
			grp(r, g2, 2, 2, 1, 3, "gate,up");
			grp(r, gm, 2, 2, 1, 3, "int4+int8");
			grp(r, gb, 2, 2, 1, 3, "fewbad,up");
			/* a speculation pass between decode calls stays the NPU's */
			grp(r, g2, 2, 4, 0, 3, "gate,up");
			one(r, &ts[0], 1, 1, 0);
			npu3588_report(r);
			npu3588_close(r);
		}
		unsetenv("CHARSIU_NPU3588_W4_EO");
		unsetenv("CHARSIU_NPU3588_CPU_EARLY");
		unsetenv("CHARSIU_NPU3588_CPU_FRAC");
	}

	/*
	 * CHARSIU_NPU3588_W4DIAG: the decode rows of every whole-sliced tensor
	 * (two slices, three, ten with a zero-padded last one) through the K
	 * diagonal, alone and as a group, and the same packs at m > 1 (sliced,
	 * the padded columns included). The CPU share is off in a diagonal
	 * round, so 0.35 also checks that the dn split does not leak into it.
	 */
	setenv("CHARSIU_NPU3588_W4DIAG", "1", 1);
	for (unsigned ci = 0; ci < 2; ci++)
		for (unsigned fi = 0; fi < 2; fi++) {
			const struct npu_tensor *gd[2] = { &ts[3], &fewbad2 };

			setenv("CHARSIU_NPU3588_CORES", cores[ci], 1);
			setenv("CHARSIU_NPU3588_CPU_FRAC", frac[fi], 1);
			printf("W4DIAG, cores %s, CPU share %s\n", cores[ci], frac[fi]);
			r = npu3588_open();
			if (!r) {
				printf("  the backend would not open  FAIL\n");
				return 1;
			}
			one(r, &ts[1], 2, 1, 0);
			one(r, &ts[3], 2, 1, 0);
			one(r, &fewbad2, 2, 1, 0);
			one(r, &tail[1], 2, 1, 0);
			one(r, &tail[3], 2, 1, 0);       /* 1536: padding a third, sliced */
			one(r, &tail[1], 9, 0, 0);
			one(r, &tail[1], 70, 0, 0);
			one(r, &ts[3], 65, 0, 0);
			grp(r, gd, 2, 2, 1, 3, "diag pair");
			grp(r, gd, 2, 70, 2, 3, "diag pair");
			npu3588_report(r);
			npu3588_close(r);
		}
	unsetenv("CHARSIU_NPU3588_W4DIAG");
	unsetenv("CHARSIU_NPU3588_CPU_FRAC");

	/*
	 * CHARSIU_NPU3588_W4_TOKENS / _HH: 128 tokens a batched job (256 nibble
	 * rows) at heights 1, 8 and 32; a 130-row matmul is two jobs, a 65-row
	 * one is one job of 132 rows, and a group goes through the same cube.
	 */
	{
		static const char *const hhs[] = { "1", "8", "32" };

		setenv("CHARSIU_NPU3588_W4_TOKENS", "128", 1);
		setenv("CHARSIU_NPU3588_CORES", "3", 1);
		for (unsigned hi = 0; hi < 3; hi++) {
			const struct npu_tensor *g2[2] = { &gu[0], &gu[1] };

			setenv("CHARSIU_NPU3588_W4_HH", hhs[hi], 1);
			printf("W4_TOKENS 128, W4_HH %s\n", hhs[hi]);
			r = npu3588_open();
			if (!r) {
				printf("  the backend would not open  FAIL\n");
				return 1;
			}
			one(r, &ts[3], 130, 0, 0);
			one(r, &ts[3], 65, 0, 0);
			one(r, &tail[1], 128, 0, 0);
			one(r, &ts[0], 2, 1, 0);
			grp(r, g2, 2, 130, 0, 3, "gate,up");
			npu3588_close(r);
		}
		unsetenv("CHARSIU_NPU3588_W4_TOKENS");
		unsetenv("CHARSIU_NPU3588_W4_HH");
	}

	/*
	 * npu3588_join_next: gate and up joined in the backend, synchronous
	 * and through the prompt pipeline's begin/end, one round and two, at 1
	 * and 3 cores; and the ragged-N pair (1000 channels, the last group of
	 * eight part padding). The reference is the same join of npu_matvec's
	 * rows, compared bit for bit.
	 */
	{
		static const char *const jc[] = { "1", "3", "3" };

		for (unsigned ci = 0; ci < 3; ci++) {
			const struct npu_tensor *g2[2] = { &gu[0], &gu[1] };
			const struct npu_tensor *gr2[2] = { &ts[5], &ts[5] };
			const struct npu_tensor *gbg[2] = { &fewbad, &gu[1] };
			const struct npu_tensor *gbu[2] = { &gu[0], &fewbad };
			const struct npu_tensor *gbb[2] = { &fewbad, &fewbad };

			setenv("CHARSIU_NPU3588_CORES", jc[ci], 1);
			/* the third pass joins after the sums (the outlier road) */
			setenv("CHARSIU_NPU3588_JOIN_INLINE", ci == 2 ? "0" : "1", 1);
			printf("join, cores %s, %s\n", jc[ci], ci == 2 ? "after the sums" : "in the sum items");
			r = npu3588_open();
			if (!r) {
				printf("  the backend would not open  FAIL\n");
				return 1;
			}
			g_join = join_silu;
			grp(r, g2, 2, 9, 0, 3, "gate,up join");
			grp(r, g2, 2, 130, 0, 3, "gate,up join");
			grp(r, g2, 2, 70, 2, 3, "gate,up join");
			grp(r, gr2, 2, 9, 0, 3, "ragged join");
			/*
			 * Uncertified channels in gate, in up, in both: the
			 * device has zero codes there and the CPU writes those
			 * Ys after the sums, so a join in the sum items would
			 * read the zero-code Y (Qwen3-1.7B blk.2.ffn_up).
			 */
			grp(r, gbg, 2, 9, 0, 3, "bad gate join");
			grp(r, gbu, 2, 9, 0, 3, "bad up join");
			grp(r, gbu, 2, 130, 0, 3, "bad up join");
			grp(r, gbb, 2, 9, 0, 3, "bad both join");
			grp(r, gbg, 2, 70, 2, 3, "bad gate join");
			grp(r, gbu, 2, 70, 2, 3, "bad up join");
			g_join = NULL;
			/* no join asked: a plain group after a joined one */
			grp(r, g2, 2, 9, 0, 3, "gate,up");
			npu3588_report(r);
			npu3588_close(r);
		}
		unsetenv("CHARSIU_NPU3588_JOIN_INLINE");
	}

	/* the layout knobs are int8's: an int4 round keeps the probe's cube */
	setenv("CHARSIU_NPU3588_CORES", "3", 1);
	setenv("CHARSIU_NPU3588_LAYOUT", "h", 1);
	setenv("CHARSIU_NPU3588_DECODE_H", "4", 1);
	printf("cores 3, LAYOUT=h DECODE_H=4\n");
	r = npu3588_open();
	one(r, &ts[3], 1, 1, 0);
	one(r, &ts[3], 65, 0, 0);
	npu3588_close(r);
	unsetenv("CHARSIU_NPU3588_LAYOUT");
	unsetenv("CHARSIU_NPU3588_DECODE_H");

	/* the knob off: every int4 tensor is refused (and the backend opens only without W4V) */
	unsetenv("CHARSIU_NPU3588_W4");
	printf("CHARSIU_NPU3588_W4 unset\n");
	r = npu3588_open();
	if (!r) {
		printf("  the backend would not open  FAIL\n");
		return 1;
	}
	one(r, &ts[0], 1, 1, 1);
	one(r, &ts[0], 8, 0, 1);
	one(r, &mixed[1], 1, 1, 0);
	npu3588_close(r);
	setenv("CHARSIU_NPU_W4V", "1", 1);
	r = npu3588_open();
	printf("  W4V=1 without CHARSIU_NPU3588_W4: the backend %s  %s\n",
	       r ? "opened" : "stays shut", r ? "FAIL" : "ok");
	if (r) {
		fails++;
		npu3588_close(r);
	}
	unsetenv("CHARSIU_NPU_W4V");

	printf("npu3588_w4_host: %s (%d failure%s)\n", fails ? "FAIL" : "PASS", fails,
	       fails == 1 ? "" : "s");
	return fails ? 1 : 0;
}
