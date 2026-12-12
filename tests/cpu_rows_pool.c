// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * THE CPU SHARE CUT ACROSS THE POOL WRITES THE SAME BITS AS ONE THREAD.
 *
 * npudev.c's CPU share of a split int4 projection (CHARSIU_NPU_CPU_FRAC) now
 * runs charsiu_cpu_rows_w4 over ranges of rows on the thread pool
 * (CHARSIU_NPU_CPU_POOL, default on). The claim that makes that safe is that a
 * row's sum depends on nothing but the row. This checks it the way the pool
 * would break it: every shape is computed once over [0, nc) and then again in
 * ranges cut at random places, and also by real threads each taking items of
 * eight rows off a shared counter, and the outputs are compared with memcmp.
 * The whole-range call is checked against a double precision reference too,
 * so a kernel that is consistently wrong cannot pass by agreeing with itself.
 *
 * Shapes: odd and even k, groups that do and do not divide k, a ragged last
 * group, one row, a share that is not a multiple of the grain, and the real
 * K of the RK3576 models (1024, 2048, 3072, 6144 at groups of 1024).
 */

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/cpurows.h"

static uint64_t rng = 0x9e3779b97f4a7c15ull;

static uint32_t rnd(void)
{
	rng ^= rng << 13;
	rng ^= rng >> 7;
	rng ^= rng << 17;
	return (uint32_t)(rng >> 16);
}

static float frnd(void)
{
	return ((float)(rnd() % 20001) - 10000.0f) / 10000.0f;
}

struct shape {
	unsigned n_npu, nc;
	uint64_t k, grp;
};

struct thr {
	const uint8_t *cq;
	const float *sc, *af;
	float *y;
	const struct shape *s;
	atomic_uint *next;
};

static void *worker(void *p)
{
	struct thr *t = p;

	for (;;) {
		unsigned r0 = atomic_fetch_add(t->next, 8u);
		unsigned r1;

		if (r0 >= t->s->nc)
			return NULL;
		r1 = r0 + 8u < t->s->nc ? r0 + 8u : t->s->nc;
		charsiu_cpu_rows_w4(t->cq, t->sc, t->s->k, t->s->grp,
				    t->s->n_npu, r0, r1, t->af, t->y);
	}
}

static int one(const struct shape *s)
{
	uint64_t ngrp = (s->k + s->grp - 1) / s->grp;
	size_t per = ((size_t)s->k + 1) / 2;
	unsigned n = s->n_npu + s->nc;
	uint8_t *cq = malloc((size_t)s->nc * per);
	float *sc = malloc((size_t)n * ngrp * sizeof(float));
	float *af = malloc((size_t)s->k * sizeof(float));
	float *y0 = calloc(n, sizeof(float));
	float *y1 = calloc(n, sizeof(float));
	float *y2 = calloc(n, sizeof(float));
	double worst = 0.0;
	int bad = 0;

	for (size_t i = 0; i < (size_t)s->nc * per; i++)
		cq[i] = (uint8_t)rnd();
	for (size_t i = 0; i < (size_t)n * ngrp; i++)
		sc[i] = 0.001f + (float)(rnd() % 1000) / 50000.0f;
	for (uint64_t i = 0; i < s->k; i++)
		af[i] = frnd();

	/* one call over every row */
	charsiu_cpu_rows_w4(cq, sc, s->k, s->grp, s->n_npu, 0, s->nc, af, y0);

	/* random cuts, ascending, as the pool's chunked takes would make */
	for (unsigned r = 0; r < s->nc;) {
		unsigned len = 1 + rnd() % 23;
		unsigned z = r + len < s->nc ? r + len : s->nc;

		charsiu_cpu_rows_w4(cq, sc, s->k, s->grp, s->n_npu, r, z, af, y1);
		r = z;
	}

	/* four threads off one counter */
	{
		pthread_t th[4];
		struct thr t[4];
		atomic_uint next = 0;

		for (int i = 0; i < 4; i++) {
			t[i] = (struct thr){ cq, sc, af, y2, s, &next };
			pthread_create(&th[i], NULL, worker, &t[i]);
		}
		for (int i = 0; i < 4; i++)
			pthread_join(th[i], NULL);
	}

	if (memcmp(y0, y1, n * sizeof(float)) ||
	    memcmp(y0, y2, n * sizeof(float))) {
		fprintf(stderr, "cpu_rows_pool: k %llu grp %llu nc %u: a cut "
			"changed the bits\n", (unsigned long long)s->k,
			(unsigned long long)s->grp, s->nc);
		bad = 1;
	}
	/* the rows the NPU owns are not touched */
	for (unsigned c = 0; c < s->n_npu; c++)
		if (y0[c] != 0.0f || y1[c] != 0.0f || y2[c] != 0.0f) {
			fprintf(stderr, "cpu_rows_pool: wrote NPU row %u\n", c);
			bad = 1;
			break;
		}
	/* and the sum is the sum */
	for (unsigned r = 0; r < s->nc; r++) {
		double ref = 0.0, mag = 0.0, err;

		for (uint64_t i = 0; i < s->k; i++) {
			uint8_t b = cq[(size_t)r * per + i / 2];
			int v = (i & 1) ? (b >> 4) : (b & 0xf);
			double w = (double)(v >= 8 ? v - 16 : v)
				 * sc[(size_t)(s->n_npu + r) * ngrp + i / s->grp];

			ref += w * af[i];
			mag += fabs(w * af[i]);
		}
		err = fabs((double)y0[s->n_npu + r] - ref) / (mag + 1e-30);
		if (err > worst)
			worst = err;
	}
	if (worst > 1e-5) {
		fprintf(stderr, "cpu_rows_pool: k %llu grp %llu: %.3g relative "
			"to the reference\n", (unsigned long long)s->k,
			(unsigned long long)s->grp, worst);
		bad = 1;
	}
	free(cq); free(sc); free(af); free(y0); free(y1); free(y2);
	return bad;
}

int main(void)
{
	static const struct shape sh[] = {
		{ 0, 1, 32, 32 },
		{ 16, 7, 34, 17 },        /* odd groups: the scalar step */
		{ 64, 13, 33, 33 },       /* odd k, one group */
		{ 48, 9, 100, 32 },       /* ragged last group */
		{ 1024, 205, 1024, 1024 },
		{ 1984, 64, 2048, 1024 },
		{ 2944, 128, 3072, 1024 },
		{ 1536, 517, 6144, 1024 },
		{ 960, 63, 1024, 128 },
	};
	int bad = 0;

	for (size_t i = 0; i < sizeof(sh) / sizeof(sh[0]); i++)
		bad |= one(&sh[i]);
	if (!bad)
		printf("cpu_rows_pool: %zu shapes, ranges and 4 threads "
		       "bit identical to one call\n", sizeof(sh) / sizeof(sh[0]));
	return bad;
}
