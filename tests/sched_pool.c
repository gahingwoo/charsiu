// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * THE REAL POOL UNDER WHATEVER SPLIT THE ENVIRONMENT PICKS: every item of
 * every job taken exactly once, every range on its grain, then the median
 * time of a job of equal items. tests/sched_pool.sh runs it as the fixed
 * dynamic split and as CHARSIU_SCHED=1, both under CHARSIU_SCHED_SLOW (some
 * CPUs made slower, the desk being homogeneous), and compares.
 *
 *   sched_pool [THREADS [REPS]]     (0 threads: the pool's own default)
 *
 * SCHED_POOL_THREADS_ONLY=1 prints how many threads the pool started with
 * and stops (tests/sched_cap.sh).
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu_llm.h"

static unsigned *g_count;
static unsigned g_grain, g_bad;
static uint64_t g_n;

static void cover_fn(void *ctx, uint64_t r0, uint64_t n)
{
	(void)ctx;
	if (r0 % g_grain || (n % g_grain && r0 + n != g_n))
		__atomic_fetch_add(&g_bad, 1, __ATOMIC_RELAXED);
	for (uint64_t i = r0; i < r0 + n; i++)
		__atomic_fetch_add(&g_count[i], 1, __ATOMIC_RELAXED);
}

/* a fixed amount of arithmetic an item, so a slow CPU is slower at it */
static volatile double g_sink[4096];

static void work_fn(void *ctx, uint64_t r0, uint64_t n)
{
	(void)ctx;
	for (uint64_t i = r0; i < r0 + n; i++) {
		double a = (double)i;

		for (int k = 0; k < 600; k++)
			a = a * 1.0000001 + 0.5;
		g_sink[i & 4095] = a;
	}
}

static double now_us(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static int cmp(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

int main(int argc, char **argv)
{
	static const uint64_t ns[] = { 1, 2, 7, 64, 333, 1000, 4099 };
	static const unsigned gs[] = { 1, 2, 4 };
	int t = argc > 1 ? atoi(argv[1]) : 0, reps = argc > 2 ? atoi(argv[2]) : 300;
	unsigned jobs = 0;
	double *d;

	charsiu_threads_start(t);
	t = charsiu_threads();
	if (getenv("SCHED_POOL_THREADS_ONLY")) {
		printf("%d\n", t);
		return 0;
	}
	g_count = calloc(4099, sizeof(*g_count));
	for (int r = 0; r < 20; r++)
		for (unsigned a = 0; a < sizeof(ns) / sizeof(ns[0]); a++)
			for (unsigned b = 0; b < sizeof(gs) / sizeof(gs[0]); b++) {
				g_n = ns[a];
				g_grain = gs[b];
				memset(g_count, 0, g_n * sizeof(*g_count));
				charsiu_parallel_for_grain(cover_fn, NULL, g_n, g_grain);
				for (uint64_t i = 0; i < g_n; i++)
					if (g_count[i] != 1) {
						fprintf(stderr, "sched_pool: FAIL n %llu grain %u: "
							"item %llu taken %u times\n",
							(unsigned long long)g_n, g_grain,
							(unsigned long long)i, g_count[i]);
						return 1;
					}
				jobs++;
			}
	if (g_bad) {
		fprintf(stderr, "sched_pool: FAIL %u ranges off their grain\n", g_bad);
		return 1;
	}
	d = calloc((size_t)reps, sizeof(*d));
	for (int r = 0; r < 30; r++)
		charsiu_parallel_for(work_fn, NULL, 2048);
	for (int r = 0; r < reps; r++) {
		double t0 = now_us();

		charsiu_parallel_for(work_fn, NULL, 2048);
		d[r] = now_us() - t0;
	}
	qsort(d, (size_t)reps, sizeof(*d), cmp);
	printf("sched_pool: %d threads, %u jobs covered exactly once on their grain; "
	       "2048 equal items: p50 %.0f us, p10 %.0f, p90 %.0f\n", t, jobs, d[reps / 2],
	       d[reps / 10], d[reps * 9 / 10]);
	free(d);
	free(g_count);
	return 0;
}
