// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * One sampled token over a row of N logits, timed: the old llama_sample
 * (charsiu_sample_sorted, the whole row sorted) against
 * charsiu_sample_nucleus (only what the nucleus can reach sorted). Prints the
 * median of REPS calls of each and whether every call drew the same token
 * with the same rng state after it.
 *
 *   sample_bench [N [REPS [TEMP [TOP_P]]]]   default 151936 50 0.7 0.9
 *
 * The row is logit-like: a normal body with a few dozen tokens far above it.
 * Pin it the way the decode runs (taskset -c 4-7 on an RK3588).
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../src/samplerow.h"

static double now_us(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static int cmpd(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

static uint64_t st = 0x9e3779b97f4a7c15ull;

static double urand(void)
{
	st ^= st << 13; st ^= st >> 7; st ^= st << 17;
	return (double)(st >> 11) / 9007199254740992.0;
}

int main(int argc, char **argv)
{
	uint32_t n = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 0) : 151936;
	unsigned reps = argc > 2 ? (unsigned)strtoul(argv[2], NULL, 0) : 50;
	float temp = argc > 3 ? (float)atof(argv[3]) : 0.7f;
	float top_p = argc > 4 ? (float)atof(argv[4]) : 0.9f;
	float *y = malloc((size_t)n * sizeof(*y));
	double *t[2];
	unsigned differ = 0;
	uint64_t ra = 42, rb = 42;

	if (!y || !n || !reps)
		return 2;
	t[0] = malloc(reps * sizeof(double));
	t[1] = malloc(reps * sizeof(double));
	for (uint32_t i = 0; i < n; i++) {
		double u = urand() + 1e-12, v = urand();

		y[i] = (float)(2.5 * sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v));
	}
	for (int k = 0; k < 40; k++)
		y[(uint32_t)(urand() * n)] = 10.0f + 4.0f * (float)urand();
	for (unsigned r = 0; r < reps; r++) {
		double t0 = now_us();
		int32_t a = charsiu_sample_sorted(y, n, temp, top_p, &ra);
		double t1 = now_us();
		int32_t b = charsiu_sample_nucleus(y, n, temp, top_p, &rb);
		double t2 = now_us();

		t[0][r] = t1 - t0;
		t[1][r] = t2 - t1;
		if (a != b || ra != rb)
			differ++;
	}
	qsort(t[0], reps, sizeof(double), cmpd);
	qsort(t[1], reps, sizeof(double), cmpd);
	printf("sample_bench: n %u temp %g top_p %g  sorted (old)  median %9.1f us  min %9.1f us\n",
	       n, (double)temp, (double)top_p, t[0][reps / 2], t[0][0]);
	printf("sample_bench: n %u temp %g top_p %g  nucleus (now) median %9.1f us  min %9.1f us\n",
	       n, (double)temp, (double)top_p, t[1][reps / 2], t[1][0]);
	printf("sample_bench: %s (%u of %u draws differ)\n",
	       differ ? "DIFFER" : "every draw the same token and rng", differ, reps);
	free(y);
	free(t[0]);
	free(t[1]);
	return differ ? 1 : 0;
}
