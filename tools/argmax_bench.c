// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The greedy argmax over one row of N logits, timed: the loop llama_argmax
 * was (`y[i] > y[best]`, a load through the index the last compare chose),
 * that loop with the best value in a register, and charsiu_argmax_f32.
 * Prints the median of REPS calls of each and whether the three agree.
 *
 *   argmax_bench [N [REPS]]      default 151936 (Qwen3's vocabulary), 500
 *
 * The row is int8-dequant-like (many equal values), so ties are exercised
 * as the head produces them. Pin it the way the decode runs (taskset -c 4-7
 * on an RK3588) for the number that matters.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../src/argmaxrow.h"

static double now_us(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static int32_t __attribute__((noinline)) chain(const float *y, uint32_t n)
{
	int32_t best = 0;

	for (uint32_t i = 1; i < n; i++)
		if (y[i] > y[best])
			best = (int32_t)i;
	return best;
}

static int32_t __attribute__((noinline)) reg(const float *y, uint32_t n)
{
	return charsiu_argmax_f32_scalar(y, n);
}

static int32_t __attribute__((noinline)) vec(const float *y, uint32_t n)
{
	return charsiu_argmax_f32(y, n);
}

static int cmpd(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

int main(int argc, char **argv)
{
	uint32_t n = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 0) : 151936;
	unsigned reps = argc > 2 ? (unsigned)strtoul(argv[2], NULL, 0) : 500;
	int32_t (*fn[3])(const float *, uint32_t) = { chain, reg, vec };
	static const char *name[3] = { "chain (old llama_argmax)", "register", "vector (now)" };
	float *y = malloc((size_t)n * sizeof(*y));
	double *t = malloc(reps * sizeof(*t));
	int32_t got[3];
	uint64_t s = 0x9e3779b97f4a7c15ull;

	if (!y || !t || !n || !reps)
		return 1;
	for (uint32_t i = 0; i < n; i++) {
		s ^= s << 13; s ^= s >> 7; s ^= s << 17;
		y[i] = (float)((int)((s >> 40) % 2001) - 1000) * 0.0173f;
	}
	for (int f = 0; f < 3; f++) {
		for (unsigned r = 0; r < reps; r++) {
			double t0 = now_us();

			got[f] = fn[f](y, n);
			t[r] = now_us() - t0;
		}
		qsort(t, reps, sizeof(*t), cmpd);
		printf("argmax_bench: n %u  %-26s median %8.1f us  min %8.1f us  index %d\n",
		       n, name[f], t[reps / 2], t[0], got[f]);
	}
	printf("argmax_bench: %s\n", got[0] == got[1] && got[1] == got[2]
	       ? "all three agree" : "THEY DISAGREE");
	return !(got[0] == got[1] && got[1] == got[2]);
}
