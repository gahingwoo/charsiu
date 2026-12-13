// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * charsiu_act_q1 against the scalar loop it replaced, byte for byte.
 *
 * The scalar loop is copied here as it was (lrintf from libm, the amax with
 * `av > amax`), and the library's charsiu_act_q1 (the NEON form on an arm64
 * build) must give the same d1 bits and the same codes for every vector:
 * random ones at every length the model has and odd ones, values on exact
 * half steps (the ties lrintf and vcvtn must break the same way), NaN,
 * infinities, zeros, denormals, a negative maximum, and a vector of one
 * repeated value. A deliberately different rounding (vcvta, ties away) is
 * also run and must differ on the half-step vectors, so the tie check can
 * fail.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_llm.h"

static void ref_q1(const float *x, int n, int nb, int8_t *q, float *d1)
{
	float amax = 0.0f, d, id;

	for (int i = 0; i < n; i++) {
		float av = x[i] < 0.0f ? -x[i] : x[i];

		if (av > amax)
			amax = av;
	}
	d = amax / 127.0f;
	id = d != 0.0f ? 1.0f / d : 0.0f;
	*d1 = d;
	for (int i = 0; i < nb * 32; i++) {
		int v = i < n ? (int)lrintf(x[i] * id) : 0;

		if (v > 127) v = 127;
		if (v < -127) v = -127;
		q[i] = (int8_t)v;
	}
}

/* the same with ties away from zero: must lose on half steps */
static void away_q1(const float *x, int n, int nb, int8_t *q)
{
	float amax = 0.0f, d, id;

	for (int i = 0; i < n; i++)
		if (fabsf(x[i]) > amax)
			amax = fabsf(x[i]);
	d = amax / 127.0f;
	id = d != 0.0f ? 1.0f / d : 0.0f;
	for (int i = 0; i < nb * 32; i++) {
		int v = i < n ? (int)roundf(x[i] * id) : 0;

		if (v > 127) v = 127;
		if (v < -127) v = -127;
		q[i] = (int8_t)v;
	}
}

static uint32_t xs = 0x9e3779b9u;

static float frand(void)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return ((float)(xs >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

static int fails, cases;

static int one(const float *x, int n, const char *what)
{
	int nb = (n + 31) / 32;
	int8_t *q = malloc((size_t)nb * 32), *r = malloc((size_t)nb * 32);
	float rd;
	struct charsiu_act a;
	int bad;

	memset(&a, 0, sizeof(a));
	memset(q, 0x55, (size_t)nb * 32);
	a.f = x;
	a.n = n;
	a.nb = nb;
	a.q1 = q;
	a.npu_ok = 1;
	charsiu_act_q1(&a);
	ref_q1(x, n, nb, r, &rd);
	bad = memcmp(q, r, (size_t)nb * 32) != 0 || memcmp(&a.d1, &rd, sizeof(rd)) != 0;
	cases++;
	if (bad) {
		printf("  %-28s n=%-5d DIFFERENT\n", what, n);
		fails++;
	}
	free(q);
	free(r);
	return bad;
}

int main(void)
{
	static const int lens[] = { 1, 3, 4, 7, 8, 9, 31, 32, 33, 100, 896, 1000, 1024,
				    2048, 3072, 4096, 6144, 8192, 151 };
	float *x = malloc(8192 * sizeof(float));
	int8_t *q1 = malloc(8192), *q2 = malloc(8192);
	float d;
	unsigned ties_differ = 0;

	for (unsigned l = 0; l < sizeof(lens) / sizeof(lens[0]); l++) {
		int n = lens[l];

		for (int rep = 0; rep < 50; rep++) {
			float sc = rep % 5 == 0 ? 1e-3f : rep % 5 == 1 ? 40.0f : 1.0f;

			for (int i = 0; i < n; i++)
				x[i] = frand() * sc;
			one(x, n, "random");
		}
		/* half steps: amax 127 gives id 1, so k + 0.5 is a tie */
		for (int i = 0; i < n; i++)
			x[i] = (float)((int)(frand() * 120)) + 0.5f;
		x[0] = 127.0f;
		one(x, n, "half steps");
		{
			int nb = (n + 31) / 32;

			ref_q1(x, n, nb, (int8_t *)q1, &d);
			away_q1(x, n, nb, (int8_t *)q2);
			ties_differ += memcmp(q1, q2, (size_t)nb * 32) != 0;
		}
		for (int i = 0; i < n; i++)
			x[i] = frand();
		x[n / 2] = NAN;
		one(x, n, "a NaN");
		x[n / 2] = INFINITY;
		one(x, n, "an infinity");
		x[n / 2] = -INFINITY;
		one(x, n, "minus infinity");
		for (int i = 0; i < n; i++)
			x[i] = 0.0f;
		one(x, n, "zeros");
		x[n - 1] = -0.0f;
		one(x, n, "zeros and a minus zero");
		for (int i = 0; i < n; i++)
			x[i] = frand() * 1e-39f;
		one(x, n, "denormals");
		for (int i = 0; i < n; i++)
			x[i] = frand() * 1e-36f;
		one(x, n, "tiny normals");
		for (int i = 0; i < n; i++)
			x[i] = frand();
		x[n - 1] = -3.0f;
		one(x, n, "a negative maximum");
		for (int i = 0; i < n; i++)
			x[i] = 0.3f;
		one(x, n, "one value");
	}
	printf("act_q1_neon: %d of %d vectors differ from the scalar loop; ties away "
	       "from zero differ on %u of %zu half-step vectors\n", fails, cases,
	       ties_differ, sizeof(lens) / sizeof(lens[0]));
	if (fails || ties_differ < 10) {
		printf("act_q1_neon: FAILED\n");
		return 1;
	}
	printf("act_q1_neon: charsiu_act_q1 gives the scalar loop's bits\n");
	return 0;
}
