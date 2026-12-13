// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * charsiu_act_blocks against the scalar loop, byte for byte.
 *
 * The scalar loop is copied here as it was (lrintf from libm per element,
 * the amax with `av > amax`, the sum in element order), and the library's
 * charsiu_act_blocks (whole blocks take act_amax and act_codes on an arm64
 * build) must give the same codes, the same scale bits and the same block
 * sum bits for every vector: random ones at the model's lengths and ragged
 * ones, exact half steps, NaN, infinities, zeros, a minus zero, denormals,
 * tiny normals, a negative maximum, one repeated value, and blocks whose
 * scales differ by many orders of magnitude.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_llm.h"

static void ref_blocks(const float *x, int n, int nb, int8_t *q, float *dd,
		       float *bs)
{
	for (int i = 0; i < nb; i++) {
		int base = i * 32;
		float amax = 0.0f, sum = 0.0f, d, id;

		for (int j = 0; j < 32; j++) {
			float v = base + j < n ? x[base + j] : 0.0f;
			float av = v < 0.0f ? -v : v;

			if (av > amax)
				amax = av;
			sum += v;
		}
		d = amax / 127.0f;
		id = d != 0.0f ? 1.0f / d : 0.0f;
		dd[i] = d;
		bs[i] = sum;
		for (int j = 0; j < 32; j++) {
			float v = base + j < n ? x[base + j] : 0.0f;

			q[base + j] = (int8_t)lrintf(v * id);
		}
	}
}

static uint32_t xs = 0x2545f491u;

static float frand(void)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return ((float)(xs >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

static int fails, cases;

static void one(const float *x, int n, const char *what)
{
	int nb = (n + 31) / 32;
	int8_t *r = malloc((size_t)nb * 32);
	float *rd = malloc((size_t)nb * sizeof(float));
	float *rb = malloc((size_t)nb * sizeof(float));
	struct charsiu_act a;
	int bad;

	if (charsiu_act_alloc(&a, n)) {
		printf("act_blocks_neon: out of memory\n");
		exit(1);
	}
	memset(a.q, 0x55, (size_t)nb * 32);
	a.f = x;
	a.n = n;
	a.nb = nb;
	a.quantised = 0;
	charsiu_act_blocks(&a);
	ref_blocks(x, n, nb, r, rd, rb);
	bad = memcmp(a.q, r, (size_t)nb * 32) != 0 ||
	      memcmp(a.d, rd, (size_t)nb * sizeof(float)) != 0 ||
	      memcmp(a.bs, rb, (size_t)nb * sizeof(float)) != 0;
	cases++;
	if (bad) {
		printf("  %-28s n=%-5d DIFFERENT\n", what, n);
		fails++;
	}
	charsiu_act_free(&a);
	free(r);
	free(rd);
	free(rb);
}

int main(void)
{
	static const int lens[] = { 1, 7, 31, 32, 33, 63, 64, 100, 896, 1000,
				    1024, 2048, 3072, 4096, 6144, 8192, 151 };
	float *x = malloc(8192 * sizeof(float));

	for (unsigned l = 0; l < sizeof(lens) / sizeof(lens[0]); l++) {
		int n = lens[l];

		for (int rep = 0; rep < 50; rep++) {
			float sc = rep % 5 == 0 ? 1e-3f : rep % 5 == 1 ? 40.0f : 1.0f;

			for (int i = 0; i < n; i++)
				x[i] = frand() * sc;
			one(x, n, "random");
		}
		/* every block's amax 127 gives id 1, so k + 0.5 is a tie */
		for (int i = 0; i < n; i++)
			x[i] = (float)((int)(frand() * 120)) + 0.5f;
		for (int i = 0; i < n; i += 32)
			x[i] = 127.0f;
		one(x, n, "half steps");
		for (int i = 0; i < n; i++)
			x[i] = frand() * powf(10.0f, (float)((i / 32) % 13 - 6));
		one(x, n, "block scales 1e-6..1e6");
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
		for (int i = 0; i < n; i++)
			x[i] = frand() * 3e38f;
		one(x, n, "near the float maximum");
	}
	printf("act_blocks_neon: %d of %d vectors differ from the scalar loop\n",
	       fails, cases);
	if (fails) {
		printf("act_blocks_neon: FAILED\n");
		return 1;
	}
	printf("act_blocks_neon: charsiu_act_blocks gives the scalar loop's bits\n");
	return 0;
}
