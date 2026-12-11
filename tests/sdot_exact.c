// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * The SDOT q4_0 / q8_0 / q6_K matvec (gguf.c, CHARSIU_CPU_SDOT) against the scalar
 * kernel's expression, memcmp on the outputs.
 *
 * The reference is the portable kernel written out here: an exact int32 block
 * sum, the half scale converted in software, and s = s + ((d_w * d_a) * sum)
 * in block order. Every kernel in gguf.c that is not SDOT computes exactly
 * that, so equal bits here are equal bits to the old path. Row counts 1..9
 * from odd starts cover the four-row body and every tail; scales include
 * zero, subnormal halves and the largest finite ones.
 *
 *   sdot_exact               the check; prints which kernel ran
 *   sdot_exact --bench R K N time one R x K q4_0 matvec N times (one thread);
 *                            run it with CHARSIU_CPU_SDOT=0 and =1 for the A/B
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu_llm.h"

#define Q4_0 2
#define Q8_0 8
#define Q6_K 14

static uint64_t rng = 0x9e3779b97f4a7c15ull;

static uint32_t rnd(void)
{
	rng ^= rng << 13;
	rng ^= rng >> 7;
	rng ^= rng << 17;
	return (uint32_t)(rng >> 16);
}

static float h2f_sw(uint16_t h)
{
	uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f;
	uint32_t m = h & 0x3ff, bits;
	float f;

	if (e == 0) {
		if (m == 0) {
			bits = s;
		} else {
			e = 1;
			while (!(m & 0x400)) {
				m <<= 1;
				e--;
			}
			m &= 0x3ff;
			bits = s | ((e + 127 - 15) << 23) | (m << 13);
		}
	} else {
		bits = s | ((e + 127 - 15) << 23) | (m << 13);
	}
	memcpy(&f, &bits, 4);
	return f;
}

static uint16_t rnd_half(void)
{
	uint32_t k = rnd() % 64;

	if (k == 0)
		return 0;
	if (k == 1)
		return (uint16_t)(rnd() & 0x83ff);      /* subnormal */
	if (k == 2)
		return (uint16_t)(0x7bff | (rnd() & 0x8000));  /* max finite */
	/* exponents 1..30, either sign */
	return (uint16_t)((rnd() & 0x8000) | ((1 + rnd() % 30) << 10) |
			  (rnd() & 0x3ff));
}

static float ref_row(uint32_t type, const uint8_t *row, const struct charsiu_act *a,
		     uint64_t nb)
{
	float s = 0.0f;

	for (uint64_t i = 0; i < nb; i++) {
		const int8_t *x = a->q + i * 32;
		int32_t t = 0;
		uint16_t d;

		if (type == Q4_0) {
			const uint8_t *b = row + i * 18;

			memcpy(&d, b, 2);
			for (unsigned j = 0; j < 16; j++) {
				t += ((b[2 + j] & 0x0f) - 8) * x[j];
				t += ((b[2 + j] >> 4) - 8) * x[j + 16];
			}
		} else {
			const uint8_t *b = row + i * 34;

			memcpy(&d, b, 2);
			for (unsigned j = 0; j < 32; j++)
				t += (int8_t)b[2 + j] * x[j];
		}
		s += h2f_sw(d) * a->d[i] * (float)t;
	}
	return s;
}

/* q6_K: the portable dotq_q6_K's expression, sixteen-weight runs in its order */
static float ref_row_q6_K(const uint8_t *row, const struct charsiu_act *a,
			  uint64_t nb)
{
	float s = 0.0f;

	for (uint64_t i = 0; i < nb; i++) {
		const uint8_t *b = row + i * 210;
		uint16_t dh;
		float d;

		memcpy(&dh, b + 208, 2);
		d = h2f_sw(dh);
		for (unsigned n = 0; n < 2; n++) {
			const uint8_t *ql = b + n * 64;
			const uint8_t *qh = b + 128 + n * 32;
			const int8_t *sc = (const int8_t *)b + 192 + n * 8;
			const int8_t *xq = a->q + i * 256 + n * 128;
			const float *xd = a->d + i * 8 + n * 4;

			for (unsigned g = 0; g < 2; g++) {
				int32_t t[4] = { 0, 0, 0, 0 };

				for (unsigned j = 0; j < 16; j++) {
					unsigned l = g * 16 + j;

					t[0] += (((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) - 32) * xq[l];
					t[1] += (((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32) * xq[32 + l];
					t[2] += (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32) * xq[64 + l];
					t[3] += (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32) * xq[96 + l];
				}
				for (unsigned k = 0; k < 4; k++)
					s += d * (float)sc[g + 2 * k] * xd[k] * (float)t[k];
			}
		}
	}
	return s;
}

static uint8_t *make_weights(uint32_t type, uint64_t rows, uint64_t k)
{
	unsigned bs = type == Q4_0 ? 18 : type == Q8_0 ? 34 : 210;
	uint64_t nb = k / (type == Q6_K ? 256 : 32);
	unsigned dof = type == Q6_K ? 208 : 0;
	uint8_t *w = malloc(rows * nb * bs);

	for (uint64_t i = 0; i < rows * nb; i++) {
		uint16_t d = rnd_half();

		for (unsigned j = 0; j < bs; j++)
			w[i * bs + j] = (uint8_t)rnd();
		memcpy(w + i * bs + dof, &d, 2);
	}
	return w;
}

static int check(uint32_t type, uint64_t rows, uint64_t k)
{
	struct gguf_tensor t;
	struct charsiu_act a;
	float *x = malloc(k * sizeof(float));
	float *y = malloc(rows * sizeof(float));
	int bad = 0;

	memset(&t, 0, sizeof(t));
	t.type = type;
	t.ne[0] = k;
	t.ne[1] = rows;
	t.data = make_weights(type, rows, k);
	for (uint64_t i = 0; i < k; i++)
		x[i] = ((float)(rnd() % 20001) - 10000.0f) / 997.0f *
		       (rnd() % 97 == 0 ? 50.0f : 1.0f);
	charsiu_act_alloc(&a, (int)k);
	charsiu_act_set(&a, x, (int)k);
	charsiu_act_blocks(&a);

	for (uint64_t r0 = 0; r0 < rows; r0 += 3) {
		for (uint64_t n = 1; n <= 9 && r0 + n <= rows; n++) {
			memset(y, 0xff, rows * sizeof(float));
			gguf_matvec(&t, &a, y, r0, n);
			for (uint64_t r = r0; r < r0 + n; r++) {
				const uint8_t *row = (const uint8_t *)t.data +
					(type == Q6_K ? r * (k / 256) * 210 :
					 r * (k / 32) * (type == Q4_0 ? 18 : 34));
				float want = type == Q6_K ?
					ref_row_q6_K(row, &a, k / 256) :
					ref_row(type, row, &a, k / 32);

				if (memcmp(&want, &y[r], 4)) {
					if (bad < 5)
						printf("  %s k=%llu row %llu (r0 %llu n %llu): %a want %a\n",
						       type == Q4_0 ? "q4_0" : type == Q8_0 ? "q8_0" : "q6_K",
						       (unsigned long long)k,
						       (unsigned long long)r,
						       (unsigned long long)r0,
						       (unsigned long long)n, y[r], want);
					bad++;
				}
			}
		}
	}
	charsiu_act_free(&a);
	free((void *)t.data);
	free(x);
	free(y);
	return bad;
}

static double now(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int bench(uint64_t rows, uint64_t k, int n)
{
	struct gguf_tensor t;
	struct charsiu_act a;
	float *x = malloc(k * sizeof(float));
	float *y = malloc(rows * sizeof(float));
	double best = 1e9, sum = 0;

	memset(&t, 0, sizeof(t));
	t.type = Q4_0;
	t.ne[0] = k;
	t.ne[1] = rows;
	t.data = make_weights(Q4_0, rows, k);
	for (uint64_t i = 0; i < k; i++)
		x[i] = ((float)(rnd() % 20001) - 10000.0f) / 997.0f;
	charsiu_act_alloc(&a, (int)k);
	charsiu_act_set(&a, x, (int)k);
	charsiu_act_blocks(&a);
	for (int i = 0; i < n; i++) {
		double t0 = now(), dt;

		gguf_matvec(&t, &a, y, 0, rows);
		dt = now() - t0;
		sum += dt;
		if (dt < best)
			best = dt;
	}
	printf("q4_0 %llux%llu sdot=%d: min %.1f us, mean %.1f us, %.2f GB/s at min\n",
	       (unsigned long long)rows, (unsigned long long)k,
	       charsiu_cpu_sdot(), best * 1e6, sum / n * 1e6,
	       (double)rows * (k / 32) * 18 / best / 1e9);
	return 0;
}

int main(int argc, char **argv)
{
	static const uint64_t ks[] = { 32, 64, 96, 1024, 3072 };
	int bad = 0;

	if (argc == 5 && !strcmp(argv[1], "--bench"))
		return bench(strtoull(argv[2], NULL, 0), strtoull(argv[3], NULL, 0),
			     atoi(argv[4]));

	for (unsigned i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
		bad += check(Q4_0, 37, ks[i]);
		bad += check(Q8_0, 37, ks[i]);
	}
	bad += check(Q6_K, 37, 256);
	bad += check(Q6_K, 37, 1024);
	bad += check(Q6_K, 37, 3072);
	printf("sdot_exact: kernel %s, %d differing outputs\n",
	       charsiu_cpu_sdot() ? "SDOT" : "scalar (no dotprod or CHARSIU_CPU_SDOT=0)",
	       bad);
	return bad != 0;
}
