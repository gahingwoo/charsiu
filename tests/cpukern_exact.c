// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * The repacked q4_0 / q8_0 / q6_K kernels (src/cpukern.c) against the scalar
 * kernel's expression written out here, memcmp on the outputs.
 *
 * For every layout this CPU can run (both on a core with SDOT, unless
 * CHARSIU_CPU_SDOT=0 leaves only the other): row counts that are and are not
 * multiples of four, every range start with lengths 1..9 and to the end,
 * widths that fill a 64-byte scale header and widths that do not. Nothing
 * outside the range asked for may change. The weights include the extreme
 * codes against activations of +-127 everywhere, which is where a 16-bit
 * accumulator would wrap.
 *
 * THE TEST MUST BE ABLE TO FAIL: it ends by flipping one bit of the repacked
 * copy and requiring a difference.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../src/cpukern.h"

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

static float half(uint16_t h)
{
	uint32_t e = h >> 10 & 0x1f, m = h & 0x3ff;
	float f = e ? (float)(m | 0x400) : (float)m;

	for (int i = (int)(e ? e : 1) - 25; i < 0; i++)
		f *= 0.5f;
	for (int i = (int)e - 25; i > 0; i--)
		f *= 2.0f;
	return h >> 15 ? -f : f;
}

static uint16_t rnd_half(void)
{
	switch (rnd() % 64) {
	case 0: return 0;
	case 1: return (uint16_t)(rnd() & 0x83ff);              /* subnormal */
	case 2: return (uint16_t)(0x7bff | (rnd() & 0x8000));   /* the largest */
	}
	return (uint16_t)((rnd() & 0x8000) | (1 + rnd() % 30) << 10 | (rnd() & 0x3ff));
}

static unsigned block(uint32_t type)
{
	return type == Q4_0 ? 18 : type == Q8_0 ? 34 : 210;
}

static float ref_row(uint32_t type, const uint8_t *row, const struct charsiu_act *a,
		     uint64_t k)
{
	float s = 0.0f;
	uint16_t d;

	if (type == Q6_K) {
		for (uint64_t i = 0; i < k / 256; i++) {
			const uint8_t *b = row + i * 210;

			memcpy(&d, b + 208, 2);
			for (unsigned o = 0; o < 16; o++) {
				unsigned n = o / 8, g = o / 4 % 2, t = o % 4;
				const int8_t *x = a->q + i * 256 + n * 128 + t * 32 + g * 16;
				int32_t sum = 0;

				for (unsigned c = 0; c < 16; c++) {
					unsigned l = b[n * 64 + (t & 1) * 32 + g * 16 + c];
					unsigned h = b[128 + n * 32 + g * 16 + c];

					l = t < 2 ? l & 0xf : l >> 4;
					sum += ((int)(l | (h >> (2 * t) & 3) << 4) - 32) * x[c];
				}
				s += half(d) * (float)(int8_t)b[192 + n * 8 + g + 2 * t] *
				     a->d[i * 8 + n * 4 + t] * (float)sum;
			}
		}
		return s;
	}
	for (uint64_t i = 0; i < k / 32; i++) {
		const uint8_t *b = row + i * block(type);
		const int8_t *x = a->q + i * 32;
		int32_t sum = 0;

		memcpy(&d, b, 2);
		for (unsigned c = 0; c < 32; c++)
			sum += x[c] * (type == Q8_0 ? (int8_t)b[2 + c] :
				       (c < 16 ? b[2 + c] & 0xf : b[c - 14] >> 4) - 8);
		s += half(d) * a->d[i] * (float)sum;
	}
	return s;
}

/*
 * mode 0 random, 1 every code at its lowest, 2 at its highest, 3 random codes
 * under one scale (a scale of 2^15 beside one of 2^-14 hides a code's change)
 */
static uint8_t *weights(uint32_t type, uint64_t rows, uint64_t k, int mode)
{
	unsigned bs = block(type), dof = type == Q6_K ? 208 : 0;
	uint64_t nb = rows * (k / (type == Q6_K ? 256 : 32));
	uint8_t *w = malloc(nb * bs);

	for (uint64_t i = 0; i < nb; i++) {
		uint16_t d = mode == 3 ? 0x3c00 : rnd_half();

		for (unsigned j = 0; j < bs; j++)
			w[i * bs + j] = mode == 0 || mode == 3 ? (uint8_t)rnd() :
				mode == 1 ? (type == Q8_0 ? 0x80 : 0) :
				(type == Q8_0 ? 0x7f : 0xff);
		if (type == Q6_K && mode == 3)
			memset(w + i * bs + 192, 1, 16);
		memcpy(w + i * bs + dof, &d, 2);
	}
	return w;
}

static int same(const float *a, const float *b, uint64_t n)
{
	return !memcmp(a, b, n * sizeof(float));
}

static unsigned long compared, four[3];
static int blind;       /* kernels that did not see a flipped bit */

static int check(enum cpukern_layout lay, uint32_t type, uint64_t rows, uint64_t k,
		 int mode, int want_diff)
{
	struct gguf_tensor t;
	struct charsiu_act a;
	struct cpukern ck;
	float *x = malloc(k * sizeof(float)), *y = malloc(rows * sizeof(float));
	float *ref = malloc(rows * sizeof(float)), *blank = malloc(rows * sizeof(float));
	uint64_t rs = k / (type == Q6_K ? 256 : 32) * block(type);
	size_t sz;
	void *buf = NULL;
	int bad = 0;

	memset(&t, 0, sizeof(t));
	t.type = type;
	t.ne[0] = k;
	t.ne[1] = rows;
	t.nbytes = rows * rs;
	t.data = weights(type, rows, k, mode);
	for (uint64_t i = 0; i < k; i++)
		x[i] = mode == 1 || mode == 2 ? (rnd() & 1 || mode == 2 ? 3.0f : -3.0f) :
			((float)(rnd() % 20001) - 10000.0f) / 997.0f *
			(rnd() % 97 == 0 ? 50.0f : 1.0f);
	charsiu_act_alloc(&a, (int)k);
	charsiu_act_set(&a, x, (int)k);
	charsiu_act_blocks(&a);
	for (uint64_t r = 0; r < rows; r++)
		ref[r] = ref_row(type, (const uint8_t *)t.data + r * rs, &a, k);
	memset(blank, 0xa5, rows * sizeof(float));

	sz = cpukern_size(&t);
	if (!sz || posix_memalign(&buf, 64, sz + 64)) {
		printf("  no kernel for type %u %llux%llu\n", type,
		       (unsigned long long)rows, (unsigned long long)k);
		return 1;
	}
	memset(buf, 0x5a, sz + 64);
	cpukern_init(&ck, &t, lay, buf);
	/* the packing itself cut in two, the second part first */
	cpukern_pack(&ck, rows / 4 / 2, rows / 4 - rows / 4 / 2);
	cpukern_pack(&ck, 0, rows / 4 / 2);
	for (unsigned i = 0; i < 64; i++)
		bad += ((uint8_t *)buf)[sz + i] != 0x5a;
	if (bad)
		printf("  the packing wrote past its size\n");
	if (want_diff)
		((uint8_t *)buf)[sz - 1] ^= 0x10;
	/* ...which the kernels for four activations must see as well */
	if (want_diff && type != Q6_K) {
		struct charsiu_act af[4] = { a, a, a, a };
		float *yf = malloc(4 * rows * sizeof(float));
		int was = cpukern_gemm(-1);

		for (int g = 0; g < 3; g++) {
			cpukern_gemm(g);
			cpukern_rows_m(&ck, af, 4, yf, rows, 0, rows);
			for (unsigned j = 0; j < 4; j++)
				if (same(yf + j * rows, ref, rows)) {
					printf("  a flipped bit was not seen by gemm %d\n", g);
					blind++;
				}
		}
		cpukern_gemm(was);
		free(yf);
	}

	for (uint64_t r0 = 0; r0 < rows; r0++)
		for (uint64_t n = 0; n <= 10; n++) {
			uint64_t m = n == 10 ? rows - r0 : n;

			if (r0 + m > rows)
				continue;
			memcpy(y, blank, rows * sizeof(float));
			cpukern_rows(&ck, &a, y, r0, m);
			compared += m;
			if (same(y + r0, ref + r0, m) && same(y, blank, r0) &&
			    same(y + r0 + m, blank, rows - r0 - m))
				continue;
			if (!want_diff && bad < 5)
				printf("  layout %d type %u %llux%llu mode %d rows %llu+%llu differ\n",
				       lay, type, (unsigned long long)rows,
				       (unsigned long long)k, mode,
				       (unsigned long long)r0, (unsigned long long)m);
			bad++;
		}
	/* m activations at once against one at a time, m past the fours */
	if (!want_diff) {
		static const unsigned ms[] = { 1, 3, 4, 5, 8, 11 };
		struct charsiu_act am[11];
		float *xm = malloc(11 * k * sizeof(float));
		float *ym = malloc(12 * (rows + 3) * sizeof(float)), *one = malloc(rows * sizeof(float));

		for (uint64_t i = 0; i < 11 * k; i++)
			xm[i] = mode ? (i / k % 3 ? 3.0f : -3.0f) : ((float)(rnd() % 20001) - 10000.0f) / 997.0f;
		for (unsigned j = 0; j < 11; j++) {
			charsiu_act_alloc(&am[j], (int)k);
			charsiu_act_set(&am[j], xm + j * k, (int)k);
			charsiu_act_blocks(&am[j]);
		}
		for (unsigned q = 0; q < 3 * sizeof(ms) / sizeof(ms[0]); q++)
			for (uint64_t r0 = 0; r0 < rows; r0 += 1 + r0 / 2) {
				uint64_t n = rows - r0 > 9 && q % 2 ? 9 : rows - r0;
				int wrong = 0, gemm = (int)q / 6, was = cpukern_gemm(-1);

				memset(ym, 0xa5, 12 * (rows + 3) * sizeof(float));
				cpukern_gemm(gemm);
				cpukern_rows_m(&ck, am, ms[q % 6], ym, rows + 3, r0, n);
				cpukern_gemm(was);
				four[gemm] += ms[q % 6] / 4 * 4 * n;
				for (unsigned j = 0; j < 12; j++) {
					const float *yj = ym + j * (rows + 3);

					memset(one, 0xa5, rows * sizeof(float));
					for (uint64_t r = r0; j < ms[q % 6] && r < r0 + n; r++)
						one[r] = ref_row(type, (const uint8_t *)t.data + r * rs, &am[j], k);
					wrong |= !same(yj, one, rows);
				}
				compared += n * ms[q % 6];
				if (wrong && bad++ < 5)
					printf("  layout %d type %u %llux%llu mode %d gemm %d: %u at once, rows %llu+%llu differ\n",
					       lay, type, (unsigned long long)rows, (unsigned long long)k,
					       mode, gemm, ms[q % 6], (unsigned long long)r0, (unsigned long long)n);
			}
		for (unsigned j = 0; j < 11; j++)
			charsiu_act_free(&am[j]);
		free(xm); free(ym); free(one);
	}
	charsiu_act_free(&a);
	free((void *)t.data);
	free(buf);
	free(x); free(y); free(ref); free(blank);
	return bad;
}

/*
 * cpukern_get's own bookkeeping: the same copy for the same tensor, none
 * while memory is short, and cpukern_room giving all of it back.
 */
static int check_store(void)
{
	struct gguf_tensor t;
	const struct cpukern *k;
	size_t bytes;
	unsigned n;
	double ms;
	int bad = 0;

	memset(&t, 0, sizeof(t));
	t.type = Q4_0;
	t.ne[0] = 64;
	t.ne[1] = 16;
	t.nbytes = 16 * 36;
	t.data = weights(Q4_0, 16, 64, 0);
	setenv("CHARSIU_MEM_AVAIL_MB", "100", 1);
	bad += cpukern_get(&t, CPUKERN_NOW) != NULL;
	cpukern_forget(t.data, t.nbytes);
	setenv("CHARSIU_MEM_AVAIL_MB", "4000", 1);
	/* the thread: what it finished is handed out, what it did not is earned */
	{
		const struct gguf_tensor *list[2] = { &t, &t };
		float y[16], z[16];
		struct charsiu_act a;
		float x[64];

		for (int i = 0; i < 64; i++)
			x[i] = (float)(i % 13) - 6.0f;
		charsiu_act_alloc(&a, 64);
		charsiu_act_set(&a, x, 64);
		charsiu_act_blocks(&a);
		cpukern_background(list, 2);
		for (int i = 0; i < 2000 && !(k = cpukern_get(&t, 2)); i++)
			usleep(1000);
		bad += !k;
		if (k)
			cpukern_rows(k, &a, y, 0, 16);
		gguf_matvec(&t, &a, z, 0, 16);
		bad += memcmp(y, z, sizeof(z)) != 0;
		cpukern_forget(t.data, t.nbytes);
		/* stopped at once: the tensor is still to be had */
		cpukern_background(list, 1);
		cpukern_settle();
		for (int i = 0; i < 2000 && !(k = cpukern_get(&t, CPUKERN_NOW)); i++)
			usleep(1000);
		bad += !k;
		if (k)
			cpukern_rows(k, &a, y, 0, 16);
		bad += memcmp(y, z, sizeof(z)) != 0;
		cpukern_forget(t.data, t.nbytes);
		charsiu_act_free(&a);
	}
	/* q4_0 earns it with a prompt of 16 or with 32 single tokens */
	bad += cpukern_get(&t, 8) != NULL || cpukern_have(&t) != NULL;
	for (n = 0; n < 31; n++)
		bad += cpukern_get(&t, 1) != NULL;
	bad += cpukern_get(&t, 1) == NULL || cpukern_have(&t) == NULL;
	cpukern_forget(t.data, t.nbytes);
	bad += cpukern_get(&t, 15) != NULL || cpukern_get(&t, 16) == NULL;
	cpukern_forget(t.data, t.nbytes);
	k = cpukern_get(&t, CPUKERN_NOW);
	bad += !k || cpukern_get(&t, CPUKERN_NOW) != k;
	cpukern_stats(&bytes, &n, &ms);
	bad += n != 1 || bytes != cpukern_size(&t);
	cpukern_room(64u << 20);
	bad += cpukern_get(&t, CPUKERN_NOW) != k;
	setenv("CHARSIU_MEM_AVAIL_MB", "100", 1);
	cpukern_room(64u << 20);
	setenv("CHARSIU_MEM_AVAIL_MB", "4000", 1);
	bad += cpukern_get(&t, CPUKERN_NOW) != NULL;
	cpukern_stats(&bytes, &n, &ms);
	bad += n != 0 || bytes != 0;
	free((void *)t.data);
	printf("cpukern_get and cpukern_room: %s\n", bad ? "FAIL" : "ok");
	return bad;
}

int main(void)
{
	static const uint64_t ks[] = { 32, 64, 224, 256, 288, 480, 512, 1024, 3072 };
	static const uint64_t rs[] = { 4, 5, 7, 8, 11, 37 };
	static const uint32_t ty[] = { Q4_0, Q8_0, Q6_K };
	int bad = 0, ran = 0;

	if (cpukern_cpu_layout() == CPUKERN_NONE) {
		printf("cpukern: no vector kernels in this build, nothing to check\n");
		return 0;
	}
	for (int lay = CPUKERN_DOT; lay <= CPUKERN_MULL; lay++) {
		int here = 0;

		if (lay == CPUKERN_DOT && !charsiu_cpu_sdot())
			continue;
		for (unsigned t = 0; t < 3; t++) {
			for (unsigned i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
				if (ty[t] == Q6_K && ks[i] % 256)
					continue;
				for (unsigned j = 0; j < sizeof(rs) / sizeof(rs[0]); j++)
					here += check(lay, ty[t], rs[j], ks[i], 0, 0);
				here += check(lay, ty[t], 6, ks[i], 1, 0);
				here += check(lay, ty[t], 6, ks[i], 2, 0);
			}
			if (!check(lay, ty[t], 8, 256, 3, 1)) {
				printf("  a flipped bit in type %u was not seen\n", ty[t]);
				here++;
			}
		}
		printf("cpukern %s: %s\n", lay == CPUKERN_DOT ? "4x4 SDOT" : "4x8 SMLAL",
		       here ? "FAIL" : "same bits as the scalar reference");
		bad += here;
		ran++;
	}
	bad += blind;
	printf("cpukern four at once: %lu rows by the old kernels, %lu by gemm 1, %lu by gemm 2\n",
	       four[0], four[1], four[2]);
	bad += check_store();
	printf("cpukern: %d layouts, %lu rows compared, %s\n", ran, compared,
	       bad ? "FAIL" : "ok");
	return bad || !ran;
}
