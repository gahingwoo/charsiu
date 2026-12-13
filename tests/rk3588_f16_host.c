// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 fp16 arm (rk3588_mm.f16) on the desk: pack A and B, emit the
 * program, run it in the simulator with every address taken from the
 * stream, unpack, and hold every output to an fp32 sum of the same halves in
 * the same order, bit for bit. Also the shapes the emitter must refuse.
 * The simulator's layouts are rocket-userspace's index math; that the
 * program is theirs is tools/rk3588_rku_diff.sh --f16; that the silicon
 * agrees is rk3588_gemm_test --f16 on a board.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_npu3588.h"
#include "charsiu_rk3588.h"

#define IN_IOVA  0x10000000u
#define W_IOVA   0x20000000u
#define OUT_IOVA 0x30000000u

struct bufs {
	uint8_t *in, *wt, *out;
	size_t nin, nwt, nout;
};

static void *resolve(void *ctx, uint32_t iova, size_t len, int write)
{
	struct bufs *b = ctx;

	if (!write && iova >= IN_IOVA && iova - IN_IOVA + len <= b->nin)
		return b->in + (iova - IN_IOVA);
	if (!write && iova >= W_IOVA && iova - W_IOVA + len <= b->nwt)
		return b->wt + (iova - W_IOVA);
	if (write && iova >= OUT_IOVA && iova - OUT_IOVA + len <= b->nout)
		return b->out + (iova - OUT_IOVA);
	return NULL;
}

static uint16_t rnd_half(unsigned *s)
{
	/* a finite half in [-2, 2): sign, exponent 0..15 (biased), any mantissa */
	*s = *s * 1103515245u + 12345u;
	return (uint16_t)(((*s >> 16) & 0x8000) | ((((*s >> 8) % 16) & 0x1f) << 10) | (*s & 0x3ff));
}

static float h2f(uint16_t h)
{
	__fp16 f;

	memcpy(&f, &h, sizeof(f));
	return (float)f;
}

static int one(unsigned m, unsigned k, unsigned n, unsigned *seed)
{
	struct rk3588_mm mm = { 0 };
	struct bufs b;
	uint16_t *A, *B;
	int32_t *C;
	uint64_t words[512];
	size_t nw;
	const char *why = NULL;
	int bad = 0;

	mm.w = 1; mm.h = m; mm.k = k; mm.n = n; mm.f16 = 1;
	mm.input_addr = IN_IOVA; mm.weight_addr = W_IOVA; mm.output_addr = OUT_IOVA;
	if (!rk3588_f16_fits(&mm))
		return 0;
	A = malloc((size_t)m * k * 2);
	B = malloc((size_t)n * k * 2);
	C = malloc((size_t)m * n * 4);
	b.nin = rk3588_f16_input_bytes(&mm);
	b.nwt = rk3588_f16_weight_bytes(&mm);
	b.nout = rk3588_f16_output_bytes(&mm);
	b.in = malloc(b.nin); b.wt = malloc(b.nwt); b.out = calloc(1, b.nout);
	for (size_t i = 0; i < (size_t)m * k; i++)
		A[i] = rnd_half(seed);
	for (size_t i = 0; i < (size_t)n * k; i++)
		B[i] = rnd_half(seed);
	rk3588_pack_input_f16(&mm, A, (uint16_t *)b.in);
	rk3588_pack_weights_f16(&mm, B, (uint16_t *)b.wt);
	nw = rk3588_emit_matmul(&mm, words, 512);
	if (!nw || rk3588_sim_task(words, nw, resolve, &b, &why)) {
		printf("  M %u K %u N %u: %s\n", m, k, n, nw ? why : "the emitter refused a shape that fits");
		bad = 1;
		goto out;
	}
	rk3588_unpack_output_i32(&mm, (const int32_t *)b.out, C);
	for (unsigned y = 0; y < m && !bad; y++)
		for (unsigned o = 0; o < n; o++) {
			float want = 0.0f, got;

			for (unsigned c = 0; c < k; c++)
				want += h2f(A[(size_t)y * k + c]) * h2f(B[(size_t)o * k + c]);
			memcpy(&got, &C[(size_t)y * n + o], sizeof(got));
			if (memcmp(&got, &want, sizeof(got))) {
				printf("  M %u K %u N %u: row %u channel %u %g, want %g\n",
				       m, k, n, y, o, got, want);
				bad = 1;
				break;
			}
		}
out:
	free(A); free(B); free(C); free(b.in); free(b.wt); free(b.out);
	return bad;
}

int main(void)
{
	static const unsigned ms[] = { 4, 8, 12, 16, 64, 160, 164 };
	static const unsigned ks[] = { 32, 64, 128, 256, 512 };
	static const unsigned ns[] = { 16, 48, 128, 160, 512 };
	unsigned seed = 1, fails = 0, ran = 0;
	struct rk3588_mm r = { .w = 1, .f16 = 1 };
	uint64_t words[512];

	for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]); i++)
		for (unsigned j = 0; j < sizeof(ks) / sizeof(ks[0]); j++)
			for (unsigned l = 0; l < sizeof(ns) / sizeof(ns[0]); l++) {
				struct rk3588_mm t = { .w = 1, .h = ms[i], .k = ks[j], .n = ns[l], .f16 = 1 };

				ran += rk3588_f16_fits(&t);
				fails += one(ms[i], ks[j], ns[l], &seed);
			}
	/* refusals: M not a multiple of 4, K of 32, N of 16, and too big for the CBUF */
	{
		static const unsigned bad[][3] = {
			{ 1, 128, 128 }, { 6, 128, 128 }, { 4, 100, 128 }, { 4, 128, 40 },
			{ 1024, 512, 512 },
		};

		for (unsigned i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
			r.h = bad[i][0]; r.k = bad[i][1]; r.n = bad[i][2];
			if (rk3588_emit_matmul(&r, words, 512)) {
				printf("  M %u K %u N %u: emitted, should be refused\n", r.h, r.k, r.n);
				fails++;
			}
		}
	}
	printf("rk3588_f16_host: %u shapes run, %u failures\n", ran, fails);
	return fails != 0;
}
