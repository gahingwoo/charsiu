// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 int8 arm (Mesa's program, int8 in and out) on the desk, at every
 * shape tools/rk3588_gemm_test runs on the board: the control w = h = 4, then
 * w = 1 at h = 1, 2, 3, 4, 8, 16, 32, h = 1 at the same widths, and h = 4 at
 * w = 1, 2, 3, 4. K = 256, N = 64, as the board run.
 *
 * 1. CNA_DMA_CON2 AGAINST MESA. fill_task keeps the input surface stride in
 *    an int, line_stride * (h / 4 - 1) in float, and CNA_DMA_CON2_SURF_STRIDE
 *    masks it to 28 bits. That is restated here, independent of the emitter,
 *    and every program's CON2 must equal it. The first RK3588 board run wrote
 *    0 below four rows and computed every h < 4 shape wrong.
 *
 * 2. A MODEL OF THE CNA'S READ, then the requantiser. The input is read
 *    where the stream says: CNA_FEATURE_DATA_ADDR, a line of CON1 * 4 bytes
 *    and a 16-channel surface of (CON2 + CON1) * 16 bytes, CON2 sign
 *    extended. A read past rk3588_input_bytes is a failure (that is the
 *    w = 16, h = 1 job that hung the core on the board). The int8 result is
 *    requantised with the stream's DPU_OUT_CVT fields, written at the
 *    stream's DPU_DST_SURF_STRIDE, unpacked with rk3588_unpack_output and
 *    must EQUAL the CPU's requantised sum. The requantiser's rounding is
 *    this model's own on both sides, so this holds the layout and the
 *    strides, not the DPU's arithmetic; that is the board's question.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_rk3588.h"

#define K 256
#define N 64
#define WORDS 512

static uint32_t xs = 0x9e3779b9u;

static int rnd(int lo, int hi)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return lo + (int)(xs % (unsigned)(hi - lo + 1));
}

/* the last write to reg, which is the one in force at op_en */
static int reg_of(const uint64_t *w, size_t n, unsigned reg, uint32_t *v)
{
	int found = 0;

	for (size_t i = 0; i < n; i++)
		if ((w[i] & 0xffff) == reg && (w[i] >> 48)) {
			*v = (uint32_t)(w[i] >> 16);
			found = 1;
		}
	return found;
}

/* Mesa's fill_task, the input_channels_real > 1 branch, then the 28-bit field */
static uint32_t mesa_surf_stride(unsigned w, unsigned h)
{
	int line = (int)(w * 16 / 4);
	int surf = (int)((float)line * (((float)h / 4) - 1));

	return (uint32_t)surf & 0x0fffffffu;
}

static int8_t requant(int64_t acc, unsigned scale, unsigned shm1, int32_t off)
{
	long q = lround((double)acc * scale / (double)(1ull << shm1)) + off;

	return (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
}

/* returns 0 pass, 1 fail; prints one line */
static int run(unsigned w, unsigned h)
{
	struct rk3588_mm mm = {
		.w = w, .h = h, .k = K, .n = N,
		.input_zp = 0x80, .weight_zp = 0x80, .output_zp = 0x80,
		.input_scale = 1.0f, .weight_scale = 1.0f,
		.input_addr = 0x10000000u, .weight_addr = 0x20000000u,
		.bias_addr = 0x30000000u, .output_addr = 0x40000000u,
	};
	unsigned m = w * h;
	size_t in_len = rk3588_input_bytes(&mm), out_len = rk3588_output_bytes(&mm);
	uint8_t *A = malloc((size_t)m * K), *B = malloc((size_t)N * K);
	uint8_t *in = calloc(1, in_len), *wt = calloc(1, rk3588_weight_bytes(&mm));
	int32_t *bias = calloc(1, rk3588_bias_bytes(&mm));
	int8_t *out = malloc(out_len);
	uint8_t *C = malloc((size_t)m * N), *R = malloc((size_t)m * N);
	uint64_t words[WORDS];
	uint32_t con1 = 0, con2 = 0, dsurf = 0, scale = 0, shm1 = 0, off = 0, size0 = 0;
	size_t nw, line, surf, last;
	unsigned bad = 0;
	int rc = 1;

	mm.output_scale = exp2f(roundf(log2f(21.0f * sqrtf((float)K) / 40.0f)));
	printf("  w=%-3u h=%-3u ", w, h);
	if (!A || !B || !in || !wt || !bias || !out || !C || !R) {
		printf("out of memory\n");
		goto done;
	}
	for (size_t i = 0; i < (size_t)m * K; i++) A[i] = (uint8_t)(0x80 + rnd(-8, 7));
	for (size_t i = 0; i < (size_t)N * K; i++) B[i] = (uint8_t)(0x80 + rnd(-8, 7));
	rk3588_pack_input(&mm, A, in);
	rk3588_pack_weights(&mm, B, wt);
	rk3588_fill_bias(&mm, B, NULL, bias);
	memset(out, 0x5a, out_len);

	nw = rk3588_emit_matmul(&mm, words, WORDS);
	if (!nw || !reg_of(words, nw, 0x107c, &con1) || !reg_of(words, nw, 0x1080, &con2) ||
	    !reg_of(words, nw, 0x4024, &dsurf) || !reg_of(words, nw, 0x4084, &scale) ||
	    !reg_of(words, nw, 0x4088, &shm1) || !reg_of(words, nw, 0x4080, &off) ||
	    !reg_of(words, nw, 0x1020, &size0)) {
		printf("FAIL: no program, or a register missing from it\n");
		goto done;
	}
	if (con2 != mesa_surf_stride(w, h)) {
		printf("FAIL: CNA_DMA_CON2 0x%07x, Mesa's 0x%07x\n", con2, mesa_surf_stride(w, h));
		goto done;
	}
	if (size0 != ((w << 16) | h)) {
		printf("FAIL: CNA_DATA_SIZE0 is not w, h\n");
		goto done;
	}
	line = (size_t)con1 * 4;
	{
		int64_t s = ((int64_t)(int32_t)(con2 << 4) >> 4) + con1;

		if (s <= 0) {
			printf("FAIL: a surface step of %lld\n", (long long)s);
			goto done;
		}
		surf = (size_t)s * 16;
	}
	/* the last byte the CNA reads */
	last = (size_t)(K / 16 - 1) * surf + (h - 1) * line + (w - 1) * 16 + 15;
	if (last >= in_len) {
		printf("FAIL: the CNA reads byte %zu of a %zu byte input\n", last, in_len);
		goto done;
	}
	for (unsigned y = 0; y < h; y++)
		for (unsigned x = 0; x < w; x++)
			for (unsigned o = 0; o < N; o++) {
				const int8_t *b = (const int8_t *)wt;
				int64_t acc = bias[o];

				for (unsigned c = 0; c < K; c++)
					acc += (int8_t)in[(c / 16) * surf + y * line + x * 16 + c % 16] *
					       b[((o / 32) * (K / 32) + c / 32) * 1024 + (o % 32) * 32 + c % 32];
				out[(size_t)(o / 16) * (dsurf >> 4) * 16 + ((size_t)y * w + x) * 16 + o % 16] =
					requant(acc, scale, shm1, (int32_t)off);
			}
	rk3588_unpack_output(&mm, (const uint8_t *)out, C);

	for (unsigned r = 0; r < m; r++)
		for (unsigned o = 0; o < N; o++) {
			int64_t acc = 0;

			for (unsigned i = 0; i < K; i++)
				acc += ((int)A[(size_t)r * K + i] - 0x80) * ((int)B[(size_t)o * K + i] - 0x80);
			R[(size_t)r * N + o] = (uint8_t)(requant(acc, scale, shm1, (int32_t)off) + 0x80);
		}
	for (size_t i = 0; i < (size_t)m * N; i++)
		bad += C[i] != R[i];
	if (bad) {
		printf("FAIL: %u of %u values differ\n", bad, m * N);
		goto done;
	}
	printf("ok   CON2 0x%07x, %u values equal\n", con2, m * N);
	rc = 0;
done:
	free(A); free(B); free(in); free(wt); free(bias); free(out); free(C); free(R);
	return rc;
}

int main(void)
{
	static const unsigned ms[] = { 1, 2, 3, 4, 8, 16, 32 };
	int fails = 0;

	printf("rk3588 int8 arm, K=%u N=%u, the board's shapes\n", K, N);
	fails += run(4, 4);
	for (unsigned i = 0; i < 7; i++)
		fails += run(1, ms[i]);
	for (unsigned i = 0; i < 7; i++)
		fails += run(ms[i], 1);
	for (unsigned i = 0; i < 4; i++)
		fails += run(ms[i], 4);
	/* the helper itself, at the values Mesa writes */
	if (rk3588_surf_stride(1, 1) != 0x0ffffffdu || rk3588_surf_stride(16, 1) != 0x0fffffd0u ||
	    rk3588_surf_stride(1, 4) != 0 || rk3588_surf_stride(1, 32) != 28) {
		printf("  FAIL: rk3588_surf_stride\n");
		fails++;
	}
	printf("%s\n", fails ? "FAIL" : "PASS");
	return fails ? 1 : 0;
}
