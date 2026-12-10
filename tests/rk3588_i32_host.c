// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The host half of the RK3588 int32 arm, with no NPU.
 *
 * 1. THE LAYOUTS against rocket-userspace's. The i32 program is theirs
 *    (tools/rk3588_rku_diff.sh holds the registers equal), so the bytes it
 *    reads and writes must be in their places too. Their positions
 *    (src/rocket_cube.h, MIT, The rocket-userspace authors) are restated here:
 *      input   cube_pos(M, 16, c, h)        = ((c/16)*M + h)*16 + c%16
 *      weights tile_pos(K, 32, 32, n, k)    = ((n/32)*K + (k/32)*32)*32 + (n%32)*32 + k%32
 *      output  cube_pos(M, 4, n, h), int32
 *    at w = 1, the layout they run. rk3588_pack_input, rk3588_pack_weights and
 *    rk3588_unpack_output_i32 must agree with every one of them.
 *
 * 2. A SIMULATED NPU through the tiles. Each tile's program is emitted, its
 *    output address read back out of the stream (DPU_DST_BASE_ADDR) and its
 *    weight address (CNA_DCOMP_ADDR0), and the tile's int32 results are
 *    computed FROM THE PACKED BYTES at those addresses and written where the
 *    DPU would write them. The one buffer is then unpacked and must EQUAL the
 *    CPU's sum over the logical K, K padded on the host. That holds the tile
 *    offsets, the padding and the unpack to one another; it says nothing
 *    about the hardware, which is the board's question.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_rk3588.h"

static uint32_t xs = 0x2545f491u;

static int rnd(void)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return (int)(xs % 256u) - 128;
}

static size_t cube_pos(size_t H, size_t g, size_t c, size_t h)
{
	return ((c / g) * H + h) * g + c % g;
}

static size_t tile_pos(size_t klen, size_t ng, size_t kg, size_t n, size_t k)
{
	return ((n / ng) * klen + (k / kg) * kg) * ng + (n % ng) * kg + k % kg;
}

/* the value a write to `reg` in the stream carries, or ~0 */
static uint32_t reg_of(const uint64_t *w, size_t n, unsigned reg)
{
	for (size_t i = 0; i < n; i++)
		if ((w[i] & 0xffff) == reg && (w[i] >> 48))
			return (uint32_t)(w[i] >> 16);
	return ~0u;
}

#define BASE_IN  0x10000000u
#define BASE_W   0x20000000u
#define BASE_OUT 0x30000000u

static int one(unsigned m, unsigned k, unsigned n)
{
	struct rk3588_mm mm = {
		.w = 1, .h = m, .n = n, .out_i32 = 1, .in_slack = 1,
		.input_addr = BASE_IN, .weight_addr = BASE_W, .output_addr = BASE_OUT,
	};
	unsigned kp = (k + 31) / 32 * 32, count;
	struct rk3588_tile t[256];
	size_t wbytes = 0, cells = (size_t)m * n, bad = 0, lay = 0;
	uint8_t *A = malloc((size_t)m * k), *B = malloc((size_t)n * k);
	uint8_t *Ap = malloc((size_t)m * kp), *Bp = malloc((size_t)n * kp);
	uint8_t *in = NULL, *wt = NULL;
	int32_t *out = NULL, *C = malloc(cells * 4), *R = malloc(cells * 4);
	static uint64_t words[1024];

	for (size_t i = 0; i < (size_t)m * k; i++) A[i] = (uint8_t)(0x80 + rnd());
	for (size_t i = 0; i < (size_t)n * k; i++) B[i] = (uint8_t)(0x80 + rnd());
	rk3588_pad_k(A, m, k, kp, 0x80, Ap);
	rk3588_pad_k(B, n, k, kp, 0x80, Bp);
	mm.k = kp;
	count = rk3588_plan_tiles(&mm, 0, t, 256, &wbytes);
	if (!count) {
		printf("  M=%-3u K=%-5u N=%-5u no tiling fits\n", m, k, n);
		return 1;
	}
	in = calloc(1, rk3588_input_bytes(&mm));
	wt = calloc(1, wbytes);
	out = calloc(1, rk3588_output_bytes(&mm));
	rk3588_pack_input(&mm, Ap, in);
	rk3588_pack_weights_tiled(&mm, t, count, Bp, wt);

	/* 1: the layouts */
	for (unsigned h = 0; h < m; h++)
		for (unsigned c = 0; c < kp; c++)
			lay += in[cube_pos(m, 16, c, h)] != (uint8_t)(Ap[(size_t)h * kp + c] - 0x80);
	for (unsigned i = 0; i < count; i++)
		for (unsigned o = 0; o < t[i].n; o++)
			for (unsigned c = 0; c < kp; c++)
				lay += wt[t[i].woff + tile_pos(kp, 32, 32, o, c)] !=
				       (uint8_t)(Bp[(size_t)(t[i].n0 + o) * kp + c] - 0x80);

	/* 2: the simulated NPU, reading what each tile's stream points at */
	for (unsigned i = 0; i < count; i++) {
		struct rk3588_mm sub;
		size_t nw;
		uint32_t ob, wb;

		rk3588_tile_mm(&mm, &t[i], &sub);
		nw = rk3588_emit_matmul(&sub, words, 1024);
		ob = reg_of(words, nw, 0x4020) - BASE_OUT;
		wb = reg_of(words, nw, 0x1110) - BASE_W;
		if (!nw || ob % 4) {
			printf("  M=%-3u K=%-5u N=%-5u tile %u refused\n", m, k, n, i);
			return 1;
		}
		for (unsigned h = 0; h < m; h++)
			for (unsigned o = 0; o < sub.n; o++) {
				int32_t acc = 0;

				for (unsigned c = 0; c < kp; c++)
					acc += (int8_t)in[cube_pos(m, 16, c, h)] *
					       (int8_t)wt[wb + tile_pos(kp, 32, 32, o, c)];
				out[ob / 4 + cube_pos(m, 4, o, h)] = acc;
			}
	}
	rk3588_unpack_output_i32(&mm, out, C);
	for (unsigned r = 0; r < m; r++)
		for (unsigned o = 0; o < n; o++) {
			int32_t acc = 0;

			for (unsigned i = 0; i < k; i++)
				acc += ((int)A[(size_t)r * k + i] - 0x80) *
				       ((int)B[(size_t)o * k + i] - 0x80);
			R[(size_t)r * n + o] = acc;
			bad += C[(size_t)r * n + o] != acc;
		}
	printf("  M=%-3u K=%-5u N=%-5u %3u tiles of %-3u layout %s, %zu of %zu wrong\n",
	       m, k, n, count, t[0].n, lay ? "DIFFERS" : "as rocket-userspace's", bad, cells);
	free(A); free(B); free(Ap); free(Bp); free(in); free(wt); free(out); free(C); free(R);
	return lay || bad;
}

int main(void)
{
	static const unsigned shapes[][3] = {
		{ 4, 64, 32 }, { 4, 48, 64 }, { 1, 576, 96 }, { 16, 1024, 512 },
		{ 4, 2048, 2048 }, { 16, 2048, 512 }, { 4, 8192, 256 }, { 5, 1000, 160 },
	};
	int fails = 0;

	printf("rk3588_i32_host: the int32 arm's host half, simulated\n");
	for (unsigned i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
		fails += one(shapes[i][0], shapes[i][1], shapes[i][2]);
	printf("rk3588_i32_host: %s\n", fails ? "FAILED" : "every shape exact");
	return fails ? 1 : 0;
}
