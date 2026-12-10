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
 *
 *    The same with rk3588_mm.wstream (weight streaming): one task covers up
 *    to 4096 channels, its weight cube larger than the banks the input
 *    leaves, and the tiles, offsets and unpack must still come out exact.
 *
 * 3. THE SIMULATOR'S CBUF RULES (src/npu3588_sim.c), which nothing else can
 *    make fail because the emitter never writes a program outside them. A
 *    streamed program is run through rk3588_sim_task as emitted (it must be
 *    exact), then with CNA_CBUF_CON0 rewritten: the weight banks at and
 *    below the streamed floor, the input's spare bank taken away, a reuse bit
 *    set. Each must be REFUSED. And the emitter must refuse a streamed task
 *    wider than 4096 channels, a stream on the int8 Mesa control, and a
 *    stream with no input slack.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_rk3588.h"
#include "charsiu_npu3588.h"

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

static int one(unsigned m, unsigned k, unsigned n, unsigned ws)
{
	struct rk3588_mm mm = {
		.w = 1, .h = m, .n = n, .out_i32 = 1, .in_slack = 1, .wstream = ws,
		.input_addr = BASE_IN, .weight_addr = BASE_W, .output_addr = BASE_OUT,
	};
	unsigned kp = (k + 31) / 32 * 32, count;
	static struct rk3588_tile t[256];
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
	printf("  M=%-3u K=%-5u N=%-5u %s%3u tiles of %-4u layout %s, %zu of %zu wrong\n",
	       m, k, n, ws ? "streamed " : "", count, t[0].n,
	       lay ? "DIFFERS" : "as rocket-userspace's", bad, cells);
	free(A); free(B); free(Ap); free(Bp); free(in); free(wt); free(out); free(C); free(R);
	return lay || bad;
}

/* ---- 3: the simulator's CBUF rules ---- */

static uint8_t *s_in, *s_wt, *s_out;
static size_t s_inlen, s_wtlen, s_outlen;

static void *resolve(void *ctx, uint32_t iova, size_t len, int write)
{
	(void)ctx;
	if (!write && iova >= BASE_IN && iova - BASE_IN + len <= s_inlen)
		return s_in + (iova - BASE_IN);
	if (!write && iova >= BASE_W && iova - BASE_W + len <= s_wtlen)
		return s_wt + (iova - BASE_W);
	if (iova >= BASE_OUT && iova - BASE_OUT + len <= s_outlen)
		return s_out + (iova - BASE_OUT);
	return NULL;
}

/* rewrite every CNA_CBUF_CON0 write in the stream */
static void set_cbuf0(uint64_t *w, size_t n, uint32_t v)
{
	for (size_t i = 0; i < n; i++)
		if ((w[i] & 0xffff) == 0x1040 && (w[i] >> 48))
			w[i] = (w[i] & 0xffff00000000ffffull) | ((uint64_t)v << 16);
}

static int sim_rules(void)
{
	/* M = 4, K = 8192, N = 512: input one bank + slack, weights 4 MiB in ten */
	const unsigned m = 4, k = 8192, n = 512;
	struct rk3588_mm mm = {
		.w = 1, .h = m, .k = k, .n = n, .out_i32 = 1, .in_slack = 1, .wstream = 1,
		.input_addr = BASE_IN, .weight_addr = BASE_W, .output_addr = BASE_OUT,
	};
	static uint64_t words[1024], mod[1024];
	uint8_t *A = malloc((size_t)m * k), *B = malloc((size_t)n * k);
	size_t nw, wrong = 0;
	const char *why = NULL;
	int fails = 0;
	uint32_t c0;
	static const struct { uint32_t cbuf0; const char *what; } bad[] = {
		{ (9u << 4) | 3, "weight banks 9, the streamed floor for K 8192 (atom 8 + 1)" },
		{ (8u << 4) | 4, "weight banks 8, one under the floor" },
		{ (7u << 4) | 5, "weight banks 7" },
		{ (10u << 4) | 1, "data banks 1: the input with no spare bank" },
		{ (1u << 13) | (10u << 4) | 2, "WEIGHT_REUSE set" },
		{ (1u << 12) | (10u << 4) | 2, "DATA_REUSE set" },
		{ (11u << 4) | 2, "13 banks in all" },
	};

	s_inlen = rk3588_input_bytes(&mm);
	s_wtlen = rk3588_weight_bytes(&mm);
	s_outlen = rk3588_output_bytes(&mm);
	s_in = calloc(1, s_inlen);
	s_wt = calloc(1, s_wtlen);
	s_out = calloc(1, s_outlen);
	for (size_t i = 0; i < (size_t)m * k; i++) A[i] = (uint8_t)(0x80 + rnd());
	for (size_t i = 0; i < (size_t)n * k; i++) B[i] = (uint8_t)(0x80 + rnd());
	rk3588_pack_input(&mm, A, s_in);
	rk3588_pack_weights(&mm, B, s_wt);
	nw = rk3588_emit_matmul(&mm, words, 1024);
	c0 = reg_of(words, nw, 0x1040);
	printf("  streamed M=%u K=%u N=%u: %s, CNA_CBUF_CON0 %#x (data %u, weight %u banks), "
	       "weights %u KiB\n", m, k, n, nw ? "emitted" : "REFUSED", c0, c0 & 0xf,
	       (c0 >> 4) & 0xf, k * n >> 10);
	if (!nw || (size_t)((c0 >> 4) & 0xf) * 32768 >= (size_t)k * n)
		return 1;
	if (rk3588_sim_task(words, nw, resolve, NULL, &why)) {
		printf("    the simulator refused the emitted program: %s  FAIL\n", why);
		fails++;
	} else {
		int32_t *C = malloc((size_t)m * n * 4);

		rk3588_unpack_output_i32(&mm, (const int32_t *)s_out, C);
		for (unsigned r = 0; r < m; r++)
			for (unsigned o = 0; o < n; o++) {
				int32_t acc = 0;

				for (unsigned i = 0; i < k; i++)
					acc += ((int)A[(size_t)r * k + i] - 0x80) *
					       ((int)B[(size_t)o * k + i] - 0x80);
				wrong += C[(size_t)r * n + o] != acc;
			}
		printf("    as emitted: %zu of %u wrong  %s\n", wrong, m * n, wrong ? "FAIL" : "ok");
		fails += wrong != 0;
		free(C);
	}
	for (unsigned i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
		int want_ok = i == 0, rc;

		memcpy(mod, words, nw * sizeof(*mod));
		set_cbuf0(mod, nw, bad[i].cbuf0);
		why = NULL;
		rc = rk3588_sim_task(mod, nw, resolve, NULL, &why);
		printf("    %-60s %s%s%s\n", bad[i].what, rc ? "refused" : "runs",
		       rc ? ": " : "", rc ? why : "");
		if ((rc == 0) != want_ok) {
			printf("      FAIL: the simulator should %s\n", want_ok ? "run it" : "refuse it");
			fails++;
		}
	}
	/* what the emitter must not write at all */
	{
		struct rk3588_mm w = mm, c = mm, z = mm;

		w.k = 1024;
		w.n = RK3588_STREAM_NMAX + 32;
		c.out_i32 = 0;
		c.k = 1024;
		c.n = 1024;
		z.in_slack = 0;
		z.k = 1024;
		z.n = 1024;
		if (rk3588_emit_matmul(&w, words, 1024) || rk3588_emit_matmul(&c, words, 1024) ||
		    rk3588_emit_matmul(&z, words, 1024)) {
			printf("    the emitter wrote a streamed task wider than %u, on the int8 control, "
			       "or with no slack  FAIL\n", RK3588_STREAM_NMAX);
			fails++;
		} else {
			printf("    the emitter refuses a streamed task of %u channels, a stream on the "
			       "int8 control and one with no slack  ok\n", RK3588_STREAM_NMAX + 32);
		}
		w.n = RK3588_STREAM_NMAX;
		if (!rk3588_emit_matmul(&w, words, 1024)) {
			printf("    ... but also refuses %u channels  FAIL\n", RK3588_STREAM_NMAX);
			fails++;
		}
	}
	free(A); free(B); free(s_in); free(s_wt); free(s_out);
	return fails;
}

int main(void)
{
	static const unsigned shapes[][3] = {
		{ 4, 64, 32 }, { 4, 48, 64 }, { 1, 576, 96 }, { 16, 1024, 512 },
		{ 4, 2048, 2048 }, { 16, 2048, 512 }, { 4, 8192, 256 }, { 5, 1000, 160 },
	};
	int fails = 0;
	static const unsigned sshapes[][3] = {
		{ 128, 1024, 3072 }, { 64, 1024, 1024 }, { 128, 2048, 1024 },
		{ 64, 3072, 1024 }, { 4, 8192, 4096 }, { 128, 1024, 8192 }, { 5, 1000, 4192 },
	};

	printf("rk3588_i32_host: the int32 arm's host half, simulated\n");
	for (unsigned i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
		fails += one(shapes[i][0], shapes[i][1], shapes[i][2], 0);
	for (unsigned i = 0; i < sizeof(sshapes) / sizeof(sshapes[0]); i++)
		fails += one(sshapes[i][0], sshapes[i][1], sshapes[i][2], 1);
	printf("rk3588_i32_host: the simulator's CBUF rules\n");
	fails += sim_rules();
	printf("rk3588_i32_host: %s\n", fails ? "FAILED" : "every shape exact");
	return fails ? 1 : 0;
}
