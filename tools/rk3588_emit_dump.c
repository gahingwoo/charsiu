// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 stream as text, one 64-bit word a line, for diffing it against
 * another encoder's (tools/rk3588_rku_diff.sh does rocket-userspace's).
 *
 *   rk3588_emit_dump [--i32] [--slack S] [--w W] [--stream] [--f16] [--w4|--w4-out32] [--rk356x [--i8f16]] M K N
 *
 * --rk356x is the RK3566/RK3568 program (rk3588_mm.rk356x).
 *
 * --stream lets the weights stream through the CBUF (rk3588_mm.stream), so
 * the one task covers up to RK3588_STREAM_NMAX channels.
 *
 * M = w * h rows (w = 1 unless --w), and the stream is the one task for the
 * first N tile when N does not fit one (the tile width goes to stderr). Every
 * line is `target register value` in hex; the addresses are fixed, input
 * 0x10000000, weights 0x20000000, output 0x30000000, bias 0x40000000, so two
 * encoders given the same ones can be compared byte for byte.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_rk3588.h"

int main(int argc, char **argv)
{
	struct rk3588_mm mm = {
		.input_zp = 0x80, .weight_zp = 0x80, .output_zp = 0x80,
		.input_scale = 1.0f, .weight_scale = 1.0f, .output_scale = 1.0f,
		.input_addr = 0x10000000, .weight_addr = 0x20000000,
		.output_addr = 0x30000000, .bias_addr = 0x40000000,
	};
	static uint64_t words[1024];
	unsigned w = 1, m, nt;
	int a = 1;
	size_t n;

	if (argc > 1 && !strcmp(argv[1], "--version")) {
		printf("%s\n", CHARSIU_BUILD);
		return 0;
	}
	for (; a < argc && argv[a][0] == '-'; a++) {
		if (!strcmp(argv[a], "--i32"))
			mm.out_i32 = 1;
		else if (!strcmp(argv[a], "--slack") && a + 1 < argc)
			mm.in_slack = (unsigned)atoi(argv[++a]);
		else if (!strcmp(argv[a], "--stream"))
			mm.stream = 1;
		else if (!strcmp(argv[a], "--f16"))
			mm.f16 = 1;
		else if (!strcmp(argv[a], "--w4"))
			mm.w4 = 1;
		else if (!strcmp(argv[a], "--w4-out32"))
			mm.w4 = mm.w4_out32 = 1;
		else if (!strcmp(argv[a], "--i8f16"))
			mm.rk356x_out_f16 = 1;
		else if (!strcmp(argv[a], "--rk356x"))
			mm.rk356x = 1;
		else if (!strcmp(argv[a], "--w") && a + 1 < argc)
			w = (unsigned)atoi(argv[++a]);
		else
			break;
	}
	if (argc - a != 3 || !w) {
		fprintf(stderr, "usage: rk3588_emit_dump [--i32] [--slack S] [--w W] [--stream] [--f16] [--w4|--w4-out32] [--rk356x [--i8f16]] M K N\n");
		return 2;
	}
	m = (unsigned)atoi(argv[a]);
	mm.k = (unsigned)atoi(argv[a + 1]);
	mm.n = (unsigned)atoi(argv[a + 2]);
	if (!m || m % w) {
		fprintf(stderr, "rk3588_emit_dump: M must be a multiple of w\n");
		return 2;
	}
	mm.w = w;
	mm.h = m / w;
	nt = mm.f16 ? 0 : rk3588_max_tile_n(&mm);
	if (nt && nt < mm.n) {
		fprintf(stderr, "rk3588_emit_dump: N %u tiled, this is the first tile of %u\n",
			mm.n, nt);
		mm.n = nt;
	}
	n = rk3588_emit_matmul(&mm, words, sizeof(words) / sizeof(words[0]));
	if (!n) {
		fprintf(stderr, "rk3588_emit_dump: the emitter refused M=%u K=%u N=%u\n",
			m, mm.k, mm.n);
		return 1;
	}
	for (size_t i = 0; i < n; i++)
		printf("%04x %04x %08x\n", (unsigned)(words[i] >> 48),
		       (unsigned)(words[i] & 0xffff),
		       (unsigned)((words[i] >> 16) & 0xffffffffu));
	return 0;
}
