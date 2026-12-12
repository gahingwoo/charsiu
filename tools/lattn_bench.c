// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 long-prompt attention (npu3588_lattn) on the simulator, timed by
 * stage, at a real model's shape: a prompt walked in chunks from 0 to T, the
 * chunks below CHARSIU_NPU3588_LATTN_MIN skipped (the CPU arm's), every one
 * from there through npu3588_lattn. Prints the arm's own stage line (at
 * close) and an FNV-1a hash of every output bit, so two builds can be compared
 * for the same bits.
 *
 *   lattn_bench [threads [T [chunk [heads [kv heads [layers]]]]]]
 *   default 4 3800 256 32 8 1: Qwen3-4B's attention, one layer.
 *
 * The NPU's rounds run on the CPU here, so their stage times are the
 * simulator's, not the board's; the CPU stages (mirror, q pack, softmax,
 * sum, alloc) are this machine's version of the real thing.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_npu3588.h"

#define HD 128

static uint64_t rng = 88172645463325252ull;

static float urand(void)
{
	rng ^= rng << 13;
	rng ^= rng >> 7;
	rng ^= rng << 17;
	return (float)((rng >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

int main(int argc, char **argv)
{
	unsigned th = argc > 1 ? (unsigned)atoi(argv[1]) : 4;
	unsigned T = argc > 2 ? (unsigned)atoi(argv[2]) : 3800;
	unsigned ch = argc > 3 ? (unsigned)atoi(argv[3]) : 256;
	unsigned nh = argc > 4 ? (unsigned)atoi(argv[4]) : 32;
	unsigned nkv = argc > 5 ? (unsigned)atoi(argv[5]) : 8;
	unsigned nl = argc > 6 ? (unsigned)atoi(argv[6]) : 1;
	const char *mn = getenv("CHARSIU_NPU3588_LATTN_MIN");
	unsigned lmin = mn ? (unsigned)atoi(mn) : 1024;
	size_t kvn = (size_t)nl * T * nkv * HD;
	float *k = malloc(kvn * sizeof(float)), *v = malloc(kvn * sizeof(float));
	float *q = malloc((size_t)ch * nh * HD * sizeof(float));
	float *out = malloc((size_t)ch * nh * HD * sizeof(float));
	uint64_t h = 1469598103934665603ull;
	struct npu3588 *r;

	if (!k || !v || !q || !out || !th || !T || !ch || !nkv || nh % nkv)
		return 2;
	setenv("CHARSIU_NPU3588_LATTN", "1", 0);
	setenv("CHARSIU_NPU_QUANT", "1", 0);
	setenv("CHARSIU_DIAG", "1", 0);
	charsiu_threads_start((int)th);
	for (size_t i = 0; i < kvn; i++) {
		k[i] = urand() * 2.0f;
		v[i] = urand();
	}
	r = npu3588_open();
	if (!r)
		return 2;
	for (unsigned p0 = 0; p0 < T; p0 += ch) {
		unsigned m = T - p0 < ch ? T - p0 : ch;

		if (p0 + m < lmin)
			continue;
		for (unsigned l = 0; l < nl; l++) {
			struct npu3588_attn_job a = {
				.m = m, .n_head = nh, .nkv = nkv, .hd = HD, .pos0 = (int)p0,
				.scale = 1.0f / sqrtf((float)HD), .q = q, .qstride = (size_t)nh * HD,
				.k = k + (size_t)l * T * nkv * HD, .v = v + (size_t)l * T * nkv * HD,
				.kvt = (size_t)nkv * HD, .kvh = HD, .out = out,
				.ostride = (size_t)nh * HD,
			};

			for (size_t i = 0; i < (size_t)m * nh * HD; i++)
				q[i] = urand() * 2.0f;
			if (npu3588_lattn(r, &a, l, nl, T)) {
				fprintf(stderr, "lattn_bench: refused at pos0 %u\n", p0);
				return 1;
			}
			for (size_t i = 0; i < (size_t)m * nh * HD; i++) {
				uint32_t u;

				memcpy(&u, &out[i], 4);
				h = (h ^ u) * 1099511628211ull;
			}
		}
	}
	npu3588_report(r);
	npu3588_close(r);
	printf("lattn_bench: threads %u T %u chunk %u heads %u/%u layers %u: hash %016llx\n",
	       th, T, ch, nh, nkv, nl, (unsigned long long)h);
	return 0;
}
