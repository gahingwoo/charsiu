// SPDX-License-Identifier: MIT
/*
 * rk3588_pack_group against rk3588_pack_weights, byte for byte.
 *
 * npu3588.c's ent_pack used to build each group of 32 rows as B = q + 0x80
 * (0x80 in the padded columns kw .. kp and padded rows n .. np) and hand it to
 * rk3588_pack_weights with n = 32, k = kp. rk3588_pack_group writes the same
 * bytes from q directly. This walks a tensor the way ent_pack does -- every
 * K slice, every group of 32 of a core's share, ragged K and ragged N -- and
 * compares each group to the reference, with the destination filled with a
 * marker first so a byte the fast packer forgot to write cannot pass.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_rk3588.h"

static unsigned rnd(void)
{
	static uint64_t x = 0x9e3779b97f4a7c15ull;

	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	return (unsigned)x;
}

static int one(unsigned n, unsigned k, unsigned kslice, unsigned row_lo,
	       unsigned row_hi)
{
	int8_t *q = malloc((size_t)n * k);
	uint8_t *B = malloc((size_t)32 * kslice);
	uint8_t *ref = malloc((size_t)32 * kslice), *got = malloc((size_t)32 * kslice);
	unsigned ks = (k + kslice - 1) / kslice, bad = 0, groups = 0;

	for (size_t i = 0; i < (size_t)n * k; i++)
		q[i] = (int8_t)rnd();
	/* the extremes, where a sign or an offset slip shows */
	q[0] = -128;
	q[(size_t)n * k - 1] = 127;
	for (unsigned s = 0; s < ks; s++) {
		unsigned k0 = s * kslice;
		unsigned kw = k - k0 < kslice ? k - k0 : kslice;
		unsigned kp = (kw + 31) / 32 * 32;
		struct rk3588_mm mm = { .w = 1, .h = 4, .k = kp, .n = 32, .out_i32 = 1 };

		for (unsigned g = row_lo; g < row_hi; g += 32) {
			unsigned nrows = g >= n ? 0 : n - g < 32 ? n - g : 32;

			for (unsigned o = 0; o < 32; o++) {
				uint8_t *b = B + (size_t)o * kp;
				unsigned row = g + o;

				if (row < n) {
					for (unsigned i = 0; i < kw; i++)
						b[i] = (uint8_t)(q[(size_t)row * k + k0 + i] + 0x80);
					memset(b + kw, 0x80, kp - kw);
				} else {
					memset(b, 0x80, kp);
				}
			}
			memset(ref, 0, (size_t)32 * kp);
			rk3588_pack_weights(&mm, B, ref);
			memset(got, 0xa5, (size_t)32 * kp);
			rk3588_pack_group(nrows ? q + (size_t)g * k : NULL, k, nrows,
					  k0, kw, kp, got);
			if (memcmp(ref, got, (size_t)32 * kp))
				bad++;
			groups++;
		}
	}
	printf("  n %5u k %5u kslice %4u rows %5u..%5u: %u groups, %u differ\n",
	       n, k, kslice, row_lo, row_hi, groups, bad);
	free(q);
	free(B);
	free(ref);
	free(got);
	return bad ? 1 : 0;
}

int main(void)
{
	int fail = 0;

	printf("rk3588_pack_group against rk3588_pack_weights:\n");
	/* whole tensors: N padded to 32, K whole and ragged, one and several slices */
	fail |= one(64, 1024, 1024, 0, 64);
	fail |= one(100, 1000, 1024, 0, 128);
	fail |= one(151, 3072, 1024, 0, 160);
	fail |= one(96, 2048, 512, 0, 96);
	fail |= one(70, 1536, 1024, 0, 96);
	fail |= one(33, 40, 1024, 0, 64);
	fail |= one(130, 8960, 1024, 0, 160);
	/* a core's share that starts mid tensor and runs past n */
	fail |= one(150, 1100, 1024, 96, 160);
	printf("%s\n", fail ? "FAIL" : "OK: every group identical");
	return fail;
}
