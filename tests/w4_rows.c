// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The CPU's int4 row kernels of src/npu3588.c, alone: w4_dot_eo (the even/odd
 * one, CHARSIU_NPU3588_W4_EO) against w4_dot against a plain loop over the
 * codes, the same int32 for every slice start and length a row can have, on
 * random codes and activations and on the extremes (-8 and 7 against +-127).
 *
 *   w4_rows            the check, in `make test`
 *   w4_rows --bench    and the time of each over a buffer of MB megabytes
 *                      (CHARSIU_MB, 64), one thread: what the kernel costs
 *                      on THIS machine, not what a decode gains
 *
 * It includes the backend's source so that it runs the shipped functions.
 */
#include "../src/npu3588.c"

#include <stdlib.h>
#include <string.h>

static uint32_t seed = 0x1b56c4e9u;

static uint32_t rnd(void)
{
	seed ^= seed << 13;
	seed ^= seed >> 17;
	seed ^= seed << 5;
	return seed;
}

#if defined(__aarch64__)
#define KMAX 4096u
static int8_t row[KMAX / 2 + 64], x[KMAX + 64];

static int check(unsigned k, int extreme, unsigned long *n)
{
	struct npu3588 r;
	struct cpu_ctx cc;
	int bad = 0;

	memset(&r, 0, sizeof(r));
	memset(&cc, 0, sizeof(cc));
	for (unsigned i = 0; i < sizeof(row); i++)
		row[i] = extreme ? (int8_t)(rnd() & 1 ? 0x88 : 0x77) : (int8_t)rnd();
	for (unsigned i = 0; i < sizeof(x); i++) {
		int v = (int)(rnd() % 255) - 127;

		x[i] = (int8_t)(extreme == 2 ? -127 : extreme ? (v < 0 ? -127 : 127) : v);
	}
	if (extreme == 2)
		memset(row, 0x88, sizeof(row));
	cc.q1 = x;
	eo_split(&r, &cc, k);
	if (!cc.xe)
		return 1;
	for (unsigned lo = 0; lo < k; lo += 1024) {
		unsigned len = k - lo < 1024 ? k - lo : 1024;
		int32_t want = 0;

		for (unsigned i = lo; i < lo + len; i++)
			want += (int32_t)w4_code(row, i) * (int32_t)x[i];
		bad += w4_dot(row, x, lo, len, 1) != want;
		bad += w4_dot(row, x, lo, len, 0) != want;
		bad += w4_dot_eo(row, x, cc.xe, cc.xo, lo, len) != want;
		(*n)++;
	}
	free(r.eo);
	return bad;
}

static void bench(void)
{
	const char *e = getenv("CHARSIU_MB");
	double mb = e && *e ? atof(e) : 64;
	size_t stride = 512, rows = (size_t)(mb * 1e6) / stride;
	int in = (int)(2e7 / (double)(rows * stride)) + 1;   /* 20 MB a reading at least */
	int8_t *w = malloc(rows * stride);
	struct npu3588 r;
	struct cpu_ctx cc;
	double best[2] = { 1e30, 1e30 };
	volatile int32_t sink = 0;

	if (!w)
		return;
	for (size_t i = 0; i < rows * stride; i++)
		w[i] = (int8_t)rnd();
	memset(&r, 0, sizeof(r));
	memset(&cc, 0, sizeof(cc));
	cc.q1 = x;
	eo_split(&r, &cc, 1024);
	for (int rep = 0; rep < 9; rep++)
		for (int a = 0; a < 2; a++) {
			double t = now_ms();
			int32_t s = 0;

			for (int n = 0; n < in; n++)
			for (size_t i = 0; i < rows; i++)
				s += a ? w4_dot_eo(w + i * stride, x, cc.xe, cc.xo, 0, 1024)
				       : w4_dot(w + i * stride, x, 0, 1024, 1);
			t = now_ms() - t;
			sink += s;
			if (t < best[a])
				best[a] = t;
		}
	double by = (double)rows * (double)stride * in;

	printf("w4_rows: %.1f MB of 1024-column rows, one thread, best of 9: zipped %.2f GB/s, "
	       "even/odd %.2f GB/s, %.1f billion weights a second\n", mb, by / best[0] / 1e6,
	       by / best[1] / 1e6, 2 * by / best[1] / 1e6);
	free(r.eo);
	free(w);
}
#endif

int main(int argc, char **argv)
{
#if defined(__aarch64__)
	unsigned long n = 0;
	int bad = 0;

	if (!(getauxval(AT_HWCAP) & HWCAP_ASIMDDP)) {
		printf("w4_rows: no SDOT on this CPU, nothing to check\n");
		return 0;
	}
	for (unsigned k = 1; k <= KMAX; k += k < 200 ? 1 : 61)
		for (int ex = 0; ex < 3; ex++)
			bad += check(k, ex, &n);
	for (unsigned k = 1024; k <= KMAX; k += 512)
		for (int i = 0; i < 40; i++)
			bad += check(k, i % 3, &n);
	printf("w4_rows: %lu slices, %d sums wrong  %s\n", n, bad, bad ? "FAIL" : "ok");
	if (argc > 1 && !strcmp(argv[1], "--bench"))
		bench();
	return bad != 0;
#else
	(void)argc; (void)argv; (void)rnd;
	printf("w4_rows: not an aarch64 host, nothing to check\n");
	return 0;
#endif
}
