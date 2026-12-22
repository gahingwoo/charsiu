// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * Does the RK356x prompt backend (src/npu356x.c) compute a model's
 * projections? One tensor at a time, against the CPU in double precision.
 *
 *   npu356x_check MODEL.gguf [TENSOR ...] [--m M] [--scale S] [--tol T] [--reps N]
 *
 * X is M rows of normally distributed values times S (default 1, M 80). A
 * cell's error is |npu - cpu| over sum |w x| of its row; the backend's own
 * bound is about 2^-10 of that (fp16 operands and output, rk3588_gemm_test
 * --rk356x --f16). Printed per tensor: the worst and the mean error, and the
 * largest |output|, so an fp16 overflow (|y| near 65504) shows.
 * --tol is the worst error that passes (2e-3; the int8 arm needs about 1e-2).
 * --reps N makes N calls and prints the time of one.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_npu356x.h"

static double gauss(void)
{
	double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0);

	return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

int main(int argc, char **argv)
{
	static const char *dflt[] = { "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
				      "blk.0.ffn_down.weight", "blk.13.ffn_down.weight", NULL };
	const char *names[32];
	unsigned nn = 0, m = 80, reps = 1;
	double scale = 1.0, tol = 2e-3, ms[256];
	struct gguf g;
	struct npu356x *r;
	int rc = 0;

	if (argc < 2) {
		fprintf(stderr, "usage: npu356x_check MODEL.gguf [TENSOR ...] [--m M] [--scale S] [--tol T] [--reps N]\n");
		return 2;
	}
	for (int i = 2; i < argc; i++) {
		if (!strcmp(argv[i], "--m") && i + 1 < argc)
			m = (unsigned)atoi(argv[++i]);
		else if (!strcmp(argv[i], "--scale") && i + 1 < argc)
			scale = atof(argv[++i]);
		else if (!strcmp(argv[i], "--tol") && i + 1 < argc)
			tol = atof(argv[++i]);
		else if (!strcmp(argv[i], "--reps") && i + 1 < argc) {
			reps = (unsigned)atoi(argv[++i]);
			reps = reps < 1 ? 1 : reps > 256 ? 256 : reps;
		} else if (nn < 31)
			names[nn++] = argv[i];
	}
	if (!nn)
		for (; dflt[nn]; nn++)
			names[nn] = dflt[nn];
	if (gguf_open(&g, argv[1])) {
		fprintf(stderr, "cannot open %s\n", argv[1]);
		return 2;
	}
	charsiu_threads_start(0);   /* the pipeline packs on the pool */
	r = npu356x_open();
	if (!r) {
		fprintf(stderr, "no RK356x NPU\n");
		return 2;
	}
	for (unsigned t = 0; t < nn; t++) {
		const struct gguf_tensor *w = gguf_tensor(&g, names[t]);
		unsigned k, n;
		float *X, *Y, *row;
		double worst = 0, sum = 0, ymax = 0;

		if (!w) {
			printf("%-28s not in the file\n", names[t]);
			continue;
		}
		k = (unsigned)w->ne[0];
		n = (unsigned)w->ne[1];
		X = malloc((size_t)m * k * sizeof(float));
		Y = malloc((size_t)m * n * sizeof(float));
		row = malloc((size_t)k * sizeof(float));
		for (size_t i = 0; i < (size_t)m * k; i++)
			X[i] = (float)(gauss() * scale);
		for (unsigned i = 1; i < reps; i++) {   /* the first packs or caches */
			struct timespec a, b;

			clock_gettime(CLOCK_MONOTONIC, &a);
			if (npu356x_matmul(r, w, X, m, Y))
				break;
			clock_gettime(CLOCK_MONOTONIC, &b);
			ms[i - 1] = (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
		}
		if (npu356x_matmul(r, w, X, m, Y)) {
			printf("%-28s %ux%u refused or failed\n", names[t], n, k);
			rc = 1;
			goto next;
		}
		if (reps > 1) {
			for (unsigned i = 1; i < reps - 1; i++)
				for (unsigned h = i; h && ms[h] < ms[h - 1]; h--) {
					double x = ms[h];

					ms[h] = ms[h - 1];
					ms[h - 1] = x;
				}
			printf("%-28s %u calls: median %.2f ms, best %.2f, worst %.2f\n", names[t],
			       reps - 1, ms[(reps - 1) / 2], ms[0], ms[reps - 2]);
		}
		for (unsigned o = 0; o < n; o++) {
			gguf_row_f32(w, o, row);
			for (unsigned y = 0; y < m; y++) {
				double ref = 0, mag = 0, e;

				for (unsigned c = 0; c < k; c++) {
					double p = (double)row[c] * X[(size_t)y * k + c];

					ref += p;
					mag += fabs(p);
				}
				e = fabs(Y[(size_t)y * n + o] - ref) / (mag > 0 ? mag : 1);
				if (e > worst || e != e)
					worst = e;
				sum += e;
				if (fabs(ref) > ymax)
					ymax = fabs(ref);
			}
		}
		if (getenv("NPU356X_SHOW")) {
			for (unsigned o = 0; o < 12; o++) {
				double ref = 0;

				gguf_row_f32(w, o, row);
				for (unsigned c = 0; c < k; c++)
					ref += (double)row[c] * X[c];
				printf("  o=%u npu %9.4f cpu %9.4f\n", o, Y[o], ref);
			}
		}
		printf("%-28s %5ux%-5u M=%-4u worst %.2e mean %.2e of sum|wx|, max |y| %.1f  %s\n",
		       names[t], n, k, m, worst, sum / ((double)m * n), ymax,
		       worst <= tol ? "OK" : "BAD");
		if (worst > tol)
			rc = 1;
next:
		free(X);
		free(Y);
		free(row);
	}
	npu356x_close(r);
	gguf_close(&g);
	return rc;
}
