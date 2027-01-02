// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * The CPU matvec kernels alone, one thread: GB/s of weights for the kernels on
 * the file's layout (gguf_matvec) and the repacked ones (src/cpukern.c), and
 * llama.cpp's gemv kernels when built with -DBENCH_GGML against its ggml-cpu.
 *
 *   cpukern_bench K MB REPS [q4_0|q8_0|q6_K]
 *
 * MB is the size of the matrix: a fraction of a MB for the caches, several
 * times the last level for memory. The arms alternate and the median is
 * printed with the spread. gemm 1 and 2 are CHARSIU_CPU_GEMM's (the same as four
 * at once on the 4x4 layout). The arms from four at once on multiply four activations and
 * count the weights four times, so a prompt's rate reads on the same scale. Pin it to one core with taskset.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/cpukern.h"

#ifdef BENCH_GGML
void ggml_gemv_q4_0_4x4_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_q8_0_4x4_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_q4_0_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_q8_0_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_q4_0_4x4_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_q8_0_4x4_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_q4_0_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_q8_0_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
#endif

static double now(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

enum { ROWS, PACK, GGML, PACK4, GEMM1, GEMM2, GGML4, NARM };
static const char *const arm_name[NARM] = { "charsiu, file layout", "charsiu, repacked",
					    "llama.cpp gemv",
					    "charsiu, four at once",
					    "charsiu, gemm 1",
					    "charsiu, gemm 2",
					    "llama.cpp gemm" };

int main(int argc, char **argv)
{
	uint64_t k = argc > 1 ? strtoull(argv[1], NULL, 0) : 1024;
	double mb = argc > 2 ? atof(argv[2]) : 0.25;
	int reps = argc > 3 ? atoi(argv[3]) : 9;
	const char *tn = argc > 4 ? argv[4] : "q4_0";
	uint32_t type = !strcmp(tn, "q8_0") ? 8 : !strcmp(tn, "q6_K") ? 14 : 2;
	uint64_t rs = type == 2 ? k / 32 * 18 : type == 8 ? k / 32 * 34 : k / 256 * 210;
	uint64_t rows = (uint64_t)(mb * 1e6 / (double)rs) / 16 * 16, inner;
	struct gguf_tensor t;
	struct charsiu_act a, a4[4];
	struct cpukern ck;
	double *res[NARM], bytes, t0;
	float *x = malloc(k * sizeof(float)), *y;
	uint8_t *w, *act8 = malloc(4 * (k / 32 * 34));
	void *buf = NULL;

	if (rows < 16)
		rows = 16;
	if (reps < 3)
		reps = 3;
	y = calloc(rows * 4, sizeof(float));
	w = malloc(rows * rs + 64);
	for (uint64_t i = 0; i < rows * rs; i++)
		w[i] = (uint8_t)(i * 2654435761u >> 13);
	memset(&t, 0, sizeof(t));
	t.type = type;
	t.ne[0] = k;
	t.ne[1] = rows;
	t.nbytes = rows * rs;
	t.data = w;
	for (uint64_t i = 0; i < k; i++)
		x[i] = (float)((int)(i * 7919 % 2001) - 1000) / 99.0f;
	charsiu_act_alloc(&a, (int)k);
	charsiu_act_set(&a, x, (int)k);
	charsiu_act_blocks(&a);
	if (!cpukern_size(&t) || posix_memalign(&buf, 64, cpukern_size(&t))) {
		printf("no kernel for this shape\n");
		return 1;
	}
	cpukern_init(&ck, &t, cpukern_cpu_layout(), buf);
	t0 = now();
	cpukern_pack(&ck, 0, rows / 4);
	t0 = now() - t0;
	bytes = (double)rows * (double)rs;
	printf("%s %llu x %llu, %.2f MB, layout %s, packed at %.2f GB/s\n", tn,
	       (unsigned long long)rows, (unsigned long long)k, bytes / 1e6,
	       ck.layout == CPUKERN_DOT ? "4x4 sdot" : "4x8 smlal", bytes / t0 / 1e9);
	memset(act8, 1, 4 * (k / 32 * 34));
	for (int i = 0; i < 4; i++) {
		charsiu_act_alloc(&a4[i], (int)k);
		charsiu_act_set(&a4[i], x, (int)k);
		charsiu_act_blocks(&a4[i]);
	}
	inner = (uint64_t)(2e7 / bytes) + 1;    /* 20 MB a reading at least */
	for (int i = 0; i < NARM; i++)
		res[i] = calloc((size_t)reps, sizeof(double));
	for (int r = 0; r < reps; r++)
		for (int arm = 0; arm < NARM; arm++) {
			t0 = now();
			for (uint64_t j = 0; j < inner; j++) {
				if (arm == ROWS) {
					gguf_matvec(&t, &a, y, 0, rows);
				} else if (arm == PACK) {
					cpukern_rows(&ck, &a, y, 0, rows);
				} else if (arm == PACK4 || arm == GEMM1 || arm == GEMM2) {
					cpukern_gemm(arm == PACK4 ? 0 : arm == GEMM1 ? 1 : 2);
					cpukern_rows_m(&ck, a4, 4, y, rows, 0, rows);
				} else {
#ifdef BENCH_GGML
					if (arm == GGML4 && type == 14)
						continue;
					if (arm == GGML4) {
						int d = ck.layout == CPUKERN_DOT;

						(type == 2 ? d ? ggml_gemm_q4_0_4x4_q8_0 : ggml_gemm_q4_0_4x8_q8_0 :
						 d ? ggml_gemm_q8_0_4x4_q8_0 : ggml_gemm_q8_0_4x8_q8_0)
							((int)k, y, rows, w, act8, 4, (int)rows);
						continue;
					}
					int dot = ck.layout == CPUKERN_DOT;

					if (type == 2 && dot)
						ggml_gemv_q4_0_4x4_q8_0((int)k, y, rows, w, act8, 1, (int)rows);
					else if (type == 2)
						ggml_gemv_q4_0_4x8_q8_0((int)k, y, rows, w, act8, 1, (int)rows);
					else if (type == 8 && dot)
						ggml_gemv_q8_0_4x4_q8_0((int)k, y, rows, w, act8, 1, (int)rows);
					else if (type == 8)
						ggml_gemv_q8_0_4x8_q8_0((int)k, y, rows, w, act8, 1, (int)rows);
#endif
				}
			}
			res[arm][r] = bytes * (double)inner * (arm >= PACK4 ? 4 : 1) /
				(now() - t0) / 1e9;
		}
	for (int arm = 0; arm < NARM; arm++) {
#ifndef BENCH_GGML
		if (arm == GGML || arm == GGML4)
			continue;
#endif
		if ((arm == GGML || arm == GGML4) && type == 14)
			continue;
		qsort(res[arm], (size_t)reps, sizeof(double), cmp);
		printf("  %-22s %7.2f GB/s  (%.2f - %.2f, %d readings)\n", arm_name[arm],
		       res[arm][reps / 2], res[arm][0], res[arm][reps - 1], reps);
	}
	return 0;
}
