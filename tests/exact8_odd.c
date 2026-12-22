// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * THE RK3576'S INT8 DEVICE MUST REFUSE AN ODD BATCH WIDTH.
 *
 * The accumulator surface holds rows in pairs, so charsiu_acc_index sends two
 * values of an odd width to one place (charsiu_acc_width_ok). The four bit
 * batch asked and the int8 device of a width mix did not: Qwen3-0.6B's
 * default mix with a last chunk of 33 rows read ppl 42.23 for 31.12 at 32.
 *
 * npudev.c is included whole over a device that does nothing: only whether
 * the calls are taken is asked. Refused, the caller runs its token loop.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define charsiu_open        nodev_open
#define charsiu_close       nodev_close
#define charsiu_bo_alloc    nodev_bo_alloc
#define charsiu_bo_free     nodev_bo_free
#define charsiu_bo_prep     nodev_bo_prep
#define charsiu_bo_poll     nodev_bo_poll
#define charsiu_bo_fini     nodev_bo_fini
#define charsiu_submit_jobs nodev_submit_jobs
#include "../src/npudev.c"

static unsigned nsub;

struct charsiu_device *nodev_open(const char *path)
{
	(void)path;
	return calloc(1, 64);
}

void nodev_close(struct charsiu_device *dev) { free(dev); }

int nodev_bo_alloc(struct charsiu_device *dev, size_t size, struct charsiu_bo *bo)
{
	static uint32_t h;

	(void)dev;
	bo->map = calloc(1, size);
	bo->size = size;
	bo->handle = ++h;
	bo->dma_address = 0x100000;
	return bo->map ? 0 : -1;
}

void nodev_bo_free(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	(void)dev;
	if (bo) {
		free(bo->map);
		bo->map = NULL;
	}
}

int nodev_bo_prep(struct charsiu_device *dev, struct charsiu_bo *bo, int64_t t)
{
	(void)dev; (void)bo; (void)t;
	return 0;
}

int nodev_bo_poll(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	(void)dev; (void)bo;
	return 0;
}

int nodev_bo_fini(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	(void)dev; (void)bo;
	return 0;
}

int nodev_submit_jobs(struct charsiu_device *dev, const struct charsiu_joblist *jl,
		      unsigned n)
{
	(void)dev; (void)jl;
	nsub += n;
	return 0;
}

int main(void)
{
	static const unsigned MS[] = { 3, 17, 33, 159, 2, 16, 18, 32, 160 };
	enum { K = 256, N = 64 };
	struct npu_tensor t[2];
	struct charsiu_npu *g = charsiu_npu_open_mode(K, N, 4, 0);
	float *X = calloc((size_t)160 * K, sizeof(*X)), *Y[2];
	int id[2];
	unsigned fail = 0;

	if (!g)
		return 1;
	g->exact8 = 1;          /* as the int4 device opens it */
	memset(t, 0, sizeof(t));
	for (unsigned i = 0; i < 2; i++) {
		t[i].k = K;
		t[i].n = N;
		t[i].q = calloc(K, N);
		t[i].scale = calloc(N, sizeof(*t[i].scale));
		t[i].wsum = calloc(N, sizeof(*t[i].wsum));
		snprintf(t[i].name, sizeof(t[i].name), "blk.0.t%u", i);
		Y[i] = calloc((size_t)160 * N, sizeof(float));
		id[i] = charsiu_npu_add(g, &t[i]);
		if (id[i] < 0)
			return 1;
	}
	for (unsigned i = 0; i < sizeof(MS) / sizeof(*MS); i++) {
		unsigned m = MS[i], odd = m % 2, s0 = nsub;
		int r[4] = {
			charsiu_npu_matmul(g, id[0], X, m, Y[0]),
			charsiu_npu_matmul_defer(g, id[0], X, m, Y[0]),
			charsiu_npu_matmul_same(g, id[1], X, m, Y[1]),
			charsiu_npu_matmul_group(g, id, 2, X, m, Y),
		};

		charsiu_npu_flush(g);
		for (unsigned j = 0; j < 4; j++)
			if ((r[j] != 0) != odd) {
				printf("exact8_odd: %u rows, entry %u: %s\n", m, j,
				       odd ? "taken" : "refused");
				fail++;
			}
		if (odd && nsub != s0) {
			printf("exact8_odd: %u rows reached the device\n", m);
			fail++;
		}
	}
	charsiu_npu_close(g);
	printf("exact8_odd: %u wrong\n", fail);
	return fail != 0;
}
