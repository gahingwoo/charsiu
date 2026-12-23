// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * THE OUTLIER SPLIT AFTER THE MEMORY BUDGET GAVE t->q BACK.
 *
 * The split's float half multiplies W[:, c] by the outlier's value, with W as
 * the tensor holds it: its int8 codes times their scales. The memory budget's
 * release plan frees the codes (npu_tensor_release_q), so an int8 tensor's
 * outlier codes come back from the gguf instead (src/npuquant.c, ocode): the
 * gguf value through gguf_elem_f32, times 1 / scale, rounded and clamped,
 * which is what quant_rows did. This holds every code of every column equal
 * to the codes the build made, for f32, f16, q8_0 and q4_0 sources, through
 * both readers (the column cache and the in-place read), and checks that a
 * tensor whose codes cannot be recomputed (int4) keeps them.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"

static uint32_t xs = 0x9e3779b9u;

static float frand(void)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return (float)(xs >> 8) / 16777216.0f * 2.0f - 1.0f;
}

static uint16_t f2h(float f)
{
	_Float16 h = (_Float16)f;
	uint16_t u;

	memcpy(&u, &h, 2);
	return u;
}

/* the gguf bytes of n x k floats in `type`; NULL on a type not written here */
static void *encode(uint32_t type, const float *f, unsigned n, unsigned k, uint64_t *bytes)
{
	size_t nb = (size_t)n * k / 32;
	uint8_t *o, *p;

	switch (type) {
	case GGML_F32:
		*bytes = (uint64_t)n * k * 4;
		o = malloc(*bytes);
		memcpy(o, f, *bytes);
		return o;
	case GGML_F16:
		*bytes = (uint64_t)n * k * 2;
		o = malloc(*bytes);
		for (size_t i = 0; i < (size_t)n * k; i++) {
			uint16_t h = f2h(f[i]);

			memcpy(o + 2 * i, &h, 2);
		}
		return o;
	case GGML_Q8_0:
		*bytes = nb * 34;
		p = o = malloc(*bytes);
		for (size_t b = 0; b < nb; b++, p += 34) {
			float amax = 0.0f, d;
			uint16_t h;

			for (unsigned j = 0; j < 32; j++)
				if (fabsf(f[b * 32 + j]) > amax)
					amax = fabsf(f[b * 32 + j]);
			d = amax / 127.0f;
			h = f2h(d);
			memcpy(p, &h, 2);
			for (unsigned j = 0; j < 32; j++)
				p[2 + j] = (uint8_t)(int8_t)lrintf(d ? f[b * 32 + j] / d : 0.0f);
		}
		return o;
	case GGML_Q4_0:
		*bytes = nb * 18;
		p = o = malloc(*bytes);
		for (size_t b = 0; b < nb; b++, p += 18) {
			float amax = 0.0f, vmax = 0.0f, d;
			uint16_t h;

			for (unsigned j = 0; j < 32; j++)
				if (fabsf(f[b * 32 + j]) > amax) {
					amax = fabsf(f[b * 32 + j]);
					vmax = f[b * 32 + j];
				}
			d = vmax / -8.0f;
			h = f2h(d);
			memcpy(p, &h, 2);
			for (unsigned j = 0; j < 16; j++) {
				int lo = (int)lrintf(d ? f[b * 32 + j] / d : 0.0f) + 8;
				int hi = (int)lrintf(d ? f[b * 32 + 16 + j] / d : 0.0f) + 8;

				lo = lo < 0 ? 0 : lo > 15 ? 15 : lo;
				hi = hi < 0 ? 0 : hi > 15 ? 15 : hi;
				p[2 + j] = (uint8_t)(lo | hi << 4);
			}
		}
		return o;
	}
	return NULL;
}

static int fails;

static void one(uint32_t type, unsigned n, unsigned k)
{
	struct gguf_tensor w;
	struct npu_tensor t;
	float *f = malloc((size_t)n * k * sizeof(*f));
	float *y0 = malloc(n * sizeof(float)), *y1 = malloc(n * sizeof(float));
	int8_t *keep;
	unsigned bad = 0, badadd = 0;
	void *data;

	for (size_t i = 0; i < (size_t)n * k; i++)
		f[i] = (frand() + frand() + frand()) * 0.02f * (i % 61 == 3 ? 9.0f : 1.0f);
	memset(&w, 0, sizeof(w));
	snprintf(w.name, sizeof(w.name), "osplit.%s.%ux%u", ggml_type_name(type), n, k);
	w.n_dims = 2;
	w.ne[0] = k;
	w.ne[1] = n;
	w.type = type;
	data = encode(type, f, n, k, &w.nbytes);
	w.data = data;
	memset(&t, 0, sizeof(t));
	if (npu_tensor_build(&t, &w) || !t.q) {
		printf("  %-28s build failed  FAIL\n", w.name);
		fails++;
		goto out;
	}
	keep = malloc((size_t)n * k);
	memcpy(keep, t.q, (size_t)n * k);
	/* the float half with the codes in place, the answer to hold */
	{
		int oi[8] = { 0, 1, (int)k / 2, (int)k - 1, 33, 7, 100 % (int)k, 31 };
		float ov[8] = { 3.0f, -2.5f, 40.0f, -11.0f, 0.5f, 7.0f, -1.0f, 2.0f };

		memset(y0, 0, n * sizeof(float));
		npu_outlier_add(&t, 8, oi, ov, y0, 0, n);
		npu_tensor_release_q(&t);
		if (t.q) {
			printf("  %-28s an int8 tensor kept its codes  FAIL\n", w.name);
			fails++;
		}
		/* in place: nothing cached */
		memset(y1, 0, n * sizeof(float));
		npu_outlier_add(&t, 8, oi, ov, y1, 0, n);
		badadd += memcmp(y0, y1, n * sizeof(float)) != 0;
		/* through the cache */
		npu_outlier_prepare(&t, 8, oi);
		memset(y1, 0, n * sizeof(float));
		npu_outlier_add(&t, 8, oi, ov, y1, 0, n);
		badadd += memcmp(y0, y1, n * sizeof(float)) != 0;
	}
	/* every column, NPU_OCOLS at a time through a fresh cache */
	for (unsigned c0 = 0; c0 < k; c0 += 8) {
		int oi[8];
		unsigned m = k - c0 < 8 ? k - c0 : 8;

		for (unsigned j = 0; j < m; j++)
			oi[j] = (int)(c0 + j);
		t.nocol = 0;
		npu_outlier_prepare(&t, m, oi);
		for (unsigned j = 0; j < m; j++)
			for (unsigned r = 0; r < n; r++)
				bad += t.ocol[(size_t)j * n + r] != keep[(size_t)r * k + c0 + j];
	}
	/* AND IT CAN FAIL: row 0's scale moved, row 0's largest code moves */
	{
		int c = 0;

		for (unsigned i = 1; i < k; i++)
			if (abs(keep[i]) > abs(keep[c]))
				c = (int)i;
		t.scale[0] *= 1.5f;
		t.nocol = 0;
		npu_outlier_prepare(&t, 1, &c);
		if (t.ocol[0] == keep[c]) {
			printf("  %-28s a moved scale left the code alone  FAIL\n", w.name);
			fails++;
		}
	}
	printf("  %-28s %u of %u codes differ from the build's, float half %s  %s\n",
	       w.name, bad, n * k, badadd ? "DIFFERS" : "equal",
	       bad || badadd ? "FAIL" : "ok");
	fails += bad || badadd;
	free(keep);
out:
	npu_tensor_free(&t);
	free(data);
	free(f);
	free(y0);
	free(y1);
}

/*
 * A 16 BIT ACTIVATION HAS NO FLOAT HALF. npu_matvec's A16 arm multiplies the
 * whole a->f, split channels included, so adding the half on top counts them
 * twice. v0.3.0 to v0.4.1 did, and charsiu_calibrate took its statistics from
 * that model. So: the same bits with the split on and off.
 */
static void a16(const char *knob, int w4)
{
	enum { N = 48, K = 4096 };   /* T = 32 needs K > 32 * 32 */
	struct gguf_tensor w;
	struct npu_tensor t;
	struct charsiu_act a, b;
	static float f[N * K], x[K], y0[N], y1[N];
	int bad;

	for (int i = 0; i < N * K; i++)
		f[i] = frand() * 0.02f;
	for (int i = 0; i < K; i++)
		x[i] = frand();
	x[5] = 900.0f;
	x[130] = -700.0f;
	memset(&w, 0, sizeof(w));
	snprintf(w.name, sizeof(w.name), "osplit.a16");
	w.n_dims = 2;
	w.ne[0] = K;
	w.ne[1] = N;
	w.type = GGML_F32;
	w.data = f;
	w.nbytes = sizeof(f);
	memset(&t, 0, sizeof(t));
	if (w4)
		setenv("CHARSIU_NPU_W4V", "1", 1);
	memset(&a, 0, sizeof(a));
	memset(&b, 0, sizeof(b));
	if (npu_tensor_build(&t, &w) || !!t.packed != w4 ||
	    charsiu_act_alloc(&a, K) || charsiu_act_alloc(&b, K)) {
		printf("  %s: set up failed  FAIL\n", knob);
		fails++;
		return;
	}
	setenv(knob, "1", 1);
	a.osplit = 1;
	b.osplit = 0;
	charsiu_act_set(&a, x, K);
	charsiu_act_set(&b, x, K);
	charsiu_act_q1(&a);
	charsiu_act_q1(&b);
	npu_matvec(&t, &a, y1, 0, N);
	npu_matvec(&t, &b, y0, 0, N);
	bad = memcmp(y0, y1, sizeof(y0)) != 0;
	printf("  %-20s int%d, %d channels split: %s  %s\n", knob, w4 ? 4 : 8,
	       (int)a.no, bad ? "counted twice" : "same bits",
	       bad || a.no < 1 ? "FAIL" : "ok");
	fails += bad || a.no < 1;
	unsetenv(knob);
	unsetenv("CHARSIU_NPU_W4V");
	charsiu_act_free(&a);
	charsiu_act_free(&b);
	npu_tensor_free(&t);
}

int main(void)
{
	struct gguf_tensor w;
	struct npu_tensor t;
	float *f;

	setenv("CHARSIU_NPU_ASPLIT", "1", 1);
	setenv("CHARSIU_NPU_QUANT", "1", 1);   /* or no eight bit activation at all */
	unsetenv("CHARSIU_NPU_W4V");
	printf("osplit_release: outlier codes from the gguf after release\n");
	one(GGML_F32, 96, 256);
	one(GGML_F16, 64, 1024);
	one(GGML_Q8_0, 130, 2048);
	one(GGML_Q4_0, 130, 2048);
	one(GGML_Q4_0, 33, 96);

	/* int4 codes went through the step search: they stay */
	f = malloc(64 * 256 * sizeof(*f));
	for (int i = 0; i < 64 * 256; i++)
		f[i] = frand() * 0.02f;
	memset(&w, 0, sizeof(w));
	snprintf(w.name, sizeof(w.name), "osplit.int4");
	w.n_dims = 2;
	w.ne[0] = 256;
	w.ne[1] = 64;
	w.type = GGML_F32;
	w.data = f;
	w.nbytes = 64 * 256 * 4;
	memset(&t, 0, sizeof(t));
	setenv("CHARSIU_NPU_W4V", "1", 1);
	if (npu_tensor_build(&t, &w) || !t.packed) {
		printf("  int4 build failed or not packed  FAIL\n");
		fails++;
	} else {
		npu_tensor_release_q(&t);
		printf("  int4 tensor keeps its codes under the split  %s\n", t.q ? "ok" : "FAIL");
		fails += !t.q;
	}
	unsetenv("CHARSIU_NPU_W4V");
	npu_tensor_free(&t);
	free(f);
	a16("CHARSIU_NPU_A16", 1);
	a16("CHARSIU_NPU_A16", 0);
	a16("CHARSIU_NPU_A16_W4", 1);
	printf("osplit_release: %s\n", fails ? "FAIL" : "ok");
	return fails ? 1 : 0;
}
