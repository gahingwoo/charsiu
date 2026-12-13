// SPDX-License-Identifier: MIT
/*
 * npu_tensor_build's eight bit vector path against its scalar loop.
 *
 * quant_rows quantises an int8 tensor (one scale a row) four lanes at a time
 * unless CHARSIU_QUANT8_SCALAR=1. Both have to give the same codes, the same
 * scales and the same row sums, bit for bit, or the RK3588's text moves with
 * the build. This builds each tensor both ways and compares; the shapes cover
 * a K the vector loop divides, one it does not (tail), a row of zeros (scale
 * 0), rows whose products land exactly on .5 (ties to even) and a row whose
 * largest value is negative.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_llm.h"

static uint64_t x = 0x243f6a8885a308d3ull;

static float frnd(void)
{
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	return (float)((int64_t)(x >> 11) - (1ll << 52)) / (float)(1ll << 52);
}

static int build(struct npu_tensor *t, const float *wf, uint64_t n, uint64_t k,
		 int scalar)
{
	struct gguf_tensor w;

	memset(&w, 0, sizeof(w));
	snprintf(w.name, sizeof(w.name), "blk.0.ffn_down.weight");
	w.n_dims = 2;
	w.ne[0] = k;
	w.ne[1] = n;
	w.type = GGML_F32;
	w.data = wf;
	w.nbytes = n * k * sizeof(float);
	memset(t, 0, sizeof(*t));
	if (scalar)
		setenv("CHARSIU_QUANT8_SCALAR", "1", 1);
	else
		unsetenv("CHARSIU_QUANT8_SCALAR");
	return npu_tensor_build(t, &w);
}

static int one(uint64_t n, uint64_t k)
{
	float *wf = malloc(n * k * sizeof(float));
	struct npu_tensor a, b;
	int bad = 0;

	for (uint64_t i = 0; i < n * k; i++)
		wf[i] = frnd() * (1.0f + (float)(i % 7));
	memset(wf + 1 * k, 0, k * sizeof(float));          /* row 1: all zero */
	for (uint64_t i = 0; i < k; i++)                     /* row 2: ties */
		wf[2 * k + i] = (float)((int)(i % 255) - 127) * 0.5f;
	wf[2 * k] = 127.0f;
	wf[3 * k + k - 1] = -1000.0f;                        /* row 3: negative max */
	if (build(&a, wf, n, k, 0) < 0 || build(&b, wf, n, k, 1) < 0) {
		printf("  build failed\n");
		return 1;
	}
	if (memcmp(a.q, b.q, n * k))
		bad |= 1;
	if (memcmp(a.scale, b.scale, n * sizeof(float)))
		bad |= 2;
	if (memcmp(a.wsum, b.wsum, n * sizeof(int32_t)))
		bad |= 4;
	printf("  %4llu x %5llu: codes %s, scales %s, sums %s\n",
	       (unsigned long long)n, (unsigned long long)k,
	       bad & 1 ? "DIFFER" : "same", bad & 2 ? "DIFFER" : "same",
	       bad & 4 ? "DIFFER" : "same");
	npu_tensor_free(&a);
	npu_tensor_free(&b);
	free(wf);
	return bad;
}

int main(void)
{
	int fail = 0;

	unsetenv("CHARSIU_NPU_W4");
	unsetenv("CHARSIU_NPU_W4V");
	unsetenv("CHARSIU_NPU_RMS");
	unsetenv("CHARSIU_NPU_CACHE");
	printf("int8 quantise, vector against scalar:\n");
	fail |= one(64, 1024);
	fail |= one(37, 1003);
	fail |= one(8, 12);
	fail |= one(5, 3);
	printf("%s\n", fail ? "FAIL" : "OK: identical");
	return fail != 0;
}
