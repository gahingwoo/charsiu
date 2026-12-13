// SPDX-License-Identifier: MIT
/*
 * gguf_row_f32's NEON Q8_0 and Q4_0 rows against the scalar arithmetic.
 *
 * Staging dequantises every weight of the model through gguf_row_f32 before
 * it quantises it to int8, so a vector form that rounds differently would move
 * the RK3588's codes and its text. The reference here is the scalar loop
 * gguf.c keeps (and runs under CHARSIU_ROW_F32_SCALAR=1), written out again:
 * d = the block's fp16 scale as float, then d * (float)code. Every fp16 bit
 * pattern is used as a scale somewhere, subnormals, infinities and NaNs
 * included, and every code value appears.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_llm.h"

struct q8 { uint16_t d; int8_t qs[32]; };
struct q4 { uint16_t d; uint8_t qs[16]; };

static float h2f(uint16_t h)
{
	uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, b;
	float f;

	if (e == 0) {
		if (m == 0) {
			b = s;
		} else {
			e = 1;
			while (!(m & 0x400)) {
				m <<= 1;
				e--;
			}
			m &= 0x3ff;
			b = s | ((e + 112) << 23) | (m << 13);
		}
	} else if (e == 31) {
		b = s | 0x7f800000u | (m << 13);
	} else {
		b = s | ((e + 112) << 23) | (m << 13);
	}
	memcpy(&f, &b, 4);
	return f;
}

static uint32_t rs = 12345;

static uint32_t rnd(void)
{
	rs = rs * 1664525u + 1013904223u;
	return rs >> 8;
}

int main(void)
{
	enum { K = 32 * 4096 };   /* 16 rows of 4096 blocks: all 65536 scales */
	const unsigned rows = 16, nb = K / 32;
	struct q8 *b8 = malloc(sizeof(*b8) * nb * rows);
	struct q4 *b4 = malloc(sizeof(*b4) * nb * rows);
	float *got = malloc(sizeof(float) * K), *want = malloc(sizeof(float) * K);
	struct gguf_tensor w;
	unsigned bad8 = 0, bad4 = 0;

	for (unsigned i = 0; i < nb * rows; i++) {
		b8[i].d = b4[i].d = (uint16_t)i;     /* every fp16 pattern */
		for (unsigned j = 0; j < 32; j++)
			b8[i].qs[j] = (int8_t)(j < 2 ? (j ? 127 : -128) : (int)rnd());
		for (unsigned j = 0; j < 16; j++)
			b4[i].qs[j] = (uint8_t)(j == 0 ? 0xf0 : j == 1 ? 0x0f : rnd());
	}
	memset(&w, 0, sizeof(w));
	w.n_dims = 2;
	w.ne[0] = K;
	w.ne[1] = rows;
	for (unsigned r = 0; r < rows; r++) {
		w.type = GGML_Q8_0;
		w.data = b8;
		gguf_row_f32(&w, r, got);
		for (unsigned i = 0; i < nb; i++) {
			float d = h2f(b8[r * nb + i].d);

			for (unsigned j = 0; j < 32; j++)
				want[i * 32 + j] = d * (float)b8[r * nb + i].qs[j];
		}
		bad8 += memcmp(got, want, sizeof(float) * K) != 0;
		w.type = GGML_Q4_0;
		w.data = b4;
		gguf_row_f32(&w, r, got);
		for (unsigned i = 0; i < nb; i++) {
			const struct q4 *b = &b4[r * nb + i];
			float d = h2f(b->d);

			for (unsigned j = 0; j < 16; j++) {
				want[i * 32 + j] = d * (float)((b->qs[j] & 0x0f) - 8);
				want[i * 32 + j + 16] = d * (float)((b->qs[j] >> 4) - 8);
			}
		}
		bad4 += memcmp(got, want, sizeof(float) * K) != 0;
	}
	printf("gguf_row_f32 against the scalar arithmetic, %u rows of %u, every fp16 scale:\n"
	       "  Q8_0 %u rows differ, Q4_0 %u rows differ\n%s\n",
	       rows, (unsigned)K, bad8, bad4, bad8 || bad4 ? "FAIL" : "OK: identical");
	free(b8);
	free(b4);
	free(got);
	free(want);
	return bad8 || bad4;
}
