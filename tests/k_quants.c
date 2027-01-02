// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * q5_0, q5_1, q2_K, q3_K, q4_K AND q5_K, AGAINST ggml's OWN DECODER.
 *
 * tests/k_quants.h holds blocks of random bytes and what ggml's Python
 * package (gguf 0.19.0, quants.dequantize) makes of them, by tests/k_quants.py.
 * Every value has to match, by gguf_row_f32, gguf_elem_f32 and gguf_matvec.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "k_quants.h"

int main(void)
{
	int bad = 0;

	for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
		const struct kcase *k = &cases[c];
		struct gguf_tensor w;
		float row[512], y[2] = { 0, 0 }, want = 0;
		float x[512];
		struct charsiu_act a;
		unsigned wrong = 0;

		memset(&w, 0, sizeof(w));
		memset(&a, 0, sizeof(a));
		snprintf(w.name, sizeof(w.name), "t");
		w.n_dims = 2;
		w.type = k->type;
		w.ne[0] = 256;
		w.ne[1] = 2;
		w.ne[2] = w.ne[3] = 1;
		w.data = k->raw;
		for (unsigned r = 0; r < 2; r++) {
			gguf_row_f32(&w, r, row);
			for (unsigned i = 0; i < 256; i++)
				wrong += row[i] != k->val[r * 256 + i] ||
					 gguf_elem_f32(&w, r, i) != row[i];
		}
		for (unsigned i = 0; i < 256; i++) {
			x[i] = (float)((int)(i * 37 % 101) - 50) / 50.0f;
			want += k->val[256 + i] * x[i];
		}
		a.f = x;
		gguf_matvec(&w, &a, y, 1, 1);
		if (fabsf(y[1] - want) > 1e-3f * (1.0f + fabsf(want)))
			wrong++;
		printf("  %s %s: %u of 513 wrong\n", wrong ? "FAIL" : "ok  ",
		       ggml_type_name(k->type), wrong);
		bad += wrong != 0;
	}
	printf("k_quants: %s\n", bad ? "FAILED" : "all passed");
	return bad ? 1 : 0;
}
