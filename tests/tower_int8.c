// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * A TOWER'S WEIGHTS ARE EIGHT BITS UNDER THE LANGUAGE MODEL'S SETTINGS.
 *
 * `charsiu` exports the language model's int4 settings, and a picture's tower
 * opens its device int8 in the same process. The quantiser read the settings
 * and made the tower's weights int4, in groups that device does not take: half
 * of them stayed on the CPU. And what the tower's cache key was made from
 * (INT8_LAYERS, the step table) stood for the language model's key too, which
 * chooses those later.
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"

#define N 64
#define K 768

static float data[N * K];
static int bad;

#define CHECK(c, what) do { \
	printf("  %s %s\n", (c) ? "ok  " : "FAIL", what); \
	bad += !(c); \
} while (0)

static int keyed(void)
{
	size_t len, i;
	const char *h = npu_wcache_ident(&len);

	for (i = 0; i + 2 < len; i++)
		if (h[i] == '|' && h[i + 1] == 'v')
			return 1;
	return 0;
}

int main(void)
{
	char a[] = "/tmp/charsiu-tower-a.XXXXXX", b[] = "/tmp/charsiu-tower-b.XXXXXX";
	struct charsiu_npu_pool p;
	struct npu_tensor t;
	struct gguf_tensor v, l;
	const struct npu_tensor *q;
	int fa = mkstemp(a), fb = mkstemp(b);

	if (fa < 0 || fb < 0)
		return 2;
	close(fa);
	close(fb);
	setenv("CHARSIU_NPU_W4V", "1", 1);
	setenv("CHARSIU_NPU_W4_GROUP", "384", 1);
	unsetenv("CHARSIU_NPU_INT8_LAYERS");
	unsetenv("CHARSIU_NPU_W4_ACLIP");
	for (size_t j = 0; j < N * K; j++)
		data[j] = (float)((int)(j * 2654435761u % 2001u) - 1000) / 1000.0f;
	memset(&v, 0, sizeof(v));
	v.n_dims = 2;
	v.ne[0] = K;
	v.ne[1] = N;
	v.ne[2] = v.ne[3] = 1;
	v.type = GGML_F32;
	v.data = data;
	v.nbytes = sizeof(data);
	l = v;
	snprintf(v.name, sizeof(v.name), "v.blk.0.attn_q.weight");
	snprintf(l.name, sizeof(l.name), "blk.0.attn_k.weight");

	charsiu_wcache_use(a, "tower");
	if (charsiu_pool_init(&p, 4, 0, 0, 0))
		return 2;
	q = charsiu_pool_get(&p, &v);
	CHECK(q && !q->packed && q->kgroup == K, "the tower's tensor: eight bits, one scale a row");
	CHECK(!keyed(), "no variant in the tower's cache key");

	memset(&t, 0, sizeof(t));
	setenv("CHARSIU_NPU_INT8_LAYERS", "0-3:ffn_down", 1);
	charsiu_wcache_use(b, "model");
	CHECK(!npu_tensor_build(&t, &l) && t.packed && t.kgroup == 384,
	      "the language model's after it: four bits, in its groups");
	CHECK(keyed(), "INT8_LAYERS, set after the tower, is in the model's cache key");

	charsiu_wcache_use(NULL, NULL);
	npu_tensor_free(&t);
	charsiu_pool_fini(&p);
	remove(a);
	remove(b);
	printf("tower_int8: %s\n", bad ? "FAILED" : "all passed");
	return bad ? 1 : 0;
}
