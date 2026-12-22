// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * llama_load against files whose tensors and shape keys disagree.
 *
 * The forward pass sizes its buffers from the keys and moves data by the
 * tensors' own ne[], so a file that says one thing in each writes past a
 * buffer. Each case is a whole tiny model with one thing changed. The
 * unchanged models are the control: they have to load and decode a token, so
 * a loader that refuses everything fails here too.
 *
 * With file names, only load each one and say whether it was accepted.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "charsiu_llm.h"

enum { LLAMA, PHI3, GEMMA4, NARCH };
static const char *const arch_name[NARCH] = { "llama", "phi3", "gemma4" };

/* 2 heads of 4 over 1 kv head, 8 wide, ff 16, 4 tokens, per-layer width 2 */
#define D 8
#define V 4
#define FF 16
#define HD 4
#define Q 8
#define KV 4
#define PL 2

struct tens { const char *name; unsigned archs; uint64_t ne0, ne1; };
struct ukey { const char *name; unsigned archs; uint32_t v; };

#define A(x) (1u << (x))
#define ALL (A(LLAMA) | A(PHI3) | A(GEMMA4))
#define LG (A(LLAMA) | A(GEMMA4))

static const struct tens tensors[] = {
	{ "token_embd.weight", ALL, D, V },
	{ "output.weight", ALL, D, V },
	{ "output_norm.weight", ALL, D, 1 },
	{ "rope_freqs.weight", LG, HD / 2, 1 },
	{ "rope_factors_short.weight", A(PHI3), HD / 2, 1 },
	{ "per_layer_token_embd.weight", A(GEMMA4), PL, V },
	{ "per_layer_model_proj.weight", A(GEMMA4), D, PL },
	{ "per_layer_proj_norm.weight", A(GEMMA4), PL, 1 },
	{ "blk.0.attn_norm.weight", ALL, D, 1 },
	{ "blk.0.ffn_norm.weight", ALL, D, 1 },
	{ "blk.0.attn_qkv.weight", A(PHI3), D, Q + 2 * KV },
	{ "blk.0.attn_q.weight", LG, D, Q },
	{ "blk.0.attn_k.weight", LG, D, KV },
	{ "blk.0.attn_v.weight", LG, D, KV },
	{ "blk.0.attn_output.weight", ALL, Q, D },
	{ "blk.0.attn_q.bias", A(LLAMA), Q, 1 },
	{ "blk.0.attn_k.bias", A(LLAMA), KV, 1 },
	{ "blk.0.attn_v.bias", A(LLAMA), KV, 1 },
	{ "blk.0.attn_q_norm.weight", LG, HD, 1 },
	{ "blk.0.attn_k_norm.weight", LG, HD, 1 },
	{ "blk.0.post_attention_norm.weight", LG, D, 1 },
	{ "blk.0.post_ffw_norm.weight", LG, D, 1 },
	{ "blk.0.ffn_gate.weight", LG, D, FF },
	{ "blk.0.ffn_up.weight", LG, D, FF },
	{ "blk.0.ffn_up.weight", A(PHI3), D, 2 * FF },
	{ "blk.0.ffn_down.weight", ALL, FF, D },
	{ "blk.0.inp_gate.weight", A(GEMMA4), D, PL },
	{ "blk.0.proj.weight", A(GEMMA4), PL, D },
	{ "blk.0.post_norm.weight", A(GEMMA4), D, 1 },
	{ "blk.0.layer_output_scale.weight", A(GEMMA4), 1, 1 },
};
#define NT (sizeof(tensors) / sizeof(tensors[0]))

static const struct ukey keys[] = {
	{ "embedding_length", ALL, D },
	{ "block_count", ALL, 1 },
	{ "attention.head_count", ALL, 2 },
	{ "attention.head_count_kv", ALL, 1 },
	{ "attention.key_length", ALL, HD },
	{ "feed_forward_length", ALL, FF },
	{ "context_length", ALL, 16 },
	{ "attention.key_length_swa", A(GEMMA4), HD },
	{ "embedding_length_per_layer_input", A(GEMMA4), PL },
};
#define NK (sizeof(keys) / sizeof(keys[0]))

/* what one file changes: a tensor's dim, a tensor left out, or a key */
struct change {
	int tensor, dim;	/* dim 0..2 is doubled, -1 leaves it out */
	const char *key;
	uint32_t v;
};

static void put(FILE *f, const void *p, size_t n)
{
	if (fwrite(p, 1, n, f) != n) {
		perror("write");
		exit(2);
	}
}

static void put32(FILE *f, uint32_t v) { put(f, &v, 4); }
static void put64(FILE *f, uint64_t v) { put(f, &v, 8); }
static void puts8(FILE *f, const char *s)
{
	put64(f, strlen(s));
	put(f, s, strlen(s));
}

static void pad32(FILE *f)
{
	static const uint8_t zero[32];

	put(f, zero, (size_t)(-ftell(f) & 31));
}

static void write_file(const char *path, int arch, const struct change *c)
{
	static const char *const tok[V] = { "<unk>", "<s>", "a", "b" };
	uint64_t ne[NT][3], off = 0;
	uint32_t nt = 0, nk = 0;
	FILE *f = fopen(path, "wb");
	char name[128];

	if (!f) {
		perror(path);
		exit(2);
	}
	for (size_t i = 0; i < NT; i++) {
		ne[i][0] = tensors[i].ne0;
		ne[i][1] = tensors[i].ne1;
		ne[i][2] = 1;
		if (!(tensors[i].archs & A(arch)) ||
		    (c->tensor == (int)i && c->dim < 0))
			ne[i][0] = 0;
		else if (c->tensor == (int)i)
			ne[i][c->dim] *= 2;
		nt += ne[i][0] != 0;
	}
	for (size_t i = 0; i < NK; i++)
		nk += !!(keys[i].archs & A(arch));

	put(f, "GGUF", 4);
	put32(f, 3);
	put64(f, nt);
	put64(f, nk + 4);
	puts8(f, "general.architecture");
	put32(f, GGUF_V_STRING);
	puts8(f, arch_name[arch]);
	puts8(f, "tokenizer.ggml.model");
	put32(f, GGUF_V_STRING);
	puts8(f, "llama");
	puts8(f, "tokenizer.ggml.tokens");
	put32(f, GGUF_V_ARRAY);
	put32(f, GGUF_V_STRING);
	put64(f, V);
	for (int i = 0; i < V; i++)
		puts8(f, tok[i]);
	puts8(f, "tokenizer.ggml.scores");
	put32(f, GGUF_V_ARRAY);
	put32(f, GGUF_V_F32);
	put64(f, V);
	for (int i = 0; i < V; i++)
		put32(f, 0);
	for (size_t i = 0; i < NK; i++) {
		if (!(keys[i].archs & A(arch)))
			continue;
		snprintf(name, sizeof(name), "%s.%s", arch_name[arch],
			 keys[i].name);
		puts8(f, name);
		put32(f, GGUF_V_U32);
		put32(f, c->key && !strcmp(c->key, keys[i].name) ?
			 c->v : keys[i].v);
	}
	for (size_t i = 0; i < NT; i++) {
		if (!ne[i][0])
			continue;
		puts8(f, tensors[i].name);
		put32(f, 3);
		for (int d = 0; d < 3; d++)
			put64(f, ne[i][d]);
		put32(f, GGML_F32);
		put64(f, off);
		off += (ne[i][0] * ne[i][1] * ne[i][2] * 4 + 31) & ~31ull;
	}
	pad32(f);
	for (size_t i = 0; i < NT; i++) {
		if (!ne[i][0])
			continue;
		for (uint64_t j = 0; j < ne[i][0] * ne[i][1] * ne[i][2]; j++) {
			/* norms, factors and scales near 1, weights small */
			float v = ne[i][1] == 1 ? 1.0f :
				  0.05f * (float)((int)((i * 7 + j * 5) % 11) - 5);

			put(f, &v, 4);
		}
		pad32(f);
	}
	if (fclose(f)) {
		perror(path);
		exit(2);
	}
}

static int loads(const char *path, int decode)
{
	struct llama_model m;
	struct llama_state *s;
	const float *lg;
	int ok = 1;

	memset(&m, 0, sizeof(m));
	if (llama_load(&m, path))
		return 0;
	if (decode) {
		s = llama_state_new(&m, 8);
		lg = s ? llama_forward(s, 2, 0) : NULL;
		ok = lg != NULL;
		for (int i = 0; ok && i < V; i++)
			ok = isfinite(lg[i]);
		if (s)
			llama_state_free(s);
	}
	llama_free(&m);
	return ok;
}

static int nfiles, bad;

static void expect(const char *path, int arch, const struct change *c,
		   int want, const char *what)
{
	int got;

	write_file(path, arch, c);
	got = loads(path, want);
	nfiles++;
	if (got == want)
		return;
	bad++;
	printf("FAIL %s, %s: %s\n", arch_name[arch], what,
	       got ? "loaded" : "refused, or did not decode");
}

int main(int argc, char **argv)
{
	static const struct { int arch; const char *key; uint32_t v; } kc[] = {
		{ LLAMA, "attention.head_count_kv", 0 },
		{ LLAMA, "attention.head_count_kv", 3 },
		{ LLAMA, "embedding_length", D / 2 },
		{ LLAMA, "attention.key_length", HD / 2 },
		{ LLAMA, "feed_forward_length", FF / 2 },
		{ PHI3, "feed_forward_length", FF / 2 },
		{ PHI3, "attention.key_length", HD / 2 },
		{ GEMMA4, "attention.key_length_swa", HD * 2 },
		{ GEMMA4, "embedding_length_per_layer_input", 0 },
		{ GEMMA4, "embedding_length_per_layer_input", PL / 2 },
	};
	char path[] = "/tmp/llama_shapes.XXXXXX", what[160];
	int fd;

	setenv("CHARSIU_NPU", "0", 1);
	if (argc > 1) {
		for (int i = 1; i < argc; i++) {
			int ok = loads(argv[i], 0);

			printf("%s %s\n", ok ? "loads  " : "REFUSED", argv[i]);
			bad += !ok;
		}
		return bad != 0;
	}
	fd = mkstemp(path);
	if (fd < 0) {
		perror("mkstemp");
		return 2;
	}
	close(fd);
	setvbuf(stdout, NULL, _IOLBF, 0);

	for (int a = 0; a < NARCH; a++) {
		struct change none = { -1, 0, NULL, 0 };

		expect(path, a, &none, 1, "unchanged");
		for (size_t i = 0; i < NT; i++) {
			if (!(tensors[i].archs & A(a)))
				continue;
			for (int d = 0; d < 3; d++) {
				struct change c = { (int)i, d, NULL, 0 };

				/* spare rows after phi3's last slice are
				 * never addressed */
				if (a == PHI3 && d == 1 &&
				    (strstr(tensors[i].name, "attn_qkv") ||
				     strstr(tensors[i].name, "ffn_up")))
					continue;
				snprintf(what, sizeof(what), "%s dim %d doubled",
					 tensors[i].name, d);
				expect(path, a, &c, 0, what);
			}
			if (strstr(tensors[i].name, ".bias")) {
				struct change c = { (int)i, -1, NULL, 0 };

				snprintf(what, sizeof(what), "no %s",
					 tensors[i].name);
				expect(path, a, &c, 0, what);
			}
		}
	}
	for (size_t i = 0; i < sizeof(kc) / sizeof(kc[0]); i++) {
		struct change c = { -1, 0, kc[i].key, kc[i].v };

		snprintf(what, sizeof(what), "%s = %u", kc[i].key, kc[i].v);
		expect(path, kc[i].arch, &c, 0, what);
	}
	unlink(path);
	printf("llama_shapes: %d files, %d wrong\n", nfiles, bad);
	return bad != 0;
}
