// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * The RK3588 weights rule (llama.c, charsiu_r88_w4_pick): int4 (W4A8) by
 * default when a step table that validates for this exact gguf sits beside
 * it AND the gguf is one W4A8 was validated on, or when the gguf is 4-bit
 * already (on its own calibration or its table); int8 (w8a8) for every other
 * case, and the two knobs that force either side. No model, no board:
 * the table state and the md5 are the inputs llama.c computes from the files.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_llm.h"

#define Q06 "18cb0a3651e57aba6743882c7bfd09b0"  /* Qwen3-0.6B-Q8_0.gguf */
#define Q17 "92c73a7fca33bef2890a40a45f703f8c"  /* Qwen3-1.7B-Q8_0.gguf */
#define Q06Q4 "45f23a28865da4194d4ad4517fcac430" /* Qwen3-0.6B-Q4_0.gguf */
#define L1B "85cbddab190a86de3aa3907aeb9142fd"  /* Llama-3.2-1B Q8_0 */
#define MIX "0-6:ffn_down,14-27:attn"

static int bad;

static void clear(void)
{
	static const char *const v[] = {
		"CHARSIU_NPU3588_W4", "CHARSIU_NPU_W4V", "CHARSIU_NPU_W4_GROUP",
		"CHARSIU_NPU_KMAX", "CHARSIU_NPU_W4_ACLIP", "CHARSIU_W4_FILE",
		"CHARSIU_NPU_INT8_LAYERS", "CHARSIU_NPU_ASPLIT",
	};
	size_t i;

	for (i = 0; i < sizeof(v) / sizeof(v[0]); i++)
		unsetenv(v[i]);
}

static int src4;        /* the gguf is q4_0/q4_1 (want4) */

static void want(const char *what, int table, const char *md5, int w4,
		 int forced, int tab, const char *layers)
{
	struct charsiu_r88_w4 p;

	charsiu_r88_w4_pick(table, md5, src4, &p);
	if (p.w4 != w4 || (w4 == 1 && (p.forced != forced || p.table != tab)) ||
	    (layers ? !p.int8_layers || strcmp(layers, p.int8_layers)
		    : p.int8_layers != NULL) ||
	    (w4 == 0 && !*p.why)) {
		printf("  FAIL %-44s w4 %d forced %d table %d layers %s (%s)\n",
		       what, p.w4, p.forced, p.table,
		       p.int8_layers ? p.int8_layers : "-", p.why);
		bad++;
	} else {
		printf("  ok   %-44s w4 %2d %s\n", what, p.w4, p.why);
	}
}

int main(void)
{
	enum { NONE = CHARSIU_ACLIP_TABLE_NONE, BADT = CHARSIU_ACLIP_TABLE_BAD,
	       OTHER = CHARSIU_ACLIP_TABLE_OTHER,
	       MATCH = CHARSIU_ACLIP_TABLE_MATCH };

	clear();
	/* the default picks int4 for the two validated files with a table */
	want("0.6B Q8_0, table validates", MATCH, Q06, 1, 0, 1, MIX);
	want("1.7B Q8_0, table validates", MATCH, Q17, 1, 0, 1, NULL);
	/* what the runner exports on every board run */
	setenv("CHARSIU_NPU_KMAX", "1024", 1);
	setenv("CHARSIU_NPU_W4_GROUP", "1024", 1);
	want("0.6B Q8_0, KMAX/group 1024 exported", MATCH, Q06, 1, 0, 1, MIX);
	clear();
	setenv("CHARSIU_NPU_INT8_LAYERS", "0-1", 1);
	want("0.6B, the caller's INT8_LAYERS kept", MATCH, Q06, 1, 0, 1, NULL);
	setenv("CHARSIU_NPU_INT8_LAYERS", "", 1);
	want("0.6B, INT8_LAYERS= (empty) kept", MATCH, Q06, 1, 0, 1, NULL);
	clear();

	/* and int8 for everything else */
	want("no table", NONE, NULL, 0, 0, 0, NULL);
	want("not a charsiu table", BADT, NULL, 0, 0, 0, NULL);
	want("table for another file (wrong md5)", OTHER, NULL, 0, 0, 0, NULL);
	want("other model with its own table (Llama)", MATCH, L1B, 0, 0, 0, NULL);
	want("same model, Q4_0 file, its own table", MATCH, Q06Q4, 0, 0, 0, NULL);
	setenv("CHARSIU_NPU_W4_GROUP", "2048", 1);
	want("group 2048", MATCH, Q06, 0, 0, 0, NULL);
	clear();
	setenv("CHARSIU_NPU_KMAX", "2048", 1);
	want("K slice 2048", MATCH, Q06, 0, 0, 0, NULL);
	clear();
	setenv("CHARSIU_NPU_W4_ACLIP", "0", 1);
	want("CHARSIU_NPU_W4_ACLIP=0 (plain steps asked)", MATCH, Q06, 0, 0, 0, NULL);
	clear();
	setenv("CHARSIU_W4_FILE", "x.w4g", 1);
	want("CHARSIU_W4_FILE set", MATCH, Q06, 0, 0, 0, NULL);
	clear();
	setenv("CHARSIU_NPU_W4V", "0", 1);
	want("CHARSIU_NPU_W4V=0", MATCH, Q06, 0, 0, 0, NULL);
	setenv("CHARSIU_NPU_W4V", "1", 1);
	want("CHARSIU_NPU_W4V=1 alone: not decided here", MATCH, Q06, -1, 0, 0, NULL);
	clear();

	/* the knob */
	setenv("CHARSIU_NPU3588_W4", "0", 1);
	want("knob 0, 0.6B with its table", MATCH, Q06, 0, 0, 0, NULL);
	want("knob 0, 1.7B with its table", MATCH, Q17, 0, 0, 0, NULL);
	setenv("CHARSIU_NPU3588_W4", "", 1);
	want("knob empty = 0", MATCH, Q06, 0, 0, 0, NULL);
	setenv("CHARSIU_NPU3588_W4", "1", 1);
	want("knob 1, no table", NONE, NULL, 1, 1, 0, NULL);
	want("knob 1, Llama with its table", MATCH, L1B, 1, 1, 1, NULL);
	want("knob 1, 0.6B: no mix added", MATCH, Q06, 1, 1, 1, NULL);
	setenv("CHARSIU_NPU_W4V", "0", 1);
	want("knob 1 beats CHARSIU_NPU_W4V=0", OTHER, NULL, 1, 1, 0, NULL);
	clear();

	/*
	 * A 4-bit gguf (q4_0 / q4_1): int4 on its own calibration with no
	 * table beside it, on the published steps with one, and int8 where
	 * neither can be had or the caller said so.
	 */
	src4 = 1;
	{
		struct charsiu_r88_w4 p;

		charsiu_r88_w4_pick(NONE, NULL, 1, &p);
		if (p.w4 != 1 || !p.selfcal || p.table || p.forced ||
		    !p.int8_layers || strcmp(p.int8_layers, "0-1")) {
			printf("  FAIL 4-bit gguf, no table: w4 %d selfcal %d (%s)\n",
			       p.w4, p.selfcal, p.why);
			bad++;
		} else {
			printf("  ok   %-44s w4 %2d %s\n", "4-bit gguf, no table",
			       p.w4, p.why);
		}
	}
	want("4-bit gguf, its own published table", MATCH, Q06Q4, 1, 0, 1, "0-1");
	setenv("CHARSIU_NPU_INT8_LAYERS", "", 1);
	want("4-bit gguf, the caller's INT8_LAYERS= kept", MATCH, Q06Q4, 1, 0, 1, NULL);
	clear();
	want("4-bit gguf, table for another file", OTHER, NULL, 0, 0, 0, NULL);
	want("4-bit gguf, not a charsiu table", BADT, NULL, 0, 0, 0, NULL);
	setenv("CHARSIU_ACLIP_SELFCAL", "0", 1);
	want("4-bit gguf, CHARSIU_ACLIP_SELFCAL=0", NONE, NULL, 0, 0, 0, NULL);
	unsetenv("CHARSIU_ACLIP_SELFCAL");
	setenv("CHARSIU_NPU3588_W4", "0", 1);
	want("4-bit gguf, knob 0", NONE, NULL, 0, 0, 0, NULL);
	clear();
	setenv("CHARSIU_NPU_W4_GROUP", "2048", 1);
	want("4-bit gguf, group 2048", NONE, NULL, 0, 0, 0, NULL);
	clear();
	want("4-bit 0.6B, validated entry still gets its mix", MATCH, Q06, 1, 0, 1, MIX);
	src4 = 0;

	/* the RK3576's half of the same table: the 0.6B's mix, all int4 for
	 * the 1.7B (validated so); for any other file k and v at eight bits on
	 * the architectures that was measured on, all int4 on the rest */
	{
		static const char *in[] = { "llama", "gemma3" };
		static const char *out[] = { "qwen3", "qwen2", "phi3",
					     "smollm3", "gemma4", "gemma",
					     "gemma3n", "llama4", "", NULL };
		static const char *file[] = { L1B, Q06Q4, NULL };
		int ours, wrong = 0;
		const char *m = charsiu_r76_int8_default(Q06, "qwen3", &ours);

		wrong |= !m || strcmp(m, MIX) || ours;
		wrong |= charsiu_r76_int8_default(Q17, "qwen3", &ours) || ours;
		for (size_t f = 0; f < 3; f++) {
			for (size_t a = 0; a < sizeof(in) / sizeof(in[0]); a++) {
				const char *o = charsiu_r76_int8_default(file[f],
							in[a], &ours);

				wrong |= !o || !ours ||
					 strcmp(o, "0-999:attn_k+attn_v");
			}
			for (size_t a = 0; a < sizeof(out) / sizeof(out[0]); a++)
				wrong |= charsiu_r76_int8_default(file[f],
						out[a], &ours) || ours;
		}
		if (wrong) {
			printf("  FAIL rk3576 INT8_LAYERS default\n");
			bad++;
		} else {
			printf("  ok   rk3576: 0.6B Q8_0 gets %s, 1.7B Q8_0 none, "
			       "llama and gemma3 k and v, the rest none\n", m);
		}
		setenv("CHARSIU_NPU_INT8_LAYERS", "", 1);
		if (charsiu_r76_int8_default(Q06, "qwen3", &ours) ||
		    charsiu_r76_int8_default(L1B, "llama", &ours) || ours) {
			printf("  FAIL rk3576: the caller's INT8_LAYERS= lost\n");
			bad++;
		} else {
			printf("  ok   rk3576: the caller's INT8_LAYERS wins\n");
		}
		/* "none" is the empty value for a caller that cannot pass one */
		setenv("CHARSIU_NPU_W4V", "1", 1);
		setenv("CHARSIU_NPU_INT8_LAYERS", "none", 1);
		wrong = charsiu_r76_int8_default(Q06, "qwen3", &ours) ||
			charsiu_r76_int8_default(L1B, "llama", &ours) || ours ||
			npu_int8_layers() ||
			npu_weight_bits("blk.0.ffn_down.weight") != 4;
		setenv("CHARSIU_NPU_INT8_LAYERS", "0-1", 1);
		wrong |= !npu_int8_layers() ||
			 npu_weight_bits("blk.0.ffn_down.weight") != 8 ||
			 npu_weight_bits("blk.2.ffn_down.weight") != 4;
		printf("  %s rk3576: INT8_LAYERS=none is all int4\n",
		       wrong ? "FAIL" : "ok  ");
		bad += wrong;
		clear();
	}
	/* int4 without a table: every file that has none, and qwen2 */
	{
		static const char d[] = "0-999:attn_k+attn_v+ffn_down";
		static const char *arch[] = { "llama", "gemma3", "qwen3",
					      "phi3", "", NULL };
		int wrong = 0;

		for (int c = 0; c < 2; c++) {   /* 0 only keeps it from making one */
			for (size_t a = 0; a < sizeof(arch) / sizeof(arch[0]); a++) {
				const char *n = charsiu_r76_notable(NONE, arch[a]);
				const char *o = charsiu_r76_notable(
						CHARSIU_ACLIP_TABLE_OTHER, arch[a]);

				wrong |= !n || strcmp(n, d) || !o || strcmp(o, d) ||
					 charsiu_r76_notable(MATCH, arch[a]);
			}
			wrong |= !charsiu_r76_notable(MATCH, "qwen2") ||
				 !charsiu_r76_notable(NONE, "qwen2");
			setenv("CHARSIU_ACLIP_SELFCAL", "0", 1);
		}
		setenv("CHARSIU_ACLIP_SELFCAL", "1", 1);
		wrong |= charsiu_r76_notable(NONE, "llama") ||
			 charsiu_r76_notable(MATCH, "qwen2");
		unsetenv("CHARSIU_ACLIP_SELFCAL");
		printf("  %s rk3576: no table is k, v and ffn_down at eight bits\n",
		       wrong ? "FAIL" : "ok  ");
		bad += wrong;
	}
	/* and the outlier split: off for that same entry, on for the rest */
	if (charsiu_r76_asplit_default(Q06) || !charsiu_r76_asplit_default(Q17) ||
	    !charsiu_r76_asplit_default(L1B) ||
	    !charsiu_r76_asplit_default(Q06Q4) ||
	    !charsiu_r76_asplit_default(NULL)) {
		printf("  FAIL rk3576 ASPLIT default\n");
		bad++;
	} else {
		printf("  ok   rk3576: 0.6B Q8_0 without the split, others with\n");
	}
	for (int v = 0; v < 2; v++) {
		setenv("CHARSIU_NPU_ASPLIT", v ? "1" : "0", 1);
		/* 1 is "leave the variable alone", so the caller's value is
		 * what npu_osplit_on reads, on either model */
		if (!charsiu_r76_asplit_default(Q06) ||
		    !charsiu_r76_asplit_default(L1B)) {
			printf("  FAIL rk3576: the caller's ASPLIT=%d lost\n", v);
			bad++;
		} else {
			printf("  ok   rk3576: the caller's ASPLIT=%d wins\n", v);
		}
	}
	clear();

	if (bad) {
		printf("r88_w4_pick: %d FAILED\n", bad);
		return 1;
	}
	printf("r88_w4_pick: all cases as the rule says\n");
	return 0;
}
