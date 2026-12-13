// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * CHARSIU_SCHED's RK3588 CPU share on the simulator, over a whole decode.
 *
 * Four layers of Qwen3-0.6B's decode calls (q+k+v, o, gate+up, down) for 40
 * tokens, the backend opened with CHARSIU_SCHED=1 and the simulator's cores
 * timed (CHARSIU_SCHED_SIM_NPU), so the controller in src/sched.h searches
 * every shape's share core by core, checks it against no share and freezes
 * it, and the register cache picks the shape up from there. EVERY OUTPUT OF
 * EVERY CALL is held to npu_matvec, the CPU w8a8 reference, bit for bit,
 * whatever split it ran at: the share moves on every round of the search,
 * so a split that changed a bit would show here, and so would a cached
 * round replayed at the wrong share.
 *
 * Three emulated boards: balanced cores; core 2 at 1/1.6 of the others'
 * rate; and a memory wall, where a full CPU share makes the cores four
 * times slower, on which no share must survive the check. Every shape must
 * be frozen by the end of each.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_llm.h"
#include "charsiu_npu3588.h"

static uint32_t xs = 0x2545f491u;

static float frand(void)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return (float)(xs >> 8) / 16777216.0f * 2.0f - 1.0f;
}

static float act_value(void)
{
	float v = frand() + frand() + frand();

	if ((xs & 255) == 7)
		v *= 12.0f;
	return v;
}

static int build(struct npu_tensor *t, unsigned n, unsigned k, const char *name)
{
	struct gguf_tensor w;
	float *f = malloc((size_t)n * k * sizeof(*f));
	int rc;

	if (!f)
		return -1;
	for (size_t i = 0; i < (size_t)n * k; i++)
		f[i] = frand() * 0.05f;
	memset(&w, 0, sizeof(w));
	snprintf(w.name, sizeof(w.name), "%s", name);
	w.n_dims = 2;
	w.ne[0] = k;
	w.ne[1] = n;
	w.type = GGML_F32;
	w.data = f;
	w.nbytes = (uint64_t)n * k * sizeof(*f);
	memset(t, 0, sizeof(*t));
	rc = npu_tensor_build(t, &w);
	free(f);
	return rc;
}

#define LAYERS 4
#define TOKENS 40

/* q, k, v, o, gate, up, down: Qwen3-0.6B's widths */
static const unsigned wn[7] = { 2048, 1024, 1024, 1024, 3072, 3072, 1024 };
static const unsigned wk[7] = { 1024, 1024, 1024, 2048, 1024, 1024, 3072 };
static const char *const wname[7] = { "attn_q", "attn_k", "attn_v", "attn_output",
				      "ffn_gate", "ffn_up", "ffn_down" };
static struct npu_tensor T[LAYERS][7];

/* one call of members g[0..ng): the backend against the reference */
static long call(struct npu3588 *r, const struct npu_tensor *const *g, unsigned ng,
		 const float *x, unsigned long *ncalls)
{
	unsigned k = (unsigned)g[0]->k, nb = (k + 31) / 32;
	int8_t q1[3072];
	float *R[4], *Y[4];
	struct charsiu_act a;
	long diff = 0;
	unsigned done;

	memset(&a, 0, sizeof(a));
	a.f = (float *)x;
	a.n = (int)k;
	a.nb = (int)nb;
	a.q1 = q1;
	a.npu_ok = 1;
	a.osplit = npu_osplit_on();
	charsiu_act_q1(&a);
	for (unsigned i = 0; i < ng; i++) {
		R[i] = malloc(g[i]->n * sizeof(float));
		Y[i] = malloc(g[i]->n * sizeof(float));
		memset(Y[i], 0x5a, g[i]->n * sizeof(float));
		npu_matvec(g[i], &a, R[i], 0, g[i]->n);
	}
	if (ng == 1)
		done = npu3588_matvec(r, g[0], &a, Y[0]) ? 0 : 1;
	else
		done = npu3588_matvec_group(r, g, ng, &a, Y);
	for (unsigned i = 0; i < ng; i++) {
		if (!(done >> i & 1))
			diff += (long)g[i]->n;      /* refused counts as wrong */
		else
			for (unsigned o = 0; o < g[i]->n; o++)
				diff += memcmp(&Y[i][o], &R[i][o], sizeof(float)) != 0;
		free(R[i]);
		free(Y[i]);
	}
	(*ncalls)++;
	return diff;
}

static int scenario(const char *label, const char *sim, int expect_none, int expect_core2)
{
	struct npu3588 *r;
	unsigned long ncalls = 0;
	long diff = 0;
	float x[3072];
	int ns, nfrozen = 0, bad = 0;
	unsigned sum[3] = { 0, 0, 0 };

	setenv("CHARSIU_SCHED", "1", 1);
	setenv("CHARSIU_SCHED_SPLIT", "1", 1);
	setenv("CHARSIU_SCHED_SIM_NPU", sim, 1);
	r = npu3588_open();
	if (!r) {
		printf("sched_r88: %s: the backend did not open\n", label);
		return 1;
	}
	for (int l = 0; l < LAYERS; l++)
		for (int i = 0; i < 7; i++)
			if (npu3588_prepare(r, &T[l][i])) {
				printf("sched_r88: %s: %s refused\n", label, T[l][i].name);
				npu3588_close(r);
				return 1;
			}
	for (int tok = 0; tok < TOKENS; tok++)
		for (int l = 0; l < LAYERS; l++) {
			const struct npu_tensor *qkv[3] = { &T[l][0], &T[l][1], &T[l][2] };
			const struct npu_tensor *o[1] = { &T[l][3] };
			const struct npu_tensor *gu[2] = { &T[l][4], &T[l][5] };
			const struct npu_tensor *dn[1] = { &T[l][6] };

			for (int i = 0; i < 3072; i++)
				x[i] = act_value();
			diff += call(r, qkv, 3, x, &ncalls);
			diff += call(r, o, 1, x, &ncalls);
			diff += call(r, gu, 2, x, &ncalls);
			diff += call(r, dn, 1, x, &ncalls);
		}
	ns = npu3588_sched_shape(r, 0, NULL, NULL, NULL);
	for (int i = 0; i < ns; i++) {
		unsigned fin[4] = { 0 };
		const char *nm = "?";
		int fr = 0;

		npu3588_sched_shape(r, (unsigned)i, fin, &nm, &fr);
		nfrozen += fr;
		printf("sched_r88: %s: %-28s %u/%u/%u%s\n", label, nm, fin[0], fin[1], fin[2],
		       fr ? "" : " NOT FROZEN");
		if (expect_none && (fin[0] || fin[1] || fin[2]))
			bad++;
		sum[0] += fin[0];
		sum[1] += fin[1];
		sum[2] += fin[2];
	}
	/* over the shapes: one shape's three cores can tie or swap on desk noise */
	if (expect_core2 && 2 * sum[2] <= sum[0] + sum[1])
		bad++;
	npu3588_report(r);
	npu3588_close(r);
	printf("sched_r88: %s: %lu calls, %ld outputs differ from the CPU w8a8 reference; "
	       "%d of %d shapes frozen%s\n", label, ncalls, diff, nfrozen, ns,
	       bad ? (expect_none ? "; A SHARE SURVIVED THE MEMORY WALL"
		      : "; THE SLOW CORE DID NOT GIVE THE CPU THE MOST") : "");
	return diff != 0 || nfrozen != ns || ns != 4 || bad;
}

int main(void)
{
	int fails = 0;

	setenv("CHARSIU_NPU_QUANT", "1", 1);
	unsetenv("CHARSIU_NPU3588_CPU_FRAC");
	unsetenv("CHARSIU_NPU3588_REGCACHE");
	unsetenv("CHARSIU_NPU3588_FLAG_WAIT");
	setenv("CHARSIU_NPU3588_CORES", "3", 1);
	charsiu_threads_start(4);
	for (int l = 0; l < LAYERS; l++)
		for (int i = 0; i < 7; i++) {
			char nm[64];

			snprintf(nm, sizeof(nm), "blk.%d.%s.weight", l, wname[i]);
			if (build(&T[l][i], wn[i], wk[i], nm)) {
				printf("sched_r88: could not build %s\n", nm);
				return 1;
			}
		}
	/* fixed us, ns a weight byte a core, the memory wall factor, slow cores */
	fails += scenario("balanced", "30,0.10,0,15,0.08", 0, 0);
	fails += scenario("core 2 slow", "30,0.10,0,15,0.08,2:1.6", 0, 1);
	fails += scenario("memory wall", "20,0.005,3,15,0.08", 1, 0);
	printf("sched_r88: %s\n", fails ? "FAILED" : "all passed");
	return fails ? 1 : 0;
}
