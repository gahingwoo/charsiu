// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 long-prompt attention (npu3588_lattn, CHARSIU_NPU3588_LATTN=1)
 * with the NPU replaced by the simulator, against a double reference.
 *
 * WHAT IS UNDER TEST is the whole arm between a float cache and a float
 * answer: the fp16 mirror in key blocks owned one core each, its mark across
 * chunks, the q pack in slabs, the scores round, the softmax across blocks,
 * the values round over whole blocks with the positions past T meeting zero
 * probabilities, and the sum over blocks. The simulator executes every
 * emitted stream against the buffer contents and refuses a read outside the
 * job's buffers, so a block left out of a job fails here.
 *
 * NOT EXACT, AND THE TOLERANCES SAY WHAT IS ROUNDED. The arm rounds the
 * values and the probabilities to fp16 (2^-11 relative each), and under
 * CHARSIU_NPU3588_LATTN_QK=1 also q and k. The rule is a worst |diff| per
 * layer call under TOL of the largest |reference| of that call.
 *
 * AND IT MUST BE ABLE TO FAIL: every call is also scored against the
 * reference of the NEXT position (a causal mask off by one), which has to land
 * past the tolerance, and the outputs must carry many distinct values.
 *
 * Cases, two layers each, 16 query heads over 8 kv heads (Qwen3's), hd 128:
 *   - chunks of 128 then a ragged 75 and a single row, through three key
 *     blocks, at 1, 2 and 3 cores, QK 3 and QK 1;
 *   - a mark caught up from below (the first chunks under LATTN_MIN go to the
 *     caller and are not mirrored; the first one above packs them);
 *   - a truncate into the middle of a block, the cache rewritten above it,
 *     and a chunk from there: a stale mirror fails;
 *   - QK 3 against QK 1 at large scores (q . k / sqrt(hd) spanning ~30): the
 *     split's worst error must be at most half the plain one's, or it is not
 *     doing anything;
 *   - gqa 4 (32 query heads over 8), two slabs a group;
 *   - the DECODE path (npu3588_dattn_begin/_mid/_end): one row at positions
 *     walking through three key blocks after a prompt chunk, kv heads
 *     [g0, g1) only, gqa 2 (rows padded to four) and 4 (four rows, none
 *     padded), QK 1 and 3, 1 to 3 cores. The heads outside [g0, g1) must not
 *     be written, and the answer must miss the reference of the window one
 *     position shorter;
 *   - the same at key blocks of 512 positions (CHARSIU_NPU3588_LATTN_KB=512;
 *     1024, the default, is every case above).
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_npu3588.h"

#define NL 2
#define HD 128
#define NKV 8
#define CTX 1536

static uint64_t rng = 88172645463325252ull;

static float urand(void)
{
	rng ^= rng << 13;
	rng ^= rng >> 7;
	rng ^= rng << 17;
	return (float)((rng >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

struct cache {
	unsigned nh;
	float *k, *v;      /* [l][t][NKV * HD] */
};

static void fill_rows(struct cache *c, unsigned l, unsigned t0, unsigned t1, float ks)
{
	for (unsigned t = t0; t < t1; t++)
		for (unsigned i = 0; i < NKV * HD; i++) {
			c->k[((size_t)l * CTX + t) * NKV * HD + i] = urand() * ks;
			c->v[((size_t)l * CTX + t) * NKV * HD + i] = urand();
		}
}

/* the rows scored: every seventh, the first four and the last two */
static int row_checked(unsigned r, unsigned m)
{
	return r % 7 == 0 || r < 4 || r + 2 >= m;
}

/* rows [0, m) at pos0.., causal over [0, pos + shift] clipped to T */
static void reference(const struct cache *c, unsigned l, const float *q, unsigned m,
		      int pos0, int shift, double *out)
{
	unsigned nh = c->nh, gqa = nh / NKV;
	double sc[CTX];
	float scale = 1.0f / sqrtf((float)HD);

	for (unsigned r = 0; r < m; r++)
		for (unsigned h = 0; h < nh; h++) {
			if (!row_checked(r, m))
				continue;
			const float *qh = q + ((size_t)r * nh + h) * HD;
			int pos = pos0 + (int)r + shift, T = pos0 + (int)m;
			double mx = -1e300, sum = 0;

			if (pos >= T)
				pos = T - 1;
			for (int t = 0; t <= pos; t++) {
				const float *kt = c->k + ((size_t)l * CTX + t) * NKV * HD + (h / gqa) * HD;
				double d = 0;

				for (unsigned i = 0; i < HD; i++)
					d += (double)qh[i] * kt[i];
				sc[t] = d * scale;
				if (sc[t] > mx)
					mx = sc[t];
			}
			for (int t = 0; t <= pos; t++) {
				sc[t] = exp(sc[t] - mx);
				sum += sc[t];
			}
			for (unsigned i = 0; i < HD; i++) {
				double o = 0;

				for (int t = 0; t <= pos; t++)
					o += sc[t] * c->v[((size_t)l * CTX + t) * NKV * HD + (h / gqa) * HD + i];
				out[((size_t)r * nh + h) * HD + i] = o / sum;
			}
		}
}

static int fails;

/* one layer call: run it, score it; returns the worst relative error, or -1 */
static double one(struct npu3588 *r, struct cache *c, unsigned l, unsigned m, int pos0,
		  float qs, double tol, const char *what)
{
	unsigned nh = c->nh;
	size_t cells = (size_t)m * nh * HD;
	float *q = malloc(cells * sizeof(float)), *out = calloc(cells, sizeof(float));
	double *ref = malloc(cells * sizeof(double)), *off = malloc(cells * sizeof(double));
	struct npu3588_attn_job a = {
		.m = m, .n_head = nh, .nkv = NKV, .hd = HD, .pos0 = pos0,
		.scale = 1.0f / sqrtf((float)HD), .qstride = (size_t)nh * HD,
		.k = c->k + (size_t)l * CTX * NKV * HD, .v = c->v + (size_t)l * CTX * NKV * HD,
		.kvt = NKV * HD, .kvh = HD, .ostride = (size_t)nh * HD,
	};
	double worst = 0, big = 0, woff = 0, rel;
	size_t distinct = 0, checked = 0;
	int rc;

	for (size_t i = 0; i < cells; i++)
		q[i] = urand() * qs;
	a.q = q;
	a.out = out;
	rc = npu3588_lattn(r, &a, l, NL, CTX);
	if (rc) {
		printf("  %-34s l%u m=%3u pos0=%4d: REFUSED\n", what, l, m, pos0);
		fails++;
		free(q); free(out); free(ref); free(off);
		return -1;
	}
	reference(c, l, q, m, pos0, 0, ref);
	reference(c, l, q, m, pos0, 1, off);
	for (size_t i = 0; i < cells; i++) {
		if (!row_checked((unsigned)(i / ((size_t)nh * HD)), m))
			continue;
		double d = fabs((double)out[i] - ref[i]), e = fabs((double)out[i] - off[i]);

		if (d > worst)
			worst = d;
		if (e > woff)
			woff = e;
		if (fabs(ref[i]) > big)
			big = fabs(ref[i]);
		checked++;
		if (i && out[i] != out[i - 1])
			distinct++;
	}
	rel = big > 0 ? worst / big : 1;
	{
		int ok = rel <= tol && (m == 1 || woff / big > tol) && distinct > checked / 2;

		printf("  %-34s l%u m=%3u pos0=%4d: worst %.2e of %.3f (%.2e), off by one %.2e  %s\n",
		       what, l, m, pos0, worst, big, rel, big > 0 ? woff / big : 0, ok ? "PASS" : "FAIL");
		if (!ok)
			fails++;
	}
	free(q); free(out); free(ref); free(off);
	return rel;
}

static struct npu3588 *fresh(const char *cores, const char *qk, const char *min)
{
	setenv("CHARSIU_NPU3588_CORES", cores, 1);
	setenv("CHARSIU_NPU3588_LATTN_QK", qk, 1);
	setenv("CHARSIU_NPU3588_LATTN_MIN", min, 1);
	return npu3588_open();
}

static void walk(const char *cores, const char *qk, double tol, unsigned nh,
		 unsigned nchunks, unsigned nl)
{
	struct cache c = { nh, calloc((size_t)NL * CTX * NKV * HD, sizeof(float)),
			   calloc((size_t)NL * CTX * NKV * HD, sizeof(float)) };
	struct npu3588 *r = fresh(cores, qk, "0");
	char what[64];
	int pos = 0;
	const unsigned ms[] = { 128, 128, 128, 128, 75, 1, 128, 128, 128, 128 };

	snprintf(what, sizeof(what), "cores %s QK %s heads %u", cores, qk, nh);
	if (!r) {
		printf("  %s: the backend would not open\n", what);
		fails++;
		return;
	}
	for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]) && i < nchunks; i++) {
		for (unsigned l = 0; l < nl; l++) {
			fill_rows(&c, l, (unsigned)pos, (unsigned)pos + ms[i], 1.0f);
			/* only the last chunks: the walk is about the blocks */
			one(r, &c, l, ms[i], pos, 1.0f, tol, what);
		}
		pos += (int)ms[i];
	}
	npu3588_close(r);
	free(c.k);
	free(c.v);
}


/* one decode row at pos0 through kv heads [g0, g1) */
static void dec(struct npu3588 *r, struct cache *c, unsigned l, int pos0, unsigned g0,
		unsigned g1, double tol, const char *what)
{
	unsigned nh = c->nh, gqa = nh / NKV;
	size_t cells = (size_t)nh * HD;
	float *q = malloc(cells * sizeof(float)), *out = malloc(cells * sizeof(float));
	double *ref = malloc(cells * sizeof(double)), *off = malloc(cells * sizeof(double));
	struct npu3588_attn_job a = {
		.m = 1, .n_head = nh, .nkv = NKV, .hd = HD, .pos0 = pos0,
		.scale = 1.0f / sqrtf((float)HD), .qstride = (size_t)nh * HD,
		.k = c->k + (size_t)l * CTX * NKV * HD, .v = c->v + (size_t)l * CTX * NKV * HD,
		.kvt = NKV * HD, .kvh = HD, .ostride = (size_t)nh * HD,
	};
	double worst = 0, big = 0, woff = 0;
	size_t distinct = 0, n = 0, touched = 0;
	int ok;

	for (size_t i = 0; i < cells; i++) {
		q[i] = urand();
		out[i] = 12345.0f;
	}
	a.q = q;
	a.out = out;
	if (npu3588_dattn_begin(r, &a, l, NL, CTX, g0, g1) || npu3588_dattn_mid(r) ||
	    npu3588_dattn_end(r)) {
		printf("  %-34s l%u pos0=%4d kv %u..%u: REFUSED or FAILED  FAIL\n", what, l, pos0, g0, g1);
		fails++;
		free(q); free(out); free(ref); free(off);
		return;
	}
	reference(c, l, q, 1, pos0, 0, ref);
	reference(c, l, q, 1, pos0 - 1, 0, off);
	for (size_t i = 0; i < cells; i++) {
		unsigned g = (unsigned)(i / HD) / gqa;

		if (g < g0 || g >= g1) {
			touched += out[i] != 12345.0f;
			continue;
		}
		double d = fabs((double)out[i] - ref[i]), e = fabs((double)out[i] - off[i]);

		if (d > worst)
			worst = d;
		if (e > woff)
			woff = e;
		if (fabs(ref[i]) > big)
			big = fabs(ref[i]);
		if (n++ && out[i] != out[i - 1])
			distinct++;
	}
	ok = big > 0 && worst / big <= tol && woff / big > tol && distinct > n / 2 && !touched;
	printf("  %-34s l%u pos0=%4d kv %u..%u: worst %.2e (%.2e), one shorter %.2e, %zu foreign "
	       "written  %s\n", what, l, pos0, g0, g1, worst, big > 0 ? worst / big : 0,
	       big > 0 ? woff / big : 0, touched, ok ? "PASS" : "FAIL");
	if (!ok)
		fails++;
	free(q); free(out); free(ref); free(off);
}

static void dec_walk(const char *cores, const char *qk, double tol, unsigned nh)
{
	struct cache c = { nh, calloc((size_t)NL * CTX * NKV * HD, sizeof(float)),
			   calloc((size_t)NL * CTX * NKV * HD, sizeof(float)) };
	struct npu3588 *r = fresh(cores, qk, "0");
	struct npu3588_attn_job a = { .m = 128, .n_head = nh, .nkv = NKV, .hd = HD,
				       .scale = 1.0f / sqrtf((float)HD), .qstride = (size_t)nh * HD,
				       .kvt = NKV * HD, .kvh = HD, .ostride = (size_t)nh * HD };
	const int pos[] = { 128, 129, 300, 511, 512, 513, 700, 1023, 1030, 1200 };
	const unsigned split[][2] = { { 0, 4 }, { 0, 8 }, { 3, 8 }, { 0, 1 }, { 5, 6 } };
	char what[64];
	float *qq = calloc((size_t)128 * nh * HD, sizeof(float));
	float *oo = calloc((size_t)128 * nh * HD, sizeof(float));

	snprintf(what, sizeof(what), "decode cores %s QK %s heads %u", cores, qk, nh);
	if (!r || !qq || !oo) {
		printf("  %s: no backend or memory  FAIL\n", what);
		fails++;
		return;
	}
	/* a prompt chunk first, so decode continues a mirror the prompt arm left */
	fill_rows(&c, 0, 0, 128, 1.0f);
	a.k = c.k;
	a.v = c.v;
	a.q = qq;
	a.out = oo;
	if (npu3588_lattn(r, &a, 0, NL, CTX)) {
		printf("  %s: the prompt chunk was refused  FAIL\n", what);
		fails++;
	}
	for (unsigned i = 0; i < sizeof(pos) / sizeof(pos[0]); i++) {
		/* the positions decode would have written since the last row */
		int from = i ? pos[i - 1] + 1 : 128;

		fill_rows(&c, 0, (unsigned)from, (unsigned)pos[i], 1.0f);
		/* the new position's key three times larger: its weight is what
		 * the window one shorter misses, by more than the tolerance */
		fill_rows(&c, 0, (unsigned)pos[i], (unsigned)pos[i] + 1, 3.0f);
		/* rows skipped here are mirrored on the next call from the mark */
		dec(r, &c, 0, pos[i], split[i % 5][0], split[i % 5][1], tol, what);
	}
	npu3588_close(r);
	free(qq);
	free(oo);
	free(c.k);
	free(c.v);
}

int main(void)
{
	struct npu3588 *r;

	setenv("CHARSIU_NPU3588_LATTN", "1", 1);
	setenv("CHARSIU_NPU_QUANT", "1", 1);
	unsetenv("CHARSIU_NPU3588_ATTN");
	unsetenv("CHARSIU_NPU3588_SIM_FAIL");
	printf("lattn_host: the RK3588 long-prompt attention, NPU simulated, against double\n");

	walk("3", "3", 4e-3, 16, 10, 2);
	walk("2", "3", 4e-3, 16, 9, 1);
	walk("1", "3", 4e-3, 16, 5, 1);
	walk("3", "1", 6e-3, 16, 9, 1);
	walk("3", "3", 4e-3, 32, 5, 1);
	dec_walk("3", "1", 2e-3, 32);
	dec_walk("3", "3", 2e-3, 32);
	dec_walk("2", "1", 2e-3, 16);
	dec_walk("1", "3", 2e-3, 16);
	dec_walk("3", "1", 2e-3, 16);
	/* key blocks of 512 (CHARSIU_NPU3588_LATTN_KB=512; the default is 1024) */
	setenv("CHARSIU_NPU3588_LATTN_KB", "512", 1);
	walk("3", "1", 6e-3, 32, 10, 1);
	walk("2", "3", 4e-3, 16, 10, 1);
	dec_walk("3", "1", 2e-3, 32);
	dec_walk("2", "3", 2e-3, 16);
	unsetenv("CHARSIU_NPU3588_LATTN_KB");

	/* the mark caught up from below, then a truncate into a block */
	{
		struct cache c = { 16, calloc((size_t)NL * CTX * NKV * HD, sizeof(float)),
				   calloc((size_t)NL * CTX * NKV * HD, sizeof(float)) };
		struct npu3588_attn_job a = { .m = 128, .n_head = 16, .nkv = NKV, .hd = HD };

		r = fresh("3", "3", "600");
		fill_rows(&c, 0, 0, 640, 1.0f);
		/* below the threshold the arm says no and mirrors nothing */
		for (int p = 0; p < 384; p += 128) {
			a.pos0 = p;
			if (!npu3588_lattn_wants(r, (unsigned)p + 128) &&
			    npu3588_lattn(r, &a, 0, NL, CTX) == 0) {
				printf("  under LATTN_MIN: taken, should be refused  FAIL\n");
				fails++;
			}
		}
		one(r, &c, 0, 128, 512, 1.0f, 4e-3, "caught up from 0 at pos0 512");
		/* truncate to 700 (inside block 1), rewrite 700.., run from 700 */
		fill_rows(&c, 0, 640, 900, 1.0f);
		one(r, &c, 0, 60, 640, 1.0f, 4e-3, "next chunk");
		npu3588_lattn_truncate(r, 650);
		fill_rows(&c, 0, 650, 900, 1.0f);
		one(r, &c, 0, 128, 650, 1.0f, 4e-3, "after a truncate to 650");
		npu3588_close(r);
		free(c.k);
		free(c.v);
	}

	/* QK 3 against QK 1 at large scores */
	{
		double e[2];
		const char *qk[2] = { "1", "3" };

		for (unsigned i = 0; i < 2; i++) {
			struct cache c = { 16, calloc((size_t)NL * CTX * NKV * HD, sizeof(float)),
					   calloc((size_t)NL * CTX * NKV * HD, sizeof(float)) };

			rng = 1234567;
			r = fresh("3", qk[i], "0");
			fill_rows(&c, 0, 0, 1100, 3.0f);
			e[i] = one(r, &c, 0, 128, 972, 3.0f, 2e-3, i ? "large scores, QK 3" : "large scores, QK 1");
			npu3588_close(r);
			free(c.k);
			free(c.v);
		}
		if (!(e[1] >= 0 && e[0] >= 0 && e[1] * 2 <= e[0])) {
			printf("  the q . k split does not halve the error (%.2e against %.2e)  FAIL\n",
			       e[1], e[0]);
			fails++;
		} else {
			printf("  the q . k split: %.2e against %.2e plain  PASS\n", e[1], e[0]);
		}
	}

	printf("lattn_host: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
	return fails ? 1 : 0;
}
