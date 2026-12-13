// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * charsiu_sample_nucleus (llama_sample) against the llama_sample it replaced,
 * copied below as it was: the same token AND the same rng state after every
 * call, on rows built to make a partial sort go wrong -- many probabilities
 * tied (coarse logits), ties straddling the gather threshold, flat rows at
 * high temperature where the nucleus is most of the vocabulary, one dominant
 * logit at a tiny temperature, every top_p from 0.05 to 0.99999 and the
 * values outside (0, 1) that take the old path, NaN and inf logits, small n,
 * and the full 151936. A control with the tie the other way round
 * (larger index first) must differ, so the rows do tie where it matters.
 *
 * Linked against the libc that builds it: a libc whose qsort did not keep
 * equal elements in order would make the reference itself differ here.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/samplerow.h"

/* ---- llama.c llama_sample before samplerow.h, verbatim ---- */
struct pair { float p; int32_t i; };

static int pair_desc(const void *a, const void *b)
{
	const struct pair *x = a, *y = b;

	return x->p < y->p ? 1 : x->p > y->p ? -1 : 0;
}

static int32_t ref_argmax(const float *logits, uint32_t n)
{
	int32_t best = 0;

	for (uint32_t i = 1; i < n; i++)
		if (logits[i] > logits[best])
			best = (int32_t)i;
	return best;
}

static int32_t ref_sample(const float *logits, uint32_t n, float temp, float top_p,
			  uint64_t *rng)
{
	struct pair *p;
	float sum = 0.0f, mx = logits[0], cum = 0.0f, r;
	int32_t out;
	uint32_t keep;

	if (temp <= 0.0f)
		return ref_argmax(logits, n);

	p = malloc((size_t)n * sizeof(*p));
	if (!p)
		return ref_argmax(logits, n);

	for (uint32_t i = 1; i < n; i++)
		if (logits[i] > mx)
			mx = logits[i];
	for (uint32_t i = 0; i < n; i++) {
		p[i].p = expf((logits[i] - mx) / temp);
		p[i].i = (int32_t)i;
		sum += p[i].p;
	}
	for (uint32_t i = 0; i < n; i++)
		p[i].p /= sum;

	qsort(p, n, sizeof(*p), pair_desc);

	if (top_p <= 0.0f || top_p >= 1.0f) {
		keep = n;
	} else {
		keep = n;
		for (uint32_t i = 0; i < n; i++) {
			cum += p[i].p;
			if (cum >= top_p) {
				keep = i + 1;
				break;
			}
		}
	}

	cum = 0.0f;
	for (uint32_t i = 0; i < keep; i++)
		cum += p[i].p;

	/* xorshift64*, so a seed reproduces a run exactly */
	*rng ^= *rng >> 12; *rng ^= *rng << 25; *rng ^= *rng >> 27;
	r = (float)((*rng * 2685821657736338717ull) >> 11) / 9007199254740992.0f;
	r *= cum;

	out = p[keep - 1].i;
	cum = 0.0f;
	for (uint32_t i = 0; i < keep; i++) {
		cum += p[i].p;
		if (r < cum) {
			out = p[i].i;
			break;
		}
	}

	free(p);
	return out;
}
/* ---- end of the copy ---- */

/* the control: ties the other way round, so it must differ somewhere */
static int desc_idx_rev(const void *a, const void *b)
{
	const struct charsiu_sp_pair *x = a, *y = b;

	if (x->p < y->p)
		return 1;
	if (x->p > y->p)
		return -1;
	return x->i > y->i ? -1 : x->i < y->i;
}

static int32_t ctrl_sample(const float *logits, uint32_t n, float temp, float top_p,
			   uint64_t *rng)
{
	struct charsiu_sp_pair *p = malloc((size_t)n * sizeof(*p));
	float sum = 0.0f, mx = logits[0], cum = 0.0f;
	uint32_t keep = n;
	int32_t out;

	for (uint32_t i = 1; i < n; i++)
		if (logits[i] > mx)
			mx = logits[i];
	for (uint32_t i = 0; i < n; i++) {
		p[i].p = expf((logits[i] - mx) / temp);
		p[i].i = (int32_t)i;
		sum += p[i].p;
	}
	for (uint32_t i = 0; i < n; i++)
		p[i].p /= sum;
	qsort(p, n, sizeof(*p), desc_idx_rev);
	if (top_p > 0.0f && top_p < 1.0f)
		for (uint32_t i = 0; i < n; i++) {
			cum += p[i].p;
			if (cum >= top_p) {
				keep = i + 1;
				break;
			}
		}
	out = charsiu_sp_draw(p, keep, rng);
	free(p);
	return out;
}

static uint64_t st = 0x9e3779b97f4a7c15ull;

static double urand(void)
{
	st ^= st << 13; st ^= st >> 7; st ^= st << 17;
	return (double)(st >> 11) / 9007199254740992.0;
}

static float nrand(void)
{
	double u = urand() + 1e-12, v = urand();

	return (float)(sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v));
}

static unsigned cases, fails, ctrl_cases, ctrl_differs, sorted_fails;

/* llama_sample as llama.c now has it, either arm of CHARSIU_SAMPLE_SORT */
static int32_t now_sample(const float *y, uint32_t n, float temp, float top_p,
			  uint64_t *rng, int sorted)
{
	int32_t out;

	if (temp <= 0.0f)
		return ref_argmax(y, n);
	out = sorted ? charsiu_sample_sorted(y, n, temp, top_p, rng)
		     : charsiu_sample_nucleus(y, n, temp, top_p, rng);
	return out < 0 ? ref_argmax(y, n) : out;
}

/* three seeds below 4096 elements, one on the vocabulary (the sorts are slow) */
static void check(const float *y, uint32_t n, float temp, float top_p, const char *what)
{
	for (unsigned s = 0; s < (n > 4096 ? 1u : 3u); s++) {
		uint64_t seed = 0x1234567ull + s * 0x9e3779b97f4a7c15ull;
		uint64_t ra = seed, rb = seed, rc = seed, rd = seed;
		int32_t want = ref_sample(y, n, temp, top_p, &ra);
		int32_t got = now_sample(y, n, temp, top_p, &rb, 0);
		int32_t srt = now_sample(y, n, temp, top_p, &rd, 1);

		cases++;
		if (got != want || ra != rb) {
			if (fails < 10)
				fprintf(stderr, "sample_fast: %s n=%u temp=%g top_p=%g seed %u:"
					" got %d want %d%s\n", what, n, (double)temp,
					(double)top_p, s, got, want,
					ra != rb ? " (rng differs)" : "");
			fails++;
		}
		if (srt != want || rd != ra)
			sorted_fails++;
		if (top_p > 0.0f && top_p < 1.0f && temp > 0.0f) {
			int32_t c = ctrl_sample(y, n, temp, top_p, &rc);

			ctrl_cases++;
			if (c != want)
				ctrl_differs++;
		}
	}
}

static const float temps[] = { 0.05f, 0.3f, 0.7f, 1.0f, 2.0f, 8.0f };
static const float tops[] = { 0.05f, 0.5f, 0.9f, 0.95f, 0.99f, 0.99999f };

static void sweep(const float *y, uint32_t n, const char *what)
{
	for (unsigned a = 0; a < sizeof(temps) / sizeof(temps[0]); a++)
		for (unsigned b = 0; b < sizeof(tops) / sizeof(tops[0]); b++)
			check(y, n, temps[a], tops[b], what);
}

int main(void)
{
	const uint32_t V = 151936;
	float *y = malloc((size_t)V * sizeof(*y));

	/* small n, every length to 64: random and coarse */
	for (uint32_t n = 1; n <= 64; n++) {
		for (uint32_t i = 0; i < n; i++)
			y[i] = 2.0f * nrand();
		sweep(y, n, "small random");
		for (uint32_t i = 0; i < n; i++)
			y[i] = (float)(int)(urand() * 4.0);
		sweep(y, n, "small coarse");
	}
	/* the vocabulary: a logit-like row (heavy upper tail), several draws */
	for (int rep = 0; rep < 2; rep++) {
		for (uint32_t i = 0; i < V; i++)
			y[i] = 2.5f * nrand();
		for (int k = 0; k < 40; k++)
			y[(uint32_t)(urand() * V)] = 10.0f + 4.0f * (float)urand();
		sweep(y, V, "vocab logit-like");
	}
	/* coarse: int8-dequant-like, thousands tied at each level */
	for (int rep = 0; rep < 2; rep++) {
		for (uint32_t i = 0; i < V; i++)
			y[i] = 0.25f * (float)(int)(urand() * 40.0);
		sweep(y, V, "vocab coarse ties");
	}
	/* a tied band at the top: 300 equal maxima, the rest far below */
	for (uint32_t i = 0; i < V; i++)
		y[i] = -10.0f + nrand();
	for (int k = 0; k < 300; k++)
		y[(uint32_t)(urand() * V)] = 5.0f;
	sweep(y, V, "vocab tied top band");
	/*
	 * ties ON the first threshold (2^-8): 200 tokens at p = 1/256 exactly
	 * cannot be built through expf, so put many equal logits where p lands
	 * near it and let the sweep's temperatures move them across
	 */
	for (uint32_t i = 0; i < V; i++)
		y[i] = -30.0f;
	for (int k = 0; k < 256; k++)
		y[(uint32_t)(urand() * V)] = 0.0f;
	sweep(y, V, "vocab 256 equal");
	/* flat: everything equal, then nearly so */
	for (uint32_t i = 0; i < V; i++)
		y[i] = 1.0f;
	sweep(y, V, "vocab flat");
	for (uint32_t i = 0; i < V; i++)
		y[i] = 0.01f * nrand();
	sweep(y, V, "vocab nearly flat");
	/* one dominant logit */
	for (uint32_t i = 0; i < V; i++)
		y[i] = nrand();
	y[777] = 60.0f;
	sweep(y, V, "vocab one dominant");

	/* the values that take the old path, and the non-finite rows */
	{
		static const float odd_tops[] = { 0.0f, -1.0f, 1.0f, 1.5f };
		static const float odd_temps[] = { 0.0f, -1.0f, 1.0f };

		for (uint32_t i = 0; i < 4096; i++)
			y[i] = 0.5f * (float)(int)(urand() * 10.0);
		for (unsigned a = 0; a < 3; a++)
			for (unsigned b = 0; b < 4; b++)
				check(y, 4096, odd_temps[a], odd_tops[b], "outside (0,1)");
		y[17] = NAN;
		sweep(y, 4096, "a NaN");
		y[17] = INFINITY;
		sweep(y, 4096, "an inf");
		y[17] = -INFINITY;
		sweep(y, 4096, "a -inf");
		for (uint32_t i = 0; i < 4096; i++)
			y[i] = -INFINITY;
		sweep(y, 4096, "all -inf");
	}

	printf("sample_fast: %u cases, %u differ (old code through the header: %u differ;"
	       " control differed %u of %u)\n",
	       cases, fails, sorted_fails, ctrl_differs, ctrl_cases);
	free(y);
	if (fails || sorted_fails)
		return 1;
	if (!ctrl_differs) {
		printf("sample_fast: the control never differed, the rows do not tie where it matters\n");
		return 1;
	}
	return 0;
}
