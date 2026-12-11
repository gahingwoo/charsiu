/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
/*
 * A SAMPLED TOKEN SORTED THE WHOLE VOCABULARY TO READ THE TOP OF IT.
 *
 * llama_sample (--temp, and the server's "temperature") turned every logit
 * into a probability, then qsort()ed all n of them, 151936 (p, index) pairs
 * on Qwen3, through a function-pointer comparator, to walk the nucleus
 * (top_p 0.9, the default in charsiu_run and the only value charsiu_serve
 * uses) that is a few dozen to a few hundred of them long. On the desk
 * (tools/sample_bench, a logit-like row, temp 0.7, fastest of 30 under a
 * loaded VM) that was 16 ms a token against 0.4 ms now; an RK3588 decode
 * token is ~32 ms, so a sampled token waited half as long again on the host.
 *
 * Everything before the sort is kept, operation for operation: the maximum
 * (`> mx`, first to last), p = expf((l - mx) / temp), the float sum in index
 * order, p /= sum. Then, instead of sorting all n:
 *
 *   - gather, in index order, every p >= t (t = 2^-8, then 2^-14, 2^-20 ...,
 *     last 0, which gathers everything);
 *   - sort those by p descending, ties by index ascending (qsort for a few,
 *     a stable radix sort on the bits of p past 1024 of them);
 *   - walk them summing until cum >= top_p.
 *
 * Every pair left out is smaller than every pair gathered, so the gathered
 * pairs in that order ARE the first ones of the full order, and the walk sees
 * the same floats in the same order. If the walk runs out first, t drops and
 * the gather starts again; at t = 0 it is the full sort. The cumulative sum,
 * the xorshift draw and the scan after it are the old code's.
 *
 * "Ties by index ascending" is what the old qsort gave: glibc's qsort is a
 * merge sort at this size (2.38 in the board build, 2.39 on the desk; it only
 * falls back to its quicksort when the buffer is a quarter of RAM or cannot
 * be allocated), and a merge sort keeps equal elements in input order, which
 * is index order. tests/sample_fast.c holds the two against each other on
 * rows built to tie, so a libc that sorted otherwise would fail there.
 *
 * Not taken, the old code runs instead: top_p outside (0, 1) (keep = n, the
 * whole sorted sum is needed, and nothing in the tree uses it by default),
 * and a sum that is not finite (a NaN or an inf among the logits, where the
 * comparator stops being an order and the old answer is whatever the sort
 * left). CHARSIU_SAMPLE_SORT=1 forces the old code (llama.c) for an A/B.
 *
 * In a header of its own so the test and the bench can hold it against the
 * old code with no model.
 */
#ifndef CHARSIU_SAMPLEROW_H
#define CHARSIU_SAMPLEROW_H
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

struct charsiu_sp_pair { float p; int32_t i; };

static int charsiu_sp_desc(const void *a, const void *b)
{
	const struct charsiu_sp_pair *x = a, *y = b;

	return x->p < y->p ? 1 : x->p > y->p ? -1 : 0;
}

/* the same order, the tie made explicit: smaller index first */
static int charsiu_sp_desc_idx(const void *a, const void *b)
{
	const struct charsiu_sp_pair *x = a, *y = b;

	if (x->p < y->p)
		return 1;
	if (x->p > y->p)
		return -1;
	return x->i < y->i ? -1 : x->i > y->i;
}

/*
 * The order charsiu_sp_desc_idx gives, for a long run: an LSD radix sort on
 * the bits of p, which for a p >= +0 that is not NaN order as the floats do.
 * Keyed on their complement, so ascending keys are descending p, and every
 * pass is stable, so equal p keep the order they came in -- index order,
 * because the gather walks the row from 0. A pass whose digit is the same
 * for every pair moves nothing and is skipped. The result is in c.
 */
static inline void charsiu_sp_radix(struct charsiu_sp_pair *c,
				    struct charsiu_sp_pair *tmp, uint32_t cnt)
{
	static const unsigned shift[3] = { 0, 11, 22 };
	struct charsiu_sp_pair *src = c, *dst = tmp;
	uint32_t count[2048];

	for (unsigned pass = 0; pass < 3; pass++) {
		const unsigned sh = shift[pass];
		uint32_t sum = 0, used = 0;

		for (unsigned d = 0; d < 2048; d++)
			count[d] = 0;
		for (uint32_t i = 0; i < cnt; i++) {
			union { float f; uint32_t u; } k = { src[i].p };

			count[(~k.u >> sh) & 2047u]++;
		}
		for (unsigned d = 0; d < 2048; d++)
			used += count[d] != 0;
		if (used <= 1)
			continue;
		for (unsigned d = 0; d < 2048; d++) {
			uint32_t v = count[d];

			count[d] = sum;
			sum += v;
		}
		for (uint32_t i = 0; i < cnt; i++) {
			union { float f; uint32_t u; } k = { src[i].p };

			dst[count[(~k.u >> sh) & 2047u]++] = src[i];
		}
		{
			struct charsiu_sp_pair *x = src;

			src = dst;
			dst = x;
		}
	}
	if (src != c)
		for (uint32_t i = 0; i < cnt; i++)
			c[i] = src[i];
}

/* the walk after the sort, the old code's lines; p[0 .. keep) is the order */
static inline int32_t charsiu_sp_draw(const struct charsiu_sp_pair *p,
				      uint32_t keep, uint64_t *rng)
{
	float cum = 0.0f, r;
	int32_t out;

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
	return out;
}

/*
 * The old llama_sample from its malloc on, unchanged: the reference, and the
 * path for what the fast one does not take. Returns -1 if it cannot allocate
 * (the caller then answers with the argmax, as before).
 */
static inline int32_t charsiu_sample_sorted(const float *logits, uint32_t n,
					    float temp, float top_p, uint64_t *rng)
{
	struct charsiu_sp_pair *p;
	float sum = 0.0f, mx = logits[0], cum = 0.0f;
	int32_t out;
	uint32_t keep;

	p = malloc((size_t)n * sizeof(*p));
	if (!p)
		return -1;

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

	qsort(p, n, sizeof(*p), charsiu_sp_desc);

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
	out = charsiu_sp_draw(p, keep, rng);
	free(p);
	return out;
}

/* -1: cannot allocate, as above */
static inline int32_t charsiu_sample_nucleus(const float *logits, uint32_t n,
					     float temp, float top_p, uint64_t *rng)
{
	struct charsiu_sp_pair *c;
	float *q, sum = 0.0f, mx = logits[0], t = 1.0f / 256.0f;
	uint32_t keep = 0, cnt;
	int32_t out;

	if (!(top_p > 0.0f && top_p < 1.0f))
		return charsiu_sample_sorted(logits, n, temp, top_p, rng);
	q = malloc((size_t)n * sizeof(*q));
	c = malloc((size_t)n * 2 * sizeof(*c));
	if (!q || !c) {
		free(q);
		free(c);
		return charsiu_sample_sorted(logits, n, temp, top_p, rng);
	}
	for (uint32_t i = 1; i < n; i++)
		if (logits[i] > mx)
			mx = logits[i];
	for (uint32_t i = 0; i < n; i++) {
		q[i] = expf((logits[i] - mx) / temp);
		sum += q[i];
	}
	if (!isfinite(sum)) {
		free(q);
		free(c);
		return charsiu_sample_sorted(logits, n, temp, top_p, rng);
	}
	for (uint32_t i = 0; i < n; i++)
		q[i] /= sum;

	for (;;) {
		float cum = 0.0f;

		cnt = 0;
		for (uint32_t i = 0; i < n; i++)
			if (q[i] >= t) {
				c[cnt].p = q[i];
				c[cnt].i = (int32_t)i;
				cnt++;
			}
		if (cnt > 1024)
			charsiu_sp_radix(c, c + n, cnt);
		else
			qsort(c, cnt, sizeof(*c), charsiu_sp_desc_idx);
		for (uint32_t i = 0; i < cnt; i++) {
			cum += c[i].p;
			if (cum >= top_p) {
				keep = i + 1;
				break;
			}
		}
		if (keep)
			break;
		if (t == 0.0f) {
			keep = n;       /* never reached: the old code's keep = n */
			break;
		}
		/* a flat row: past a quarter of it, sort it all */
		t = t > 1e-30f && cnt < n / 4 ? t * (1.0f / 64.0f) : 0.0f;
	}
	out = charsiu_sp_draw(c, keep, rng);
	free(q);
	free(c);
	return out;
}

#endif
