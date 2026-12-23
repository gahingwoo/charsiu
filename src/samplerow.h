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

/* xorshift64*, so a seed reproduces a run exactly: 53 bits, one step */
static inline uint64_t charsiu_sp_next(uint64_t *rng)
{
	if (!*rng)		/* xorshift never leaves 0 */
		*rng = 0x9e3779b97f4a7c15ull;
	*rng ^= *rng >> 12; *rng ^= *rng << 25; *rng ^= *rng >> 27;
	return (*rng * 2685821657736338717ull) >> 11;
}

/* the walk after the sort, the old code's lines; p[0 .. keep) is the order */
static inline int32_t charsiu_sp_draw(const struct charsiu_sp_pair *p,
				      uint32_t keep, uint64_t *rng)
{
	float cum = 0.0f, r;
	int32_t out;

	for (uint32_t i = 0; i < keep; i++)
		cum += p[i].p;

	r = (float)charsiu_sp_next(rng) / 9007199254740992.0f;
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

/*
 * The nucleus the fast draw walks: c[0 .. keep) in the draw's order, each
 * c[i].p the probability after temperature (not yet renormalised to the
 * nucleus). q is n floats and c is 2n pairs of scratch. Returns keep, or 0
 * where the fast path does not apply (top_p outside (0, 1), a sum that is
 * not finite): the caller then takes charsiu_sp_nucleus_sorted.
 */
static inline uint32_t charsiu_sp_nucleus_fast(const float *logits, uint32_t n,
					       float temp, float top_p,
					       struct charsiu_sp_pair *c,
					       float *q)
{
	float sum = 0.0f, mx = logits[0], t = 1.0f / 256.0f;
	uint32_t keep = 0, cnt;

	if (!(top_p > 0.0f && top_p < 1.0f))
		return 0;
	for (uint32_t i = 1; i < n; i++)
		if (logits[i] > mx)
			mx = logits[i];
	for (uint32_t i = 0; i < n; i++) {
		q[i] = expf((logits[i] - mx) / temp);
		sum += q[i];
	}
	if (!isfinite(sum))
		return 0;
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
	return keep;
}

/* charsiu_sample_sorted's nucleus, into c (n pairs): its lines, not a draw */
static inline uint32_t charsiu_sp_nucleus_sorted(const float *logits,
						 uint32_t n, float temp,
						 float top_p,
						 struct charsiu_sp_pair *c)
{
	float sum = 0.0f, mx = logits[0], cum = 0.0f;
	uint32_t keep = n;

	for (uint32_t i = 1; i < n; i++)
		if (logits[i] > mx)
			mx = logits[i];
	for (uint32_t i = 0; i < n; i++) {
		c[i].p = expf((logits[i] - mx) / temp);
		c[i].i = (int32_t)i;
		sum += c[i].p;
	}
	for (uint32_t i = 0; i < n; i++)
		c[i].p /= sum;
	qsort(c, n, sizeof(*c), charsiu_sp_desc);
	if (top_p > 0.0f && top_p < 1.0f)
		for (uint32_t i = 0; i < n; i++) {
			cum += c[i].p;
			if (cum >= top_p) {
				keep = i + 1;
				break;
			}
		}
	return keep;
}

/* -1: cannot allocate, as above */
static inline int32_t charsiu_sample_nucleus(const float *logits, uint32_t n,
					     float temp, float top_p, uint64_t *rng)
{
	struct charsiu_sp_pair *c;
	float *q;
	uint32_t keep;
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
	keep = charsiu_sp_nucleus_fast(logits, n, temp, top_p, c, q);
	if (!keep) {
		free(q);
		free(c);
		return charsiu_sample_sorted(logits, n, temp, top_p, rng);
	}
	out = charsiu_sp_draw(c, keep, rng);
	free(q);
	free(c);
	return out;
}

/*
 * SPECULATIVE SAMPLING: WHICH TOKENS A PASS COMMITS WHEN THE RUN SAMPLES.
 *
 * A pass has scored rows 0 .. d of a batch: row i is the distribution at the
 * position after drafts 0 .. i-1, and drafts[i] is the token proposed there.
 * The drafter (prompt lookup) is deterministic, so a draft is a one-hot
 * proposal q(x) = 1, and the lossless rule for it is
 *
 *   accept x with probability min(1, p(x) / q(x)) = p(x);
 *   on rejection draw from (p - q)+ renormalised, which is p with x removed;
 *   if all d drafts are accepted, draw one more token from row d.
 *
 * where p is the distribution plain sampling would draw from at that
 * position: temperature, then the top_p nucleus, renormalised to it. The
 * token committed at each position is then distributed exactly as plain
 * sampling's, and the probability of accepting x is p(x).
 *
 * TWO WAYS TO RUN THAT RULE, ONE DISTRIBUTION.
 *
 *   CHARSIU_SPEC_SAMPLE=1, "match": draw y from row i with the plain sampler
 *   itself and accept the draft iff y == x. P(accept) = P(y = x) = p(x), and
 *   given rejection y is p conditioned on y != x, which is p with x removed
 *   and renormalised: the rule above, term for term. It draws exactly ONE
 *   number per committed token, in order, from the same xorshift stream with
 *   the same arithmetic as the plain loop -- so for a fixed seed the text is
 *   the plain sampled text, token for token, as long as a verify row holds
 *   the same bits as a single step (it does on every path spec_identity.sh
 *   checks). The drafts, the width and the cost policy only decide how many
 *   tokens a weight read yields, exactly as under greedy, which is also why
 *   a seed reproduces under CHARSIU_SPEC=auto even though auto's widths
 *   depend on measured times.
 *
 *   CHARSIU_SPEC_SAMPLE=2, "residual": the rule written out -- a uniform u,
 *   accept iff u < p(x), else a draw over the nucleus with x left out. One
 *   number per judged draft, one more per rejection, one for the bonus: a
 *   seed reproduces for a given sequence of draft widths (forced --spec K),
 *   and the text is NOT the plain loop's for the same seed. It is here as
 *   the second arm of the statistical test and of a board A/B, not as the
 *   default.
 *
 * At temp <= 0 both reduce to greedy: the plain sampler is then the argmax,
 * and the match rule is the greedy verifier. tests/spec_sample.c holds both
 * rules to the exact distribution, and holds the match rule to the plain
 * loop's tokens seed for seed.
 */
typedef int32_t (*charsiu_pick_fn)(const float *, uint32_t, float, float,
				   uint64_t *);

/*
 * The residual rule at one row. Returns x when accepted (*ok = 1), else the
 * replacement drawn from the nucleus without x (*ok = 0). One uniform for the
 * test, always, so the stream does not depend on where x fell; one more on
 * rejection. -1: cannot allocate.
 */
static inline int32_t charsiu_spec_judge(const float *logits, uint32_t n,
					 float temp, float top_p, int32_t x,
					 uint64_t *rng, int *ok)
{
	struct charsiu_sp_pair *c = malloc((size_t)n * 2 * sizeof(*c));
	float *q = malloc((size_t)n * sizeof(*q));
	uint32_t keep, j;
	double cum = 0.0, px = 0.0, rest = 0.0, u;
	int32_t out;

	*ok = 0;
	if (!c || !q) {
		free(c);
		free(q);
		return -1;
	}
	keep = charsiu_sp_nucleus_fast(logits, n, temp, top_p, c, q);
	if (!keep)
		keep = charsiu_sp_nucleus_sorted(logits, n, temp, top_p, c);
	j = keep;
	for (uint32_t i = 0; i < keep; i++) {
		cum += c[i].p;
		if (c[i].i == x) {
			j = i;
			px = c[i].p;
		}
	}
	u = (double)charsiu_sp_next(rng) / 9007199254740992.0;
	if (u * cum < px) {
		*ok = 1;
		free(c);
		free(q);
		return x;
	}
	for (uint32_t i = 0; i < keep; i++)
		if (i != j)
			rest += c[i].p;
	out = j == 0 && keep > 1 ? c[1].i : c[0].i;
	if (rest > 0.0) {
		double r = (double)charsiu_sp_next(rng) / 9007199254740992.0
			   * rest, run = 0.0;

		for (uint32_t i = 0; i < keep; i++) {
			if (i == j)
				continue;
			run += c[i].p;
			out = c[i].i;
			if (r < run)
				break;
		}
	} else {
		out = x;        /* x was the whole nucleus: nothing else to say */
		*ok = 1;
	}
	free(c);
	free(q);
	return out;
}

/*
 * One pass's commit under sampling. rows is d + 1 rows of n logits, drafts
 * the d proposals. Fills out[] with the committed tokens -- the accepted
 * drafts, then the correction or the bonus -- and returns how many (a + 1,
 * at most d + 1); *acc is a. mode 1 is match, 2 is residual; pick is the
 * plain loop's sampler (llama_sample), which is what match draws with and
 * what draws the bonus in both.
 */
static inline int charsiu_spec_commit(const float *rows, uint32_t n,
				      const int32_t *drafts, int d, int mode,
				      float temp, float top_p, uint64_t *rng,
				      charsiu_pick_fn pick, int32_t *out,
				      int *acc)
{
	for (int i = 0; i < d; i++) {
		const float *row = rows + (size_t)i * n;
		int32_t y;
		int ok;

		if (mode == 2 && temp > 0.0f) {
			y = charsiu_spec_judge(row, n, temp, top_p, drafts[i],
					       rng, &ok);
			if (y < 0) {    /* no memory: the plain draw, rule 1 */
				y = pick(row, n, temp, top_p, rng);
				ok = y == drafts[i];
			}
		} else {
			y = pick(row, n, temp, top_p, rng);
			ok = y == drafts[i];
		}
		if (!ok) {
			out[i] = y;
			*acc = i;
			return i + 1;
		}
		out[i] = drafts[i];
	}
	out[d] = pick(rows + (size_t)d * n, n, temp, top_p, rng);
	*acc = d;
	return d + 1;
}

#endif
