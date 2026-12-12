// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * Speculative SAMPLING against plain sampling, with no model: is what a pass
 * commits distributed exactly as what the plain loop would have sampled?
 *
 * A case is a fixed context: d + 1 logit rows (row i is the distribution
 * after drafts 0 .. i-1 were accepted) and d drafts. The outcome of a pass is
 * (a, y): a drafts accepted, then y, the correction (a < d) or the bonus
 * (a = d). Its EXACT probability under plain sampling is
 *
 *   P(a, y) = p_0(x_0) ... p_{a-1}(x_{a-1}) * p_a(y),  y != x_a when a < d
 *
 * with p_i the distribution the plain sampler draws from at row i --
 * temperature, top_p nucleus, renormalised -- computed here in double from
 * the same nucleus code the sampler walks. Every method is run TRIALS times
 * per case and held to that by a chi-square test (bins with an expected
 * count under 5 pooled), and an outcome with probability zero -- a token cut
 * out by top_p, the rejected draft drawn again -- fails outright.
 *
 *   plain     the plain loop's draws, row after row   the reference itself
 *   match     charsiu_spec_commit mode 1              must pass, AND must
 *                                                     give the plain loop's
 *                                                     tokens seed for seed
 *   residual  charsiu_spec_commit mode 2              must pass, and must
 *                                                     reproduce per seed
 *   CONTROLS, which must FAIL where marked, or this test has no power:
 *   full-p    on rejection draw from all of p, x included (the classic bug)
 *   no-top-p  accept with the untruncated softmax probability of x
 *
 * Cases: a draft with high, low and zero target probability, a draft that
 * top_p cuts out of the nucleus, a nucleus of one token, top_p = 1 (the
 * sorted path), and a chain of three drafts whose all-accepted outcome is
 * the bonus token. Then the greedy limit: at temp 0 and at a temperature
 * small enough that the nucleus is the argmax alone, both rules must commit
 * what the greedy verifier commits.
 *
 * Seeds are fixed, so the test is deterministic; the threshold is a
 * Wilson-Hilferty z of 5 (p about 3e-7 for one test).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/samplerow.h"

#define NV 256
#define DMAX 3
#define TRIALS 40000
#define ZMAX 5.0

static int32_t argmax_row(const float *l, uint32_t n)
{
	int32_t b = 0;

	for (uint32_t i = 1; i < n; i++)
		if (l[i] > l[b])
			b = (int32_t)i;
	return b;
}

/* llama_sample, as llama.c has it with the default arm */
static int32_t pick(const float *l, uint32_t n, float temp, float top_p,
		    uint64_t *rng)
{
	int32_t o;

	if (temp <= 0.0f)
		return argmax_row(l, n);
	o = charsiu_sample_nucleus(l, n, temp, top_p, rng);
	return o < 0 ? argmax_row(l, n) : o;
}

/* the exact processed distribution plain sampling draws from */
static void exact_p(const float *l, float temp, float top_p, double *p)
{
	struct charsiu_sp_pair c[NV];
	uint32_t keep = charsiu_sp_nucleus_sorted(l, NV, temp, top_p, c);
	double cum = 0.0;

	for (uint32_t i = 0; i < NV; i++)
		p[i] = 0.0;
	for (uint32_t i = 0; i < keep; i++)
		cum += c[i].p;
	for (uint32_t i = 0; i < keep; i++)
		p[c[i].i] = c[i].p / cum;
}

/* the untruncated softmax at temp, for the no-top-p control */
static double full_p(const float *l, float temp, int32_t x)
{
	double mx = l[0], s = 0.0;

	for (int i = 1; i < NV; i++)
		if (l[i] > mx)
			mx = l[i];
	for (int i = 0; i < NV; i++)
		s += exp((l[i] - mx) / temp);
	return exp((l[x] - mx) / temp) / s;
}

static double unif(uint64_t *r)
{
	return (double)charsiu_sp_next(r) / 9007199254740992.0;
}

enum { M_PLAIN, M_MATCH, M_RESID, M_FULLP, M_NOTOP, NM };
static const char *mname[NM] = { "plain", "match", "residual", "full-p",
				 "no-top-p" };

struct kase {
	const char *what;
	int d;
	float temp, top_p;
	float rows[DMAX + 1][NV];
	int32_t x[DMAX];
	unsigned must_fail;     /* bit per control method */
};

/* one pass by method m; returns nc, out[] the committed tokens */
static int run(const struct kase *k, int m, uint64_t *rng, int32_t *out,
	       int *acc)
{
	if (m == M_MATCH || m == M_RESID)
		return charsiu_spec_commit(&k->rows[0][0], NV, k->x, k->d,
					   m == M_MATCH ? 1 : 2, k->temp,
					   k->top_p, rng, pick, out, acc);
	for (int i = 0; i < k->d; i++) {
		const float *row = k->rows[i];
		int32_t y;

		if (m == M_PLAIN) {
			y = pick(row, NV, k->temp, k->top_p, rng);
		} else {
			double p[NV], px;

			exact_p(row, k->temp, k->top_p, p);
			px = m == M_NOTOP ? full_p(row, k->temp, k->x[i])
					  : p[k->x[i]];
			if (unif(rng) < px) {
				y = k->x[i];
			} else if (m == M_FULLP) {
				y = pick(row, NV, k->temp, k->top_p, rng);
			} else {        /* the right residual, wrong accept */
				double rest = 1.0 - p[k->x[i]], r, run = 0.0;

				r = unif(rng) * rest;
				y = -1;
				for (int t = 0; t < NV; t++) {
					if (t == k->x[i] || p[t] == 0.0)
						continue;
					run += p[t];
					y = t;
					if (r < run)
						break;
				}
				if (y < 0)
					y = k->x[i];
				else {
					out[i] = y;
					*acc = i;
					return i + 1;
				}
			}
		}
		if (y != k->x[i]) {
			out[i] = y;
			*acc = i;
			return i + 1;
		}
		out[i] = y;
	}
	out[k->d] = pick(k->rows[k->d], NV, k->temp, k->top_p, rng);
	*acc = k->d;
	return k->d + 1;
}

static double wh_z(double chi, int df)
{
	double t = 2.0 / (9.0 * df);

	if (df < 1)
		return 0.0;
	return (cbrt(chi / df) - (1.0 - t)) / sqrt(t);
}

static unsigned fails;

/* chi-square of method m on case k; returns 1 if it rejects (fails) */
static int judge(const struct kase *k, int m, int verbose)
{
	static double ex[(DMAX + 1) * NV];
	static unsigned long ob[(DMAX + 1) * NV];
	double prefix = 1.0, chi = 0.0, pool_e = 0.0, tv = 0.0;
	unsigned long pool_o = 0, impossible = 0, accepted0 = 0;
	int bins = 0, ncat = (k->d + 1) * NV;
	uint64_t rng = 0x5eed0000ull + (uint64_t)m * 0x9e3779b97f4a7c15ull;

	for (int a = 0; a <= k->d; a++) {
		double p[NV];

		exact_p(k->rows[a], k->temp, k->top_p, p);
		for (int y = 0; y < NV; y++)
			ex[a * NV + y] = a < k->d && y == k->x[a]
					 ? 0.0 : prefix * p[y];
		if (a < k->d)
			prefix *= p[k->x[a]];
	}
	memset(ob, 0, sizeof(ob));
	for (int t = 0; t < TRIALS; t++) {
		int32_t out[DMAX + 1];
		int acc, nc = run(k, m, &rng, out, &acc);

		ob[acc * NV + out[nc - 1]]++;
		if (acc > 0)
			accepted0++;
	}
	for (int c = 0; c < ncat; c++) {
		double e = ex[c] * TRIALS;

		tv += fabs(ob[c] / (double)TRIALS - ex[c]);
		if (ex[c] == 0.0) {
			impossible += ob[c];
			continue;
		}
		if (e < 5.0) {
			pool_e += e;
			pool_o += ob[c];
			continue;
		}
		chi += (ob[c] - e) * (ob[c] - e) / e;
		bins++;
	}
	if (pool_e > 0.0) {
		chi += (pool_o - pool_e) * (pool_o - pool_e) / pool_e;
		bins++;
	}
	tv *= 0.5;
	{
		double z = wh_z(chi, bins - 1);
		int bad = impossible > 0 || z > ZMAX;
		double p0[NV], pacc;

		exact_p(k->rows[0], k->temp, k->top_p, p0);
		pacc = p0[k->x[0]];
		if (verbose)
			printf("  %-9s %-8s chi2 %8.1f df %3d z %6.2f  TV %.4f"
			       "  accept[0] %.4f (exact %.4f)  impossible %lu"
			       "%s\n", k->what, mname[m], chi, bins - 1, z, tv,
			       accepted0 / (double)TRIALS, pacc, impossible,
			       bad ? "  REJECTED" : "");
		return bad;
	}
}

/*
 * A row: rank r gets logit top - gap * r (r < 40), the rest -8, with a
 * little noise, placed through a fixed permutation so token id is not rank.
 */
static void make_row(float *row, float top, float gap, unsigned salt,
		     int32_t *rank)
{
	uint64_t r = 0xabcdefull + salt * 7919ull;
	int perm[NV];

	for (int i = 0; i < NV; i++)
		perm[i] = i;
	for (int i = NV - 1; i > 0; i--) {
		int j = (int)(charsiu_sp_next(&r) % (uint64_t)(i + 1)), t;

		t = perm[i];
		perm[i] = perm[j];
		perm[j] = t;
	}
	for (int i = 0; i < NV; i++) {
		double nz = unif(&r) * 0.02;

		row[perm[i]] = (float)(i < 40 ? top - gap * i + nz : -8.0 + nz);
	}
	if (rank)
		for (int i = 0; i < NV; i++)
			rank[i] = perm[i];
}

/* the rank, in this row's processed distribution, just past the nucleus */
static int nucleus_size(const float *row, float temp, float top_p)
{
	double p[NV];
	int n = 0;

	exact_p(row, temp, top_p, p);
	for (int i = 0; i < NV; i++)
		n += p[i] > 0.0;
	return n;
}

static struct kase K[8];

int main(void)
{
	int32_t rk[NV];
	int nk = 0, ns;

	/* 1. high: the top token, about 0.7 */
	K[nk] = (struct kase){ .what = "high", .d = 1, .temp = 0.7f,
			       .top_p = 0.8f,
			       .must_fail = 1u << M_FULLP | 1u << M_NOTOP };
	make_row(K[nk].rows[0], 3.0f, 0.6f, 1, rk);
	K[nk].x[0] = rk[0];
	make_row(K[nk].rows[1], 2.0f, 0.3f, 2, NULL);
	nk++;
	/* 2. low: the last token inside the nucleus */
	K[nk] = (struct kase){ .what = "low", .d = 1, .temp = 0.7f,
			       .top_p = 0.8f,
			       .must_fail = 1u << M_FULLP | 1u << M_NOTOP };
	make_row(K[nk].rows[0], 3.0f, 0.3f, 3, rk);
	ns = nucleus_size(K[nk].rows[0], 0.7f, 0.8f);
	K[nk].x[0] = rk[ns - 1];
	make_row(K[nk].rows[1], 2.0f, 0.3f, 4, NULL);
	nk++;
	/* 3. cut: the first token top_p leaves out -- softmax mass, p = 0 */
	K[nk] = (struct kase){ .what = "cut", .d = 1, .temp = 0.7f,
			       .top_p = 0.8f, .must_fail = 1u << M_NOTOP };
	make_row(K[nk].rows[0], 3.0f, 0.3f, 3, rk);
	K[nk].x[0] = rk[ns];
	make_row(K[nk].rows[1], 2.0f, 0.3f, 4, NULL);
	nk++;
	/* 4. zero: deep in the tail */
	K[nk] = (struct kase){ .what = "zero", .d = 1, .temp = 0.7f,
			       .top_p = 0.8f };
	make_row(K[nk].rows[0], 3.0f, 0.3f, 5, rk);
	K[nk].x[0] = rk[NV - 1];
	make_row(K[nk].rows[1], 2.0f, 0.3f, 6, NULL);
	nk++;
	/* 5. one: a nucleus of one token, the draft is the second */
	K[nk] = (struct kase){ .what = "one", .d = 1, .temp = 0.7f,
			       .top_p = 0.8f };
	make_row(K[nk].rows[0], 3.0f, 2.0f, 7, rk);
	K[nk].x[0] = rk[1];
	make_row(K[nk].rows[1], 2.0f, 0.3f, 8, NULL);
	nk++;
	/* 6. top_p = 1: the sorted path, the whole softmax */
	K[nk] = (struct kase){ .what = "top_p=1", .d = 2, .temp = 1.0f,
			       .top_p = 1.0f, .must_fail = 1u << M_FULLP };
	make_row(K[nk].rows[0], 3.0f, 0.4f, 9, rk);
	K[nk].x[0] = rk[1];
	make_row(K[nk].rows[1], 3.0f, 0.4f, 10, rk);
	K[nk].x[1] = rk[0];
	make_row(K[nk].rows[2], 2.0f, 0.3f, 11, NULL);
	nk++;
	/* 7. chain: three drafts, high / low / high, then the bonus row */
	K[nk] = (struct kase){ .what = "chain", .d = 3, .temp = 0.7f,
			       .top_p = 0.8f,
			       .must_fail = 1u << M_FULLP | 1u << M_NOTOP };
	make_row(K[nk].rows[0], 3.0f, 0.6f, 12, rk);
	K[nk].x[0] = rk[0];
	make_row(K[nk].rows[1], 3.0f, 0.3f, 13, rk);
	K[nk].x[1] = rk[1];
	make_row(K[nk].rows[2], 3.0f, 0.6f, 14, rk);
	K[nk].x[2] = rk[0];
	make_row(K[nk].rows[3], 2.0f, 0.3f, 15, NULL);
	nk++;

	/* the cases must be what they say */
	{
		double p[NV];

		exact_p(K[2].rows[0], 0.7f, 0.8f, p);
		if (p[K[2].x[0]] != 0.0 || full_p(K[2].rows[0], 0.7f,
						  K[2].x[0]) < 0.01) {
			printf("spec_sample: the cut case does not cut\n");
			fails++;
		}
		exact_p(K[4].rows[0], 0.7f, 0.8f, p);
		if (nucleus_size(K[4].rows[0], 0.7f, 0.8f) != 1) {
			printf("spec_sample: the one-token case has a wider "
			       "nucleus\n");
			fails++;
		}
	}

	printf("spec_sample: %d trials a method a case, fail at z > %g or any "
	       "impossible outcome\n", TRIALS, ZMAX);
	for (int c = 0; c < nk; c++)
		for (int m = 0; m < NM; m++) {
			int bad = judge(&K[c], m, 1);
			int want_bad = m >= M_FULLP &&
				       (K[c].must_fail >> m & 1);

			if (m < M_FULLP && bad) {
				printf("spec_sample: %s under %s is NOT the "
				       "plain distribution\n", K[c].what,
				       mname[m]);
				fails++;
			}
			if (want_bad && !bad) {
				printf("spec_sample: the %s control passed on "
				       "%s -- the test cannot see that bug\n",
				       mname[m], K[c].what);
				fails++;
			}
		}

	/*
	 * MATCH IS THE PLAIN LOOP, SEED FOR SEED: the same tokens and the same
	 * rng state after, every trial of every case. Residual reproduces.
	 */
	{
		unsigned long same = 0, n = 0, rep = 0;

		for (int c = 0; c < nk; c++)
			for (int t = 0; t < 20000; t++) {
				uint64_t s0 = 0x77ull + (uint64_t)t *
					      0x9e3779b97f4a7c15ull;
				uint64_t ra = s0, rb = s0, rc = s0, rd = s0;
				int32_t oa[DMAX + 1], ob2[DMAX + 1];
				int32_t oc[DMAX + 1], od[DMAX + 1];
				int aa, ab, ac, ad;
				int na = run(&K[c], M_PLAIN, &ra, oa, &aa);
				int nb = run(&K[c], M_MATCH, &rb, ob2, &ab);
				int nc2 = run(&K[c], M_RESID, &rc, oc, &ac);
				int nd = run(&K[c], M_RESID, &rd, od, &ad);

				n++;
				if (na == nb && aa == ab && ra == rb &&
				    !memcmp(oa, ob2, (size_t)na * sizeof(*oa)))
					same++;
				if (nc2 == nd && rc == rd &&
				    !memcmp(oc, od, (size_t)nc2 * sizeof(*oc)))
					rep++;
			}
		printf("  match = plain seed for seed: %lu of %lu; residual "
		       "reproduces: %lu of %lu\n", same, n, rep, n);
		if (same != n || rep != n) {
			printf("spec_sample: a seed does not give one answer\n");
			fails++;
		}
	}

	/*
	 * THE GREEDY LIMIT. At temp 0, and at 1e-3 where every row here has a
	 * nucleus of one token, both rules commit what the greedy verifier
	 * does: accept while the draft is the argmax, then the argmax.
	 */
	{
		static const float lim[2] = { 0.0f, 1e-3f };
		unsigned long n = 0, ok = 0;

		for (int c = 0; c < nk; c++)
			for (int li = 0; li < 2; li++)
				for (int m = M_MATCH; m <= M_RESID; m++)
					for (int t = 0; t < 200; t++) {
						struct kase k = K[c];
						int32_t g[DMAX + 1], o[DMAX + 1];
						int ng = 0, a, no;
						uint64_t r = 0x99ull + (uint64_t)t;

						k.temp = lim[li];
						for (int i = 0; i < k.d; i++) {
							g[ng] = argmax_row(k.rows[i], NV);
							if (g[ng++] != k.x[i])
								goto greedy_done;
						}
						g[ng++] = argmax_row(k.rows[k.d], NV);
greedy_done:
						no = charsiu_spec_commit(&k.rows[0][0], NV, k.x, k.d,
								m == M_MATCH ? 1 : 2, k.temp,
								k.top_p, &r, pick, o, &a);
						n++;
						if (no == ng && !memcmp(o, g, (size_t)ng * sizeof(*g)))
							ok++;
					}
		printf("  greedy limit (temp 0 and 1e-3, both rules): %lu of %lu "
		       "commit the greedy verifier's tokens\n", ok, n);
		if (ok != n) {
			printf("spec_sample: the greedy limit is not greedy\n");
			fails++;
		}
	}

	if (fails) {
		printf("spec_sample: %u FAILED\n", fails);
		return 1;
	}
	printf("spec_sample: ok\n");
	return 0;
}
