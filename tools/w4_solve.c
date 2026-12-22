// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * w4_solve -- choose the int4 CODES against calibration activations, on the
 * step ACLIP chose, and write them as a CHARSIU_W4_FILE sidecar (CHW4GQ02).
 *
 *   w4_solve MODEL.gguf OUT.w4g -x ROWS[,ROWS...] [options]
 *
 * ROWS are CHARSIU_CALIB_ROWS files (npuquant.c, npu_calib_rows): the fp16
 * input rows of every projection, recorded from a batched prompt.
 *
 *   --table F     steps from an ACLIP table; without it the ACLIP search
 *                 (mean term on) runs here on ROWS' own statistics
 *   --absmax      the plain step (vmax / -8), GPTQ's
 *   --rtn         round to nearest at that step: ACLIP itself, the control
 *   --rho R       shrink the covariance to diag(var) + mu mu^T (default 0.2);
 *                 1 is exactly the model ACLIP's search uses
 *   --damp D      D * mean(diag H) added to the diagonal (default 0.01)
 *   --nobabai     coordinate descent from round to nearest, no Cholesky
 *   --cd N        coordinate descent sweeps after it (default 3)
 *   --actorder    decide the inputs with the most energy first
 *   --cross M     coupling between K blocks: 0 none, 1 the means (default),
 *                 2 the full residual
 *   --steps S,..  also solve at these multiples of the step, keep each row's
 *                 best (whole rows; default 1)
 *   --ls N        least squares refits of the step for the codes, N times
 *   --tw P        weight a token by (its mean square)^-P (default 0)
 *   --hold F,..   report the output error on these ROWS too (never fitted)
 *   --only S      only tensors whose name contains one of S,..
 *   --skip S,..   leave these out (tensors that stay eight bits)
 *   --noerr       no error report, which costs about as much as a solve
 *   --dry         no output file, only the report
 *   --selftest    check the solver on synthetic rows, no files, a second
 *
 * THE PROBLEM. One output row's error is e = w - d q over the calibration
 * rows X: minimise |X e|^2 = e^T H e over integer q in [-8, 7]. Rows are
 * independent. Per block of K (the 1024 group) with H = U^T U the sum is
 * sum_i (U_ii e_i + sum_{j>i} U_ij e_j)^2, so deciding from the last input
 * back, each code cancels the error already made as well as one code can --
 * which is what GPTQ does, here with one Cholesky and no inverse. Coordinate
 * descent then moves single codes while that lowers the sum.
 */
#include <fcntl.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <arm_neon.h>

#include "charsiu_llm.h"

#define MAXF 16
#define RC 64                   /* rows solved together */
#define PB 32                   /* columns of one Babai panel */

struct rec { char name[80]; uint64_t k, m; const uint16_t *x; };
struct rows { struct rec *r; size_t n; };

static double now(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

static void rows_open(struct rows *s, const char *path)
{
	int fd = open(path, O_RDONLY);
	struct stat sb;
	const char *p;
	size_t off = 0;

	if (fd < 0 || fstat(fd, &sb)) { perror(path); exit(1); }
	p = mmap(NULL, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	if (p == MAP_FAILED) { perror(path); exit(1); }
	close(fd);
	while (off + 96 <= (size_t)sb.st_size) {
		struct rec r;

		memcpy(r.name, p + off, 80);
		memcpy(&r.k, p + off + 80, 8);
		memcpy(&r.m, p + off + 88, 8);
		r.x = (const uint16_t *)(p + off + 96);
		off += 96 + r.k * r.m * 2;
		if (off > (size_t)sb.st_size) break;
		/* an odd last chunk is refused by the int8 device and comes back
		 * wrong from the fallback (seen on three models): not data */
		if (r.m & 1) continue;
		s->r = realloc(s->r, (s->n + 1) * sizeof(r));
		s->r[s->n++] = r;
	}
}

/* the tensor whose rows this one shares (npu_calib_rows does not write them) */
static void source_name(const char *n, char out[80])
{
	static const char *m[][2] = { { "attn_k.", "attn_q." },
		{ "attn_v.", "attn_q." }, { "ffn_up.", "ffn_gate." } };

	snprintf(out, 80, "%s", n);
	for (int i = 0; i < 3; i++) {
		const char *p = strstr(n, m[i][0]);

		if (p) {
			snprintf(out, 80, "%.*s%s%s", (int)(p - n), n, m[i][1],
				 p + strlen(m[i][0]));
			return;
		}
	}
}

/* all rows of a name as K x N floats (one input's history contiguous) */
static float *rows_get(const struct rows *s, const char *name, uint64_t k,
		       size_t *np)
{
	size_t n = 0, at = 0, nb = 0;
	float *xt;

	for (size_t i = 0; i < s->n; i++)
		if (!strcmp(s->r[i].name, name) && s->r[i].k == k)
			n += s->r[i].m;
	*np = n;
	if (!n) return NULL;
	nb = (n + 3) & ~(size_t)3;
	xt = calloc(k * nb, sizeof(*xt));
	if (!xt) { fprintf(stderr, "oom\n"); exit(1); }
	for (size_t i = 0; i < s->n; i++) {
		const struct rec *r = &s->r[i];

		if (strcmp(r->name, name) || r->k != k) continue;
#pragma omp parallel for
		for (uint64_t c = 0; c < k; c += 64)
			for (uint64_t t = 0; t < r->m; t++)
				for (uint64_t j = c; j < c + 64 && j < k; j++) {
					_Float16 h;

					memcpy(&h, r->x + t * k + j, 2);
					xt[j * nb + at + t] = (float)h;
				}
		at += r->m;
	}
	return xt;
}

/* out[a][b] = A_a . B_b over len, tiles of 4 x 4 */
static void abt(const float *A, size_t lda, int na, const float *B, size_t ldb,
		int nb, size_t len, float *out, size_t ldo)
{
	size_t l4 = len & ~(size_t)3;

	for (int a = 0; a < na; a += 4)
		for (int b = 0; b < nb; b += 4) {
			int ma = na - a < 4 ? na - a : 4, mb = nb - b < 4 ? nb - b : 4;

			if (ma == 4 && mb == 4) {
				const float *p[4], *q[4];
				float32x4_t s[4][4];

				for (int i = 0; i < 4; i++) {
					p[i] = A + (a + i) * lda;
					q[i] = B + (b + i) * ldb;
					for (int j = 0; j < 4; j++) s[i][j] = vdupq_n_f32(0);
				}
				for (size_t l = 0; l < l4; l += 4) {
					float32x4_t y0 = vld1q_f32(q[0] + l), y1 = vld1q_f32(q[1] + l);
					float32x4_t y2 = vld1q_f32(q[2] + l), y3 = vld1q_f32(q[3] + l);

					for (int i = 0; i < 4; i++) {
						float32x4_t x = vld1q_f32(p[i] + l);

						s[i][0] = vfmaq_f32(s[i][0], x, y0);
						s[i][1] = vfmaq_f32(s[i][1], x, y1);
						s[i][2] = vfmaq_f32(s[i][2], x, y2);
						s[i][3] = vfmaq_f32(s[i][3], x, y3);
					}
				}
				for (int i = 0; i < 4; i++)
					for (int j = 0; j < 4; j++) {
						float v = vaddvq_f32(s[i][j]);

						for (size_t l = l4; l < len; l++) v += p[i][l] * q[j][l];
						out[(a + i) * ldo + b + j] = v;
					}
				continue;
			}
			for (int i = 0; i < ma; i++)
				for (int j = 0; j < mb; j++) {
					const float *p = A + (a + i) * lda, *q = B + (b + j) * ldb;
					float32x4_t s = vdupq_n_f32(0);
					float v;

					for (size_t l = 0; l < l4; l += 4)
						s = vfmaq_f32(s, vld1q_f32(p + l), vld1q_f32(q + l));
					v = vaddvq_f32(s);
					for (size_t l = l4; l < len; l++) v += p[l] * q[l];
					out[(a + i) * ldo + b + j] = v;
				}
		}
}

static float dot(const float *a, const float *b, size_t n)
{
	float32x4_t s = vdupq_n_f32(0), t = s;
	size_t i = 0;
	float v;

	for (; i + 8 <= n; i += 8) {
		s = vfmaq_f32(s, vld1q_f32(a + i), vld1q_f32(b + i));
		t = vfmaq_f32(t, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
	}
	v = vaddvq_f32(vaddq_f32(s, t));
	for (; i < n; i++) v += a[i] * b[i];
	return v;
}

struct block {
	uint64_t lo, B, g;      /* K range and its scale group */
	int *perm;              /* position -> input, relative to lo */
	float *H;               /* B x B, shrunk and damped, permuted */
	float *U;               /* B x B upper, H = U^T U */
	float *mu;              /* B, permuted */
	float *v;               /* H^-1 mu, for the coupling by the means */
	float *xt;              /* B x N, permuted: --cross 2 only */
};

static struct opt {
	double rho, damp, tw;
	int noerr, rtn, absmax, babai, cd, actorder, cross, ls, nsteps;
	double steps[8];
} O = { .rho = 0.2, .damp = 0.01, .babai = 1, .cd = 3, .cross = 1,
	.nsteps = 1, .steps = { 1.0 } };

/* H = U^T U; returns -1 when H is not positive definite */
static int chol(const float *H, float *U, int B)
{
	double *L = calloc((size_t)B * B, sizeof(double));
	int bad = 0;

	for (int i = 0; i < B && !bad; i++) {
		double s = H[(size_t)i * B + i];
		const double *Li = L + (size_t)i * B;

		for (int p = 0; p < i; p++) s -= Li[p] * Li[p];
		if (s <= 0) { bad = 1; break; }
		s = sqrt(s);
		L[(size_t)i * B + i] = s;
#pragma omp parallel for schedule(static)
		for (int j = i + 1; j < B; j++) {
			double *Lj = L + (size_t)j * B;
			float64x2_t a = vdupq_n_f64(0);
			double t;
			int p = 0;

			for (; p + 2 <= i; p += 2)
				a = vfmaq_f64(a, vld1q_f64(Lj + p), vld1q_f64(Li + p));
			t = vaddvq_f64(a);
			for (; p < i; p++) t += Lj[p] * Li[p];
			Lj[i] = (H[(size_t)j * B + i] - t) / s;
		}
	}
	for (int i = 0; i < B; i++)
		for (int j = 0; j < B; j++)
			U[(size_t)i * B + j] = j >= i ? (float)L[(size_t)j * B + i] : 0.0f;
	free(L);
	return bad ? -1 : 0;
}

/* x = H^-1 b through U */
static void hsolve(const float *U, int B, const float *b, float *x)
{
	for (int i = 0; i < B; i++) x[i] = b[i];
	for (int i = 0; i < B; i++) {       /* U^T y = b */
		float y = x[i] / U[(size_t)i * B + i];

		x[i] = y;
		for (int j = i + 1; j < B; j++) x[j] -= y * U[(size_t)i * B + j];
	}
	for (int i = B - 1; i >= 0; i--)    /* U x = y */
		x[i] = (x[i] - dot(U + (size_t)i * B + i + 1, x + i + 1, B - 1 - i))
			/ U[(size_t)i * B + i];
}

static int cmp_key(const void *a, const void *b)
{
	const float *x = a, *y = b;

	return x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : x[1] < y[1] ? -1 : 1;
}

static void block_make(struct block *b, const float *xt, size_t N, size_t ldn,
		       const float *mu, const float *sq)
{
	const int B = (int)b->B;
	float (*key)[2] = malloc(B * sizeof(*key));
	double tr = 0;

	b->perm = malloc(B * sizeof(int));
	b->H = malloc((size_t)B * B * 4);
	b->mu = malloc(B * 4);
	b->xt = malloc(B * ldn * 4);
	for (int i = 0; i < B; i++) {
		key[i][0] = O.actorder ? sq[b->lo + i] : 0;
		key[i][1] = i;
	}
	qsort(key, B, sizeof(*key), cmp_key);
	for (int i = 0; i < B; i++) {
		b->perm[i] = (int)key[i][1];
		b->mu[i] = mu[b->lo + b->perm[i]];
		memcpy(b->xt + i * ldn, xt + (b->lo + b->perm[i]) * ldn, ldn * 4);
	}
	free(key);
#pragma omp parallel for schedule(dynamic)
	for (int i = 0; i < B; i += 32)
		abt(b->xt + i * ldn, ldn, B - i < 32 ? B - i : 32,
		    b->xt + i * ldn, ldn, B - i, ldn, b->H + (size_t)i * B + i, B);
#pragma omp parallel for schedule(dynamic, 16)
	for (int i = 0; i < B; i++)
		for (int j = 0; j < i; j++)
			b->H[(size_t)i * B + j] = b->H[(size_t)j * B + i];
	for (int i = 0; i < B; i++) tr += b->H[(size_t)i * B + i] / N;
	tr = tr / B;
	if (tr <= 0) tr = 1;
#pragma omp parallel for
	for (int i = 0; i < B; i++)
		for (int j = 0; j < B; j++) {
			float *h = b->H + (size_t)i * B + j;
			double c = *h / (double)N, m = (double)b->mu[i] * b->mu[j];

			*h = i == j ? (float)(c + O.damp * tr)
				    : (float)((1 - O.rho) * c + O.rho * m);
		}
	b->U = NULL;
	b->v = NULL;
	if (O.rtn) return;
	if (O.babai || O.cross) {
		b->U = malloc((size_t)B * B * 4);
		for (double add = 0.01 * tr; chol(b->H, b->U, B); add *= 4)
			for (int i = 0; i < B; i++) b->H[(size_t)i * B + i] += (float)add;
	}
	if (O.cross == 1) {
		b->v = malloc(B * 4);
		hsolve(b->U, B, b->mu, b->v);
	}
	if (O.cross != 2) { free(b->xt); b->xt = NULL; }
}

static void block_free(struct block *b)
{
	free(b->perm); free(b->H); free(b->U); free(b->mu); free(b->v); free(b->xt);
}

static inline int clip4(int v) { return v > 7 ? 7 : v < -8 ? -8 : v; }

/* codes of nr rows for one block: T (targets) and d per row in, Q and E out */
static void solve_block(const struct block *b, const float *T, const float *d,
			int nr, int8_t *Q, float *E, float *G)
{
	const int B = (int)b->B;

	if (O.babai) {
		static _Thread_local float P[RC * PB];

		for (int hi = B; hi > 0; hi -= PB) {
			int lo = hi > PB ? hi - PB : 0;

			memset(P, 0, sizeof(P));
			if (hi < B)
				abt(E + hi, B, nr, b->U + (size_t)lo * B + hi, B, hi - lo,
				    B - hi, P, PB);
			for (int i = hi - 1; i >= lo; i--) {
				const float *Ui = b->U + (size_t)i * B;

				for (int r = 0; r < nr; r++) {
					float *e = E + (size_t)r * B;
					float s = P[r * PB + i - lo], t;
					int q;

					for (int j = i + 1; j < hi; j++) s += Ui[j] * e[j];
					t = T[(size_t)r * B + i] + s / Ui[i];
					q = d[r] != 0 ? clip4((int)lrintf(t / d[r])) : 0;
					Q[(size_t)r * B + i] = (int8_t)q;
					e[i] = T[(size_t)r * B + i] - d[r] * q;
				}
			}
		}
	} else {
		for (int r = 0; r < nr; r++)
			for (int i = 0; i < B; i++) {
				float t = T[(size_t)r * B + i];
				int q = d[r] != 0 ? clip4((int)lrintf(t / d[r])) : 0;

				Q[(size_t)r * B + i] = (int8_t)q;
				E[(size_t)r * B + i] = t - d[r] * q;
			}
	}
	abt(E, B, nr, b->H, B, B, B, G, B);
	for (int r = 0; r < nr; r++) {
		float *g = G + (size_t)r * B, *e = E + (size_t)r * B;
		int8_t *q = Q + (size_t)r * B;

		if (d[r] == 0) continue;
		for (int s = 0; s < O.cd; s++) {
			int moved = 0;

			for (int j = 0; j < B; j++) {
				const float *Hj = b->H + (size_t)j * B;
				float st = g[j] / (Hj[j] * d[r]);
				int nq, dq;

				if (fabsf(st) <= 0.5f) continue;
				nq = clip4(q[j] + (int)lrintf(st));
				dq = nq - q[j];
				if (!dq) continue;
				q[j] = (int8_t)nq;
				e[j] -= d[r] * dq;
				{
					const float32x4_t a = vdupq_n_f32(-d[r] * dq);
					int l = 0;

					for (; l + 4 <= B; l += 4)
						vst1q_f32(g + l, vfmaq_f32(vld1q_f32(g + l), a,
									   vld1q_f32(Hj + l)));
					for (; l < B; l++) g[l] -= d[r] * dq * Hj[l];
				}
				moved++;
			}
			if (!moved) break;
		}
	}
}

/* ACLIP's own search (npuquant.c aclip_search, mean term on) */
static float aclip(const float *w, const float *var, const float *mu, uint64_t n)
{
	float vm = 0, base[2], bd;
	double best = -1;

	for (uint64_t i = 0; i < n; i++) if (fabsf(w[i]) > fabsf(vm)) vm = w[i];
	if (vm == 0) return 0;
	base[0] = bd = vm / -8.0f;
	base[1] = vm / 7.0f;
	for (int b = 0; b < 2; b++)
		for (int c = 0; c <= 20; c++) {
			float dc = base[b] * (float)(1.0 - 0.025 * c), id = 1.0f / dc;
			float32x4_t se = vdupq_n_f32(0), sm = se;
			double err, me;
			uint64_t i = 0;

			for (; i + 4 <= n; i += 4) {
				float32x4_t x = vld1q_f32(w + i), m = vld1q_f32(mu + i), e;
				float32x4_t q = vrndnq_f32(vmulq_n_f32(x, id));

				q = vmaxq_f32(vminq_f32(q, vdupq_n_f32(7)), vdupq_n_f32(-8));
				e = vfmsq_n_f32(x, q, dc);
				se = vfmaq_f32(se, vmulq_f32(e, e), vld1q_f32(var + i));
				sm = vfmaq_f32(sm, m, e);
			}
			err = vaddvq_f32(se); me = vaddvq_f32(sm);
			for (; i < n; i++) {
				float e = w[i] - dc * clip4((int)lrintf(w[i] * id));

				err += var[i] * e * e; me += mu[i] * e;
			}
			err += me * me;
			if (best < 0 || err < best) { best = err; bd = dc; }
		}
	return bd;
}

struct table { char *p; size_t n; };

static const float *table_find(const struct table *t, const char *name,
			       uint64_t n, uint64_t k, uint64_t grp)
{
	uint32_t tl;
	size_t off;

	if (!t->p) return NULL;
	memcpy(&tl, t->p + 8, 4);
	for (off = 12 + tl; off + 104 <= t->n;) {
		uint64_t h[3], ng;

		memcpy(h, t->p + off + 80, 24);
		ng = (h[1] + h[2] - 1) / h[2];
		if (!strcmp(t->p + off, name) && h[0] == n && h[1] == k && h[2] == grp)
			return (const float *)(t->p + off + 104);
		off += 104 + 4 * h[0] * ng;
	}
	return NULL;
}

/* sum over sampled rows of |X e|^2 / |X w|^2 */
static double out_err(const struct gguf_tensor *w, const int8_t *Q,
		      const float *D, uint64_t grp, const float *xt, size_t N,
		      size_t ldn)
{
	const uint64_t n = w->ne[1], k = w->ne[0], ng = (k + grp - 1) / grp;
	const uint64_t st = n > 768 ? n / 768 : 1;
	double a = 0, b = 0;

#pragma omp parallel for schedule(dynamic, 4) reduction(+ : a, b)
	for (uint64_t r = 0; r < n; r += st) {
		float *row = malloc(k * 4), *y = calloc(2 * ldn, 4);

		gguf_row_f32(w, r, row);
		for (uint64_t i = 0; i < k; i++) {
			float e = row[i] - D[r * ng + i / grp] * Q[r * k + i], v = row[i];
			const float *x = xt + i * ldn;

			for (size_t t = 0; t < N; t++) {
				y[t] += e * x[t];
				y[ldn + t] += v * x[t];
			}
		}
		for (size_t t = 0; t < N; t++) {
			a += (double)y[t] * y[t];
			b += (double)y[ldn + t] * y[ldn + t];
		}
		free(row); free(y);
	}
	return b > 0 ? sqrt(a / b) : 0;
}

static void do_tensor(const struct gguf_tensor *w, const float *xt, size_t N,
		      const float *xh, size_t Nh, const struct table *tab,
		      FILE *out, double *sum, int *cnt)
{
	const uint64_t n = w->ne[1], k = w->ne[0];
	const uint64_t grp = k % 1024 || k < 1024 ? k : 1024, ng = k / grp;
	const size_t ldn = (N + 3) & ~(size_t)3, ldh = (Nh + 3) & ~(size_t)3;
	uint64_t B = grp;
	struct block *bl;
	int nb;
	float *mu = calloc(k, 4), *sq = calloc(k, 4), *var = calloc(k, 4);
	float *D = malloc(n * ng * 4);
	int8_t *Q = malloc(n * k);
	const float *tb = O.absmax ? NULL : table_find(tab, w->name, n, k, grp);
	double t0 = now(), t1, er = 0, eh = 0;
	float *lam = NULL, *xw = NULL;

	/* one scale over a wide K: solve it in blocks of about a thousand */
	for (uint64_t d = 1; B > 1536; d++)
		if (grp % d == 0 && grp / d <= 1536) B = grp / d;
	nb = (int)(k / B);
	if (!D || !Q) { fprintf(stderr, "oom\n"); exit(1); }
	for (uint64_t i = 0; i < k; i++) {
		double m = 0, s = 0;

		for (size_t t = 0; t < N; t++) {
			m += xt[i * ldn + t];
			s += (double)xt[i * ldn + t] * xt[i * ldn + t];
		}
		mu[i] = (float)(m / N);
		sq[i] = (float)(s / N);
		var[i] = (float)(s / N - (m / N) * (m / N));
	}
	if (O.tw > 0) {
		double z = 0;

		lam = calloc(N, 4);
		for (uint64_t i = 0; i < k; i++)
			for (size_t t = 0; t < N; t++)
				lam[t] += xt[i * ldn + t] * xt[i * ldn + t];
		for (size_t t = 0; t < N; t++) {
			lam[t] = (float)pow(lam[t] / k + 1e-12, -O.tw);
			z += lam[t];
		}
		xw = malloc(k * ldn * 4);
		for (uint64_t i = 0; i < k; i++) {
			double m = 0, s = 0;

			for (size_t t = 0; t < ldn; t++) {
				float c = t < N ? sqrtf((float)(lam[t] * N / z)) : 0;

				xw[i * ldn + t] = xt[i * ldn + t] * c;
				m += (double)xw[i * ldn + t] * c;
				s += (double)xw[i * ldn + t] * xw[i * ldn + t];
			}
			mu[i] = (float)(m / N); sq[i] = (float)(s / N);
			var[i] = (float)(s / N - (m / N) * (m / N));
		}
	}
	bl = calloc(nb, sizeof(*bl));
	for (int b = 0; b < nb && !O.rtn; b++) {
		bl[b].lo = b * B; bl[b].B = B; bl[b].g = b * B / grp;
		block_make(&bl[b], xw ? xw : xt, N, ldn, mu, sq);
	}
	t1 = now();
#pragma omp parallel for schedule(dynamic)
	for (uint64_t r0 = 0; r0 < n; r0 += RC) {
		int nr = n - r0 < RC ? (int)(n - r0) : RC;
		float *W = malloc((size_t)RC * k * 4), *T = malloc((size_t)RC * B * 4);
		float *E = malloc((size_t)RC * B * 4), *G = malloc((size_t)RC * B * 4);
		int8_t *q = malloc((size_t)RC * B), *Qc = malloc((size_t)RC * k);
		float *R = O.cross == 2 ? malloc((size_t)RC * ldn * 4) : NULL;
		float base[RC * 8], cur[RC * 8], num[RC * 8], den[RC * 8];
		double best[RC];

		if (ng > 8) { fprintf(stderr, "K too wide\n"); exit(1); }
		for (int r = 0; r < nr; r++) {
			gguf_row_f32(w, r0 + r, W + r * k);
			best[r] = -1;
			for (uint64_t g = 0; g < ng; g++) {
				const float *x = W + r * k + g * grp;
				float vm = 0;

				if (tb) { base[r * ng + g] = tb[(r0 + r) * ng + g]; continue; }
				if (!O.absmax) {
					base[r * ng + g] = aclip(x, var + g * grp, mu + g * grp, grp);
					continue;
				}
				for (uint64_t i = 0; i < grp; i++)
					if (fabsf(x[i]) > fabsf(vm)) vm = x[i];
				base[r * ng + g] = vm / -8.0f;
			}
		}
		if (O.rtn) {
			for (int r = 0; r < nr; r++)
				for (uint64_t i = 0; i < k; i++) {
					float d = base[r * ng + i / grp];
					float id = d != 0 ? 1.0f / d : 0;

					D[(r0 + r) * ng + i / grp] = d;
					Q[(r0 + r) * k + i] = (int8_t)clip4((int)lrintf(W[r * k + i] * id));
				}
			goto next;
		}
		for (int c = 0; c < O.nsteps; c++) {
			for (int i = 0; i < nr * (int)ng; i++)
				cur[i] = base[i] * (float)O.steps[c];
			for (int it = 0; it <= O.ls; it++) {
				double cost[RC] = { 0 }, sm[RC] = { 0 };

				memset(num, 0, sizeof(num)); memset(den, 0, sizeof(den));
				if (R) memset(R, 0, (size_t)RC * ldn * 4);
				for (int b = 0; b < nb; b++) {
					const struct block *K = &bl[b];
					float d[RC];

					for (int r = 0; r < nr; r++) {
						const float *x = W + r * k + K->lo;

						d[r] = cur[r * ng + K->g];
						for (uint64_t i = 0; i < B; i++)
							T[r * B + i] = x[K->perm[i]];
						if (K->v)
							for (uint64_t i = 0; i < B; i++)
								T[r * B + i] += (float)sm[r] * K->v[i];
					}
					if (R) {
						float *z = malloc(B * 4);

						abt(R, ldn, nr, K->xt, ldn, (int)B, ldn, G, B);
						for (int r = 0; r < nr; r++) {
							for (uint64_t i = 0; i < B; i++)
								G[r * B + i] *= (float)(1 - O.rho) / N;
							hsolve(K->U, (int)B, G + r * B, z);
							for (uint64_t i = 0; i < B; i++) T[r * B + i] += z[i];
						}
						free(z);
					}
					solve_block(K, T, d, nr, q, E, G);
					for (int r = 0; r < nr; r++) {
						const float *x = W + r * k + K->lo;
						double a = 0, m = 0;

						/* the block's cost; the coupling's own constant is
						 * the same for every candidate only when cross = 0,
						 * so with cross 1 the means are added at the end */
						for (uint64_t i = 0; i < B; i++) {
							float e = x[K->perm[i]] - d[r] * q[r * B + i];

							E[r * B + i] = e;
							m += (double)K->mu[i] * e;
							Qc[r * k + K->lo + K->perm[i]] = q[r * B + i];
						}
						(void)a;
						sm[r] += O.cross == 1 ? m : 0;
						cost[r] -= O.cross == 1 ? m * m : 0;
					}
					if (O.ls || O.nsteps > 1) {
						abt(E, B, nr, K->H, B, (int)B, B, G, B);
						for (int r = 0; r < nr; r++) {
							double c0 = 0, qg = 0;

							for (uint64_t i = 0; i < B; i++) {
								c0 += (double)E[r * B + i] * G[r * B + i];
								qg += (double)q[r * B + i] * G[r * B + i];
							}
							cost[r] += c0;
							num[r * ng + K->g] += (float)qg;
						}
						if (O.ls) {
							for (int r = 0; r < nr; r++)
								for (uint64_t i = 0; i < B; i++)
									T[r * B + i] = q[r * B + i];
							abt(T, B, nr, K->H, B, (int)B, B, G, B);
							for (int r = 0; r < nr; r++)
								den[r * ng + K->g] += dot(T + r * B, G + r * B, B);
						}
					}
					if (R)
						for (int r = 0; r < nr; r++)
							for (uint64_t i = 0; i < B; i++) {
								const float e = E[r * B + i];
								const float *x = K->xt + i * ldn;

								for (size_t t = 0; t < ldn; t++) R[r * ldn + t] += e * x[t];
							}
				}
				for (int r = 0; r < nr; r++) {
					cost[r] += sm[r] * sm[r];
					if (best[r] >= 0 && cost[r] >= best[r]) continue;
					best[r] = cost[r];
					memcpy(D + (r0 + r) * ng, cur + r * ng, ng * 4);
					memcpy(Q + (r0 + r) * k, Qc + r * k, k);
				}
				/* e = w - d q, so the best change of d is qHe / qHq */
				for (int i = 0; i < nr * (int)ng; i++)
					if (den[i] > 0) cur[i] += num[i] / den[i];
			}
		}
next:
		free(W); free(T); free(E); free(G); free(q); free(Qc); free(R);
	}
	{
		double t2 = now();

		if (!O.noerr)
			er = out_err(w, Q, D, grp, xt, N < 512 ? N : 512, ldn);
		if (xh && !O.noerr) eh = out_err(w, Q, D, grp, xh, Nh < 512 ? Nh : 512, ldh);
		printf("%-26s n=%-6lu k=%-5lu g=%-5lu N=%zu  err fit %.4f held %.4f"
		       "  prep %.1f solve %.1f s\n", w->name, (unsigned long)n,
		       (unsigned long)k, (unsigned long)grp, N, er, eh, t1 - t0,
		       t2 - t1);
		fflush(stdout);
	}
	sum[0] += er * er; sum[1] += eh * eh; ++*cnt;
	if (out) {
		char nm[80] = { 0 };
		uint64_t h[3] = { n, k, grp };

		snprintf(nm, sizeof(nm), "%s", w->name);
		if (fwrite(nm, 80, 1, out) != 1 || fwrite(h, 24, 1, out) != 1 ||
		    fwrite(Q, k, n, out) != n || fwrite(D, 4, n * ng, out) != n * ng) {
			perror("write"); exit(1);
		}
	}
	for (int b = 0; b < nb && !O.rtn; b++) block_free(&bl[b]);
	free(bl); free(mu); free(sq); free(var); free(D); free(Q); free(lam); free(xw);
}

/*
 * Correlated synthetic rows with a mean, one block: the errors handed back
 * must be target - d q, the codes in range, the cost no higher than plain
 * rounding's and lower with each stage, and no single code may be left that
 * a move of one would improve once descent has stopped.
 */
static int selftest(void)
{
	enum { B = 96, N = 256, R = 7 };
	static float xt[B * N], mu[B], sq[B], T[RC * B], E[RC * B], G[RC * B];
	static int8_t Q[RC * B];
	struct block b = { .lo = 0, .B = B };
	double c[4];
	float d[RC];
	unsigned s = 1;
	int bad = 0;
	const struct opt keep = O;

#define RND() ((float)((s = s * 1103515245u + 12345u) >> 16 & 32767) / 16384.0f - 1.0f)
	for (int t = 0; t < N; t++) {
		float z[4] = { RND(), RND(), RND(), RND() };

		for (int i = 0; i < B; i++)
			xt[i * N + t] = 0.3f * (i % 5) + z[i & 3] * 2 + 0.3f * RND();
	}
	for (int i = 0; i < B; i++) {
		for (int t = 0; t < N; t++) {
			mu[i] += xt[i * N + t] / N;
			sq[i] += xt[i * N + t] * xt[i * N + t] / N;
		}
	}
	for (int r = 0; r < R; r++) {
		for (int i = 0; i < B; i++) T[r * B + i] = RND() * RND();
		d[r] = r ? 0.12f : 0.0f;     /* row 0: a row of zeros */
	}
	for (int m = 0; m < 4; m++) {
		O = keep;
		O.rho = 0; O.cross = 0; O.actorder = m == 3;
		O.babai = m >= 1; O.cd = m >= 2 ? 100 : 0;
		block_make(&b, xt, N, N, mu, sq);
		if (O.actorder)              /* the target in the block's order */
			for (int r = 0; r < R; r++) {
				float v[B];

				memcpy(v, T + r * B, sizeof(v));
				for (int i = 0; i < B; i++) T[r * B + i] = v[b.perm[i]];
			}
		solve_block(&b, T, d, R, Q, E, G);
		c[m] = 0;
		for (int r = 1; r < R; r++)
			for (int i = 0; i < B; i++) {
				double g = 0;
				int q = Q[r * B + i];

				for (int j = 0; j < B; j++) g += b.H[i * B + j] * E[r * B + j];
				c[m] += g * E[r * B + i];
				if (q < -8 || q > 7 ||
				    fabsf(T[r * B + i] - d[r] * q - E[r * B + i]) > 1e-4f) bad |= 1;
				if (m >= 2)
					for (int k = -1; k <= 1; k += 2)
						if (q + k >= -8 && q + k <= 7 &&
						    -2 * k * d[r] * g + d[r] * d[r] * b.H[i * B + i] <
							    -1e-3 * d[r] * d[r] * b.H[i * B + i]) bad |= 2;
			}
		block_free(&b);
	}
	O = keep;
	printf("selftest: cost rounding %.4f, feedback %.4f, + descent %.4f, "
	       "by energy %.4f\n", c[0], c[1], c[2], c[3]);
	if (!(c[1] < c[0] && c[2] <= c[1] * 1.0001 && c[3] < c[0])) bad |= 4;
	printf("selftest: %s (%d)\n", bad ? "FAILED" : "ok", bad);
	return bad ? 1 : 0;
}

/* a comma list of substrings */
static int listed(const char *l, const char *name)
{
	char b[256], *p, *q;

	snprintf(b, sizeof(b), "%s", l ? l : "");
	for (p = strtok_r(b, ",", &q); p; p = strtok_r(NULL, ",", &q))
		if (strstr(name, p)) return 1;
	return 0;
}

int main(int argc, char **argv)
{
	const char *model = NULL, *outp = NULL, *only = NULL, *tabp = NULL, *skip = NULL;
	struct rows fit = { 0 }, hold = { 0 };
	struct table tab = { 0 };
	struct gguf g;
	FILE *out = NULL;
	double sum[2] = { 0 }, t0 = now();
	int cnt = 0, dry = 0;
	char text[1024];
	size_t tl;

	tl = (size_t)snprintf(text, sizeof(text), "w4_solve");
	for (int i = 1; i < argc; i++) {
		const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
		char *s, *p;

		if (tl < sizeof(text) - 200)
			tl += (size_t)snprintf(text + tl, 180, " %s", a);
		if (!strcmp(a, "-x") || !strcmp(a, "--hold")) {
			struct rows *t = a[1] == 'x' ? &fit : &hold;

			s = strdup(v);
			for (p = strtok(s, ","); p; p = strtok(NULL, ",")) rows_open(t, p);
			i++;
		} else if (!strcmp(a, "--table")) { tabp = v; i++; }
		else if (!strcmp(a, "--absmax")) O.absmax = 1;
		else if (!strcmp(a, "--rtn")) O.rtn = 1;
		else if (!strcmp(a, "--rho")) { O.rho = atof(v); i++; }
		else if (!strcmp(a, "--damp")) { O.damp = atof(v); i++; }
		else if (!strcmp(a, "--tw")) { O.tw = atof(v); i++; }
		else if (!strcmp(a, "--nobabai")) O.babai = 0;
		else if (!strcmp(a, "--cd")) { O.cd = atoi(v); i++; }
		else if (!strcmp(a, "--actorder")) O.actorder = 1;
		else if (!strcmp(a, "--cross")) { O.cross = atoi(v); i++; }
		else if (!strcmp(a, "--ls")) { O.ls = atoi(v); i++; }
		else if (!strcmp(a, "--steps")) {
			O.nsteps = 0;
			s = strdup(v);
			for (p = strtok(s, ","); p && O.nsteps < 8; p = strtok(NULL, ","))
				O.steps[O.nsteps++] = atof(p);
			i++;
		} else if (!strcmp(a, "--only")) { only = v; i++; }
		else if (!strcmp(a, "--skip")) { skip = v; i++; }
		else if (!strcmp(a, "--noerr")) O.noerr = 1;
		else if (!strcmp(a, "--selftest")) return selftest();
		else if (!strcmp(a, "--dry")) dry = 1;
		else if (a[0] == '-') { fprintf(stderr, "what is %s\n", a); return 2; }
		else if (!model) model = a;
		else outp = a;
	}
	if (!model || !fit.n || (!outp && !dry)) {
		fprintf(stderr, "usage: w4_solve MODEL.gguf OUT.w4g -x ROWS[,..] "
			"[options, see the source]\n");
		return 2;
	}
	if (tabp) {
		FILE *f = fopen(tabp, "rb");

		if (!f) { perror(tabp); return 1; }
		fseek(f, 0, SEEK_END); tab.n = ftell(f); rewind(f);
		tab.p = malloc(tab.n);
		if (fread(tab.p, 1, tab.n, f) != tab.n || memcmp(tab.p, "CSACLIP2", 8)) {
			fprintf(stderr, "%s is not a step table\n", tabp);
			return 1;
		}
		fclose(f);
	}
	if (gguf_open(&g, model) < 0) return 1;
	if (!dry) {
		uint32_t l = (uint32_t)tl;

		out = fopen(outp, "wb");
		if (!out) { perror(outp); return 1; }
		fwrite("CHW4GQ02", 8, 1, out); fwrite(&l, 4, 1, out);
		fwrite(text, tl, 1, out);
	}
	{
		char have[80] = "";
		float *xt = NULL, *xh = NULL;
		size_t N = 0, Nh = 0;

		for (uint64_t i = 0; i < g.n_tensors; i++) {
			const struct gguf_tensor *w = &g.t[i];
			char src[80];

			if (w->n_dims != 2 || (only && !listed(only, w->name)) ||
			    listed(skip, w->name)) continue;
			source_name(w->name, src);
			if (strcmp(src, have)) {
				free(xt); free(xh);
				xt = rows_get(&fit, src, w->ne[0], &N);
				xh = rows_get(&hold, src, w->ne[0], &Nh);
				snprintf(have, sizeof(have), "%s", src);
			}
			if (!xt) continue;
			do_tensor(w, xt, N, xh, Nh, &tab, out, sum, &cnt);
		}
	}
	if (out && fclose(out)) { perror(outp); return 1; }
	printf("TOTAL %d tensors  rms err fit %.4f held %.4f  %.0f s\n", cnt,
	       sqrt(sum[0] / (cnt ? cnt : 1)), sqrt(sum[1] / (cnt ? cnt : 1)),
	       now() - t0);
	return 0;
}
