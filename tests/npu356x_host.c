// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK356x prompt backend with the NPU replaced by src/npu356x_sim.c.
 *
 * THE REFERENCE IS THE SCALAR BACKEND (CHARSIU_NPU356X_PIPE=0), the code
 * the TaishanPi 1M ran in r536 and r545, on the same simulator; the rule is
 * equality of the float bits. Every arm of CHARSIU_NPU356X_PIPE is held to it:
 * chunks of one and of many channel tiles, taller tasks, weight reuse, the
 * pack cache, a cache too small for the model, and an input declared unchanged.
 * A cell depends on its own row and channel only, so the tile's height and
 * width may not change a bit either.
 *
 * AND THE REFERENCE IS HELD TO THE MODEL'S ARITHMETIC: a float dot product, to
 * the backend's own error (2^-10 of sum |w x| for fp16, 1.5e-2 for int8), so
 * two arms wrong in the same way do not pass.
 */
#define _DEFAULT_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_npu356x.h"
#include "charsiu_npu356x_sim.h"

static uint32_t xs = 0x6a09e667u;
static uint32_t rnd(void) { xs ^= xs << 13; xs ^= xs >> 17; xs ^= xs << 5; return xs; }

/* the same matrix as an F16 tensor, which has no block path */
static struct gguf_tensor as_f16(const struct gguf_tensor *w)
{
	struct gguf_tensor t = *w;
	size_t k = w->ne[0], n = w->ne[1];
	uint16_t *d = malloc(k * n * 2);
	float *row = malloc(k * 4);

	for (size_t o = 0; o < n; o++) {
		gguf_row_f32(w, o, row);
		for (size_t c = 0; c < k; c++) {
			__fp16 h = (__fp16)row[c];

			memcpy(&d[o * k + c], &h, 2);
		}
	}
	free(row);
	t.type = GGML_F16;
	t.data = d;
	t.nbytes = k * n * 2;
	return t;
}

static struct gguf_tensor q8(unsigned k, unsigned n)
{
	struct gguf_tensor t = { .n_dims = 2, .ne = { k, n, 1, 1 }, .type = GGML_Q8_0 };
	size_t blocks = (size_t)k / 32 * n;
	uint8_t *d = malloc(blocks * 34);

	for (size_t b = 0; b < blocks; b++) {
		uint16_t s = (uint16_t)(0x1000 + rnd() % 0x400);    /* about 5e-4 */

		memcpy(d + b * 34, &s, 2);
		for (unsigned i = 0; i < 32; i++)
			d[b * 34 + 2 + i] = (uint8_t)(rnd() % 256 - 128);
		if (b % 97 == 5)                 /* a block of zeros */
			memset(d + b * 34 + 2, 0, 32);
	}
	t.data = d;
	t.nbytes = blocks * 34;
	return t;
}

static struct gguf_tensor q4(unsigned k, unsigned n)
{
	struct gguf_tensor t = { .n_dims = 2, .ne = { k, n, 1, 1 }, .type = GGML_Q4_0 };
	size_t blocks = (size_t)k / 32 * n;
	uint8_t *d = malloc(blocks * 18);

	for (size_t b = 0; b < blocks; b++) {
		/* about 1e-2, and ggml's scale may be negative */
		uint16_t s = (uint16_t)(0x2000 + rnd() % 0x400 + (rnd() & 1) * 0x8000);

		memcpy(d + b * 18, &s, 2);
		for (unsigned i = 0; i < 16; i++)
			d[b * 18 + 2 + i] = (uint8_t)rnd();
	}
	t.data = d;
	t.nbytes = blocks * 18;
	return t;
}

static const char *const names[] = { "CHARSIU_NPU356X_PIPE", "CHARSIU_NPU356X_MTILE",
	"CHARSIU_NPU356X_NTILE", "CHARSIU_NPU356X_WREUSE", "CHARSIU_NPU356X_CACHE",
	"CHARSIU_NPU356X_CACHE_MB", "CHARSIU_NPU356X_CHUNK_KB", "CHARSIU_NPU356X_LEAN" };

struct arm {
	const char *what;
	const char *v[8];
	int reuses;
};

static const struct arm arms[] = {
	{ "pipeline",             { "1" }, 0 },
	{ "one tile a chunk",     { "1", 0, 0, 0, 0, 0, "64" }, 0 },
	{ "cache",                { "1", 0, 0, 0, "1" }, 0 },
	{ "lean",                 { "1", 0, 0, 0, 0, 0, "128", "1" }, 0 },
	{ "cache of 1 MB",        { "1", 0, 0, 0, "1", "1", "256" }, 0 },
	{ "weight reuse",         { "1", 0, 0, "1" }, 1 },
	{ "64 rows",              { "1", "64" }, 0 },
	{ "96 rows",              { "1", "96" }, 0 },
	{ "160 rows",             { "1", "160" }, 0 },
	{ "8 rows",               { "1", "8" }, 0 },
	{ "48 channels",          { "1", 0, "48" }, 0 },
	{ "96 rows, reuse, cache", { "1", "96", 0, "1", "1" }, 1 },
};
#define NARMS (sizeof(arms) / sizeof(*arms))

static struct npu356x *open_arm(const struct arm *a, int i8)
{
	for (unsigned i = 0; i < 8; i++)
		if (a && a->v[i])
			setenv(names[i], a->v[i], 1);
		else
			unsetenv(names[i]);
	if (!a)
		setenv("CHARSIU_NPU356X_PIPE", "0", 1);
	setenv("CHARSIU_NPU356X_INT8", i8 ? "1" : "0", 1);
	setenv("CHARSIU_NPU356X_KVUP", "1", 1);
	memset(&sim356x_stats, 0, sizeof(sim356x_stats));
	return npu356x_open();
}

static int fails;
static void check(int ok, const char *fmt, const char *a, unsigned b, unsigned c, unsigned d)
{
	if (!ok) {
		printf("FAIL ");
		printf(fmt, a, b, c, d);
		printf("\n");
		fails++;
	}
}

int main(void)
{
	/* two matrices a shape: q then k on one input, as a layer sends them */
	static const struct { unsigned k, n, n2; } sh[] = {
		{ 1024, 2048, 1024 }, { 1024, 3072, 3072 }, { 3072, 1024, 16 }, { 576, 1536, 192 },
		{ 1600, 208, 80 }, { 32, 16, 16 },
	};
	static const unsigned ms[] = { 8, 13, 32, 80, 144, 161 };

	setenv("CHARSIU_SOC", "rk356x", 1);
	setenv("CHARSIU_NPU356X_MIN", "8", 1);
	setenv("CHARSIU_NPU356X_I8_TOP", "0", 1);   /* the reference has none */
	charsiu_threads_start(4);
	for (int i8 = 0; i8 < 2; i8++)
	for (unsigned q = 0; q < sizeof(sh) / sizeof(*sh); q++) {
		unsigned k = sh[q].k;

		/* 32 codes of int8 pass 65504 here: the shift is log2(K / 64), and
		 * the call goes back to the CPU by design. No model has a K of 32 */
		if (i8 && k == 32)
			continue;
		struct gguf_tensor w[2] = { q8(k, sh[q].n), q8(k, sh[q].n2) };

		if (q == 0 || q == 2 || q == 4) { /* the second one Q4_0 */
			free((void *)w[1].data);
			w[1] = q4(k, sh[q].n2);
		}
		if (q % 2) {                     /* or F16 */
			struct gguf_tensor f = as_f16(&w[1]);

			free((void *)w[1].data);
			w[1] = f;
		}
		float *X[6], *Y[6][2];

		{       /* the reference, and the reference's reference */
			struct npu356x *r = open_arm(NULL, i8);

			for (unsigned mi = 0; mi < 6; mi++) {
				unsigned m = ms[mi];

				X[mi] = malloc((size_t)m * k * 4);
				for (size_t i = 0; i < (size_t)m * k; i++)
					X[mi][i] = (float)((int)(rnd() % 20001) - 10000) / 3000.0f *
						   (rnd() % 300 ? 1 : 8);
				for (unsigned t = 0; t < 2; t++) {
					unsigned n = (unsigned)w[t].ne[1];

					Y[mi][t] = malloc((size_t)m * n * 4);
					check(!npu356x_matmul(r, &w[t], X[mi], m, Y[mi][t]),
					      "%s refused: k %u m %u t %u", "reference", k, m, t);
				}
			}
			npu356x_close(r);
			float *row = malloc(k * 4);
			double worst = 0;

			for (unsigned o = 0; o < sh[q].n; o += 7) {
				gguf_row_f32(&w[0], o, row);
				for (unsigned y = 0; y < ms[3]; y += 5) {
					double s = 0, mag = 0, e;

					for (unsigned c = 0; c < k; c++) {
						double p = (double)row[c] * X[3][(size_t)y * k + c];

						s += p;
						mag += fabs(p);
					}
					e = fabs(Y[3][0][(size_t)y * sh[q].n + o] - s) / mag;
					worst = e > worst ? e : worst;
				}
			}
			free(row);
			printf("%s K %4u N %4u/%-4u reference within %.1e of sum|wx|\n",
			       i8 ? "int8" : "fp16", k, sh[q].n, sh[q].n2, worst);
			check(worst < (i8 ? 1.5e-2 : 1.0 / 1024), "%s off the float dot, k %u n %u i8 %u",
			      "reference", k, sh[q].n, (unsigned)i8);
		}
		for (unsigned a = 0; a < NARMS; a++) {
			/* 160 rows of 1024 halves are more than the whole CBUF */
			int fits = i8 || !arms[a].v[1] || atoi(arms[a].v[1]) < 128;
			struct npu356x *r = open_arm(&arms[a], i8);
			float *got = malloc((size_t)161 * 3072 * 4);

			check((r != NULL) == fits, "%s opens or not (k %u, %u %u)", arms[a].what, k, 0, 0);
			if (!r) {
				free(got);
				continue;
			}
			for (unsigned pass = 0; pass < 2; pass++)
				for (unsigned mi = 0; mi < 6; mi++)
					for (unsigned t = 0; t < 2; t++) {
						size_t b = (size_t)ms[mi] * w[t].ne[1] * 4;
						int rc;

						memset(got, 0x7f, b);
						rc = t ? npu356x_matmul_same(r, &w[t], X[mi], ms[mi], got)
						       : npu356x_matmul(r, &w[t], X[mi], ms[mi], got);
						check(!rc, "%s refused: k %u m %u t %u", arms[a].what, k,
						      ms[mi], t);
						check(!memcmp(got, Y[mi][t], b),
						      "%s differs: k %u m %u t %u", arms[a].what, k, ms[mi], t);
					}
			/* the arm did what its name says */
			check(!sim356x_stats.refused, "%s: %u tasks refused (k %u i8 %u)", arms[a].what,
			      (unsigned)sim356x_stats.refused, k, (unsigned)i8);
			check(!!sim356x_stats.reused == arms[a].reuses, "%s: weight reuse seen %u (k %u i8 %u)",
			      arms[a].what, (unsigned)sim356x_stats.reused, k, (unsigned)i8);
			if (arms[a].v[1])
				check(sim356x_stats.max_h == (unsigned)atoi(arms[a].v[1]),
				      "%s: tallest task %u (k %u i8 %u)", arms[a].what, sim356x_stats.max_h,
				      k, (unsigned)i8);
			if (q == 1)
				printf("  %-22s %6lu tasks  weights %6.1f MB  inputs %5.1f  outputs %5.1f"
				       "  %u jobs queued at most, widest %u\n", arms[a].what,
				       sim356x_stats.tasks, sim356x_stats.weight_bytes / 1e6,
				       sim356x_stats.input_bytes / 1e6, sim356x_stats.output_bytes / 1e6,
				       sim356x_stats.max_queued, sim356x_stats.max_n);
			npu356x_close(r);
			free(got);
		}
		/* a new input at the old address must be packed again */
		{
			struct npu356x *r = open_arm(&arms[0], i8);
			size_t b = (size_t)ms[2] * sh[q].n * 4;
			float *one = malloc(b), *two = malloc(b);

			check(!npu356x_matmul(r, &w[0], X[2], ms[2], one), "%s %u%u%u", "refused", k, 0, 0);
			for (unsigned i = 0; i < k; i++)
				X[2][i] = -X[2][i];
			/* too few rows: refused, and still a new input */
			check(npu356x_matmul(r, &w[0], X[2], 4, two) != 0, "%s %u%u%u", "4 rows taken", k, 0, 0);
			check(!npu356x_matmul_same(r, &w[0], X[2], ms[2], two), "%s %u%u%u", "refused", k, 0, 0);
			check(memcmp(one, two, b) != 0, "%s (k %u, %u %u)", "a stale input was reused", k, 0, 0);
			npu356x_close(r);
			free(one);
			free(two);
		}
		for (unsigned mi = 0; mi < 6; mi++) {
			free(X[mi]);
			free(Y[mi][0]);
			free(Y[mi][1]);
		}
		free((void *)w[0].data);
		free((void *)w[1].data);
	}
	/*
	 * CHARSIU_NPU356X_I8_TOP: with outliers planted, the split has to bring
	 * the answer closer to the float dot, by a lot, and give the same bits
	 * whatever the chunk, the tile and the pack cache.
	 */
	for (unsigned k = 1024; k <= 3072; k += 2048) {
		static const struct arm v[] = {
			{ "top, pipeline", { "1" }, 0 }, { "top, chunks", { "1", 0, 0, 0, 0, 0, "64" }, 0 },
			{ "top, 96 rows, reuse, cache", { "1", "96", 0, "1", "1" }, 1 },
		};
		struct gguf_tensor w = q8(k, 512);
		unsigned m = 141, n = 512;
		float *X = malloc((size_t)m * k * 4), *Y[2], *Z = malloc((size_t)m * n * 4);
		float *row = malloc(k * 4);
		double err[2] = { 0, 0 };

		for (size_t i = 0; i < (size_t)m * k; i++)
			X[i] = (float)((int)(rnd() % 2001) - 1000) / 1000.0f;
		for (unsigned y = 0; y < m; y++) {       /* two shared columns and one of its own */
			X[(size_t)y * k + 7] = 60;
			X[(size_t)y * k + k - 3] = -45;
			X[(size_t)y * k + rnd() % k] = 30;
		}
		for (unsigned t = 0; t < 2; t++) {
			struct npu356x *r;

			setenv("CHARSIU_NPU356X_I8_TOP", t ? "3" : "0", 1);
			r = open_arm(&v[0], 1);
			Y[t] = malloc((size_t)m * n * 4);
			check(!npu356x_matmul(r, &w, X, m, Y[t]), "%s refused k %u (%u %u)", "top", k, t, 0);
			npu356x_close(r);
			for (unsigned o = 0; o < n; o += 3) {
				gguf_row_f32(&w, o, row);
				for (unsigned y = 0; y < m; y += 5) {
					double sum = 0;

					for (unsigned c = 0; c < k; c++)
						sum += (double)row[c] * X[(size_t)y * k + c];
					sum -= Y[t][(size_t)y * n + o];
					err[t] += sum * sum;
				}
			}
		}
		printf("int8 K %4u, outliers: squared error %.3g, with the 3 largest on the CPU %.3g\n",
		       k, err[0], err[1]);
		check(err[1] * 20 < err[0], "%s: no gain at k %u (%u %u)", "top", k, 0, 0);
		for (unsigned a = 0; a < 3; a++) {
			struct npu356x *r = open_arm(&v[a], 1);

			for (unsigned p = 0; p < 2; p++) {
				check(!npu356x_matmul(r, &w, X, m, Z), "%s refused k %u (%u %u)", v[a].what, k, p, 0);
				check(!memcmp(Z, Y[1], (size_t)m * n * 4), "%s differs k %u (%u %u)", v[a].what, k, p, 0);
				memset(Z, 0, (size_t)m * n * 4);
				check(!npu356x_matmul_same(r, &w, X, m, Z), "%s refused k %u (%u %u)", v[a].what, k, p, 1);
				check(!memcmp(Z, Y[1], (size_t)m * n * 4), "%s differs k %u (%u %u)", v[a].what, k, p, 1);
			}
			npu356x_close(r);
		}
		free((void *)w.data);
		free(X); free(Y[0]); free(Y[1]); free(Z); free(row);
	}
	/*
	 * THE PACK FILE: the first backend writes it at its close, the second
	 * reads it, and both give the bits of one without a file. Another stamp,
	 * another tile and a cut file are each a file to ignore.
	 */
	{
		static const struct arm v = { "pack file", { "1" }, 0 };
		struct gguf_tensor w = q8(3072, 512), w2 = q4(1024, 1536);
		char path[64], cut[80];
		unsigned m = 45;
		float *X = malloc((size_t)m * 3072 * 4), *Y = malloc((size_t)m * 512 * 4);
		float *Y2 = malloc((size_t)m * 1536 * 4), *Z = malloc((size_t)m * 1536 * 4);
		long size = 0;

		snprintf(w.name, sizeof(w.name), "blk.0.a");
		snprintf(w2.name, sizeof(w2.name), "blk.0.b");
		snprintf(path, sizeof(path), "build/npu356x_pf.%ld.wq", (long)getpid());
		for (size_t i = 0; i < (size_t)m * 3072; i++)
			X[i] = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
		setenv("CHARSIU_NPU356X_I8_TOP", "2", 1);
		unsetenv("CHARSIU_NPU_CACHE");
		for (unsigned pass = 0; pass < 6; pass++) {
			/* 0 no file, 1 writes, 2 reads, 3 another stamp, 4 a cut file, 5 reads */
			struct npu356x *r;
			struct stat sb;

			if (pass) {
				setenv("CHARSIU_NPU_CACHE", path, 1);
				setenv("CHARSIU_NPU_CACHE_STAMP", pass == 3 ? "9:9" : "1:2", 1);
			}
			if (pass == 4) {
				check(!truncate(path, size - 4096), "%s %u%u%u", "truncate", 0, 0, 0);
			}
			r = open_arm(&v, 1);
			for (unsigned again = 0; again < 2; again++) {
				check(!npu356x_matmul(r, &w, X, m, pass ? Z : Y), "%s refused, pass %u (%u %u)",
				      "pack file", pass, again, 0);
				check(!pass || !memcmp(Z, Y, (size_t)m * 512 * 4), "%s differs, pass %u (%u %u)",
				      "pack file", pass, again, 0);
				check(!npu356x_matmul(r, &w2, X, m, pass ? Z : Y2), "%s refused, pass %u (%u %u)",
				      "pack file", pass, again, 1);
				check(!pass || !memcmp(Z, Y2, (size_t)m * 1536 * 4), "%s differs, pass %u (%u %u)",
				      "pack file", pass, again, 1);
			}
			/* 1.5 MB each, at most 1 MB a chunk: 2 + 2, twice */
			check(npu356x_file_hits(r) == (pass == 2 || pass == 5 ? 8ul : 0ul),
			      "%s: %u chunks from it, pass %u (%u)", "pack file",
			      (unsigned)npu356x_file_hits(r), pass, 0);
			npu356x_close(r);
			if (pass) {
				check(!stat(path, &sb), "%s not written, pass %u (%u %u)", "pack file", pass, 0, 0);
				size = pass == 1 ? (long)sb.st_size : size;
				check(size == (long)sb.st_size, "%s: another size, pass %u (%u %u)", "pack file",
				      pass, 0, 0);
			}
			/* pass 3 left a file with the other stamp: write ours back */
			if (pass == 3) {
				setenv("CHARSIU_NPU_CACHE_STAMP", "1:2", 1);
				r = open_arm(&v, 1);
				npu356x_matmul(r, &w, X, m, Z);
				npu356x_matmul(r, &w2, X, m, Z);
				npu356x_close(r);
			}
		}
		snprintf(cut, sizeof(cut), "%s.tmp.%ld", path, (long)getpid());
		check(access(cut, F_OK) != 0, "%s: a temporary file left (%u %u %u)", "pack file", 0, 0, 0);
		remove(path);
		unsetenv("CHARSIU_NPU_CACHE");
		free((void *)w.data); free((void *)w2.data);
		free(X); free(Y); free(Y2); free(Z);
	}
	setenv("CHARSIU_NPU356X_I8_TOP", "0", 1);
	/* an overflowing fp16 row is reported, and the backend stays on */
	{
		struct npu356x *r = open_arm(&arms[0], 0);
		struct gguf_tensor w = q8(1024, 64);
		float *X = malloc(32 * 1024 * 4), *Y = malloc(32 * 64 * 4);

		const unsigned *bad;

		for (unsigned i = 0; i < 32 * 1024; i++)
			X[i] = i / 1024 == 5 || i / 1024 == 17 ? 60000.0f : 1.0f;
		/* two rows of 32: only they come back, the others are answers */
		check(!npu356x_matmul(r, &w, X, 32, Y), "%s %u%u%u", "refused for two rows", 0, 0, 0);
		check(npu356x_bad_rows(r, &bad) == 2 && bad[0] == 5 && bad[1] == 17,
		      "%s %u%u%u", "the bad rows are not 5 and 17", 0, 0, 0);
		for (unsigned i = 0; i < 32 * 64; i++)
			if (i / 64 != 5 && i / 64 != 17)
				check(isfinite(Y[i]), "%s %u%u%u", "an unreported inf", i, 0, 0);
		for (unsigned i = 0; i < 32 * 1024; i++)
			X[i] = 60000.0f;
		check(npu356x_matmul(r, &w, X, 32, Y) != 0, "%s %u%u%u", "every row bad and taken", 0, 0, 0);
		for (unsigned i = 0; i < 32 * 1024; i++)
			X[i] = 1.0f;
		check(!npu356x_matmul(r, &w, X, 32, Y) && !npu356x_bad_rows(r, &bad),
		      "%s %u%u%u", "off after an inf", 0, 0, 0);
		npu356x_close(r);
		setenv("CHARSIU_NPU356X_KVUP", "0", 1);
		r = npu356x_open();
		check(npu356x_matmul_same(r, &w, X, 32, Y) != 0, "%s %u%u%u", "KVUP=0 did not refuse", 0, 0, 0);
		npu356x_close(r);
		free((void *)w.data);
		free(X);
		free(Y);
	}
	/*
	 * THE DEFAULTS are int8 with four out and k, v and up on the NPU;
	 * CHARSIU_NPU356X_INT8=0 is fp16 with those three on the CPU.
	 */
	{
		static const char *const all[] = { "CHARSIU_NPU356X_INT8", "CHARSIU_NPU356X_I8_TOP",
			"CHARSIU_NPU356X_KVUP", "CHARSIU_NPU356X_PIPE" };
		static const char *const spelt[2][4] = { { "1", "4", "1", "1" }, { "0", "0", "0", "1" } };
		struct gguf_tensor w = q8(1024, 256);
		unsigned m = 144, k = 1024;
		size_t b = (size_t)m * 256 * 4;
		float *X = malloc((size_t)m * k * 4), *Y[4];

		for (size_t i = 0; i < (size_t)m * k; i++)
			X[i] = (float)((int)(rnd() % 2001) - 1000) / 500.0f * (rnd() % 200 ? 1 : 9);
		for (unsigned i = 0; i < 7; i++)
			unsetenv(names[i]);
		for (unsigned a = 0; a < 4; a++) {       /* default, spelt out, INT8=0, spelt out */
			struct npu356x *r;

			for (unsigned i = 0; i < 4; i++)
				if (a & 1)
					setenv(all[i], spelt[a / 2][i], 1);
				else
					unsetenv(all[i]);
			if (a == 2)
				setenv("CHARSIU_NPU356X_INT8", "0", 1);
			r = npu356x_open();
			Y[a] = malloc(b);
			check(!npu356x_matmul(r, &w, X, m, Y[a]), "%s refused (%u %u %u)", "defaults", a, 0, 0);
			check((npu356x_matmul_same(r, &w, X, m, Y[a]) == 0) == (a < 2),
			      "%s: k, v and up on the wrong side (%u %u %u)", "defaults", a, 0, 0);
			npu356x_close(r);
		}
		check(!memcmp(Y[0], Y[1], b), "%s: not int8 with four out (%u %u %u)", "defaults", 0, 0, 0);
		check(!memcmp(Y[2], Y[3], b), "%s: INT8=0 is not fp16 (%u %u %u)", "defaults", 0, 0, 0);
		check(memcmp(Y[0], Y[2], b) != 0, "%s: int8 and fp16 are the same (%u %u %u)", "defaults", 0, 0, 0);
		for (unsigned a = 0; a < 4; a++)
			free(Y[a]);
		free(X);
		free((void *)w.data);
	}
	printf("npu356x_host: %s\n", fails ? "FAIL" : "PASS");
	return fails != 0;
}
