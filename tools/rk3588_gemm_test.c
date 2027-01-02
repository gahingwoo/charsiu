// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * Does the RK3588 emitter compute a matmul, and at which shapes?
 *
 *   rk3588_gemm_test [K] [N]
 *
 * THE DECISION RULE, STATED BEFORE ANY RUN.
 *
 * The NPU's output is int8 through the DPU requantiser, so the oracle is that
 * requantiser modelled on the CPU: q = clamp(round(acc * scale / 2^(shift-1))),
 * with the two fields rk3588_out_cvt computes. Its rounding mode is NOT known,
 * so a value counts as
 *   exact   if it equals the model,
 *   near    if it is one away (a rounding disagreement),
 *   wrong   otherwise.
 * A shape PASSES when it has no wrong values and at least 90% exact.
 *
 * THE CONTROL RUNS FIRST and is the square shape Mesa runs MobileNet through,
 * w = h = 4. If the control does not pass, the emitter is wrong and no other
 * row means anything; the program says so and stops.
 *
 * AND THE ORACLE MUST BE ABLE TO FAIL. Every passing row is scored a second
 * time against the reference computed with B's rows rotated by one. That has
 * to come out mostly wrong; if it does not, the outputs are too narrow to tell
 * a right answer from a wrong one and the PASS is void. The output must also
 * carry at least 32 distinct values, so a row of saturated or zero outputs
 * cannot pass.
 *
 *   rk3588_gemm_test --i32 [--no-slack] [K] [N]
 *   rk3588_gemm_test --i32 [--no-slack] --tiled [K] [N] [tile N]
 *
 * --i32 IS THE RAW ACCUMULATOR (rk3588_mm.out_i32), and its oracle has no
 * tolerance: every int32 must EQUAL the CPU's sum of (A - 0x80) * (B - 0x80),
 * with A and B drawn over the whole int8 range. K is zero padded on the host
 * to a multiple of 32. The rotated-B reference must still score mostly wrong
 * and the output carry at least 32 distinct values (half the cells if fewer),
 * as above. Its control is w = 1, h = 4, the shape decode pads M = 1 to, and
 * its tiled shapes are M = 4 and 16 down the height, the layout
 * rocket-userspace runs. --no-slack drops the extra input bank.
 *
 *   rk3588_gemm_test --rk356x [--i32] [K] [N]
 *
 * --rk356x runs the RK3566/RK3568 program (rk3588_mm.rk356x) on that NPU.
 * The first timeout ends the run: no further job is submitted.
 *
 *   rk3588_gemm_test --rk356x --i8f16 [K] [N]
 *
 * --i8f16 IS THE int8 PROGRAM WITH AN fp16 OUTPUT (rk356x_out_f16): DPU
 * DATA_FORMAT out precision fp16 with int8 in and proc, the word the vendor
 * uses on its int8 convolutions with fp16 output. The K=256 control is
 * exact on a TaishanPi 1M (r542). Operands are in [-8, 7] (CHARSIU_I8F16_WIDE=1: all of
 * int8); a cell passes when |got - acc * 2^-shift| <= 2^-10 |acc * 2^-shift|
 * + 1 (fp16 rounding, plus one unit for an integer shift ahead of the
 * conversion), the shift CHARSIU_I8F16_SHIFT (default 0). The rotated-B
 * reference must fail more than half the cells.
 *
 * CHARSIU_GEMM_REPS=N, any int8 arm: the job is submitted N more times and
 * the median wall time from submit to output is printed, with the weight
 * bytes over it. CHARSIU_GEMM_SECONDS=S stops the repeats after S seconds;
 * CHARSIU_GEMM_ONLY_CONTROL=1 ends the run after the control shape.
 *
 *   rk3588_gemm_test --f16
 *
 * --f16 IS THE fp16 ARM (rk3588_mm.f16: fp16 in, fp32 out), at the shapes
 * attention gives it: q rows against a head's keys (K = head dim, N =
 * positions) and probabilities against its values (K = positions, N = head
 * dim), M the rows of a prompt chunk. The MAC's rounding order is not known,
 * so the oracle is a double sum of the same halves and a cell PASSES when
 * |got - want| <= 2^-18 * sum |a b| over its K products. A shape passes with
 * every cell passing; the rotated-B reference must fail more than half its
 * cells, and the share of cells bit-equal to an ascending fp32 sum is
 * printed, as information about the MAC's order, not as the decision.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu.h"
#include "charsiu_rk3588.h"

#define REG_WORDS 512

static int g_i32;            /* --i32 */
static int g_f16;            /* --f16 */
static int g_f16_dead;       /* a timeout: no further submit */
static unsigned g_slack = 1; /* --no-slack makes it 0; the int8 arm ignores it */
static int g_rk356x;         /* --rk356x: the RK3566/RK3568 program, its device */
static int g_dead;           /* a timeout: no further submit, the run stops */
static int g_i8f16;          /* --i8f16: int8 in, fp16 out (rk356x_out_f16) */
static unsigned g_i8f16_shift; /* CHARSIU_I8F16_SHIFT, the OUT_CVT shift */
static int g_i8f16_wide;     /* CHARSIU_I8F16_WIDE=1: operands over all of int8 */

static int score_i8f16(const struct rk3588_mm *mm, const void *raw,
		       const uint8_t *A, const uint8_t *B);
static void time_reps(struct charsiu_device *dev, const struct rk3588_mm *mm,
		      struct charsiu_bo *reg, unsigned nreg, uint32_t *ins, uint32_t *outs,
		      struct charsiu_bo *ob);

struct score {
	unsigned exact, near, wrong, distinct;
};

/*
 * xorshift, NOT an LCG. The first version of this used an LCG's bits 8..11,
 * which repeat every 4096 draws: at K = 1024 every row of A was the same few
 * rows, the outputs collapsed to two to four values, and a right answer could
 * not be told from a wrong one. The distinct-value floor caught it.
 */
static uint32_t xs = 0x9e3779b9u;

static int rnd(int lo, int hi)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return lo + (int)(xs % (unsigned)(hi - lo + 1));
}

static uint8_t requant(const struct rk3588_mm *mm, int64_t acc)
{
	unsigned scale, shift;
	double v;
	long q;

	rk3588_out_cvt(mm, &scale, &shift);
	v = (double)acc * scale / (double)(1ull << (shift - 1));
	q = lround(v) + ((long)mm->output_zp - 0x80);
	if (q < -128) q = -128;
	if (q > 127) q = 127;
	return (uint8_t)(q + 0x80);
}

static void reference(const struct rk3588_mm *mm, const uint8_t *A,
		      const uint8_t *B, unsigned rot, uint8_t *C)
{
	unsigned m = mm->w * mm->h;

	for (unsigned r = 0; r < m; r++)
		for (unsigned o = 0; o < mm->n; o++) {
			const uint8_t *b = B + (size_t)((o + rot) % mm->n) * mm->k;
			int64_t acc = 0;

			for (unsigned i = 0; i < mm->k; i++)
				acc += ((int)A[(size_t)r * mm->k + i] - (int)mm->input_zp) *
				       ((int)b[i] - (int)mm->weight_zp);
			C[(size_t)r * mm->n + o] = requant(mm, acc);
		}
}

static struct score compare(const uint8_t *got, const uint8_t *want, size_t n)
{
	struct score s = { 0 };
	unsigned char seen[256] = { 0 };

	for (size_t i = 0; i < n; i++) {
		int d = (int)got[i] - (int)want[i];

		if (!d) s.exact++;
		else if (d == 1 || d == -1) s.near++;
		else s.wrong++;
		if (!seen[got[i]]++)
			s.distinct++;
	}
	return s;
}

static int passes(struct score s, size_t n)
{
	unsigned floor = n / 2 < 32 ? (unsigned)(n / 2) : 32;

	return !s.wrong && s.exact * 10 >= n * 9 && s.distinct >= floor;
}

/* the int32 oracle: sum over the logical K, B's rows rotated by rot */
static void reference_i32(unsigned m, unsigned k, unsigned n, const uint8_t *A,
			  const uint8_t *B, unsigned rot, int32_t *C)
{
	for (unsigned r = 0; r < m; r++)
		for (unsigned o = 0; o < n; o++) {
			const uint8_t *b = B + (size_t)((o + rot) % n) * k;
			int32_t acc = 0;

			for (unsigned i = 0; i < k; i++)
				acc += ((int)A[(size_t)r * k + i] - 0x80) * ((int)b[i] - 0x80);
			C[(size_t)r * n + o] = acc;
		}
}

static int cmp_i32(const void *a, const void *b)
{
	int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;

	return x < y ? -1 : x > y;
}

/* exact or wrong, nothing between; distinct counted on a sorted copy */
static struct score compare_i32(const int32_t *got, const int32_t *want, size_t n)
{
	struct score s = { 0 };
	int32_t *t = malloc(n * sizeof(*t));

	for (size_t i = 0; i < n; i++) {
		if (got[i] == want[i]) s.exact++;
		else s.wrong++;
	}
	if (t) {
		memcpy(t, got, n * sizeof(*t));
		qsort(t, n, sizeof(*t), cmp_i32);
		for (size_t i = 0; i < n; i++)
			s.distinct += !i || t[i] != t[i - 1];
		free(t);
	}
	return s;
}

static int passes_i32(struct score s, size_t n)
{
	unsigned floor = n / 2 < 32 ? (unsigned)(n / 2) : 32;

	return !s.wrong && s.distinct >= floor;
}

/*
 * The i32 arm's operands: A and B over the whole int8 range, then K padded to
 * a multiple of 32 with 0x80 (zero). mm->k becomes the padded K; *k keeps the
 * logical one, which is what the oracle sums over.
 */
static int make_i32_operands(struct rk3588_mm *mm, unsigned m, uint8_t **A, uint8_t **B,
			     uint8_t **Ap, uint8_t **Bp)
{
	unsigned k = mm->k, kp = (k + RK3588_I32_KALIGN - 1) / RK3588_I32_KALIGN * RK3588_I32_KALIGN;

	*A = malloc((size_t)m * k);
	*B = malloc((size_t)mm->n * k);
	*Ap = malloc((size_t)m * kp);
	*Bp = malloc((size_t)mm->n * kp);
	if (!*A || !*B || !*Ap || !*Bp)
		return -1;
	for (size_t i = 0; i < (size_t)m * k; i++) (*A)[i] = (uint8_t)(0x80 + rnd(-128, 127));
	for (size_t i = 0; i < (size_t)mm->n * k; i++) (*B)[i] = (uint8_t)(0x80 + rnd(-128, 127));
	rk3588_pad_k(*A, m, k, kp, 0x80, *Ap);
	rk3588_pad_k(*B, mm->n, k, kp, 0x80, *Bp);
	mm->k = kp;
	mm->out_i32 = 1;
	mm->in_slack = g_slack;
	return 0;
}

/* score an i32 output; prints the verdict, returns 1 pass, 0 fail or void */
static int score_i32(const struct rk3588_mm *mm, const void *raw, unsigned k,
		     const uint8_t *A, const uint8_t *B)
{
	unsigned m = mm->w * mm->h;
	size_t cells = (size_t)m * mm->n;
	int32_t *C = malloc(cells * sizeof(*C)), *R = malloc(cells * sizeof(*R));
	struct score s, x;
	int ok = 0;

	if (!C || !R) {
		printf("out of memory\n");
		goto out;
	}
	rk3588_unpack_output_i32(mm, raw, C);
	reference_i32(m, k, mm->n, A, B, 0, R);
	/* CHARSIU_GEMM_RAWDUMP=FILE: the raw output buffer, then the reference */
	if (getenv("CHARSIU_GEMM_RAWDUMP")) {
		FILE *f = fopen(getenv("CHARSIU_GEMM_RAWDUMP"), "wb");

		if (f) {
			fwrite(raw, 1, rk3588_output_bytes(mm) + 32768, f);
			fwrite(R, sizeof(*R), cells, f);
			fclose(f);
		}
	}
	s = compare_i32(C, R, cells);
	ok = passes_i32(s, cells);
	printf("%7u equal %6u wrong  %5u distinct  %s", s.exact, s.wrong, s.distinct,
	       ok ? "PASS" : "FAIL");
	if (ok) {
		reference_i32(m, k, mm->n, A, B, 1, R);
		x = compare_i32(C, R, cells);
		if (x.wrong * 2 < cells) {
			printf("  VOID: the rotated reference scores %u wrong of %zu", x.wrong, cells);
			ok = 0;
		}
	} else if (s.wrong) {
		printf("\n      got :");
		for (unsigned i = 0; i < 6 && i < cells; i++) printf(" %8d", C[i]);
		printf("\n      want:");
		reference_i32(m, k, mm->n, A, B, 0, R);
		for (unsigned i = 0; i < 6 && i < cells; i++) printf(" %8d", R[i]);
	}
	printf("\n");
out:
	free(C); free(R);
	return ok;
}

/* returns 1 pass, 0 fail, -1 the run itself failed */
static int run(struct charsiu_device *dev, unsigned w, unsigned h,
	       unsigned k, unsigned n, const char *label)
{
	struct rk3588_mm mm = {
		.w = w, .h = h, .k = k, .n = n,
		.input_zp = 0x80, .weight_zp = 0x80, .output_zp = 0x80,
		.input_scale = 1.0f, .weight_scale = 1.0f,
		.rk356x = (unsigned)g_rk356x,
		.rk356x_out_f16 = (unsigned)g_i8f16, .rk356x_out_shift = g_i8f16_shift,
	};
	struct charsiu_bo in = { 0 }, wt = { 0 }, bs = { 0 }, ob = { 0 }, reg = { 0 };
	unsigned m = w * h;

	if (g_dead)
		return -1;
	uint8_t *A = NULL, *B = NULL, *Ap = NULL, *Bp = NULL;
	uint8_t *C = malloc((size_t)m * n), *R = malloc((size_t)m * n);
	uint8_t *X = malloc((size_t)m * n);
	size_t nreg;
	int rc = -1;

	if (g_i32) {
		if (make_i32_operands(&mm, m, &A, &B, &Ap, &Bp))
			goto oom;
	} else {
		A = malloc((size_t)m * k);
		B = malloc((size_t)n * k);
	}

	/*
	 * A POWER OF TWO SCALE SIZED TO K. An accumulator over K products of
	 * values in [-8, 7] has a spread of about 21 * sqrt(K); dividing by a
	 * power of two near a quarter of that keeps most outputs inside int8
	 * without saturating them all. A fixed 1/8 saturated everything at
	 * K = 1024.
	 */
	mm.output_scale = exp2f(roundf(log2f(21.0f * sqrtf((float)k) / 40.0f)));

oom:
	printf("  %-22s w=%-3u h=%-3u M=%-4u ", label, w, h, m);
	if (!A || !B || !C || !R || !X) {
		printf("out of memory\n");
		goto out;
	}
	if (!g_i32) {
		int lo = g_i8f16_wide ? -128 : -8, hi = g_i8f16_wide ? 127 : 7;

		for (size_t i = 0; i < (size_t)m * k; i++) A[i] = (uint8_t)(0x80 + rnd(lo, hi));
		for (size_t i = 0; i < (size_t)n * k; i++) B[i] = (uint8_t)(0x80 + rnd(lo, hi));
	}

	/* the i32 output gets a bank of margin past its cube, as rocket-userspace's does */
	if (charsiu_bo_alloc(dev, rk3588_input_bytes(&mm) + 4096, &in) ||
	    charsiu_bo_alloc(dev, rk3588_weight_bytes(&mm) + 4096, &wt) ||
	    charsiu_bo_alloc(dev, rk3588_bias_bytes(&mm) + 4096, &bs) ||
	    charsiu_bo_alloc(dev, rk3588_output_bytes(&mm) + 32768, &ob) ||
	    charsiu_bo_alloc(dev, REG_WORDS * 8, &reg)) {
		printf("a buffer would not allocate\n");
		goto out;
	}
	mm.input_addr = (uint32_t)in.dma_address;
	mm.weight_addr = (uint32_t)wt.dma_address;
	mm.bias_addr = (uint32_t)bs.dma_address;
	mm.output_addr = (uint32_t)ob.dma_address;

	charsiu_bo_prep(dev, &in, 1000000000);
	memset(in.map, 0, in.size);
	rk3588_pack_input(&mm, g_i32 ? Ap : A, in.map);
	charsiu_bo_fini(dev, &in);

	charsiu_bo_prep(dev, &wt, 1000000000);
	memset(wt.map, 0, wt.size);
	rk3588_pack_weights(&mm, g_i32 ? Bp : B, wt.map);
	charsiu_bo_fini(dev, &wt);

	charsiu_bo_prep(dev, &bs, 1000000000);
	if (g_i32)
		memset(bs.map, 0, bs.size);   /* not read: the i32 program has no bias */
	else
		rk3588_fill_bias(&mm, B, NULL, bs.map);
	charsiu_bo_fini(dev, &bs);

	/* a pattern, not zero, so "the NPU wrote nothing" cannot read as 0x80 */
	charsiu_bo_prep(dev, &ob, 1000000000);
	memset(ob.map, 0x5a, ob.size);
	charsiu_bo_fini(dev, &ob);

	charsiu_bo_prep(dev, &reg, 1000000000);
	memset(reg.map, 0, reg.size);
	nreg = rk3588_emit_matmul(&mm, reg.map, REG_WORDS);
	charsiu_bo_fini(dev, &reg);
	if (!nreg) {
		printf("refused: needs more than one task\n");
		rc = 0;
		goto out;
	}

	{
		uint32_t ins[3] = { in.handle, wt.handle, bs.handle };
		uint32_t outs[1] = { ob.handle };

		if (charsiu_submit(dev, &reg, (unsigned)nreg, ins, 3, outs, 1)) {
			printf("the submit failed\n");
			goto out;
		}
	}
	if (charsiu_bo_prep(dev, &ob, 2000000000)) {
		printf("timed out waiting for the output; no further submit\n");
		g_dead = 1;
		goto out;
	}
	if (g_i32 || g_i8f16) {
		rc = g_i32 ? score_i32(&mm, ob.map, k, A, B) : score_i8f16(&mm, ob.map, A, B);
		charsiu_bo_fini(dev, &ob);
		if (rc == 1 && getenv("CHARSIU_GEMM_REPS")) {
			uint32_t ins[3] = { in.handle, wt.handle, bs.handle }, outs[1] = { ob.handle };

			time_reps(dev, &mm, &reg, (unsigned)nreg, ins, outs, &ob);
		}
		goto out;
	}
	rk3588_unpack_output(&mm, ob.map, C);
	charsiu_bo_fini(dev, &ob);

	reference(&mm, A, B, 0, R);
	{
		size_t cells = (size_t)m * n;
		struct score s = compare(C, R, cells);
		int ok = passes(s, cells);

		printf("%5u exact %4u near %5u wrong  %3u distinct  %s\n",
		       s.exact, s.near, s.wrong, s.distinct, ok ? "PASS" : "FAIL");
		if (ok && getenv("CHARSIU_GEMM_REPS")) {
			uint32_t ins[3] = { in.handle, wt.handle, bs.handle }, outs[1] = { ob.handle };

			time_reps(dev, &mm, &reg, (unsigned)nreg, ins, outs, &ob);
		}
		if (ok) {
			struct score x;

			reference(&mm, A, B, 1, X);
			x = compare(C, X, cells);
			if (x.wrong * 2 < cells) {
				printf("      VOID: the rotated reference scores %u wrong of %zu, "
				       "so this oracle cannot tell\n", x.wrong, cells);
				ok = 0;
			}
		} else if (s.wrong) {
			printf("      got :");
			for (unsigned i = 0; i < 8 && i < cells; i++) printf(" %4d", (int)C[i] - 0x80);
			printf("\n      want:");
			for (unsigned i = 0; i < 8 && i < cells; i++) printf(" %4d", (int)R[i] - 0x80);
			printf("\n");
		}
		rc = ok;
	}
out:
	if (reg.handle) charsiu_bo_free(dev, &reg);
	if (ob.handle) charsiu_bo_free(dev, &ob);
	if (bs.handle) charsiu_bo_free(dev, &bs);
	if (wt.handle) charsiu_bo_free(dev, &wt);
	if (in.handle) charsiu_bo_free(dev, &in);
	free(A); free(B); free(C); free(R); free(X); free(Ap); free(Bp);
	return rc;
}

static double now_us(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static int cmp_double(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

#define MAX_TILES 256
#define TIMED_REPS 20

/*
 * THE TILED PROJECTION. Same oracle and same decision rule as run(), at a
 * shape that needs more than one task. as_tasks = 0 sends one job per tile,
 * which the scheduler may spread over the three cores; 1 sends one job
 * holding every tile as a task, which runs them in order on one core.
 *
 * Correctness is scored on the FIRST submit; the timed repeats after it
 * reuse the same buffers and are not re-scored, so a time is only reported
 * for a run that passed.
 */
static int run_tiled(struct charsiu_device *dev, unsigned w, unsigned h,
		     unsigned k, unsigned n, unsigned nt, int as_tasks)
{
	struct rk3588_mm mm = {
		.w = w, .h = h, .k = k, .n = n,
		.input_zp = 0x80, .weight_zp = 0x80, .output_zp = 0x80,
		.input_scale = 1.0f, .weight_scale = 1.0f,
		.rk356x = (unsigned)g_rk356x,
	};
	struct rk3588_tile tiles[MAX_TILES];
	struct charsiu_task tasks[MAX_TILES];
	struct charsiu_joblist jobs[MAX_TILES] = { 0 };
	struct charsiu_bo in = { 0 }, wt = { 0 }, bs = { 0 }, ob = { 0 }, reg = { 0 };
	unsigned m = w * h, count;
	size_t wbytes = 0, stride = 0;
	uint8_t *A = NULL, *B = NULL, *Ap = NULL, *Bp = NULL;
	uint8_t *C = malloc((size_t)m * n), *R = malloc((size_t)m * n);
	uint8_t *X = malloc((size_t)m * n);
	double t[TIMED_REPS];
	int rc = -1;

	mm.output_scale = exp2f(roundf(log2f(21.0f * sqrtf((float)k) / 40.0f)));
	if (g_i32) {
		if (make_i32_operands(&mm, m, &A, &B, &Ap, &Bp))
			A = NULL;   /* reported as out of memory below */
	} else {
		A = malloc((size_t)m * k);
		B = malloc((size_t)n * k);
	}
	count = rk3588_plan_tiles(&mm, nt, tiles, MAX_TILES, &wbytes);
	printf("  K=%-5u N=%-5u M=%-3u (w=%u h=%u)  %3u tiles of %-3u %-6s ",
	       k, n, m, w, h, count, count ? tiles[0].n : 0, as_tasks ? "tasks" : "jobs");
	if (!count) {
		printf("no tiling fits\n");
		rc = 0;
		goto out;
	}
	if (!A || !B || !C || !R || !X) {
		printf("out of memory\n");
		goto out;
	}
	if (!g_i32) {
		for (size_t i = 0; i < (size_t)m * k; i++) A[i] = (uint8_t)(0x80 + rnd(-8, 7));
		for (size_t i = 0; i < (size_t)n * k; i++) B[i] = (uint8_t)(0x80 + rnd(-8, 7));
	}

	stride = (REG_WORDS * 8 + 63) & ~(size_t)63;    /* Mesa aligns each stream to 64 */
	if (charsiu_bo_alloc(dev, rk3588_input_bytes(&mm) + 4096, &in) ||
	    charsiu_bo_alloc(dev, wbytes + 4096, &wt) ||
	    charsiu_bo_alloc(dev, rk3588_bias_bytes(&mm) + 4096, &bs) ||
	    charsiu_bo_alloc(dev, rk3588_output_bytes(&mm) + 32768, &ob) ||
	    charsiu_bo_alloc(dev, stride * count, &reg)) {
		printf("a buffer would not allocate\n");
		goto out;
	}
	mm.input_addr = (uint32_t)in.dma_address;
	mm.weight_addr = (uint32_t)wt.dma_address;
	mm.bias_addr = (uint32_t)bs.dma_address;
	mm.output_addr = (uint32_t)ob.dma_address;

	charsiu_bo_prep(dev, &in, 1000000000);
	memset(in.map, 0, in.size);
	rk3588_pack_input(&mm, g_i32 ? Ap : A, in.map);
	charsiu_bo_fini(dev, &in);

	charsiu_bo_prep(dev, &wt, 1000000000);
	memset(wt.map, 0, wt.size);
	rk3588_pack_weights_tiled(&mm, tiles, count, g_i32 ? Bp : B, wt.map);
	charsiu_bo_fini(dev, &wt);

	charsiu_bo_prep(dev, &bs, 1000000000);
	if (g_i32)
		memset(bs.map, 0, bs.size);
	else
		rk3588_fill_bias(&mm, B, NULL, bs.map);
	charsiu_bo_fini(dev, &bs);

	charsiu_bo_prep(dev, &ob, 1000000000);
	memset(ob.map, 0x5a, ob.size);
	charsiu_bo_fini(dev, &ob);

	charsiu_bo_prep(dev, &reg, 1000000000);
	memset(reg.map, 0, reg.size);
	for (unsigned i = 0; i < count; i++) {
		struct rk3588_mm sub;
		size_t nreg;

		rk3588_tile_mm(&mm, &tiles[i], &sub);
		nreg = rk3588_emit_matmul(&sub, (uint64_t *)((uint8_t *)reg.map + i * stride),
					  REG_WORDS);
		if (!nreg) {
			charsiu_bo_fini(dev, &reg);
			printf("tile %u refused\n", i);
			goto out;
		}
		tasks[i].regcmd = (uint32_t)(reg.dma_address + i * stride);
		tasks[i].regcmd_count = (uint32_t)nreg;
	}
	charsiu_bo_fini(dev, &reg);

	{
		uint32_t ins[3] = { in.handle, wt.handle, bs.handle };
		uint32_t outs[1] = { ob.handle };
		unsigned njobs = as_tasks ? 1 : count;

		for (unsigned i = 0; i < njobs; i++) {
			jobs[i].tasks = as_tasks ? tasks : &tasks[i];
			jobs[i].task_count = as_tasks ? count : 1;
			jobs[i].in_handles = ins;
			jobs[i].in_count = 3;
			jobs[i].out_handles = outs;
			jobs[i].out_count = 1;
		}

		for (int rep = -1; rep < TIMED_REPS; rep++) {
			double t0 = now_us();

			if (charsiu_submit_jobs(dev, jobs, njobs)) {
				printf("the submit failed\n");
				goto out;
			}
			if (charsiu_bo_prep(dev, &ob, 2000000000)) {
				printf("timed out waiting for the output; no further submit\n"); g_dead = 1;
				goto out;
			}
			if (rep >= 0)
				t[rep] = now_us() - t0;
			if (rep == -1 && g_i32) {
				if (score_i32(&mm, ob.map, k, A, B) != 1) {
					charsiu_bo_fini(dev, &ob);
					rc = 0;
					goto out;
				}
				printf("      ");
			} else if (rep == -1) {
				size_t cells = (size_t)m * n;
				struct score s;

				rk3588_unpack_output(&mm, ob.map, C);
				reference(&mm, A, B, 0, R);
				s = compare(C, R, cells);
				printf("%7u exact %5u wrong  ", s.exact, s.wrong);
				if (!passes(s, cells)) {
					charsiu_bo_fini(dev, &ob);
					printf("FAIL\n");
					rc = 0;
					goto out;
				}
				reference(&mm, A, B, 1, X);
				if (compare(C, X, cells).wrong * 2 < cells) {
					charsiu_bo_fini(dev, &ob);
					printf("VOID (rotated reference does not fail)\n");
					rc = 0;
					goto out;
				}
			}
			charsiu_bo_fini(dev, &ob);
		}
	}
	qsort(t, TIMED_REPS, sizeof(t[0]), cmp_double);
	printf("PASS  median %7.0f us  [%5.0f .. %5.0f]  %5.2f GB/s of weights\n",
	       t[TIMED_REPS / 2], t[0], t[TIMED_REPS - 1],
	       (double)k * n / (t[TIMED_REPS / 2] * 1e3));
	rc = 1;
out:
	if (reg.handle) charsiu_bo_free(dev, &reg);
	if (ob.handle) charsiu_bo_free(dev, &ob);
	if (bs.handle) charsiu_bo_free(dev, &bs);
	if (wt.handle) charsiu_bo_free(dev, &wt);
	if (in.handle) charsiu_bo_free(dev, &in);
	free(A); free(B); free(C); free(R); free(X); free(Ap); free(Bp);
	return rc;
}

static uint16_t f2h(float f)
{
	__fp16 h = (__fp16)f;
	uint16_t u;

	memcpy(&u, &h, sizeof(u));
	return u;
}

static float h2f(uint16_t u)
{
	__fp16 h;

	memcpy(&h, &u, sizeof(h));
	return (float)h;
}

/* --i8f16: 1 pass, 0 fail; prints the verdict */
static int score_i8f16(const struct rk3588_mm *mm, const void *raw,
		       const uint8_t *A, const uint8_t *B)
{
	unsigned m = mm->w * mm->h;
	size_t cells = (size_t)m * mm->n;
	uint16_t *C = malloc(cells * 2);
	int32_t *R = malloc(cells * sizeof(*R));
	double sc = ldexp(1.0, -(int)mm->rk356x_out_shift), worst = 0;
	unsigned bad = 0, rbad = 0, nan = 0;
	int ok = 0;

	if (!C || !R) {
		printf("out of memory\n");
		goto out;
	}
	rk356x_unpack_output_f16(mm, raw, C);
	/* CHARSIU_GEMM_RAWDUMP=FILE: the raw output buffer, then the int32 reference */
	if (getenv("CHARSIU_GEMM_RAWDUMP")) {
		FILE *f = fopen(getenv("CHARSIU_GEMM_RAWDUMP"), "wb");

		reference_i32(m, mm->k, mm->n, A, B, 0, R);
		if (f) {
			fwrite(raw, 1, rk3588_output_bytes(mm) + 32768, f);
			fwrite(R, sizeof(*R), cells, f);
			fclose(f);
		}
	}
	for (int pass = 0; pass < 2; pass++) {
		reference_i32(m, mm->k, mm->n, A, B, (unsigned)pass, R);
		for (size_t i = 0; i < cells; i++) {
			double g = h2f(C[i]), want = R[i] * sc, e = fabs(g - want);
			int fail = !(e <= ldexp(fabs(want), -10) + 1.0);

			if (pass) {
				rbad += fail;
				continue;
			}
			if (g != g || isinf(g))
				nan++;
			bad += fail;
			if (fabs(want) >= 1 && e / fabs(want) > worst)
				worst = e / fabs(want);
		}
	}
	ok = !bad && rbad * 2 > cells;
	printf("%7zu cells %6u off %4u nan/inf  worst %.2e rel  rotated %u off  %s\n",
	       cells, bad, nan, worst, rbad, ok ? "PASS" : bad ? "FAIL" : "VOID");
	if (bad) {
		reference_i32(m, mm->k, mm->n, A, B, 0, R);
		printf("      got :");
		for (unsigned i = 0; i < 6 && i < cells; i++) printf(" %10.2f", h2f(C[i]));
		printf("\n      want:");
		for (unsigned i = 0; i < 6 && i < cells; i++) printf(" %10.2f", R[i] * sc);
		printf("\n");
	}
out:
	free(C); free(R);
	return ok;
}

/* CHARSIU_GEMM_REPS: the same job again, median submit-to-output time */
static void time_reps(struct charsiu_device *dev, const struct rk3588_mm *mm,
		      struct charsiu_bo *reg, unsigned nreg, uint32_t *ins, uint32_t *outs,
		      struct charsiu_bo *ob)
{
	unsigned n = (unsigned)atoi(getenv("CHARSIU_GEMM_REPS"));
	const char *e = getenv("CHARSIU_GEMM_SECONDS");
	double until = e ? now_us() + atof(e) * 1e6 : 0;
	double *t = malloc((n ? n : 1) * sizeof(*t)), wb = (double)rk3588_weight_bytes(mm);
	unsigned done = 0;

	if (!t || !n)
		goto out;
	for (; done < n && !g_dead && (!until || now_us() < until); done++) {
		double t0 = now_us();

		if (charsiu_submit(dev, reg, nreg, ins, 3, outs, 1))
			break;
		if (charsiu_bo_prep(dev, ob, 2000000000)) {
			printf("      timed out in the timing loop; no further submit\n");
			g_dead = 1;
			break;
		}
		charsiu_bo_fini(dev, ob);
		t[done] = now_us() - t0;
	}
	if (done) {
		qsort(t, done, sizeof(*t), cmp_double);
		printf("      %u reps: median %.1f us a job, %.0f weight bytes, %.2f GB/s of weights\n",
		       done, t[done / 2], wb, wb / t[done / 2] / 1e3);
	}
out:
	free(t);
}

/* one fp16 shape, M = h rows; 1 pass, 0 fail, -1 could not run */
static int run_f16(struct charsiu_device *dev, unsigned h, unsigned k, unsigned n,
		   const char *label)
{
	struct rk3588_mm mm = { .w = 1, .h = h, .k = k, .n = n, .f16 = 1,
				.rk356x = (unsigned)g_rk356x };
	struct charsiu_bo in = { 0 }, wt = { 0 }, ob = { 0 }, reg = { 0 }, bs = { 0 };
	/* RK356x: fp16 out, rounded to fp16, so the tolerance is fp16's */
	double tol = g_rk356x ? ldexp(1.0, -10) : ldexp(1.0, -18);
	uint16_t *A = malloc((size_t)h * k * 2), *B = malloc((size_t)n * k * 2);
	float *C = malloc((size_t)h * n * 4);
	unsigned bad = 0, rbad = 0, eq32 = 0, cells = h * n;
	double worst = 0.0;
	size_t nreg;
	int rc = -1;

	printf("  %-10s M=%-4u K=%-4u N=%-4u ", label, h, k, n);
	if (!A || !B || !C || !rk3588_f16_fits(&mm)) {
		printf("%s\n", rk3588_f16_fits(&mm) ? "out of memory" : "does not fit one task");
		goto out;
	}
	/* values like attention's, of order one */
	for (size_t i = 0; i < (size_t)h * k; i++)
		A[i] = f2h((float)rnd(-1000, 999) / 500.0f);
	for (size_t i = 0; i < (size_t)n * k; i++)
		B[i] = f2h((float)rnd(-1000, 999) / 500.0f);
	if (charsiu_bo_alloc(dev, rk3588_f16_input_bytes(&mm) + 4096, &in) ||
	    charsiu_bo_alloc(dev, rk3588_f16_weight_bytes(&mm) + 4096, &wt) ||
	    charsiu_bo_alloc(dev, rk3588_f16_output_bytes(&mm) + 32768, &ob) ||
	    charsiu_bo_alloc(dev, REG_WORDS * 8, &reg) ||
	    charsiu_bo_alloc(dev, 4096 + (size_t)n * 4, &bs)) {
		printf("a buffer would not allocate\n");
		goto out;
	}
	mm.input_addr = (uint32_t)in.dma_address;
	mm.weight_addr = (uint32_t)wt.dma_address;
	mm.output_addr = (uint32_t)ob.dma_address;
	mm.bias_addr = (uint32_t)bs.dma_address;   /* RK356x: a zero bias, read */
	charsiu_bo_prep(dev, &bs, 1000000000);
	memset(bs.map, 0, bs.size);
	charsiu_bo_fini(dev, &bs);
	charsiu_bo_prep(dev, &in, 1000000000);
	memset(in.map, 0, in.size);
	rk3588_pack_input_f16(&mm, A, in.map);
	charsiu_bo_fini(dev, &in);
	charsiu_bo_prep(dev, &wt, 1000000000);
	memset(wt.map, 0, wt.size);
	rk3588_pack_weights_f16(&mm, B, wt.map);
	charsiu_bo_fini(dev, &wt);
	/* a pattern, so "the NPU wrote nothing" cannot pass */
	charsiu_bo_prep(dev, &ob, 1000000000);
	memset(ob.map, 0x5a, ob.size);
	charsiu_bo_fini(dev, &ob);
	charsiu_bo_prep(dev, &reg, 1000000000);
	memset(reg.map, 0, reg.size);
	nreg = rk3588_emit_matmul(&mm, reg.map, REG_WORDS);
	charsiu_bo_fini(dev, &reg);
	if (!nreg) {
		printf("the emitter refused it\n");
		goto out;
	}
	{
		uint32_t ins[3] = { in.handle, wt.handle, bs.handle };
		uint32_t outs[1] = { ob.handle };

		if (charsiu_submit(dev, &reg, (unsigned)nreg, ins, 3, outs, 1)) {
			printf("the submit failed\n");
			goto out;
		}
	}
	if (charsiu_bo_prep(dev, &ob, 2000000000)) {
		printf("timed out waiting for the output; nothing more is submitted\n");
		g_f16_dead = 1;
		goto out;
	}
	if (g_rk356x) {
		uint16_t *H = malloc((size_t)h * n * 2);

		if (H) {
			rk356x_unpack_output_f16(&mm, ob.map, H);
			for (size_t i = 0; i < (size_t)h * n; i++)
				C[i] = h2f(H[i]);
		}
		free(H);
	} else {
		rk3588_unpack_output_i32(&mm, ob.map, (int32_t *)C);
	}
	charsiu_bo_fini(dev, &ob);
	for (unsigned y = 0; y < h; y++)
		for (unsigned o = 0; o < n; o++) {
			double want = 0.0, rwant = 0.0, mag = 0.0, rmag = 0.0, e;
			float f32 = 0.0f, got = C[(size_t)y * n + o];
			unsigned ro = (o + 1) % n;

			for (unsigned c = 0; c < k; c++) {
				double a = h2f(A[(size_t)y * k + c]);
				double b = h2f(B[(size_t)o * k + c]), rb = h2f(B[(size_t)ro * k + c]);

				want += a * b; mag += fabs(a * b);
				rwant += a * rb; rmag += fabs(a * rb);
				f32 += (float)a * (float)b;
			}
			e = fabs((double)got - want) / (mag > 0 ? mag : 1);
			if (!(e <= tol))
				bad++;
			if (e > worst || e != e)
				worst = e;
			if (!(fabs((double)got - rwant) <= tol * (rmag > 0 ? rmag : 1)))
				rbad++;
			eq32 += !memcmp(&got, &f32, sizeof(got));
		}
	rc = !bad && rbad * 2 > cells;
	printf("%5u of %5u off, worst %.2e of sum|ab|, %3u%% equal an fp32 sum, "
	       "rotated %u off  %s\n", bad, cells, worst, eq32 * 100 / cells, rbad,
	       rc ? "PASS" : !bad ? "VOID" : "FAIL");
out:
	if (reg.handle) charsiu_bo_free(dev, &reg);
	if (ob.handle) charsiu_bo_free(dev, &ob);
	if (wt.handle) charsiu_bo_free(dev, &wt);
	if (in.handle) charsiu_bo_free(dev, &in);
	if (bs.handle) charsiu_bo_free(dev, &bs);
	free(A); free(B); free(C);
	return rc;
}

static int f16_main(struct charsiu_device *dev)
{
	/* head dim 128 and 64, positions 32 to 512, prompt chunks 4 to 160 rows */
	static const unsigned ms[] = { 4, 16, 64, 160 };
	static const unsigned kn[][2] = {
		{ 128, 32 }, { 128, 160 }, { 128, 512 }, { 64, 160 },
		{ 32, 128 }, { 160, 128 }, { 512, 128 }, { 160, 64 },
	};
	int pass = 0, total = 0;

	printf(g_rk356x ? "RK356x emitter, fp16 in, fp16 out (the vendor's rk3566 fp16 convolution)\n\n"
			: "RK3588 emitter, fp16 in, fp32 out (rocket-userspace's gen_matmul_fp16)\n\n");
	printf("the control, M = 4, K = 128, N = 32:\n");
	if (run_f16(dev, 4, 128, 32, "control") != 1) {
		printf("\nTHE CONTROL DID NOT PASS; nothing below runs.\n");
		(void)g_f16_dead;
		return 2;
	}
	printf("\nattention's shapes:\n");
	for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]); i++)
		for (unsigned j = 0; j < sizeof(kn) / sizeof(kn[0]); j++) {
			struct rk3588_mm t = { .w = 1, .h = ms[i], .k = kn[j][0], .n = kn[j][1], .f16 = 1,
					       .rk356x = (unsigned)g_rk356x };

			if (!rk3588_f16_fits(&t))
				continue;
			if (g_f16_dead)
				break;
			pass += run_f16(dev, ms[i], kn[j][0], kn[j][1], j < 4 ? "scores" : "values") == 1;
			total++;
		}
	printf("\n%d of %d shapes pass\n", pass, total);
	return 0;
}

/*
 *   rk3588_gemm_test --tiled [K] [N] [tile N]
 *
 * Llama-3.2-1B's projection shapes by default, at M = 1 padded to h = 4 (the
 * shape decode needs, and the smallest height measured exact) and at M = 16.
 */
static int tiled_main(struct charsiu_device *dev, int argc, char **argv)
{
	static const unsigned shapes[][2] = {
		{ 2048, 2048 }, { 2048, 512 }, { 2048, 8192 }, { 8192, 2048 },
	};
	unsigned nt = argc > 4 ? (unsigned)atoi(argv[4]) : 0;
	int pass = 0, total = 0;

	printf("RK3588 emitter, N tiled, %s\n\n", g_i32 ? "int8 in, int32 out" : "int8 in and out");
	for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
		unsigned k = argc > 2 ? (unsigned)atoi(argv[2]) : shapes[s][0];
		unsigned n = argc > 3 ? (unsigned)atoi(argv[3]) : shapes[s][1];

		for (int as_tasks = 0; as_tasks < 2; as_tasks++) {
			pass += run_tiled(dev, 1, 4, k, n, nt, as_tasks) == 1; total++;
			if (g_i32)
				pass += run_tiled(dev, 1, 16, k, n, nt, as_tasks) == 1;
			else
				pass += run_tiled(dev, 4, 4, k, n, nt, as_tasks) == 1;
			total++;
		}
		if (argc > 2)
			break;
	}
	printf("\n%d of %d pass\n", pass, total);
	return 0;
}

int main(int argc, char **argv)
{
	unsigned k, n;
	static const unsigned ms[] = { 1, 2, 3, 4, 8, 16, 32 };
	struct charsiu_device *dev;
	int pass = 0, total = 0, j = 1;

	/* --i32 and --no-slack may come anywhere; the rest keep their places */
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--i32"))
			g_i32 = 1;
		else if (!strcmp(argv[i], "--f16"))
			g_f16 = 1;
		else if (!strcmp(argv[i], "--no-slack"))
			g_slack = 0;
		else if (!strcmp(argv[i], "--rk356x"))
			g_rk356x = 1;
		else if (!strcmp(argv[i], "--i8f16"))
			g_i8f16 = 1;
		else
			argv[j++] = argv[i];
	}
	argc = j;
	k = argc > 1 ? (unsigned)atoi(argv[1]) : 256;
	n = argc > 2 ? (unsigned)atoi(argv[2]) : 64;

	if (argc > 1 && !strcmp(argv[1], "--version")) {
		printf("%s\n", CHARSIU_BUILD);
		return 0;
	}
	/* the reverse of charsiu_open's guard: only an rk3588 gets this stream */
	dev = g_rk356x ? charsiu_open_rk356x(NULL) : charsiu_open_rk3588(NULL);
	if (!dev) {
		fprintf(stderr, "no %s NPU, or no accel node opened\n", g_rk356x ? "RK356x" : "RK3588");
		return 1;
	}
	if (g_f16 && argc > 3) {
		/* --f16 K N M: that one shape */
		int rc = run_f16(dev, (unsigned)atoi(argv[3]), k, n, "shape") == 1 ? 0 : 1;

		charsiu_close(dev);
		return rc;
	}
	if (g_f16) {
		int rc = f16_main(dev);

		charsiu_close(dev);
		return rc;
	}
	if (argc > 1 && !strcmp(argv[1], "--tiled")) {
		int rc = tiled_main(dev, argc, argv);

		charsiu_close(dev);
		return rc;
	}
	if (g_i8f16 && !g_rk356x) {
		fprintf(stderr, "--i8f16 is an RK356x arm: add --rk356x\n");
		charsiu_close(dev);
		return 2;
	}
	if (getenv("CHARSIU_I8F16_SHIFT"))
		g_i8f16_shift = (unsigned)atoi(getenv("CHARSIU_I8F16_SHIFT"));
	g_i8f16_wide = getenv("CHARSIU_I8F16_WIDE") && *getenv("CHARSIU_I8F16_WIDE") == '1';
	printf("RK3588 emitter, %s, K=%u N=%u\n\n",
	       g_i32 ? "int8 in, int32 out (rocket-userspace's program)" :
	       g_i8f16 ? "int8 in, fp16 out (rk356x_out_f16)" : "int8 in and out", k, n);
	if (g_i8f16)
		printf("OUT_CVT shift %u, operands %s\n\n", g_i8f16_shift,
		       g_i8f16_wide ? "over all of int8" : "in [-8, 7]");

	printf("the control, %s:\n", g_i32 || g_i8f16 ? "w = 1, h = 4" : "Mesa's square shape");
	if ((g_i32 || g_i8f16 ? run(dev, 1, 4, k, n, "control") : run(dev, 4, 4, k, n, "control")) != 1) {
		printf("\nTHE CONTROL DID NOT PASS. The emitter is wrong; nothing below "
		       "would mean anything, so nothing below runs.\n");
		charsiu_close(dev);
		return 2;
	}

	if (g_dead || getenv("CHARSIU_GEMM_ONLY_CONTROL")) {
		charsiu_close(dev);
		return g_dead ? 2 : 0;
	}
	printf("\nM on the height (w = 1):\n");
	for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]); i++, total++)
		pass += run(dev, 1, ms[i], k, n, "height") == 1;
	printf("\nM on the width (h = 1):\n");
	for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]); i++, total++)
		pass += run(dev, ms[i], 1, k, n, "width") == 1;
	printf("\nM on the width, h = 4:\n");
	for (unsigned i = 0; i < 4; i++, total++)
		pass += run(dev, ms[i], 4, k, n, "width, h=4") == 1;

	printf("\n%d of %d shapes pass\n", pass, total);
	charsiu_close(dev);
	return 0;
}
