// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * A desk stand-in for one RK3588 core running the int32-out program: it reads
 * a task's register stream, takes every address and size FROM THE STREAM, and
 * computes the int32 accumulator out of the bytes at those addresses into the
 * place the DPU would write it.
 *
 * WHAT IT PROVES AND WHAT IT DOES NOT. It holds the host half of
 * src/npu3588.c to the register stream: the packers, the tile and slice
 * offsets, the M padding, the buffer each task names, the unpack and the
 * dequant. A wrong offset, a missing buffer handle, a tile that writes over
 * its neighbour or a stream from the wrong arm fails here. It says nothing
 * about the hardware: the layouts it reads are rocket-userspace's
 * (src/rocket_cube.h, MIT, restated in tests/rk3588_i32_host.c), which
 * job_rk3588.c is register-identical to, and whether the silicon agrees is
 * the board's question.
 *
 *   input   byte (c / 16) * surface + y * line + x * 16 + c % 16, int8, at
 *           CNA_FEATURE_DATA_ADDR; line = CNA_DMA_CON1 * 4 bytes, which must
 *           be the w atoms of one row, and surface = h lines, which
 *           CNA_DMA_CON2 must say: (CON2 + CON1) * 16 bytes, CON2 a 28-bit
 *           two's complement (Mesa's and rocket-userspace's line * (h - 4) / 4,
 *           negative below four rows; every arm, rk3588_surf_stride)
 *   weights tile_pos(K, 32, 32, o, c) at CNA_DCOMP_ADDR0, int8
 *   output  int32 at DPU_DST_BASE_ADDR + (o / 4) * surface + (y * w + x) * 16
 *           + o % 4, surface = DPU_DST_SURF_STRIDE atoms of 16 bytes
 *
 * WIDTH. Pixel (y, x) is row y * w + x of A, rocket-userspace's and Mesa's
 * NC1HWC2 cube: at any w * h = M the bytes are where w = 1, h = M puts them,
 * and only the register program differs. So the simulator holds a w > 1
 * program to its own CNA_DATA_SIZE0, CNA_DMA_CON1, CORE_DATAOUT_SIZE_0 and
 * DPU_DST_SURF_STRIDE agreeing with that cube; whether the CNA reads a wide
 * cube that way at every M is the board's question (rk3588_gemm_bench).
 *
 * The int32 arm, and the fp16 arm (rk3588_mm.f16, fp16 in, fp32 out): the
 * input cube C2 = 8 halves, ((c / 8) * h + y) * 8 + c % 8; the weights
 * (N/16, K/32, 16, 32); the output the same C2 = 4 cube of fp32 the int32
 * arm writes. The fp16 sum is taken in fp32 in ascending K, which is a
 * reference for where the bytes go, not a model of the MAC's rounding: the
 * board compares against fp32 with a tolerance. Anything else is refused
 * with a reason, not approximated.
 */
#include <stdlib.h>
#include <string.h>

#include "charsiu_npu3588.h"
#include "charsiu_rk3588.h"

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
#endif

/* the value of the LAST write to reg, which is the one in force at op_en */
static int reg_last(const uint64_t *w, size_t n, unsigned reg, uint32_t *v)
{
	int found = 0;

	for (size_t i = 0; i < n; i++)
		if ((w[i] & 0xffff) == reg && (w[i] >> 48)) {
			*v = (uint32_t)(w[i] >> 16);
			found = 1;
		}
	return found;
}

static int32_t dot8(const int8_t *a, const int8_t *b, unsigned n)
{
	int32_t s = 0;
	unsigned i = 0;
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	int32x4_t acc = vdupq_n_s32(0);

	for (; i + 16 <= n; i += 16) {
		int8x16_t x = vld1q_s8(a + i), y = vld1q_s8(b + i);

		acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(x), vget_low_s8(y)));
		acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(x), vget_high_s8(y)));
	}
	s = vaddvq_s32(acc);
#endif
	for (; i < n; i++)
		s += (int32_t)a[i] * (int32_t)b[i];
	return s;
}

/*
 * THE CBUF SPLIT, held to the rules the backend relies on, so a program that
 * computes on the desk but would not run on the chip fails here too.
 * CNA_CBUF_CON0 is DATA_BANK [3:0], WEIGHT_BANK [7:4], DATA_REUSE bit 12,
 * WEIGHT_REUSE bit 13 (registers.xml); there are 12 banks of 32 KiB.
 *   - the two splits are all twelve banks (whether a reuse bit may be set
 *     is rk3588_sim_reuse's question, which sees the task before);
 *   - the input's banks hold its w * h * K bytes plus one bank of slack
 *     (rocket-userspace's int8 resonance fix, which every int32 task takes);
 *   - the weights either fit their banks whole, Mesa's count with its extra
 *     bank, or stream: at most RK3588_STREAM_NMAX kernels of at most one
 *     bank each, through weight banks of at least one 32-kernel atom (two at
 *     the least) plus one (rocket-userspace's mm_cbuf for int8).
 * These are the rules, not the silicon: whether the chip honours them is the
 * board's question (rk3588_gemm_bench --stream).
 */
static int cbuf_refuses(uint32_t con0, uint32_t wsize1, unsigned w, unsigned h,
			unsigned k, unsigned nch, const char **why)
{
	const size_t bank = 32768;
	unsigned db = con0 & 0xf, wb = (con0 >> 4) & 0xf;
	size_t in_banks = ((size_t)w * h * k + bank - 1) / bank;
	size_t whole = ((size_t)k * nch + bank - 1) / bank + 1;
	size_t atom = ((size_t)k * 32 + bank - 1) / bank;

	if (atom < 2)
		atom = 2;
	if (db + wb != 12) {
		*why = "CNA_CBUF_CON0 is not a 12-bank split";
		return -1;
	}
	if (wsize1 != k) {
		*why = "CNA_WEIGHT_SIZE1 is not the kernel's K bytes";
		return -1;
	}
	if (db < in_banks + 1) {
		*why = "the input and its slack bank do not fit the data banks";
		return -1;
	}
	if (whole <= wb)
		return 0;
	if (nch > RK3588_STREAM_NMAX || k > bank || wb < atom + 1) {
		*why = "the weights neither fit the weight banks nor stream through them";
		return -1;
	}
	return 0;
}

#define NEED(reg, var) \
	do { if (!reg_last(words, n, (reg), &(var))) { *why = "a register the program needs is not written"; return -1; } } while (0)

static float half_to_float(uint16_t h)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	__fp16 f;

	memcpy(&f, &h, sizeof(f));
	return (float)f;
#else
	uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
	float f;

	if (e == 0) {
		if (!m) {
			u = s;
		} else {
			e = 127 - 15 + 1;
			while (!(m & 0x400)) {
				m <<= 1;
				e--;
			}
			u = s | (e << 23) | ((m & 0x3ff) << 13);
		}
	} else if (e == 31) {
		u = s | 0x7f800000u | (m << 13);
	} else {
		u = s | ((e + 127 - 15) << 23) | (m << 13);
	}
	memcpy(&f, &u, sizeof(f));
	return f;
#endif
}

#define F16_FMT ((5u << 29) | (2u << 26) | 2u)

/* the fp16 arm: the same register reads, fp16 widths and gen_matmul_fp16's rules */
static int sim_task_f16(const uint64_t *words, size_t n, rk3588_sim_resolve res,
			void *ctx, const char **why)
{
	uint32_t size0 = 0, size1 = 0, wsize0 = 0, wsize1 = 0, chan = 0, con0 = 0;
	uint32_t con1 = 0, misc = 0, bs = 0, bn = 0, ew = 0, brdma = 0, cvt_scale = 0;
	uint32_t line = 0, dsurf = 0, dout0 = 0, in_addr = 0, w_addr = 0, out_addr = 0;
	const size_t bank = 32768;
	unsigned w, h, k, nch, db, wb;
	size_t out_surf, in_len, w_len, out_len;
	const uint16_t *in, *wt;
	uint8_t *out;
	float *X, *row;

	NEED(0x1020, size0);   NEED(0x1024, size1);   NEED(0x1030, wsize0);
	NEED(0x1034, wsize1);  NEED(0x403c, chan);    NEED(0x1040, con0);
	NEED(0x100c, con1);    NEED(0x3010, misc);    NEED(0x4040, bs);
	NEED(0x4060, bn);      NEED(0x4070, ew);      NEED(0x501c, brdma);
	NEED(0x4084, cvt_scale); NEED(0x107c, line);  NEED(0x4024, dsurf);
	NEED(0x3014, dout0);
	NEED(0x1070, in_addr); NEED(0x1110, w_addr);  NEED(0x4020, out_addr);
	if (con1 != ((2u << 7) | (2u << 4)) || misc != ((2u << 8) | 1)) {
		*why = "an fp32-out program whose CNA or CORE precision is not fp16";
		return -1;
	}
	if (!(bs & 1) || !(bn & 1) || !(ew & 1) || brdma || cvt_scale != 1) {
		*why = "not the plain fp16 program (a DPU stage, the bias read or a convert is live)";
		return -1;
	}
	w = size0 >> 16;
	h = size0 & 0xffff;
	k = (size1 >> 16) + 1;
	nch = (chan >> 16) + 1;
	if (w != 1 || !h || h % 4 || (size1 & 0xffff) != k || k % 32 || nch % 16 ||
	    (chan & 0xffff) + 1 != nch) {
		*why = "not w = 1, M % 4, K % 32, N % 16";
		return -1;
	}
	if (dout0 != ((h - 1) << 16) || line != 4 || (size_t)(dsurf >> 4) != h) {
		*why = "a size or stride is not the packed 1 x M cube";
		return -1;
	}
	if (wsize0 != k * 2 * nch || wsize1 != k * 2) {
		*why = "CNA_WEIGHT_SIZE0/1 are not the fp16 weight bytes";
		return -1;
	}
	db = con0 & 0xf;
	wb = (con0 >> 4) & 0xf;
	if (db + wb != 12 || (con0 & (3u << 12)) ||
	    db < ((size_t)h * k * 2 + bank - 1) / bank ||
	    wb < ((size_t)nch * k * 2 + bank - 1) / bank) {
		*why = "the input and the weights are not both resident in their banks";
		return -1;
	}
	out_surf = (size_t)h * 16;
	in_len = (size_t)h * k * 2;
	w_len = (size_t)nch * k * 2;
	out_len = (size_t)(nch / 4 - 1) * out_surf + (size_t)h * 16;
	in = res(ctx, in_addr, in_len, 0);
	wt = res(ctx, w_addr, w_len, 0);
	out = res(ctx, out_addr, out_len, 1);
	if (!in || !wt || !out) {
		*why = !in ? "the input range is outside every input buffer of the job"
		     : !wt ? "the weight range is outside every input buffer of the job"
		     : "the output range is outside every output buffer of the job";
		return -1;
	}
	X = malloc((size_t)h * k * sizeof(*X));
	row = malloc((size_t)k * sizeof(*row));
	if (!X || !row) {
		free(X); free(row);
		*why = "out of memory";
		return -1;
	}
	for (unsigned y = 0; y < h; y++)
		for (unsigned c = 0; c < k; c++)
			X[(size_t)y * k + c] = half_to_float(in[((size_t)(c / 8) * h + y) * 8 + c % 8]);
	for (unsigned o = 0; o < nch; o++) {
		for (unsigned c = 0; c < k; c++)
			row[c] = half_to_float(wt[(size_t)(o / 16) * 16 * k + (size_t)(c / 32) * 512 +
						  (o % 16) * 32 + c % 32]);
		for (unsigned y = 0; y < h; y++) {
			float acc = 0.0f;

			for (unsigned c = 0; c < k; c++)
				acc += X[(size_t)y * k + c] * row[c];
			memcpy(out + (o / 4) * out_surf + (size_t)y * 16 + (o % 4) * 4,
			       &acc, sizeof(acc));
		}
	}
	free(X);
	free(row);
	return 0;
}

/*
 * THE w4 ARM (struct rk3588_mm.w4): int4 x int4, the accumulator out as int16
 * or int32. The layouts read here are the ones that struct names, restated:
 *   input   atom ((c / 32) * h + y) * w + x of 16 bytes, value c % 32 in
 *           byte (c % 32) / 2, the even one in the high nibble
 *   weights atom ((o / 64) * (K / 32) + c / 32) * 64 + o % 64, the same
 *   output  C2 = 8 int16 (or 4 int32) at DPU_DST_BASE_ADDR + (o / C2) *
 *           surface + p * 16
 * They are unconfirmed on silicon, so this proves the host half agrees with
 * itself and nothing about the chip. AN int16 SUM THAT DOES NOT FIT IS
 * REFUSED, not wrapped or saturated: what the chip does then is the board's
 * question (rk3588_w4_probe --out 32 asks it).
 */
static int nib(const uint8_t *atom, unsigned j)
{
	int v = (j & 1) ? atom[j / 2] & 0xf : atom[j / 2] >> 4;

	return v >= 8 ? v - 16 : v;
}

static int sim_task_w4(const uint64_t *words, size_t n, rk3588_sim_resolve res,
		       void *ctx, uint32_t fmt, const char **why)
{
	uint32_t size0 = 0, size1 = 0, wsize0 = 0, wsize1 = 0, chan = 0, con0 = 0;
	uint32_t con1 = 0, misc = 0, bs = 0, bn = 0, ew = 0, brdma = 0, cvt_scale = 0;
	uint32_t line = 0, dsurf = 0, dout0 = 0, in_addr = 0, w_addr = 0, out_addr = 0;
	uint32_t entries = 0;
	const size_t bank = 32768;
	unsigned w, h, k, nch, db, wb, c2, out32 = (fmt >> 29) == 4;
	size_t px, in_len, w_len, out_surf, out_len, atom;
	const uint8_t *in, *wt;
	uint8_t *out;
	int8_t *X, *row;

	NEED(0x1020, size0);   NEED(0x1024, size1);   NEED(0x1030, wsize0);
	NEED(0x1034, wsize1);  NEED(0x403c, chan);    NEED(0x1040, con0);
	NEED(0x100c, con1);    NEED(0x3010, misc);    NEED(0x4040, bs);
	NEED(0x4060, bn);      NEED(0x4070, ew);      NEED(0x501c, brdma);
	NEED(0x4084, cvt_scale); NEED(0x107c, line);  NEED(0x4024, dsurf);
	NEED(0x3014, dout0);   NEED(0x1044, entries);
	NEED(0x1070, in_addr); NEED(0x1110, w_addr);  NEED(0x4020, out_addr);
	if ((fmt >> 29) != 1 && !out32) {
		*why = "an int4 program whose output is neither int16 nor int32";
		return -1;
	}
	if ((con1 & 0x3f0) != ((6u << 7) | (6u << 4)) || ((misc >> 8) & 7) != 6) {
		*why = "an int4 DPU format with a CNA or CORE precision that is not int4";
		return -1;
	}
	if (!(bs & 1) || !(bn & 1) || !(ew & 1) || brdma || cvt_scale != 1) {
		*why = "not the plain int4 program (a DPU stage, the bias read or a convert is live)";
		return -1;
	}
	w = size0 >> 16;
	h = size0 & 0xffff;
	k = (size1 >> 16) + 1;
	nch = (chan >> 16) + 1;
	if (!w || !h || (size1 & 0xffff) != k || k % 128 || nch % 64 ||
	    (chan & 0xffff) + 1 != nch) {
		*why = "not K % 128, N % 64 for the int4 program";
		return -1;
	}
	if (dout0 != (((h - 1) << 16) | (w - 1)) || (size_t)line * 4 != (size_t)w * 16 ||
	    entries != w * k / 128) {
		*why = "a size, stride or CBUF line count is not the packed int4 cube";
		return -1;
	}
	if (wsize0 != k / 2 * nch || wsize1 != k / 2) {
		*why = "CNA_WEIGHT_SIZE0/1 are not the int4 weight bytes";
		return -1;
	}
	px = (size_t)w * h;
	db = con0 & 0xf;
	wb = (con0 >> 4) & 0xf;
	atom = ((size_t)k * 32 + bank - 1) / bank;
	if (atom < 2)
		atom = 2;
	if (db + wb != 12 || db < (px * k / 2 + bank - 1) / bank + 1 ||
	    (((size_t)nch * k / 2 + bank - 1) / bank + 1 > wb &&
	     (nch > RK3588_STREAM_NMAX || wb < atom + 1))) {
		*why = "the int4 input and its slack, or its weights, do not fit their banks";
		return -1;
	}
	c2 = out32 ? 4 : 8;
	out_surf = (size_t)(dsurf >> 4) * 16;
	if (out_surf < px * 16) {
		*why = "the output surface stride is smaller than one surface";
		return -1;
	}
	in_len = px * k / 2;
	w_len = (size_t)nch * k / 2;
	out_len = (size_t)(nch / c2 - 1) * out_surf + px * 16;
	in = res(ctx, in_addr, in_len, 0);
	wt = res(ctx, w_addr, w_len, 0);
	out = res(ctx, out_addr, out_len, 1);
	if (!in || !wt || !out) {
		*why = !in ? "the input range is outside every input buffer of the job"
		     : !wt ? "the weight range is outside every input buffer of the job"
		     : "the output range is outside every output buffer of the job";
		return -1;
	}
	X = malloc(px * k);
	row = malloc(k);
	if (!X || !row) {
		free(X); free(row);
		*why = "out of memory";
		return -1;
	}
	for (size_t p = 0; p < px; p++)
		for (unsigned c = 0; c < k; c++)
			X[p * k + c] = (int8_t)nib(in + ((c / 32) * px + p) * 16, c % 32);
	for (unsigned o = 0; o < nch; o++) {
		for (unsigned c = 0; c < k; c++)
			row[c] = (int8_t)nib(wt + (((size_t)(o / 64) * (k / 32) + c / 32) * 64 +
						   o % 64) * 16, c % 32);
		for (size_t p = 0; p < px; p++) {
			int32_t acc = dot8(X + p * k, row, k);
			uint8_t *dst = out + (o / c2) * out_surf + p * 16 + (o % c2) * (16 / c2);

			if (out32) {
				memcpy(dst, &acc, 4);
			} else {
				int16_t v = (int16_t)acc;

				if (acc < -32768 || acc > 32767) {
					free(X); free(row);
					*why = "an int16 partial sum overflows (the chip's behaviour is unknown)";
					return -1;
				}
				memcpy(dst, &v, 2);
			}
		}
	}
	free(X);
	free(row);
	return 0;
}

/*
 * What the CBUF holds between the tasks of one job, for the two reuse bits
 * of CNA_CBUF_CON0. A task with DATA_REUSE (bit 12) does not fetch its input:
 * legal only when the previous task on this core, in this job, read the same
 * input (CNA_FEATURE_DATA_ADDR, CNA_DATA_SIZE0 and 1) into the same number of
 * data banks. One with WEIGHT_REUSE (bit 13) does not fetch its weights:
 * legal only when the previous task read the same weights (CNA_DCOMP_ADDR0,
 * CNA_WEIGHT_SIZE0, 1 and 2) into the same weight banks, and held them whole;
 * a streamed cube leaves only its tail behind. The first task of a job
 * reuses nothing. 0, or -1 with the reason in *why.
 */
int rk3588_sim_reuse(const uint64_t *words, size_t n, struct rk3588_sim_cbuf *st,
		     const char **why)
{
	uint32_t in[4], wt[5], con0 = 0;
	int whole;

	if (!reg_last(words, n, 0x1070, &in[0]) || !reg_last(words, n, 0x1020, &in[1]) ||
	    !reg_last(words, n, 0x1024, &in[2]) || !reg_last(words, n, 0x1040, &con0) ||
	    !reg_last(words, n, 0x1110, &wt[0]) || !reg_last(words, n, 0x1030, &wt[1]) ||
	    !reg_last(words, n, 0x1034, &wt[2]) || !reg_last(words, n, 0x1038, &wt[3]))
		return 0;       /* not a matmul this check knows; rk3588_sim_task says why */
	in[3] = con0 & 0xf;
	wt[4] = (con0 >> 4) & 0xf;
	if ((con0 & (1u << 12)) && (!st->have || memcmp(st->in, in, sizeof(in)))) {
		*why = "DATA_REUSE on an input the previous task did not leave";
		return -1;
	}
	if ((con0 & (1u << 13)) &&
	    (!st->have || !st->wt_whole || memcmp(st->wt, wt, sizeof(wt)))) {
		*why = "WEIGHT_REUSE on weights the previous task did not leave whole";
		return -1;
	}
	/* Mesa's count: the weight bytes in banks, and one more */
	whole = (wt[1] + 32767) / 32768 + 1 <= wt[4];
	memcpy(st->in, in, sizeof(in));
	memcpy(st->wt, wt, sizeof(wt));
	st->wt_whole = whole;
	st->have = 1;
	return 0;
}

int rk3588_sim_task(const uint64_t *words, size_t n, rk3588_sim_resolve res,
		    void *ctx, const char **why)
{
	uint32_t size0 = 0, size1 = 0, wsize0 = 0, chan = 0, fmt = 0, bs = 0, bn = 0;
	uint32_t ew = 0, brdma = 0, cvt0 = 0;
	uint32_t cvt_off = 0, cvt_scale = 0, cvt_shift = 0, line = 0, dsurf = 0, dout0 = 0;
	uint32_t in_addr = 0, w_addr = 0, out_addr = 0, opn = 0, con0 = 0, wsize1 = 0;
	unsigned w, h, k, ic, nch, oc;
	size_t in_surf, in_len, w_len, out_surf, out_len, px;
	const int8_t *in, *wt;
	uint8_t *out;
	int8_t *X = NULL, *row = NULL;
	static const char *none = "";

	if (!why)
		why = &none;
	NEED(0x1020, size0);   NEED(0x1024, size1);   NEED(0x1030, wsize0);
	NEED(0x403c, chan);    NEED(0x4010, fmt);     NEED(0x4040, bs);
	NEED(0x4060, bn);      NEED(0x4070, ew);      NEED(0x501c, brdma);
	NEED(0x104c, cvt0);    NEED(0x4080, cvt_off); NEED(0x4084, cvt_scale);
	NEED(0x4088, cvt_shift); NEED(0x107c, line);  NEED(0x4024, dsurf);
	NEED(0x3014, dout0);
	NEED(0x1070, in_addr); NEED(0x1110, w_addr);  NEED(0x4020, out_addr);
	NEED(0x1040, con0);    NEED(0x1034, wsize1);
	for (size_t i = 0; i < n; i++)
		if ((words[i] >> 48) == 0x81 && (words[i] & 0xffff) == 0x0008)
			opn = 1;
	if (!opn) {
		*why = "no PC_OPERATION_ENABLE: the task would never start";
		return -1;
	}

	/*
	 * The input surface stride, every arm. A 0 below four rows (an earlier
	 * port's reading of Mesa) puts every 16-channel surface after the first
	 * line * (4 - h) atoms too far: wrong on the board at every h < 4, and
	 * past the end of the input at w = 16, h = 1, where the core hung.
	 */
	{
		uint32_t con2 = 0;
		int64_t step;

		NEED(0x1080, con2);
		step = (int64_t)((int32_t)(con2 << 4) >> 4) + line;
		if (step != (int64_t)(size0 >> 16) * (size0 & 0xffff)) {
			*why = "CNA_DMA_CON2 does not step one w x h surface of the input";
			return -1;
		}
	}

	if (fmt == F16_FMT)
		return sim_task_f16(words, n, res, ctx, why);
	if (((fmt >> 26) & 7) == 6 || (fmt & 7) == 6)
		return sim_task_w4(words, n, res, ctx, fmt, why);
	/* the int32 arm: the raw accumulator, nothing after it */
	if (fmt != 4u << 29 || !(bs & 1) || !(bn & 1) || !(ew & 1) || brdma ||
	    !(cvt0 & 1) || cvt_off || cvt_scale != 1 || cvt_shift) {
		*why = "not the int32-out program (a DPU stage, the bias read or a convert is live)";
		return -1;
	}
	w = size0 >> 16;
	h = size0 & 0xffff;
	k = (size1 >> 16) + 1;
	ic = size1 & 0xffff;
	nch = (chan >> 16) + 1;
	oc = (chan & 0xffff) + 1;
	if (!w || !h) {
		*why = "an input of no width or no height";
		return -1;
	}
	if (k != ic || k % 32 || nch % 32 || oc != nch) {
		*why = "K or N is not a multiple of 32";
		return -1;
	}
	if (dout0 != (((h - 1) << 16) | (w - 1))) {
		*why = "CORE_DATAOUT_SIZE_0 disagrees with the input width and height";
		return -1;
	}
	if ((size_t)wsize0 != (size_t)k * nch) {
		*why = "CNA_WEIGHT_SIZE0 is not K * N";
		return -1;
	}
	if (cbuf_refuses(con0, wsize1, w, h, k, nch, why))
		return -1;
	px = (size_t)w * h;
	in_surf = (size_t)line * 4 * h;
	out_surf = (size_t)(dsurf >> 4) * 16;
	if ((size_t)line * 4 != (size_t)w * 16 || out_surf < px * 16) {
		*why = "a stride is not the packed w x h cube";
		return -1;
	}
	in_len = (size_t)(k / 16 - 1) * in_surf + px * 16;
	w_len = (size_t)k * nch;
	out_len = (size_t)(nch / 4 - 1) * out_surf + px * 16;
	in = res(ctx, in_addr, in_len, 0);
	wt = res(ctx, w_addr, w_len, 0);
	out = res(ctx, out_addr, out_len, 1);
	if (!in || !wt || !out) {
		*why = !in ? "the input range is outside every input buffer of the job"
		     : !wt ? "the weight range is outside every input buffer of the job"
		     : "the output range is outside every output buffer of the job";
		return -1;
	}

	X = malloc(px * k);
	row = malloc(k);
	if (!X || !row) {
		free(X); free(row);
		*why = "out of memory";
		return -1;
	}
	/* pixel p = y * w + x, which is row p of A */
	for (unsigned y = 0; y < h; y++)
		for (unsigned x = 0; x < w; x++)
			for (unsigned c = 0; c < k; c++)
				X[((size_t)y * w + x) * k + c] =
					in[(c / 16) * in_surf + (size_t)y * line * 4 +
					   (size_t)x * 16 + c % 16];
	for (unsigned o = 0; o < nch; o++) {
		for (unsigned c = 0; c < k; c++)
			row[c] = wt[((size_t)(o / 32) * k + (c / 32) * 32) * 32 +
				    (o % 32) * 32 + c % 32];
		for (size_t p = 0; p < px; p++) {
			int32_t acc = dot8(X + p * k, row, k);

			memcpy(out + (o / 4) * out_surf + p * 16 + (o % 4) * 4,
			       &acc, sizeof(acc));
		}
	}
	free(X);
	free(row);
	return 0;
}
