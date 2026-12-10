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
 *           be the w atoms of one row, and surface = h lines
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
 * THE CBUF. The arithmetic does not depend on how the CNA stages its
 * operands, but whether a task completes does, so CNA_CBUF_CON0 is held to
 * the rules the board and rocket-userspace established, and a task outside
 * them is refused, not computed (on silicon it hangs to the watchdog or
 * garbles rows, and nothing here can say which bytes it would write):
 *   - the data and weight banks sum to at most 12;
 *   - the input, M * K bytes, fits its data banks with ONE BANK TO SPARE
 *     (the int8 feature DMA reads a bank past ceil(bytes / bank) and garbles
 *     the tail rows without it, rocket-userspace's ROCKET_I8_FDBANK_EXTRA
 *     sweep);
 *   - one kernel (CNA_WEIGHT_SIZE1, K bytes) fits one bank;
 *   - a weight cube larger than its banks is STREAMED: the input stays
 *     resident and the CNA cycles the kernel groups through the weight banks
 *     (rocket-userspace's default int8 plan, bit-exact on their RK3588 boards).
 *     It reads the same bytes in the same layout as a cube that fits, so the
 *     sum below is the same; what it needs is max(2, ceil(32 K / bank)) + 1
 *     weight banks (one fewer did not complete, and int8 at exactly that ran to
 *     the watchdog, tests/weight_stream_probe there), at most 4096 channels
 *     (the widest they measured), and no WEIGHT_REUSE;
 *   - DATA_REUSE and WEIGHT_REUSE read what an EARLIER task left in the CBUF,
 *     which this model does not keep, so either bit is refused.
 * What the model cannot see is the order the streamed CNA fetches in and its
 * timing; a streamed task in a layout rocket-userspace never ran (w > 1) is
 * held to the same rules and is the board's question.
 *
 * Only the int32 arm: anything else is refused with a reason, not
 * approximated.
 */
#include <stdlib.h>
#include <string.h>

#include "charsiu_npu3588.h"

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

#define CBUF_BANKS     12u
#define CBUF_BANK_SIZE 32768u
#define STREAM_NMAX    4096u

#define NEED(reg, var) \
	do { if (!reg_last(words, n, (reg), &(var))) { *why = "a register the program needs is not written"; return -1; } } while (0)

int rk3588_sim_task(const uint64_t *words, size_t n, rk3588_sim_resolve res,
		    void *ctx, const char **why)
{
	uint32_t size0 = 0, size1 = 0, wsize0 = 0, chan = 0, fmt = 0, bs = 0, bn = 0;
	uint32_t ew = 0, brdma = 0, cvt0 = 0;
	uint32_t cvt_off = 0, cvt_scale = 0, cvt_shift = 0, line = 0, dsurf = 0, dout0 = 0;
	uint32_t in_addr = 0, w_addr = 0, out_addr = 0, opn = 0, cbuf0 = 0, wsize1 = 0;
	unsigned dbank, wbank;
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
	NEED(0x1040, cbuf0);   NEED(0x1034, wsize1);
	NEED(0x1070, in_addr); NEED(0x1110, w_addr);  NEED(0x4020, out_addr);
	for (size_t i = 0; i < n; i++)
		if ((words[i] >> 48) == 0x81 && (words[i] & 0xffff) == 0x0008)
			opn = 1;
	if (!opn) {
		*why = "no PC_OPERATION_ENABLE: the task would never start";
		return -1;
	}

	/* the int32 arm and nothing else: the raw accumulator, nothing after it */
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
	px = (size_t)w * h;

	/* the CBUF: see the head of this file */
	dbank = cbuf0 & 0xf;
	wbank = (cbuf0 >> 4) & 0xf;
	if (cbuf0 & (3u << 12)) {
		*why = "DATA_REUSE or WEIGHT_REUSE reads an earlier task's CBUF, which is not modelled";
		return -1;
	}
	if (!dbank || !wbank || dbank + wbank > CBUF_BANKS) {
		*why = "CNA_CBUF_CON0 splits more banks than the CBUF has, or gives a side none";
		return -1;
	}
	if ((px * k + CBUF_BANK_SIZE - 1) / CBUF_BANK_SIZE + 1 > dbank) {
		*why = "the input does not fit its data banks with the bank the int8 DMA reads past it";
		return -1;
	}
	if (wsize1 != k || k > CBUF_BANK_SIZE) {
		*why = "CNA_WEIGHT_SIZE1 is not one K-byte kernel that fits a bank";
		return -1;
	}
	if ((size_t)wsize0 > (size_t)wbank * CBUF_BANK_SIZE) {
		unsigned atom = (k * 32 + CBUF_BANK_SIZE - 1) / CBUF_BANK_SIZE;

		if (atom < 2)
			atom = 2;
		if (wbank < atom + 1) {
			*why = "a streamed weight cube below its bank floor: on the board it does not complete";
			return -1;
		}
		if (nch > STREAM_NMAX) {
			*why = "a streamed task wider than any measured (4096 channels)";
			return -1;
		}
	}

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
