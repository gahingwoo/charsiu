// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 matmul, as Mesa's rocket driver would program a 1x1 convolution.
 *
 * Ported from Mesa src/gallium/drivers/rocket (rkt_regcmd.c fill_first_regcmd,
 * rkt_task.c fill_task and rkt_split_tasks, rkt_coefs.c, rkt_ml.c), Copyright
 * (c) 2024 Tomeu Vizoso, MIT, read at mesa 0e9e108. MIT combines into
 * GPL-2.0-or-later. Field positions are from that tree's registers.xml.
 *
 * WHAT IS DELIBERATELY THE SAME AS MESA, EVEN WHERE IT LOOKS ODD:
 *   - the extra weight bank ("the calc above might be wrong on this HW")
 *   - FEATURE_GRAINS = 50 + stride + 1 ("seems to pass the most tests")
 *   - the surface stride formula, line_stride * (h / 4 - 1), which goes
 *     negative below h = 4. Mesa keeps it in an int (struct split_task,
 *     input_surface_stride) and CNA_DMA_CON2_SURF_STRIDE masks it to the
 *     field's 28 bits, so below four rows the CNA is given a negative stride
 *     in two's complement: line_stride * (h - 4) / 4, the value
 *     rocket-userspace writes too. An earlier port wrote 0 there, which
 *     moves every 16-channel surface after the first by line_stride * (4 - h)
 *     atoms, and the TaishanPi 4M's first run computed every h < 4 shape
 *     wrong (w = 16, h = 1 read past its input and hung the core).
 * Changing any of them is a board question, not an edit.
 *
 * ONE TASK ONLY. rkt_split_tasks slices the input height when the input does
 * not fit the CBUF beside the weights. That path is not ported, and
 * rk3588_emit_matmul refuses a shape that would need it.
 *
 * THE int32 ARM (mm->out_i32) is a second program, and it is not Mesa's. It is
 * rocket-userspace's gen_gemm_int8 with emit_conv_task (src/npu_regcmd.c,
 * Copyright (C) 2026 The rocket-userspace authors, MIT; read at 3f20be2,
 * 2026-11-25), which reports it bit-exact on RK3588 boards: int8 in, the raw
 * int32 accumulator out, nothing after the MAC but a write. Where it differs
 * from the Mesa control below, the i32 side takes rocket-userspace's value and
 * says so at the register; tools/rk3588_rku_diff.sh holds the two programs
 * equal, write for write. The register prelude Mesa writes before the
 * S_POINTERs (the CBUF, DCOMP and CONV_CON1 writes it repeats later) is left
 * out of the i32 program, as rocket-userspace leaves it out.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_rk3588.h"

#define DIV_ROUND_UP(n, d)  (((n) + (d) - 1) / (d))
#define ALIGN_UP(n, a)      (DIV_ROUND_UP((n), (a)) * (a))
#define MAX(a, b)           ((a) > (b) ? (a) : (b))
#define MIN(a, b)           ((a) < (b) ? (a) : (b))

/* target ids: the block's enum value in registers.xml, plus one */
#define T_PC    0x0101u
#define T_CNA   0x0201u
#define T_CORE  0x0801u
#define T_DPU   0x1001u
#define T_RDMA  0x2001u

static unsigned in_channels(const struct rk3588_mm *mm)
{
	return ALIGN_UP(MAX(mm->k, RK3588_FEATURE_ATOM), RK3588_FEATURE_ATOM);
}

static unsigned out_channels(const struct rk3588_mm *mm)
{
	/* RK356x pads to 16: with 32 its DPU waits for kernels that never come */
	if (mm->rk356x)
		return ALIGN_UP(MAX(mm->n, 16u), 16u);
	return ALIGN_UP(MAX(mm->n, 32u), 32u);
}

static unsigned cbuf_banks(const struct rk3588_mm *mm)
{
	return mm->rk356x ? RK356X_CBUF_BANKS : RK3588_CBUF_BANKS;
}

/*
 * Pixels from one surface to the next. The RK356x DPU counts its surface
 * stride in units of two pixels and the vendor compiler pads every surface
 * to a multiple of 4 (a 7x7 map is 52 pixels a surface, written and read).
 */
static unsigned surf_px(const struct rk3588_mm *mm)
{
	unsigned px = mm->w * mm->h;

	return mm->rk356x ? ALIGN_UP(px, 4) : px;
}

size_t rk3588_input_bytes(const struct rk3588_mm *mm)
{
	if (mm->w4)
		return (size_t)mm->w * mm->h * mm->k / 2;
	if (mm->rk356x)
		return (size_t)surf_px(mm) * in_channels(mm);
	/* calc_raw_input_size: Mesa allocates twice the channel groups */
	return (size_t)mm->w * mm->h *
	       DIV_ROUND_UP(mm->k, RK3588_FEATURE_ATOM) * 2 * RK3588_FEATURE_ATOM;
}

size_t rk3588_output_bytes(const struct rk3588_mm *mm)
{
	if (mm->rk356x)
		return (size_t)surf_px(mm) * out_channels(mm) *
		       (mm->out_i32 ? 4 : mm->rk356x_out_f16 ? 2 : 1);
	if (mm->w4)
		return (size_t)mm->w * mm->h * ALIGN_UP(mm->n, RK3588_W4_NALIGN) *
		       (mm->w4_out32 ? 4 : 2);
	/* the C2 = 4 int32 cube: n channels, four to a 16 byte atom */
	if (mm->out_i32)
		return (size_t)mm->w * mm->h * ALIGN_UP(mm->n, 32) * sizeof(int32_t);
	return (size_t)mm->w * mm->h *
	       DIV_ROUND_UP(mm->n, RK3588_FEATURE_ATOM) * 2 * RK3588_FEATURE_ATOM;
}

size_t rk3588_weight_bytes(const struct rk3588_mm *mm)
{
	if (mm->w4)
		return (size_t)ALIGN_UP(mm->n, RK3588_W4_NALIGN) * mm->k / 2;
	return (size_t)ALIGN_UP(mm->n, 2) *
	       ALIGN_UP(in_channels(mm), RK3588_WEIGHT_ATOM) * 2;
}

size_t rk3588_bias_bytes(const struct rk3588_mm *mm)
{
	/* the DPU reads out_channels() of them, not n */
	return (size_t)out_channels(mm) * sizeof(int32_t);
}

/*
 * RK356x: NC1HWC2 with C2 = 8 and surfaces of surf_px() pixels, the layout
 * single-operator models with identity, permutation and single-tap weights
 * showed on a TaishanPi 1M (a C2 = 16 model predicted none of the outputs a
 * C2 = 8 one predicted exactly).
 */
static void rk356x_pack_input(const struct rk3588_mm *mm, const uint8_t *A, uint8_t *out)
{
	unsigned surfaces = in_channels(mm) / RK356X_FEATURE_C2;
	unsigned m = mm->w * mm->h, spx = surf_px(mm);
	uint8_t pad = (uint8_t)(mm->input_zp - 0x80);

	for (unsigned u = 0; u < surfaces; u++) {
		uint8_t *d = out + (size_t)u * spx * RK356X_FEATURE_C2;

		for (unsigned r = 0; r < m; r++)
			for (unsigned c = 0; c < RK356X_FEATURE_C2; c++) {
				unsigned ch = u * RK356X_FEATURE_C2 + c;

				*d++ = ch < mm->k ? (uint8_t)(A[(size_t)r * mm->k + ch] - 0x80) : pad;
			}
		memset(d, pad, (size_t)(spx - m) * RK356X_FEATURE_C2);
	}
}

/* NC1HWC2, C2 = 16, signed: ((c1 * h + y) * w + x) * 16 + c2 */
void rk3588_pack_input(const struct rk3588_mm *mm, const uint8_t *A, uint8_t *out)
{
	if (mm->rk356x) {
		rk356x_pack_input(mm, A, out);
		return;
	}
	unsigned groups = DIV_ROUND_UP(mm->k, RK3588_FEATURE_ATOM);
	size_t n = 0;

	for (unsigned u = 0; u < groups; u++)
		for (unsigned y = 0; y < mm->h; y++)
			for (unsigned x = 0; x < mm->w; x++)
				for (unsigned c = 0; c < RK3588_FEATURE_ATOM; c++) {
					unsigned ch = u * RK3588_FEATURE_ATOM + c;
					size_t row = (size_t)y * mm->w + x;

					out[n++] = ch < mm->k
						? (uint8_t)(A[row * mm->k + ch] - 0x80)
						: (uint8_t)(mm->input_zp - 0x80);
				}
}

/* rkt_fill_weights with a 1x1 kernel, loop for loop */
void rk3588_pack_weights(const struct rk3588_mm *mm, const uint8_t *B, uint8_t *out)
{
	unsigned ic = in_channels(mm);
	unsigned oc = ALIGN_UP(mm->n, 2);
	unsigned ic1 = DIV_ROUND_UP(ic, RK3588_WEIGHT_ATOM);
	unsigned ic2n = MIN(ic, (unsigned)RK3588_WEIGHT_ATOM);
	/*
	 * RK356x weight atoms hold 16 kernels, not 32: the vendor compiler's
	 * rk3566 weight blobs correlate at 0.95-0.97 with the source weights
	 * in (N/16, K/32, 16, 32) order and below 0.13 in the RK3588 one.
	 */
	unsigned kg = mm->rk356x ? RK356X_WEIGHT_KG : RK3588_WEIGHT_ATOM;
	size_t n = 0;

	for (unsigned o1 = 0; o1 < DIV_ROUND_UP(oc, kg); o1++)
		for (unsigned i1 = 0; i1 < ic1; i1++)
			for (unsigned o2 = 0; o2 < MIN(oc, kg); o2++)
				for (unsigned i2 = 0; i2 < ic2n; i2++) {
					unsigned o = o1 * kg + o2;
					unsigned i = i1 * RK3588_WEIGHT_ATOM + i2;

					if (mm->n > 2 && o >= ALIGN_UP(mm->n, 2))
						continue;
					if (o >= mm->n)
						out[n++] = 0;
					else if (i >= mm->k) {
						if (i2 < 16 || (mm->k % 32) > 16)
							out[n++] = (uint8_t)(mm->weight_zp - 0x80);
					} else
						out[n++] = (uint8_t)(B[(size_t)o * mm->k + i] - 0x80);
				}
}

/*
 * One group of 32 output channels of one K slice, straight from the int8
 * codes (q, rows `stride` apart; NULL when nrows is 0). For the shape
 * npu3588.c's ent_pack hands rk3588_pack_weights -- n = 32, k = kp, a multiple of
 * 32, B = q + 0x80 with 0x80 in the padding -- that packer reduces to
 *
 *   out[(i1 * 32 + o) * 32 + i2] = B[o * kp + i1 * 32 + i2] - 0x80
 *
 * every branch of it the B one, and B - 0x80 is the code itself: the byte is
 * q[row][k0 + i1 * 32 + i2], and 0 for a padded column (kw .. kp) or a padded
 * row (n .. np). So a group is kp / 32 blocks of 32 rows by 32 bytes, each a
 * memcpy, and every byte of the group's 32 * kp is written: nothing needs the
 * buffer zeroed first. tests/rk3588_pack_group.c holds this to the reference
 * packer byte for byte over ragged K, ragged N and both core splits.
 */
void rk3588_pack_group(const int8_t *q, size_t stride, unsigned nrows,
		       unsigned k0, unsigned kw, unsigned kp, uint8_t *dst)
{
	for (unsigned i1 = 0; i1 < kp / 32; i1++) {
		unsigned c = i1 * 32;
		unsigned take = c >= kw ? 0 : kw - c < 32 ? kw - c : 32;

		for (unsigned o = 0; o < 32; o++, dst += 32) {
			if (o < nrows && take == 32) {
				memcpy(dst, q + (size_t)o * stride + k0 + c, 32);
				continue;
			}
			memset(dst, 0, 32);
			if (o < nrows && take)
				memcpy(dst, q + (size_t)o * stride + k0 + c, take);
		}
	}
}

/* rkt_fill_biases with truncate_bits = 0 */
void rk3588_fill_bias(const struct rk3588_mm *mm, const uint8_t *B,
		      const int32_t *bias, int32_t *out)
{
	memset(out, 0, rk3588_bias_bytes(mm));
	for (unsigned o = 0; o < mm->n; o++) {
		int32_t corr = 0;

		for (unsigned i = 0; i < mm->k; i++)
			corr += ((int32_t)B[(size_t)o * mm->k + i] - (int32_t)mm->weight_zp) *
				((int32_t)mm->input_zp - 0x80);
		out[o] = (bias ? bias[o] : 0) - corr;
	}
}

/* output_in[g][y][x][c] + 0x80 */
void rk3588_unpack_output(const struct rk3588_mm *mm, const uint8_t *raw, uint8_t *C)
{
	if (mm->rk356x) {
		unsigned m = mm->w * mm->h, spx = surf_px(mm);

		for (unsigned r = 0; r < m; r++)
			for (unsigned o = 0; o < mm->n; o++)
				C[(size_t)r * mm->n + o] =
					(uint8_t)(raw[((size_t)(o / RK356X_FEATURE_C2) * spx + r) *
						      RK356X_FEATURE_C2 + o % RK356X_FEATURE_C2] + 0x80);
		return;
	}
	for (unsigned y = 0; y < mm->h; y++)
		for (unsigned x = 0; x < mm->w; x++)
			for (unsigned o = 0; o < mm->n; o++) {
				unsigned g = o / RK3588_FEATURE_ATOM;
				unsigned c = o % RK3588_FEATURE_ATOM;
				size_t at = (((size_t)g * mm->h + y) * mm->w + x) *
					    RK3588_FEATURE_ATOM + c;
				size_t row = (size_t)y * mm->w + x;

				C[row * mm->n + o] = (uint8_t)(raw[at] + 0x80);
			}
}

/* the C2 = 4 int32 cube: ((o / 4) * h + y) * w + x atoms of four */
void rk3588_unpack_output_i32(const struct rk3588_mm *mm, const int32_t *raw, int32_t *C)
{
	if (mm->rk356x) {
		unsigned m = mm->w * mm->h, spx = surf_px(mm);

		for (unsigned r = 0; r < m; r++)
			for (unsigned o = 0; o < mm->n; o++)
				C[(size_t)r * mm->n + o] =
					raw[((size_t)(o / RK356X_I32_C2) * spx + r) * RK356X_I32_C2 +
					    o % RK356X_I32_C2];
		return;
	}
	for (unsigned y = 0; y < mm->h; y++)
		for (unsigned x = 0; x < mm->w; x++)
			for (unsigned o = 0; o < mm->n; o++) {
				size_t at = (((size_t)(o / 4) * mm->h + y) * mm->w + x) * 4 + o % 4;

				C[((size_t)y * mm->w + x) * mm->n + o] = raw[at];
			}
}

/*
 * THE w4 ARM'S BYTES (struct rk3588_mm.w4 says which of these are
 * confirmed). A 16-byte atom is 32 int4 values; value j of an atom sits in
 * byte j / 2, the even one in the high nibble (w4_nib_lo: the low one, bit 0
 * for the input, bit 1 for the weights).
 */
static void put4(uint8_t *atom, unsigned j, int v, int lo_first)
{
	unsigned sh = ((j & 1) ^ !lo_first) ? 4 : 0;

	atom[j / 2] = (uint8_t)((atom[j / 2] & ~(0xfu << sh)) | (((unsigned)v & 0xfu) << sh));
}

/* NC1HWC2 with C2 = 32 values: ((c / 32) * h + y) * w + x atoms */
void rk3588_w4_pack_input(const struct rk3588_mm *mm, const int8_t *A, size_t lda,
			  uint8_t *out)
{
	size_t px = (size_t)mm->w * mm->h;

	memset(out, 0, rk3588_input_bytes(mm));
	for (unsigned c1 = 0; c1 < mm->k / 32; c1++)
		for (size_t p = 0; p < px; p++) {
			uint8_t *atom = out + (c1 * px + p) * 16;
			const int8_t *a = A + p * lda + c1 * 32;

			for (unsigned j = 0; j < 32; j++)
				put4(atom, j, a[j], mm->w4_nib_lo & 1);
		}
}

/* (N/64, K/32, 64, 16 bytes): kernel o's 32 values of K group c1 */
void rk3588_w4_pack_weights(const struct rk3588_mm *mm, const int8_t *B, size_t ldb,
			    uint8_t *out)
{
	unsigned kg = mm->k / 32;

	memset(out, 0, rk3588_weight_bytes(mm));
	for (unsigned o = 0; o < mm->n; o++)
		for (unsigned c1 = 0; c1 < kg; c1++) {
			uint8_t *atom = out + (((size_t)(o / 64) * kg + c1) * 64 + o % 64) * 16;
			const int8_t *b = B + (size_t)o * ldb + c1 * 32;

			for (unsigned j = 0; j < 32; j++)
				put4(atom, j, b[j], (mm->w4_nib_lo >> 1) & 1);
		}
}

/* channel o of pixel p: atom (o / C2) * px + p, element o % C2 */
void rk3588_w4_unpack_output(const struct rk3588_mm *mm, const void *raw, int32_t *C)
{
	size_t px = (size_t)mm->w * mm->h;
	unsigned c2 = mm->w4_out32 ? 4 : 8;

	for (size_t p = 0; p < px; p++)
		for (unsigned o = 0; o < mm->n; o++) {
			size_t i = ((size_t)(o / c2) * px + p) * c2 + o % c2;

			C[p * mm->n + o] = mm->w4_out32 ? ((const int32_t *)raw)[i]
						       : ((const int16_t *)raw)[i];
		}
}

void rk3588_w4_split(const int8_t *a, unsigned rows, unsigned k, int8_t *dst)
{
	for (unsigned r = 0; r < rows; r++) {
		int8_t *hi = dst + (size_t)2 * r * k, *lo = hi + k;

		for (unsigned i = 0; i < k; i++) {
			int v = a[(size_t)r * k + i];
			int h = (v - (v & 15)) / 16;    /* floor(v / 16) */

			hi[i] = (int8_t)h;
			lo[i] = (int8_t)((v & 15) - 8);
		}
	}
}

int rk3588_w4_bound_ok(const int8_t *w, unsigned k)
{
	long pos = 0, neg = 0;

	for (unsigned i = 0; i < k; i++) {
		if (w[i] < -8 || w[i] > 7)
			return 0;
		if (w[i] > 0)
			pos += w[i];
		else
			neg -= w[i];
	}
	return 7 * pos + 8 * neg <= 32767 && 8 * pos + 7 * neg <= 32768;
}

void rk3588_pad_k(const uint8_t *src, unsigned rows, unsigned k, unsigned kp,
		  uint8_t fill, uint8_t *dst)
{
	for (unsigned r = 0; r < rows; r++) {
		memcpy(dst + (size_t)r * kp, src + (size_t)r * k, k);
		memset(dst + (size_t)r * kp + k, fill, kp - k);
	}
}

/* ---- the fp16 arm (mm->f16), rocket-userspace's gen_matmul_fp16 ---------- */

static unsigned f16_banks(unsigned rows, unsigned k)
{
	return DIV_ROUND_UP(rows * k * 2, RK3588_CBUF_BANK_SIZE);
}

/*
 * THE RK356x fp16 ARM: fp16 in, fp16 weights, fp16 out, the vendor
 * compiler's own rk3566 fp16 convolution (rknn-toolkit2, do_quantization
 * off). Every layout is half of the RK3588's in each dimension: the input
 * and output have 4 halves a surface (8 bytes, the RK356x atom), surfaces
 * of surf_px() pixels; the weights are (N/8, K/16, 8, 16) halves, read out
 * of the vendor's own weight blob (row o at o * 32 bytes within a group of
 * 8, channel 16 of row 0 at 256 bytes). The RK3566 compiler refuses w8a16
 * and w4a16, so fp16 weights are what an fp16 matmul has here.
 */
static unsigned rk356x_f16_ic(const struct rk3588_mm *mm)
{
	return ALIGN_UP(MAX(mm->k, 16u), 16u);
}

int rk3588_f16_fits(const struct rk3588_mm *mm)
{
	if (mm->rk356x) {
		unsigned db = DIV_ROUND_UP(surf_px(mm) * rk356x_f16_ic(mm) * 2, RK3588_CBUF_BANK_SIZE);
		unsigned wb = DIV_ROUND_UP(ALIGN_UP(mm->n, 8) * rk356x_f16_ic(mm) * 2,
					   RK3588_CBUF_BANK_SIZE) + 1;

		return mm->n && mm->k >= 2 && mm->w <= 0x7ff && mm->h <= 0x7ff &&
		       db + wb <= RK356X_CBUF_BANKS && wb + 1 < RK356X_CBUF_BANKS;
	}
	return mm->w == 1 && mm->h >= 4 && mm->h % 4 == 0 && mm->h <= 0x3fe &&
	       mm->k >= 32 && mm->k % 32 == 0 && mm->n >= 16 && mm->n % 16 == 0 &&
	       mm->k * 2 <= RK3588_CBUF_BANK_SIZE &&
	       f16_banks(mm->h, mm->k) <= RK3588_CBUF_BANKS - 1 &&
	       f16_banks(mm->h, mm->k) + f16_banks(mm->n, mm->k) <= RK3588_CBUF_BANKS;
}

size_t rk3588_f16_input_bytes(const struct rk3588_mm *mm)
{
	if (mm->rk356x)
		return (size_t)surf_px(mm) * rk356x_f16_ic(mm) * 2;
	return (size_t)mm->h * mm->k * 2;
}

size_t rk3588_f16_weight_bytes(const struct rk3588_mm *mm)
{
	if (mm->rk356x)
		return (size_t)ALIGN_UP(mm->n, 8) * rk356x_f16_ic(mm) * 2;
	return (size_t)mm->n * mm->k * 2;
}

size_t rk3588_f16_output_bytes(const struct rk3588_mm *mm)
{
	if (mm->rk356x)   /* fp16 out, 4 halves a surface */
		return (size_t)surf_px(mm) * out_channels(mm) * 2;
	return (size_t)mm->h * mm->n * sizeof(float);
}

/* RK356x fp16 out: M x N halves, from 4-half surfaces of surf_px() pixels */
void rk356x_unpack_output_f16(const struct rk3588_mm *mm, const uint16_t *raw, uint16_t *C)
{
	unsigned m = mm->w * mm->h, spx = surf_px(mm);

	for (unsigned r = 0; r < m; r++)
		for (unsigned o = 0; o < mm->n; o++)
			C[(size_t)r * mm->n + o] = raw[((size_t)(o / 4) * spx + r) * 4 + o % 4];
}

/* their feature_data at W = 1, C2 = 8: ((c / 8) * H + y) * 8 + c % 8 */
void rk3588_pack_input_f16(const struct rk3588_mm *mm, const uint16_t *A, uint16_t *out)
{
	if (mm->rk356x) {
		unsigned m = mm->w * mm->h, spx = surf_px(mm);
		unsigned ic = rk356x_f16_ic(mm);

		/* padding channels and pixels are +0.0 */
		memset(out, 0, (size_t)spx * ic * 2);
		for (unsigned r = 0; r < m; r++)
			for (unsigned c = 0; c < mm->k; c++)
				out[((size_t)(c / 4) * spx + r) * 4 + c % 4] = A[(size_t)r * mm->k + c];
		return;
	}
	for (unsigned c = 0; c < mm->k; c++)
		for (unsigned y = 0; y < mm->h; y++)
			out[((size_t)(c / 8) * mm->h + y) * 8 + c % 8] = A[(size_t)y * mm->k + c];
}

/* their weight_fp16: (o / 16) * 16 K + (c / 32) * 512 + (o % 16) * 32 + c % 32 */
void rk3588_pack_weights_f16(const struct rk3588_mm *mm, const uint16_t *B, uint16_t *out)
{
	if (mm->rk356x) {
		unsigned ic = rk356x_f16_ic(mm);

		memset(out, 0, rk3588_f16_weight_bytes(mm));
		for (unsigned o = 0; o < mm->n; o++)
			for (unsigned c = 0; c < mm->k; c++)
				out[(size_t)(o / 8) * 8 * ic + (size_t)(c / 16) * 128 +
				    (o % 8) * 16 + c % 16] = B[(size_t)o * mm->k + c];
		return;
	}
	for (unsigned o = 0; o < mm->n; o++)
		for (unsigned c = 0; c < mm->k; c++)
			out[(size_t)(o / 16) * 16 * mm->k + (size_t)(c / 32) * 512 +
			    (o % 16) * 32 + c % 32] = B[(size_t)o * mm->k + c];
}

static uint32_t fui(float f)
{
	uint32_t u;

	memcpy(&u, &f, sizeof(u));
	return u;
}

void rk3588_out_cvt(const struct rk3588_mm *mm, unsigned *scale, unsigned *shift)
{
	float conv = (mm->input_scale * mm->weight_scale) / mm->output_scale;
	uint32_t bits = fui(conv);

	*shift = 127 + 31 - 32 - (bits >> 23) + 16;
	*scale = ((bits >> 9) & 0x7fff) + 1;
	if (*scale < (1u << 14))
		*scale |= 1u << 14;
}

struct em {
	uint64_t *out;
	size_t max, n;
};

static void raw(struct em *e, unsigned target, unsigned reg, uint32_t val)
{
	if (e->n < e->max)
		e->out[e->n] = ((uint64_t)target << 48) | ((uint64_t)val << 16) | reg;
	e->n++;
}

static void word(struct em *e, uint64_t v)
{
	if (e->n < e->max)
		e->out[e->n] = v;
	e->n++;
}

static unsigned target_of(unsigned reg)
{
	switch (reg & 0xf000) {
	case 0x0000: return T_PC;
	case 0x1000: return T_CNA;
	case 0x3000: return T_CORE;
	case 0x4000: return T_DPU;
	case 0x5000: return T_RDMA;
	}
	return 0;
}

#define EMIT(reg, val)  raw(&e, target_of(reg), (reg), (uint32_t)(val))

/* calc_input_banks, int8 */
static unsigned input_banks(const struct rk3588_mm *mm)
{
	unsigned ape = RK3588_CBUF_ENTRY_SIZE / RK3588_FEATURE_ATOM;
	unsigned c_atoms = DIV_ROUND_UP(mm->k, RK3588_FEATURE_ATOM);
	unsigned last = c_atoms % ape;
	unsigned eps = (c_atoms / ape) * mm->w +
		       (last == 3 ? mm->w : DIV_ROUND_UP(last * mm->w, ape));

	return DIV_ROUND_UP(eps * mm->h, RK3588_CBUF_ENTRIES_PER_BANK);
}

/* calc_weights_banks, extra bank and all */
static unsigned weight_banks(const struct rk3588_mm *mm, unsigned n)
{
	if (mm->w4)
		return DIV_ROUND_UP((size_t)mm->k / 2 * n, RK3588_CBUF_BANK_SIZE) + 1;
	return DIV_ROUND_UP(DIV_ROUND_UP(in_channels(mm) * n, RK3588_CBUF_ENTRY_SIZE),
			    RK3588_CBUF_ENTRIES_PER_BANK) + 1;
}

/*
 * the banks the input is given: its own, plus the slack. The i32 arm sizes its
 * own the way rocket-userspace's mm_cbuf does, ceil(bytes / bank), which is
 * Mesa's entry count whenever K % 128 == 0 and can be one less otherwise.
 */
static unsigned data_banks(const struct rk3588_mm *mm)
{
	if (mm->w4)
		return DIV_ROUND_UP(mm->w * mm->h * mm->k / 2, RK3588_CBUF_BANK_SIZE) +
		       mm->in_slack;
	if (mm->out_i32)
		return DIV_ROUND_UP(surf_px(mm) * (mm->rk356x ? in_channels(mm) : mm->k),
				    RK3588_CBUF_BANK_SIZE) + mm->in_slack;
	return input_banks(mm) + mm->in_slack;
}

/* rkt_split_tasks' one-task case: the whole weight tile beside the input */
static int fits_whole(const struct rk3588_mm *mm, unsigned n)
{
	unsigned wb = weight_banks(mm, n);

	return wb + 1 < cbuf_banks(mm) &&
	       data_banks(mm) <= cbuf_banks(mm) - wb;
}

/*
 * A streamed weight cube (mm->stream), rocket-userspace's mm_cbuf for int8
 * with stream_extra 1: the input's banks plus the slack at most BANKS - 1,
 * a kernel of at most one bank, and the banks left to the weights at least
 * one 32-kernel atom (two at the least) plus one.
 */
unsigned rk3588_stream_weight_banks(unsigned k)
{
	unsigned atom = DIV_ROUND_UP(ALIGN_UP(MAX(k, RK3588_FEATURE_ATOM), RK3588_FEATURE_ATOM) * 32,
				     RK3588_CBUF_BANK_SIZE);

	return atom < 2 ? 2 : atom;
}

static int fits_stream(const struct rk3588_mm *mm, unsigned n)
{
	unsigned db = data_banks(mm);

	/* w4: a kernel is k / 2 bytes and an atom 64 of them, the same
	 * k * 32 bytes rk3588_stream_weight_banks counts for int8 */
	if (!mm->stream || !(mm->out_i32 || mm->w4) || n > RK3588_STREAM_NMAX ||
	    (mm->w4 ? mm->k / 2 : in_channels(mm)) > RK3588_CBUF_BANK_SIZE ||
	    db > cbuf_banks(mm) - 1)
		return 0;
	return cbuf_banks(mm) - db >= rk3588_stream_weight_banks(mm->k) + 1;
}

static int fits_one_task(const struct rk3588_mm *mm, unsigned n)
{
	return fits_whole(mm, n) || fits_stream(mm, n);
}

unsigned rk3588_max_tile_n(const struct rk3588_mm *mm)
{
	unsigned nt = 0;

	unsigned step = mm->w4 ? RK3588_W4_NALIGN : 32;

	for (unsigned n = step; n <= ALIGN_UP(mm->n, step); n += step) {
		if (!fits_one_task(mm, n))
			break;
		nt = n;
	}
	return nt;
}

/* weight tiles start 256 byte aligned; nothing measured asks for more */
#define WTILE_ALIGN 256

unsigned rk3588_plan_tiles(const struct rk3588_mm *mm, unsigned nt,
			   struct rk3588_tile *t, unsigned max, size_t *wbytes)
{
	unsigned count = 0;
	size_t off = 0;

	if (!nt)
		nt = rk3588_max_tile_n(mm);
	if (!nt || nt % 32 || !fits_one_task(mm, MIN(nt, mm->n)))
		return 0;
	if (mm->w4 && (nt % RK3588_W4_NALIGN || mm->n % RK3588_W4_NALIGN ||
		       mm->k % RK3588_W4_KALIGN))
		return 0;
	if (mm->out_i32 && (mm->n % 32 || mm->k % RK3588_I32_KALIGN))
		return 0;
	for (unsigned n0 = 0; n0 < mm->n; n0 += nt, count++) {
		struct rk3588_mm sub = *mm;

		if (count == max)
			return 0;
		sub.n = MIN(nt, mm->n - n0);
		t[count].n0 = n0;
		t[count].n = sub.n;
		t[count].woff = off;
		off += ALIGN_UP(rk3588_weight_bytes(&sub), WTILE_ALIGN);
	}
	if (wbytes)
		*wbytes = off;
	return count;
}

void rk3588_tile_mm(const struct rk3588_mm *mm, const struct rk3588_tile *t,
		    struct rk3588_mm *sub)
{
	*sub = *mm;
	sub->n = t->n;
	sub->weight_addr = mm->weight_addr + (uint32_t)t->woff;
	sub->bias_addr = mm->bias_addr + t->n0 * (uint32_t)sizeof(int32_t);
	/* a channel group is a surface of w * h atoms of 16 bytes either way:
	 * 16 int8 channels, or 4 int32 */
	/* w4: 8 int16 channels an atom, or 4 int32 */
	if (mm->rk356x) {
		/* t->n0 is a multiple of 16: whole surfaces of surf_px() pixels */
		sub->output_addr = mm->output_addr +
				   (uint32_t)(t->n0 / (mm->out_i32 ? RK356X_I32_C2 : RK356X_FEATURE_C2)) *
				   surf_px(mm) * (mm->out_i32 ? RK356X_I32_C2 * 4 : RK356X_FEATURE_C2);
		return;
	}
	sub->output_addr = mm->output_addr +
			   (t->n0 / (mm->w4 ? (mm->w4_out32 ? 4 : 8) :
				     mm->out_i32 ? 4 : RK3588_FEATURE_ATOM)) *
			   mm->h * mm->w * RK3588_FEATURE_ATOM;
}

void rk3588_pack_weights_tiled(const struct rk3588_mm *mm,
			       const struct rk3588_tile *t, unsigned tiles,
			       const uint8_t *B, uint8_t *out)
{
	for (unsigned i = 0; i < tiles; i++) {
		struct rk3588_mm sub = *mm;

		sub.n = t[i].n;
		rk3588_pack_weights(&sub, B + (size_t)t[i].n0 * mm->k, out + t[i].woff);
	}
}

/*
 * THE RK356x PROGRAM. Mesa's RK356x 1x1 convolution (rkt_regcmd.c on the
 * rk356x-teflon branch, which runs MobileNetV1 on a TaishanPi 1M with the
 * CPU's top-5), write for write and in its order: all five units' S_POINTER
 * first (the CMAC too, which the RK356x has and the RK3588 does not), the
 * CORE block one word lower than the RK3588's, the CMAC configured (0x200c),
 * no WDMA_SIZE writes, the DPU's RK356x field layouts (FEATURE_MODE_CFG
 * 0x108, DPU_RDMA FEATURE_MODE_CFG 0x4000, BS_CFG bias add 0x158) and a tail
 * whose broadcast op_en carries the CMAC bit (0x1f). FEATURE_GRAINS is the
 * vendor compiler's (16 / out_w + 1) * stride + kernel_h, CBUF_CON1 its
 * width in the top half, DMA_CON0 its 0x00171c07, the strides in 8-channel
 * surfaces of surf_px() pixels.
 *
 * out_i32 changes the DPU only: OUT_PRECISION int32, every BS/BN/EW stage
 * bypassed, OUT_CVT identity, the bias not read, SIZE_E 7 (the RK3588 i32
 * values, whose field layout this DPU shares), and the int32 cube's strides
 * (THE RK356x int32 CUBE below).
 */
static int rk356x_i32_probe(void)
{
	const char *e = getenv("CHARSIU_RK356X_I32");

	return e && *e == '1';
}

/*
 * The fp16 program: rk356x_emit's with the precision words of the vendor's
 * rk3566 fp16 convolution (CONV_CON1 0x220, CMAC 0x2001, CORE 0x2000, DPU
 * DATA_FORMAT 0x48000002, BS_OW_CFG 0x126, DPU_RDMA FEATURE_MODE_CFG
 * 0x2c040), byte counts in halves, the bias add with a zero fp32 bias as the
 * vendor's, FEATURE_GRAINS no taller than the input.
 */
static size_t rk356x_emit_f16(const struct rk3588_mm *mm, uint64_t *out, size_t max)
{
	struct em e = { out, max, 0 };
	unsigned w = mm->w, h = mm->h;
	unsigned ic = rk356x_f16_ic(mm), oc = out_channels(mm);
	unsigned kernels = ALIGN_UP(mm->n, 8);
	unsigned spx = surf_px(mm);
	unsigned in_banks = DIV_ROUND_UP(spx * ic * 2, RK3588_CBUF_BANK_SIZE);
	unsigned grains = MIN((16 / w + 1) + 1, h);
	unsigned con0;

	if (!rk3588_f16_fits(mm) || mm->out_i32 || mm->w4 || mm->stream)
		return 0;
	con0 = ((RK356X_CBUF_BANKS - in_banks) << 4) | in_banks;
	if (mm->data_reuse)
		con0 |= 1u << 12;
	if (mm->weight_reuse)
		con0 |= 1u << 13;

	EMIT(0x1004, 0xe);
	raw(&e, 0x0401, 0x2004, 0xe);
	raw(&e, T_CORE, 0x3004, 0xe);
	EMIT(0x1040, con0);
	EMIT(0x4004, 0xe);
	EMIT(0x5004, 0xe);
	EMIT(0x1104, 0);
	EMIT(0x1100, 0);
	EMIT(0x100c, 0x220);                            /* CNA_CONV_CON1: fp16 */
	EMIT(0x1010, grains << 4);
	EMIT(0x1014, (1 << 3) | 1);
	EMIT(0x1018, 0);
	EMIT(0x1020, (w << 16) | h);
	EMIT(0x1024, ((mm->k - 1) << 16) | ic);
	EMIT(0x1028, w);
	EMIT(0x102c, w * h);
	EMIT(0x1030, ic * 2 * kernels);                 /* CNA_WEIGHT_SIZE0, bytes */
	EMIT(0x1034, ic * 2);                           /* CNA_WEIGHT_SIZE1 */
	EMIT(0x1038, (1 << 24) | (1 << 16) | kernels);
	EMIT(0x1040, con0);
	EMIT(0x1044, (w << 16) | DIV_ROUND_UP(w * ic * 2, 32));
	EMIT(0x104c, 0xa);
	EMIT(0x1050, 1 << 16);
	EMIT(0x1054, 1 << 16);
	EMIT(0x1058, 1 << 16);
	EMIT(0x105c, 1 << 16);
	EMIT(0x1060, 0);
	EMIT(0x1064, 0);
	EMIT(0x1068, 0);                                /* CNA_PAD_CON0: pad +0.0 */
	EMIT(0x1070, mm->input_addr);
	EMIT(0x1074, 0);
	EMIT(0x1078, 0x00171c07);
	EMIT(0x107c, w);
	EMIT(0x1080, spx);
	EMIT(0x1084, (w << 16) | h);
	EMIT(0x1088, ic);
	EMIT(0x1100, 0);
	EMIT(0x1104, 0);
	EMIT(0x1110, mm->weight_addr);
	for (unsigned r = 0x1114; r <= 0x114c; r += 4)
		EMIT(r, 0);
	for (unsigned r = 0x1210; r <= 0x1230; r += 4)
		EMIT(r, 0);
	raw(&e, 0x0401, 0x200c, 0x2001);                /* CMAC_CFG: fp16 */
	raw(&e, T_CORE, 0x300c, 0x2000);                /* CORE_MISC_CFG: fp16 */
	raw(&e, T_CORE, 0x3010, ((h - 1) << 16) | (w - 1));
	raw(&e, T_CORE, 0x3014, oc - 1);
	raw(&e, T_CORE, 0x302c, 0);

	EMIT(0x400c, 0x108);
	EMIT(0x4010, 0x48000002);                       /* DPU_DATA_FORMAT: fp16 in, out */
	EMIT(0x4014, 0);
	EMIT(0x4020, mm->output_addr);
	EMIT(0x4024, (spx / 2) << 4);                   /* one 4-half surface */
	EMIT(0x4030, w - 1);
	EMIT(0x4034, h - 1);
	EMIT(0x4038, 0);
	EMIT(0x403c, ((mm->n - 1) << 16) | (oc - 1));
	EMIT(0x4040, 0x158);                            /* the bias add, zero bias */
	EMIT(0x4044, 0);
	EMIT(0x4048, 0);
	EMIT(0x404c, 0);
	EMIT(0x4050, 0x126);                            /* DPU_BS_OW_CFG */
	EMIT(0x4054, 0);
	EMIT(0x4060, 0x53);
	EMIT(0x4064, 0);
	EMIT(0x4068, 0);
	EMIT(0x406c, 0);
	EMIT(0x4070, 0x383);
	EMIT(0x4074, 0);
	EMIT(0x4078, 1);
	EMIT(0x407c, 0);
	EMIT(0x4080, 0);                                /* OUT_CVT identity */
	EMIT(0x4084, 1);
	EMIT(0x4088, 0);
	for (unsigned r = 0x4090; r <= 0x40ac; r += 4)
		EMIT(r, 0);
	EMIT(0x40c0, spx << 4);                         /* two surfaces, 8 channels */
	raw(&e, T_DPU, 0x40c4, 0);
	for (unsigned r = 0x4100; r <= 0x412c; r += 4)
		EMIT(r, 0);

	EMIT(0x500c, w - 1);
	EMIT(0x5010, h - 1);
	EMIT(0x5014, oc - 1);
	EMIT(0x5018, 0);
	EMIT(0x501c, 1 << 1);                           /* RDMA_BRDMA_CFG: the bias */
	EMIT(0x5020, mm->bias_addr);
	raw(&e, T_RDMA, 0x5024, DIV_ROUND_UP(oc * 4, 8) - 1);
	EMIT(0x5028, 1);
	raw(&e, T_RDMA, 0x5030, 0);
	EMIT(0x502c, 0);
	EMIT(0x5034, 1);
	EMIT(0x5038, 0);
	raw(&e, T_RDMA, 0x503c, 0);
	EMIT(0x5040, 0);
	EMIT(0x5044, 0x2c040);                          /* DPU_RDMA FEATURE_MODE_CFG, fp16 */
	EMIT(0x5048, 0);
	EMIT(0x504c, 0);
	EMIT(0x5064, 0);
	EMIT(0x5068, 0x01010101);

	word(&e, 0);
	EMIT(0x0014, 0);
	word(&e, 0x0041000000000000ull);
	raw(&e, 0x81, 0x0008, 0x1f);

	return e.n > max ? 0 : e.n;
}

static size_t rk356x_emit(const struct rk3588_mm *mm, uint64_t *out, size_t max)
{
	struct em e = { out, max, 0 };
	unsigned w = mm->w, h = mm->h, i32 = !!mm->out_i32;
	unsigned f16o = !i32 && mm->rk356x_out_f16;
	unsigned ic = in_channels(mm), oc = out_channels(mm);
	unsigned kernels = ALIGN_UP(mm->n, 2);
	unsigned spx = surf_px(mm);
	unsigned in_banks = data_banks(mm);
	unsigned grains = (16 / w + 1) + 1;
	unsigned scale = 0, shift = 1, con0;

	if (mm->f16)
		return rk356x_emit_f16(mm, out, max);
	if (mm->k < 2 || !w || !h || !mm->n || mm->w4 || mm->stream)
		return 0;
	if (w > 0x7ff || h > 0x7ff || DIV_ROUND_UP(w * ic, 32) > 0x3fff)
		return 0;
	if (i32 && (mm->k % RK3588_I32_KALIGN || mm->n % 16))
		return 0;
	/*
	 * THE RK356x int32 CUBE IS NOT KNOWN. With the int32 program below a
	 * TaishanPi 1M writes correct accumulators for output channels 0-7
	 * only, as C2 = 4 surfaces of surf_px() pixels, and never channels
	 * 8-15 of a 16-kernel group; at N = 32 it wrote one pixel and the job
	 * timed out. So the arm is refused here until that is understood;
	 * CHARSIU_RK356X_I32=1 lets the board probe (rk3588_gemm_test
	 * --rk356x --i32) run it.
	 */
	if (i32 && !rk356x_i32_probe())
		return 0;
	if (!fits_one_task(mm, mm->n))
		return 0;
	if (f16o) {
		scale = 1;
		shift = mm->rk356x_out_shift + 1;
	} else if (!i32) {
		rk3588_out_cvt(mm, &scale, &shift);
	}
	con0 = ((RK356X_CBUF_BANKS - in_banks) << 4) | in_banks;
	if (mm->data_reuse)
		con0 |= 1u << 12;
	if (mm->weight_reuse)
		con0 |= 1u << 13;

	EMIT(0x1004, 0xe);                              /* CNA_S_POINTER */
	raw(&e, 0x0401, 0x2004, 0xe);                   /* CMAC_S_POINTER */
	raw(&e, T_CORE, 0x3004, 0xe);                   /* CORE_S_POINTER */
	EMIT(0x1040, con0);                             /* CNA_CBUF_CON0 */
	EMIT(0x4004, 0xe);                              /* DPU_S_POINTER */
	EMIT(0x5004, 0xe);                              /* DPU_RDMA_S_POINTER */
	EMIT(0x1104, 0);                                /* CNA_DCOMP_REGNUM */
	EMIT(0x1100, 0);                                /* CNA_DCOMP_CTRL */
	EMIT(0x100c, 0);                                /* CNA_CONV_CON1 */
	EMIT(0x1010, grains << 4);                      /* CNA_CONV_CON2 FEATURE_GRAINS */
	EMIT(0x1014, (1 << 3) | 1);                     /* CNA_CONV_CON3 strides */
	EMIT(0x1018, 0);                                /* CNA_CONV_CON4 */
	EMIT(0x1020, (w << 16) | h);                    /* CNA_DATA_SIZE0 */
	EMIT(0x1024, ((mm->k - 1) << 16) | ic);         /* CNA_DATA_SIZE1 */
	EMIT(0x1028, w);                                /* CNA_DATA_SIZE2 */
	EMIT(0x102c, w * h);                            /* CNA_DATA_SIZE3 */
	EMIT(0x1030, ic * kernels);                     /* CNA_WEIGHT_SIZE0 */
	EMIT(0x1034, ic);                               /* CNA_WEIGHT_SIZE1 */
	EMIT(0x1038, (1 << 24) | (1 << 16) | kernels);  /* CNA_WEIGHT_SIZE2 */
	EMIT(0x1040, con0);                             /* CNA_CBUF_CON0 */
	EMIT(0x1044, (w << 16) | DIV_ROUND_UP(w * ic, 32)); /* CNA_CBUF_CON1 */
	EMIT(0x104c, 0xa);                              /* CNA_CVT_CON0 */
	EMIT(0x1050, 1 << 16);                          /* CNA_CVT_CON1..4 */
	EMIT(0x1054, 1 << 16);
	EMIT(0x1058, 1 << 16);
	EMIT(0x105c, 1 << 16);
	EMIT(0x1060, 0);                                /* CNA_FC_CON0 */
	EMIT(0x1064, 0);                                /* CNA_FC_CON1 */
	/* CNA_PAD_CON0: the pad value (the input zero point) in the top half */
	EMIT(0x1068, i32 ? 0 : ((uint32_t)((int32_t)mm->input_zp - 0x80) & 0xffff) << 16);
	EMIT(0x1070, mm->input_addr);                   /* CNA_FEATURE_DATA_ADDR */
	EMIT(0x1074, 0);                                /* CNA_FC_CON2 */
	EMIT(0x1078, 0x00171c07);                       /* CNA_DMA_CON0 */
	EMIT(0x107c, w);                                /* CNA_DMA_CON1 line stride */
	EMIT(0x1080, spx);                              /* CNA_DMA_CON2 surface stride */
	EMIT(0x1084, (w << 16) | h);                    /* CNA_FC_DATA_SIZE0 */
	EMIT(0x1088, ic);                               /* CNA_FC_DATA_SIZE1 */
	EMIT(0x1100, 0);                                /* CNA_DCOMP_CTRL */
	EMIT(0x1104, 0);                                /* CNA_DCOMP_REGNUM */
	EMIT(0x1110, mm->weight_addr);                  /* CNA_DCOMP_ADDR0 */
	for (unsigned r = 0x1114; r <= 0x114c; r += 4)  /* CNA_DCOMP_AMOUNT */
		EMIT(r, 0);
	for (unsigned r = 0x1210; r <= 0x1230; r += 4)  /* the vendor's zero words */
		EMIT(r, 0);
	raw(&e, 0x0401, 0x200c, 1);                     /* CMAC_CFG */
	raw(&e, T_CORE, 0x300c, 0);                     /* CORE_MISC_CFG */
	raw(&e, T_CORE, 0x3010, ((h - 1) << 16) | (w - 1)); /* CORE_DATAOUT_SIZE_0 */
	raw(&e, T_CORE, 0x3014, oc - 1);                /* CORE_DATAOUT_SIZE_1 */
	raw(&e, T_CORE, 0x302c, 0);

	EMIT(0x400c, 0x108);                            /* DPU_FEATURE_MODE_CFG */
	/* DPU_DATA_FORMAT: out precision int32 (4) or fp16 (2), in and proc int8 */
	EMIT(0x4010, i32 ? 4u << 29 : f16o ? 2u << 29 : 0);
	EMIT(0x4014, 0);                                /* DPU_OFFSET_PEND */
	EMIT(0x4020, mm->output_addr);                  /* DPU_DST_BASE_ADDR */
	/* DPU_DST_SURF_STRIDE, units of 16 bytes: one surface */
	EMIT(0x4024, (i32 ? spx * RK356X_I32_C2 * 4 / 16 : spx / 2) << 4);
	EMIT(0x4030, w - 1);                            /* DPU_DATA_CUBE_WIDTH */
	EMIT(0x4034, h - 1);                            /* DPU_DATA_CUBE_HEIGHT */
	EMIT(0x4038, 0);                                /* DPU_DATA_CUBE_NOTCH_ADDR */
	EMIT(0x403c, ((mm->n - 1) << 16) | (oc - 1));   /* DPU_DATA_CUBE_CHANNEL */
	/*
	 * DPU_BS_CFG. int8: the bias add from the BS buffer (ALU_SRC 1, MUL and
	 * RELU bypassed). i32 and f16o: the whole BS core bypassed (0x53 =
	 * BS_BYPASS, ALU, MUL and RELU bypassed), as the vendor's int8-conv
	 * fp16-out tasks; f16o therefore takes no bias, right only for zero
	 * points that need none (the gemm test's 0x80, a symmetric w8a8).
	 */
	EMIT(0x4040, i32 || f16o ? 0x53 : 0x158);
	EMIT(0x4044, 0);                                /* DPU_BS_ALU_CFG */
	EMIT(0x4048, 0);                                /* DPU_BS_MUL_CFG */
	EMIT(0x404c, 0);                                /* DPU_BS_RELUX_CMP_VALUE */
	/*
	 * DPU_BS_OW_CFG: SIZE_E 1 x3 either way (the vendor's fp16-out
	 * convolution writes 0x126, SIZE_E 1 and OD_BYPASS; the RK3588's 7
	 * for int32 is not what this DPU takes), OD_BYPASS for int32.
	 */
	/*
	 * SIZE_E_0/1/2 are "how many 8 channels in a row" the first, middle
	 * and last output line hold, minus one (RK3588 TRM): in bytes, the
	 * 8-byte units one 16-channel atom writes. int8 out 16 B -> 1. f16o
	 * 32 B -> 3 (0x36c, the vendor's int8-conv fp16-out word): with 1 a
	 * TaishanPi 1M wrote channels 0-7 of every group and never 8-15
	 * (r540, r542 A); with 3 every cell is exact (r542 B).
	 */
	EMIT(0x4050, f16o ? (3 << 8) | (3 << 5) | (3 << 2)
		     : (1 << 8) | (1 << 5) | (1 << 2) | (i32 ? 1 << 1 : 0));
	EMIT(0x4054, i32 ? 0 : (uint32_t)(0x80 - (int32_t)mm->weight_zp)); /* DPU_BS_OW_OP */
	EMIT(0x4060, 0x53);                             /* DPU_BN_CFG, bypassed */
	EMIT(0x4064, 0);
	EMIT(0x4068, 0);
	EMIT(0x406c, 0);
	EMIT(0x4070, 0x383);                            /* DPU_EW_CFG, bypassed */
	EMIT(0x4074, 0);
	EMIT(0x4078, 1);
	EMIT(0x407c, 0);
	EMIT(0x4080, i32 || f16o ? 0 : (uint32_t)((int32_t)mm->output_zp - 0x80));
	EMIT(0x4084, i32 ? 1 : scale);                  /* DPU_OUT_CVT_SCALE */
	EMIT(0x4088, shift - 1);                        /* DPU_OUT_CVT_SHIFT */
	for (unsigned r = 0x4090; r <= 0x40ac; r += 4)
		EMIT(r, 0);
	/*
	 * DPU_SURFACE_ADD: the step to the next group of 16 output channels.
	 * f16o: four 4-half surfaces, as the vendor's int8-conv fp16-out tasks
	 * (40c0 = 64 px * 32 B for a 64-pixel cube). With two (the int8
	 * value) a TaishanPi 1M wrote channels 0-7 of every group, packed at
	 * that step, and never 8-15 (r540 dump, all 128 halves accounted for).
	 */
	EMIT(0x40c0, (i32 ? 16 / RK356X_I32_C2 * spx * RK356X_I32_C2 * 4 / 16 :
		      f16o ? 2 * spx : spx) << 4);
	raw(&e, T_DPU, 0x40c4, 0);
	for (unsigned r = 0x4100; r <= 0x412c; r += 4)
		EMIT(r, 0);

	EMIT(0x500c, w - 1);                            /* RDMA_DATA_CUBE_WIDTH */
	EMIT(0x5010, h - 1);                            /* RDMA_DATA_CUBE_HEIGHT */
	EMIT(0x5014, oc - 1);                           /* RDMA_DATA_CUBE_CHANNEL */
	EMIT(0x5018, 0);                                /* RDMA_SRC_BASE_ADDR */
	/*
	 * The bias read: int8 only. i32 and f16o bypass the BS core, and a
	 * BS fetch nobody consumes leaves DPU_RDMA busy after the job (the
	 * hazard in docs/rk356x-notes.md): r544 ran f16o jobs with the fetch
	 * still on, and the next int8 job, the first to use the RDMA again,
	 * failed and timed out. The vendor's fp16-out convolutions do not
	 * enable the RDMA at all (op_en below); BRDMA_CFG 0 as well.
	 */
	EMIT(0x501c, i32 || f16o ? 0 : 1 << 1);         /* RDMA_BRDMA_CFG */
	EMIT(0x5020, i32 || f16o ? 0 : mm->bias_addr);  /* RDMA_BS_BASE_ADDR */
	/* the BS fetch length, 8-byte units less one */
	raw(&e, T_RDMA, 0x5024, i32 || f16o ? 0 : DIV_ROUND_UP(oc * 4, 8) - 1);
	EMIT(0x5028, 1);                                /* RDMA_NRDMA_CFG */
	raw(&e, T_RDMA, 0x5030, 0);
	EMIT(0x502c, 0);                                /* RDMA_BN_BASE_ADDR */
	EMIT(0x5034, 1);                                /* RDMA_ERDMA_CFG */
	EMIT(0x5038, 0);                                /* RDMA_EW_BASE_ADDR */
	raw(&e, T_RDMA, 0x503c, 0);
	EMIT(0x5040, 0);                                /* RDMA_EW_SURF_STRIDE */
	EMIT(0x5044, 0x4000);                           /* RDMA_FEATURE_MODE_CFG */
	EMIT(0x5048, 0);                                /* RDMA_SRC_DMA_CFG */
	EMIT(0x504c, 0);                                /* RDMA_SURF_NOTCH */
	EMIT(0x5064, 0);                                /* RDMA_PAD_CFG */
	EMIT(0x5068, 0x01010101);                       /* RDMA_WEIGHT */

	word(&e, 0);                                    /* no next task */
	EMIT(0x0014, 0);                                /* PC_REGISTER_AMOUNTS */
	word(&e, 0x0041000000000000ull);
	/*
	 * op_en: CNA CMAC CORE DPU RDMA. f16o leaves the RDMA out (0x0f), as
	 * the vendor's fp16-out convolution tasks do: they write no RDMA
	 * register at all and enable four units.
	 */
	raw(&e, 0x81, 0x0008, f16o ? 0x0f : 0x1f);

	return e.n > max ? 0 : e.n;
}

/*
 * CNA_DMA_CON2, the input surface stride, for a w x h cube of 16-byte atoms
 * (line_stride = w * 4): line_stride * (h - 4) / 4 = w * (h - 4), negative
 * below four rows and written as a 28-bit two's complement. Mesa's
 * fill_task (an int, masked by CNA_DMA_CON2_SURF_STRIDE) and
 * rocket-userspace's feature_surf_stride both give this. With CON1 it sums
 * to (CON2 + CON1) * 16 = w * h * 16 bytes at every h, one surface of the
 * cube rk3588_pack_input writes; at h = 4, 8, 16 and 32, the heights where 0
 * and this agree or are both w * (h - 4), the board ran the int8 arm exact.
 * Every arm uses it.
 */
uint32_t rk3588_surf_stride(unsigned w, unsigned h)
{
	return (uint32_t)((int64_t)w * ((int64_t)h - 4)) & 0x0fffffffu;
}

size_t rk3588_emit_matmul(const struct rk3588_mm *mm, uint64_t *out, size_t max)
{
	if (mm->rk356x)
		return rk356x_emit(mm, out, max);

	struct em e = { out, max, 0 };
	unsigned w = mm->w, h = mm->h;
	unsigned ic = in_channels(mm), oc = out_channels(mm);
	unsigned kernels = ALIGN_UP(mm->n, 2);
	unsigned in_banks = data_banks(mm);
	int i32 = !!mm->out_i32, f16 = !!mm->f16, w4 = !!mm->w4;
	unsigned f16_fd = f16 ? f16_banks(h, mm->k) : 0;

	/* fill_task, 1x1, stride 1, no padding, input_channels_real > 1 */
	unsigned line_stride = w * RK3588_FEATURE_ATOM / 4;
	uint32_t surf_stride = rk3588_surf_stride(w, h);
	unsigned out_surf_stride = w * RK3588_FEATURE_ATOM * h / RK3588_FEATURE_ATOM;
	unsigned data_entries = DIV_ROUND_UP(w * 2 * DIV_ROUND_UP(mm->k, RK3588_FEATURE_ATOM), 8);
	unsigned surfaces_per_row = w * h * 2;
	unsigned grains = 50 + 1 + 1;
	unsigned scale = 0, shift = 1;
	unsigned con0;

	if (mm->k < 2 || !w || !h || !mm->n)
		return 0;
	if (f16) {
		/*
		 * gen_matmul_fp16: the same task as the i32 arm's except where
		 * f16 is named below. Every count is in channels, not padded to
		 * 32 (N is a multiple of 16), and the CBUF gives the weights
		 * every bank the input leaves.
		 */
		if (i32 || mm->stream || !rk3588_f16_fits(mm))
			return 0;
		i32 = 1;
		oc = mm->n;
		kernels = mm->n;
		data_entries = DIV_ROUND_UP(w * mm->k, 32);
	}
	if (w4) {
		/*
		 * The int32 program with int4 operands (struct rk3588_mm.w4):
		 * every count in channels, the byte counts halved, K % 128 and
		 * N % 64, one CBUF line w * k / 128 entries of 64 bytes.
		 */
		if (f16 || mm->k % RK3588_W4_KALIGN || mm->n % RK3588_W4_NALIGN)
			return 0;
		i32 = 1;
		oc = mm->n;
		kernels = mm->n;
		data_entries = w * mm->k / 128;
	}
	/*
	 * The field widths (registers.xml; rocket-userspace's emit_conv_task
	 * refuses the same): input width and height 11 bits in CNA_DATA_SIZE0,
	 * CBUF_CON1's data entries 14, FEATURE_GRAINS 10. A wide layout reaches
	 * the first two long before the CBUF says no, and a value that does
	 * not fit would be written masked, as some other shape.
	 */
	if (w > 0x7ff || h > 0x7ff || data_entries > 0x3fff || (i32 && h + 1 > 0x3ff))
		return 0;
	if (i32 && !f16 && !w4 && (mm->k % RK3588_I32_KALIGN || mm->n % 32))
		return 0;
	/* rkt_split_tasks: one task when the whole input fits beside the weights */
	if (!f16 && !fits_one_task(mm, mm->n))
		return 0;
	if (f16)
		in_banks = f16_fd;
	con0 = ((RK3588_CBUF_BANKS - in_banks) << 4) | in_banks;
	if (mm->data_reuse)
		con0 |= 1u << 12;               /* DATA_REUSE: see struct rk3588_mm */
	if (mm->weight_reuse)
		con0 |= 1u << 13;               /* WEIGHT_REUSE: see struct rk3588_mm */

	if (i32) {
		/* their FEATURE_GRAINS is the input height plus one */
		grains = h + 1;
		/* SURFACE_ADD, eight atoms a pixel for a 4-byte output */
		surfaces_per_row = w * h * 8;
		/* f16: fp32 out, four bytes a channel (theirs: dst_surf_stride * 4) */
		if (f16)
			surfaces_per_row = w * h * 4;
	} else {
		rk3588_out_cvt(mm, &scale, &shift);
	}

	if (!i32) {
		/* Mesa's prelude, before the S_POINTERs; it repeats all four later */
		EMIT(0x1040, con0);                     /* CNA_CBUF_CON0 */
		EMIT(0x1104, 0);                        /* CNA_DCOMP_REGNUM */
		EMIT(0x1100, 0);                        /* CNA_DCOMP_CTRL */
		EMIT(0x100c, 0);                        /* CNA_CONV_CON1 */
	}
	EMIT(0x4004, 0xe);                              /* DPU_S_POINTER: pp mode, both pp enables */
	EMIT(0x5004, 0xe);                              /* DPU_RDMA_RDMA_S_POINTER */
	/* CNA_CONV_CON1: PROC_PRECISION and IN_PRECISION fp16 (2) for f16, int4 (6) for w4 */
	EMIT(0x100c, f16 ? (2u << 7) | (2u << 4) : w4 ? (6u << 7) | (6u << 4) : 0);
	EMIT(0x1010, grains << 4);                      /* CNA_CONV_CON2 FEATURE_GRAINS */
	EMIT(0x1014, (1 << 3) | 1);                     /* CNA_CONV_CON3 strides */
	EMIT(0x1020, (w << 16) | h);                    /* CNA_DATA_SIZE0 */
	EMIT(0x1024, ((mm->k - 1) << 16) | ic);         /* CNA_DATA_SIZE1 */
	EMIT(0x1028, w);                                /* CNA_DATA_SIZE2 DATAOUT_WIDTH */
	EMIT(0x102c, w * h);                            /* CNA_DATA_SIZE3 DATAOUT_ATOMICS */
	/* CNA_WEIGHT_SIZE0, bytes; CNA_WEIGHT_SIZE1, bytes a kernel */
	EMIT(0x1030, f16 ? mm->k * 2 * kernels : w4 ? mm->k / 2 * kernels : ic * kernels);
	EMIT(0x1034, f16 ? mm->k * 2 : w4 ? mm->k / 2 : ic);
	EMIT(0x1038, (1 << 24) | (1 << 16) | kernels);  /* CNA_WEIGHT_SIZE2 */
	EMIT(0x1040, con0);                             /* CNA_CBUF_CON0 */
	EMIT(0x1044, data_entries);                     /* CNA_CBUF_CON1 */
	EMIT(0x104c, (1 << 3) | (1 << 1) | 1);          /* CNA_CVT_CON0 sign, type, bypass */
	EMIT(0x1050, 1 << 16);                          /* CNA_CVT_CON1..4 scale 1 */
	EMIT(0x1054, 1 << 16);
	EMIT(0x1058, 1 << 16);
	EMIT(0x105c, 1 << 16);
	EMIT(0x1060, 0);                                /* CNA_FC_CON0 */
	EMIT(0x1064, 0);                                /* CNA_FC_CON1 */
	EMIT(0x1068, 0);                                /* CNA_PAD_CON0 */
	EMIT(0x1070, mm->input_addr);                   /* CNA_FEATURE_DATA_ADDR */
	EMIT(0x1074, 0);                                /* CNA_FC_CON2 */
	EMIT(0x1078, (15 << 16) | 15);                  /* CNA_DMA_CON0 burst lengths */
	EMIT(0x107c, line_stride);                      /* CNA_DMA_CON1 */
	EMIT(0x1080, surf_stride);                      /* CNA_DMA_CON2 */
	EMIT(0x1084, (w << 16) | h);                    /* CNA_FC_DATA_SIZE0 */
	EMIT(0x1088, ic);                               /* CNA_FC_DATA_SIZE1 */
	EMIT(0x1100, 0);                                /* CNA_DCOMP_CTRL */
	EMIT(0x1104, 0);                                /* CNA_DCOMP_REGNUM */
	EMIT(0x1110, mm->weight_addr);                  /* CNA_DCOMP_ADDR0 */
	for (unsigned r = 0x1140; r <= 0x117c; r += 4)  /* CNA_DCOMP_AMOUNT0..15 */
		EMIT(r, 0);
	EMIT(0x1180, 0);                                /* CNA_CVT_CON5 */
	/* CNA_PAD_CON1, the value a border reads; i32 has no zero point */
	EMIT(0x1184, i32 ? 0 : (uint32_t)((int32_t)mm->input_zp - 0x80));

	/* CORE_MISC_CFG: rocket-userspace sets QD_EN only for fp16; w4 PROC int4
	 * with QD_EN, the value the vendor-driver project runs (unconfirmed) */
	EMIT(0x3010, f16 ? (2u << 8) | 1 : w4 ? (6u << 8) | 1 : i32 ? 0 : 1);
	EMIT(0x3014, ((h - 1) << 16) | (w - 1));        /* CORE_DATAOUT_SIZE_0 */
	EMIT(0x3018, oc - 1);                           /* CORE_DATAOUT_SIZE_1 */
	EMIT(0x301c, 0);                                /* CORE_CLIP_TRUNCATE */
	raw(&e, T_CORE, 0x3030, 0);

	EMIT(0x400c, (15 << 5) | (2 << 1));             /* DPU_FEATURE_MODE_CFG */
	/* DPU_DATA_FORMAT: OUT_PRECISION int32 (4); f16 fp32 out (5), fp16 in and proc (2);
	 * w4 int16 (1) or int32 out, int4 (6) in and proc */
	EMIT(0x4010, f16 ? (5u << 29) | (2u << 26) | 2
		   : w4 ? ((mm->w4_out32 ? 4u : 1u) << 29) | (6u << 26) | 6
		   : i32 ? 4u << 29 : 0);
	EMIT(0x4014, 0);                                /* DPU_OFFSET_PEND */
	EMIT(0x4020, mm->output_addr);                  /* DPU_DST_BASE_ADDR */
	EMIT(0x4024, out_surf_stride << 4);             /* DPU_DST_SURF_STRIDE */
	EMIT(0x4030, w - 1);                            /* DPU_DATA_CUBE_WIDTH */
	EMIT(0x4034, h - 1);                            /* DPU_DATA_CUBE_HEIGHT */
	EMIT(0x4038, 0);                                /* DPU_DATA_CUBE_NOTCH_ADDR */
	EMIT(0x403c, ((mm->n - 1) << 16) | (oc - 1));   /* DPU_DATA_CUBE_CHANNEL */
	/* (f16: oc is n, both fields n - 1, as theirs) */
	/* DPU_BS_CFG: the bias add for int8; for i32 every BS stage bypassed */
	EMIT(0x4040, i32 ? (1 << 6) | (1 << 4) | (1 << 1) | 1
			 : (2 << 16) | (1 << 8) | (1 << 6) | (1 << 4));
	EMIT(0x4044, 0);                                /* DPU_BS_ALU_CFG */
	EMIT(0x4048, 0);                                /* DPU_BS_MUL_CFG */
	EMIT(0x404c, 0);                                /* DPU_BS_RELUX_CMP_VALUE */
	/* DPU_BS_OW_CFG: SIZE_E 1 x3 for int8; 7 x3 and OD_BYPASS for i32 */
	EMIT(0x4050, f16 ? (3 << 8) | (3 << 5) | (3 << 2) | (1 << 1)
		   : i32 ? (7 << 8) | (7 << 5) | (7 << 2) | (1 << 1)
			 : (1 << 8) | (1 << 5) | (1 << 2));
	EMIT(0x4054, i32 ? 0 : (uint32_t)(0x80 - (int32_t)mm->weight_zp) & 0xffff); /* DPU_BS_OW_OP */
	EMIT(0x4058, oc - 1);                           /* DPU_WDMA_SIZE_0 */
	EMIT(0x405c, ((h - 1) << 16) | (w - 1));        /* DPU_WDMA_SIZE_1 */
	EMIT(0x4060, (1 << 6) | (1 << 4) | (1 << 1) | 1); /* DPU_BN_CFG, all bypassed */
	EMIT(0x4064, 0);
	EMIT(0x4068, 0);
	EMIT(0x406c, 0);
	EMIT(0x4070, (1 << 9) | (1 << 8) | (1 << 7) | (1 << 1) | 1); /* DPU_EW_CFG, bypassed */
	EMIT(0x4074, 0);                                /* DPU_EW_CVT_OFFSET_VALUE */
	EMIT(0x4078, 1);                                /* DPU_EW_CVT_SCALE_VALUE */
	EMIT(0x407c, 0);                                /* DPU_EW_RELUX_CMP_VALUE */
	/* DPU_OUT_CVT_*: the requantiser for int8, the identity for i32 */
	EMIT(0x4080, i32 ? 0 : (uint32_t)((int32_t)mm->output_zp - 0x80));
	EMIT(0x4084, i32 ? 1 : scale);
	EMIT(0x4088, shift - 1);
	for (unsigned r = 0x4090; r <= 0x40ac; r += 4)  /* DPU_EW_OP_VALUE_0..7 */
		EMIT(r, 0);
	EMIT(0x40c0, surfaces_per_row << 4);            /* DPU_SURFACE_ADD */
	raw(&e, T_DPU, 0x40c4, 0);
	for (unsigned r = 0x4100; r <= 0x412c; r += 4)  /* DPU_LUT_*, all zero */
		EMIT(r, 0);

	EMIT(0x500c, w - 1);                            /* RDMA_DATA_CUBE_WIDTH */
	EMIT(0x5010, h - 1);                            /* RDMA_DATA_CUBE_HEIGHT */
	EMIT(0x5014, oc - 1);                           /* RDMA_DATA_CUBE_CHANNEL */
	EMIT(0x5018, 0);                                /* RDMA_SRC_BASE_ADDR */
	EMIT(0x501c, i32 ? 0 : 1 << 1);                 /* RDMA_BRDMA_CFG: no bias read for i32 */
	EMIT(0x5020, i32 ? 0 : mm->bias_addr);          /* RDMA_BS_BASE_ADDR */
	EMIT(0x5028, 0);                                /* RDMA_NRDMA_CFG */
	EMIT(0x502c, 0);                                /* RDMA_BN_BASE_ADDR */
	EMIT(0x5034, 1);                                /* RDMA_ERDMA_CFG DISABLE */
	EMIT(0x5038, 0);                                /* RDMA_EW_BASE_ADDR */
	EMIT(0x5040, 0);                                /* RDMA_EW_SURF_STRIDE */
	EMIT(0x5044, (15 << 11) | (1 << 4));            /* RDMA_FEATURE_MODE_CFG */
	EMIT(0x5048, 0);                                /* RDMA_SRC_DMA_CFG */
	EMIT(0x504c, 0);                                /* RDMA_SURF_NOTCH */
	EMIT(0x5064, 0);                                /* RDMA_PAD_CFG */
	EMIT(0x5068, 0x01010101);                       /* RDMA_WEIGHT */
	EMIT(0x506c, 0);                                /* RDMA_EW_SURF_NOTCH */

	/*
	 * THE TAIL. One task, so no next-task address: Mesa writes a bare zero
	 * word where PC_BASE_ADDRESS would go, then PC_REGISTER_AMOUNTS, then
	 * the 0x0041 word the TRM asks for before op_en, then the broadcast
	 * enable on target 0x81. This is the form job.c records as WRONG on the
	 * RK3576 (job.c, "ENGAGE THE UNITS"). It is what Mesa runs here.
	 */
	word(&e, 0);
	EMIT(0x0014, 0);                                /* PC_REGISTER_AMOUNTS */
	word(&e, 0x0041000000000000ull);
	raw(&e, 0x81, 0x0008, (14 << 1) | 1);           /* PC_OPERATION_ENABLE */

	return e.n > max ? 0 : e.n;
}
