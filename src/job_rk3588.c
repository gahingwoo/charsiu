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
 *     negative below h = 4. Mesa stores that float into an unsigned, which is
 *     undefined in C and is 0 on aarch64. It is written as 0 here so the
 *     behaviour is the same on every compiler, and it is a suspect for the
 *     "height below four computes wrong" finding on this chip, not a fix.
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
	return ALIGN_UP(MAX(mm->n, 32u), 32u);
}

size_t rk3588_input_bytes(const struct rk3588_mm *mm)
{
	if (mm->w4)
		return (size_t)mm->w * mm->h * mm->k / 2;
	/* calc_raw_input_size: Mesa allocates twice the channel groups */
	return (size_t)mm->w * mm->h *
	       DIV_ROUND_UP(mm->k, RK3588_FEATURE_ATOM) * 2 * RK3588_FEATURE_ATOM;
}

size_t rk3588_output_bytes(const struct rk3588_mm *mm)
{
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

/* NC1HWC2, C2 = 16, signed: ((c1 * h + y) * w + x) * 16 + c2 */
void rk3588_pack_input(const struct rk3588_mm *mm, const uint8_t *A, uint8_t *out)
{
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
	size_t n = 0;

	for (unsigned o1 = 0; o1 < DIV_ROUND_UP(oc, RK3588_WEIGHT_ATOM); o1++)
		for (unsigned i1 = 0; i1 < ic1; i1++)
			for (unsigned o2 = 0; o2 < MIN(oc, (unsigned)RK3588_WEIGHT_ATOM); o2++)
				for (unsigned i2 = 0; i2 < ic2n; i2++) {
					unsigned o = o1 * RK3588_WEIGHT_ATOM + o2;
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

int rk3588_f16_fits(const struct rk3588_mm *mm)
{
	return mm->w == 1 && mm->h >= 4 && mm->h % 4 == 0 && mm->h <= 0x3fe &&
	       mm->k >= 32 && mm->k % 32 == 0 && mm->n >= 16 && mm->n % 16 == 0 &&
	       mm->k * 2 <= RK3588_CBUF_BANK_SIZE &&
	       f16_banks(mm->h, mm->k) <= RK3588_CBUF_BANKS - 1 &&
	       f16_banks(mm->h, mm->k) + f16_banks(mm->n, mm->k) <= RK3588_CBUF_BANKS;
}

size_t rk3588_f16_input_bytes(const struct rk3588_mm *mm)
{
	return (size_t)mm->h * mm->k * 2;
}

size_t rk3588_f16_weight_bytes(const struct rk3588_mm *mm)
{
	return (size_t)mm->n * mm->k * 2;
}

size_t rk3588_f16_output_bytes(const struct rk3588_mm *mm)
{
	return (size_t)mm->h * mm->n * sizeof(float);
}

/* their feature_data at W = 1, C2 = 8: ((c / 8) * H + y) * 8 + c % 8 */
void rk3588_pack_input_f16(const struct rk3588_mm *mm, const uint16_t *A, uint16_t *out)
{
	for (unsigned c = 0; c < mm->k; c++)
		for (unsigned y = 0; y < mm->h; y++)
			out[((size_t)(c / 8) * mm->h + y) * 8 + c % 8] = A[(size_t)y * mm->k + c];
}

/* their weight_fp16: (o / 16) * 16 K + (c / 32) * 512 + (o % 16) * 32 + c % 32 */
void rk3588_pack_weights_f16(const struct rk3588_mm *mm, const uint16_t *B, uint16_t *out)
{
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
		return DIV_ROUND_UP(mm->w * mm->h * mm->k, RK3588_CBUF_BANK_SIZE) +
		       mm->in_slack;
	return input_banks(mm) + mm->in_slack;
}

/* rkt_split_tasks' one-task case: the whole weight tile beside the input */
static int fits_whole(const struct rk3588_mm *mm, unsigned n)
{
	unsigned wb = weight_banks(mm, n);

	return wb + 1 < RK3588_CBUF_BANKS &&
	       data_banks(mm) <= RK3588_CBUF_BANKS - wb;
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
	    db > RK3588_CBUF_BANKS - 1)
		return 0;
	return RK3588_CBUF_BANKS - db >= rk3588_stream_weight_banks(mm->k) + 1;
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

size_t rk3588_emit_matmul(const struct rk3588_mm *mm, uint64_t *out, size_t max)
{
	struct em e = { out, max, 0 };
	unsigned w = mm->w, h = mm->h;
	unsigned ic = in_channels(mm), oc = out_channels(mm);
	unsigned kernels = ALIGN_UP(mm->n, 2);
	unsigned in_banks = data_banks(mm);
	int i32 = !!mm->out_i32, f16 = !!mm->f16, w4 = !!mm->w4;
	unsigned f16_fd = f16 ? f16_banks(h, mm->k) : 0;

	/* fill_task, 1x1, stride 1, no padding, input_channels_real > 1 */
	unsigned line_stride = w * RK3588_FEATURE_ATOM / 4;
	float surf_f = (float)line_stride * ((float)h / 4 - 1);
	unsigned surf_stride = surf_f > 0 ? (unsigned)surf_f : 0;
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
		/*
		 * rocket-userspace's feature_surf_stride: line * (h - 4) / 4,
		 * negative below four rows and written as a 28-bit two's
		 * complement. Mesa's truncating form (0 below four rows) agrees
		 * at every h % 4 == 0; they report this one exact at M 1..17.
		 */
		surf_stride = (uint32_t)((long)line_stride * ((long)h - 4) / 4) & 0x0fffffff;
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
