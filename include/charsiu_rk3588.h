// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 register stream, kept apart from the RK3576 one on purpose.
 *
 * WHY A SECOND EMITTER AND NOT A TABLE OF CONSTANTS. The two chips do not share
 * a register map. The RK3576 stream job.c builds was decoded against Mesa's
 * RK3588 registers.xml on a ROCK 5T (2026-11-18): 51 of its 143 writes land on
 * addresses the RK3588 does not have, and most of the rest land on a register
 * that means something else here -- 0x4044..0x40a8 carry clip bounds on the
 * RK3576 and BS_MUL_CFG, WDMA_SIZE and EW_CFG on this chip. Every job timed
 * out. So nothing in job.c is a starting point for this file, and nothing here
 * may be assumed to hold on the RK3576.
 *
 * PROVENANCE. Every value is Mesa's, from src/gallium/drivers/rocket
 * (rkt_regcmd.c, rkt_task.c, rkt_coefs.c and rkt_ml.c, Tomeu Vizoso, MIT), read
 * at mesa 0e9e108 (2026-11-18). That path runs MobileNet end to end on the
 * RK3588. It is int8 in and int8 out, through the DPU's requantiser, and that
 * is all this file claims until a board round says otherwise.
 *
 * A matmul goes in as a 1x1 convolution: an input cube of width w, height h
 * and K channels, N output channels, and the M = w * h rows of A are its
 * pixels, row r at (y, x) = (r / w, r % w).
 */
#ifndef CHARSIU_RK3588_H
#define CHARSIU_RK3588_H

#include <stddef.h>
#include <stdint.h>

#define RK3588_CBUF_BANKS            12
#define RK3588_CBUF_BANK_SIZE        32768
#define RK3588_CBUF_ENTRIES_PER_BANK 256
#define RK3588_CBUF_ENTRY_SIZE       (RK3588_CBUF_BANK_SIZE / RK3588_CBUF_ENTRIES_PER_BANK)
#define RK3588_FEATURE_ATOM          16
#define RK3588_WEIGHT_ATOM           32

struct rk3588_mm {
	unsigned w, h;          /* the input cube; M = w * h */
	unsigned k, n;

	/* uint8 zero points, the TFLite convention Mesa's path is written in */
	unsigned input_zp, weight_zp, output_zp;
	float input_scale, weight_scale, output_scale;

	uint32_t input_addr, weight_addr, bias_addr, output_addr;

	/*
	 * out_i32: THE RAW ACCUMULATOR, which is what charsiu's design reads:
	 * K is sliced and dequantised on the host, and neither is possible
	 * through a requantiser (it is not linear). The program is
	 * rocket-userspace's gen_gemm_int8 (npu_regcmd.c, MIT, see
	 * job_rk3588.c): DPU OUT_PRECISION int32, every BS/BN/EW stage and the
	 * bias bypassed, OUT_CVT identity, SIZE_E 7, SURFACE_ADD eight atoms a
	 * pixel, grains h + 1, the signed surface stride. The zero points, the
	 * scales and bias_addr are not used: the output is
	 * sum (A - 0x80) * (B - 0x80). K must be a multiple of 32 (pad it on
	 * the host, rk3588_pad_k).
	 *
	 * in_slack: input banks reserved past the input's own. rocket-userspace
	 * reserves one for int8 because the feature DMA "reads one bank past
	 * ceil(bytes/bank) at resonant tile geometries and garbles the tail
	 * rows". 0 is Mesa's split, which the int8 control runs.
	 */
	unsigned out_i32, in_slack;

	/*
	 * stream: one task may carry more output channels than the weight
	 * banks hold. The input stays resident and the CNA fetches the kernel
	 * groups through the weight banks it leaves, so a task covers up to
	 * RK3588_STREAM_NMAX channels instead of what fits beside the input.
	 * The register program is the same one (the CBUF split already gives
	 * the weights every bank the input does not take); only the shapes
	 * the emitter accepts grow. The rules are rocket-userspace's mm_cbuf
	 * (src/npu_regcmd.c, read at 12254e4) for int8: a kernel of at most
	 * one bank, and when the weights do not fit, weight banks of at least
	 * one 32-kernel atom (never fewer than two) plus one: "int8 at exactly
	 * the floor ran to the watchdog at (M 256, K 1120) and (M 200, K 1376)
	 * and was exact one bank above it". No WEIGHT_REUSE (never set here).
	 * They run it by default for int8 and report it bit-exact at 18 shapes
	 * (rocket_matmul.c, stream_on_geom); 4096 channels is the widest they
	 * measured.
	 */
	unsigned stream;

	/*
	 * f16: fp16 in, fp16 weights, the fp32 accumulator out. The program is
	 * rocket-userspace's gen_matmul_fp16 with fp32tofp16 = 0 and no
	 * K accumulation (src/npu_regcmd.c, read at 45b913a), held to it word
	 * for word by tools/rk3588_rku_diff.sh --f16. Their planner's rules
	 * (rocket_matmul_plan): w = 1, h = M a multiple of 4 ("M == 1 ...
	 * mis-computes on the HW height-1 conv geometry"), K a multiple of 32,
	 * N of 16, and input and weights both resident: ceil(M K 2 / bank) +
	 * ceil(N K 2 / bank) <= 12. The layouts are theirs: the input cube
	 * C2 = 8 halves, the weights (N/16, K/32, 16, 32), the output the
	 * C2 = 4 cube of fp32 (rk3588_unpack_output_i32 reads it, bits as they
	 * are). Not run on a board by charsiu yet.
	 */
	unsigned f16;

	/*
	 * data_reuse: CNA_CBUF_CON0 DATA_REUSE (bit 12). The CNA does not fetch
	 * the input again; it reads what the previous task on this core left in
	 * the data banks. Legal only when that task read the same input (same
	 * address, same cube, same data banks), which the caller knows and the
	 * emitter cannot. rocket-userspace carries the same bit
	 * (cna_desc.data_reuse); ggml-rocket reports +7% from it.
	 */
	unsigned data_reuse;

	/*
	 * weight_reuse: CNA_CBUF_CON0 WEIGHT_REUSE (bit 13). The weights'
	 * twin: legal only when the previous task on this core read the same
	 * weights (address, bytes, kernels) into the same weight banks and held
	 * them whole, not streamed. Two tasks that differ only in their input
	 * get the same split by in_slack.
	 */
	unsigned weight_reuse;

	/*
	 * w4: int4 activations against int4 weights, the raw accumulator out
	 * (the out_i32 program with three precision fields changed). NOT RUN
	 * ON A BOARD YET. What it rests on, and from where:
	 *
	 *   - CNA_CONV_CON1 IN_PRECISION and PROC_PRECISION, CORE_MISC_CFG
	 *     PROC_PRECISION and DPU_DATA_FORMAT IN/PROC_PRECISION: value 6 is
	 *     int4 (RK3588 TRM part 1, the RKNN_cna_conv_con1, core_misc_cfg
	 *     and dpu_data_format field tables). DPU OUT_PRECISION 1 is int16,
	 *     4 int32 (same table). The bit positions are registers.xml's.
	 *   - the 16-byte atom holds 32 int4 values, so the input cube is the
	 *     int8 one at half the bytes, C2 = 32 values; the weights go in
	 *     groups of 64 kernels, (N/64, K/32, 64, 16 bytes), the same
	 *     1024 bytes a 32 x 32 int8 group is; value 2i of a 16-byte atom in
	 *     the HIGH nibble of byte i. These three, and the int16 output cube
	 *     (C2 = 8), were read from an AGPL project that runs this mode on
	 *     the vendor driver (happyme531/rknpu2_matmul_open); no code or
	 *     table of theirs is here, and NONE of the three is confirmed by
	 *     anything charsiu has run. w4_nib_lo (packers only) writes the
	 *     other order: bit 0 for the input, bit 1 for the weights. The
	 *     same swap on both sides cancels in every dot product, so only a
	 *     MIXED setting (1 or 2) can tell the chip's two orders apart.
	 *   - the TRM's CNA_CBUF_CON1 DATA_ENTRIES is "entries for one feature
	 *     map row"; the int8 programs give w * k / 64 at K % 64 == 0, so
	 *     this arm writes w * (k / 2) / 64 and asks K % 128 == 0, where
	 *     every per-pixel or per-row rounding of that count agrees.
	 *
	 * The arithmetic: an int8 activation a in [-128, 127] is
	 * 16 * hi + (lo + 8) with hi = floor(a / 16) and lo = (a mod 16) - 8,
	 * both in [-8, 7]. So a w8 activation row becomes two int4 rows and
	 *   sum w a = 16 sum w hi + sum w lo + 8 sum w,
	 * the last term a constant of the weights (rk3588_w4_split).
	 *
	 * w4_out32 asks the DPU for int32 instead of int16. Whether the int4
	 * accumulator itself is wider than 16 bits is unknown: with int16 out
	 * a K slice must be one whose partial sums are certified to fit
	 * (rk3588_w4_bound_ok), and the board probe asks whether int32 out
	 * lifts that.
	 */
	unsigned w4, w4_out32, w4_nib_lo;

	/*
	 * rk356x: the RK3566/RK3568 NPU (one core, 8 CBUF banks), the int8
	 * and out_i32 arms only. Its register program is Mesa's RK356x one
	 * (the rk356x-teflon branch, run on a TaishanPi 1M through Teflon:
	 * MobileNetV1 top-5 equal to the CPU), and its memory layouts differ
	 * from the RK3588's: feature maps have 8 channels a surface, surfaces
	 * padded to 4 pixels; weight atoms hold 16 kernels by 32 channels;
	 * output channels are padded to 16. job_rk3588.c says where each
	 * difference was found.
	 */
	unsigned rk356x;

	/*
	 * rk356x_out_f16: the int8 program with a 16-bit float output (DPU
	 * DATA_FORMAT out precision fp16, in and proc int8), the vendor
	 * rk3566 compiler's int8-convolution fp16-out words: BS core
	 * bypassed (so no bias), BS_OW_CFG SIZE_E 3, SURFACE_ADD four
	 * surfaces. The accumulator goes through OUT_CVT (offset 0, scale 1,
	 * shift rk356x_out_shift) and comes out in the fp16 program's layout
	 * (rk356x_unpack_output_f16). The K=256 control is exact on a
	 * TaishanPi 1M (r542); other shapes not yet run.
	 */
	unsigned rk356x_out_f16, rk356x_out_shift;
};

#define RK356X_CBUF_BANKS   8
#define RK356X_FEATURE_C2   8   /* channels a surface */
#define RK356X_WEIGHT_KG    16  /* kernels a weight atom */
/* the int32 cube: RK356X_I32_C2 int32 a surface (job_rk3588.c, THE RK356x int32 CUBE) */
#define RK356X_I32_C2       4

/* K a multiple of this, N of 64, for the w4 arm */
#define RK3588_W4_KALIGN 128
#define RK3588_W4_NALIGN 64

#define RK3588_STREAM_NMAX 4096u

/* the weight banks a streamed task of K channels needs, before the one extra */
unsigned rk3588_stream_weight_banks(unsigned k);

size_t rk3588_input_bytes(const struct rk3588_mm *mm);
size_t rk3588_weight_bytes(const struct rk3588_mm *mm);
size_t rk3588_bias_bytes(const struct rk3588_mm *mm);
size_t rk3588_output_bytes(const struct rk3588_mm *mm);

/* A is M x K uint8, row major. B is N x K uint8, one row per output channel. */
void rk3588_pack_input(const struct rk3588_mm *mm, const uint8_t *A, uint8_t *out);
void rk3588_pack_weights(const struct rk3588_mm *mm, const uint8_t *B, uint8_t *out);
/*
 * rk3588_pack_weights' bytes for n = 32, k = kp (a multiple of 32), B the
 * int8 codes + 0x80 with zero codes in the padding: one group of 32 rows of a
 * K slice (columns k0 .. k0 + kw, padded to kp), written as memcpys.
 */
void rk3588_pack_group(const int8_t *q, size_t stride, unsigned nrows,
		       unsigned k0, unsigned kw, unsigned kp, uint8_t *dst);
/* bias is N int32 in the accumulator's units, or NULL for none */
void rk3588_fill_bias(const struct rk3588_mm *mm, const uint8_t *B,
		      const int32_t *bias, int32_t *out);
/* C is M x N uint8 */
void rk3588_unpack_output(const struct rk3588_mm *mm, const uint8_t *raw, uint8_t *C);
/* out_i32: C is M x N int32, from the C2 = 4 int32 cube */
void rk3588_unpack_output_i32(const struct rk3588_mm *mm, const int32_t *raw, int32_t *C);

/* f16: A is M x K fp16 bits, B is N x K fp16 bits, both row major */
size_t rk3588_f16_input_bytes(const struct rk3588_mm *mm);
size_t rk3588_f16_weight_bytes(const struct rk3588_mm *mm);
size_t rk3588_f16_output_bytes(const struct rk3588_mm *mm);
int rk3588_f16_fits(const struct rk3588_mm *mm);
void rk3588_pack_input_f16(const struct rk3588_mm *mm, const uint16_t *A, uint16_t *out);
void rk3588_pack_weights_f16(const struct rk3588_mm *mm, const uint16_t *B, uint16_t *out);
/* rk356x f16: the fp16 output cube into M x N halves */
void rk356x_unpack_output_f16(const struct rk3588_mm *mm, const uint16_t *raw, uint16_t *C);

/* rows x k into rows x kp (kp >= k), the new columns `fill`: 0x80 is zero */
void rk3588_pad_k(const uint8_t *src, unsigned rows, unsigned k, unsigned kp,
		  uint8_t fill, uint8_t *dst);
#define RK3588_I32_KALIGN 32

/*
 * The w4 arm's host side. Codes are int8 values in [-8, 7], row major:
 * A is M x K (M = w * h, the split rows), B is N x K.
 */
void rk3588_w4_pack_input(const struct rk3588_mm *mm, const int8_t *A, size_t lda,
			  uint8_t *out);
void rk3588_w4_pack_weights(const struct rk3588_mm *mm, const int8_t *B, size_t ldb,
			    uint8_t *out);
/* the int16 (or, w4_out32, int32) cube into M x N int32 */
void rk3588_w4_unpack_output(const struct rk3588_mm *mm, const void *raw, int32_t *C);
/* rows int8 activation rows of k into 2 * rows int4 rows: 2r = hi, 2r + 1 = lo */
void rk3588_w4_split(const int8_t *a, unsigned rows, unsigned k, int8_t *dst);
/*
 * 1 when no int4 input can take sum w x outside int16 for this kernel of k
 * codes, x in [-8, 7]: the largest is 7 sum(w > 0) w - 8 sum(w < 0) w, the
 * smallest -8 sum(w > 0) w + 7 sum(w < 0) w.
 */
int rk3588_w4_bound_ok(const int8_t *w, unsigned k);

/* the requantiser's two fields, exposed so a test can model it */
void rk3588_out_cvt(const struct rk3588_mm *mm, unsigned *scale, unsigned *shift);

/* CNA_DMA_CON2 for a w x h input cube, 28-bit two's complement */
uint32_t rk3588_surf_stride(unsigned w, unsigned h);

/* 0 if the shape does not fit one task; rk3588_plan_tiles splits it over N */
size_t rk3588_emit_matmul(const struct rk3588_mm *mm, uint64_t *out, size_t max);

/*
 * N TILING. A projection at an LLM's width does not fit the CBUF in one task
 * (K = 2048 fits about 144 output channels beside its input), so it is cut
 * into tiles of output channels, each its own complete stream.
 *
 * A tile's width is a multiple of 32, which is the unit the DPU writes in, so
 * tile t's output is exactly channel groups n0/16 .. and every tile writes
 * into the ONE output buffer at its own offset with nothing to stitch. Its
 * bias is the full bias array at n0. Its weights are packed on their own, at
 * woff in one weight buffer.
 */
struct rk3588_tile {
	unsigned n0, n;
	size_t woff;
};

/* the widest tile that fits one task, a multiple of 32; 0 if none does */
unsigned rk3588_max_tile_n(const struct rk3588_mm *mm);

/*
 * Cut mm into tiles of at most nt channels (nt = 0 means rk3588_max_tile_n).
 * Returns the tile count, 0 if nt does not fit or more than max are needed.
 * *wbytes is the weight buffer the tiles need.
 */
unsigned rk3588_plan_tiles(const struct rk3588_mm *mm, unsigned nt,
			   struct rk3588_tile *t, unsigned max, size_t *wbytes);

/* the one-task problem tile t is, addresses already offset */
void rk3588_tile_mm(const struct rk3588_mm *mm, const struct rk3588_tile *t,
		    struct rk3588_mm *sub);

/* every tile's weights, each at its woff */
void rk3588_pack_weights_tiled(const struct rk3588_mm *mm,
			       const struct rk3588_tile *t, unsigned tiles,
			       const uint8_t *B, uint8_t *out);

#endif
