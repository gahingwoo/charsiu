/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
#ifndef CHARSIU_H
#define CHARSIU_H

/*
 * THE COMMIT THE BINARY WAS BUILT FROM, compiled in by the Makefile. A
 * board binary is copied to a name like /root/charsiu_run_win and /opt/charsiu
 * is not a checkout, so nothing on the board can otherwise say which version
 * produced a number. "unknown" is what a build outside the tree gets, and it
 * is deliberately ugly in a log.
 */
#ifndef CHARSIU_BUILD
#define CHARSIU_BUILD "unknown"
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * A matmul on this NPU is a 1x1 convolution. C[M,N] = A[M,K] . B[N,K]^T with
 *
 *   K   the contraction axis      -> the convolution's INPUT channels
 *   N   the output axis           -> its OUTPUT channels, one 1x1 filter each
 *   M   the rows                  -> the spatial HEIGHT of a 1 column image
 *
 * M is the height rather than the width on purpose. The RK3576 measures a row's
 * CBUF cost per column, so a 1 column image of M rows is the arrangement whose
 * cost does not grow with M beyond the rows themselves, and it is the shape the
 * vendor's own LLM dispatches use.
 */
enum charsiu_dtype {
	CHARSIU_INT8,
	CHARSIU_INT4,
	CHARSIU_FP16,
};

/* The feature atom: how many channels share one 16 byte unit of a column. */
static inline unsigned charsiu_feature_atom(enum charsiu_dtype dt)
{
	switch (dt) {
	case CHARSIU_INT4: return 32;
	case CHARSIU_INT8: return 16;
	default:           return 8;   /* every 2 byte type */
	}
}

/*
 * THE K THE HARDWARE ACTUALLY READS, which is K rounded UP to the feature atom.
 *
 * Round 195 swept K across the boundary at N = 64, int8, and the line is at 16
 * and not at 32:
 *
 *   16, 32, 48, 64, 96   byte exact
 *   31, 33, 40, 63, 65   not, and 40 is a multiple of 8 so it is not 8 either
 *
 * 16 is the int8 feature atom. The input packer already pads to it: it memsets
 * the whole surface to the zero point first, so the tail of the last atom
 * contributes nothing. The WEIGHT packer did not, it cut the last k group short
 * at the real K, so the two sides disagreed about where every group after the
 * first begins.
 *
 * Padding costs nothing arithmetically: the padded inputs sit at the zero point
 * and the padded weights at theirs, so their products are zero. It costs a
 * little buffer.
 *
 * CHARSIU_NO_KALIGN restores the old behaviour, which is the control.
 */
static inline unsigned charsiu_k_padded(unsigned k, enum charsiu_dtype adt)
{
	unsigned atom = charsiu_feature_atom(adt);

	return (k + atom - 1) / atom * atom;
}

/* The weight tile: the buffer is [N/ng][K/kg][N%ng][K%kg], cut short at the
 * edges rather than padded. Established against the vendor's own compiler at
 * 64 by 64, 64 by 34, 64 by 56 and 48 by 40 for the int8 case, and CONFIRMED
 * directly on the hardware by a sparse map: one live byte at a time gives
 * n = byte / 32 and k = byte % 32 on all 512 probes of a 64 by 64 buffer.
 * The int4 numbers below are not confirmed and are known to be wrong. */
static inline unsigned charsiu_weight_ngroup(enum charsiu_dtype dt)
{
	switch (dt) {
	/*
	 * 32 here is NOT confirmed. Round 167's argument for it, that low
	 * nibbles live and high nibbles live give the identical output, was
	 * withdrawn in round 171: a full buffer fill cannot distinguish one
	 * permutation from another. A sparse map does show 32 channels in the
	 * first block, at 8 bytes each, but their group stride is 512 where
	 * everything else about the tile predicts 1024, so the grouping is not
	 * understood.
	 */
	case CHARSIU_INT4: return 32;
	case CHARSIU_INT8: return 32;
	default:           return 16;
	}
}

static inline unsigned charsiu_weight_kgroup(enum charsiu_dtype dt)
{
	/*
	 * 64 for int4 is WRONG and known to be. Round 168's argument for it was
	 * withdrawn with round 167's, and a sparse map since measures the int4
	 * row at 8 bytes against int8's 32 at the same K, so the hardware's k
	 * group is 16 weights and not 64. It is left as it is because the rest
	 * of the tile is not understood either and a half corrected layout would
	 * be harder to reason about than a wholly wrong one.
	 */
	return dt == CHARSIU_INT4 ? 64 : 32;
}

/*
 * The weight and the activation dtype are SEPARATE. The vendor's own model is
 * named w4a16 and means it: 4 bit weights against 16 bit activations. Reading
 * that as one dtype puts the feature atom at 32 instead of 8 and the input
 * surface stride out by a factor of four, which is how it was caught: the
 * vendor's 0x1028 carries 128 for a K of 4096 and only an atom of 8 gives that.
 */
struct charsiu_matmul {
	unsigned m;                  /* rows of A, and of C */
	unsigned k;                  /* the contraction axis */
	unsigned n;                  /* output channels */
	enum charsiu_dtype wdtype;   /* the weights */
	enum charsiu_dtype adtype;   /* the activations, and the input surface */
};

/*
 * Emit the register command stream for one matmul.
 *
 * Writes at most `max` little-endian u64 entries, each
 *
 *     [63:48] target   [47:16] value   [15:0] register
 *
 * and returns how many it wrote, or 0 if `max` is too small. Addresses are left
 * at zero: they are patched in at submit time, and a stream with none in it is
 * directly comparable against one read out of a vendor model file.
 */
/*
 * Rewrite the weight address inside an emitted stream, which is the only word
 * that differs between two dispatches of one shape over different KV surfaces.
 * Returns how many words changed; a caller that does not get exactly one
 * should emit from scratch. tests/patch_waddr.c requires the result to be
 * byte-identical to emitting with that address in the first place.
 */
unsigned charsiu_patch_weight_addr(uint64_t *stream, size_t n, uint32_t addr);

size_t charsiu_emit_matmul(const struct charsiu_matmul *mm,
			   uint64_t *out, size_t max);

/*
 * Pack B[N][K] row major into the NPU's weight tile order, for `dtype`.
 * `dst` must hold charsiu_weight_bytes(mm) bytes.
 */
/*
 * Pack A[M][K] row major into [K/atom][M][atom], biased by -0x80. `dst_size` is
 * the whole buffer, which is filled with the biased zero point first because
 * the CBUF reads past what a matmul writes.
 */
void charsiu_pack_input(const struct charsiu_matmul *mm, const uint8_t *src,
			uint8_t *dst, size_t dst_size, uint8_t input_zero_point);

/* one range of output channels, no memset: the caller zeroes once */
void charsiu_pack_weights_rows(const struct charsiu_matmul *mm,
			       const uint8_t *src, uint8_t *dst,
			       unsigned n0, unsigned nrows);

void charsiu_pack_weights(const struct charsiu_matmul *mm,
			  const uint8_t *src, uint8_t *dst);

/*
 * fp16 WEIGHTS, which is the precision the vendor runs attention in.
 *
 * THE LAYOUT IS THE ONE THING THE VENDOR'S FILE CANNOT SETTLE. Its size
 * registers are exact and dense -- 0x101c = ic*oc*2, 0x1020 = ic*2, both the
 * true byte count over all 8308 dispatches that write them -- but a grouping
 * does not change a total, so the byte ORDER inside a kernel is invisible from
 * outside. the vendor-dispatch notes (git history) has the whole read.
 *
 * So this takes the layout as an argument instead of picking one, and the
 * board decides. `src` is B[n][k] row major, float; `dst` holds
 * charsiu_weight_bytes(mm) bytes.
 *
 *   CHARSIU_W16_DENSE   kernel n is ic contiguous halves at n*k
 *   CHARSIU_W16_ATOM    the activation packer's shape, [k/8][n][8]
 *   CHARSIU_W16_GROUP   int8's ngroup/kgroup tiling with 2 byte elements
 *
 * THE BOARD SAID **GROUP**, 2026-09-05: ngroup 16, kgroup 32, two byte
 * elements, which is exactly what charsiu_weight_ngroup() and
 * charsiu_weight_kgroup() already return for fp16 by inheriting int8's
 * numbers. The inherited guess was right.
 *
 * npu_fp16_test --holes at K=64 N=64: every weight 1.0 except one, A[k] = 2^k,
 * so the channel that comes back missing a bit names both halves of the hole.
 * 1024 points, every channel, k = 0..15:
 *
 *     CHARSIU_W16_GROUP     0 exceptions of 1024
 *     CHARSIU_W16_DENSE   960 exceptions of 1024
 *
 * The base slot of channel n is 1024 * (n / 16) + 32 * (n % 16), and k runs
 * contiguously from it.
 *
 * AND I PUBLISHED "DENSE, MEASURED THREE TIMES" BEFORE THIS. Every earlier
 * reading was taken at K=16 N=8, and AT THAT SHAPE THE TWO LAYOUTS ARE
 * IDENTICAL IN ALL 128 CELLS: ngroup 16 exceeds N=8 and kgroup 32 exceeds
 * K=16, so the grouping degenerates to 16n + k, which is also what dense
 * gives. Sixty-two points, five runs, two instruments with nothing in common,
 * all agreeing -- and all of them blind to the question by construction.
 *
 * That shape was chosen because it was small. It also wedges the NPU after two
 * jobs (see the note at the top of npu_fp16_test.c), which is what made the
 * probes look unreliable for an evening. One bad choice of shape produced a
 * wrong answer AND the noise that hid it.
 *
 * A LAYOUT PROBE MUST RUN WHERE THE CANDIDATES DIFFER. Check that first, on
 * a desk, before spending a board round: tests/pack_f16w.c can compare two
 * layouts for any shape without hardware.
 */
enum charsiu_w16_layout {
	CHARSIU_W16_DENSE,
	CHARSIU_W16_ATOM,
	CHARSIU_W16_GROUP,
	CHARSIU_W16_NLAYOUT,
};

void charsiu_pack_weights_f16(const struct charsiu_matmul *mm,
			      const float *src, uint8_t *dst, size_t dst_size,
			      enum charsiu_w16_layout layout);

/* where element (n, k) lands under `layout`, in BYTES; SIZE_MAX if outside */
size_t charsiu_w16_offset(const struct charsiu_matmul *mm, unsigned n,
			  unsigned k, enum charsiu_w16_layout layout);

/*
 * The same for a ONE BYTE weight, which is the layout charsiu_pack_weights has
 * written for int8 since round 139 -- the GROUP tiling with ng = 32 rather
 * than fp16's 16. Byte offsets, SIZE_MAX if outside.
 *
 * THE ng DIFFERENCE IS THE TRAP. An fp16 KV surface is appended along n and
 * may be run at any multiple of 16 because the offset stops depending on n
 * once every group is full. The int8 one has that property at a multiple of
 * 32, and running it at a multiple of 16 that is not one of 32 reads a
 * different permutation of the same bytes -- a plausible wrong answer with
 * nothing reporting an error.
 */
size_t charsiu_w8_offset(const struct charsiu_matmul *mm, unsigned n,
			 unsigned k);

unsigned charsiu_k_eff(const struct charsiu_matmul *mm);
int charsiu_w4_paired(const struct charsiu_matmul *mm);
int charsiu_cbuf_window(void);
size_t charsiu_weight_bytes(const struct charsiu_matmul *mm);

/* The 64 byte units one row of A occupies in the CBUF. A column costs
 * DIV_ROUND_UP(K, 16) atoms of 16 bytes, four to a unit, except that a last
 * unit holding exactly three atoms does not pack and costs a whole unit. */
/*
 * What the hardware actually treats the activation as. int4 weights consume it
 * as 16 bits whatever the stream asks for; round 178 measured the pairing as
 * k_hardware = 2 * k_ours + 1, which is a 16 bit element read out of an 8 bit
 * buffer. The atom, the surface stride and the packing all have to come from
 * this one place or they describe different buffers.
 */
enum charsiu_dtype charsiu_effective_adtype(const struct charsiu_matmul *mm);

/* An IEEE half, for building fp16 activations. The DPU already needed one for
 * the coefficient buffer's scale table; this is the same conversion exposed,
 * because int4 weights consume the activation as a 16 bit float and a runtime
 * has to be able to produce one. */
uint16_t charsiu_float_to_half(float f);
float charsiu_half_to_float(uint16_t h);

/*
 * THE SAME CONVERSION, INLINE, for the loops that do millions of them.
 *
 * Packing a group's activations is 262 thousand conversions at 32 ops and the
 * board measured 1.69 ms of it -- a call into another translation unit per
 * element, and the call is a good part of the cost. This is the definition and
 * charsiu_float_to_half is a one line wrapper around it, so the two cannot
 * drift into two conversions: it truncates the mantissa and flushes subnormals
 * to zero, which is what every fp16 buffer this project has ever checked
 * against the hardware was built with.
 */
static inline uint16_t charsiu_f2h(float f)
{
	union { float f; uint32_t u; } v;
	uint32_t sign, man;
	int32_t exp;

	v.f = f;
	sign = (v.u >> 16) & 0x8000;
	exp = (int32_t)((v.u >> 23) & 0xff) - 127 + 15;
	man = v.u & 0x7fffff;
	if (exp <= 0)
		return (uint16_t)sign;
	if (exp >= 0x1f)
		return (uint16_t)(sign | 0x7c00);
	return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

/*
 * A RUN OF THEM, AND THE SCALAR LOOP IS FOURTEEN INSTRUCTIONS AN ELEMENT.
 *
 * Packing a group's activations is where an fp16 attention layer spends its
 * CPU time, and the run is long: the VALUES matmul contracts over k = the
 * whole context length, so one head of one chunk is m * kv elements and a
 * 32 head group at m = 80, kv = 1024 is 2.6 MILLION conversions. gcc does not
 * vectorise the loop at -O2 -- the two branches stop it -- so `objdump` shows
 * ubfx/sub/lsr/and/cmp/orr/orr/cmp/orr/and/strh once per float, which the
 * board reads as about 2.8 ns an element.
 *
 * THIS IS NOT vcvt_f16_f32. The hardware instruction rounds to nearest even
 * and keeps subnormals; charsiu_f2h TRUNCATES and flushes them, and every fp16
 * buffer this project has checked against the NPU was built that way. So the
 * vector form is the same INTEGER arithmetic done four lanes at a time, not
 * the native convert -- the two disagree on the low mantissa bit of most
 * inputs, and swapping them would silently move every number the NPU sees.
 * tests/pack_f16run.c walks all 2^32 float bit patterns against charsiu_f2h.
 */
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>

/*
 * THIS WAS ALREADY IN THE TREE, as a file static `charsiu_vhalf` in
 * regcmd.c, twenty lines above the prefill pack it was written for -- and a
 * second one got written here before anyone looked. It is the same arithmetic
 * to the bit; the two differed only in which of the two selects came last,
 * which cannot matter because exp cannot be both <= 0 and >= 0x1f. regcmd.c
 * calls this one now, so there is one vector converter beside the one scalar
 * definition, which is what the paragraph above claims.
 */
static inline uint16x4_t charsiu_f2h_x4(float32x4_t x)
{
	uint32x4_t u = vreinterpretq_u32_f32(x);
	uint32x4_t sign = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x8000));
	int32x4_t  exp  = vsubq_s32(vreinterpretq_s32_u32(
					vandq_u32(vshrq_n_u32(u, 23),
						  vdupq_n_u32(0xff))),
				    vdupq_n_s32(127 - 15));
	uint32x4_t man  = vshrq_n_u32(vandq_u32(u, vdupq_n_u32(0x7fffff)), 13);
	uint32x4_t norm = vorrq_u32(sign,
			  vorrq_u32(vreinterpretq_u32_s32(vshlq_n_s32(exp, 10)),
				    man));
	uint32x4_t inf  = vorrq_u32(sign, vdupq_n_u32(0x7c00));
	uint32x4_t r;

	/* the two branches, as selects: exp <= 0 flushes, exp >= 0x1f
	 * saturates, and the flush wins because it is tested first */
	r = vbslq_u32(vcgeq_s32(exp, vdupq_n_s32(0x1f)), inf, norm);
	r = vbslq_u32(vcleq_s32(exp, vdupq_n_s32(0)), sign, r);
	return vmovn_u32(r);
}

/*
 * EIGHT AT A TIME, AND THE HARDWARE CONVERT AFTER ALL -- on an input it can
 * only get right.
 *
 * The paragraph above is why vcvt_f16_f32 cannot replace charsiu_f2h: it
 * rounds, keeps subnormals and turns overflow into the largest finite half
 * where charsiu_f2h truncates, flushes and saturates to infinity. All three
 * differences live in places this can mask:
 *
 *   - CLEAR THE 13 MANTISSA BITS A HALF DOES NOT HAVE FIRST. In the half's
 *     normal range the float is then exactly representable, so the convert
 *     has nothing to round and returns charsiu_f2h's truncation in every
 *     rounding mode.
 *   - |x| < 2^-14 (0x38800000) is charsiu_f2h's `exp <= 0`: the sign alone.
 *   - |x| >= 2^16 (0x47800000), infinities and NaNs included, is its
 *     `exp >= 0x1f`: sign | 0x7c00. The two masks cannot both be set.
 *
 * On the board's A72 the integer form is the packer's compute bound, 1.34
 * GB/s of halves out of a hot cache on one core; this is about half the
 * vector operations. tests/pack2.c walks all 2^32 float bit patterns against
 * charsiu_f2h_x4. aarch64 only: the half vector types are not in armv7's NEON.
 */
#if defined(__aarch64__)
static inline uint16x8_t charsiu_f2h_x8(const float *p)
{
	const uint32x4_t tm = vdupq_n_u32(0xffffe000u);
	const uint32x4_t am = vdupq_n_u32(0x7fffffffu);
	uint32x4_t ua = vreinterpretq_u32_f32(vld1q_f32(p));
	uint32x4_t ub = vreinterpretq_u32_f32(vld1q_f32(p + 4));
	float16x8_t h = vcvt_high_f16_f32(
		vcvt_f16_f32(vreinterpretq_f32_u32(vandq_u32(ua, tm))),
		vreinterpretq_f32_u32(vandq_u32(ub, tm)));
	uint32x4_t aa = vandq_u32(ua, am), ab = vandq_u32(ub, am);
	uint16x8_t sm = vuzp1q_u16(
		vreinterpretq_u16_u32(vcltq_u32(aa, vdupq_n_u32(0x38800000u))),
		vreinterpretq_u16_u32(vcltq_u32(ab, vdupq_n_u32(0x38800000u))));
	uint16x8_t bg = vuzp1q_u16(
		vreinterpretq_u16_u32(vcgeq_u32(aa, vdupq_n_u32(0x47800000u))),
		vreinterpretq_u16_u32(vcgeq_u32(ab, vdupq_n_u32(0x47800000u))));
	uint16x8_t r = vreinterpretq_u16_f16(h);
	uint16x8_t sg = vandq_u16(r, vdupq_n_u16(0x8000));

	r = vbslq_u16(bg, vorrq_u16(sg, vdupq_n_u16(0x7c00)), r);
	return vbslq_u16(sm, sg, r);
}
#else
static inline uint16x8_t charsiu_f2h_x8(const float *p)
{
	return vcombine_u16(charsiu_f2h_x4(vld1q_f32(p)),
			    charsiu_f2h_x4(vld1q_f32(p + 4)));
}
#endif

static inline void charsiu_f2h_run(uint16_t *d, const float *x, size_t n)
{
	size_t e = 0;

	for (; e + 8 <= n; e += 8)
		vst1q_u16(d + e,
			  vcombine_u16(charsiu_f2h_x4(vld1q_f32(x + e)),
				       charsiu_f2h_x4(vld1q_f32(x + e + 4))));
	for (; e < n; e++)
		d[e] = charsiu_f2h(x[e]);
}

/*
 * The same run, scaled on the way. A softmax that normalises in place and then
 * converts walks its scratch twice; this is the two loops as one, and it is
 * bit identical because a float32 multiply stored and reloaded is the same
 * float32 multiply.
 */
static inline void charsiu_f2h_scale_run(uint16_t *d, const float *x, size_t n,
					 float sc)
{
	float32x4_t v = vdupq_n_f32(sc);
	size_t e = 0;

	for (; e + 8 <= n; e += 8)
		vst1q_u16(d + e,
			  vcombine_u16(charsiu_f2h_x4(
					       vmulq_f32(vld1q_f32(x + e), v)),
				       charsiu_f2h_x4(
					       vmulq_f32(vld1q_f32(x + e + 4),
							 v))));
	for (; e < n; e++)
		d[e] = charsiu_f2h(x[e] * sc);
}
#else
static inline void charsiu_f2h_run(uint16_t *d, const float *x, size_t n)
{
	for (size_t e = 0; e < n; e++)
		d[e] = charsiu_f2h(x[e]);
}

static inline void charsiu_f2h_scale_run(uint16_t *d, const float *x, size_t n,
					 float sc)
{
	for (size_t e = 0; e < n; e++)
		d[e] = charsiu_f2h(x[e] * sc);
}
#endif

/*
 * ONE POSITION OF A KV CACHE, straight into the buffer the hardware reads.
 *
 * These are the only two writes attention needs, and they exist here rather
 * than in the runtime so the layout law lives in one file. Both take the run
 * bases from charsiu_w16_offset itself and only assume that a run is
 * contiguous (K) or evenly strided (V); tests/pack_f16w.c checks both against
 * the per element definition on every shape.
 *
 *   krow: the scores matmul reads a (k = head_dim, n = positions) weight, so a
 *         position is an OUTPUT CHANNEL and its head_dim values are a row.
 *   vcol: the values matmul reads a (k = positions, n = head_dim) weight, so a
 *         position is one element of every output channel: a column.
 *
 * dst is the whole buffer. Appending along positions is safe for krow while
 * every group of 16 is full; vcol's k cannot grow, so its buffer is allocated
 * at the context length and the matmul always runs there.
 */
void charsiu_fp16_pack_krow(void *dst, unsigned hd, unsigned nk, unsigned pos,
			    const float *k);
/* the same packing at a longer reduction extent, by block copy; 0 or -1 */
int charsiu_fp16_regrow_vcols(void *dst, unsigned kv_new, const void *src,
			      unsigned kv_old, unsigned hd, unsigned live);
void charsiu_fp16_pack_vcol(void *dst, unsigned kv, unsigned hd, unsigned pos,
			    const float *v);

/* Pack A[M][K] as real fp16, which is what int4 weights consume. No zero point:
 * a float carries its own sign, so pass the dequantised values. */
void charsiu_pack_input_f16(const struct charsiu_matmul *mm, const float *src,
			    uint8_t *dst, size_t dst_size);
/* the same, reading rows of `src` that are src_stride floats apart: a K slice
 * can be packed out of the caller's own matrix without a gather into scratch */
/*
 * The batched activation packer, split by GROUPS of 8 k so a pool can have it.
 * ngroups returns 0 when the shape does not take the vector path, and the
 * caller then uses the whole buffer entry below. edges does the tail memset
 * and the k % 8 remainder, once, before any range runs.
 */
unsigned charsiu_pack_input_f16_ngroups(const struct charsiu_matmul *mm);
void charsiu_pack_input_f16_edges(const struct charsiu_matmul *mm,
				  const float *src, size_t src_stride,
				  uint8_t *dst, size_t dst_size);
void charsiu_pack_input_f16_groups(const struct charsiu_matmul *mm,
				   const float *src, size_t src_stride,
				   uint8_t *dst, unsigned g0, unsigned ng);
/* the same bytes for rows [r0, r0 + nr) of every group, rows outermost */
void charsiu_pack_input_f16_rows(const struct charsiu_matmul *mm,
				 const float *src, size_t src_stride,
				 uint8_t *dst, unsigned r0, unsigned nr);

void charsiu_pack_input_f16_stride(const struct charsiu_matmul *mm,
				   const float *src, size_t src_stride,
				   uint8_t *dst, size_t dst_size);

unsigned charsiu_entries_per_row(const struct charsiu_matmul *mm);
/*
 * Where the raw int32 accumulator puts row mi's channel ni, in words.
 *
 * The block writes every row correctly and in an order the flat read cannot
 * see; this is that order, solved from the board's own maps at m = 2 and m = 4
 * and confirmed at m = 8 and m = 1, at N = 32, 64 and 128. m = 1 is flat.
 */
size_t charsiu_acc_index(unsigned mi, unsigned ni, unsigned m,
			 int w4wide);
/*
 * The even width law of that map, in one place. The gate in src/npudev.c,
 * the chunker in tools/charsiu_run.c and tools/acc_index_check.c all call
 * this rather than each spelling it, so the sweep tests what ships.
 */
int charsiu_acc_width_ok(unsigned m);
int charsiu_m_axis_wide_for(int w4);

/*
 * A CONVERSATION SHOWS THE CONVERSATION, AND NOTHING ELSE.
 *
 * This tree prints a running commentary on stderr -- which CPUs it pinned, what
 * the governor is, which tensors did not reach the hardware and why, which path
 * the prompt took. Every one of those lines exists because a board round could
 * not be read without it, and every one of them is noise in front of somebody
 * who typed a question and is waiting for an answer. `charsiu` in interactive
 * mode turns them off; a one-shot run, which is what a board log is, keeps them.
 *
 * It does NOT silence errors, the model banner, or the staging progress. Those
 * are things a person waiting is entitled to see. The NPU accounting printed
 * when a run ends is commentary too, and goes with it.
 *
 * CHARSIU_DIAG=0 turns the commentary off and CHARSIU_DIAG=1 on, over either
 * default; the front door sets 0 for a one-shot question.
 */
void charsiu_diag_quiet(int on);
int charsiu_diag(void);

/*
 * THE TECHNICAL LINES OF A LOAD, ON DEMAND. Where the runtime shows a person a
 * short sentence instead of a technical line (the memory budget,
 * src/membudget.c), the technical line is still recorded here, and so are the
 * other lines that say why a load is the way it is (the weight width, the
 * int4 steps, how many tensors reached the NPU). `/details` in a conversation
 * prints them; --details (CHARSIU_DETAILS=1) prints them as they happen.
 *
 * charsiu_details_add records a line, charsiu_details_say records it and
 * prints it to stderr unchanged. A trailing newline is not stored; a line
 * already recorded is not recorded twice. charsiu_details_chat(1) is a
 * conversation: the short sentences point at /details, not at --details.
 */
void charsiu_details_add(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void charsiu_details_say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
unsigned charsiu_details_count(void);
const char *charsiu_details_line(unsigned i);
void charsiu_details_clear(void);
int charsiu_details_on(void);
void charsiu_details_chat(int on);
int charsiu_details_in_chat(void);



/* ---- a complete, submittable stream --------------------------------------- */

/*
 * Everything a real submit needs beyond the geometry: where the operands are,
 * and how the accumulator becomes an output byte.
 *
 * The register values behind this come from the Mesa Teflon driver's RK3576
 * path in linux-rk3576-npu, which is verified byte exact on this silicon over
 * a long series of board rounds. They are ported rather than re-derived: a
 * value nobody can point at the origin of is exactly what this project refuses
 * to write.
 */
struct charsiu_job {
	struct charsiu_matmul mm;

	uint32_t input_addr;         /* A, in the NPU address space */
	uint32_t weight_addr;        /* B, packed */
	uint32_t output_addr;        /* C */
	uint32_t coef_addr;          /* the per channel record table */

	float input_scale;
	float weight_scale;
	/*
	 * ONE SCALE PER OUTPUT CHANNEL, when a caller has them. NULL means
	 * weight_scale for every channel, which is what every caller did until
	 * 2026-09-13 -- and the hardware has had a per channel fp16 table all
	 * along: charsiu_build_coefs writes `n` of them and filled every one
	 * with the same scalar.
	 *
	 * It is what an int8 KV surface needs. The coefficient is per OUTPUT
	 * CHANNEL, so for attention's scores matmul that is one scale a
	 * POSITION -- fixed when the position is appended and never revised --
	 * and r406 measured the quality of exactly that arrangement at
	 * +0.008% perplexity.
	 *
	 * The array is read for channels [0, n) and must be that long.
	 */
	const float *weight_scales;
	float output_scale;
	int input_zero_point;
	int weight_zero_point;
	int output_zero_point;

	/*
	 * WHICH PART OF THE SHARED CBUF THIS JOB USES, 0 or 1.
	 *
	 * The two NPU cores share the CBUF. Round 363: two concurrent jobs are
	 * byte exact and repeatable when they carry DIFFERENT windows -- six
	 * processes, 1024 of 1024 each, worst 0.00e+00 -- and corrupt each
	 * other when they carry the same one, on either core's values.
	 *
	 * It is a field rather than an environment variable because one process
	 * has to be able to hold both at once, which is the whole point.
	 * charsiu_cbuf_window() is still the default for tools that only ever
	 * want one.
	 */
	unsigned cbuf_window;

	/*
	 * The output is the RAW SIGNED 32 BIT ACCUMULATOR, four bytes an
	 * element, not a byte requantised through the coefficient buffer.
	 *
	 * A projection has to leave the NPU this way. A coefficient buffer's
	 * output scale is frozen when the buffer is built, and ffn_down's
	 * output magnitude moves by 2971x between tokens, so a scale sized for
	 * the largest vector quantises a typical one to nothing -- measured on
	 * the CPU model of this format, where a frozen scale turns the right
	 * sentence into "a country".
	 *
	 * It is the vendor's own w4a16 output stage, applied to int8 weights.
	 * Board round 312, M=1 K=2048 N=1024: 4096 of 4096 bytes written and
	 * 1024 of 1024 elements byte exact against the accumulator.
	 */
	int acc_out;
};

/* The whole stream, addresses and requant included. */
size_t charsiu_emit_job(const struct charsiu_job *job, uint64_t *out, size_t max);
int charsiu_vendor_stream_shape(unsigned *k, unsigned *n, size_t *wbytes);

/* Build the coefficient buffer the DPU reads: the per channel A/B/C records,
 * the fp16 scale table, and the second operand word after it. Without it the
 * convolution comes back empty. */
size_t charsiu_coef_bytes(const struct charsiu_matmul *mm);
void charsiu_build_coefs(const struct charsiu_job *job, const int32_t *bias,
			 const int32_t *weight_sums, uint8_t *dst);

/* ---- the device ---------------------------------------------------------- */

struct charsiu_device;

struct charsiu_bo {
	uint32_t handle;
	uint64_t dma_address;   /* what a register in the stream points at */
	size_t size;
	void *map;              /* the CPU mapping; valid between prep and fini */
};

/*
 * WHICH CHIP THE NPU IS. The register stream is per chip (charsiu_rk3588.h
 * says why), and rocket takes any stream it is handed: the RK3576's on an
 * RK3588 times out every job. So charsiu_open() runs only on rockchip,rk3576
 * and charsiu_open_rk3588() only on rockchip,rk3588; anything else says so
 * once on stderr and returns NULL, which every caller already treats as "no
 * NPU, use the CPU".
 *
 * The answer is the compatible of a core bound to rocket,
 * <root>/sys/bus/platform/drivers/rocket/<core>/of_node/compatible (the accel
 * device itself has no of_node: rocket parents it on a bare platform device),
 * then the board's <root>/proc/device-tree/compatible. charsiu_soc() reads it
 * with root = CHARSIU_SOC_ROOT (unset: the real one); CHARSIU_SOC=rk3576 or
 * rk3588 (or rk356x) overrides the reading outright. `what`, if given, says where the
 * answer came from.
 */
enum charsiu_soc {
	CHARSIU_SOC_UNKNOWN = 0,   /* nothing readable */
	CHARSIU_SOC_RK3576,
	CHARSIU_SOC_RK3588,
	CHARSIU_SOC_OTHER,         /* readable, and neither */
	CHARSIU_SOC_RK356X,        /* RK3566 / RK3568: the RK3588 backend's rk356x program */
};
enum charsiu_soc charsiu_soc_detect(const char *root, char *what, size_t n);
enum charsiu_soc charsiu_soc(char *what, size_t n);
const char *charsiu_soc_name(enum charsiu_soc soc);

/* CHARSIU_MODE: who does the work (src/mode.c says what each means where) */
enum charsiu_mode {
	CHARSIU_MODE_AUTO, CHARSIU_MODE_NPU, CHARSIU_MODE_BOTH, CHARSIU_MODE_CPU,
};
struct charsiu_mode_knob { const char *name, *value; };
const char *charsiu_mode_name(enum charsiu_mode m);
int charsiu_mode_parse(const char *s);          /* -1: not a mode */
const struct charsiu_mode_knob *charsiu_mode_plan(enum charsiu_mode m, enum charsiu_soc soc,
						  int have_npu);
void charsiu_mode_apply(void);                  /* before the first knob is read */
enum charsiu_mode charsiu_mode_ran(enum charsiu_soc soc, int npu_open, double share);
int charsiu_mode_line(char *buf, size_t n, enum charsiu_mode want, enum charsiu_mode ran,
		      enum charsiu_soc soc);
void charsiu_mode_report(int npu_open, double share);

struct charsiu_device *charsiu_open(const char *path);
struct charsiu_device *charsiu_open_rk3588(const char *path);
struct charsiu_device *charsiu_open_rk356x(const char *path);
void charsiu_close(struct charsiu_device *dev);
/* one process on the NPU at a time; taken by the first open (device.c) */
int charsiu_npu_lock(void);
int charsiu_npu_lock_holder(const char *file);

/*
 * Leave a breadcrumb for the crash handler. `what` MUST outlive the crash: a
 * string literal, or a buffer that is not on a stack about to be unwound.
 * CHARSIU_NO_CRASH_NOTE turns the handler off.
 */
void charsiu_note(const char *what, unsigned long a, unsigned long b);
void charsiu_note_install(void);

int charsiu_bo_alloc(struct charsiu_device *dev, size_t size, struct charsiu_bo *bo);
void charsiu_bo_free(struct charsiu_device *dev, struct charsiu_bo *bo);
/*
 * Bytes of device buffer this process holds, live and at the most. A rocket
 * GEM buffer is mapped with VM_PFNMAP, so neither VmRSS nor the OOM report's
 * anon-rss shows it: these counters are the only place it is visible. The
 * desk simulator's buffers count here too (src/npu3588.c, hw_alloc).
 */
extern size_t charsiu_bo_bytes_live, charsiu_bo_bytes_peak;
void charsiu_bo_count(long long delta);

/* Take CPU ownership before touching bo->map, and give it back before submitting.
 * These are the cache maintenance; skipping them returns stale data rather than
 * failing. */
int charsiu_bo_prep(struct charsiu_device *dev, struct charsiu_bo *bo,
		    int64_t timeout_ns);
int charsiu_bo_fini(struct charsiu_device *dev, struct charsiu_bo *bo);
int charsiu_bo_poll(struct charsiu_device *dev, struct charsiu_bo *bo);

/*
 * One task is one register stream. Tasks inside a job are chained on a single
 * core; jobs are what the scheduler can spread across cores. At M = 1 the
 * arithmetic is under a microsecond, so which of those two a runtime uses is the
 * whole performance question.
 */
struct charsiu_task {
	uint32_t regcmd;          /* IOVA of the stream, must be under 4 GiB */
	uint32_t regcmd_count;
};

struct charsiu_joblist {
	const struct charsiu_task *tasks;
	unsigned task_count;
	const uint32_t *in_handles;
	unsigned in_count;
	const uint32_t *out_handles;
	unsigned out_count;
};

/*
 * Whether CHARSIU_NPU_SPIN_US ever won its poll. A flat sweep of that knob
 * reads two ways -- the wakeup is free, or every poll timed out -- and these
 * separate them. charsiu_spin_report() prints one line and says nothing when
 * the knob is off.
 */
extern unsigned long charsiu_spin_tries, charsiu_spin_won, charsiu_spin_lost;
extern unsigned long charsiu_spin_won_us, charsiu_spin_lost_us;
void charsiu_spin_report(void);

int charsiu_submit_jobs(struct charsiu_device *dev,
			const struct charsiu_joblist *jobs, unsigned job_count);

int charsiu_submit(struct charsiu_device *dev, const struct charsiu_bo *regcmd,
		   unsigned regcmd_count, const uint32_t *in_handles,
		   unsigned in_count, const uint32_t *out_handles,
		   unsigned out_count);

#ifdef __cplusplus
}
#endif

#endif /* CHARSIU_H */
