// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The CPU's matvec on repacked weights. src/cpukern.h says what it is for,
 * how to call it and what the layout is.
 *
 * WHY THE FLOAT STEP IS NOT FUSED. llama.cpp accumulates with FMLA; this
 * keeps s = s + ((d_w * d_a) * sum) as three operations, because that is what
 * gguf.c's kernels compute and the text must not move with the kernel.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "charsiu.h"
#include "cpukern.h"

#define Q4_0 2
#define Q8_0 8
#define Q6_K 14

#define K_MAX 32768u            /* the block sums live on the stack */

enum cpukern_layout cpukern_cpu_layout(void)
{
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	return charsiu_cpu_sdot() ? CPUKERN_DOT : CPUKERN_MULL;
#else
	return CPUKERN_NONE;
#endif
}

static size_t panel_bytes(uint32_t type, uint64_t nc)
{
	uint64_t nb = nc / 32;

	switch (type) {
	case Q4_0:
		return (nb + 7) / 8 * 64 + nb * 64;
	case Q8_0:
		return (nb + 7) / 8 * 64 + nb * 128;
	case Q6_K:
		nb = nc / 256;
		return (nb * 8 + 63) / 64 * 64 + nb * (64 + 768);
	}
	return 0;
}

size_t cpukern_size(const struct gguf_tensor *w)
{
	uint64_t nc = w->ne[0];

	if (cpukern_cpu_layout() == CPUKERN_NONE)
		return 0;
	if (w->type != Q4_0 && w->type != Q8_0 && w->type != Q6_K)
		return 0;
	if (!nc || nc > K_MAX || nc % (w->type == Q6_K ? 256 : 32) ||
	    w->ne[1] < CPUKERN_ROWS)
		return 0;
	return (size_t)(w->ne[1] / CPUKERN_ROWS) * panel_bytes(w->type, nc);
}

int cpukern_init(struct cpukern *k, const struct gguf_tensor *w,
		 enum cpukern_layout layout, void *buf)
{
	if (!cpukern_size(w) || layout == CPUKERN_NONE)
		return -1;
	k->type = w->type;
	k->layout = layout;
	k->nc = w->ne[0];
	k->nr = w->ne[1];
	k->panel = panel_bytes(w->type, w->ne[0]);
	k->data = buf;
	k->w = *w;
	return 0;
}

/* ---- the packing --------------------------------------------------------- */

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>

/*
 * Sixteen consecutive codes of four rows into the four vectors that hold
 * them. DOT: vector v is codes 4 v .. 4 v + 3 of row 0, then of row 1, 2, 3.
 * MULL: codes 0 .. 7 of rows 0 and 1, of rows 2 and 3, then codes 8 .. 15.
 */
static inline uint8x16x4_t weave(enum cpukern_layout l, uint8x16_t r0, uint8x16_t r1,
				 uint8x16_t r2, uint8x16_t r3)
{
	uint64x2_t a = vreinterpretq_u64_u8(r0), b = vreinterpretq_u64_u8(r1);
	uint64x2_t c = vreinterpretq_u64_u8(r2), d = vreinterpretq_u64_u8(r3);
	uint8x16x4_t o;

	if (l == CPUKERN_DOT) {
		uint32x4x2_t ab = vtrnq_u32(vreinterpretq_u32_u8(r0),
					    vreinterpretq_u32_u8(r1));
		uint32x4x2_t cd = vtrnq_u32(vreinterpretq_u32_u8(r2),
					    vreinterpretq_u32_u8(r3));

		a = vreinterpretq_u64_u32(ab.val[0]);
		b = vreinterpretq_u64_u32(ab.val[1]);
		c = vreinterpretq_u64_u32(cd.val[0]);
		d = vreinterpretq_u64_u32(cd.val[1]);
		o.val[0] = vreinterpretq_u8_u64(vzip1q_u64(a, c));
		o.val[1] = vreinterpretq_u8_u64(vzip1q_u64(b, d));
		o.val[2] = vreinterpretq_u8_u64(vzip2q_u64(a, c));
		o.val[3] = vreinterpretq_u8_u64(vzip2q_u64(b, d));
	} else {
		o.val[0] = vreinterpretq_u8_u64(vzip1q_u64(a, b));
		o.val[1] = vreinterpretq_u8_u64(vzip1q_u64(c, d));
		o.val[2] = vreinterpretq_u8_u64(vzip2q_u64(a, b));
		o.val[3] = vreinterpretq_u8_u64(vzip2q_u64(c, d));
	}
	return o;
}

/* q4_0 and q8_0: a block is a half and 16 or 32 bytes of codes */
static void pack_q0(const struct cpukern *k, uint64_t g, uint8_t *p)
{
	unsigned cb = k->type == Q4_0 ? 16 : 32;
	uint64_t nb = k->nc / 32, rs = nb * (2 + cb);
	const uint8_t *src = (const uint8_t *)k->w.data + g * 4 * rs;
	/* DOT wants signed nibbles; MULL keeps q + 8, which SMLAL sums as is */
	uint8x16_t flip = vdupq_n_u8(k->type == Q4_0 && k->layout == CPUKERN_DOT ?
				     0x88 : 0);

	for (uint64_t i = 0; i < nb; i += 8) {
		uint64_t m = nb - i < 8 ? nb - i : 8;
		uint8_t *q = p + 64;

		if (m < 8)
			memset(p, 0, 64);
		for (uint64_t b = 0; b < m; b++, p += 8) {
			const uint8_t *s = src + (i + b) * (2 + cb);

			for (unsigned r = 0; r < 4; r++)
				memcpy(p + r * 2, s + r * rs, 2);
			for (unsigned c = 2; c < 2 + cb; c += 16, q += 64) {
				uint8x16x4_t o = weave(k->layout, vld1q_u8(s + c),
						       vld1q_u8(s + rs + c),
						       vld1q_u8(s + 2 * rs + c),
						       vld1q_u8(s + 3 * rs + c));

				for (unsigned v = 0; v < 4; v++)
					vst1q_u8(q + v * 16, veorq_u8(o.val[v], flip));
			}
		}
		p = q;
	}
}

/*
 * q6_K. The sixteen runs of sixteen weights are stored in the order the
 * reference adds them (half n, then g, then t), each run's 64 codes of four
 * rows in 48 bytes: vectors 0..2 in the low six bits, vector 3 in pieces of
 * two bits on top of them. The codes stay q + 32.
 */
static void pack_q6_K(const struct cpukern *k, uint64_t g, uint8_t *p)
{
	const uint8x16_t m4 = vdupq_n_u8(0x0f), m3 = vdupq_n_u8(3);
	uint64_t nb = k->nc / 256, rs = nb * 210;
	const uint8_t *src = (const uint8_t *)k->w.data + g * 4 * rs;
	size_t head = (size_t)(nb * 8 + 63) / 64 * 64;
	uint8_t *h = p;

	memset(h, 0, head);
	p += head;
	for (uint64_t i = 0; i < nb; i++, p += 64 + 768) {
		for (unsigned r = 0; r < 4; r++)
			memcpy(h + i * 8 + r * 2, src + r * rs + i * 210 + 208, 2);
		for (unsigned run = 0; run < 16; run++) {
			unsigned n = run / 8, gg = run / 4 % 2, t = run % 4;
			uint8_t *q = p + 64 + run * 48;
			uint8x16_t c[4];
			uint8x16x4_t o;

			for (unsigned r = 0; r < 4; r++) {
				const uint8_t *s = src + r * rs + i * 210;
				uint8x16_t l = vld1q_u8(s + n * 64 + (t & 1) * 32 + gg * 16);
				uint8x16_t u = vld1q_u8(s + 128 + n * 32 + gg * 16);

				p[run * 4 + r] = s[192 + n * 8 + gg + 2 * t];
				l = t < 2 ? vandq_u8(l, m4) : vshrq_n_u8(l, 4);
				u = vandq_u8(vshlq_u8(u, vdupq_n_s8((int8_t)(-2 * (int)t))), m3);
				c[r] = vorrq_u8(l, vshlq_n_u8(u, 4));
			}
			o = weave(k->layout, c[0], c[1], c[2], c[3]);
			for (unsigned v = 0; v < 3; v++)
				vst1q_u8(q + v * 16, vorrq_u8(o.val[v], vshlq_n_u8(
					 vshlq_u8(o.val[3], vdupq_n_s8((int8_t)(-2 * (int)v))),
					 6)));
		}
	}
}

void cpukern_pack(const struct cpukern *k, uint64_t g0, uint64_t ng)
{
	for (uint64_t g = g0; g < g0 + ng; g++) {
		uint8_t *p = k->data + g * k->panel;

		if (k->type == Q6_K)
			pack_q6_K(k, g, p);
		else
			pack_q0(k, g, p);
	}
}
#else
/* no kernels, so nothing is ever repacked: cpukern_size is 0 */
void cpukern_pack(const struct cpukern *k, uint64_t g0, uint64_t ng)
{
	(void)k;
	(void)g0;
	(void)ng;
}
#endif

/* ---- the kernels: one group of four rows, all of K ------------------------ */

/*
 * CHARSIU_CPU_PRFM: how many bytes ahead of the codes a line is prefetched,
 * once a line. 0 asks for the line being read, which is nothing.
 */
static size_t prfm_ahead(void)
{
	static long v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_CPU_PRFM");

		v = e && *e ? strtol(e, NULL, 0) : 0;
		if (v < 0 || v > 65536)
			v = 0;
	}
	return (size_t)v;
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)

#ifdef CPUKERN_MCA              /* tools/cpu_ci_bench.sh: llvm-mca's regions */
#define MCA_BEGIN(n) __asm__ volatile("// LLVM-MCA-BEGIN " n ::: "memory")
#define MCA_END()    __asm__ volatile("// LLVM-MCA-END" ::: "memory")
#else
#define MCA_BEGIN(n) (void)0
#define MCA_END()    (void)0
#endif

#define DOT_FN __attribute__((target("arch=armv8.2-a+dotprod")))
/* inlined twice by group(), once with ahead a constant 0: no prefetch at all */
#define BODY static inline __attribute__((always_inline)) void
#define AHEAD(p) do { if (ahead) __builtin_prefetch((p) + ahead); } while (0)

static inline float32x4_t half4(const uint8_t *p)
{
	return vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(p)));
}

/* s + ((d_w * d_a) * sum), the sum of a block in 1/2^F units */
#define STEP(s, h, da, t) \
	vaddq_f32(s, vmulq_f32(vmulq_n_f32(half4(h), da), t))

DOT_FN BODY dot_q4_0(const uint8_t *p, uint64_t nb,
			    const struct charsiu_act *a, size_t ahead, float *y)
{
	const uint8x16_t hi = vdupq_n_u8(0xf0);
	const int8_t *x = a->q;
	const float *da = a->d;
	float32x4_t s = vdupq_n_f32(0.0f);

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;
		const uint8_t *h = p;

		p += 64;
		nb -= m;
		for (; m; m--) {
			int8x16_t x0, x1;
			uint8x16_t b0, b1, b2, b3;
			int32x4_t t;

			MCA_BEGIN("dot_q4_0");
			x0 = vld1q_s8(x);
			x1 = vld1q_s8(x + 16);
			b0 = vld1q_u8(p);
			b1 = vld1q_u8(p + 16);
			b2 = vld1q_u8(p + 32);
			b3 = vld1q_u8(p + 48);
			AHEAD(p);
#define LO(v) vreinterpretq_s8_u8(vshlq_n_u8(v, 4))
#define HI(v) vreinterpretq_s8_u8(vandq_u8(v, hi))
			t = vdotq_laneq_s32(vdupq_n_s32(0), LO(b0), x0, 0);
			t = vdotq_laneq_s32(t, LO(b1), x0, 1);
			t = vdotq_laneq_s32(t, LO(b2), x0, 2);
			t = vdotq_laneq_s32(t, LO(b3), x0, 3);
			t = vdotq_laneq_s32(t, HI(b0), x1, 0);
			t = vdotq_laneq_s32(t, HI(b1), x1, 1);
			t = vdotq_laneq_s32(t, HI(b2), x1, 2);
			t = vdotq_laneq_s32(t, HI(b3), x1, 3);
#undef LO
#undef HI
			/* 16 times the sum, under 2^20: the fixed point
			 * conversion divides by 16 and is exact */
			s = STEP(s, h, *da, vcvtq_n_f32_s32(t, 4));
			x += 32;
			da++;
			p += 64;
			h += 8;
			MCA_END();
		}
	}
	vst1q_f32(y, s);
}

DOT_FN BODY dot_q8_0(const uint8_t *p, uint64_t nb,
			    const struct charsiu_act *a, size_t ahead, float *y)
{
	const int8_t *x = a->q;
	const float *da = a->d;
	float32x4_t s = vdupq_n_f32(0.0f);

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;
		const uint8_t *h = p;

		p += 64;
		nb -= m;
		for (; m; m--) {
			const int8_t *q = (const int8_t *)p;
			int8x16_t x0, x1;
			int32x4_t t;

			MCA_BEGIN("dot_q8_0");
			x0 = vld1q_s8(x);
			x1 = vld1q_s8(x + 16);
			AHEAD(p);
			AHEAD(p + 64);
			t = vdotq_laneq_s32(vdupq_n_s32(0), vld1q_s8(q), x0, 0);
			t = vdotq_laneq_s32(t, vld1q_s8(q + 16), x0, 1);
			t = vdotq_laneq_s32(t, vld1q_s8(q + 32), x0, 2);
			t = vdotq_laneq_s32(t, vld1q_s8(q + 48), x0, 3);
			t = vdotq_laneq_s32(t, vld1q_s8(q + 64), x1, 0);
			t = vdotq_laneq_s32(t, vld1q_s8(q + 80), x1, 1);
			t = vdotq_laneq_s32(t, vld1q_s8(q + 96), x1, 2);
			t = vdotq_laneq_s32(t, vld1q_s8(q + 112), x1, 3);
			s = STEP(s, h, *da, vcvtq_f32_s32(t));
			x += 32;
			da++;
			p += 128;
			h += 8;
			MCA_END();
		}
	}
	vst1q_f32(y, s);
}

/*
 * ---- four activations at once, for a prompt ----
 *
 * The weights of a group are unpacked once and multiplied by four activation
 * vectors, y[j] being activation j's four rows. Row and activation keep the
 * expression of the kernels above, so the bits are those of four calls.
 */
#define F4(j) s##j = vaddq_f32(s##j, vmulq_f32(vmulq_n_f32(d, a[j].d[i]), CVT(t##j)))

DOT_FN BODY dot4_q4_0(const uint8_t *p, uint64_t nb, const struct charsiu_act *a,
		      size_t ahead, float *const *y)
{
	const uint8x16_t hi = vdupq_n_u8(0xf0);
	float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
	uint64_t i = 0;

	while (i < nb) {
		uint64_t e = nb - i < 8 ? nb : i + 8;
		const uint8_t *h = p;

		p += 64;
		for (; i < e; i++, p += 64, h += 8) {
			uint8x16_t b0 = vld1q_u8(p), b1 = vld1q_u8(p + 16);
			uint8x16_t b2 = vld1q_u8(p + 32), b3 = vld1q_u8(p + 48);
			int8x16_t l0 = vreinterpretq_s8_u8(vshlq_n_u8(b0, 4));
			int8x16_t l1 = vreinterpretq_s8_u8(vshlq_n_u8(b1, 4));
			int8x16_t l2 = vreinterpretq_s8_u8(vshlq_n_u8(b2, 4));
			int8x16_t l3 = vreinterpretq_s8_u8(vshlq_n_u8(b3, 4));
			int8x16_t h0 = vreinterpretq_s8_u8(vandq_u8(b0, hi));
			int8x16_t h1 = vreinterpretq_s8_u8(vandq_u8(b1, hi));
			int8x16_t h2 = vreinterpretq_s8_u8(vandq_u8(b2, hi));
			int8x16_t h3 = vreinterpretq_s8_u8(vandq_u8(b3, hi));
			float32x4_t d = half4(h);
			int32x4_t t0, t1, t2, t3;
			int8x16_t x0, x1, x2, x3;

			AHEAD(p);
/* one vector of weights by all four, so that no chain waits on itself */
#define DOTS(v, i) do {							\
	t0 = vdotq_laneq_s32(t0, v, x0, i);				\
	t1 = vdotq_laneq_s32(t1, v, x1, i);				\
	t2 = vdotq_laneq_s32(t2, v, x2, i);				\
	t3 = vdotq_laneq_s32(t3, v, x3, i);				\
} while (0)
#define XS(o) do {							\
	x0 = vld1q_s8(a[0].q + i * 32 + (o));				\
	x1 = vld1q_s8(a[1].q + i * 32 + (o));				\
	x2 = vld1q_s8(a[2].q + i * 32 + (o));				\
	x3 = vld1q_s8(a[3].q + i * 32 + (o));				\
} while (0)
#define CVT(t) vcvtq_n_f32_s32(t, 4)
			t0 = t1 = t2 = t3 = vdupq_n_s32(0);
			XS(0);
			DOTS(l0, 0); DOTS(l1, 1); DOTS(l2, 2); DOTS(l3, 3);
			XS(16);
			DOTS(h0, 0); DOTS(h1, 1); DOTS(h2, 2); DOTS(h3, 3);
			F4(0); F4(1); F4(2); F4(3);
#undef CVT
		}
	}
	vst1q_f32(y[0], s0); vst1q_f32(y[1], s1);
	vst1q_f32(y[2], s2); vst1q_f32(y[3], s3);
}

DOT_FN BODY dot4_q8_0(const uint8_t *p, uint64_t nb, const struct charsiu_act *a,
		      size_t ahead, float *const *y)
{
	float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
	uint64_t i = 0;

	while (i < nb) {
		uint64_t e = nb - i < 8 ? nb : i + 8;
		const uint8_t *h = p;

		p += 64;
		for (; i < e; i++, p += 128, h += 8) {
			const int8_t *q = (const int8_t *)p;
			int8x16_t l0 = vld1q_s8(q), l1 = vld1q_s8(q + 16);
			int8x16_t l2 = vld1q_s8(q + 32), l3 = vld1q_s8(q + 48);
			int8x16_t h0 = vld1q_s8(q + 64), h1 = vld1q_s8(q + 80);
			int8x16_t h2 = vld1q_s8(q + 96), h3 = vld1q_s8(q + 112);
			float32x4_t d = half4(h);
			int32x4_t t0, t1, t2, t3;
			int8x16_t x0, x1, x2, x3;

			AHEAD(p);
			AHEAD(p + 64);
#define CVT(t) vcvtq_f32_s32(t)
			t0 = t1 = t2 = t3 = vdupq_n_s32(0);
			XS(0);
			DOTS(l0, 0); DOTS(l1, 1); DOTS(l2, 2); DOTS(l3, 3);
			XS(16);
			DOTS(h0, 0); DOTS(h1, 1); DOTS(h2, 2); DOTS(h3, 3);
			F4(0); F4(1); F4(2); F4(3);
#undef DOTS
#undef XS
		}
	}
	vst1q_f32(y[0], s0); vst1q_f32(y[1], s1);
	vst1q_f32(y[2], s2); vst1q_f32(y[3], s3);
}

/* a run's 48 bytes back into four vectors of codes 0 .. 63 */
#define SIX(p, b0, b1, b2, b3) do {					\
	const uint8x16_t _m = vdupq_n_u8(0x3f);				\
	uint8x16_t _0 = vld1q_u8(p), _1 = vld1q_u8((p) + 16);		\
	uint8x16_t _2 = vld1q_u8((p) + 32);				\
									\
	b0 = vreinterpretq_s8_u8(vandq_u8(_0, _m));			\
	b1 = vreinterpretq_s8_u8(vandq_u8(_1, _m));			\
	b2 = vreinterpretq_s8_u8(vandq_u8(_2, _m));			\
	b3 = vreinterpretq_s8_u8(vshrq_n_u8(				\
		vsriq_n_u8(vsriq_n_u8(_2, _1, 2), _0, 4), 2));		\
} while (0)

/* run's place in the 256 weights, and its activation scale's in the eight */
static const uint8_t q6_at[16] = { 0, 2, 4, 6, 1, 3, 5, 7,
				   8, 10, 12, 14, 9, 11, 13, 15 };

/* the four rows' int8 scales of a run, as float, times their half scales */
static inline float32x4_t q6_scale(const uint8_t *p, float32x4_t d)
{
	uint32_t v;

	memcpy(&v, p, 4);
	return vmulq_f32(d, vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(
			 vreinterpret_s8_u32(vdup_n_u32(v)))))));
}

DOT_FN BODY dot_q6_K(const uint8_t *p, uint64_t nb,
			    const struct charsiu_act *a, const int32_t *xs,
			    size_t ahead, float *y)
{
	const uint8_t *h = p;
	const int8_t *x = a->q;
	const float *da = a->d;
	float32x4_t s = vdupq_n_f32(0.0f);

	p += (nb * 8 + 63) / 64 * 64;
	for (; nb; nb--) {
		float32x4_t d = half4(h);
		const uint8_t *sc = p;

		p += 64;
		for (unsigned run = 0; run < 16; run++) {
			unsigned at = q6_at[run];
			int8x16_t x0, b0, b1, b2, b3;
			int32x4_t t;

			MCA_BEGIN("dot_q6_K");
			x0 = vld1q_s8(x + at * 16);
			SIX(p, b0, b1, b2, b3);
			AHEAD(p);
			t = vdotq_laneq_s32(vdupq_n_s32(-32 * xs[at]), b0, x0, 0);
			t = vdotq_laneq_s32(t, b1, x0, 1);
			t = vdotq_laneq_s32(t, b2, x0, 2);
			t = vdotq_laneq_s32(t, b3, x0, 3);
			s = vaddq_f32(s, vmulq_f32(vmulq_n_f32(q6_scale(sc, d),
							       da[at / 2]),
						   vcvtq_f32_s32(t)));
			sc += 4;
			p += 48;
			MCA_END();
		}
		h += 8;
		x += 256;
		da += 8;
		xs += 16;
	}
	vst1q_f32(y, s);
}

/*
 * ---- q8_0 and q6_K for an in-order core ----
 *
 * From readings on a Cortex-A55 (RK3566, one core at 1.8 GHz, weights in L1),
 * not from a model of it. llvm-mca's A55 says an SDOT chain stalls, but two
 * blocks in four chains lost 4% on q4_0 and 2.5% on q8_0 there: the
 * accumulator is forwarded and one chain is right. The loads are what q8_0
 * paid for: LD1 of four registers, as in llama.cpp's q8_0 kernel
 * (ggml-cpu/arch/arm/repack.cpp), took it from 4.46 to 5.08 GB/s (llama.cpp's
 * own 5.20). The same change cost q4_0 6%, so q4_0 has no version here. q6_K,
 * with more to unpack, gains 15% from two runs at a time.
 */
#define A55_FN __attribute__((target("arch=armv8.2-a+dotprod,tune=cortex-a55")))

/*
 * Four activations at once (dot4_*, the same sums and the same float step) by
 * hand. The compiler's order of dot4_q4_0 ran at 4.40 GB/s of weights times
 * activations on an A55 where llama.cpp's hand-written gemm runs at 6.23; the
 * operations are the same ones, so what is left is their order. A 128-bit
 * operation fills both of the A55's vector pipes and a 128-bit load holds the
 * issue, but a 64-bit load goes beside one: so every vector comes in as two
 * 64-bit halves under other work and is joined with INS, the way XNNPACK's
 * Cortex-A55 kernels do it. A block's float step waits until the next block's
 * loads. The first one adds a zero sum under a zero scale, +0 to +0.
 */
/* 64 bytes of weights a block; the block before's float step runs under this one's loads */
A55_FN static void a55_4_q4_0(const uint8_t *p, uint64_t nb,
			      const struct charsiu_act *a, float *const *y)
{
	float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
	const int8_t *a0 = a[0].q, *a1 = a[1].q, *a2 = a[2].q, *a3 = a[3].q;
	const float *d0 = a[0].d, *d1 = a[1].d, *d2 = a[2].d, *d3 = a[3].d;
	const uint8x16_t hi = vdupq_n_u8(0xf0);

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;

		/* x15 walks the eight blocks' scales */
		p += 64;
		nb -= m;
		__asm__ volatile(
			"sub x15, %[p], 64\n"
			"movi v16.4s, 0\n"
			"movi v17.4s, 0\n"
			"movi v18.4s, 0\n"
			"movi v19.4s, 0\n"
			"movi v8.4s, 0\n"
			"movi v9.4s, 0\n"
			"movi v10.4s, 0\n"
			"movi v11.4s, 0\n"
		"1:\n"
			"scvtf v12.4s, v16.4s, 4\n"
			"ldr d0, [%[p], 0]\n"
			"scvtf v13.4s, v17.4s, 4\n"
			"ldr x9, [%[p], 8]\n"
			"scvtf v14.4s, v18.4s, 4\n"
			"ldr d1, [%[p], 16]\n"
			"scvtf v15.4s, v19.4s, 4\n"
			"ldr x10, [%[p], 24]\n"
			"ins v0.d[1], x9\n"
			"ldr d2, [%[p], 32]\n"
			"movi v16.4s, 0\n"
			"ldr x11, [%[p], 40]\n"
			"ins v1.d[1], x10\n"
			"ldr d3, [%[p], 48]\n"
			"movi v17.4s, 0\n"
			"ldr x12, [%[p], 56]\n"
			"add %[p], %[p], 64\n"
			"ins v2.d[1], x11\n"
			"ldr d20, [%[a0], 0]\n"
			"movi v18.4s, 0\n"
			"ldr x13, [%[a0], 8]\n"
			"ins v3.d[1], x12\n"
			"ldr d21, [%[a1], 0]\n"
			"movi v19.4s, 0\n"
			"ldr x14, [%[a1], 8]\n"
			"ins v20.d[1], x13\n"
			"ldr d22, [%[a2], 0]\n"
			"fmul v12.4s, v8.4s, v12.4s\n"
			"ldr x9, [%[a2], 8]\n"
			"ins v21.d[1], x14\n"
			"ldr d23, [%[a3], 0]\n"
			"fmul v13.4s, v9.4s, v13.4s\n"
			"ldr x10, [%[a3], 8]\n"
			"ins v22.d[1], x9\n"
			"fmul v14.4s, v10.4s, v14.4s\n"
			"ins v23.d[1], x10\n"
			"fmul v15.4s, v11.4s, v15.4s\n"
			"fadd %[s0].4s, %[s0].4s, v12.4s\n"
			"fadd %[s1].4s, %[s1].4s, v13.4s\n"
			"fadd %[s2].4s, %[s2].4s, v14.4s\n"
			"fadd %[s3].4s, %[s3].4s, v15.4s\n"
			"shl v4.16b, v0.16b, 4\n"
			"ldr d28, [%[a0], 16]\n"
			"shl v5.16b, v1.16b, 4\n"
			"ldr x9, [%[a0], 24]\n"
			"add %[a0], %[a0], 32\n"
			"sdot v16.4s, v4.16b, v20.4b[0]\n"
			"ldr d29, [%[a1], 16]\n"
			"sdot v17.4s, v4.16b, v21.4b[0]\n"
			"ldr x10, [%[a1], 24]\n"
			"add %[a1], %[a1], 32\n"
			"ins v28.d[1], x9\n"
			"ldr d30, [%[a2], 16]\n"
			"sdot v18.4s, v4.16b, v22.4b[0]\n"
			"ldr x11, [%[a2], 24]\n"
			"add %[a2], %[a2], 32\n"
			"ins v29.d[1], x10\n"
			"ldr d31, [%[a3], 16]\n"
			"sdot v19.4s, v4.16b, v23.4b[0]\n"
			"ldr x12, [%[a3], 24]\n"
			"add %[a3], %[a3], 32\n"
			"ins v30.d[1], x11\n"
			"shl v4.16b, v2.16b, 4\n"
			"ins v31.d[1], x12\n"
			"sdot v16.4s, v5.16b, v20.4b[1]\n"
			"sdot v17.4s, v5.16b, v21.4b[1]\n"
			"sdot v18.4s, v5.16b, v22.4b[1]\n"
			"sdot v19.4s, v5.16b, v23.4b[1]\n"
			"shl v5.16b, v3.16b, 4\n"
			"sdot v16.4s, v4.16b, v20.4b[2]\n"
			"sdot v17.4s, v4.16b, v21.4b[2]\n"
			"sdot v18.4s, v4.16b, v22.4b[2]\n"
			"sdot v19.4s, v4.16b, v23.4b[2]\n"
			"sdot v16.4s, v5.16b, v20.4b[3]\n"
			"sdot v17.4s, v5.16b, v21.4b[3]\n"
			"sdot v18.4s, v5.16b, v22.4b[3]\n"
			"sdot v19.4s, v5.16b, v23.4b[3]\n"
			"and v0.16b, v0.16b, %[hi].16b\n"
			"ldr d20, [x15], 8\n"
			"and v1.16b, v1.16b, %[hi].16b\n"
			"ldr s8, [%[d0]], 4\n"
			"sdot v16.4s, v0.16b, v28.4b[0]\n"
			"ldr s9, [%[d1]], 4\n"
			"sdot v17.4s, v0.16b, v29.4b[0]\n"
			"ldr s10, [%[d2]], 4\n"
			"sdot v18.4s, v0.16b, v30.4b[0]\n"
			"fcvtl v20.4s, v20.4h\n"
			"ldr s11, [%[d3]], 4\n"
			"sdot v19.4s, v0.16b, v31.4b[0]\n"
			"and v2.16b, v2.16b, %[hi].16b\n"
			"sdot v16.4s, v1.16b, v28.4b[1]\n"
			"sdot v17.4s, v1.16b, v29.4b[1]\n"
			"sdot v18.4s, v1.16b, v30.4b[1]\n"
			"sdot v19.4s, v1.16b, v31.4b[1]\n"
			"and v3.16b, v3.16b, %[hi].16b\n"
			"sdot v16.4s, v2.16b, v28.4b[2]\n"
			"sdot v17.4s, v2.16b, v29.4b[2]\n"
			"sdot v18.4s, v2.16b, v30.4b[2]\n"
			"fmul v8.4s, v20.4s, v8.s[0]\n"
			"subs %[m], %[m], 1\n"
			"sdot v19.4s, v2.16b, v31.4b[2]\n"
			"fmul v9.4s, v20.4s, v9.s[0]\n"
			"sdot v16.4s, v3.16b, v28.4b[3]\n"
			"fmul v10.4s, v20.4s, v10.s[0]\n"
			"sdot v17.4s, v3.16b, v29.4b[3]\n"
			"fmul v11.4s, v20.4s, v11.s[0]\n"
			"sdot v18.4s, v3.16b, v30.4b[3]\n"
			"sdot v19.4s, v3.16b, v31.4b[3]\n"
			"b.ne 1b\n"
			"scvtf v12.4s, v16.4s, 4\n"
			"scvtf v13.4s, v17.4s, 4\n"
			"scvtf v14.4s, v18.4s, 4\n"
			"scvtf v15.4s, v19.4s, 4\n"
			"fmul v12.4s, v8.4s, v12.4s\n"
			"fmul v13.4s, v9.4s, v13.4s\n"
			"fmul v14.4s, v10.4s, v14.4s\n"
			"fmul v15.4s, v11.4s, v15.4s\n"
			"fadd %[s0].4s, %[s0].4s, v12.4s\n"
			"fadd %[s1].4s, %[s1].4s, v13.4s\n"
			"fadd %[s2].4s, %[s2].4s, v14.4s\n"
			"fadd %[s3].4s, %[s3].4s, v15.4s\n"
			: [p] "+r"(p), [m] "+r"(m), [a0] "+r"(a0),
			  [a1] "+r"(a1), [a2] "+r"(a2), [a3] "+r"(a3),
			  [d0] "+r"(d0), [d1] "+r"(d1), [d2] "+r"(d2), [d3] "+r"(d3),
			  [s0] "+w"(s0), [s1] "+w"(s1), [s2] "+w"(s2), [s3] "+w"(s3)
			: [hi] "w"(hi)
			: "cc", "memory", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
			  "v0", "v1", "v2", "v3", "v4", "v5", "v8", "v9", "v10", "v11",
			  "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
			  "v22", "v23", "v28", "v29", "v30", "v31");
	}
	vst1q_f32(y[0], s0); vst1q_f32(y[1], s1);
	vst1q_f32(y[2], s2); vst1q_f32(y[3], s3);
}

/* 128 bytes of weights a block; the block before's float step runs under this one's loads */
A55_FN static void a55_4_q8_0(const uint8_t *p, uint64_t nb,
			      const struct charsiu_act *a, float *const *y)
{
	float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
	const int8_t *a0 = a[0].q, *a1 = a[1].q, *a2 = a[2].q, *a3 = a[3].q;
	const float *d0 = a[0].d, *d1 = a[1].d, *d2 = a[2].d, *d3 = a[3].d;

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;

		/* x15 walks the eight blocks' scales */
		p += 64;
		nb -= m;
		__asm__ volatile(
			"sub x15, %[p], 64\n"
			"movi v16.4s, 0\n"
			"movi v17.4s, 0\n"
			"movi v18.4s, 0\n"
			"movi v19.4s, 0\n"
			"movi v8.4s, 0\n"
			"movi v9.4s, 0\n"
			"movi v10.4s, 0\n"
			"movi v11.4s, 0\n"
		"1:\n"
			"scvtf v12.4s, v16.4s\n"
			"ldr d0, [%[p], 0]\n"
			"scvtf v13.4s, v17.4s\n"
			"ldr x9, [%[p], 8]\n"
			"scvtf v14.4s, v18.4s\n"
			"ldr d1, [%[p], 16]\n"
			"scvtf v15.4s, v19.4s\n"
			"ldr x10, [%[p], 24]\n"
			"ins v0.d[1], x9\n"
			"ldr d2, [%[p], 32]\n"
			"movi v16.4s, 0\n"
			"ldr x11, [%[p], 40]\n"
			"ins v1.d[1], x10\n"
			"ldr d3, [%[p], 48]\n"
			"movi v17.4s, 0\n"
			"ldr x12, [%[p], 56]\n"
			"ins v2.d[1], x11\n"
			"ldr d20, [%[a0], 0]\n"
			"movi v18.4s, 0\n"
			"ldr x13, [%[a0], 8]\n"
			"ins v3.d[1], x12\n"
			"ldr d21, [%[a1], 0]\n"
			"movi v19.4s, 0\n"
			"ldr x14, [%[a1], 8]\n"
			"ins v20.d[1], x13\n"
			"ldr d22, [%[a2], 0]\n"
			"fmul v12.4s, v8.4s, v12.4s\n"
			"ldr x9, [%[a2], 8]\n"
			"ins v21.d[1], x14\n"
			"ldr d23, [%[a3], 0]\n"
			"fmul v13.4s, v9.4s, v13.4s\n"
			"ldr x10, [%[a3], 8]\n"
			"ins v22.d[1], x9\n"
			"fmul v14.4s, v10.4s, v14.4s\n"
			"ins v23.d[1], x10\n"
			"fmul v15.4s, v11.4s, v15.4s\n"
			"fadd %[s0].4s, %[s0].4s, v12.4s\n"
			"fadd %[s1].4s, %[s1].4s, v13.4s\n"
			"fadd %[s2].4s, %[s2].4s, v14.4s\n"
			"fadd %[s3].4s, %[s3].4s, v15.4s\n"
			"sdot v16.4s, v0.16b, v20.4b[0]\n"
			"ldr d28, [%[a0], 16]\n"
			"sdot v17.4s, v0.16b, v21.4b[0]\n"
			"ldr x9, [%[a0], 24]\n"
			"add %[a0], %[a0], 32\n"
			"sdot v18.4s, v0.16b, v22.4b[0]\n"
			"ldr d29, [%[a1], 16]\n"
			"sdot v19.4s, v0.16b, v23.4b[0]\n"
			"ldr x10, [%[a1], 24]\n"
			"add %[a1], %[a1], 32\n"
			"ins v28.d[1], x9\n"
			"ldr d30, [%[a2], 16]\n"
			"sdot v16.4s, v1.16b, v20.4b[1]\n"
			"ldr x11, [%[a2], 24]\n"
			"add %[a2], %[a2], 32\n"
			"ins v29.d[1], x10\n"
			"ldr d31, [%[a3], 16]\n"
			"sdot v17.4s, v1.16b, v21.4b[1]\n"
			"ldr x12, [%[a3], 24]\n"
			"add %[a3], %[a3], 32\n"
			"ins v30.d[1], x11\n"
			"ldr d4, [%[p], 64]\n"
			"sdot v18.4s, v1.16b, v22.4b[1]\n"
			"ldr x13, [%[p], 72]\n"
			"ins v31.d[1], x12\n"
			"ldr d5, [%[p], 80]\n"
			"sdot v19.4s, v1.16b, v23.4b[1]\n"
			"ldr x14, [%[p], 88]\n"
			"ins v4.d[1], x13\n"
			"ldr d6, [%[p], 96]\n"
			"sdot v16.4s, v2.16b, v20.4b[2]\n"
			"ldr x9, [%[p], 104]\n"
			"ins v5.d[1], x14\n"
			"ldr d7, [%[p], 112]\n"
			"sdot v17.4s, v2.16b, v21.4b[2]\n"
			"ldr x10, [%[p], 120]\n"
			"add %[p], %[p], 128\n"
			"ins v6.d[1], x9\n"
			"sdot v18.4s, v2.16b, v22.4b[2]\n"
			"ins v7.d[1], x10\n"
			"sdot v19.4s, v2.16b, v23.4b[2]\n"
			"sdot v16.4s, v3.16b, v20.4b[3]\n"
			"sdot v17.4s, v3.16b, v21.4b[3]\n"
			"sdot v18.4s, v3.16b, v22.4b[3]\n"
			"sdot v19.4s, v3.16b, v23.4b[3]\n"
			"sdot v16.4s, v4.16b, v28.4b[0]\n"
			"ldr d20, [x15], 8\n"
			"sdot v17.4s, v4.16b, v29.4b[0]\n"
			"ldr s8, [%[d0]], 4\n"
			"sdot v18.4s, v4.16b, v30.4b[0]\n"
			"ldr s9, [%[d1]], 4\n"
			"sdot v19.4s, v4.16b, v31.4b[0]\n"
			"ldr s10, [%[d2]], 4\n"
			"sdot v16.4s, v5.16b, v28.4b[1]\n"
			"fcvtl v20.4s, v20.4h\n"
			"ldr s11, [%[d3]], 4\n"
			"sdot v17.4s, v5.16b, v29.4b[1]\n"
			"sdot v18.4s, v5.16b, v30.4b[1]\n"
			"sdot v19.4s, v5.16b, v31.4b[1]\n"
			"sdot v16.4s, v6.16b, v28.4b[2]\n"
			"sdot v17.4s, v6.16b, v29.4b[2]\n"
			"sdot v18.4s, v6.16b, v30.4b[2]\n"
			"fmul v8.4s, v20.4s, v8.s[0]\n"
			"subs %[m], %[m], 1\n"
			"sdot v19.4s, v6.16b, v31.4b[2]\n"
			"fmul v9.4s, v20.4s, v9.s[0]\n"
			"sdot v16.4s, v7.16b, v28.4b[3]\n"
			"fmul v10.4s, v20.4s, v10.s[0]\n"
			"sdot v17.4s, v7.16b, v29.4b[3]\n"
			"fmul v11.4s, v20.4s, v11.s[0]\n"
			"sdot v18.4s, v7.16b, v30.4b[3]\n"
			"sdot v19.4s, v7.16b, v31.4b[3]\n"
			"b.ne 1b\n"
			"scvtf v12.4s, v16.4s\n"
			"scvtf v13.4s, v17.4s\n"
			"scvtf v14.4s, v18.4s\n"
			"scvtf v15.4s, v19.4s\n"
			"fmul v12.4s, v8.4s, v12.4s\n"
			"fmul v13.4s, v9.4s, v13.4s\n"
			"fmul v14.4s, v10.4s, v14.4s\n"
			"fmul v15.4s, v11.4s, v15.4s\n"
			"fadd %[s0].4s, %[s0].4s, v12.4s\n"
			"fadd %[s1].4s, %[s1].4s, v13.4s\n"
			"fadd %[s2].4s, %[s2].4s, v14.4s\n"
			"fadd %[s3].4s, %[s3].4s, v15.4s\n"
			: [p] "+r"(p), [m] "+r"(m), [a0] "+r"(a0),
			  [a1] "+r"(a1), [a2] "+r"(a2), [a3] "+r"(a3),
			  [d0] "+r"(d0), [d1] "+r"(d1), [d2] "+r"(d2), [d3] "+r"(d3),
			  [s0] "+w"(s0), [s1] "+w"(s1), [s2] "+w"(s2), [s3] "+w"(s3)
			:
			: "cc", "memory", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
			  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
			  "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
			  "v22", "v23", "v28", "v29", "v30", "v31");
	}
	vst1q_f32(y[0], s0); vst1q_f32(y[1], s1);
	vst1q_f32(y[2], s2); vst1q_f32(y[3], s3);
}

A55_FN static void a55_q8_0(const uint8_t *p, uint64_t nb,
			    const struct charsiu_act *a, size_t ahead, float *y)
{
	const int8_t *x = a->q;
	const float *da = a->d;
	float32x4_t s = vdupq_n_f32(0.0f);

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;
		const uint8_t *h = p;

		p += 64;
		nb -= m;
		for (; m; m--) {
			int8x16x4_t b, c;
			int8x16x2_t xx;
			int32x4_t t;

			MCA_BEGIN("a55_q8_0");
			b = vld1q_s8_x4((const int8_t *)p);
			c = vld1q_s8_x4((const int8_t *)p + 64);
			xx = vld1q_s8_x2(x);
			AHEAD(p);
			AHEAD(p + 64);
			t = vdotq_laneq_s32(vdupq_n_s32(0), b.val[0], xx.val[0], 0);
			t = vdotq_laneq_s32(t, b.val[1], xx.val[0], 1);
			t = vdotq_laneq_s32(t, b.val[2], xx.val[0], 2);
			t = vdotq_laneq_s32(t, b.val[3], xx.val[0], 3);
			t = vdotq_laneq_s32(t, c.val[0], xx.val[1], 0);
			t = vdotq_laneq_s32(t, c.val[1], xx.val[1], 1);
			t = vdotq_laneq_s32(t, c.val[2], xx.val[1], 2);
			t = vdotq_laneq_s32(t, c.val[3], xx.val[1], 3);
			s = STEP(s, h, *da, vcvtq_f32_s32(t));
			x += 32;
			da++;
			p += 128;
			h += 8;
			MCA_END();
		}
	}
	vst1q_f32(y, s);
}

A55_FN static void a55_q6_K(const uint8_t *p, uint64_t nb,
			    const struct charsiu_act *a, const int32_t *xs,
			    size_t ahead, float *y)
{
	const uint8_t *h = p;
	const int8_t *x = a->q;
	const float *da = a->d;
	float32x4_t s = vdupq_n_f32(0.0f);

	p += (nb * 8 + 63) / 64 * 64;
	for (; nb; nb--) {
		float32x4_t d = half4(h);
		const uint8_t *sc = p;

		p += 64;
		for (unsigned run = 0; run < 16; run += 2) {
			unsigned i = q6_at[run], j = q6_at[run + 1];
			int8x16_t x0, x1, b0, b1, b2, b3, c0, c1, c2, c3;
			int32x4_t t0, t1, u0, u1;
			float32x4_t d0, d1;

			MCA_BEGIN("a55_q6_K");
			x0 = vld1q_s8(x + i * 16);
			x1 = vld1q_s8(x + j * 16);
			SIX(p, b0, b1, b2, b3);
			SIX(p + 48, c0, c1, c2, c3);
			if (ahead) {
				__builtin_prefetch(p + ahead);
				__builtin_prefetch(p + ahead + 64);
			}
			t0 = vdupq_n_s32(-32 * xs[i]);
			u0 = vdupq_n_s32(-32 * xs[j]);
			t1 = u1 = vdupq_n_s32(0);
			d0 = vmulq_n_f32(q6_scale(sc, d), da[i / 2]);
			d1 = vmulq_n_f32(q6_scale(sc + 4, d), da[j / 2]);
			t0 = vdotq_laneq_s32(t0, b0, x0, 0);
			t1 = vdotq_laneq_s32(t1, b1, x0, 1);
			u0 = vdotq_laneq_s32(u0, c0, x1, 0);
			u1 = vdotq_laneq_s32(u1, c1, x1, 1);
			t0 = vdotq_laneq_s32(t0, b2, x0, 2);
			t1 = vdotq_laneq_s32(t1, b3, x0, 3);
			u0 = vdotq_laneq_s32(u0, c2, x1, 2);
			u1 = vdotq_laneq_s32(u1, c3, x1, 3);
			d0 = vmulq_f32(d0, vcvtq_f32_s32(vaddq_s32(t0, t1)));
			d1 = vmulq_f32(d1, vcvtq_f32_s32(vaddq_s32(u0, u1)));
			s = vaddq_f32(vaddq_f32(s, d0), d1);
			sc += 8;
			p += 96;
			MCA_END();
		}
		h += 8;
		x += 256;
		da += 8;
		xs += 16;
	}
	vst1q_f32(y, s);
}

/*
 * WITHOUT SDOT. A SMLAL of eight bytes a row into int16 lanes: the A72 has
 * one multiply pipe and takes one a cycle, whatever it accumulates into, so
 * the kernel is as fast as its count of long multiplies, 16 for 128 weights.
 * The codes are 0 .. 15 (q + 8): four products a lane are at most 4 * 15 *
 * 127, two pairwise adds make that 16 * 15 * 127 = 30480, still an int16, and
 * only the last add widens. What the + 8 added is eight times the block's sum
 * of the activation, one number for all rows (xs).
 *
 * Activation codes are -127 .. 127 (charsiu_act_blocks), which both bounds
 * here need.
 */
static inline int32x4_t sum4_s16(int16x8_t a0, int16x8_t a1, int16x8_t a2,
				 int16x8_t a3)
{
	return vpaddlq_s16(vpaddq_s16(vpaddq_s16(a0, a1), vpaddq_s16(a2, a3)));
}

static inline int8x16_t dup8(const int8_t *x)
{
	return vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *)(const void *)x));
}

BODY mull_q4_0(const uint8_t *p, uint64_t nb, const struct charsiu_act *a,
		      const int32_t *xs, size_t ahead, float *y)
{
	const uint8x16_t m4 = vdupq_n_u8(0x0f);
	const int8_t *x = a->q;
	const float *da = a->d;
	float32x4_t s = vdupq_n_f32(0.0f);

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;
		const uint8_t *h = p;

		p += 64;
		nb -= m;
		for (; m; m--) {
			int16x8_t t0, t1, t2, t3;
			int8x16_t x0, x1, x2, x3, w;
			uint8x16_t b0, b1, b2, b3;

			MCA_BEGIN("mull_q4_0");
			x0 = dup8(x);
			x1 = dup8(x + 8);
			x2 = dup8(x + 16);
			x3 = dup8(x + 24);
			b0 = vld1q_u8(p);
			b1 = vld1q_u8(p + 16);
			b2 = vld1q_u8(p + 32);
			b3 = vld1q_u8(p + 48);
			AHEAD(p);
#define LO(v) vreinterpretq_s8_u8(vandq_u8(v, m4))
#define HI(v) vreinterpretq_s8_u8(vshrq_n_u8(v, 4))
			w = LO(b0);
			t0 = vmull_s8(vget_low_s8(w), vget_low_s8(x0));
			t1 = vmull_high_s8(w, x0);
			w = LO(b1);
			t2 = vmull_s8(vget_low_s8(w), vget_low_s8(x0));
			t3 = vmull_high_s8(w, x0);
#define MLA2(ta, tb, v, xx) do { w = v;					\
	ta = vmlal_s8(ta, vget_low_s8(w), vget_low_s8(xx));		\
	tb = vmlal_high_s8(tb, w, xx); } while (0)
			MLA2(t0, t1, LO(b2), x1);
			MLA2(t2, t3, LO(b3), x1);
			MLA2(t0, t1, HI(b0), x2);
			MLA2(t2, t3, HI(b1), x2);
			MLA2(t0, t1, HI(b2), x3);
			MLA2(t2, t3, HI(b3), x3);
#undef LO
#undef HI
			s = STEP(s, h, *da, vcvtq_f32_s32(vsubq_s32(
				 sum4_s16(t0, t1, t2, t3),
				 vdupq_n_s32(8 * *xs))));
			x += 32;
			da++;
			xs++;
			p += 64;
			h += 8;
			MCA_END();
		}
	}
	vst1q_f32(y, s);
}

/* four activations, as dot4_*: the nibbles are unpacked once (xs a row of
 * K_MAX / 32 sums an activation) */
BODY mull4_q4_0(const uint8_t *p, uint64_t nb, const struct charsiu_act *a,
		const int32_t *xs, size_t ahead, float *const *y)
{
	const uint8x16_t m4 = vdupq_n_u8(0x0f);
	float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
	uint64_t i = 0;

	while (i < nb) {
		uint64_t e = nb - i < 8 ? nb : i + 8;
		const uint8_t *h = p;

		p += 64;
		for (; i < e; i++, p += 64, h += 8) {
			MCA_BEGIN("mull4_q4_0");
			uint8x16_t b0 = vld1q_u8(p), b1 = vld1q_u8(p + 16);
			uint8x16_t b2 = vld1q_u8(p + 32), b3 = vld1q_u8(p + 48);
			int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(b0, m4));
			int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(b1, m4));
			int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(b2, m4));
			int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(b3, m4));
			int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
			int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
			int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));
			int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));
			float32x4_t d = half4(h);
			int32x4_t t0, t1, t2, t3;

			AHEAD(p);
#define MULS(j) do {							\
	const int8_t *_x = a[j].q + i * 32;				\
	int8x16_t x = dup8(_x), w;					\
	int16x8_t r0 = vmull_s8(vget_low_s8(l0), vget_low_s8(x));	\
	int16x8_t r1 = vmull_high_s8(l0, x);				\
	int16x8_t r2 = vmull_s8(vget_low_s8(l1), vget_low_s8(x));	\
	int16x8_t r3 = vmull_high_s8(l1, x);				\
									\
	x = dup8(_x + 8);						\
	MLA2(r0, r1, l2, x);						\
	MLA2(r2, r3, l3, x);						\
	x = dup8(_x + 16);						\
	MLA2(r0, r1, h0, x);						\
	MLA2(r2, r3, h1, x);						\
	x = dup8(_x + 24);						\
	MLA2(r0, r1, h2, x);						\
	MLA2(r2, r3, h3, x);						\
	t##j = vsubq_s32(sum4_s16(r0, r1, r2, r3),			\
			 vdupq_n_s32(8 * xs[j * (K_MAX / 32) + i]));	\
} while (0)
			MULS(0); MULS(1); MULS(2); MULS(3);
			F4(0); F4(1); F4(2); F4(3);
			MCA_END();
#undef MULS
		}
	}
	vst1q_f32(y[0], s0); vst1q_f32(y[1], s1);
	vst1q_f32(y[2], s2); vst1q_f32(y[3], s3);
}

/* q8_0: two products a lane are at most 2 * 128 * 127, so SADALP every two */
BODY mull_q8_0(const uint8_t *p, uint64_t nb, const struct charsiu_act *a,
		      size_t ahead, float *y)
{
	const int8_t *x = a->q;
	const float *da = a->d;
	float32x4_t s = vdupq_n_f32(0.0f);

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;
		const uint8_t *h = p;

		p += 64;
		nb -= m;
		for (; m; m--) {
			const int8_t *q = (const int8_t *)p;
			int16x8_t t0, t1, t2, t3;
			int32x4_t r0, r1, r2, r3;
			int8x16_t x0, x1, w;

			MCA_BEGIN("mull_q8_0");
			AHEAD(p);
			AHEAD(p + 64);
#define TWO(q, xa, xb) do {						\
	x0 = dup8(xa);							\
	x1 = dup8(xb);							\
	w = vld1q_s8(q);						\
	t0 = vmull_s8(vget_low_s8(w), vget_low_s8(x0));			\
	t1 = vmull_high_s8(w, x0);					\
	w = vld1q_s8((q) + 16);						\
	t2 = vmull_s8(vget_low_s8(w), vget_low_s8(x0));			\
	t3 = vmull_high_s8(w, x0);					\
	MLA2(t0, t1, vld1q_s8((q) + 32), x1);				\
	MLA2(t2, t3, vld1q_s8((q) + 48), x1);				\
} while (0)
			TWO(q, x, x + 8);
			r0 = vpaddlq_s16(t0);
			r1 = vpaddlq_s16(t1);
			r2 = vpaddlq_s16(t2);
			r3 = vpaddlq_s16(t3);
			TWO(q + 64, x + 16, x + 24);
			r0 = vpadalq_s16(r0, t0);
			r1 = vpadalq_s16(r1, t1);
			r2 = vpadalq_s16(r2, t2);
			r3 = vpadalq_s16(r3, t3);
#undef TWO
			s = STEP(s, h, *da, vcvtq_f32_s32(
				 vpaddq_s32(vpaddq_s32(r0, r1),
					    vpaddq_s32(r2, r3))));
			x += 32;
			da++;
			p += 128;
			h += 8;
			MCA_END();
		}
	}
	vst1q_f32(y, s);
}

/* q6_K: codes 0 .. 63, four products a lane after one pairwise add, 32004 */
BODY mull_q6_K(const uint8_t *p, uint64_t nb, const struct charsiu_act *a,
		      const int32_t *xs, size_t ahead, float *y)
{
	const uint8_t *h = p;
	const int8_t *x = a->q;
	const float *da = a->d;
	float32x4_t s = vdupq_n_f32(0.0f);

	p += (nb * 8 + 63) / 64 * 64;
	for (; nb; nb--) {
		float32x4_t d = half4(h);
		const uint8_t *sc = p;

		p += 64;
		for (unsigned run = 0; run < 16; run++) {
			unsigned at = q6_at[run];
			int8x16_t x0, x1, b0, b1, b2, b3, w;
			int16x8_t t0, t1, t2, t3;
			int32x4_t t;

			MCA_BEGIN("mull_q6_K");
			x0 = dup8(x + at * 16);
			x1 = dup8(x + at * 16 + 8);
			SIX(p, b0, b1, b2, b3);
			AHEAD(p);
			t0 = vmull_s8(vget_low_s8(b0), vget_low_s8(x0));
			t1 = vmull_high_s8(b0, x0);
			t2 = vmull_s8(vget_low_s8(b1), vget_low_s8(x0));
			t3 = vmull_high_s8(b1, x0);
			MLA2(t0, t1, b2, x1);
			MLA2(t2, t3, b3, x1);
			/* the second add would reach 8 * 63 * 127: widen */
			t = vpaddq_s32(vpaddlq_s16(vpaddq_s16(t0, t1)),
				       vpaddlq_s16(vpaddq_s16(t2, t3)));
			t = vsubq_s32(t, vdupq_n_s32(32 * xs[at]));
			s = vaddq_f32(s, vmulq_f32(vmulq_n_f32(q6_scale(sc, d),
							       da[at / 2]),
						   vcvtq_f32_s32(t)));
			sc += 4;
			p += 48;
			MCA_END();
		}
		h += 8;
		x += 256;
		da += 8;
		xs += 16;
	}
	vst1q_f32(y, s);
}

/* CHARSIU_CPU_INORDER=1 or =0: the A55's kernels or the others, anywhere */
static int in_order(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_CPU_INORDER", charsiu_cpu_inorder());
	return v;
}

/* the codes are one stream over n groups: y[0 .. 4 n) */
#define EACH(call) do {							\
	for (; n; n--, p += k->panel, y += 4) {				\
		if (ahead) {						\
			call;						\
		} else {						\
			const size_t ahead = 0;				\
			call;						\
		}							\
	}								\
} while (0)

DOT_FN static void groups_dot(const struct cpukern *k, const struct charsiu_act *a,
			      const int32_t *xs, size_t ahead, const uint8_t *p,
			      uint64_t n, float *y)
{
	if (k->type == Q4_0)
		EACH(dot_q4_0(p, k->nc / 32, a, ahead, y));
	else if (k->type == Q8_0)
		EACH(dot_q8_0(p, k->nc / 32, a, ahead, y));
	else
		EACH(dot_q6_K(p, k->nc / 256, a, xs, ahead, y));
}

static void groups_mull(const struct cpukern *k, const struct charsiu_act *a,
			const int32_t *xs, size_t ahead, const uint8_t *p,
			uint64_t n, float *y)
{
	if (k->type == Q4_0)
		EACH(mull_q4_0(p, k->nc / 32, a, xs, ahead, y));
	else if (k->type == Q8_0)
		EACH(mull_q8_0(p, k->nc / 32, a, ahead, y));
	else
		EACH(mull_q6_K(p, k->nc / 256, a, xs, ahead, y));
}

static void groups(const struct cpukern *k, const struct charsiu_act *a,
		   const int32_t *xs, size_t ahead, uint64_t g, uint64_t n, float *y)
{
	const uint8_t *p = k->data + g * k->panel;

	if (k->layout == CPUKERN_DOT && k->type != Q4_0 && in_order()) {
		for (; n; n--, p += k->panel, y += 4)
			if (k->type == Q8_0)
				a55_q8_0(p, k->nc / 32, a, ahead, y);
			else
				a55_q6_K(p, k->nc / 256, a, xs, ahead, y);
		return;
	}
	if (k->layout == CPUKERN_DOT)
		groups_dot(k, a, xs, ahead, p, n, y);
	else
		groups_mull(k, a, xs, ahead, p, n, y);
}

/* the activation's sums over 32 or 16 codes, for the kernels with an offset */
static void code_sums(const struct cpukern *k, const struct charsiu_act *a,
		      int32_t *xs)
{
	if (k->type == Q6_K)
		for (uint64_t i = 0; i < k->nc / 16; i++)
			xs[i] = vaddlvq_s8(vld1q_s8(a->q + i * 16));
	else if (k->type == Q4_0 && k->layout == CPUKERN_MULL)
		for (uint64_t i = 0; i < k->nc / 32; i++)
			xs[i] = vaddlvq_s8(vld1q_s8(a->q + i * 32)) +
				vaddlvq_s8(vld1q_s8(a->q + i * 32 + 16));
}
#else
static void groups(const struct cpukern *k, const struct charsiu_act *a,
		   const int32_t *xs, size_t ahead, uint64_t g, uint64_t n, float *y)
{
	(void)xs;
	(void)ahead;
	gguf_matvec(&k->w, a, y - g * 4, g * 4, 4 * n);
}

static void code_sums(const struct cpukern *k, const struct charsiu_act *a,
		      int32_t *xs)
{
	(void)k;
	(void)a;
	(void)xs;
}
#endif

void cpukern_rows(const struct cpukern *k, const struct charsiu_act *a,
		  float *y, uint64_t r0, uint64_t n)
{
	uint64_t r = r0, end = r0 + n, body = k->nr / 4 * 4;
	int32_t xs[K_MAX / 16];
	size_t ahead = prfm_ahead();

	/* CHARSIU_NO_QACT: there are no blocks to multiply */
	if (!a->quantised) {
		gguf_matvec(&k->w, a, y, r0, n);
		return;
	}
	if (r < end && r < body)
		code_sums(k, a, xs);
	while (r < end && r < body) {
		uint64_t g = r / 4, lo = r % 4, hi = end - g * 4 < 4 ? end - g * 4 : 4;

		if (!lo && hi == 4) {
			uint64_t ng = ((end < body ? end : body) - r) / 4;

			groups(k, a, xs, ahead, g, ng, y + r);
			r += ng * 4;
			continue;
		} else {
			float t[4];

			groups(k, a, xs, ahead, g, 1, t);
			memcpy(y + r, t + lo, (hi - lo) * sizeof(float));
		}
		r = g * 4 + hi;
	}
	if (r < end)
		gguf_matvec(&k->w, a, y, r, end - r);
}

/*
 * m activations, four at a time where there is a kernel for four. The groups
 * of a range are taken in blocks that stay in the second level cache while
 * every activation passes over them, so the weights come from memory once.
 */
#define BLOCK (96u << 10)

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
DOT_FN static void four_dot(const struct cpukern *k, const struct charsiu_act *a,
			    const uint8_t *p, float *const *y)
{
	if (in_order()) {
		if (k->type == Q4_0)
			a55_4_q4_0(p, k->nc / 32, a, y);
		else
			a55_4_q8_0(p, k->nc / 32, a, y);
		return;
	}
	if (k->type == Q4_0)
		dot4_q4_0(p, k->nc / 32, a, 0, y);
	else
		dot4_q8_0(p, k->nc / 32, a, 0, y);
}

static void four_mull(const struct cpukern *k, const struct charsiu_act *a,
		      const int32_t *xs, const uint8_t *p, float *const *y)
{
	if (k->type == Q4_0) {
		mull4_q4_0(p, k->nc / 32, a, xs, 0, y);
	} else {
		/* nothing to share: q8_0's codes are read as they lie */
		for (unsigned j = 0; j < 4; j++)
			mull_q8_0(p, k->nc / 32, &a[j], 0, y[j]);
	}
}
#endif

/*
 * CHARSIU_CPU_GEMM: four activations of the no-SDOT layout against one read of
 * the weights. 0 or unset is mull4_q4_0 and four times mull_q8_0. Otherwise the
 * four are interleaved first, two to a vector, so a vector of two rows' weights
 * meets both: its halves give row 0 with the first and row 1 with the second,
 * and the same activations with the halves exchanged give the other two. That
 * replaces an LD1R an activation (a load and a vector operation on the A72).
 *   1  the exchanged vector is made by EXT: 160 bytes of activations a block
 *   2  it is stored too, a load in the place of the EXT: 288 bytes a block
 * The integer sums are exact in any order and the float step is STEP's, so the
 * bits are those of the kernels above.
 */
static int gemm_mode = -1;

int cpukern_gemm(int mode)
{
	if (mode >= 0) {
		gemm_mode = mode > 2 ? 2 : mode;
	} else if (gemm_mode < 0) {
		const char *e = getenv("CHARSIU_CPU_GEMM");
		long v = e && *e ? strtol(e, NULL, 0) : 0;

		gemm_mode = v < 0 ? 0 : v > 2 ? 2 : (int)v;
	}
	return gemm_mode;
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
/* a block of four activations: 4 x 2 vectors (x 2), 4 scales, 4 offsets */
#define GEMM_BLOCK(both) ((both) ? 288 : 160)

/* the offset undoes q4_0's codes being 0 .. 15: -8 times the block's sum */
static void interleave4(const struct charsiu_act *a, uint64_t nb, int both,
			int offset, uint8_t *o)
{
	for (uint64_t i = 0; i < nb; i++) {
		float d[4];
		int32_t z[4];

		for (unsigned j = 0; j < 4; j += 2) {
			const int8_t *u = a[j].q + i * 32, *v = a[j + 1].q + i * 32;

			for (unsigned c = 0; c < 32; c += 8) {
				int8x8_t ua = vld1_s8(u + c), va = vld1_s8(v + c);

				vst1q_s8((int8_t *)o, vcombine_s8(ua, va));
				o += 16;
				if (both) {
					vst1q_s8((int8_t *)o, vcombine_s8(va, ua));
					o += 16;
				}
			}
		}
		for (unsigned j = 0; j < 4; j++) {
			const int8_t *q = a[j].q + i * 32;

			d[j] = a[j].d[i];
			z[j] = offset ? -8 * (vaddlvq_s8(vld1q_s8(q)) +
					      vaddlvq_s8(vld1q_s8(q + 16))) : 0;
		}
		memcpy(o, d, 16);
		memcpy(o + 16, z, 16);
		o += 32;
	}
}

/* vector c of the block's eight, and it with its halves exchanged */
#define XV(c) vld1q_s8((const int8_t *)x + (c) * (both ? 32 : 16))
#define XX(c, v) (both ? vld1q_s8((const int8_t *)x + (c) * 32 + 16) : vextq_s8(v, v, 8))
#define MUL2(ta, tb, w, v) do {						\
	ta = vmull_s8(vget_low_s8(w), vget_low_s8(v));			\
	tb = vmull_high_s8(w, v); } while (0)
#define ADD2(ta, tb, w, v) do {						\
	ta = vmlal_s8(ta, vget_low_s8(w), vget_low_s8(v));		\
	tb = vmlal_high_s8(tb, w, v); } while (0)
/* rows 0/1 in wa and 2/3 in wb, with both orders of vector c */
#define CROSS(OP, c, wa, wb) do {					\
	int8x16_t _v = XV(c), _u = XX(c, _v);				\
	OP(p0, p1, wa, _v); OP(p2, p3, wb, _v);				\
	OP(q0, q1, wa, _u); OP(q2, q3, wb, _u); } while (0)
#define ACC(j, t) s##j = vaddq_f32(s##j, vmulq_f32(			\
	vmulq_laneq_f32(d, da, j), vcvtq_f32_s32(t)))

BODY gemm_q4_0(const uint8_t *p, uint64_t nb, const uint8_t *x, const int both,
	       float *const *y)
{
	const uint8x16_t m4 = vdupq_n_u8(0x0f);
	float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;
		const uint8_t *h = p;

		p += 64;
		nb -= m;
		for (; m; m--, p += 64, h += 8, x += GEMM_BLOCK(both)) {
			MCA_BEGIN("gemm_q4_0");
			const uint8_t *tail = x + GEMM_BLOCK(both) - 32;
			const int32_t *z = (const int32_t *)(const void *)(tail + 16);
			uint8x16_t b0 = vld1q_u8(p), b1 = vld1q_u8(p + 16);
			uint8x16_t b2 = vld1q_u8(p + 32), b3 = vld1q_u8(p + 48);
			int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(b0, m4));
			int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(b1, m4));
			int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(b2, m4));
			int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(b3, m4));
			int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
			int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
			int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));
			int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));
			float32x4_t d = half4(h);
			float32x4_t da = vreinterpretq_f32_u8(vld1q_u8(tail));

			/* four products a lane are at most 7620, four lanes 30480 */
#define PAIR(c, ja, jb) do {						\
	int16x8_t p0, p1, p2, p3, q0, q1, q2, q3;			\
									\
	CROSS(MUL2, c, l0, l1);						\
	CROSS(ADD2, c + 1, l2, l3);					\
	CROSS(ADD2, c + 2, h0, h1);					\
	CROSS(ADD2, c + 3, h2, h3);					\
	ACC(ja, vpadalq_s16(vld1q_dup_s32(z + ja),			\
		vpaddq_s16(vpaddq_s16(p0, q1), vpaddq_s16(p2, q3))));	\
	ACC(jb, vpadalq_s16(vld1q_dup_s32(z + jb),			\
		vpaddq_s16(vpaddq_s16(q0, p1), vpaddq_s16(q2, p3))));	\
} while (0)
			PAIR(0, 0, 1);
			PAIR(4, 2, 3);
			MCA_END();
#undef PAIR
		}
	}
	vst1q_f32(y[0], s0); vst1q_f32(y[1], s1);
	vst1q_f32(y[2], s2); vst1q_f32(y[3], s3);
}

/* two products a lane, then SADALP, as mull_q8_0 */
BODY gemm_q8_0(const uint8_t *p, uint64_t nb, const uint8_t *x, const int both,
	       float *const *y)
{
	float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;

	while (nb) {
		uint64_t m = nb < 8 ? nb : 8;
		const uint8_t *h = p;

		p += 64;
		nb -= m;
		for (; m; m--, p += 128, h += 8, x += GEMM_BLOCK(both)) {
			MCA_BEGIN("gemm_q8_0");
			const int8_t *q = (const int8_t *)p;
			float32x4_t d = half4(h);
			float32x4_t da = vreinterpretq_f32_u8(
				vld1q_u8(x + GEMM_BLOCK(both) - 32));

#define W(n) vld1q_s8(q + (n) * 16)
#define PAIR(c, ja, jb) do {						\
	int16x8_t p0, p1, p2, p3, q0, q1, q2, q3;			\
	int32x4_t a0, a1, a2, a3, c0, c1, c2, c3;			\
	int8x16_t wa = W(0), wb = W(1);					\
									\
	CROSS(MUL2, c, wa, wb);						\
	wa = W(2); wb = W(3);						\
	CROSS(ADD2, c + 1, wa, wb);					\
	a0 = vpaddlq_s16(p0); a1 = vpaddlq_s16(q1);			\
	a2 = vpaddlq_s16(p2); a3 = vpaddlq_s16(q3);			\
	c0 = vpaddlq_s16(q0); c1 = vpaddlq_s16(p1);			\
	c2 = vpaddlq_s16(q2); c3 = vpaddlq_s16(p3);			\
	wa = W(4); wb = W(5);						\
	CROSS(MUL2, c + 2, wa, wb);					\
	wa = W(6); wb = W(7);						\
	CROSS(ADD2, c + 3, wa, wb);					\
	a0 = vpadalq_s16(a0, p0); a1 = vpadalq_s16(a1, q1);		\
	a2 = vpadalq_s16(a2, p2); a3 = vpadalq_s16(a3, q3);		\
	c0 = vpadalq_s16(c0, q0); c1 = vpadalq_s16(c1, p1);		\
	c2 = vpadalq_s16(c2, q2); c3 = vpadalq_s16(c3, p3);		\
	ACC(ja, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));	\
	ACC(jb, vpaddq_s32(vpaddq_s32(c0, c1), vpaddq_s32(c2, c3)));	\
} while (0)
			PAIR(0, 0, 1);
			PAIR(4, 2, 3);
			MCA_END();
#undef PAIR
#undef W
		}
	}
	vst1q_f32(y[0], s0); vst1q_f32(y[1], s1);
	vst1q_f32(y[2], s2); vst1q_f32(y[3], s3);
}
#undef XV
#undef XX
#undef MUL2
#undef ADD2
#undef CROSS
#undef ACC

static void four_gemm(const struct cpukern *k, const uint8_t *x, int both,
		      const uint8_t *p, float *const *y)
{
	if (k->type == Q4_0 && both)
		gemm_q4_0(p, k->nc / 32, x, 1, y);
	else if (k->type == Q4_0)
		gemm_q4_0(p, k->nc / 32, x, 0, y);
	else if (both)
		gemm_q8_0(p, k->nc / 32, x, 1, y);
	else
		gemm_q8_0(p, k->nc / 32, x, 0, y);
}
#endif

void cpukern_rows_m(const struct cpukern *k, const struct charsiu_act *a,
		    unsigned m, float *y, uint64_t ystride, uint64_t r0, uint64_t n)
{
	uint64_t r = r0, end = r0 + n, step = BLOCK / k->panel * 4;
	int quant = 1;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	uint8_t *inter = NULL;  /* four activations interleaved, see cpukern_gemm */
	int both = cpukern_gemm(-1) == 2;

	if (cpukern_gemm(-1) && m >= 4 && k->layout == CPUKERN_MULL && k->type != Q6_K &&
	    posix_memalign((void **)&inter, 64, k->nc / 32 * GEMM_BLOCK(both)))
		inter = NULL;
#endif

	if (!step)
		step = 4;
	for (unsigned j = 0; j < m; j++)
		quant &= a[j].quantised != 0;
	while (r < end) {
		/* a cut first group on its own, then blocks of whole ones */
		uint64_t e = r % 4 ? r / 4 * 4 + 4 : r + step, body = k->nr / 4 * 4;
		unsigned j = 0;

		if (e > end)
			e = end;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		if (quant && k->type != Q6_K && r % 4 == 0 && r < body) {
			uint64_t g1 = (e < body ? e : body) / 4;
			int32_t xs[4 * (K_MAX / 32)];

			for (; j + 4 <= m; j += 4) {
				if (inter)
					interleave4(a + j, k->nc / 32, both, k->type == Q4_0, inter);
				else if (k->type == Q4_0 && k->layout == CPUKERN_MULL)
					for (unsigned i = 0; i < 4; i++)
						code_sums(k, &a[j + i], xs + i * (K_MAX / 32));
				for (uint64_t g = r / 4; g < g1; g++) {
					float *yy[4];

					for (unsigned i = 0; i < 4; i++)
						yy[i] = y + (j + i) * ystride + g * 4;
					if (inter)
						four_gemm(k, inter, both, k->data + g * k->panel, yy);
					else if (k->layout == CPUKERN_DOT)
						four_dot(k, a + j, k->data + g * k->panel, yy);
					else
						four_mull(k, a + j, xs, k->data + g * k->panel, yy);
				}
				/* the rows of a cut or missing last group */
				if (g1 * 4 < e)
					for (unsigned i = 0; i < 4; i++)
						cpukern_rows(k, &a[j + i], y + (j + i) * ystride,
							     g1 * 4, e - g1 * 4);
			}
		}
#else
		(void)quant;
		(void)body;
#endif
		for (; j < m; j++)
			cpukern_rows(k, &a[j], y + j * ystride, r, e - r);
		r = e;
	}
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	free(inter);
#endif
}

/* ---- the repacked tensors of the models that are open --------------------- */

/*
 * One bump arena of large chunks, not an allocation a tensor: transparent
 * huge pages need 2 MB aligned runs, and a decode token reads every byte of
 * it in order.
 */
#define CHUNK (64ull << 20)
#define HUGE  (2ull << 20)
#define ROOM_STEP (16u << 20)   /* new KV cache between two looks */
#define ROOM_LEFT (160ull << 20)

struct chunk {
	struct chunk *next;
	void *map;
	size_t map_len;
	uint8_t *at, *end;
};

struct entry {
	const void *src;
	uint64_t ne0, ne1;
	uint32_t type;
	struct cpukern *k;
	int refused;            /* there is none and never will be */
	unsigned single;        /* activations multiplied one at a time so far */
};

static struct chunk *g_chunks;
static struct entry *g_ent;
static unsigned g_nent, g_cap;
static size_t g_bytes;
static unsigned g_packed;
static double g_ms;
static size_t g_most;           /* g_bytes at its largest */
static unsigned g_made;
static int g_gone;              /* given back for want of memory: not again */

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static void *arena(size_t n)
{
	struct chunk *c = g_chunks;
	void *p;

	n = (n + 63) / 64 * 64;
	if (!c || (size_t)(c->end - c->at) < n) {
		size_t len = (n > CHUNK ? (n + HUGE - 1) / HUGE * HUGE : CHUNK);

		c = calloc(1, sizeof(*c));
		if (!c)
			return NULL;
		c->map_len = len + HUGE;
		c->map = mmap(NULL, c->map_len, PROT_READ | PROT_WRITE,
			      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
		if (c->map == MAP_FAILED) {
			free(c);
			return NULL;
		}
		c->at = (uint8_t *)(((uintptr_t)c->map + HUGE - 1) / HUGE * HUGE);
		c->end = c->at + len;
#ifdef MADV_HUGEPAGE
		if (charsiu_env_flag("CHARSIU_CPU_HUGE", 1))
			madvise(c->at, len, MADV_HUGEPAGE);
#endif
		c->next = g_chunks;
		g_chunks = c;
	}
	p = c->at;
	c->at += n;
	return p;
}

static int fits(size_t n)
{
	uint64_t avail = charsiu_mem_available();
	uint64_t want = n + charsiu_mem_margin(avail);
	static int said;

	/* no /proc/meminfo: nothing to go by, and nothing to refuse on */
	if (!avail || want <= avail)
		return 1;
	if (!said++)
		fprintf(stderr, "charsiu: memory is short, so some weights stay as "
			"the file has them; the CPU reads those more slowly\n");
	return 0;
}

/*
 * The mappings of open gguf files. Only pages of these are given back after a
 * repack: MADV_DONTNEED on memory that is not a file's loses its contents.
 */
#define NFILE 8
static struct { const uint8_t *lo; size_t n; } g_file[NFILE];

void cpukern_file(const void *lo, size_t n)
{
	for (int i = 0; i < NFILE; i++)
		if (!g_file[i].n) {
			g_file[i].lo = lo;
			g_file[i].n = n;
			return;
		}
}

static int in_file(const struct gguf_tensor *w)
{
	const uint8_t *p = w->data;

	for (int i = 0; i < NFILE; i++)
		if (g_file[i].n && p >= g_file[i].lo &&
		    p + w->nbytes <= g_file[i].lo + g_file[i].n)
			return 1;
	return 0;
}

static void pack_groups(void *ctx, uint64_t g0, uint64_t ng)
{
	cpukern_pack(ctx, g0, ng);
}

static int g_never;

void cpukern_never(int on)
{
	g_never = on;
}

static struct entry *find(const struct gguf_tensor *w)
{
	for (unsigned i = 0; i < g_nent; i++)
		if (g_ent[i].src == w->data && g_ent[i].ne0 == w->ne[0] &&
		    g_ent[i].ne1 == w->ne[1] && g_ent[i].type == w->type)
			return &g_ent[i];
	return NULL;
}

/* an empty copy of w: described, allocated, not filled */
static struct cpukern *blank(const struct gguf_tensor *w)
{
	static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
	struct cpukern *k = malloc(sizeof(*k));
	void *buf;

	/* the background thread and the calling one share the arena */
	pthread_mutex_lock(&mu);
	buf = k ? arena(cpukern_size(w)) : NULL;
	pthread_mutex_unlock(&mu);
	if (!buf || cpukern_init(k, w, cpukern_cpu_layout(), buf)) {
		free(k);
		return NULL;
	}
	return k;
}

/* a filled copy goes into the books, and the file's pages of it go back */
static void book(const struct cpukern *k)
{
	const struct gguf_tensor *w = &k->w;

	g_bytes += cpukern_size(w);
	g_packed++;
	g_made++;
	g_most = g_bytes > g_most ? g_bytes : g_most;
	if (in_file(w)) {
		/* whole pages of the original only */
		uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
		uintptr_t lo = ((uintptr_t)w->data + pg - 1) / pg * pg;
		uintptr_t hi = ((uintptr_t)w->data + w->nbytes) / pg * pg;

		if (hi > lo && charsiu_env_flag("CHARSIU_CPU_REPACK_DROP", 1))
			madvise((void *)lo, hi - lo, MADV_DONTNEED);
	}
}

/* ---- the background thread ------------------------------------------------ */

enum { BG_TODO, BG_BUSY, BG_READY, BG_TAKEN };

/*
 * One tensor of the thread's list. Whoever moves state from TODO to BUSY or
 * TAKEN makes and fills k, and READY publishes it. A tensor the thread was
 * stopped in goes back to TODO with its k. k is not made ahead: a copy each
 * laid out for the whole model put the few tensors a prompt needs on huge
 * pages of their own, and zeroing those made the first token 2% later.
 */
struct bg_job {
	struct gguf_tensor w;
	struct cpukern *k;
	int state;
};

static struct bg_job *g_bg;
static unsigned g_nbg;
static pthread_t g_bg_th;
static int g_bg_on, g_bg_stop, g_bg_asked;

static void *bg_main(void *arg)
{
	struct sched_param sp = { 0 };

	(void)arg;
	/* a kernel that refuses leaves an ordinary thread */
	pthread_setschedparam(pthread_self(), SCHED_IDLE, &sp);
	for (unsigned i = 0; i < g_nbg; i++) {
		struct bg_job *j = &g_bg[i];
		uint64_t ng = j->w.ne[1] / CPUKERN_ROWS, g = 0;
		int want = BG_TODO;

		if (__atomic_load_n(&g_bg_stop, __ATOMIC_RELAXED))
			break;
		if (!__atomic_compare_exchange_n(&j->state, &want, BG_BUSY, 0,
						 __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
			continue;
		if (!j->k)
			j->k = blank(&j->w);
		if (!j->k) {
			__atomic_store_n(&j->state, BG_TODO, __ATOMIC_RELEASE);
			break;
		}
		for (; g < ng && !__atomic_load_n(&g_bg_stop, __ATOMIC_RELAXED); g += 16)
			cpukern_pack(j->k, g, ng - g < 16 ? ng - g : 16);
		__atomic_store_n(&j->state, g < ng ? BG_TODO : BG_READY, __ATOMIC_RELEASE);
	}
	return NULL;
}

/*
 * Asked, not waited for. The thread is SCHED_IDLE and the pool's threads spin,
 * so it can take tens of milliseconds to get a core and see the flag; joining
 * it here put that in front of the first token. The tensor it is in stays
 * BUSY, and in the file's layout, until it does.
 */
void cpukern_settle(void)
{
	if (g_bg_on)
		__atomic_store_n(&g_bg_stop, 1, __ATOMIC_RELAXED);
}

static struct bg_job *bg_find(const struct gguf_tensor *w)
{
	for (unsigned i = 0; i < g_nbg; i++) {
		const struct gguf_tensor *t = &g_bg[i].w;

		if (t->data == w->data && t->ne[0] == w->ne[0] &&
		    t->ne[1] == w->ne[1] && t->type == w->type)
			return &g_bg[i];
	}
	return NULL;
}

/* the thread's copy of w if it is finished; it is the caller's from here */
static struct cpukern *bg_take(const struct gguf_tensor *w)
{
	struct bg_job *j = g_nbg ? bg_find(w) : NULL;

	if (!j || __atomic_load_n(&j->state, __ATOMIC_ACQUIRE) != BG_READY)
		return NULL;
	j->state = BG_TAKEN;
	book(j->k);
	return j->k;
}

const struct cpukern *cpukern_have(const struct gguf_tensor *w)
{
	struct entry *e = g_never ? NULL : find(w);

	if (e && !e->k && g_nbg)
		e->k = bg_take(w);
	return e ? e->k : NULL;
}

/* forget the list; copies nobody took are freed, their memory with the arena */
static void bg_drop(void)
{
	cpukern_settle();
	if (g_bg_on)
		pthread_join(g_bg_th, NULL);
	g_bg_on = 0;
	for (unsigned i = 0; i < g_nbg; i++)
		if (g_bg[i].state != BG_TAKEN)
			free(g_bg[i].k);
	free(g_bg);
	g_bg = NULL;
	g_nbg = 0;
	g_bg_asked = 0;
}

/* the copy itself; NULL when memory does not allow one */
static struct cpukern *repack(const struct gguf_tensor *w)
{
	struct bg_job *j = g_nbg ? bg_find(w) : NULL;
	double t0 = now_ms();
	struct cpukern *k = NULL;

	if (j) {
		int want = BG_TODO;

		/* the thread is in it: the file's layout until it is out */
		if (!__atomic_compare_exchange_n(&j->state, &want, BG_TAKEN, 0,
						 __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
			return NULL;
		k = j->k;
	}
	if (!k)
		k = fits(cpukern_size(w)) ? blank(w) : NULL;
	if (!k)
		return NULL;
	charsiu_parallel_for(pack_groups, k, k->nr / CPUKERN_ROWS);
	book(k);
	g_ms += now_ms() - t0;
	return k;
}

static void say(void)
{
	fprintf(stderr, "charsiu: %u tensors repacked for the CPU, %.0f MB in %.0f ms "
		"(CHARSIU_CPU_REPACK=0 reads the file's layout)\n", g_made,
		(double)g_most / 1048576.0, g_ms);
}

/*
 * WHEN A REPACK HAS PAID FOR ITSELF, in activations. Qwen3-0.6B, 4 threads,
 * dev 315aa75 against the repacked kernels, 2026-12-23:
 *
 *                    A72 (RK3576)      A55 (RK3566)
 *            q4_0    0.29 s / 26 ms    ~0.7 s / 58 ms    a prompt's row
 *            q8_0    0.75 s / 45 ms    1.25 s / 70 ms
 *            q4_0    0.29 s / 8.7 ms   ~0.7 s / 39 ms    a decoded token
 *            q8_0    0.75 s / 2 ms     1.25 s / 7 ms
 *
 * cost / saving is 12 rows and 33 or 18 tokens for q4_0, 17 rows and 375 or
 * 184 tokens for q8_0. The ~0.7 s is the q8_0 rate over q4_0's bytes. q6_K
 * was only timed alone on one core (it gains 2.3x to 3.7x); it is given
 * q4_0's counts.
 */
static unsigned pay_rows(uint32_t type)
{
	return type == Q8_0 ? 24 : 16;
}

static int g_here;
static const void *g_head;       /* the output head's data, see pay_tokens */

void cpukern_decode_here(int on, const struct gguf_tensor *head)
{
	g_here = on;
	g_head = head ? head->data : NULL;
}

/*
 * With g_here a prompt was already answered to by the NPU and decode is all
 * the CPU will do: the weights are repacked over the first eight tokens. For
 * q4_0 18 tokens pay for that on an A55. For q8_0 184 do by the clock, and it
 * waited for 128 of them until a TaishanPi 1M was timed end to end: decoding
 * from the file's layout also makes more heat, and 128 tokens behind a
 * 127-token prompt took 23.9 s at a throttled 1.3 GHz, or reached 77 C, where
 * the repacked weights take 20.0. Two and not one: the prompt's own last row
 * goes through the head here, and repacking that made the first token later.
 *
 * A Q8_0 HEAD WAITS AS LONG AS ON THE CPU ALONE. It is a quarter of
 * Qwen3-0.6B's weights and 0.43 s of the 1.30 s: repacked at the start, 16
 * tokens behind that prompt took 0.1 s longer in all than CHARSIU_NPU=0, and
 * repacked after 128, 128 tokens were level with it.
 */
static unsigned pay_tokens(const struct entry *e)
{
	if (g_here && !(e->type == Q8_0 && e->src == g_head))
		return 2;
	return e->type == Q8_0 ? 256 : 32;
}

/* tokens over which decode spreads the repacking of a model */
#define SPREAD (g_here ? 8u : 32u)

/*
 * Whether this call earns e's repack: a batch of pay_rows on its own, or
 * pay_tokens single activations so far. A shorter batch is refused here and
 * comes back a row at a time (matvec), which is where it is counted. A tensor
 * that single activations earned waits up to SPREAD - 1 more by its place in
 * the model, so the cost is spread and not one long pause.
 */
static int earned(struct entry *e, unsigned rows)
{
	if (rows >= CPUKERN_NOW)
		return 1;
	if (rows > 1)
		return rows >= pay_rows(e->type);
	return ++e->single >= pay_tokens(e) + (unsigned)((e - g_ent) % SPREAD);
}

const struct cpukern *cpukern_get(const struct gguf_tensor *w, unsigned rows)
{
	static int on = -1;
	struct entry *e;

	if (on < 0)
		on = charsiu_env_flag("CHARSIU_CPU_REPACK", 1) *
		     (getenv("CHARSIU_CPU_REPACK") &&
		      *getenv("CHARSIU_CPU_REPACK") == '2' ? 2 : 1);
	if (!on || g_gone || g_never)
		return NULL;
	if (on == 2)
		rows = CPUKERN_NOW;
	if (!g_ent && charsiu_diag())
		atexit(say);
	e = find(w);
	if (!e) {
		if (g_nent == g_cap) {
			unsigned cap = g_cap ? g_cap * 2 : 256;
			struct entry *t = realloc(g_ent, cap * sizeof(*t));

			if (!t)
				return NULL;
			g_ent = t;
			g_cap = cap;
		}
		e = &g_ent[g_nent++];
		memset(e, 0, sizeof(*e));
		e->src = w->data;
		e->ne0 = w->ne[0];
		e->ne1 = w->ne[1];
		e->type = w->type;
		e->refused = !cpukern_size(w);
	}
	if (!e->k && g_nbg)
		e->k = bg_take(w);
	if (e->k || e->refused || !earned(e, rows))
		return e->k;
	/* made or refused, it is decided once, unless the thread has it now */
	e->k = repack(w);
	e->refused = !e->k && !(g_nbg && bg_find(w));
	return e->k;
}

void cpukern_background(const struct gguf_tensor *const *w, unsigned n)
{
	size_t total = 0;

	if (g_bg_asked || g_never || g_gone ||
	    !charsiu_env_flag("CHARSIU_CPU_REPACK", 1) ||
	    !charsiu_env_flag("CHARSIU_CPU_REPACK_BG", 1))
		return;
	g_bg_asked = 1;
	for (unsigned i = 0; i < n; i++)
		if (!cpukern_have(w[i]))
			total += cpukern_size(w[i]);
	if (!total || !fits(total))
		return;
	g_bg = calloc(n, sizeof(*g_bg));
	if (!g_bg)
		return;
	for (unsigned i = 0; i < n; i++) {
		/* a tied head is in the list twice at most; once is enough */
		if (!cpukern_size(w[i]) || cpukern_have(w[i]) || bg_find(w[i]))
			continue;
		g_bg[g_nbg++].w = *w[i];
	}
	g_bg_stop = 0;
	if (g_nbg && !pthread_create(&g_bg_th, NULL, bg_main, NULL))
		g_bg_on = 1;
}

void cpukern_forget(const void *lo, size_t n)
{
	unsigned j = 0, left = 0;

	/* the thread may be reading the mapping that goes */
	bg_drop();
	for (int i = 0; i < NFILE; i++)
		if (g_file[i].lo == lo)
			g_file[i].n = 0;

	for (unsigned i = 0; i < g_nent; i++) {
		const uint8_t *s = g_ent[i].src;

		if (s >= (const uint8_t *)lo && s < (const uint8_t *)lo + n) {
			if (g_ent[i].k) {
				g_bytes -= cpukern_size(&g_ent[i].k->w);
				g_packed--;
			}
			free(g_ent[i].k);
			continue;
		}
		left += g_ent[i].k != NULL;
		g_ent[j++] = g_ent[i];
	}
	g_nent = j;
	/* the arena goes when the last tensor in it does */
	while (!left && g_chunks) {
		struct chunk *c = g_chunks;

		g_chunks = c->next;
		munmap(c->map, c->map_len);
		free(c);
	}
}

void cpukern_room(size_t about_to_touch)
{
	static size_t since;
	uint64_t avail;

	if (!g_bytes && !g_nbg)
		return;
	/* /proc/meminfo is a tenth of a millisecond on a little core */
	since += about_to_touch;
	if (since < ROOM_STEP)
		return;
	since = 0;
	avail = charsiu_mem_available();
	if (!avail || avail > about_to_touch + ROOM_LEFT)
		return;
	bg_drop();
	for (unsigned i = 0; i < g_nent; i++)
		free(g_ent[i].k);
	g_nent = 0;
	g_bytes = 0;
	g_packed = 0;
	g_gone = 1;
	while (g_chunks) {
		struct chunk *c = g_chunks;

		g_chunks = c->next;
		munmap(c->map, c->map_len);
		free(c);
	}
	fprintf(stderr, "charsiu: memory is running out, so the CPU's own copy of the "
		"weights is given back; the text does not change, decode is slower\n");
}

void cpukern_stats(size_t *bytes, unsigned *tensors, double *ms)
{
	*bytes = g_bytes;
	*tensors = g_packed;
	*ms = g_ms;
}
