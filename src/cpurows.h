/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
#ifndef CHARSIU_CPUROWS_H
#define CHARSIU_CPUROWS_H

#include <stdint.h>
#include <stddef.h>

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
#endif

/*
 * THE CPU'S ROWS OF A SPLIT int4 PROJECTION (CHARSIU_NPU_CPU_FRAC), rows
 * r0 .. r1 - 1 of the CPU's share.
 *
 * cq holds the share's codes packed two to a byte, low nibble first, one row
 * every (k + 1) / 2 bytes; row r of the share is output channel n_npu + r of
 * the tensor, whose group scales start at scale + (n_npu + r) * ngrp; the sum
 * goes to y[n_npu + r].
 *
 * This is npudev.c's cpu_rows, moved here unchanged except that it takes a row
 * range, so that the range can be cut across the thread pool. A row's
 * arithmetic depends on nothing outside that row -- not on r0, not on r1, not
 * on which thread runs it -- so any cut of [0, nc) into ranges writes the same
 * bits as one call over all of it. tests/cpu_rows_pool.c checks exactly that
 * against the whole-range call, at ragged shapes, and the whole-range call
 * against a double precision reference.
 */
static inline void charsiu_cpu_rows_w4(const uint8_t *cq, const float *scale,
				       uint64_t k, uint64_t grp,
				       unsigned n_npu, unsigned r0, unsigned r1,
				       const float *af, float *y)
{
	uint64_t ngrp = (k + grp - 1) / grp;
	size_t per = ((size_t)k + 1) / 2;

	for (unsigned r = r0; r < r1; r++) {
		const uint8_t *row = cq + (size_t)r * per;
		const float *sc = scale + (size_t)(n_npu + r) * ngrp;
		double acc = 0.0;

		for (uint64_t gi = 0; gi < ngrp; gi++) {
			uint64_t lo = gi * grp;
			uint64_t hi = lo + grp < k ? lo + grp : k;
			uint64_t i = lo;
			float part = 0.0f;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
			{
			float32x4_t a0 = vdupq_n_f32(0.0f);
			float32x4_t a1 = vdupq_n_f32(0.0f);
			float32x4_t a2 = vdupq_n_f32(0.0f);
			float32x4_t a3 = vdupq_n_f32(0.0f);

			/*
			 * THE VECTOR PATH READS BYTE i/2 AND TAKES ITS LOW
			 * NIBBLE AS WEIGHT i, so it only means that when i is
			 * EVEN. Every group in this runtime starts on a
			 * multiple of kmax and is even, but a group that
			 * started odd would silently read every weight off by
			 * one: at k = 34 with groups of 17 the test measured
			 * 2.26 relative against 1e-6 elsewhere. One scalar
			 * step fixes the alignment.
			 */
			if ((i & 1) && i < hi) {
				part += (float)(((row[i >> 1] >> 4) >= 8)
					? (row[i >> 1] >> 4) - 16
					: (row[i >> 1] >> 4)) * af[i];
				i++;
			}
			for (; i + 16 <= hi; i += 16) {
				uint8x8_t b = vld1_u8(row + (i >> 1));
				int8x8_t l = vshr_n_s8(vshl_n_s8(
					vreinterpret_s8_u8(vand_u8(b,
						vdup_n_u8(0x0f))), 4), 4);
				int8x8_t h = vshr_n_s8(vreinterpret_s8_u8(b), 4);
				int8x8x2_t z = vzip_s8(l, h);
				int16x8_t w;

				w = vmovl_s8(z.val[0]);
				a0 = vfmaq_f32(a0,
					vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))),
					vld1q_f32(af + i));
				a1 = vfmaq_f32(a1,
					vcvtq_f32_s32(vmovl_s16(vget_high_s16(w))),
					vld1q_f32(af + i + 4));
				w = vmovl_s8(z.val[1]);
				a2 = vfmaq_f32(a2,
					vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))),
					vld1q_f32(af + i + 8));
				a3 = vfmaq_f32(a3,
					vcvtq_f32_s32(vmovl_s16(vget_high_s16(w))),
					vld1q_f32(af + i + 12));
			}
			/* four accumulators, not two: it halves the
			 * dependency chain and the summation error with it */
			part += vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1),
						     vaddq_f32(a2, a3)));
			}
#endif
			for (; i < hi; i++) {
				uint8_t byte = row[i >> 1];
				int v = (i & 1) ? (byte >> 4) : (byte & 0xf);

				part += (float)(v >= 8 ? v - 16 : v) * af[i];
			}
			acc += (double)part * (double)sc[gi];
		}
		y[n_npu + r] = (float)acc;
	}
}

#endif
