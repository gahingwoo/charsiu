/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
/*
 * THE GREEDY VERIFY ONLY WANTS ONE NUMBER A ROW, AND IT WAS BUILDING 151936.
 *
 * A speculative pass scores each of its rows by llama_argmax over the output
 * head, and before it gets there the head's answer goes through three passes
 * over n x n_vocab floats: the read back writes them, the tail per channel
 * scale (an ungrouped or int8 head) reads and rewrites them, and the final
 * softcap (gemma) reads and rewrites them again. Then the argmax reads them a
 * fourth time. Only the index survives.
 *
 * This is the last three as one read: each element is scaled and capped by
 * the same operations, in the same order, as tail_scale_rows and softcap_rows
 * would have stored it, and compared the way llama_argmax compares -- first
 * index of the strict maximum, `v > best`, so a NaN at index 0 holds and a NaN
 * later never wins. The value compared is bit for bit the value the three
 * passes would have left in memory:
 *
 *   - tail_scale_rows is y * scale[j], one IEEE single multiply, vector or
 *     scalar alike; here it is the scalar one.
 *   - softcap_rows is tanhf(y / c) * c on the scaled value.
 *   - there is no add anywhere for a compiler to contract into an fma.
 *
 * NOT FUSED INTO THE READ BACK ITSELF, and that is deliberate: an output
 * channel's value only exists once every K slice of it has been accumulated,
 * on whichever device each slice was dealt to, so the gather still writes Y.
 * What this removes is every pass after it.
 *
 * In a header of its own so tests/argmax_fused.c can hold it against the
 * three passes it replaces on a host with no NPU.
 */
#ifndef CHARSIU_ARGMAXROW_H
#define CHARSIU_ARGMAXROW_H
#include <math.h>
#include <stdint.h>
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
#endif

/*
 * THE GREEDY TOKEN WAS A LOAD-LATENCY CHAIN, 151936 LINKS LONG.
 *
 * llama_argmax was `if (y[i] > y[best]) best = i`, and -O2 makes that a
 * csel: the next compare loads y[best] through the index the last compare
 * selected, so every element waits on a load whose address it has only just
 * learned. On the desk (tools/argmax_bench, medians) that is 411 us for
 * Qwen3's 151936 logits; with the best value held in a register it is 56,
 * and this is 12, on the same buffer. On an A76 the chain is four cycles of load-to-use plus the
 * compare and the select, about half a millisecond a token, with the NPU
 * idle and nothing else to do -- the same order as the gaps between the
 * head's 39 tasks.
 *
 * Two passes, and the index is the one the loop above returns:
 *
 *   - the maximum M over every element that is not NaN (FMAXNM returns the
 *     number when one side is a quiet NaN), four accumulators wide;
 *   - the first i with y[i] == M.
 *
 * That loop's answer is the first index of the largest non-NaN value, or 0
 * when y[0] is NaN (nothing compares greater than it, so it holds): it only
 * moves on a strict `>`, so it stops at the first element equal to the
 * maximum and never leaves it. -0 and +0 compare equal in both, so which of
 * them FMAXNM hands back does not matter. If M is not found at all -- a
 * signalling NaN, which FMAXNM quiets -- the scalar loop answers instead.
 */
static inline int32_t charsiu_argmax_f32_scalar(const float *y, uint32_t n)
{
	int32_t best = 0;
	float bv;
	uint32_t i;

	if (!n)
		return 0;
	bv = y[0];
	for (i = 1; i < n; i++)
		if (y[i] > bv) {
			bv = y[i];
			best = (int32_t)i;
		}
	return best;
}

static inline int32_t charsiu_argmax_f32(const float *y, uint32_t n)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	uint32_t i = 0;
	float m;

	if (n < 32)
		return charsiu_argmax_f32_scalar(y, n);
	if (y[0] != y[0])
		return 0;
	{
		float32x4_t a = vld1q_f32(y), b = vld1q_f32(y + 4),
			    c = vld1q_f32(y + 8), d = vld1q_f32(y + 12);

		for (i = 16; i + 16 <= n; i += 16) {
			a = vmaxnmq_f32(a, vld1q_f32(y + i));
			b = vmaxnmq_f32(b, vld1q_f32(y + i + 4));
			c = vmaxnmq_f32(c, vld1q_f32(y + i + 8));
			d = vmaxnmq_f32(d, vld1q_f32(y + i + 12));
		}
		m = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(a, b),
					     vmaxnmq_f32(c, d)));
	}
	for (; i < n; i++)
		m = fmaxf(m, y[i]);
	{
		const float32x4_t mv = vdupq_n_f32(m);

		for (i = 0; i + 16 <= n; i += 16) {
			uint32x4_t e = vorrq_u32(
				vorrq_u32(vceqq_f32(vld1q_f32(y + i), mv),
					  vceqq_f32(vld1q_f32(y + i + 4), mv)),
				vorrq_u32(vceqq_f32(vld1q_f32(y + i + 8), mv),
					  vceqq_f32(vld1q_f32(y + i + 12), mv)));

			if (vmaxvq_u32(e))
				break;
		}
	}
	for (; i < n; i++)
		if (y[i] == m)
			return (int32_t)i;
	return charsiu_argmax_f32_scalar(y, n);
#else
	return charsiu_argmax_f32_scalar(y, n);
#endif
}

/*
 * ONE ELEMENT, exactly as the passes it replaces would have stored it. The
 * branches are on loop invariants and the three loops below are the same
 * function specialised by hand: -O2 does not unswitch.
 */
static inline float charsiu_argmax_val(float v, const float *scale,
				       uint32_t i, float cap)
{
	if (scale)
		v *= scale[i];
	if (cap > 0.0f)
		v = tanhf(v / cap) * cap;
	return v;
}

/* scale may be NULL (a grouped head is already scaled); cap <= 0 is none */
static inline int32_t charsiu_argmax_scaled(const float *y, const float *scale,
					    uint32_t n, float cap)
{
	int32_t best = 0;
	float bv;
	uint32_t i;

	if (!n)
		return 0;
	bv = charsiu_argmax_val(y[0], scale, 0, cap);
	if (cap > 0.0f) {
		for (i = 1; i < n; i++) {
			float v = charsiu_argmax_val(y[i], scale, i, cap);

			if (v > bv) {
				bv = v;
				best = (int32_t)i;
			}
		}
	} else if (scale) {
		for (i = 1; i < n; i++) {
			float v = y[i] * scale[i];

			if (v > bv) {
				bv = v;
				best = (int32_t)i;
			}
		}
	} else {
		return charsiu_argmax_f32(y, n);
	}
	return best;
}

#endif
