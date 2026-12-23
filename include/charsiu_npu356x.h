// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3566/RK3568 prompt backend (src/npu356x.c): a prompt chunk's batched
 * projections as fp16 matmuls on the RK356x NPU. Not bit-exact against the
 * CPU (fp16 operands and output); decode stays on the CPU.
 */
#ifndef CHARSIU_NPU356X_H
#define CHARSIU_NPU356X_H

struct npu356x;
struct gguf_tensor;

/* NULL when CHARSIU_NPU356X=0 or there is no RK356x NPU */
struct npu356x *npu356x_open(void);
/* one line on stderr if it ran anything */
void npu356x_close(struct npu356x *r);
/*
 * Y = X W^T: X is m x ne[0] floats, Y m x ne[1], both rows contiguous.
 * 0 on success; anything else means Y is untouched (or partly written)
 * and the caller computes it on the CPU. The first failure turns the
 * backend off for the process.
 */
int npu356x_matmul(struct npu356x *r, const struct gguf_tensor *w,
		   const float *X, unsigned m, float *Y);
/* 0 for a tensor whose prompts are faster on the CPU whatever their length */
int npu356x_takes(const struct npu356x *r, const struct gguf_tensor *w);
/* 1 when a chunk of any number of rows is one call here: the int8 pipeline */
int npu356x_wide(const struct npu356x *r);
/*
 * The same, for a call whose X is the previous npu356x_matmul's X, not
 * written since (k and v after q, up after gate). Refused with
 * CHARSIU_NPU356X_KVUP=0.
 */
int npu356x_matmul_same(struct npu356x *r, const struct gguf_tensor *w,
			const float *X, unsigned m, float *Y);
/*
 * After either call returned 0: the rows of Y that hold an inf or a NaN, which
 * the caller computes on the CPU. None without CHARSIU_NPU356X_PIPE=1. Valid
 * until the next call.
 */
unsigned npu356x_bad_rows(const struct npu356x *r, const unsigned **rows);

#endif
