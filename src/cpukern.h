/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
#ifndef CHARSIU_CPUKERN_H
#define CHARSIU_CPUKERN_H

#include <stddef.h>
#include <stdint.h>

#include "charsiu_llm.h"

/*
 * THE CPU'S MATVEC ON REPACKED q4_0, q8_0 AND q6_K WEIGHTS.
 *
 * WHAT A CALLER NEEDS (the NPU backend that wants the CPU to take part of a
 * matrix, and llama.c's decode, which gives it all of one):
 *
 *	const struct cpukern *k = cpukern_get(w, m); // calling thread, m activations
 *	charsiu_act_blocks(a);                       // calling thread
 *	if (k)
 *		cpukern_rows(k, a, y, r0, n);        // any thread, any range
 *	else
 *		gguf_matvec(w, a, y, r0, n);         // the same bits, slower
 *
 * cpukern_rows writes y[r0] .. y[r0 + n - 1] and nothing else; y is indexed by
 * the tensor's own row, as gguf_matvec's is. r0 = 0, n = w->ne[1] is the whole
 * matrix. Ranges may be cut anywhere and run on different threads at once: a
 * row's bits depend on nothing outside that row. Cut on multiples of
 * CPUKERN_ROWS for speed (charsiu_parallel_for_grain with that grain does), a
 * range that starts or ends inside a group of four computes the whole group
 * and keeps what was asked for.
 *
 * It takes the activation in blocks of 32 (a->q, a->d), NOT the single scale
 * q1 the NPU's int8 path takes, so rows computed here are the gguf path's
 * rows, not the NPU's: a matrix shared between the two has rows of two
 * roundings and its text is neither arm's.
 *
 * THE BITS ARE gguf_matvec's. The integer sum of a block is exact in every
 * form, and the float step is the same expression in the same order, one lane
 * a row (tests/cpukern_exact.c).
 *
 * THE LAYOUT. Four rows are interleaved so that one vector holds four (SDOT)
 * or eight (no SDOT) consecutive weights of several rows, which removes the
 * sum across lanes a row at a time and makes the weights one sequential
 * stream instead of four. That much is llama.cpp's q4_0 4x4 / 4x8 idea
 * (ggml-cpu/repack.cpp). Here eight blocks share a header of their 32 half
 * scales, exactly one 64-byte line, so the codes after it stay aligned to 64
 * where llama.cpp's 72-byte block does not. The size is the gguf's, rounded
 * up to a line a header.
 *
 *   q4_0  [64: 8 blocks x 4 rows of half] [8 x 64 of nibbles]
 *   q8_0  [64: the same]                  [8 x 128 of codes]
 *   q6_K  [64: 16 runs x 4 rows of int8 scale] [16 x 48 of 6-bit codes], and
 *         the super blocks' half scales in front of the four rows
 *
 * Rows past the last multiple of four are not repacked: cpukern_rows reads
 * them from the gguf.
 */
#define CPUKERN_ROWS 4

enum cpukern_layout {
	CPUKERN_NONE,
	CPUKERN_DOT,            /* 4 x 4, SDOT by lane: Cortex-A55, A76 */
	CPUKERN_MULL,           /* 4 x 8, SMULL/SMLAL: Cortex-A53, A72 */
};

struct cpukern {
	uint32_t type;          /* GGML_Q4_0, Q8_0 or Q6_K */
	enum cpukern_layout layout;
	uint64_t nc, nr;
	size_t panel;           /* bytes of one group of four rows */
	uint8_t *data;          /* nr / 4 panels, 64-byte aligned */
	struct gguf_tensor w;   /* what it was made from (its last rows) */
};

/* the layout this CPU wants; CHARSIU_CPU_SDOT=0 asks for the one without */
enum cpukern_layout cpukern_cpu_layout(void);

/*
 * The bytes the repacked form of w takes, 0 when there is none (another type,
 * under four rows, a width that is not whole blocks or is over 32768).
 */
size_t cpukern_size(const struct gguf_tensor *w);

/* describe w's repacked form in buf (cpukern_size bytes, 64-byte aligned) */
int cpukern_init(struct cpukern *k, const struct gguf_tensor *w,
		 enum cpukern_layout layout, void *buf);
/* repack groups g0 .. g0 + ng - 1 of nr / 4; any cut, any thread */
void cpukern_pack(const struct cpukern *k, uint64_t g0, uint64_t ng);

void cpukern_rows(const struct cpukern *k, const struct charsiu_act *a,
		  float *y, uint64_t r0, uint64_t n);

/*
 * The same for m activations of one matrix, a prompt's rows: activation j's
 * row r goes to y[j * ystride + r]. The weights are read from memory once for
 * all of them. The bits are those of m calls of cpukern_rows; every a[j] needs
 * charsiu_act_blocks first. Any range, any thread, as above.
 */
void cpukern_rows_m(const struct cpukern *k, const struct charsiu_act *a,
		    unsigned m, float *y, uint64_t ystride, uint64_t r0, uint64_t n);

/*
 * Which kernel takes four activations on the layout without SDOT, the same
 * bits either way: 0 the one there was, 1 and 2 the interleaved ones
 * (CHARSIU_CPU_GEMM, off by default). A mode under 0 only asks; setting it is
 * for the tests and the bench, before any other thread multiplies.
 */
int cpukern_gemm(int mode);

/*
 * The repacked form of w, made on the thread pool WHEN IT PAYS and kept until
 * cpukern_forget. `rows` is how many activations the caller is about to
 * multiply w by: a prompt's rows, 1 for a decoded token.
 *
 * Repacking reads and writes every weight once, 0.3 to 1.3 s for a 0.6B file
 * on the boards, so a short question would answer later with it than without.
 * So a tensor stays in the file's layout until one prompt is long enough to
 * earn its cost back, or the calls so far would have (short prompts and
 * decoded tokens add up over a conversation). After that decode repacks a few
 * tensors a token, not all in one. The counts are in cpukern.c with the
 * readings they come from. CPUKERN_NOW repacks at once, for a caller that
 * knows better (a backend at load).
 *
 * NULL when there is none (yet): not paid for, a type without a kernel,
 * CHARSIU_CPU_REPACK=0 (=2 is CPUKERN_NOW everywhere), or too little memory. The calling thread only,
 * and never from inside a pool job. A tensor that never decodes on the CPU is
 * never asked for and costs nothing.
 *
 * The copy is anonymous memory of the tensor's size. The mapping's pages of
 * the original are given back, so the resident size stays about where it was,
 * but those pages the kernel could drop under pressure and these it cannot:
 * a tensor is only repacked while MemAvailable covers it and a margin
 * (CHARSIU_MEM_MARGIN_MB, default 256), and cpukern_room gives it all back
 * when a filling context needs the memory.
 */
#define CPUKERN_NOW (1u << 30)
const struct cpukern *cpukern_get(const struct gguf_tensor *w, unsigned rows);
/*
 * on: use and make no copies from now on, because the memory plan already had to
 * leave something out (llama.c), and the file's pages can be dropped under
 * pressure where a copy cannot.
 */
void cpukern_never(int on);
/* the repacked form if it exists already; counts nothing, makes nothing */
const struct cpukern *cpukern_have(const struct gguf_tensor *w);
/*
 * Repack these tensors on a thread of their own while nothing else runs, for a
 * chip whose decode is the CPU's: after the load, before the first prompt. The
 * thread is under SCHED_IDLE. The first call decides; later ones do nothing.
 * All or none: none when memory does not cover every tensor. cpukern_get and
 * cpukern_have hand out what is ready.
 *
 * cpukern_settle asks the thread to stop, at the start of a prompt or a token,
 * and does not wait for it. What the thread
 * had not reached stays in the file's layout until decode has earned it.
 * Both on the calling thread, outside any pool job.
 *
 * cpukern_decode_here(1, head) says every token of this model decodes on the CPU
 * after a prompt that did not: tokens then earn a repack sooner, a q8_0 output
 * head last.
 */
void cpukern_decode_here(int on, const struct gguf_tensor *head);
void cpukern_background(const struct gguf_tensor *const *w, unsigned n);
void cpukern_settle(void);
/*
 * Called by the decode loop, outside any pool job and with no cpukern pointer
 * in hand, with the bytes of new memory (the KV cache) the next step touches.
 * When little is left the copies are freed for good and every matvec is
 * gguf_matvec again: the same bits, so a long chat slows instead of dying.
 */
void cpukern_room(size_t about_to_touch);
/* a gguf's mapping: whose pages may be given back once repacked */
void cpukern_file(const void *lo, size_t n);
/* the mapping [lo, lo + n) goes away: drop what was made from it */
void cpukern_forget(const void *lo, size_t n);
/* what cpukern_get has made so far */
void cpukern_stats(size_t *bytes, unsigned *tensors, double *ms);

#endif
