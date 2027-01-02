// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * The decode loop, on the CPU, in f32.
 *
 * Nothing here is fast and nothing here is meant to be. It is the reference:
 * the sequence of tokens this produces is what a version with the NPU under
 * the projections has to reproduce exactly, and the intermediate tensors are
 * what a disagreement is bisected against.
 *
 * Every matmul goes through gguf_matvec(), one call per weight tensor, so
 * there is exactly one place to change when a projection moves to the NPU.
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE                 /* sched_setaffinity, for the big cores */
#include <sched.h>

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <limits.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <linux/futex.h>

#include "charsiu.h"
#include "pathname.h"
#include "charsiu_llm.h"
#include "charsiu_npu3588.h"
#include "charsiu_npu356x.h"
#include "argmaxrow.h"
#include "samplerow.h"
#include "fp16plan.h"
#include "sched.h"
#include "cpukern.h"

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
/*
 * e^x FOUR AT A TIME NOW LIVES IN THE HEADER, as charsiu_vexpq. It was
 * written here for SiLU and the vision tower's softmax turned out to want it
 * far more: a picture asks for 151 million exponentials against a feed
 * forward's 131072 a token.
 */
#endif

/*
 * The plain paths, for a round that wants its own before and after in one boot.
 * Read once: this is asked per feed forward, not per element.
 */
static int cpu_plain(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_CPU_PLAIN", 0);
	return v;
}

/*
 * CHARSIU_KV_POSMAJOR puts the cache back to [layer][position][kv dim], which
 * is what it was before round 374. A layout change moves no values, so there
 * is nothing else that could tell the two apart and the round needs a control.
 */
static void attn_npu_free(struct attn_npu *a);
struct attn_block_job;
static int attn_block_cpu(struct attn_block_job *j);

/* both arms on the same rows, so the difference between them is a number */
static int attn_npu_check(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_NPU_CHECK");

		v = e && *e ? atoi(e) : 0;
		if (v < 0)
			v = 0;
	}
	return v;
}

static int kv_posmajor(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_KV_POSMAJOR", 0);
	return v;
}

static int attn_perhead(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_PERHEAD", 0);
	return v;
}

static int kv_v_chan(void);
static int dattn_fma_on(void);

/*
 * CHARSIU_KV16: AN fp16 COPY OF THE KV CACHE FOR THE CPU ATTENTION OF DECODE
 * AND OF THE VERIFY ROWS. ON by default since the board measured it: every K
 * and V element goes through one round to nearest even into fp16 on the way
 * in, and the arithmetic after that is the fp32 arithmetic of before,
 * exactly. RK3576: the same text at 148 and 520 tokens, decode +5..16%;
 * RK3588: +20..29% at 1754-3407 tokens, ppl +0.5..1.1%. CHARSIU_KV16=0 is the
 * exact fp32 cache (every hash reference recorded before the default moved
 * was taken that way). See attn_gqa_group for the kernel and for why this is
 * a second cache and not the NPU's fp16 mirror.
 *
 * It refuses CHARSIU_KV_V_AXIS=chan, which rewrites EARLIER positions of the
 * float V cache when a channel's scale grows; nothing copies those rewrites
 * into the half cache, so the two would silently disagree. Said only when the
 * caller asked for KV16 by name; the default just steps aside.
 */
static int kv16_on(void)
{
	static int v = -1;

	if (v < 0) {
		v = charsiu_env_flag("CHARSIU_KV16", 1);
		if (v && kv_v_chan()) {
			if (getenv("CHARSIU_KV16"))
				fprintf(stderr, "charsiu: CHARSIU_KV16 refused: "
					"CHARSIU_KV_V_AXIS=chan rewrites earlier V "
					"positions the half cache does not follow\n");
			v = 0;
		}
	}
	return v;
}

/*
 * CHARSIU_ATTN_GQA: THE GROUPED DECODE KERNEL OVER THE FLOAT CACHE. ON. It is
 * bit identical to attn_heads (tests/dattn_exact.c holds it there at every
 * shape it walks), so what turned it on was a timing and a text md5. On the
 * CM5, three models, interleaved: text the same on all 21 short prompts and
 * the 6 long ones, slower on none, 1.13-1.18x decode at 1400 tokens of
 * context on the two Qwen3s. CHARSIU_ATTN_GQA=0 is the old kernel.
 * CHARSIU_KV16 uses this kernel whatever this says, because it is the only
 * one that reads halves.
 */
static int attn_gqa_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_GQA", 1) || kv16_on();
	return v;
}

/*
 * POOL THE DECODE ATTENTION ONCE THE CONTEXT PAYS FOR THE FAN OUT, WHICH IS
 * ROUND 368'S OWN FOLLOW-UP.
 *
 * That round measured the heads on the pool at 22.70 ms a token against 7.75
 * serial unpinned, and 7.42 against 7.75 pinned, at THIRTY EIGHT positions --
 * and said in as many words: "the path stays, because attention grows with the
 * context and 38 positions is not where this question gets settled."
 *
 * Settled at 113, which is the length the vendor's own scoreboard uses. Decode
 * tok/s, serial -> pooled, five models, text identical in every pair:
 *
 *              pinned to the A72s        unpinned
 *   gemma4      8.78 -> 9.12  +3.9%      8.79 -> 9.11  +3.6%
 *   qwen3      25.75 -> 27.17 +5.5%     25.70 -> 27.18 +5.8%
 *   tinyllama  20.90 -> 22.80 +9.1%
 *   llama      20.98 -> 21.57 +2.8%
 *   gemma3     21.26 -> 21.04 -1.0%     14.24 -> 18.53 +30%
 *
 * AND THE 15 ms UNPINNED PENALTY IS GONE. Round 368's worst case was the
 * scheduler moving the process; unpinned now it is the best case of all, which
 * is the QoS hold and the affinity work that landed since. A default fitted
 * under conditions that changed is the thing this tree keeps finding.
 *
 * At EIGHT positions it still loses -- gemma3 -1.5%, qwen3 -2.5%, llama -0.5%
 * -- exactly as round 368 said, because the fan out is a fixed cost and there
 * is almost nothing to divide. So the rule is the context and not the model:
 * pool from CHARSIU_ATTN_POOL_MIN positions, 64 by default, which sits between
 * the 8 that loses and the 113 that wins.
 *
 * CHARSIU_ATTN_POOL=1 forces it on at any length and =0 off, which is what the
 * rounds above used.
 */
/*
 * AND THE SENTINEL CAME BACK MEANING ITS OPPOSITE. charsiu_pool_min()
 * returns (uint64_t)-1 for "never pool", which is what it answers whenever
 * charsiu_threads() is under two. This read it into an int, got -1, and then
 * ran `if (v < 0) v = 0` -- and 0 is not "never", it is "pool at EVERY
 * position". At one thread attention was fanning every position out to a pool
 * of one while its three siblings correctly refused.
 *
 * The siblings are the shape to copy: npupool's two keep the value unsigned so
 * the sentinel stays UINT_MAX, and act_pool_min keeps the -1 and tests m >= 0.
 * A `static int v = -1` cannot do that, because -1 is already this function's
 * "not computed yet". Hence the separate flag.
 *
 * An explicit negative from the environment still means "no floor", which is
 * what it meant before. Only the SENTINEL means never, and it can only come
 * from charsiu_pool_min.
 */
static unsigned attn_pool_min(void)
{
	static unsigned v;
	static int set;

	if (!set) {
		const char *e = getenv("CHARSIU_ATTN_POOL_MIN");

		/* 64 positions at eight threads implies 1.12 positions a
		 * microsecond; derived so it tracks the pool. See gguf.c. */
		if (e && *e) {
			long ev = atol(e);

			v = ev < 0 ? 0u : (unsigned)ev;
		} else {
			v = (unsigned)charsiu_pool_min(1.12,
						       charsiu_threads());
		}
		set = 1;
	}
	return v;
}

static int attn_pool_for(int pos)
{
	const char *e = getenv("CHARSIU_ATTN_POOL");

	if (e && *e)
		return *e != '0';
	return pos >= 0 && (unsigned)pos >= attn_pool_min();
}

/*
 * OPT IN, AND IT MOVES TOKENS.
 *
 * vexpq is accurate to about one last bit and glibc's expf is correctly
 * rounded, so the vector path is the slightly WORSE of the two. That is
 * nothing next to int4 weights -- but greedy decoding turns a near tie into a
 * different word, and on the host it did: "Claude Monet painted the water
 * lilies" became "Claude Monet was born in Paris" at token 25.
 *
 * Both continuations are fine and neither is a bug. What it costs is the
 * anchor: every round since 352 has quoted the same Louvre sentence, and a
 * sentence that changes for a reason unrelated to the hardware makes the next
 * regression harder to see, not easier. 3 ms of 100 is not worth that, so it
 * stays behind a switch until a round measures what it buys.
 */
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
/*
 * ON BY DEFAULT SINCE ROUND 372, and the board is why.
 *
 * Vectorising the q.k dot product adds it up in a different ORDER, which is a
 * last bit, and a last bit is enough to move a token at a near tie. It did on
 * the host. It did NOT on the board, twice: round 370 ran it against the
 * unvectorised arm and the two wrote the same sentence word for word, as round
 * 368 had already found for the exponential.
 *
 * Two boards rounds agreeing is not a proof that no prompt will ever diverge --
 * nothing here can prove that, and the rounds said so before they ran. What it
 * is, is enough to stop paying 2.1 ms a token for a switch nobody turns on.
 *
 * CHARSIU_EXACT_ATTN puts the sequential sum back.
 */
static int fast_attn(void)
{
	static int v = -1;

	if (v < 0)
		v = !charsiu_env_flag("CHARSIU_EXACT_ATTN", 0) && !cpu_plain();
	return v;
}

/*
 * The same, for the exponential: 1.0 ms a token, one last bit against glibc's
 * correctly rounded expf, and the same sentence on the board in rounds 368 and
 * 370. CHARSIU_EXACT_SILU goes back to expf.
 */
static int fast_silu(void)
{
	static int v = -1;

	if (v < 0)
		v = !charsiu_env_flag("CHARSIU_EXACT_SILU", 0) && !cpu_plain();
	return v;
}

/*
 * AND THE TANH GELU IS THE SAME SIGMOID, WHICH IS AN IDENTITY RATHER THAN
 * AN APPROXIMATION.
 *
 *   0.5 * (1 + tanh y)  ==  1 / (1 + e^-2y)
 *
 * exact to machine epsilon over the whole range, so gemma's activation is
 * x / (1 + e^(-2k(x + 0.044715 x^3))) and goes through the same charsiu_vexpq
 * silu already uses. It was one tanhf an element on the per token path.
 *
 * The vision tower priced the identical loop at its own shape: 34.65 ms with
 * tanhf against 2.66 with an exponential, one layer of 3145728 elements, and
 * 14x of the whole win there was this line alone, core count independent.
 *
 * CHARSIU_EXACT_GELU is the control, and it is the same variable the tower
 * takes so one switch covers both.
 */
static int fast_gelu(void)
{
	static int v = -1;

	if (v < 0)
		v = !charsiu_env_flag("CHARSIU_EXACT_GELU", 0) && !cpu_plain();
	return v;
}
#endif

/* hb = silu(hb) * hb2, which is the gate and the up projection joined */
static void silu_mul(float *hb, const float *hb2, uint32_t n)
{
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (fast_silu())
		for (; i + 4 <= n; i += 4) {
			float32x4_t g = vld1q_f32(hb + i);
			float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f),
						  charsiu_vexpq(vnegq_f32(g)));

			vst1q_f32(hb + i, vmulq_f32(vdivq_f32(g, d),
						    vld1q_f32(hb2 + i)));
		}
#endif
	for (; i < n; i++) {
		float g = hb[i];

		g *= 1.0f / (1.0f + expf(-g));
		hb[i] = g * hb2[i];
	}
}

/*
 * hb = gelu(hb) * hb2, which is the same join with gemma's activation.
 *
 * THE TANH APPROXIMATION, not the exact erf one. ggml's GGML_OP_GELU is the
 * tanh form and that is what the gemma files were quantised against; the two
 * differ by about 1e-3 in the middle of the range, which is small and is not
 * nothing when it is applied 3072 times a layer.
 */
static void gelu_mul(float *hb, const float *hb2, uint32_t n)
{
	const float k = 0.7978845608028654f;   /* sqrt(2/pi) */
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (fast_gelu())
		for (; i + 4 <= n; i += 4) {
			float32x4_t g = vld1q_f32(hb + i);
			float32x4_t c = vmulq_f32(vmulq_f32(g, g), g);
			float32x4_t y = vmulq_f32(vdupq_n_f32(-2.0f * k),
					vaddq_f32(g, vmulq_f32(
						vdupq_n_f32(0.044715f), c)));
			float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f),
						  charsiu_vexpq(y));

			vst1q_f32(hb + i, vmulq_f32(vdivq_f32(g, d),
						    vld1q_f32(hb2 + i)));
		}
#endif
	for (; i < n; i++) {
		float g = hb[i];

		g = 0.5f * g * (1.0f + tanhf(k * (g + 0.044715f * g * g * g)));
		hb[i] = g * hb2[i];
	}
}

/* ---- a fixed pool, so a token is not 144 thread creations ---------------- */

struct pool {
	int n;
	pthread_t *th;
	pthread_mutex_t mu;
	pthread_cond_t cv_work, cv_done;
	int gen, done, stop;

	const struct gguf_tensor *w;
	const struct npu_tensor *nt;      /* set instead of w in NPU quant mode */
	const struct cpukern *ck;         /* w repacked for the CPU, or NULL */
	const struct charsiu_act *a;
	float *y;
	uint64_t nrows;

	/*
	 * A MATVEC IS NOT THE ONLY THING WORTH SPLITTING FOUR WAYS.
	 *
	 * In NPU mode the pool barely runs: every projection is routed to the
	 * hardware and returns from the calling thread, so the whole CPU side of
	 * a token -- 13 ms of it in round 367 -- is one core's work while three
	 * sit idle. attention is 7.7 ms of that and splits over heads exactly,
	 * because each head writes its own slice of xb and its own row of att.
	 */
	void (*fn)(void *ctx, uint64_t r0, uint64_t n);
	void *ctx;
	/*
	 * THE SPLIT WAS STATIC AND THE BOARD IS BIG.LITTLE. Every thread took
	 * an equal contiguous share, so a dispatch ended when the slowest A53
	 * finished its eighth while the A72s, three times as fast, sat at the
	 * barrier. CHARSIU_POOL_DYNAMIC=1 hands out chunks from a cursor as
	 * threads come free, so the fast cores take more. Off until the board
	 * prices it: the static split is what every number to date was taken
	 * with. `chunk` is 0 for the static split.
	 */
	uint64_t chunk;
	/*
	 * THE CURSOR EVERY THREAD WRITES, ON A LINE OF ITS OWN. It shared one
	 * with nrows and chunk, which every thread reads on every take, so
	 * each fetch_add pulled the line away from the readers.
	 */
	_Alignas(64) uint64_t next;

	/*
	 * THE FAST DISPATCH (CHARSIU_POOL_FAST), and why it exists. The pool
	 * above is a mutex, a condition variable and a broadcast, and the
	 * caller sleeps on a second condition variable while the workers run.
	 * Every dispatch therefore pays a futex wake per worker, a mutex the
	 * workers queue on twice, and a wake of the caller; and the caller --
	 * one of the cores the job was sized for -- does none of the work.
	 *
	 * In the fast form the pool has n - 1 threads and the CALLER is the
	 * n-th share, the generation is a lone atomic the workers spin on for
	 * a bounded time before they park on a futex, and the fan in is an
	 * atomic count the caller spins on. Which rows a thread takes moves;
	 * what is computed for each row does not, so the bits cannot.
	 */
	_Alignas(64) unsigned fgen;
	/*
	 * A DYNAMIC JOB DOES NOT WAIT FOR A WORKER THAT DID NOTHING
	 * (CHARSIU_POOL_JOIN, default on; =0 is the old fan in).
	 *
	 * The fan in counted every worker in: fdone had to reach nw, so a
	 * dispatch ended only when the last worker had seen the generation,
	 * even one that found the cursor exhausted and took nothing. A worker
	 * the kernel has descheduled -- a little core's time slice, any other
	 * runnable thread on a machine with as many pool threads as CPUs --
	 * holds every dispatch for a scheduler slice. r516 (TaishanPi 3M,
	 * -t 8 on eight CPUs): 3407-token prompts 39-41 s -> 184-188 s, and
	 * chunks sized to each CPU's speed took none of it back. The desk
	 * shows the same with tools/pool_bench at as many threads as CPUs:
	 * 64 items of 2 us, 34 us a dispatch at 4 of 6 threads, 2.9 ms at 6.
	 *
	 * So a dynamic job (the cursor hands out the items, chunk != 0) is
	 * entered, not counted: fjob holds the job's generation in its high
	 * half, bit 31 once the caller has closed it, and the workers inside it
	 * in the rest. A worker enters only while its generation is open,
	 * takes chunks until the cursor runs out and leaves; the caller, once
	 * its own share has run the cursor out, waits until nobody is inside
	 * and closes the job in the same compare and swap. Every item was
	 * taken by somebody inside, so every item is done; a worker that comes
	 * late finds the job closed and touches nothing of it. The generation
	 * carries the kind of job in its low bit (1 entered, 0 counted), read
	 * with it in one load. A static split still counts everybody in,
	 * because its shares are by thread.
	 */
	_Alignas(64) uint64_t fjob;
	int join;                       /* CHARSIU_POOL_JOIN, fixed at pool_start */
	_Alignas(64) unsigned fdone;
	_Alignas(64) int fsleepers;     /* workers parked on fgen */
	int fcaller_sleep;              /* the caller parked on fdone */
	_Alignas(64) int fast;          /* fixed at pool_start */
	int nw;                         /* worker threads: n, or n - 1 fast */
	uint64_t spin_ticks;            /* how long a worker spins, in ticks */
	/*
	 * CHARSIU_SCHED's chunks (src/sched.h): this job takes sched_chunk
	 * by the taker's measured speed instead of `chunk`; grain is the
	 * job's. Set by pool_arm, cleared by the one-item mode.
	 */
	int adapt;
	unsigned grain;
	/*
	 * HOW OFTEN THE SPIN LOST. A park is a futex wait and the next
	 * dispatch pays a wake (~75 us on a CM5 after 2 ms idle, pool_bench);
	 * a spin that bridges the gap pays ~1.5 us. Counted always (the park
	 * path is a syscall already), printed by CHARSIU_POOL_STATS=1.
	 */
	_Alignas(64) uint64_t wparks;   /* worker futex parks */
	uint64_t cparks;                /* caller parks at the fan in */
};

static struct pool g_pool;

/* ---- the fast dispatch's primitives -------------------------------------- */

static long futex_op(unsigned *addr, int op, unsigned val)
{
	return syscall(SYS_futex, addr, op, val, NULL, NULL, 0);
}

static inline uint64_t pool_ticks(void)
{
#if defined(__aarch64__)
	uint64_t v;

	__asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v));
	return v;
#else
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#endif
}

static uint64_t pool_ticks_per_us(void)
{
#if defined(__aarch64__)
	uint64_t f;

	__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
	return f / 1000000u ? f / 1000000u : 1;
#else
	return 1000;
#endif
}

static inline uint64_t pool_spin_now(void)
{
	return __atomic_load_n(&g_pool.spin_ticks, __ATOMIC_RELAXED);
}

static inline void pool_relax(void)
{
#if defined(__aarch64__)
	__asm__ volatile("yield" ::: "memory");
#endif
}

static int pool_fast_on(void)
{
	return charsiu_env_flag("CHARSIU_POOL_FAST", 1);
}

/*
 * HOW LONG A WORKER SPINS BEFORE IT PARKS, in microseconds. It is the gap
 * between two dispatches it can bridge without a futex wake; past it the
 * worker sleeps exactly as before. 0 parks at once.
 *
 * tools/pool_bench on the CM5, 4 threads, caller on 4-7: an empty dispatch
 * of 64 items is 21 us on the condition variable pool (102 us with the
 * prompt's pool on 0-7), 14 us fast with no spin, 1.5 us spinning; 64 units
 * of 60 us take 1514 us against 962. A wake out of a park is still ~75 us,
 * and the prompt's gaps include the NPU fence, so inside a batched prompt
 * chunk the workers spin for 20 ms -- in practice the whole chunk, since
 * llama_prefill_scope(0) drops the bound back the moment it ends. Qwen3-0.6B
 * at 115..139 tokens, prompt ms: 200 us 446..558, 2000 us 458..555, 5000 us
 * 442..545, 20000 us 441..544. Decode spins 200, which beat 0 on all four
 * chat prompts.
 */
static unsigned pool_spin_us(void)
{
	const char *e = getenv("CHARSIU_POOL_SPIN_US");

	return e && *e ? (unsigned)strtoul(e, NULL, 0) : 20000;
}

/* the same outside a batched prompt chunk: decode, the verify, the towers */
static unsigned pool_spin_decode_us(void)
{
	const char *e = getenv("CHARSIU_POOL_SPIN_DECODE_US");

	return e && *e ? (unsigned)strtoul(e, NULL, 0) : 200;
}

/*
 * CHARSIU_POOL_STATS=1: every dispatch counted by callback, with the
 * caller's wall time inside it, printed at exit. The callbacks are printed
 * as addresses; `nm` on the same binary names them.
 */
#define POOL_NSTAT 64
static struct {
	void *fn;
	int prompt;                     /* inside a batched prompt chunk */
	uint64_t count, items;
	double us;
} g_pstat[POOL_NSTAT];
static int g_pstat_on = -1, g_pstat_prompt;

/*
 * THE GAP BETWEEN TWO DISPATCHES, as the caller sees it: from the end of one
 * pool_go to the start of the next, split by prompt / other. A worker spins
 * for the spin bound and then parks, so the share of gaps past the bound is
 * the share of dispatches that pay a wake. Bucket edges in us.
 */
#define POOL_NGAP 8
static const unsigned g_gap_edge[POOL_NGAP - 1] = {
	25, 50, 100, 200, 500, 2000, 20000 };
static uint64_t g_gap[2][POOL_NGAP], g_gap_last;

static void pool_stats_print(void)
{
	double tot = 0;
	uint64_t cnt = 0;

	for (int i = 0; i < POOL_NSTAT; i++) {
		if (!g_pstat[i].fn)
			continue;
		fprintf(stderr, "charsiu: pool %s %p  %8llu dispatches  %10llu "
			"items  %9.1f ms  %6.1f us each\n",
			g_pstat[i].prompt ? "prompt" : "other ", g_pstat[i].fn,
			(unsigned long long)g_pstat[i].count,
			(unsigned long long)g_pstat[i].items,
			g_pstat[i].us / 1000.0,
			g_pstat[i].us / (double)g_pstat[i].count);
		tot += g_pstat[i].us;
		cnt += g_pstat[i].count;
	}
	fprintf(stderr, "charsiu: pool total %llu dispatches, %.1f ms (fast %d,"
		" spin %u us, %u outside a prompt, %d workers + %s)\n",
		(unsigned long long)cnt, tot / 1000.0, g_pool.fast,
		pool_spin_us(), pool_spin_decode_us(), g_pool.nw,
		g_pool.fast ? "the caller" : "a sleeping caller");
	fprintf(stderr, "charsiu: pool parks: workers %llu, caller %llu\n",
		(unsigned long long)g_pool.wparks,
		(unsigned long long)g_pool.cparks);
	for (int p = 0; p < 2; p++) {
		fprintf(stderr, "charsiu: pool gaps %s us:", p ? "prompt" : "other ");
		for (int b = 0; b < POOL_NGAP; b++)
			if (b < POOL_NGAP - 1)
				fprintf(stderr, " <%u %llu", g_gap_edge[b],
					(unsigned long long)g_gap[p][b]);
			else
				fprintf(stderr, " >=%u %llu",
					g_gap_edge[POOL_NGAP - 2],
					(unsigned long long)g_gap[p][b]);
		fprintf(stderr, "\n");
	}
}

static int pool_stats_on(void)
{
	if (g_pstat_on < 0) {
		g_pstat_on = charsiu_env_flag("CHARSIU_POOL_STATS", 0);
		if (g_pstat_on)
			atexit(pool_stats_print);
	}
	return g_pstat_on;
}

static void pool_stat_add(void *fn, uint64_t items, double us)
{
	unsigned h = (unsigned)((((uintptr_t)fn >> 2) + (unsigned)g_pstat_prompt)
				% POOL_NSTAT);

	for (int k = 0; k < POOL_NSTAT; k++, h = (h + 1) % POOL_NSTAT)
		if (!g_pstat[h].fn || (g_pstat[h].fn == fn &&
				       g_pstat[h].prompt == g_pstat_prompt)) {
			g_pstat[h].fn = fn;
			g_pstat[h].prompt = g_pstat_prompt;
			g_pstat[h].count++;
			g_pstat[h].items += items;
			g_pstat[h].us += us;
			return;
		}
}

/*
 * CHARSIU_SCHED (src/sched.h): the measured speed of every CPU in 1/1024ths
 * (1024 until a job says otherwise, or the topology's capacity ratio as a
 * prior), each pool thread's record of the current job, and
 * CHARSIU_SCHED_SLOW's emulated slow CPUs in 1/16ths.
 */
static unsigned g_sched_speed[SCHED_CPUS];
static struct sched_slot g_sched_slot[SCHED_CPUS];
static unsigned g_sched_slow[SCHED_CPUS];
static int g_sched_slow_on, g_sched_on = -1;
static unsigned long g_sched_jobs_timed;

static void sched_init_once(void)
{
	const char *slow = getenv("CHARSIU_SCHED_SLOW");

	if (g_sched_on >= 0)
		return;
	g_sched_on = charsiu_env_flag("CHARSIU_SCHED", 0);
	for (int c = 0; c < SCHED_CPUS; c++)
		g_sched_speed[c] = 1024;
	g_sched_slow_on = slow && *slow && sched_slow_parse(slow, g_sched_slow) > 0;
	if (g_sched_slow_on)
		fprintf(stderr, "charsiu: CHARSIU_SCHED_SLOW=%s: those CPUs take longer "
			"for every pool item, an emulation for the desk\n", slow);
}

static int sched_chunk_on(void)
{
	static int v = -1;

	if (v < 0) {
		sched_init_once();
		v = g_sched_on && charsiu_env_flag("CHARSIU_SCHED_CHUNK", 1);
	}
	return v;
}

/* after a job: fold the threads' records into the CPUs' speeds */
static void sched_after_job(void)
{
	if (!g_pool.adapt)
		return;
	/* 20 us of work on a thread before its rate means anything */
	if (sched_speed_update(g_sched_speed, g_sched_slot,
			       (unsigned)(g_pool.n < SCHED_CPUS ? g_pool.n : SCHED_CPUS),
			       20 * pool_ticks_per_us()) > 0)
		g_sched_jobs_timed++;
}

static void sched_report(void)
{
	char buf[640];
	size_t o = 0;
	long ncpu = sysconf(_SC_NPROCESSORS_CONF);

	for (long c = 0; c < ncpu && c < SCHED_CPUS && o + 16 < sizeof(buf); c++)
		o += (size_t)snprintf(buf + o, sizeof(buf) - o, " %.2f",
				      g_sched_speed[c] / 1024.0);
	fprintf(stderr, "charsiu: sched: pool speeds by CPU%s (%lu jobs timed, guided "
		"chunks %s)\n", buf, g_sched_jobs_timed, sched_chunk_on() ? "on" : "off");
}

static int pool_dynamic(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_POOL_DYNAMIC");

		/*
		 * ON. Phase 9, 2026-09-04, attention ms a row against the
		 * static split: Qwen3 9.9 to 6.7, Phi-3.5 17.0 to 13.5,
		 * tinyllama 8.4 to 6.3, Qwen2.5 8.6 to 5.9, SmolLM2-1.7B 10.2
		 * to 7.6; gemma3 and gemma4 unmoved. The prompt 6 of 8 faster,
		 * Qwen3 56.7 to 68.7 tok/s. =0 is the static split.
		 */
		v = !(e && *e == '0');
	}
	return v;
}

/*
 * Arm the split for a job of n items. Every entry that hands the pool work
 * goes through this: the matvec entry did not, the cursor and chunk it
 * found were the previous job's, and rows were skipped and repeated -- the
 * host caught it as changed text on the first run.
 */
/*
 * THE GRAIN IS NOT COSMETIC, AND read_rows2 FOUND THAT OUT BY LUCK.
 *
 * A callback that consumes rows in pairs -- two rows off one cache line -- can
 * only do it when the range it is handed starts even and is even long. The
 * dynamic chunk is n / (4 * threads), which at m = 80 with eight threads is 2
 * and at m = 120 is 3. So the pair form applied at the default width, was
 * measured there at 7.6% off the read, and would have gone silently inert at
 * any width whose chunk came out odd. That is a measurement that depends on an
 * unrelated division, which is not a measurement.
 *
 * `grain` rounds the chunk UP to a multiple of it. Callers that do not care
 * pass 1 and get exactly what they got before.
 */
static void pool_arm(uint64_t n, unsigned grain)
{
	g_pool.nrows = n;
	g_pool.next = 0;
	/* about four chunks a thread, never below one item */
	g_pool.chunk = pool_dynamic()
		     ? (n / (4u * (uint64_t)g_pool.n) > 0 ? n / (4u * (uint64_t)g_pool.n) : 1)
		     : 0;
	if (g_pool.chunk && grain > 1)
		g_pool.chunk = ((g_pool.chunk + grain - 1) / grain) * grain;
	g_pool.done = 0;
	g_pool.grain = grain ? grain : 1;
	g_pool.adapt = g_pool.chunk && sched_chunk_on();
	if (g_pool.adapt || g_sched_slow_on)
		memset(g_sched_slot, 0, sizeof(g_sched_slot));
}

/* one range of the current job, whichever kind it is */
static void pool_do(uint64_t r0, uint64_t n)
{
	if (g_pool.fn)
		g_pool.fn(g_pool.ctx, r0, n);
	else if (g_pool.nt)
		npu_matvec(g_pool.nt, g_pool.a, g_pool.y, r0, n);
	else if (g_pool.ck)
		cpukern_rows(g_pool.ck, g_pool.a, g_pool.y, r0, n);
	else
		gguf_matvec(g_pool.w, g_pool.a, g_pool.y, r0, n);
}

/*
 * One range on thread `id`, timed for CHARSIU_SCHED's speeds, and slowed
 * for CHARSIU_SCHED_SLOW's emulated big.LITTLE: after the range the taker
 * spins (factor - 1) times what it took, if its CPU is one of the slow ones.
 * Neither changes what is computed.
 */
static void pool_do_timed(long id, uint64_t r0, uint64_t n)
{
	uint64_t t0 = pool_ticks(), dt;
	int cpu = sched_getcpu();

	pool_do(r0, n);
	dt = pool_ticks() - t0;
	if (g_sched_slow_on && cpu >= 0 && cpu < SCHED_CPUS &&
	    g_sched_slow[cpu] > 16) {
		uint64_t extra = dt * (g_sched_slow[cpu] - 16) / 16, t1 = pool_ticks();

		while (pool_ticks() - t1 < extra)
			pool_relax();
		dt += pool_ticks() - t1;
	}
	if (id >= 0 && id < SCHED_CPUS) {
		g_sched_slot[id].cpu = cpu;
		g_sched_slot[id].ticks += dt;
		g_sched_slot[id].items += n;
	}
}

/* the speed the scheduler holds for the CPU this thread is on, 0 .. 1 */
static double sched_my_speed(void)
{
	int cpu = sched_getcpu();

	if (cpu < 0 || cpu >= SCHED_CPUS)
		return 1.0;
	return (double)__atomic_load_n(&g_sched_speed[cpu], __ATOMIC_RELAXED) / 1024.0;
}

/* one thread's whole part of the current job: share `id` of g_pool.n */
static void pool_share(long id)
{
	uint64_t per, r0, n;

	if (g_pool.adapt) {
		/*
		 * CHARSIU_SCHED: guided chunks by the taker's speed. The
		 * cursor moves by compare and swap because the chunk depends
		 * on what is left; every chunk is a multiple of the grain
		 * from 0, so every range starts on one.
		 */
		double sp = sched_my_speed();

		r0 = __atomic_load_n(&g_pool.next, __ATOMIC_RELAXED);
		while (r0 < g_pool.nrows) {
			uint64_t c = sched_chunk(g_pool.nrows - r0, g_pool.nrows,
						 (unsigned)g_pool.n, sp, g_pool.grain);

			if (!__atomic_compare_exchange_n(&g_pool.next, &r0, r0 + c, 0,
							 __ATOMIC_RELAXED,
							 __ATOMIC_RELAXED))
				continue;       /* r0 now holds the cursor */
			pool_do_timed(id, r0, c);
			r0 = __atomic_load_n(&g_pool.next, __ATOMIC_RELAXED);
		}
		return;
	}
	if (g_sched_slow_on) {
		/* the fixed splits under the same emulation, for the A/B */
		if (g_pool.chunk) {
			while ((r0 = __atomic_fetch_add(&g_pool.next, g_pool.chunk,
							__ATOMIC_RELAXED)) < g_pool.nrows) {
				n = g_pool.nrows - r0;
				if (n > g_pool.chunk)
					n = g_pool.chunk;
				pool_do_timed(id, r0, n);
			}
		} else {
			per = (g_pool.nrows + (uint64_t)g_pool.n - 1) / (uint64_t)g_pool.n;
			r0 = per * (uint64_t)id;
			n = r0 >= g_pool.nrows ? 0 : g_pool.nrows - r0;
			if (n > per)
				n = per;
			if (n)
				pool_do_timed(id, r0, n);
		}
		return;
	}
	if (g_pool.chunk) {
		while ((r0 = __atomic_fetch_add(&g_pool.next, g_pool.chunk,
						__ATOMIC_RELAXED)) < g_pool.nrows) {
			n = g_pool.nrows - r0;
			if (n > g_pool.chunk)
				n = g_pool.chunk;
			pool_do(r0, n);
		}
	} else {
		per = (g_pool.nrows + (uint64_t)g_pool.n - 1) / (uint64_t)g_pool.n;
		r0 = per * (uint64_t)id;
		n = r0 >= g_pool.nrows ? 0 : g_pool.nrows - r0;
		if (n > per)
			n = per;
		if (n)
			pool_do(r0, n);
	}
}

#define POOL_CLOSED  0x80000000ull
#define POOL_INSIDE  0x7fffffffull

static void *worker_fast(void *arg)
{
	long id = (long)arg;
	unsigned mygen = 0;

	for (;;) {
		unsigned g = __atomic_load_n(&g_pool.fgen, __ATOMIC_ACQUIRE);

		if (g == mygen) {
			uint64_t t0 = pool_ticks();
			unsigned k = 0;

			while ((g = __atomic_load_n(&g_pool.fgen,
						    __ATOMIC_ACQUIRE)) == mygen) {
				pool_relax();
				if ((++k & 63) == 0 &&
				    pool_ticks() - t0 >= pool_spin_now())
					break;
			}
			if (g == mygen) {
				/*
				 * PARK. The count goes up BEFORE the
				 * generation is read again, and the caller
				 * bumps the generation BEFORE it reads the
				 * count -- both sequentially consistent -- so
				 * one of the two always sees the other, and
				 * futex_wait returns at once if the
				 * generation moved in between.
				 */
				__atomic_fetch_add(&g_pool.fsleepers, 1,
						   __ATOMIC_SEQ_CST);
				__atomic_fetch_add(&g_pool.wparks, 1,
						   __ATOMIC_RELAXED);
				while ((g = __atomic_load_n(&g_pool.fgen,
						__ATOMIC_SEQ_CST)) == mygen)
					futex_op(&g_pool.fgen,
						 FUTEX_WAIT_PRIVATE, mygen);
				__atomic_fetch_sub(&g_pool.fsleepers, 1,
						   __ATOMIC_SEQ_CST);
			}
		}
		mygen = g;
		if (g & 1u) {
			/* an entered job: in while it is open, or not at all */
			uint64_t st = __atomic_load_n(&g_pool.fjob, __ATOMIC_ACQUIRE);

			while ((unsigned)(st >> 32) == g && !(st & POOL_CLOSED)) {
				if (__atomic_compare_exchange_n(&g_pool.fjob, &st, st + 1, 0,
								__ATOMIC_ACQ_REL,
								__ATOMIC_ACQUIRE)) {
					pool_share(id);
					__atomic_fetch_sub(&g_pool.fjob, 1, __ATOMIC_RELEASE);
					break;
				}
			}
			continue;
		}
		pool_share(id);
		if (__atomic_add_fetch(&g_pool.fdone, 1, __ATOMIC_SEQ_CST)
		    == (unsigned)g_pool.nw &&
		    __atomic_load_n(&g_pool.fcaller_sleep, __ATOMIC_SEQ_CST))
			futex_op(&g_pool.fdone, FUTEX_WAKE_PRIVATE, 1);
	}
	return NULL;
}

/*
 * The fan out and fan in of the fast form. The job's fields are written and
 * pool_arm has run; the release of the generation publishes them.
 */
static void pool_go_fast(void)
{
	unsigned d, g = ((g_pool.fgen >> 1) + 1) << 1;
	int entered = g_pool.join && g_pool.chunk;

	if (entered) {
		g |= 1u;
		/* open, nobody inside; published by the generation's store */
		__atomic_store_n(&g_pool.fjob, (uint64_t)g << 32, __ATOMIC_RELAXED);
	}
	__atomic_store_n(&g_pool.fdone, 0, __ATOMIC_RELAXED);
	__atomic_store_n(&g_pool.fgen, g, __ATOMIC_SEQ_CST);
	if (__atomic_load_n(&g_pool.fsleepers, __ATOMIC_SEQ_CST))
		futex_op(&g_pool.fgen, FUTEX_WAKE_PRIVATE, INT_MAX);

	/* the caller is the last share */
	pool_share(g_pool.n - 1);

	if (entered) {
		/*
		 * The cursor is out. Wait for whoever is inside to finish
		 * the chunks they took, then close: a worker still on its way
		 * in finds the job closed. A worker the kernel took off its
		 * core mid-chunk holds the job, as it must; past the spin the
		 * caller yields its core to it.
		 */
		uint64_t t0 = pool_ticks(), st;
		unsigned k = 0;

		for (;;) {
			st = __atomic_load_n(&g_pool.fjob, __ATOMIC_ACQUIRE);
			if (!(st & POOL_INSIDE) &&
			    __atomic_compare_exchange_n(&g_pool.fjob, &st, st | POOL_CLOSED, 0,
							__ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
				break;
			pool_relax();
			if ((++k & 63) == 0 && pool_ticks() - t0 >= pool_spin_now())
				sched_yield();
		}
		__atomic_thread_fence(__ATOMIC_ACQUIRE);
		return;
	}

	/*
	 * THE TAIL. The caller spins: it is one of the n threads the job was
	 * sized for, so its core is its own. Past the spin it parks too.
	 */
	{
		uint64_t t0 = pool_ticks();
		unsigned k = 0;

		while ((d = __atomic_load_n(&g_pool.fdone, __ATOMIC_ACQUIRE))
		       != (unsigned)g_pool.nw) {
			pool_relax();
			if ((++k & 63) == 0 &&
			    pool_ticks() - t0 >= pool_spin_now())
				break;
		}
	}
	if (d != (unsigned)g_pool.nw) {
		g_pool.cparks++;
		__atomic_store_n(&g_pool.fcaller_sleep, 1, __ATOMIC_SEQ_CST);
		while ((d = __atomic_load_n(&g_pool.fdone, __ATOMIC_SEQ_CST))
		       != (unsigned)g_pool.nw)
			futex_op(&g_pool.fdone, FUTEX_WAIT_PRIVATE, d);
		__atomic_store_n(&g_pool.fcaller_sleep, 0, __ATOMIC_RELAXED);
	}
	/* acquire: every worker's writes are visible from here */
	__atomic_thread_fence(__ATOMIC_ACQUIRE);
}

/*
 * Run the job whose fields are set, on whichever form the pool is.
 */
static void pool_go(void)
{
	double t0 = 0;
	int st = pool_stats_on();

	if (st) {
		t0 = (double)pool_ticks();
		if (g_gap_last) {
			double us = (t0 - (double)g_gap_last)
				    / (double)pool_ticks_per_us();
			int b = 0;

			while (b < POOL_NGAP - 1 && us >= g_gap_edge[b])
				b++;
			g_gap[g_pstat_prompt][b]++;
		}
	}
	if (g_pool.fast) {
		pool_go_fast();
	} else {
		pthread_mutex_lock(&g_pool.mu);
		g_pool.gen++;
		pthread_cond_broadcast(&g_pool.cv_work);
		while (g_pool.done < g_pool.n)
			pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
		pthread_mutex_unlock(&g_pool.mu);
	}
	sched_after_job();
	if (st)
		pool_stat_add(g_pool.fn ? (void *)g_pool.fn
			      : g_pool.nt ? (void *)npu_matvec
			      : (void *)gguf_matvec, g_pool.nrows,
			      ((double)pool_ticks() - t0)
			      / (double)pool_ticks_per_us());
	if (st)
		g_gap_last = pool_ticks();
}

static void *worker(void *arg)
{
	long id = (long)arg;
	int mygen = 0;

	for (;;) {
		pthread_mutex_lock(&g_pool.mu);
		while (g_pool.gen == mygen && !g_pool.stop)
			pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
		if (g_pool.stop) {
			pthread_mutex_unlock(&g_pool.mu);
			return NULL;
		}
		mygen = g_pool.gen;
		pthread_mutex_unlock(&g_pool.mu);

		pool_share(id);

		pthread_mutex_lock(&g_pool.mu);
		if (++g_pool.done == g_pool.n)
			pthread_cond_signal(&g_pool.cv_done);
		pthread_mutex_unlock(&g_pool.mu);
	}
}

/*
 * WHICH CORES. RK3576 is four Cortex-A53 at 0..3 and four Cortex-A72 at 4..7,
 * and nothing in this runtime has ever said which it wants.
 *
 * It matters more in NPU mode than it looks. Every projection is routed to the
 * hardware and returns from the CALLING thread, so the pool is nearly idle and
 * the CPU's whole 13 ms a token -- attention, the rmsnorms, the rope, the sum
 * over slices -- is one thread's work. If the scheduler has parked that thread
 * on an A53 it is running at roughly half the rate it could.
 *
 * CHARSIU_CPUS takes a list like "4-7" or "0,2,4" and applies it before the
 * pool exists, so the workers inherit it. Opt in: which cores a deployment
 * wants is its call, and a wrong guess baked in as a default would be a
 * regression nobody could see.
 */
/*
 * SAY WHAT THE CORES WERE DOING, because a tokens-per-second number is not
 * comparable without it.
 *
 * Round 389 measured 15.91 tok/s where an earlier board run on a different
 * rootfs had 17.1 at the same model, and the difference could not be attributed
 * to anything: the governor, the clock and the token count were in none of the
 * logs. Eighty percent of this token is the NPU sitting on the DRAM roof and
 * cannot move, so the whole question is about the twelve milliseconds the CPU
 * spends -- and a core parked at half its clock is a bigger effect than
 * anything in that twelve.
 *
 * One read of sysfs at startup. If the files are not there, say nothing rather
 * than pretend.
 */
static int g_pinned_cpu = -1;

/*
 * scaling_cur_freq AT STARTUP IS AN IDLE CPU, and ondemand has not seen any
 * work yet. Two consecutive board runs of the same command reported 2208 MHz
 * and 1200 MHz from this line, both with the governor at ondemand, purely
 * because of when it was read. A number that swings by a factor of two on the
 * same machine doing the same thing is not a measurement of anything.
 *
 * charsiu_cpu_mhz() is what a caller uses AFTER the work, which is the reading
 * that decides whether a slow run was a slow clock.
 */
long charsiu_cpu_mhz(void)
{
	char path[128];
	FILE *f;
	long khz = 0;

	if (g_pinned_cpu < 0)
		return 0;
	snprintf(path, sizeof(path),
		 "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq",
		 g_pinned_cpu);
	f = fopen(path, "r");
	if (!f)
		return 0;
	if (fscanf(f, "%ld", &khz) != 1)
		khz = 0;
	fclose(f);
	return khz / 1000;
}

static void cpu_clock_report(const cpu_set_t *set)
{
	char path[128], gov[32] = "";
	long khz = 0;
	int first = -1;

	for (int c = 0; c < CPU_SETSIZE && first < 0; c++)
		if (CPU_ISSET((size_t)c, set))
			first = c;
	if (first < 0)
		return;
	g_pinned_cpu = first;

	snprintf(path, sizeof(path),
		 "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_governor", first);
	{
		FILE *f = fopen(path, "r");

		if (f) {
			if (fgets(gov, sizeof(gov), f)) {
				char *nl = strchr(gov, '\n');

				if (nl)
					*nl = 0;
			}
			fclose(f);
		}
	}
	snprintf(path, sizeof(path),
		 "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", first);
	{
		FILE *f = fopen(path, "r");

		if (f) {
			if (fscanf(f, "%ld", &khz) != 1)
				khz = 0;
			fclose(f);
		}
	}
	if ((gov[0] || khz) && charsiu_diag())
		fprintf(stderr, "charsiu: cpu%d governor %s, %ld MHz idle\n",
			first, gov[0] ? gov : "(unknown)", khz / 1000);
}

/* "4-7", "0,2,4", "0-7" into a mask. Returns how many bits it set. */
static int cpus_parse(const char *spec, cpu_set_t *setp)
{
	cpu_set_t set;
	const char *p;

	CPU_ZERO(&set);
	for (p = spec; *p; ) {
		char *end;
		long a = strtol(p, &end, 10), b;

		if (end == p)
			break;
		p = end;
		b = a;
		if (*p == '-') {
			b = strtol(p + 1, &end, 10);
			p = end;
		}
		for (long c = a; c <= b && c < CPU_SETSIZE; c++)
			if (c >= 0)
				CPU_SET((size_t)c, &set);
		while (*p == ',' || *p == ' ')
			p++;
	}
	*setp = set;
	return CPU_COUNT(&set);
}

/*
 * THE MAIN THREAD AND THE POOL WANT DIFFERENT CORES, AND THE BOARD SAID SO
 * TWICE IN ONE MORNING.
 *
 * The note below this one pinned everything to the four A72s because in NPU
 * mode "the pool is nearly idle and the CPU's whole 13 ms a token is one
 * thread's work". That was true when it was written and is no longer: the
 * elementwise stages, the attention, the packer and the read all went on the
 * pool on 2026-09-06, and a prompt now spends most of its CPU time there.
 *
 * Opening the whole machine to it is 4.3% off a Llama prompt and 2.2% off a
 * SmolLM2 one, with Qwen3 flat and the text identical on all three. But DECODE
 * is still one thread's work, and it does not survive the same change.
 *
 * All three arms, one binary, alternating, governor pinned:
 *
 *   prompt      4-7        0-7      4-7 + pool 0-7
 *   Llama      4273 ms    4085          4090
 *   SmolLM2    4300       4247          4204
 *   Qwen3     12022      12198         12029
 *
 *   decode      4-7        0-7      4-7 + pool 0-7
 *   Llama      2147 ms    2526          2145
 *   Qwen3      1508       1509          1507
 *
 * Llama's 2526 is two runs of three at 2703 and 2730 -- 26% slower -- and
 * Qwen3 had shown the same thing at 2208 against 1503 in an earlier round.
 * That is the calling thread landing on an A53, and a scheduling lottery is
 * worse than a small steady loss because it cannot be planned around.
 *
 * So they are separated: CHARSIU_CPUS is the calling thread, which is what
 * decode runs on, and CHARSIU_POOL_CPUS is the workers. The last column has
 * the prompt gain and decode within a millisecond of the fast cores alone.
 * Neither has a default; a wrong guess baked in is a regression nobody could
 * see, which is the reason the first one is opt in already.
 */
/*
 * The fastest cluster, read from the board rather than assumed. Returns how
 * many CPUs it has, and 0 when the machine is homogeneous or sysfs has no
 * cpufreq at all -- on which nothing below should act.
 *
 * IT INTERSECTS WITH THE INHERITED MASK. A caller who ran taskset has
 * already answered this question, and widening their mask because we think we
 * know better would be a runtime overriding an operator.
 */
/*
 * THREADS INHERIT THE CREATOR'S MASK, so pinning the calling thread before
 * pthread_create pins the whole pool with it -- which is NOT what the comment
 * in cpus_pin() claims and not what this tree measured as best. The mask as it
 * was inherited is kept here and handed back to the workers.
 *
 * That is the shape of the fault this file has hit before: a comment stating a
 * property nobody verified. It was caught by asking where pool_start calls
 * cpus_pin relative to pthread_create, which is a question about order rather
 * than about intent.
 */
static cpu_set_t g_cpus_inherited;
static int g_cpus_autopinned;
/* the fast cluster's size when the board has one and no CHARSIU_CPUS was given */
static int g_fast_n;

/*
 * CHARSIU_SCHED's fast cluster (src/sched.h): every allowed CPU within
 * SCHED_BIG_TOL of the fastest, by cpu_capacity, or by cpuinfo_max_freq when
 * a CPU has no capacity. The rule below takes the CPUs whose max_freq EQUALS
 * the maximum, which on an RK3588 with its A76 pairs binned to different
 * clocks is one pair -- and the pool, narrow there, then puts four threads on
 * two cores. Seeds the pool's per CPU speeds with the capacity ratio. One
 * line says what it found, every run: CHARSIU_SCHED is a measurement arm.
 */
/*
 * /sys/devices/system/cpu, or CHARSIU_SYSFS_CPU: a fake tree, so the desk
 * (which has no cpufreq) can be a big.LITTLE board for both rules below.
 */
static const char *sysfs_cpu_root(void)
{
	const char *r = getenv("CHARSIU_SYSFS_CPU");

	return r && *r ? r : "/sys/devices/system/cpu";
}

static int cpus_sched_cluster(const cpu_set_t *allowed, cpu_set_t *out)
{
	struct sched_topo t;
	uint64_t am = 0;
	char desc[512];
	int n;

	for (int c = 0; c < SCHED_CPUS; c++)
		if (CPU_ISSET((size_t)c, allowed))
			am |= 1ull << c;
	n = sched_topo_read(&t, sysfs_cpu_root(), am);
	sched_topo_describe(&t, desc, sizeof(desc));
	CPU_ZERO(out);
	for (int c = 0; c < t.ncpu; c++)
		if (t.present[c]) {
			g_sched_speed[c] = (unsigned)(t.speed[c] * 1024.0 + 0.5);
			if (n && (t.big >> c & 1))
				CPU_SET((size_t)c, out);
		}
	if (g_sched_on || charsiu_diag())
		fprintf(stderr, "charsiu: CPUs %s; %s\n", desc[0] ? desc : "(no sysfs)",
			n ? "decode and the pool on the fast ones" : "one class, nothing to pin");
	return n;
}

static int cpus_fastest_cluster(cpu_set_t *out)
{
	long best = 0, khz[CPU_SETSIZE];
	cpu_set_t allowed;
	int n = 0;

	CPU_ZERO(out);
	if (sched_getaffinity(0, sizeof(allowed), &allowed))
		return 0;
	sched_init_once();
	/*
	 * THE TOLERANT RULE BY DEFAULT NOW, not only under CHARSIU_SCHED: the
	 * pool's thread count is capped at this cluster's size (pool_start),
	 * and the equal-clock rule below would make that two threads on an
	 * RK3588 whose A76 pairs are binned apart. Where the clocks of the
	 * fast cores are equal (the TaishanPi 3M and 4M, r516) both rules give
	 * the same CPUs. CHARSIU_SCHED_TOPO=0 is the old rule.
	 */
	if (charsiu_env_flag("CHARSIU_SCHED_TOPO", 1))
		return cpus_sched_cluster(&allowed, out);
	for (int c = 0; c < CPU_SETSIZE; c++) {
		char path[384];
		FILE *f;

		khz[c] = 0;
		if (!CPU_ISSET((size_t)c, &allowed))
			continue;
		snprintf(path, sizeof(path), "%s/cpu%d/cpufreq/cpuinfo_max_freq",
			 sysfs_cpu_root(), c);
		f = fopen(path, "r");
		if (!f)
			continue;
		if (fscanf(f, "%ld", &khz[c]) != 1)
			khz[c] = 0;
		fclose(f);
		if (khz[c] > best)
			best = khz[c];
	}
	if (!best)
		return 0;               /* no cpufreq: say nothing, do nothing */
	for (int c = 0; c < CPU_SETSIZE; c++)
		if (khz[c] == best) {
			CPU_SET((size_t)c, out);
			n++;
		}
	/* homogeneous machine: the fastest cluster is the whole machine and
	 * pinning to it is a no-op dressed as a decision. */
	if (n == CPU_COUNT(&allowed))
		return 0;
	return n;
}

static void cpus_pin(void)
{
	const char *spec = getenv("CHARSIU_CPUS");
	cpu_set_t set;

	/*
	 * THERE IS A DEFAULT NOW, AND THE PARAGRAPH ABOVE ARGUED AGAINST
	 * ONE. It said "a wrong guess baked in is a regression nobody could
	 * see", which was right while nobody had measured what NOT choosing
	 * costs. On 2026-09-11 that was measured, and not choosing is the
	 * expensive option. Qwen3-0.6B on a ROCK 4D, the scoreboard's own
	 * invocation, ten passes, affinity the only variable:
	 *
	 *   default (no pin)   20.92 20.59 20.53 26.35 20.95 ... 26.37
	 *   taskset -c 0-7     20.65 20.11 20.94 20.55 26.31 ... 26.40
	 *   taskset -c 4-7     26.20 26.53 26.55 26.60 26.18 ... 26.49
	 *   taskset -c 0-3     18.35 18.22 18.16 18.26 18.33 ... 18.34
	 *
	 * The unpinned arms are BIMODAL across a 28% spread; the pinned ones
	 * are unimodal inside 1.6%. The high mode of the default arm IS the
	 * big-four level -- it is the case where all four threads happened to
	 * land on the four A72s. Median 20.67 unpinned against 26.40 pinned,
	 * +27.7%, and the number stops moving.
	 *
	 * `taskset -c 0-7` behaving exactly like no taskset is the part that
	 * settles it: this is not about which cores are permitted, it is about
	 * where the scheduler puts four threads given eight and no
	 * instruction. A scheduling lottery is worse than a small steady loss
	 * because it cannot be planned around -- which is what the note above
	 * this one already said about decode, on 2026-09-06, before anything
	 * acted on it.
	 *
	 * ONLY THE CALLING THREAD, and that is this tree's own measurement
	 * too: the pool wants the whole machine (a prompt is 4.3% faster with
	 * it open) while decode is one thread's work and loses 26% when that
	 * thread lands on an A53. So the default pins the caller to the fast
	 * cluster and pool_start hands the workers the inherited mask back --
	 * which they would otherwise NOT have, because a thread inherits the
	 * creator's affinity and cpus_pin() runs before pthread_create.
	 *
	 * CHARSIU_CPUS=off turns it off. An explicit CHARSIU_CPUS still wins.
	 */
	if (!spec || !*spec) {
		cpu_set_t fast;
		int n;

		n = cpus_fastest_cluster(&fast);
		g_fast_n = n > 0 ? n : 0;
		if (!charsiu_env_flag("CHARSIU_AFFINITY", 1))
			return;
		if (n < 1)
			return;
		if (sched_getaffinity(0, sizeof(g_cpus_inherited),
				      &g_cpus_inherited))
			CPU_ZERO(&g_cpus_inherited);
		if (sched_setaffinity(0, sizeof(fast), &fast)) {
			if (charsiu_diag())
				fprintf(stderr, "charsiu: could not pin to the "
					"fast cluster\n");
			return;
		}
		if (charsiu_diag())
			fprintf(stderr, "charsiu: this thread on the fastest "
				"cluster, %d CPUs (CHARSIU_AFFINITY=0 to "
				"leave it to the scheduler)\n", n);
		g_cpus_autopinned = 1;
		cpu_clock_report(&fast);
		return;
	}
	if (!strcmp(spec, "off"))
		return;
	/* the FAILURE still speaks. A pin that did not apply changes the
	 * numbers and is not a running commentary. */
	if (cpus_parse(spec, &set) && sched_setaffinity(0, sizeof(set), &set))
		fprintf(stderr, "charsiu: CHARSIU_CPUS=%s did not apply\n", spec);
	else if (charsiu_diag())
		fprintf(stderr, "charsiu: pinned to CPUs %s, %d of them\n",
			spec, CPU_COUNT(&set));
	cpu_clock_report(&set);
}

/*
 * THE POOL'S OWN MASK, AND THE ONE A PROMPT GETS.
 *
 * g_pool_narrow is what the workers were left with when pool_start finished
 * -- the caller's cluster, CHARSIU_POOL_CPUS, or the inherited mask -- and it
 * is what decode and the spec verify keep. g_pool_wide is the process mask
 * as it was before anything here pinned, which is the whole machine unless an
 * operator ran taskset, and then it is theirs.
 */
static cpu_set_t g_proc_mask, g_pool_narrow;
static int g_proc_mask_ok, g_pool_narrow_ok, g_pool_wide_now;

static void pool_start(int nthreads)
{
	const char *env = getenv("CHARSIU_THREADS");

	if (g_pool.n)
		return;
	sched_init_once();
	if (g_sched_on)
		atexit(sched_report);
	if (!sched_getaffinity(0, sizeof(g_proc_mask), &g_proc_mask))
		g_proc_mask_ok = 1;
	cpus_pin();
	if (nthreads < 1 && env)
		nthreads = atoi(env);
	/*
	 * NO MORE POOL THREADS THAN FAST CPUS, unless asked for in so many
	 * words (CHARSIU_POOL_LITTLE=1). A thread on a little core holds every
	 * barrier it is part of at a little core's pace, and threads beyond the
	 * CPUs left free get descheduled and hold them for a time slice.
	 * r516 (TaishanPi 3M, RK3576): -t 8 made 3407-token prompts 39-41 s ->
	 * 184-188 s and 512-token ones three times slower, decode 27.2 ->
	 * 25.3 tok/s; r510 (4M): -t 8 cost 50-60% of a 3842-token prompt. With
	 * no -t at all it was one thread a CPU, so the plain command was the
	 * -t 8 arm. Now it is the fast cluster's size on a big.LITTLE board
	 * (4 on both), every CPU on a homogeneous one, as before. Which thread
	 * computes which items moves and no bit does: every pool item writes
	 * its own outputs (the desk's logits hash is the same at 3 and 6
	 * threads). An explicit CHARSIU_CPUS is an operator's choice and is
	 * not second-guessed.
	 */
	if (nthreads < 1) {
		long c = sysconf(_SC_NPROCESSORS_ONLN);

		nthreads = c > 0 ? (int)c : 1;
		if (g_fast_n > 0 && nthreads > g_fast_n)
			nthreads = g_fast_n;
	} else if (g_fast_n > 0 && nthreads > g_fast_n &&
		   !charsiu_env_flag("CHARSIU_POOL_LITTLE", 0)) {
		fprintf(stderr, "charsiu: %d threads asked for, %d used: one a fast CPU "
			"(CHARSIU_POOL_LITTLE=1 puts the rest on the little cores)\n",
			nthreads, g_fast_n);
		nthreads = g_fast_n;
	}
	g_pool.n = nthreads;
	if (nthreads == 1)
		return;

	pthread_mutex_init(&g_pool.mu, NULL);
	pthread_cond_init(&g_pool.cv_work, NULL);
	pthread_cond_init(&g_pool.cv_done, NULL);
	g_pool.fast = pool_fast_on();
	g_pool.join = charsiu_env_flag("CHARSIU_POOL_JOIN", 1);
	g_pool.nw = g_pool.fast ? nthreads - 1 : nthreads;
	g_pool.spin_ticks = (uint64_t)pool_spin_decode_us() * pool_ticks_per_us();
	g_pool.th = calloc((size_t)g_pool.nw, sizeof(*g_pool.th));
	for (long i = 0; i < g_pool.nw; i++)
		pthread_create(&g_pool.th[i], NULL,
			       g_pool.fast ? worker_fast : worker, (void *)i);
	{
		const char *pspec = getenv("CHARSIU_POOL_CPUS");
		cpu_set_t pset;
		int n = 0, bad = 0;

		/*
		 * GIVE THE POOL THE WHOLE MACHINE BACK. The workers were
		 * created after the calling thread was pinned, so they
		 * inherited its mask; this tree's own 09-06 table says the
		 * pool wants every core (a Llama prompt is 4.3% faster with
		 * it open) while DECODE is one thread's work that loses 26%
		 * on an A53. Caller narrow, pool wide is the column that won
		 * both.
		 */
		/*
		 * EXCEPT ON THE RK3588, where decode is NOT one thread's
		 * work: the host pool takes every call's slice sums and
		 * dequant, so a worker on an A55 holds each token. r456,
		 * TaishanPi 4M, Qwen3-0.6B, -t 4, no taskset: 29.0-29.5
		 * tok/s with the workers on all eight CPUs, 31.6-31.8 under
		 * taskset -c 4-7, prompt 294-296 ms either way. There the
		 * workers keep the caller's fast cluster and a prompt widens
		 * them to the process mask (pool_prefill), as before.
		 * CHARSIU_POOL_NARROW=0 hands them the whole machine back.
		 *
		 * IT WAS READ FROM CHARSIU_POOL_FAST, which is also the
		 * dispatch switch (pool_fast_on), so r457's "=0" arm was two
		 * changes: the workers on all eight CPUs AND the condition
		 * variable pool. Its prompt column (405-461 ms against
		 * 294-296) was read as an affinity lottery; the first look's
		 * no-taskset arm (old affinity, fast dispatch) read 294-295.
		 * And on the RK3576 setting CHARSIU_POOL_FAST=1 -- its
		 * default value -- moved the workers. One knob, one name.
		 */
		int keep_fast = charsiu_env_flag("CHARSIU_POOL_NARROW",
				charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3588);

		/*
		 * MORE THREADS THAN FAST CPUS, KEPT ON THE FAST CPUS: every
		 * decode dispatch then waits for a thread the kernel has to
		 * time slice in. -t defaults to one a CPU, so `charsiu_run`
		 * without -t on an RK3588 is eight threads on four A76s.
		 */
		if (g_sched_on && keep_fast && g_cpus_autopinned && (!pspec || !*pspec)) {
			cpu_set_t me;

			if (!sched_getaffinity(0, sizeof(me), &me) && nthreads > CPU_COUNT(&me))
				fprintf(stderr, "charsiu: sched: %d pool threads on %d fast CPUs "
					"during decode; -t %d fits them\n", nthreads,
					CPU_COUNT(&me), CPU_COUNT(&me));
		}
		if ((!pspec || !*pspec) && g_cpus_autopinned && !keep_fast &&
		    CPU_COUNT(&g_cpus_inherited) > 0) {
			for (long i = 0; i < g_pool.nw; i++)
				bad |= pthread_setaffinity_np(
					g_pool.th[i],
					sizeof(g_cpus_inherited),
					&g_cpus_inherited) != 0;
			if (bad)
				fprintf(stderr, "charsiu: the pool kept the "
					"caller's narrowed mask\n");
			else if (charsiu_diag())
				fprintf(stderr, "charsiu: the pool's %d threads"
					" back on all %d CPUs\n", nthreads,
					CPU_COUNT(&g_cpus_inherited));
		} else if (pspec && *pspec &&
			   (n = cpus_parse(pspec, &pset)) > 0) {
			for (long i = 0; i < g_pool.nw; i++)
				bad |= pthread_setaffinity_np(g_pool.th[i],
							      sizeof(pset),
							      &pset) != 0;
			if (bad)
				fprintf(stderr, "charsiu: CHARSIU_POOL_CPUS=%s"
					" did not apply\n", pspec);
			else if (charsiu_diag())
				fprintf(stderr, "charsiu: the pool's %d threads"
					" on CPUs %s, %d of them\n", nthreads,
					pspec, n);
		}
	}
	if (!pthread_getaffinity_np(g_pool.th[0], sizeof(g_pool_narrow),
				    &g_pool_narrow))
		g_pool_narrow_ok = 1;
}

/*
 * THE WHOLE MACHINE FOR A PROMPT, THE FAST CLUSTER FOR EVERYTHING ELSE.
 *
 * CHARSIU_POOL_CPUS=0-7 took about 40 ms off a 124 token Qwen3-0.6B prompt
 * (fence, read and scale all moved) and made decode BIMODAL at the same time:
 * decode's pool work is small and latency bound, and a worker that lands on
 * an A53 holds the barrier. The two want different masks, so a batched
 * PROMPT chunk gets the wide one and is handed back the narrow one before its
 * head runs. A spec verify pass is decode's and never widens.
 *
 * NOTHING ABOUT THE ARITHMETIC MOVES. Which thread takes which chunk was
 * already a race under the dynamic split; every unit writes its own outputs
 * from its own inputs, so the bits are the same on any mask.
 *
 * CHARSIU_PREFILL_WIDE=0 is the control. CHARSIU_PREFILL_POOL_CPUS picks the
 * wide set; by default it is the mask the process started with.
 */
static int prefill_wide_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_PREFILL_WIDE", 1);
	return v;
}

static void pool_prefill(int on)
{
	static cpu_set_t wide;
	static int wide_ok = -1;
	int bad = 0;

	if (g_pool.n <= 1 || !g_pool_narrow_ok || !prefill_wide_on())
		return;
	if (wide_ok < 0) {
		const char *spec = getenv("CHARSIU_PREFILL_POOL_CPUS");

		wide_ok = 0;
		if (spec && *spec) {
			if (cpus_parse(spec, &wide) > 0)
				wide_ok = 1;
		} else if (g_proc_mask_ok) {
			wide = g_proc_mask;
			wide_ok = 1;
		}
		/* the same mask is not a change, and saying so per chunk
		 * would be two syscalls a worker for nothing */
		if (wide_ok && CPU_EQUAL(&wide, &g_pool_narrow))
			wide_ok = 0;
		if (wide_ok && charsiu_diag())
			fprintf(stderr, "charsiu: a batched prompt runs the "
				"pool on %d CPUs, decode on %d "
				"(CHARSIU_PREFILL_WIDE=0 to keep one mask)\n",
				CPU_COUNT(&wide), CPU_COUNT(&g_pool_narrow));
	}
	if (!wide_ok || on == g_pool_wide_now)
		return;
	for (int i = 0; i < g_pool.nw; i++)
		bad |= pthread_setaffinity_np(g_pool.th[i], sizeof(wide),
					      on ? &wide : &g_pool_narrow) != 0;
	g_pool_wide_now = on;
	if (bad) {
		static int said;

		if (!said++)
			fprintf(stderr, "charsiu: the prompt's pool mask did "
				"not apply\n");
	}
}

void llama_prefill_scope(int n)
{
	g_pstat_prompt = n > 0;
	pool_prefill(n > 0);
	if (g_pool.fast)
		__atomic_store_n(&g_pool.spin_ticks, (uint64_t)(n > 0
				 ? pool_spin_us() : pool_spin_decode_us())
				 * pool_ticks_per_us(), __ATOMIC_RELAXED);
	charsiu_pool_prewarm_m = n > 0 ? (unsigned)n : 0;
}

/*
 * Fan a range out over the pool and wait. The single thread case runs it
 * inline rather than paying a broadcast and a condition variable to reach
 * itself.
 */
static void pool_run_chunk(void (*fn)(void *, uint64_t, uint64_t),
			   void *ctx, uint64_t n, unsigned grain, int one)
{
	if (g_pool.n <= 1) {
		fn(ctx, 0, n);
		return;
	}
	g_pool.fn = fn;
	g_pool.ctx = ctx;
	pool_arm(n, grain);
	/* one item a take, for a job whose items are few, ordered largest
	 * first and of very different cost */
	if (one && g_pool.chunk) {
		g_pool.chunk = 1;
		g_pool.adapt = 0;
	}
	pool_go();
	g_pool.fn = NULL;
}

static void pool_run(void (*fn)(void *, uint64_t, uint64_t), void *ctx,
		     uint64_t n, unsigned grain)
{
	pool_run_chunk(fn, ctx, n, grain, 0);
}

void charsiu_parallel_for(void (*fn)(void *ctx, uint64_t r0, uint64_t n),
			  void *ctx, uint64_t n)
{
	pool_run(fn, ctx, n, 1);
}

/*
 * The same thing for a callback that works in blocks of `grain` rows. Every
 * range it is handed then starts on a multiple of the grain and is a multiple
 * of it long, except the last, which is whatever the total leaves over.
 */
void charsiu_parallel_for_grain(void (*fn)(void *ctx, uint64_t r0, uint64_t n),
				void *ctx, uint64_t n, unsigned grain)
{
	pool_run(fn, ctx, n, grain ? grain : 1);
}

/*
 * THE POOL IS STARTED BY llama_state_new AND NOTHING ELSE STARTED IT. A
 * whisper transcription or a vision tower has no llama_state, so every
 * charsiu_parallel_for in those graphs ran on one core -- silently, because
 * pool_run's single thread path is a plain call and looks like success.
 */
void charsiu_threads_start(int nthreads)
{
	pool_start(nthreads);
}

int charsiu_threads(void)
{
	return g_pool.n ? g_pool.n : 1;
}

/*
 * NOT A STAGE, A SLICE THROUGH THEM. charsiu_act_set runs at the top of
 * every matvec, inside whichever row the stage table is counting, so it is
 * accumulated separately and printed as a note rather than a row.
 *
 * It exists because round 375 finally split the residue correctly: 8 ms a
 * token that npudev does not do and the hardware does not do, and CONSTANT at
 * both context lengths, so it is neither attention's nor the fence's. This is
 * the first suspect -- 231 thousand elements a token quantised into blocks of
 * 32, for an int4 path that reads the FLOAT activation and never looks at the
 * result.
 */
static double act_ms;
/* NOT stage_ms: that name is the per stage table further down */
/* the staging clock lives in npupool.c with the staging */

double llama_stage_ms(void)
{
	return charsiu_pool_stage_ms;
}
static int stage_on = -1;

/* CHARSIU_DBG_LAYERS: the RMS of the residual stream after every layer */
static int dbg_layers(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_DBG_LAYERS", 0);
	return v;
}

static double now_ms(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

/*
 * WHAT BATCHING BUYS ON THIS BOARD, AND WHETHER IT IS RIGHT, which the first
 * run said it is not.
 *
 * Not a synthetic matmul: the staged tensors of a real model, walked once so
 * the weights come from memory the way a forward pass makes them.
 *
 * IT SWEEPS m, and that is the point rather than a convenience. m = 2 and
 * m = 4 are the widths charsiu_acc_index was solved on and m = 8 is the one it
 * was confirmed on. 32 extrapolates both that expression and 0x40b8 = 3 * rows,
 * which was swept to m = 4. If the small widths agree and the large ones do
 * not, the plumbing is right and one of those two formulas stops somewhere. If
 * m = 2 disagrees, it is the plumbing.
 *
 * AND IT SAYS WHICH ROWS. A wrong permutation puts a neighbour's value in a
 * slot; a wrong scale multiplies every slot. "Row 0 agrees and the rest do
 * not" and "everything is off by a factor" are different faults, and one
 * worst-case number cannot tell them apart.
 */
int llama_batch_probe(struct llama_state *s, const struct llama_model *m,
		      unsigned mmax)
{
	/*
	 * THE WIDTHS THE PREFILL WILL ACTUALLY USE, not just the ones the
	 * read order was solved on. roleswap2 is exact at 2, 4, 16 and 32 and
	 * m = 8 is 871 of 904, so the question is now where else it bends --
	 * and a chunk of 48, 64 or 80 is what a real prompt hands it.
	 * --batch-probe N still caps this.
	 */
	static const unsigned MS_DEFAULT[] = { 2, 4, 8, 16, 32, 48, 64, 80 };
	/*
	 * THE WIDTHS A REAL PROMPT HANDS IT ARE NOT THIS LIST.
	 *
	 * phi3's prompt is 87 tokens, which at a chunk of 32 is 32, 32 and
	 * TWENTY THREE -- a width this sweep has never asked about, on a model
	 * whose text is wrong on the board while every width here is exact.
	 * m = 8 was only ever found because 8 happened to be in the list.
	 *
	 * CHARSIU_PROBE_WIDTHS takes a space or comma separated list, so a
	 * round can ask about 23, or sweep 2..32 dense and stop finding broken
	 * widths by luck.
	 */
	unsigned ms_buf[64];
	const unsigned *MS = MS_DEFAULT;
	unsigned n_ms = sizeof(MS_DEFAULT) / sizeof(MS_DEFAULT[0]);
	const char *wenv = getenv("CHARSIU_PROBE_WIDTHS");
	/*
	 * CHARSIU_PROBE_MAXT: HOW MANY STAGED TENSORS A WIDTH COSTS, which
	 * is what stops a dense sweep from being affordable.
	 *
	 * The one row reference is O(m) matvecs per tensor and it runs over
	 * every staged tensor, so a width costs m * 225 submits before the
	 * batched side is even asked. At m = 32 the reference alone was
	 * 5864 ms, and 2..64 dense is sixty three widths -- days, not a round.
	 * Capping the tensors is the only term that can come down without
	 * dropping widths, and dropping widths is the whole point of the
	 * sweep.
	 *
	 * IT TAKES THE FIRST N STAGED TENSORS, AND THAT IS A BIAS WITH A
	 * SHAPE. The pool fills lazily in the order the first forward pass
	 * touches things, so the first N are layer 0's projections -- q, k, v,
	 * o, then gate, up, down -- and N = 8 reaches into layer 1. That is
	 * deliberate: it still covers every DISTINCT (k, n) an ordinary layer
	 * has, including the n = 8192 gate/up pair that m = 8 misses, so a
	 * width broken the way m = 8 is broken still shows.
	 *
	 * What it drops is the OUTPUT HEAD, which is staged last and is the
	 * one shape nothing else in the model resembles: 128256 channels
	 * against 8192. A width that is wrong only on the head reads as PASS
	 * under a cap, and the round after a capped sweep has to be an uncapped
	 * one on whatever widths it left standing. The table says the cap, on
	 * every row, so that argument is never made from a number that has
	 * forgotten it.
	 */
	unsigned maxt = 0;
	const char *tenv = getenv("CHARSIU_PROBE_MAXT");
	float *X = NULL, *Y = NULL, *Yref = NULL;
	struct charsiu_act a;
	unsigned widest = 0, n_staged = 0;
	int rc = -1;

	if (!s->pool.dev) {
		fprintf(stderr, "charsiu: no NPU staged; nothing to batch\n");
		return -1;
	}
	if (wenv && *wenv) {
		unsigned n = 0, top = 0;
		char *p = (char *)wenv;

		const unsigned cap = sizeof(ms_buf) / sizeof(ms_buf[0]);

		/*
		 * EVERY WAY THIS CAN GO WRONG REFUSES OUT LOUD, and none of
		 * them shortens the list quietly.
		 *
		 * The first draft stopped on a full buffer and stopped on the
		 * first character it did not like, both without a word. So
		 * "2 4 x 8" would have measured 2 and 4 and said it had done
		 * what was asked, and a list of seventy widths would have lost
		 * the last six -- which are the widest, the slowest to reach
		 * and the whole reason for passing a list by hand.
		 *
		 * This project has now lost four rounds to output that was cut
		 * without saying so. A probe whose ONE job is to ask an exact
		 * question must not answer a smaller one.
		 */
		for (;;) {
			while (*p == ' ' || *p == ',' || *p == '\t')
				p++;
			if (!*p)
				break;
			if (*p < '0' || *p > '9') {
				fprintf(stderr, "charsiu: CHARSIU_PROBE_WIDTHS "
					"stops making sense at \"%s\" -- "
					"refusing rather than measuring the "
					"part before it\n", p);
				return -1;
			}
			if (n == cap) {
				fprintf(stderr, "charsiu: CHARSIU_PROBE_WIDTHS "
					"holds at most %u widths and there are "
					"more after \"%s\" -- refusing rather "
					"than dropping the widest ones\n",
					cap, p);
				return -1;
			}
			ms_buf[n] = (unsigned)strtoul(p, &p, 10);
			if (ms_buf[n] < 2) {
				fprintf(stderr, "charsiu: CHARSIU_PROBE_WIDTHS "
					"asks for width %u, and 1 is the decode "
					"path rather than a batch -- refusing\n",
					ms_buf[n]);
				return -1;
			}
			if (ms_buf[n] > top)
				top = ms_buf[n];
			n++;
		}
		/*
		 * AND THE LIST RAISES THE CAP. --batch-probe caps the sweep,
		 * and a round that asks for width 87 under a cap of 80 gets 80
		 * and a table that does not mention it. Asking explicitly is
		 * the whole point of this switch.
		 */
		if (top > mmax)
			mmax = top;
		if (!n) {
			fprintf(stderr, "charsiu: CHARSIU_PROBE_WIDTHS=\"%s\" "
				"parsed to nothing; refusing to fall back to "
				"the default list, because a round that "
				"silently asks a different question is the "
				"failure this probe exists to avoid\n", wenv);
			return -1;
		}
		MS = ms_buf;
		n_ms = n;
	}
	if (tenv && *tenv) {
		maxt = (unsigned)strtoul(tenv, NULL, 10);
		if (!maxt) {
			fprintf(stderr, "charsiu: CHARSIU_PROBE_MAXT=\"%s\" "
				"parsed to zero, which would check no tensors "
				"at all; refusing rather than quietly walking "
				"all of them, because a round that silently "
				"asks a different question is the failure this "
				"probe exists to avoid\n", tenv);
			return -1;
		}
	}
	for (unsigned i = 0; i < s->pool.n; i++) {
		if (s->pool.id[i] < 0)
			continue;
		n_staged++;
		if (s->pool.t[i].k > widest)
			widest = (unsigned)s->pool.t[i].k;
	}
	/*
	 * ONCE, NOT ONCE A ROW. The first version allocated and blocked the
	 * activation inside the timing loop and charged all of it to the one
	 * row path, which is the side it was trying to beat.
	 *
	 * AND IT IS SIZED OFF THE WIDEST STAGED TENSOR, NOT THE WIDEST
	 * CHECKED ONE, so CHARSIU_PROBE_MAXT does not reach it. The cap is
	 * about time; sizing this to the first N as well would make one switch
	 * quietly change what the tensors it did not check could have been.
	 */
	if (charsiu_act_alloc(&a, (int)widest) < 0)
		return -1;

	/*
	 * SAY WHICH WIDTHS, because the caller caps this and the two have
	 * already disagreed. MS[] was widened to 80 and the board script was
	 * still passing --batch-probe 32, so a round that was run to reach 48,
	 * 64 and 80 stopped at 32 and its header said 32 while the reason for
	 * running it said otherwise. A list that prints cannot do that.
	 */
	printf("\n  batching %u layers, checked before it is timed; widths",
	       m->n_layer);
	for (unsigned i = 0; i < n_ms; i++)
		if (MS[i] <= mmax)
			printf(" %u", MS[i]);
	printf("   (--batch-probe caps at %u)\n", mmax);
	/*
	 * A CAPPED ROUND MUST NEVER BE READABLE AS A FULL ONE. It is said
	 * here in words and again in the tensors column on every single row,
	 * because the line that gets pasted out of a round is a table row and
	 * not a header, and "225" and "8" are both just a number until one of
	 * them is written as a fraction of the other.
	 */
	if (maxt && maxt < n_staged)
		printf("  CHARSIU_PROBE_MAXT=%u: only the FIRST %u of %u"
		       " staged tensors are checked. Those are layer 0's"
		       " projections and the start of layer 1, so every shape"
		       " an ordinary layer has is covered -- but NOT the output"
		       " head, which is staged last and is the one shape"
		       " nothing else resembles. A width that is exact here is"
		       " exact on a layer, not on the model.\n", maxt, maxt,
		       n_staged);
	else
		printf("  all %u staged tensors are checked"
		       " (CHARSIU_PROBE_MAXT caps this)\n", n_staged);
	printf("    m    tensors   worst rel   rows that agree"
	       "     one row    batched  speedup  us a row    GB/s"
	       "   where the batched time went, ms (prep is buffers and the"
	       " output zero; rest is what none of them caught)\n");

	/*
	 * TWO AXES AND SEVEN READINGS, at m = 2 on one tensor, before any
	 * timing.
	 *
	 * charsiu_acc_index is solved and confirmed on the int8 accumulator on
	 * the HEIGHT axis: exact at every N to 2048 and every m to 8. The
	 * runtime's path is w4a16 int4, and job.c has known since round 347
	 * that the vendor puts M on the WIDTH axis for that one, and that at
	 * M = 1 the two axes collapse -- which is why decode never noticed and
	 * why the comment saying so sat there while I looked everywhere else.
	 *
	 * So the axis and the reading are one question with two knobs, and this
	 * asks both at once rather than fitting either.
	 *
	 * ROW 0 IS NOT A CONTROL HERE. On the wrong axis it is wrong too --
	 * the last round read "row 0 is exact" off six of two thousand values
	 * and spent itself on the one term row 0 cannot see. Both rows are
	 * counted and both are printed.
	 */
	if (charsiu_env_flag("CHARSIU_BATCH_SWEEP", 0)) {
		static const char *READS[] = { "acc", "flat", "2", "4", "8",
					       "16", "32" };
		static const char *AXES[] = { "h", "w" };
		unsigned i0 = 0;

		while (i0 < s->pool.n && s->pool.id[i0] < 0)
			i0++;
		if (i0 < s->pool.n) {
			const struct npu_tensor *t = &s->pool.t[i0];
			size_t nx = (size_t)2 * t->k, ny = (size_t)2 * t->n;

			X = realloc(X, nx * sizeof(*X));
			Y = realloc(Y, ny * sizeof(*Y));
			Yref = realloc(Yref, ny * sizeof(*Yref));
			if (X && Y && Yref) {
				for (size_t j = 0; j < nx; j++)
					X[j] = (float)(((j * 2654435761u) >> 9)
						       & 0xff) / 255.0f - 0.5f;
				for (unsigned r = 0; r < 2; r++) {
					charsiu_act_set(&a, X + (size_t)r * t->k,
							(int)t->k);
					charsiu_act_blocks(&a);
					/*
					 * int8's matvec READS a->q1 and the
					 * float path does not, so without this
					 * the reference came back all zeros on
					 * an int8 model -- and the run that
					 * finally produced both batched rows
					 * scored 0 of 224 against it.
					 */
					if (charsiu_npu_needs_q1(s->pool.dev))
						charsiu_act_q1(&a);
					charsiu_npu_matvec(s->pool.dev, s->pool.id[i0],
						&a, Yref + (size_t)r * t->n);
				}
				printf("\n  axis and reading, %s at m=2,"
				       " %u channels a row\n",
				       t->name, (unsigned)t->n);
				printf("    axis  read     row0        row1\n");
				setenv("CHARSIU_BATCH_ROWSTEP", "0", 1);
				for (unsigned ax = 0; ax < 2; ax++) {
					if (AXES[ax][0] == 'w')
						setenv("CHARSIU_M_AXIS", "w", 1);
					else
						unsetenv("CHARSIU_M_AXIS");
					for (unsigned q = 0; q < sizeof(READS)/sizeof(*READS); q++) {
						unsigned ok0 = 0, ok1 = 0;

						setenv("CHARSIU_BATCH_READ",
						       READS[q], 1);
						if (charsiu_npu_matmul(s->pool.dev,
							s->pool.id[i0], X, 2, Y))
							continue;
						for (unsigned j = 0; j < (unsigned)t->n; j++) {
							double w0 = Yref[j];
							double w1 = Yref[t->n + j];

							if (fabs(Y[j] - w0) <= (fabs(w0) > 1e-3 ? fabs(w0)*1e-3 : 1e-3)) ok0++;
							if (fabs(Y[t->n+j] - w1) <= (fabs(w1) > 1e-3 ? fabs(w1)*1e-3 : 1e-3)) ok1++;
						}
						printf("      %s  %-5s  %5u/%-5u  %5u/%-5u%s\n",
						       AXES[ax], READS[q],
						       ok0, (unsigned)t->n,
						       ok1, (unsigned)t->n,
						       (ok0 == t->n && ok1 == t->n)
						       ? "   <== both rows" : "");
					}
				}
				/*
				 * AND THE ROW TERM, on the reading that just
				 * returned a whole row. Row 0 contributes
				 * nothing to it, so it is a control that
				 * cannot move: a step that changes row 0 is
				 * measuring something else.
				 */
				unsetenv("CHARSIU_M_AXIS");
				setenv("CHARSIU_BATCH_READ", "4", 1);
				printf("\n    row step on the height axis,"
				       " atom 4\n");
				{
				static const int STEPS[] = { 1, 2, 4, 8, 16, 32,
							     64, 128, 256, 512,
							     1024, 2048 };
				for (unsigned q = 0; q < sizeof(STEPS)/sizeof(*STEPS); q++) {
					char b[16];
					unsigned ok0 = 0, ok1 = 0;

					snprintf(b, sizeof(b), "%d", STEPS[q]);
					setenv("CHARSIU_BATCH_ROWSTEP", b, 1);
					if (charsiu_npu_matmul(s->pool.dev,
						s->pool.id[i0], X, 2, Y))
						continue;
					for (unsigned j = 0; j < (unsigned)t->n; j++) {
						double w0 = Yref[j];
						double w1 = Yref[t->n + j];

						if (fabs(Y[j] - w0) <= (fabs(w0) > 1e-3 ? fabs(w0)*1e-3 : 1e-3)) ok0++;
						if (fabs(Y[t->n+j] - w1) <= (fabs(w1) > 1e-3 ? fabs(w1)*1e-3 : 1e-3)) ok1++;
					}
					printf("      step %5d   row0 %5u/%-5u"
					       "   row1 %5u/%-5u%s\n",
					       STEPS[q], ok0, (unsigned)t->n,
					       ok1, (unsigned)t->n,
					       ok1 == t->n ? "   <== that is it" : "");
				}
				}
				unsetenv("CHARSIU_BATCH_ROWSTEP");
				/*
				 * AND THE INPUT. Row 1 came back the right
				 * magnitude and the wrong number at every row
				 * step, which is a real dot product of the
				 * wrong activation rather than a misplaced
				 * one. Row 0 stays a control for pack 0; for
				 * the others it moves, and that is information
				 * too.
				 */
				printf("\n    input packing, height axis,"
				       " atom 4 read\n");
				for (int pk = 0; pk < 3; pk++) {
					char b[8];
					unsigned ok0 = 0, ok1 = 0;

					snprintf(b, sizeof(b), "%d", pk);
					setenv("CHARSIU_BATCH_PACK", b, 1);
					if (charsiu_npu_matmul(s->pool.dev,
						s->pool.id[i0], X, 2, Y))
						continue;
					for (unsigned j = 0; j < (unsigned)t->n; j++) {
						double w0 = Yref[j];
						double w1 = Yref[t->n + j];

						if (fabs(Y[j] - w0) <= (fabs(w0) > 1e-3 ? fabs(w0)*1e-3 : 1e-3)) ok0++;
						if (fabs(Y[t->n+j] - w1) <= (fabs(w1) > 1e-3 ? fabs(w1)*1e-3 : 1e-3)) ok1++;
					}
					printf("      pack %d %-22s row0 %5u/%-5u"
					       "   row1 %5u/%-5u%s\n", pk,
					       pk == 0 ? "[k/atom][m][atom]" :
					       pk == 1 ? "rows contiguous" :
							 "rows at the CBUF stride",
					       ok0, (unsigned)t->n,
					       ok1, (unsigned)t->n,
					       (ok0 == t->n && ok1 == t->n)
					       ? "   <== both rows" : "");
				}
				unsetenv("CHARSIU_BATCH_PACK");
				/*
				 * AND 0x40b8, WHICH IS THE ONE REGISTER
				 * WITH A KNOWN m DEPENDENCE.
				 *
				 * Everything else is now confirmed on this
				 * path: the input surface (pack 0 is the only
				 * one that gets row 0 at all), the weights, the
				 * coefficients, the output group stride, and
				 * the whole of row 0. Row 1 is absent at every
				 * row step and every reading, which is not a
				 * misplaced row, it is a row that was never
				 * produced.
				 *
				 * 0x40b8 is ow * (2 * full_oh - win_orows), an
				 * output height quantity, and 3 * rows was
				 * swept on the int8 accumulator. w4a16 has its
				 * own output stage -- wide8 is forced to zero
				 * for int4 and w4_dpu takes over -- and nothing
				 * has swept it there.
				 *
				 * Row 0 is the control and it is a real one:
				 * 2048 of 2048, and it has survived twelve row
				 * steps and three packings without moving.
				 */
				printf("\n    DPU 0x40b8 on the int4 path,"
				       " atom 4 read (6 = 3*rows today)\n");
				for (unsigned v = 0; v <= 16; v++) {
					char b[16];
					unsigned ok0 = 0, ok1 = 0;

					snprintf(b, sizeof(b), "%u", v);
					setenv("CHARSIU_DPU_40B8", b, 1);
					if (charsiu_npu_matmul(s->pool.dev,
						s->pool.id[i0], X, 2, Y))
						continue;
					for (unsigned j = 0; j < (unsigned)t->n; j++) {
						double w0 = Yref[j];
						double w1 = Yref[t->n + j];

						if (fabs(Y[j] - w0) <= (fabs(w0) > 1e-3 ? fabs(w0)*1e-3 : 1e-3)) ok0++;
						if (fabs(Y[t->n+j] - w1) <= (fabs(w1) > 1e-3 ? fabs(w1)*1e-3 : 1e-3)) ok1++;
					}
					printf("      0x40b8 %3u   row0 %5u/%-5u"
					       "   row1 %5u/%-5u%s%s\n", v,
					       ok0, (unsigned)t->n,
					       ok1, (unsigned)t->n,
					       v == 6 ? "   <- today" : "",
					       (ok0 == t->n && ok1 == t->n)
					       ? "   <== both rows" : "");
				}
				unsetenv("CHARSIU_DPU_40B8");
				/*
				 * THE LAST REGISTER THAT COUNTS ROWS, and
				 * the second one on this path chosen at a width
				 * where it cannot show.
				 *
				 * 0x301c is lines, which is rows - 1, so at
				 * M = 1 both halves of the word are zero and
				 * the w4v form and the int8 form are the same
				 * word. The w4v form puts M in the LOW half,
				 * from a vendor capture that is M = 32 on the
				 * WIDTH axis; everything else this file emits
				 * is the height axis. CHARSIU_W4_301C=high puts
				 * it in the half the rest of the stream uses.
				 */
				printf("\n    CORE 0x301c half, atom 4 read\n");
				for (unsigned q = 0; q < 2; q++) {
					unsigned ok0 = 0, ok1 = 0;

					if (q)
						setenv("CHARSIU_W4_301C", "high", 1);
					else
						unsetenv("CHARSIU_W4_301C");
					if (charsiu_npu_matmul(s->pool.dev,
						s->pool.id[i0], X, 2, Y))
						continue;
					for (unsigned j = 0; j < (unsigned)t->n; j++) {
						double w0 = Yref[j];
						double w1 = Yref[t->n + j];

						if (fabs(Y[j] - w0) <= (fabs(w0) > 1e-3 ? fabs(w0)*1e-3 : 1e-3)) ok0++;
						if (fabs(Y[t->n+j] - w1) <= (fabs(w1) > 1e-3 ? fabs(w1)*1e-3 : 1e-3)) ok1++;
					}
					printf("      M in the %-4s half   row0 %5u/%-5u"
					       "   row1 %5u/%-5u%s%s\n",
					       q ? "high" : "low",
					       ok0, (unsigned)t->n,
					       ok1, (unsigned)t->n,
					       q ? "" : "   <- today",
					       (ok0 == t->n && ok1 == t->n)
					       ? "   <== both rows" : "");
				}
				unsetenv("CHARSIU_W4_301C");
				/*
				 * THE CNA, ONE WORD AT A TIME, AGAINST A
				 * STREAM THAT PRODUCES TWO ROWS.
				 *
				 * Five knobs are swept and settled and row 1 is
				 * still absent, so stop turning knobs. The int8
				 * accumulator computes m = 2 at this shape and
				 * its DPU and RDMA blocks are identical to
				 * int4's, so the difference is seven CNA words.
				 * Each is put back to the int8 value on its
				 * own, which is round 260's method.
				 */
				/*
				 * IS ROW 1 PRODUCED AT ALL? Ask before
				 * explaining why it is wrong.
				 *
				 * Feed both rows the SAME activation. If the
				 * block computes two rows, row 1 must come back
				 * equal to row 0, which is already known exact.
				 * If it stays absent, row 1 was never produced
				 * and no amount of reading or placing it will
				 * help. I asserted that for two rounds without
				 * testing it.
				 */
				{
					unsigned same = 0;

					memcpy(X + t->k, X, t->k * sizeof(*X));
					if (!charsiu_npu_matmul(s->pool.dev,
						s->pool.id[i0], X, 2, Y)) {
						for (unsigned j = 0; j < (unsigned)t->n; j++) {
							double w = Yref[j];

							if (fabs(Y[t->n+j] - w) <= (fabs(w) > 1e-3 ? fabs(w)*1e-3 : 1e-3)) same++;
						}
						printf("\n    both rows fed the SAME"
						       " activation: row1 matches"
						       " row0 in %u of %u\n",
						       same, (unsigned)t->n);
						printf("      %s\n", same > 100
						       ? "so two rows ARE produced and row 1 is misplaced"
						       : "so row 1 is NOT produced at all");
					}
					for (size_t j = 0; j < nx; j++)
						X[j] = (float)(((j * 2654435761u) >> 9)
							       & 0xff) / 255.0f - 0.5f;
				}

				printf("\n    CNA geometry against the int8"
				       " stream, one word at a time\n");
				setenv("CHARSIU_BATCH_CNADIFF", "-1", 1);
				charsiu_npu_matmul(s->pool.dev, s->pool.id[i0], X, 2, Y);
				for (int q = 0; q < 4; q++) {
					char b[8];
					unsigned ok0 = 0, ok1 = 0, well = 0;

					snprintf(b, sizeof(b), "%d", q);
					setenv("CHARSIU_BATCH_CNADIFF", b, 1);
					if (charsiu_npu_matmul(s->pool.dev,
						s->pool.id[i0], X, 2, Y))
						continue;
					for (unsigned j = 0; j < (unsigned)t->n; j++) {
						double w0 = Yref[j];
						double w1 = Yref[t->n + j];

						if (fabs(Y[j] - w0) <= (fabs(w0) > 1e-3 ? fabs(w0)*1e-3 : 1e-3)) ok0++;
						if (fabs(Y[t->n+j] - w1) <= (fabs(w1) > 1e-3 ? fabs(w1)*1e-3 : 1e-3)) ok1++;
					}
					/*
					 * A HEALTH CHECK BETWEEN STEPS, and
					 * this sweep exists because there was
					 * not one. One override faulted the
					 * IOMMU, the reset left the block with
					 * MMU_DTE_ADDR not functioning, and the
					 * seven steps after it returned the
					 * same two numbers off a corpse. A
					 * sweep without a liveness check is a
					 * sweep that reports its first crash
					 * seven more times.
					 */
					unsetenv("CHARSIU_BATCH_CNADIFF");
					charsiu_act_set(&a, X, (int)t->k);
					charsiu_act_blocks(&a);
					if (charsiu_npu_needs_q1(s->pool.dev))
						charsiu_act_q1(&a);
					if (!charsiu_npu_matvec(s->pool.dev,
						s->pool.id[i0], &a, Y))
						for (unsigned j = 0; j < (unsigned)t->n; j++) {
							double w = Yref[j];

							if (fabs(Y[j] - w) <= (fabs(w) > 1e-3 ? fabs(w)*1e-3 : 1e-3)) well++;
						}
					printf("      cnadiff %d   row0 %5u/%-5u"
					       "   row1 %5u/%-5u   alive %u/%u%s\n", q,
					       ok0, (unsigned)t->n,
					       ok1, (unsigned)t->n,
					       well, (unsigned)t->n,
					       well < t->n ? "   THE BLOCK IS GONE, stop reading here"
					       : ok1 > 100 ? "   <== rows appear" : "");
					if (well < t->n)
						break;
				}
				unsetenv("CHARSIU_BATCH_CNADIFF");
				unsetenv("CHARSIU_BATCH_READ");
			}
		}
	}

	for (unsigned y = 0; y < n_ms; y++) {
		unsigned mr = MS[y], tested = 0, rows_ok = 0, rows_tot = 0;
		unsigned seen = 0;		/* staged tensors reached, capped */
		unsigned nbad = 0;		/* misses named, capped */
		int whered = 0;			/* the where-did-it-go scan, once a width */
		unsigned ndeep = 0;		/* slot-word dives, capped a width */
		double t_one = 0.0, t_bat = 0.0, worst = 0.0, mb = 0.0;

		if (mr > mmax)
			break;
		{
			double z;

			charsiu_npu_batch_split(s->pool.dev, &z, &z, &z, &z, 1);
			charsiu_npu_batch_prep(s->pool.dev, 1);
			charsiu_npu_batch_alloc(s->pool.dev, NULL, 1);
		}
		for (unsigned i = 0; i < s->pool.n; i++) {
			const struct npu_tensor *t = &s->pool.t[i];
			size_t nx, ny;

			if (s->pool.id[i] < 0)
				continue;
			/*
			 * COUNTED HERE AND NOT OFF `tested`, which is
			 * incremented at the BOTTOM of the body and is skipped
			 * by the `continue` a failed matmul takes. A cap read
			 * off it would let a width whose matmuls are all being
			 * refused walk the whole pool paying the one row
			 * reference for every tensor -- the single most
			 * expensive thing here, spent on a width that measured
			 * nothing.
			 */
			if (maxt && seen >= maxt)
				break;
			seen++;
			nx = (size_t)mr * t->k;
			ny = (size_t)mr * t->n;
			X = realloc(X, nx * sizeof(*X));
			Y = realloc(Y, ny * sizeof(*Y));
			Yref = realloc(Yref, ny * sizeof(*Yref));
			if (!X || !Y || !Yref)
				goto out;
			/* every row different, or a batch could be right by
			 * copying one row over the rest */
			for (size_t j = 0; j < nx; j++)
				X[j] = (float)(((j * 2654435761u) >> 9) & 0xff)
				     / 255.0f - 0.5f;

			{
				double t0 = now_ms();

				for (unsigned r = 0; r < mr; r++) {
					charsiu_act_set(&a, X + (size_t)r * t->k,
							(int)t->k);
					charsiu_act_blocks(&a);
					/*
					 * int8's matvec READS a->q1 and the
					 * float path does not, so without this
					 * the reference came back all zeros on
					 * an int8 model -- and the run that
					 * finally produced both batched rows
					 * scored 0 of 224 against it.
					 */
					if (charsiu_npu_needs_q1(s->pool.dev))
						charsiu_act_q1(&a);
					charsiu_npu_matvec(s->pool.dev, s->pool.id[i],
						&a, Yref + (size_t)r * t->n);
				}
				t_one += now_ms() - t0;
			}
			{
				double t0 = now_ms();

				if (charsiu_npu_matmul(s->pool.dev, s->pool.id[i], X,
						       mr, Y))
					continue;
				t_bat += now_ms() - t0;
			}
			for (unsigned r = 0; r < mr; r++) {
				int ok = 1;
				double rworst = 0;

				for (unsigned j = 0; j < (unsigned)t->n; j++) {
					size_t o = (size_t)r * t->n + j;
					double d = fabs((double)Y[o]
							- (double)Yref[o]);
					double sc = fabs((double)Yref[o]);
					double rel = sc > 1e-3 ? d / sc : d;

					if (rel > worst)
						worst = rel;
					if (rel > rworst)
						rworst = rel;
					if (rel > 1e-3)
						ok = 0;
				}
				rows_ok += ok;
				rows_tot++;
				/*
				 * NAME THE TENSOR AND THE ROW when a width
				 * that is otherwise exact loses a few. m = 8
				 * comes back 871 of 904 -- 33 rows, not a
				 * whole tensor and not a whole row of them --
				 * where 4 and 16 either side are perfect, and
				 * a count of 33 cannot say whether it is one
				 * shape, one row index, or scattered. Eight
				 * lines is enough to tell those apart.
				 *
				 * FORTY, NOT EIGHT, AND THE ARITHMETIC IS
				 * WHY. 33 was written down as "every ffn_gate
				 * and ffn_up in the model, once each" and that
				 * is 32 -- there is a thirty third miss nobody
				 * has ever seen, because the cap stopped at
				 * eight. Whether it is the output head, whose
				 * slices are also 8192 wide, or something with
				 * no 8192 in it at all is the difference
				 * between two different rules, and one line
				 * settles it. Forty covers m = 8 whole and is
				 * still bounded if a width breaks outright.
				 */
				if (!ok && nbad < 40) {
					printf("      MISS %-24s k=%-5u n=%-5u"
					       " row %u of %u, worst rel %.2e\n",
					       t->name, (unsigned)t->k,
					       (unsigned)t->n, r, mr, rworst);
					nbad++;
					/*
					 * WHICH CHANNELS, AND WHOSE SLOT.
					 *
					 * A wrong row is a sum over K slices of
					 * the n slices that cover it, and the deal
					 * puts those slots on either core. The
					 * overlap fault was mapped by text for
					 * four days -- bad at 8, 10, 22, 24, clean
					 * at 12..20, 26 and 28..80 -- and text
					 * cannot say which core wrote the wrong
					 * numbers. The span says which n slice;
					 * the deal says which core it ran on and
					 * where its K slices ran. One n slice on
					 * one core is a different fault from a
					 * whole row across both.
					 */
					{
						unsigned c, w0 = 0, w1 = 0, nw = 0;
						unsigned i2, di, ki, n0, n1;

						for (c = 0; c < (unsigned)t->n; c++) {
							size_t o = (size_t)r * t->n + c;
							double d = fabs((double)Y[o] - (double)Yref[o]);
							double sc = fabs((double)Yref[o]);

							if ((sc > 1e-3 ? d / sc : d) > 1e-3) {
								if (!nw)
									w0 = c;
								w1 = c;
								nw++;
							}
						}
						printf("           wrong channels %u..%u,"
						       " %u of %u\n", w0, w1, nw,
						       (unsigned)t->n);
						for (i2 = 0; !charsiu_npu_slot_deal(s->pool.dev,
							s->pool.id[i], i2, &di, &ki, &n0, &n1); i2++) {
							unsigned inw = 0, i3, d3, k3, a3, b3;

							if (ki)
								break;	/* n fastest: K slice 0 came first */
							for (c = n0; c < n1 && c < (unsigned)t->n; c++) {
								size_t o = (size_t)r * t->n + c;
								double d = fabs((double)Y[o] - (double)Yref[o]);
								double sc = fabs((double)Yref[o]);

								if ((sc > 1e-3 ? d / sc : d) > 1e-3)
									inw++;
							}
							if (!inw)
								continue;
							printf("           n slice %u [%u,%u) on core %u:"
							       " %u wrong; its K slices on cores",
							       i2, n0, n1, di, inw);
							for (i3 = 0; !charsiu_npu_slot_deal(s->pool.dev,
								s->pool.id[i], i3, &d3, &k3, &a3, &b3); i3++)
								if (a3 == n0)
									printf(" %u", d3);
							printf("\n");
						}
						/*
						 * WHICH SIDE OF THE BUS. For the
						 * first wrong channels: every slot's
						 * word for (r, c) as the gather saw
						 * it, then the same word after the
						 * CPU's cache of the buffer is
						 * invalidated. The fresh sum coming
						 * back RIGHT says the CPU read a
						 * stale line (a fence or a cache
						 * story, fixable here); the fresh
						 * sum being the SAME wrong number
						 * says the hardware wrote it (a
						 * shared-silicon story, not fixable
						 * here). Twelve a width: each fresh
						 * read is an ioctl.
						 */
						for (c = 0, nw = 0; c < (unsigned)t->n && nw < 4 && ndeep < 12; c++) {
							size_t o = (size_t)r * t->n + c;
							double d = fabs((double)Y[o] - (double)Yref[o]);
							double sc = fabs((double)Yref[o]);
							double want = Yref[o], got = Y[o];
							double stale = 0.0, freshs = 0.0, fs = 1.0;
							uint32_t raw;
							float cb, fl;
							int nsl = 0;

							if ((sc > 1e-3 ? d / sc : d) <= 1e-3)
								continue;
							nw++;
							ndeep++;
							printf("           (%u,%u) want %.4e got %.4e |", r, c, want, got);
							for (i2 = 0; charsiu_npu_slot_deal(s->pool.dev,
								s->pool.id[i], i2, &di, &ki, &n0, &n1) == 0; i2++) {
								if (charsiu_npu_slot_word(s->pool.dev, s->pool.id[i],
									i2, r, c, 0, &raw, &cb, &fl))
									continue;
								printf(" k%u/core%u %.4e [%08x]", ki, di, (double)cb, raw);
								stale += cb;
								fs = fl;
								nsl++;
							}
							printf(" | fresh");
							for (i2 = 0; charsiu_npu_slot_deal(s->pool.dev,
								s->pool.id[i], i2, &di, &ki, &n0, &n1) == 0; i2++) {
								if (charsiu_npu_slot_word(s->pool.dev, s->pool.id[i],
									i2, r, c, 1, &raw, &cb, &fl))
									continue;
								printf(" k%u %.4e [%08x]", ki, (double)cb, raw);
								freshs += cb;
							}
							if (!nsl) {
								printf(" | no slot word (another tensor was called since)\n");
								continue;
							}
							freshs *= fs;
							stale *= fs;
							{
								double lim = fabs(want) > 1e-3 ? fabs(want) * 1e-3 : 1e-3;
								double limg = fabs(got) > 1e-3 ? fabs(got) * 1e-3 : 1e-3;

								printf(" -> %.4e (stale sum %.4e): %s\n", freshs, stale,
								       fabs(freshs - want) <= lim ? "STALE READ, the fresh word is right"
								       : fabs(freshs - got) <= limg ? "HARDWARE WROTE IT, the fresh word is the same wrong one"
								       : "NEITHER, the fresh word is a third value");
							}
						}
						fflush(stdout);
					}
				}
				/*
				 * ABSENT OR MISPLACED, ASKED OF THE ROW
				 * THAT MISSED. The count above says a row is
				 * wrong and cannot say why, and the two
				 * answers want different work.
				 *
				 * m = 8 loses row 0 of the n = 8192 tensors
				 * and nothing else, at that one width. The
				 * read order is a bijection there and takes no
				 * n, so it cannot be selective by n and the
				 * other seven rows being exact leaves row 0's
				 * values nowhere to be but its own slots. That
				 * is a deduction; this is the measurement it
				 * predicts, and it can come back either way:
				 *
				 *   absent      the block never wrote them and
				 *               no reading recovers them --
				 *               the surface is short
				 *   somewhere   they were written and put in
				 *               the wrong place, and the
				 *               deduction above is wrong
				 *
				 * ONE ROW OF ONE TENSOR A WIDTH, AND ON A
				 * WORK BUDGET. Each wanted value is looked for
				 * in the whole batch, so the cost is
				 * (values scanned) * m * n. The whole row at
				 * 8 by 8192 is 5.4e8 and takes about a second;
				 * the whole row of the 128256 wide head at
				 * m = 80 would be 1.3e12 and never finish. So
				 * the budget fixes how many of the row's
				 * channels are asked about and the line says
				 * how many that was -- a smaller sample of a
				 * question that can still be answered beats a
				 * whole one that hangs the round.
				 *
				 * The zero count is one pass and is over the
				 * whole row either way.
				 */
				if (!ok && !whered) {
					size_t live = 0, zero = 0;
					size_t tot = (size_t)mr * t->n;
					size_t look = 1000000000u / (tot ? tot : 1);

					whered = 1;
					if (look < 64)
						look = 64;
					if (look > (size_t)t->n)
						look = (size_t)t->n;
					for (unsigned j = 0; j < (unsigned)t->n; j++)
						if (Y[(size_t)r * t->n + j] == 0.0f)
							zero++;
					for (size_t j = 0; j < look; j++) {
						double w = Yref[(size_t)r * t->n + j];
						double sc = fabs(w);

						for (size_t o = 0; o < tot; o++)
							if (fabs((double)Y[o] - w)
							    <= (sc > 1e-3 ? sc * 1e-3
									  : 1e-3)) {
								live++;
								break;
							}
					}
					printf("      row %u of %s at m=%u:"
					       " %zu of the first %zu wanted"
					       " values are somewhere in the"
					       " batch, and %zu of the row's"
					       " %u slots came back exactly"
					       " zero\n",
					       r, t->name, mr, live, look, zero,
					       (unsigned)t->n);
					printf("        wanted ");
					for (unsigned j = 0; j < 6 && j < t->n; j++)
						printf("%11.4g",
						       Yref[(size_t)r * t->n + j]);
					printf("\n        got    ");
					for (unsigned j = 0; j < 6 && j < t->n; j++)
						printf("%11.4g",
						       Y[(size_t)r * t->n + j]);
					printf("\n");
				}
			}
			/*
			 * WRONG PLACE OR WRONG NUMBER, which are different
			 * faults and the row count above cannot tell apart.
			 *
			 * This is the question that cracked the accumulator's
			 * layout twice: are the wanted values IN the buffer at
			 * all? If they are, the arithmetic is right and only
			 * the order is wrong, and an order is something a map
			 * can be read for. If they are not, the order is
			 * irrelevant until the numbers are fixed.
			 *
			 * Only the first tensor, and only at the narrowest m,
			 * because it is O(n^2) in the row.
			 */
			if (!tested && mr == MS[0]) {
				size_t live = 0, tot = (size_t)mr * t->n;

				for (size_t q = 0; q < tot; q++)
					for (size_t o = 0; o < tot; o++) {
						double d = fabs((double)Y[o]
							  - (double)Yref[q]);
						double sc = fabs((double)Yref[q]);

						if (d <= (sc > 1e-3 ? sc * 1e-3
								    : 1e-3)) {
							live++;
							break;
						}
					}
				printf("  %s at m=%u: %zu of %zu wanted values"
				       " are somewhere in the batch\n",
				       t->name, mr, live, tot);
				/*
				 * BOTH ROWS OF BOTH PATHS. Row 0 came back
				 * exact and the run still agreed on nothing,
				 * so the question is what row 1 is: a copy of
				 * row 0 means the activation was packed once,
				 * and numbers belonging to neither row mean it
				 * was computed wrong.
				 */
				for (unsigned r = 0; r < mr && r < 3; r++) {
					printf("    row%u batched  ", r);
					for (unsigned j = 0; j < 6 && j < t->n; j++)
						printf("%9.3f",
						       Y[(size_t)r * t->n + j]);
					printf("\n    row%u one row  ", r);
					for (unsigned j = 0; j < 6 && j < t->n; j++)
						printf("%9.3f",
						       Yref[(size_t)r * t->n + j]);
					printf("\n");
				}
				/*
				 * AND WHERE THE MISSING ONES ARE. 74% present
				 * with row 0 exact says the loss is not spread
				 * evenly, and a per row count says which row
				 * lost them.
				 */
				for (unsigned r = 0; r < mr && r < 4; r++) {
					size_t have = 0;

					for (unsigned j = 0; j < (unsigned)t->n; j++) {
						double w = Yref[(size_t)r * t->n + j];
						double lim = fabs(w) > 1e-3
							   ? fabs(w) * 1e-3 : 1e-3;

						for (size_t o = 0; o < tot; o++)
							if (fabs((double)Y[o] - w) <= lim) {
								have++;
								break;
							}
					}
					printf("    row%u: %zu of %u of its values"
					       " are in the batch\n",
					       r, have, (unsigned)t->n);
				}
				/*
				 * AND WHERE EACH ONE LANDED, which is the
				 * permutation itself rather than a count of it.
				 *
				 * This is what npu_gemm_test --read does for
				 * the int8 accumulator, and it is how that
				 * layout was solved twice. There is no
				 * equivalent for w4a16: npu_gemm_test has no
				 * int4 at all and charsiu_int4 runs w4a8, so
				 * the runtime's own format has never had its
				 * output surface mapped at m > 1. This is that
				 * map, on the real path, with the real weights.
				 *
				 * Y IS ALREADY READ THROUGH charsiu_acc_index.
				 * The table below is therefore the permutation
				 * that is LEFT after this tree's read order, so
				 * "landed at (r, c) itself" is what correct
				 * looks like and anything else is the residue.
				 *
				 * THE WHOLE OF ROW 0, not its first six.
				 * Round 381 sampled six, saw 0 1 2 3 8 9, and
				 * had to explain afterwards why a layout that
				 * fit them scored 15 of 128. Six cannot say
				 * where a pattern stops.
				 *
				 * AND HOW TRUSTWORTHY IT IS. Every row
				 * reports the FIRST slot holding the value, so
				 * a value the reference produces twice gives
				 * one answer out of two and reads like one out
				 * of one. The distinct count is printed first
				 * for exactly that reason.
				 */
				/*
				 * POSITION BY POSITION FIRST, because the
				 * search below is fuzzy and this is not.
				 *
				 * "Is the value somewhere in the batch" matches
				 * on 1e-3 relative, which for a value near zero
				 * is 1e-3 ABSOLUTE -- so every small output
				 * matches every other small output and both the
				 * present count and the landed-at column are
				 * inflated by it. The board says how much:
				 * this reference has 1456 unique values in
				 * 4096, and a table is only as good as that.
				 *
				 * Comparing Y[r][c] against Yref[r][c] has no
				 * such freedom. It cannot say where a value
				 * WENT, but it says exactly where a row stops
				 * being right, which is the question row 0 has
				 * been raising for three rounds by being exact
				 * in its first six channels and agreeing on no
				 * row at all.
				 */
				for (unsigned r = 0; r < mr && r < 4; r++) {
					size_t agree = 0;
					long first = -1;

					for (unsigned c = 0; c < (unsigned)t->n; c++) {
						double w = Yref[(size_t)r * t->n + c];
						double d = fabs((double)Y[(size_t)r * t->n + c] - w);
						double lim = fabs(w) > 1e-3
							   ? fabs(w) * 1e-3 : 1e-3;

						if (d <= lim)
							agree++;
						else if (first < 0)
							first = c;
					}
					printf("    row%u in place: %zu of %u channels agree",
					       r, agree, (unsigned)t->n);
					if (first < 0)
						printf(", the whole row\n");
					else
						printf(", first wrong at channel %ld\n",
						       first);
				}
				/*
				 * AN OFFLINE SWEEP OF THE READ ORDER WAS
				 * WRITTEN HERE AND REMOVED, and the reason is
				 * worth keeping.
				 *
				 * It reconstructed the raw buffer from Y and
				 * scored candidate index functions against it
				 * without a board round. Y is not raw: the
				 * batched read is `yr[j] += fo[mp[j]] * sc[j]`
				 * and sc is PER OUTPUT CHANNEL, so a value
				 * scored at a different channel carries the
				 * wrong scale and the whole table is off by a
				 * ratio wherever a candidate crosses a group
				 * boundary. Nearly sound is exactly the kind of
				 * instrument this tree has been burned by.
				 *
				 * The family is two members anyway. Of a * A
				 * and the two halves swapped, only A = 4 and
				 * the swap are permutations at all -- 128 of
				 * 128 distinct slots against 68, 80, 96 and 64
				 * for A of 8, 1, 2 and 0 -- and A = 4 is the
				 * control. So CHARSIU_ACC_A picks between them
				 * and the board scores both exactly, through
				 * the real read path with the real scales.
				 */
				{
					size_t uniq = 0, q, o;
					/* NOT A MULTIPLE OF 32, or every sampled
					 * channel has a = 0 and the half that is
					 * wrong is never looked at. The last round
					 * stepped by 64 and every one of its 32
					 * samples was in the good half. */
					unsigned step = t->n >= 128
						      ? (unsigned)t->n / 32 + 4 : 4;

					for (q = 0; q < tot; q++) {
						double w = Yref[q];
						double lim = fabs(w) > 1e-3
							   ? fabs(w) * 1e-3 : 1e-3;
						size_t same = 0;

						for (o = 0; o < tot; o++)
							if (fabs((double)Yref[o] - w) <= lim)
								same++;
						if (same == 1)
							uniq++;
					}
					printf("    the reference has %zu unique"
					       " values in %zu (the table is only"
					       " as good as that)\n", uniq, tot);
					printf("    %-10s %-12s %-12s %-6s %s\n",
					       "(row,ch)", "want", "landed at",
					       "hits", "correct is (row,ch) itself");
					/*
					 * THE FIRST 64 CHANNELS IN FULL, then
					 * a coarse tail. The structure repeats
					 * every 32 -- a is (c%32)/16 and t is
					 * c%16 -- so one pair of super groups
					 * holds all of it, and the half that is
					 * WRONG is in there. A coarse sweep
					 * alone cannot solve a layout; that is
					 * how the last round sampled 32 channels
					 * and every one of them was in the good
					 * half.
					 */
					for (unsigned r = 0; r < mr && r < 2; r++) {
						unsigned st = r ? step * 4 : step;
						unsigned c;

						for (c = 0; c < (unsigned)t->n;
						     c = c < 64 ? c + 1 : c + st) {
							double w = Yref[(size_t)r * t->n + c];
							double lim = fabs(w) > 1e-3
								   ? fabs(w) * 1e-3 : 1e-3;
							size_t at = tot, hits = 0;

							for (o = 0; o < tot; o++)
								if (fabs((double)Y[o] - w) <= lim) {
									if (at == tot)
										at = o;
									hits++;
								}
							if (at == tot)
								printf("    (%u,%-5u) %12.4f %-12s %-6s\n",
								       r, c, w, "nowhere", "-");
							else
								printf("    (%u,%-5u) %12.4f (%zu,%-5zu) %-6zu%s\n",
								       r, c, w, at / t->n,
								       at % t->n, hits,
								       (at == (size_t)r * t->n + c)
								       ? "  <= correct" : "");
						}
					}
				}
			}
			/* what the hardware moved: the weights, once */
			mb += (double)t->k * t->n / 1e6;
			tested++;
		}
		if (!tested)
			continue;
		/*
		 * GB/s, BECAUSE A SPEEDUP CANNOT SAY WHETHER THERE IS ROOM
		 * LEFT. 3.73x against a one row loop sounds finished; the same
		 * run at 1.3 GB/s against a 9.5 GB/s hardware path says most of
		 * the time is not the hardware at all.
		 */
		{
			double pk, sb, fn, rd, pr, al, sc;
			unsigned an = 0;
			char tcol[24];

			charsiu_npu_batch_split(s->pool.dev, &pk, &sb, &fn, &rd, 1);
			pr = charsiu_npu_batch_prep(s->pool.dev, 1);
			al = charsiu_npu_batch_alloc(s->pool.dev, &an, 1);
			/* RESET IT TOO, or this per width row keeps a whole
			 * run's tail scale while its other four segments are
			 * cleared each iteration -- two counters in one line
			 * disagreeing about what they cover, which is the
			 * exact shape of the bug the note above records. */
			sc = charsiu_npu_batch_scale(s->pool.dev, 1);
			/*
			 * AND WHAT IS STILL MISSING. The five segments are
			 * printed with the remainder beside them, because the
			 * four of them came to 451 ms of a 606 ms matmul and
			 * nobody noticed until the shares were added up by
			 * hand. A breakdown that does not say what it failed to
			 * account for is an invitation to optimise the wrong
			 * third.
			 */
			/*
			 * THE TENSOR COUNT IS A FRACTION, ALWAYS. An
			 * uncapped row reads 225/225 and a capped one 8/225,
			 * so the two can never be confused for each other by
			 * anyone reading a single pasted line.
			 */
			snprintf(tcol, sizeof(tcol), "%u/%u", tested, n_staged);
			printf("  %3u  %9s  %10.2e  %6u of %-6u  %7.0f ms"
			       " %7.0f ms  %5.2fx  %7.1f  %6.2f"
			       "   prep %4.0f (alloc %4.0f x%u)  pack %4.0f"
			       "  submit %3.0f  fence %5.0f  read %4.0f"
			       "  scale %4.0f  rest %4.0f\n",
			       mr, tcol, worst, rows_ok, rows_tot, t_one,
			       t_bat, t_bat > 0 ? t_one / t_bat : 0.0,
			       t_bat * 1e3 / (tested * (double)mr),
			       t_bat > 0 ? mb / t_bat : 0.0,
			       pr, al, an, pk, sb, fn, rd, sc,
			       t_bat - (pr + pk + sb + fn + rd + sc));
		}
		rc = 0;
	}
	printf("\n  a speed with rows that do not agree is the speed of a"
	       " wrong answer.\n  the bar is relative and 1e-3: these are float"
	       " sums of thousands of\n  terms in two orders and will not be bit"
	       " identical.\n");
out:
	charsiu_act_free(&a);
	free(X); free(Y); free(Yref);
	return rc;
}


static void act_set_timed(struct charsiu_act *a, const float *x, int n)
{
	double t;

	if (stage_on <= 0) {
		charsiu_act_set(a, x, n);
		return;
	}
	t = now_ms();
	charsiu_act_set(a, x, n);
	act_ms += now_ms() - t;
}

/*
 * THE REALISERS ARE TIMED TOO, and they have to be. Once the work became
 * lazy, timing only charsiu_act_set would read 0.00 whether the quantisation
 * VANISHED or merely MOVED to a fallback -- and those are the two answers this
 * number exists to tell apart. The instrument follows the work.
 */
/*
 * THE UNTIMED BRANCH CALLS THE REAL FUNCTION, NOT ITSELF. Both of these
 * recursed instead, which is one word in a wrapper whose whole body is four
 * lines, and it was fatal in one place and silent in the other.
 *
 * On the NPU path act_q1_timed is reached on every routed projection, so with
 * CHARSIU_STAGES unset -- which is every ordinary run -- the first forward
 * recursed until the stack ran out. On the board that is a bare "Segmentation
 * fault" after "pinned to CPUs", with nothing to say where.
 *
 * On the CPU path act_blocks_timed is reached for every block quantised
 * weight, and there it was worse than a crash: an infinite recursion with no
 * side effect is undefined behaviour, so an optimising build is entitled to
 * delete it, and this one did. The blocks were then never realised, gguf_matvec
 * quietly took its float fallback, and the answers stayed CORRECT while the
 * quantised path this project exists to measure never ran.
 *
 * Found with ASan, which does not tail-call away the recursion and so reported
 * the stack overflow by name. An -O2 build cannot: it turns one of these into
 * a hang and the other into nothing at all.
 */
static void act_q1_timed(struct charsiu_act *a)
{
	double t;

	if (stage_on <= 0) {
		charsiu_act_q1(a);
		return;
	}
	t = now_ms();
	charsiu_act_q1(a);
	act_ms += now_ms() - t;
}

static void act_blocks_timed(struct charsiu_act *a)
{
	double t;

	if (stage_on <= 0) {
		charsiu_act_blocks(a);
		return;
	}
	t = now_ms();
	charsiu_act_blocks(a);
	act_ms += now_ms() - t;
}

static void matvec_again(struct llama_state *s, const struct gguf_tensor *w,
			 float *y);

/*
 * NPU quantisation mode: every routed tensor gets a second copy in the format
 * the hardware takes, built on first use. A linear lookup over at most 145
 * entries, which is nothing next to the matmul it is about to do.
 */

static int npu_mode(void)
{
	static int m = -1;

	if (m < 0) {
		const char *e = getenv("CHARSIU_NPU_QUANT");

		m = e && *e != '0';
	}
	return m;
}

/*
 * RK3588 DECODE ON THE CPU, THE PROMPT ON THE NPU (CHARSIU_NPU3588_DECODE_CPU=1,
 * default 0 until a board round prices it).
 *
 * The RK3588 NPU has no int4, so every decode token streams the weights as
 * int8 -- 596 MB a token for Qwen3-0.6B -- while the gguf's own q4_0 is 335
 * MB. Decode is bandwidth bound on both sides (~19-21 GB/s, r445: llama.cpp
 * q4_0 on the four A76 decodes 0.6B at 56 tok/s, Llama-1B 30, 1.7B 19.3,
 * against the NPU's 31.5 / 20.1 / 13.8), so the half-size stream on the CPU
 * is the faster one IF the CPU kernel is fast enough to reach the wall, which
 * is what the SDOT kernels in gguf.c are for.
 *
 * THIS IS AN ACCURACY CHANGE, NOT A SPEED KNOB: outside a prompt every
 * projection takes the gguf path (q4_0 weights as stored, activations in
 * blocks of 32, like llama.cpp) instead of the NPU's format (int8 weights,
 * one scale a row, the activation under ONE scale). The prompt's cache is
 * still the NPU's. Scored on the desk simulator, decode positions only
 * (charsiu_ppl --prefix, long.txt), it is the better of the two formats:
 * Qwen3-0.6B-Q4_0 -n 512 --prefix 128 45.19 -> 44.13, Llama-3.2-1B-Q4_0-pure
 * -n 320 --prefix 64 18.86 -> 18.39. The text is not the NPU arm's text.
 */
static int r88_decode_cpu(const struct llama_state *s)
{
	static int v = -1;

	if (!s->r88 || g_pstat_prompt)
		return 0;
	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU3588_DECODE_CPU", 0);
	return v;
}

/*
 * THE BODY OF THIS MOVED TO src/npupool.c, so that a graph which is not the
 * language model can stage a weight the same way. What is left is the shape the
 * rest of this file calls it in.
 */
static const struct npu_tensor *npu_get(struct llama_state *s,
					const struct gguf_tensor *w)
{
	return charsiu_pool_get(&s->pool, w);
}

/*
 * y = W x, over all of W's rows.
 *
 * The activation is quantised ONCE here, before the fan out, so its cost is
 * paid per matvec rather than per row and every thread reads the same buffer.
 */
static void matvec(struct llama_state *s, const struct gguf_tensor *w,
		   const float *x, float *y)
{
	act_set_timed(&s->act, x, (int)w->ne[0]);
	matvec_again(s, w, y);
}

/*
 * The same, for a weight that multiplies the activation the PREVIOUS call just
 * quantised. Q, K and V all read one RMSNorm output, and so do gate and up, so
 * six of the nine quantisations in a layer are of a vector already done.
 *
 * Only valid directly after matvec() on the same x, which is why it is a
 * separate name rather than a cache keyed on a pointer: the buffer is reused
 * between the attention and the feed forward halves, so pointer equality would
 * be wrong in exactly the place it looks right.
 */
/*
 * Several projections of ONE activation, in one submit and one fence.
 *
 * q, k and v all multiply the same RMSNorm output, and so do gate and up. Round
 * 321 measured the fence at 94% of the hardware path, so a fence removed is
 * worth more than a submit removed: 113 fences a token becomes 65.
 *
 * It falls back to one at a time whenever anything is not on the hardware, so
 * the arithmetic is the same either way and the tokens have to be identical.
 * CHARSIU_NPU_NOGROUP forces the fallback, which is the control.
 */
static int group_off(void)
{
	static int m = -1;

	if (m < 0)
		m = charsiu_env_flag("CHARSIU_NPU_NOGROUP", 0);
	return m;
}

/*
 * THE PER CALL COST IS CHARGED TO THE CALL, SO THE GATE BELONGS ON THE CALL
 * AND NOT ON THE TENSOR.
 *
 * npudev fits about 78 us a call before a byte has moved, so a dispatch can be
 * small enough that the fence costs more than the arithmetic is worth.
 * gemma-4-E2B is the model that has them, and it is the one model that lost the
 * round of record -- 8.91 against the vendor's 9.23. Its per layer embedding
 * runs inp_gate (256 x 1536) and proj (1536 x 256) once a layer, 0.39 MMAC
 * each, and neither can join a matvec_pair the way q, k and v do because proj
 * reads what inp_gate wrote. Six fences a layer against gemma3's four: 70 extra
 * a token, for 27.5 MMAC of work.
 *
 * A TENSOR GATE WOULD HAVE BROKEN THE PAIR. gemma4's attn_k and attn_v are
 * 256 x 1536 -- the SAME shape as inp_gate, to the element -- so a rule keyed
 * on the tensor refuses k and v as well, and those two ride q's fence for free.
 * Summing the pair is what tells the two cases apart: q, k and v together are
 * 3.9 MMAC and stay.
 *
 * THIS REFUSES THE DISPATCH, NOT THE STAGING. The quantised copy is still
 * built and the fallback multiplies with it (npu_matvec, not gguf_matvec), so
 * both arms do the same arithmetic on the same numbers and the tokens have to
 * be identical. That is also what makes the A/B clean: same memory, same load
 * time, and the only thing that moves is which processor multiplies.
 *
 * Default 0, which is OFF, because a default that moves rewrites every script
 * that read the empty environment as an arm. The number that belongs here is
 * the one a paired board round measures.
 */
static uint64_t npu_min_mac(void)
{
	static uint64_t v;
	static int set;

	if (!set) {
		const char *e = getenv("CHARSIU_NPU_MIN_MAC");

		v = e && *e ? strtoull(e, NULL, 10) : 0;
		set = 1;
	}
	return v;
}

static int npu_call_worth(uint64_t mac, const char *name)
{
	uint64_t min = npu_min_mac();
	static int said;

	if (mac >= min)
		return 1;
	/*
	 * Once, on stderr, naming a tensor and the knob. The maxn refusal next
	 * door spent months silent and it was the gate the output head hit.
	 */
	if (!said++)
		fprintf(stderr, "charsiu: %s stays on the CPU -- that call is "
			"%llu MACs, under CHARSIU_NPU_MIN_MAC=%llu (said once)\n",
			name, (unsigned long long)mac,
			(unsigned long long)min);
	return 0;
}

/*
 * EVERY PROJECTION PACKED AT LOAD, on the RK3588 backend. Lazily, the first
 * prompt paid for it: about 3.3 s of a 5 token prompt on a TaishanPi 4M, the
 * rk3588 tile layout of every weight, on top of the pool's own quantising.
 * These are the tensors the forward passes would hand npu_get, gated the way
 * matvec_again gates them, so the same set is packed -- the same bytes, only
 * earlier -- and anything this misses is still packed on first use.
 * CHARSIU_NPU3588_EAGER=0 is the lazy control.
 *
 * Both halves are charged to the staging clock (llama_stage_ms): the pool's
 * quantising already is, and the packing is added here.
 */
/*
 * The projections of layer l, or of the head at l == n_layer, in the order the
 * forward pass asks for them. ONE LIST: both stagings and the memory budget
 * walk it, so what is sized is what is staged.
 */
static unsigned stage_list(const struct llama_model *m, unsigned l,
			   const struct gguf_tensor *list[9])
{
	unsigned nl = 0;

	if (l < m->n_layer) {
		const struct llama_layer *L = &m->layers[l];

		list[nl++] = L->wq;
		list[nl++] = L->wk;
		list[nl++] = L->wv;
		list[nl++] = L->wo;
		list[nl++] = L->gate;
		list[nl++] = L->up;
		list[nl++] = L->down;
		list[nl++] = L->pl_inp_gate;
		list[nl++] = L->pl_proj;
	} else {
		list[nl++] = m->output;
		list[nl++] = m->pl_model_proj;
	}
	return nl;
}

static void r88_stage_all(struct llama_state *s)
{
	const struct llama_model *m = s->m;
	double t0 = now_ms(), q0 = charsiu_pool_stage_ms, dq, dt;
	unsigned seen = 0, on = 0;

	if (!npu_mode())
		return;
	for (unsigned l = 0; l <= m->n_layer; l++) {
		const struct gguf_tensor *list[9];
		unsigned nl = stage_list(m, l, list);

		for (unsigned i = 0; i < nl; i++) {
			const struct gguf_tensor *w = list[i];
			const struct npu_tensor *nt;

			if (!w || w->type == GGML_F32 || w->type == GGML_F16)
				continue;
			if ((uint64_t)w->ne[0] * (uint64_t)w->ne[1] < npu_min_mac())
				continue;
			nt = npu_get(s, w);
			if (!nt)
				continue;
			seen++;
			if (!npu3588_prepare(s->r88, nt)) {
				on++;
				/* the budget's release: the pack holds every
				 * channel and nothing here reads the codes */
				if (s->pool.release &&
				    !npu3588_host_reads(s->r88, nt)) {
					npu_tensor_release_q((struct npu_tensor *)nt);
					s->pool.released++;
				}
			}
		}
	}
	/* FUSE's slabs go to the device here, not at the prompt's first submits */
	npu3588_flush(s->r88);
	dq = charsiu_pool_stage_ms - q0;
	dt = now_ms() - t0;
	charsiu_pool_stage_ms += dt - dq;
	charsiu_details_add("charsiu: rk3588 NPU staged at load: %u of %u tensors "
			    "packed%s", on, seen, s->pool.refused_mem
			    ? " (the memory plan kept the rest on the CPU)" : "");
	if (charsiu_diag())
		fprintf(stderr, "charsiu: rk3588 NPU staged at load: %u of %u tensors packed "
			"in %.0f ms (quantise %.0f, pack %.0f); CHARSIU_NPU3588_EAGER=0 "
			"packs on first use\n", on, seen, dt, dq, dt - dq);
	else if (on < seen)
		fprintf(stderr, "charsiu: %u of %u weight tensors stay on the CPU "
			"(correct, slower; CHARSIU_DIAG=1 says why)\n",
			seen - on, seen);
}

/*
 * EVERY PROJECTION STAGED BEFORE THE FIRST PROMPT'S FIRST JOB, on the RK3576.
 *
 * Lazily, each tensor was quantised the first time the prompt reached it, so
 * the prompt's NPU jobs were separated by the time it took to quantise the
 * next tensor. rocket runtime suspends a core 50 ms after its last job
 * (pm_runtime autosuspend), and the job after a longer gap pays the resume --
 * the core reset, the PC state init and the IOMMU attach -- inside the prompt
 * clock, which subtracts only the staging itself. The built-in quantiser takes
 * about 21 ms a tensor on the board, so few gaps passed 50 ms. A quantiser
 * that takes longer passes it on every tensor: GPTQ's sidecar (r469, 9.6 s of
 * staging) and ACLIP's search (r473, 78 s) both left decode where it was and
 * made the prompt 25% and 48% slower, with the same codes/scales layout and
 * the same jobs.
 *
 * So at the start of the first batched chunk every projection is staged in the
 * order the chunk would have asked for it -- q k v o gate up down a layer,
 * then the head -- with the chunk's width already set, so the buffers the
 * prewarm builds are the ones it would have built. The head is staged with the
 * prewarm off, as it was: the lazy path reaches it after the chunk's scope has
 * closed. Same tensors, same order, same bits; only the gaps move out of the
 * prompt. CHARSIU_NPU_EAGER=0 is the lazy control.
 */
static void rk3576_stage_all(struct llama_state *s)
{
	const struct llama_model *m = s->m;
	unsigned keep_m = charsiu_pool_prewarm_m;
	double t0, q0, a0, p0, dt;

	if (s->staged_all || !s->pool.dev || s->r88 || !npu_mode())
		return;
	s->staged_all = 1;
	if (!charsiu_env_flag("CHARSIU_NPU_EAGER", 1))
		return;
	t0 = now_ms();
	q0 = charsiu_pool_quant_ms;
	a0 = charsiu_pool_add_ms;
	p0 = charsiu_pool_prewarm_ms;
	for (unsigned l = 0; l <= m->n_layer; l++) {
		const struct gguf_tensor *list[9];
		unsigned nl = stage_list(m, l, list);

		if (l == m->n_layer)
			charsiu_pool_prewarm_m = 0;
		for (unsigned i = 0; i < nl; i++) {
			const struct gguf_tensor *w = list[i];

			if (!w || w->type == GGML_F32 || w->type == GGML_F16)
				continue;
			(void)npu_get(s, w);
		}
	}
	charsiu_pool_prewarm_m = keep_m;
	/*
	 * WHERE THE STAGING GOES, because the RK3588's 5.7x (r467) came from
	 * knowing: its line split quantise from pack and the pack was the
	 * part worth porting. Timers only; nothing staged changes.
	 */
	dt = now_ms() - t0;
	charsiu_details_add("charsiu: rk3576 NPU staged: %u tensors%s", s->pool.n,
			    s->pool.refused_mem
			    ? " (the memory plan kept the rest on the CPU)" : "");
	if (charsiu_diag())
		fprintf(stderr, "charsiu: rk3576 NPU staged: %.0f ms (quantise "
			"%.0f, pack and upload %.0f, prewarm %.0f, the rest "
			"%.0f)\n", dt, charsiu_pool_quant_ms - q0,
			charsiu_pool_add_ms - a0, charsiu_pool_prewarm_ms - p0,
			dt - (charsiu_pool_quant_ms - q0)
			- (charsiu_pool_add_ms - a0)
			- (charsiu_pool_prewarm_ms - p0));
	if (charsiu_diag())
		charsiu_npu_stage_report(s->pool.dev, stderr);
	charsiu_mem_report("after staging");
}

/*
 * q, k and v, or gate and up, as ONE pool job when all of them decode on the
 * CPU from repacked weights: they multiply the same activation, and a job
 * each is a fan out, a fan in and a tail each. The rows of the tensors laid
 * end to end; every row is computed as it would be alone, so the bits are
 * the same. CHARSIU_CPU_GROUP=0 is a job a tensor.
 */
struct ck_group {
	const struct cpukern *k[3];
	float *y[3];
	uint64_t at[4];
	const struct charsiu_act *a;
	unsigned n;
};

static void ck_group_rows(void *ctx, uint64_t r0, uint64_t n)
{
	const struct ck_group *g = ctx;

	for (unsigned i = 0; i < g->n; i++) {
		uint64_t lo = r0 > g->at[i] ? r0 : g->at[i];
		uint64_t hi = r0 + n < g->at[i + 1] ? r0 + n : g->at[i + 1];

		if (lo < hi)
			cpukern_rows(g->k[i], g->a, g->y[i], lo - g->at[i], hi - lo);
	}
}

static int matvec_cpu_group(struct llama_state *s, const struct gguf_tensor **w,
			    float **y, unsigned n)
{
	static int on = -1;
	struct ck_group g;

	if (on < 0)
		on = charsiu_env_flag("CHARSIU_CPU_GROUP", 1);
	/* matvec_again's test for the NPU's number format, the other way up */
	if (!on || g_pool.n <= 1 ||
	    (npu_mode() && s->act.npu_ok && !r88_decode_cpu(s)))
		return -1;
	g.at[0] = 0;
	for (unsigned i = 0; i < n; i++) {
		/* matvec_again asks for the ones that are not there yet */
		g.k[i] = cpukern_have(w[i]);
		if (!g.k[i])
			return -1;
		g.y[i] = y[i];
		g.at[i + 1] = g.at[i] + w[i]->ne[1];
	}
	g.a = &s->act;
	g.n = n;
	act_blocks_timed(&s->act);
	pool_run(ck_group_rows, &g, g.at[n], CPUKERN_ROWS);
	return 0;
}

static void matvec_pair(struct llama_state *s, const float *x,
			const struct gguf_tensor *wa, float *ya,
			const struct gguf_tensor *wb, float *yb,
			const struct gguf_tensor *wc, float *yc)
{
	const struct gguf_tensor *w[3] = { wa, wb, wc };
	float *y[3] = { ya, yb, yc };
	const struct npu_tensor *nt[3];
	int ids[3];
	unsigned n = wc ? 3 : 2, i;
	uint64_t mac = 0;

	act_set_timed(&s->act, x, (int)wa->ne[0]);

	for (i = 0; i < n; i++)
		mac += (uint64_t)w[i]->ne[0] * (uint64_t)w[i]->ne[1];

	if (s->pool.dev && !group_off() && npu_mode() && s->act.npu_ok &&
	    npu_call_worth(mac, wa->name)) {
		for (i = 0; i < n; i++) {
			nt[i] = npu_get(s, w[i]);
			ids[i] = -1;
			if (nt[i])
				for (unsigned j = 0; j < s->pool.n; j++)
					if (&s->pool.t[j] == nt[i]) {
						ids[i] = s->pool.id[j];
						break;
					}
			if (ids[i] < 0)
				break;
		}
		/* int8 takes q1; int4 takes the float and never looks. Asked
		 * of every id: a group across the two widths runs as one
		 * call a width (npudev.c alt_split). */
		if (i == n)
			for (unsigned j = 0; j < n; j++)
				if (charsiu_npu_needs_q1_id(s->pool.dev, ids[j])) {
					act_q1_timed(&s->act);
					break;
				}
		if (i == n &&
		    !charsiu_npu_matvec_group(s->pool.dev, ids, n, &s->act, y))
			return;
	}

	/*
	 * THE RK3588 BACKEND, the same group as one round: one job a core for
	 * all the members, one submit and one wait a core, where it was one
	 * round a tensor. Each member is gated exactly as matvec_again gates
	 * it, and whatever the round did not do -- a member refused, or the
	 * whole round -- goes through matvec_again on its own, which is the
	 * per tensor path this replaces. CHARSIU_NPU_NOGROUP is the control.
	 */
	if (s->r88 && !group_off() && npu_mode() && s->act.npu_ok &&
	    !r88_decode_cpu(s)) {
		const struct npu_tensor *gt[3];
		float *gy[3];
		unsigned idx[3], ng = 0, done = 0;

		for (i = 0; i < n; i++) {
			const struct npu_tensor *t;

			if (w[i]->type == GGML_F32 || w[i]->type == GGML_F16)
				continue;
			t = npu_get(s, w[i]);
			if (!t || !npu_call_worth((uint64_t)w[i]->ne[0] *
						  (uint64_t)w[i]->ne[1], w[i]->name))
				continue;
			gt[ng] = t;
			gy[ng] = y[i];
			idx[ng++] = i;
		}
		if (ng >= 2) {
			unsigned got;

			act_q1_timed(&s->act);
			got = npu3588_matvec_group(s->r88, gt, ng, &s->act, gy);
			for (unsigned j = 0; j < ng; j++)
				if (got & (1u << j)) {
					npu_quantise_output((struct npu_tensor *)gt[j],
							    gy[j], gt[j]->n,
							    npu_out8_mode(),
							    s->act.q1_valid ?
							    s->act.d1 : 0.0f);
					done |= 1u << idx[j];
				}
			for (i = 0; i < n; i++)
				if (!(done & (1u << i)))
					matvec_again(s, w[i], y[i]);
			return;
		}
	}

	if (!matvec_cpu_group(s, w, y, n))
		return;
	for (i = 0; i < n; i++)
		matvec_again(s, w[i], y[i]);
}

static void matvec_again(struct llama_state *s, const struct gguf_tensor *w,
			 float *y)
{
	struct charsiu_act *a = &s->act;
	const struct npu_tensor *nt = NULL;
	const struct cpukern *ck = NULL;

	/* f32 and f16 stay where they are: the NPU takes int8 operands */
	if (npu_mode() && a->npu_ok && w->type != GGML_F32 &&
	    w->type != GGML_F16 && !r88_decode_cpu(s))
		nt = npu_get(s, w);

	/* the hardware path is one submit and does not fan out */
	if (nt) {
		int id = -1;

		/* one tensor is one dispatch here -- see npu_min_mac */
		if (npu_call_worth((uint64_t)w->ne[0] * (uint64_t)w->ne[1],
				   w->name))
			for (unsigned i = 0; i < s->pool.n; i++)
				if (&s->pool.t[i] == nt) {
					id = s->pool.id[i];
					break;
				}
		/*
		 * A failure here FALLS BACK rather than aborting. Round 313
		 * wedged the block on the first feed forward projection and the
		 * loop kept resubmitting a job that timed out every 1.9 seconds
		 * until the board was power cycled. A run that degrades to the
		 * CPU still finishes and still reports which shape stopped
		 * answering, which is worth more than either a hang or a crash.
		 */
		if (id >= 0 && charsiu_npu_needs_q1_id(s->pool.dev, id))
			act_q1_timed(a);
		if (id >= 0 && !charsiu_npu_matvec(s->pool.dev, id, a, y)) {
			npu_quantise_output((struct npu_tensor *)nt, y, nt->n,
					    npu_out8_mode(),
					    a->q1_valid ? a->d1 : 0.0f);
			return;
		}
	}

	/*
	 * THE RK3588 BACKEND, after the RK3576 one has declined (pool.dev is
	 * NULL on that SoC, so it always has). Same gate, same q1, and the
	 * same output step as the hardware path above; a refusal falls
	 * through to npu_matvec below, which is the answer it must equal.
	 */
	if (nt && s->r88 && npu_call_worth((uint64_t)w->ne[0] * (uint64_t)w->ne[1],
					   w->name)) {
		act_q1_timed(a);
		if (!npu3588_matvec(s->r88, nt, a, y)) {
			npu_quantise_output((struct npu_tensor *)nt, y, nt->n,
					    npu_out8_mode(),
					    a->q1_valid ? a->d1 : 0.0f);
			return;
		}
	}

	/*
	 * REALISE BEFORE THE FAN OUT, not inside the kernels: gguf_matvec and
	 * npu_matvec both run on the pool, and filling a shared buffer from
	 * four threads would be a race. Everything below this line is a
	 * FALLBACK -- the hardware path returned above -- so it is also the
	 * only place the CPU forms are needed at all.
	 */
	/*
	 * A TENSOR WHOSE HOST CODES THE MEMORY BUDGET GAVE BACK falls back to
	 * the gguf weights: the right model, rounded the CPU path's way.
	 */
	if (nt && !nt->q)
		nt = NULL;
	if (nt) {
		act_q1_timed(a);
		npu_outlier_prepare((struct npu_tensor *)nt, (unsigned)a->no, a->oi);
	} else {
		/* the repacked weights, made here the first time (cpukern.h):
		 * the same bits as gguf_matvec's */
		ck = cpukern_get(w, 1);
		act_blocks_timed(a);
	}

	if (g_pool.n <= 1) {
		if (nt) {
			npu_matvec(nt, a, y, 0, nt->n);
			npu_quantise_output((struct npu_tensor *)nt, y, nt->n,
					    npu_out8_mode(),
					    a->q1_valid ? a->d1 : 0.0f);
		} else if (ck) {
			cpukern_rows(ck, a, y, 0, w->ne[1]);
		} else {
			gguf_matvec(w, a, y, 0, w->ne[1]);
		}
		return;
	}

	g_pool.fn = NULL;
	g_pool.w = w;
	g_pool.nt = nt;
	g_pool.ck = ck;
	g_pool.a = a;
	g_pool.y = y;
	pool_arm(w->ne[1], ck ? CPUKERN_ROWS : 1);
	pool_go();

	/* after the fan in, because the scale is a property of the whole vector */
	if (nt)
		npu_quantise_output((struct npu_tensor *)nt, y, nt->n,
				    npu_out8_mode(),
				    a->q1_valid ? a->d1 : 0.0f);
}

/* ---- the small pieces ---------------------------------------------------- */

static void rmsnorm(float *out, const float *x, const struct gguf_tensor *g,
		    uint32_t n, float eps)
{
	float ss = 0.0f, scale;
	float gw[1];

	(void)gw;
	for (uint32_t i = 0; i < n; i++)
		ss += x[i] * x[i];
	scale = 1.0f / sqrtf(ss / (float)n + eps);

	/*
	 * The gain is one row of a tensor, and it is f32 in every file seen so
	 * far. Read it through gguf_row_f32 anyway rather than assuming.
	 */
	{
		/*
		 * _Thread_local, AND IT COST A WRONG ANSWER TO FIND OUT.
		 *
		 * This scratch was a plain function static, which is safe for
		 * exactly as long as nothing calls rmsnorm from two threads.
		 * The attention pool never did. The batched prompt's norm and
		 * residual stages went on the same pool on 2026-09-06 and did,
		 * and Qwen3 stopped being reproducible: ten runs of the same
		 * seed gave eight of one sentence and two of another, where
		 * the commit before gave ten of ten. Every thread was writing
		 * the gain row into one buffer and reading its neighbour's --
		 * and realloc can free it under them as well.
		 *
		 * It surfaced as "that model is nondeterministic anyway",
		 * which is the reading that would have shipped it.
		 */
		static _Thread_local float *buf;
		static _Thread_local uint32_t bufn;

		if (bufn < n) {
			buf = realloc(buf, n * sizeof(float));
			bufn = n;
		}
		gguf_row_f32(g, 0, buf);
		for (uint32_t i = 0; i < n; i++)
			out[i] = x[i] * scale * buf[i];
	}
}

static int fast_softmax(void)
{
	static int v = -1;

	if (v < 0)
		v = !charsiu_env_flag("CHARSIU_EXACT_SOFTMAX", 0) && !cpu_plain();
	return v;
}

/*
 * THE LAST SCALAR expf LOOP IN THE ATTENTION, with charsiu_vexpq sitting
 * in the header this file already includes.
 *
 * The serial split of a batched prompt on the board: scores 3.26, softmax
 * 1.89, values 3.82 ms a row. A fifth of the attention, in three scalar passes
 * with an expf AND a divide an element, between two passes that have been NEON
 * since round 370.
 *
 * Three things here round differently from the scalar loop, and each is the
 * trade the attention already made once: the maximum comes out of a lane wise
 * reduction, the sum is accumulated in four partial lanes rather than one
 * running total, and the normalisation multiplies by a single reciprocal
 * instead of dividing n times. CHARSIU_EXACT_SOFTMAX is the arm that says
 * whether any of that moved a token.
 *
 * Short rows stay scalar. The first positions of a prompt softmax over one
 * or two elements, and a vector prologue for those is slower than the loop it
 * replaces.
 */
/*
 * THE SCALE RIDES ALONG, AND IT COSTS NOTHING BECAUSE IT IS POSITIVE.
 *
 * Attention wants softmax(x * scale) and used to get it by multiplying the
 * row through first -- a whole extra pass over the row, read and write, and
 * at 852 tokens the rows total 186 million floats. It does not need one:
 * multiplication by a positive constant is monotonic, so max(x * s) is
 * max(x) * s, and the multiply then folds into the exponential pass's
 * existing load. Four passes a row become three.
 *
 * AND IT IS BIT IDENTICAL, not merely close. The old form stored x[i] * s
 * and read it back; an fp32 product is exactly representable in fp32, so the
 * store and reload changed nothing, and the subtraction is the same two
 * operands either way. scale = 1.0f is an exact identity, which is what makes
 * softmax() a wrapper rather than a second implementation.
 *
 * A NEGATIVE OR ZERO SCALE WOULD BREAK THE max IDENTITY. Attention's is
 * 1/sqrt(head_dim); the wrapper's is 1.
 */
static void softmax_scaled(float *x, int n, float scale)
{
	float mx, sum = 0.0f;
	int i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (fast_softmax() && n >= 8) {
		float32x4_t mv = vdupq_n_f32(x[0]);
		float32x4_t s0 = vdupq_n_f32(0.0f);
		float32x4_t s1 = vdupq_n_f32(0.0f);
		float32x4_t sv = vdupq_n_f32(scale);
		float32x4_t mxv, iv;
		float inv;

		for (; i + 4 <= n; i += 4)
			mv = vmaxq_f32(mv, vld1q_f32(x + i));
		mx = vmaxvq_f32(mv);
		for (; i < n; i++)
			if (x[i] > mx)
				mx = x[i];
		mx *= scale;
		mxv = vdupq_n_f32(mx);
		for (i = 0; i + 8 <= n; i += 8) {
			float32x4_t a = charsiu_vexpq(vsubq_f32(
				vmulq_f32(vld1q_f32(x + i), sv), mxv));
			float32x4_t b = charsiu_vexpq(vsubq_f32(
				vmulq_f32(vld1q_f32(x + i + 4), sv), mxv));

			vst1q_f32(x + i, a);
			vst1q_f32(x + i + 4, b);
			s0 = vaddq_f32(s0, a);
			s1 = vaddq_f32(s1, b);
		}
		sum = vaddvq_f32(vaddq_f32(s0, s1));
		for (; i < n; i++) {
			x[i] = expf(x[i] * scale - mx);
			sum += x[i];
		}
		inv = 1.0f / sum;
		iv = vdupq_n_f32(inv);
		for (i = 0; i + 4 <= n; i += 4)
			vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), iv));
		for (; i < n; i++)
			x[i] *= inv;
		return;
	}
#endif
	mx = x[0];
	for (i = 1; i < n; i++)
		if (x[i] > mx)
			mx = x[i];
	mx *= scale;
	for (i = 0; i < n; i++) {
		x[i] = expf(x[i] * scale - mx);
		sum += x[i];
	}
	for (i = 0; i < n; i++)
		x[i] /= sum;
}

static void softmax(float *x, int n)
{
	softmax_scaled(x, n, 1.0f);
}

/*
 * THE SAME SOFTMAX, READING x AND WRITING HALVES, with the exponentials
 * kept in a small scratch instead of going back where they came from.
 *
 * The scores matmul leaves m by npad floats in the device buffer, the softmax
 * rewrites them in place, and then the values pack reads them all back and
 * writes halves. That middle array is the largest thing in a prompt -- at 852
 * tokens the values group's pack alone is 152 ms -- and none of it needs to
 * reach DRAM twice: `tmp` is one row, four kilobytes, and stays in cache.
 *
 * THE ARITHMETIC IS UNCHANGED, WHICH IS THE ONLY REASON THE TEXT CAN BE.
 * The shipped path computes exp into the row, normalises the row in float,
 * and the pack converts `exp * inv`. This computes exp into tmp, normalises
 * tmp in float, and converts `exp * inv`. Same value, same rounding, same
 * order. Normalising the HALVES instead would have been one pass fewer and a
 * different number.
 */
static void softmax_scaled_half(const float *x, float *tmp, uint16_t *dst,
				int n, float scale)
{
	float mx, sum = 0.0f, inv;
	int i = 0;

	if (n <= 0)
		return;
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (fast_softmax() && n >= 8) {
		float32x4_t mv = vdupq_n_f32(x[0]);
		float32x4_t s0 = vdupq_n_f32(0.0f);
		float32x4_t s1 = vdupq_n_f32(0.0f);
		float32x4_t sv = vdupq_n_f32(scale);
		float32x4_t mxv;

		for (; i + 4 <= n; i += 4)
			mv = vmaxq_f32(mv, vld1q_f32(x + i));
		mx = vmaxvq_f32(mv);
		for (; i < n; i++)
			if (x[i] > mx)
				mx = x[i];
		mx *= scale;
		mxv = vdupq_n_f32(mx);
		for (i = 0; i + 8 <= n; i += 8) {
			float32x4_t a = charsiu_vexpq(vsubq_f32(
				vmulq_f32(vld1q_f32(x + i), sv), mxv));
			float32x4_t b = charsiu_vexpq(vsubq_f32(
				vmulq_f32(vld1q_f32(x + i + 4), sv), mxv));

			vst1q_f32(tmp + i, a);
			vst1q_f32(tmp + i + 4, b);
			s0 = vaddq_f32(s0, a);
			s1 = vaddq_f32(s1, b);
		}
		sum = vaddvq_f32(vaddq_f32(s0, s1));
		for (; i < n; i++) {
			tmp[i] = expf(x[i] * scale - mx);
			sum += tmp[i];
		}
		inv = 1.0f / sum;
		/* ONE WALK, NOT TWO. Normalising the scratch in place and
		 * then converting it reads and writes every element twice for
		 * no reason; the scratch is not read again after this. The
		 * arithmetic is unchanged, which tests/softmax_half.c holds
		 * to the last bit against the arm that does not fuse. */
		charsiu_f2h_scale_run(dst, tmp, (size_t)n, inv);
		return;
	}
#endif
	mx = x[0];
	for (i = 1; i < n; i++)
		if (x[i] > mx)
			mx = x[i];
	mx *= scale;
	for (i = 0; i < n; i++) {
		tmp[i] = expf(x[i] * scale - mx);
		sum += tmp[i];
	}
	for (i = 0; i < n; i++)
		dst[i] = charsiu_f2h(tmp[i] / sum);
}

/*
 * THE TWO SOFTMAXES AGAINST EACH OTHER, on a desk, to the last bit.
 *
 * softmax_scaled_half exists so the values pack does not have to read back
 * what the softmax just wrote, and it is a second copy of that arithmetic by
 * construction. What holds it is not that there is one copy but that the two
 * agree -- and they have to agree EXACTLY, because what reaches the hardware
 * is a half: one element rounding the other way changes a token.
 *
 * tests/softmax_half.c calls this. It lives here because both functions are
 * static and both arms of fast_softmax have to be reachable.
 */
int charsiu_softmax_half_selftest(void);
int charsiu_softmax_half_selftest(void)
{
	static const int ns[] = { 1, 2, 3, 7, 8, 9, 12, 15, 16, 31, 64, 100,
				  853, 1024 };
	float *a, *tmp;
	uint16_t *h;
	int fail = 0, i, k, pass;

	a = malloc(2048 * sizeof(*a));
	tmp = malloc(2048 * sizeof(*tmp));
	h = malloc(2048 * sizeof(*h));
	if (!a || !tmp || !h)
		return 1;
	/* both arms of fast_softmax(), which is what the NEON path is behind */
	for (pass = 0; pass < 2; pass++) {
		setenv("CHARSIU_FAST_SOFTMAX", pass ? "0" : "1", 1);
		for (k = 0; k < (int)(sizeof(ns) / sizeof(ns[0])); k++) {
			int n = ns[k];
			float *b = malloc((size_t)n * sizeof(*b));
			float sc = 0.0883883f;   /* 1/sqrt(128) */

			if (!b) { fail++; break; }
			for (i = 0; i < n; i++)
				a[i] = (float)((i * 37 % 101) - 50) * 0.17f
				     + (i % 7 == 0 ? 6.0f : 0.0f);
			memcpy(b, a, (size_t)n * sizeof(*b));
			softmax_scaled(b, n, sc);
			softmax_scaled_half(a, tmp, h, n, sc);
			for (i = 0; i < n; i++)
				if (h[i] != charsiu_f2h(b[i])) {
					printf("  arm %d n=%d: element %d is "
					       "%04x fused and %04x separate"
					       "\n",
					       pass, n, i, h[i],
					       charsiu_f2h(b[i]));
					fail++;
					break;
				}
			free(b);
		}
	}
	unsetenv("CHARSIU_FAST_SOFTMAX");
	free(a); free(tmp); free(h);
	return fail;
}

/*
 * RoPE, in BOTH pairings, because a gguf can want either and the wrong one is
 * not a crash.
 *
 * The HF checkpoints pair element i of a head with element i + d/2. For llama
 * and smollm3 the convert step PERMUTES Q and K so that pairing becomes the
 * interleaved (2i, 2i+1) one, and the runtime rotates interleaved. For qwen2,
 * qwen3 and phi3 it does not permute, so the runtime has to rotate halves.
 *
 * THE WRONG PAIRING STILL PRODUCES WORDS. Every element is still rotated by
 * an angle from the right table, just partnered with the wrong neighbour, so
 * the output stays inside the model's vocabulary and reads as English -- it
 * just loses track of position and repeats. That is what "the the capital of
 * of France" was: not a broken norm, a rotation against the wrong partner.
 */
/*
 * ONE ANGLE TABLE A TOKEN, NOT ONE A HEAD A LAYER.
 *
 * theta depends on the dimension pair and the position and on nothing else, so
 * the powf, the cosf and the sinf are the same numbers for every head of every
 * layer. This model asked for them 20480 times a token -- 40 head passes times
 * 32 pairs times 16 layers -- and needs 32. Round 367 measured the difference
 * as 1.79 ms a token, second only to attention on the CPU side.
 *
 * The values are identical, not approximated: same theta, same libm call, so
 * the tokens cannot move.
 */
static void rope_table(float *cs, uint32_t hd, int pos, float base,
		       const float *freq_factors)
{
	for (uint32_t i = 0; i < hd / 2; i++) {
		float theta = (float)pos * powf(base, -2.0f * (float)i / (float)hd);

		if (freq_factors)
			theta /= freq_factors[i];
		cs[2 * i]     = cosf(theta);
		cs[2 * i + 1] = sinf(theta);
	}
}

/*
 * y += bias. f32 and one dimensional in every qwen2 file measured, so this
 * refuses anything else rather than reading a quantised block as floats.
 */
static void add_bias(float *y, const struct gguf_tensor *b, uint32_t n)
{
	const float *v = (const float *)b->data;
	uint32_t i;

	if (b->type != 0 || b->nbytes < (uint64_t)n * sizeof(float))
		return;
	for (i = 0; i < n; i++)
		y[i] += v[i];
}

/*
 * RMS normalise EACH HEAD on its own, against one gain shared by all of them.
 *
 * This is qwen3's QK norm. It is not the layer norm applied to a longer
 * vector: the sum of squares is taken over one head's head_dim elements, so a
 * head with large values is not scaled down by its quiet neighbours. Doing it
 * over the whole q vector instead produces text that still reads fluently,
 * which is why this is written out rather than routed through rmsnorm().
 */
static void qk_norm(float *v, uint32_t nheads, uint32_t hd,
		    const struct gguf_tensor *g, float eps)
{
	static float *gain;
	static uint32_t gainn;
	static const struct gguf_tensor *cached;

	if (gainn < hd) {
		gain = realloc(gain, hd * sizeof(float));
		gainn = hd;
		cached = NULL;
	}
	if (!gain)
		return;
	/*
	 * NO GAIN IS A REAL CASE, not a missing argument. gemma4 normalises
	 * V with a bare RMS and no weight at all, so a NULL here means one
	 * rather than nothing.
	 */
	if (!g) {
		for (uint32_t h = 0; h < nheads; h++) {
			float *p = v + (size_t)h * hd;
			float ss = 0.0f, sc;

			for (uint32_t i = 0; i < hd; i++)
				ss += p[i] * p[i];
			sc = 1.0f / sqrtf(ss / (float)hd + eps);
			for (uint32_t i = 0; i < hd; i++)
				p[i] *= sc;
		}
		return;
	}
	/*
	 * The gain is re-read once per call rather than once per head: it is
	 * the same row for all of them, and a layer asks for two of these.
	 */
	if (cached != g) {
		gguf_row_f32(g, 0, gain);
		cached = g;
	}

	for (uint32_t h = 0; h < nheads; h++) {
		float *p = v + (size_t)h * hd;
		float ss = 0.0f, scale;

		for (uint32_t i = 0; i < hd; i++)
			ss += p[i] * p[i];
		scale = 1.0f / sqrtf(ss / (float)hd + eps);
		for (uint32_t i = 0; i < hd; i++)
			p[i] = p[i] * scale * gain[i];
	}
}

/*
 * THE SAME NORM WITH THE GAIN ALREADY IN HAND, BECAUSE qk_norm CANNOT BE
 * CALLED FROM TWO THREADS.
 *
 * qk_norm keeps the dequantised gain in a `static` -- the buffer, its length,
 * and which tensor it holds -- so a layer's two calls re-read one row instead
 * of two. All three are written on the way through, INCLUDING the length check
 * the no-gain case takes before it returns, so two rows normalising at once
 * race on every one of them.
 *
 * The host caught it the first time the rope stage went on the pool: three
 * models of four came back with different text and the fourth was Phi-3.5,
 * which has no q_norm and never enters the function. That is as clean a
 * fingerprint as a race gets, and it cost nothing, because the host runs this
 * path with no card.
 *
 * So the pooled path dequantises each gain ONCE a layer, before the rows, and
 * passes a read only pointer. NULL still means a bare RMS with no weight,
 * which is what gemma4 does to V. Decode keeps qk_norm and its static.
 */
static void qk_norm_gain(float *v, uint32_t nheads, uint32_t hd,
			 const float *gain, float eps)
{
	for (uint32_t h = 0; h < nheads; h++) {
		float *p = v + (size_t)h * hd;
		float ss = 0.0f, sc;

		for (uint32_t i = 0; i < hd; i++)
			ss += p[i] * p[i];
		sc = 1.0f / sqrtf(ss / (float)hd + eps);
		if (gain)
			for (uint32_t i = 0; i < hd; i++)
				p[i] = p[i] * sc * gain[i];
		else
			for (uint32_t i = 0; i < hd; i++)
				p[i] *= sc;
	}
}

static void rope(float *v, uint32_t nheads, uint32_t hd, const float *cs,
		 int neox)
{
	for (uint32_t h = 0; h < nheads; h++) {
		float *p = v + h * hd;

		for (uint32_t i = 0; i < hd / 2; i++) {
			float c = cs[2 * i], s = cs[2 * i + 1];
			uint32_t a = neox ? i : 2 * i;
			uint32_t b = neox ? i + hd / 2 : 2 * i + 1;
			float x0 = p[a];
			float x1 = p[b];

			p[a] = x0 * c - x1 * s;
			p[b] = x0 * s + x1 * c;
		}
	}
}

/* ---- load ---------------------------------------------------------------- */

static const struct gguf_tensor *need(const struct gguf *g, const char *name)
{
	const struct gguf_tensor *t = gguf_tensor(g, name);

	if (!t)
		fprintf(stderr, "llama: the file has no tensor %s\n", name);
	else if (!t->nbytes)
		fprintf(stderr, "llama: %s is %s, which this build cannot read\n",
			name, ggml_type_name(t->type));
	return t && t->nbytes ? t : NULL;
}

/*
 * Every buffer of the forward pass is sized from the shape keys, and every
 * read and write of it goes by the tensor's own ne[]. A file whose two halves
 * disagree writes past a buffer: a 4096 wide embedding row into an n_embd of
 * 1024. So each tensor is held to its key-derived shape at load. A missing
 * optional tensor (NULL) passes.
 */
static int shaped(const struct gguf_tensor *t, uint64_t k, uint64_t n)
{
	if (!t || (t->ne[0] == k && t->ne[1] == n &&
		   t->ne[2] == 1 && t->ne[3] == 1))
		return 1;
	fprintf(stderr, "llama: %s is %llu x %llu where the file's shape keys "
		"ask for %llu x %llu\n", t->name,
		(unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
		(unsigned long long)k, (unsigned long long)n);
	return 0;
}

/* One layer against the keys; L's own head and ff widths are gemma4's. */
static int layer_shaped(const struct llama_model *m, const struct llama_layer *L)
{
	uint64_t d = m->n_embd, hd = L->head_dim, np = m->n_embd_pl;
	uint64_t q = (uint64_t)m->n_head * hd;
	uint64_t kv = (uint64_t)m->n_head_kv * hd;

	/* the forward pass adds all three biases or none */
	if (!L->bq != !L->bk || !L->bq != !L->bv) {
		fprintf(stderr, "llama: %s has a bias on some of q, k and v "
			"and not on all\n", L->wq->name);
		return 0;
	}
	return shaped(L->attn_norm, d, 1) && shaped(L->ffn_norm, d, 1) &&
	       shaped(L->attn_post_norm, d, 1) &&
	       shaped(L->ffn_post_norm, d, 1) &&
	       shaped(L->wq, d, q) && shaped(L->wk, d, kv) &&
	       shaped(L->wv, d, kv) && shaped(L->wo, q, d) &&
	       shaped(L->bq, q, 1) && shaped(L->bk, kv, 1) &&
	       shaped(L->bv, kv, 1) &&
	       shaped(L->q_norm, hd, 1) && shaped(L->k_norm, hd, 1) &&
	       shaped(L->gate, d, L->n_ff) && shaped(L->up, d, L->n_ff) &&
	       shaped(L->down, L->n_ff, d) &&
	       shaped(L->pl_inp_gate, d, np) && shaped(L->pl_proj, np, d) &&
	       shaped(L->pl_post_norm, d, 1) && shaped(L->out_scale, 1, 1);
}

/*
 * A row range of a row-major tensor, without copying: rows are contiguous and
 * every quantised type here has a fixed number of bytes per row, so a slice is
 * the same data pointer moved forward with fewer rows.
 */
static int subtensor(struct gguf_tensor *dst, const struct gguf_tensor *src,
		     uint64_t row0, uint64_t nrows, const char *part)
{
	uint64_t per;

	if (!src || !src->ne[1] || src->nbytes % src->ne[1])
		return -1;
	per = src->nbytes / src->ne[1];
	if (row0 + nrows > src->ne[1])
		return -1;
	*dst = *src;
	/*
	 * A SLICE NEEDS ITS OWN NAME. The weight cache is keyed on name, n
	 * and k, and phi3's three slices of attn_qkv agree on all three: q's
	 * weights would come back for k and for v. Nothing reads it today
	 * because the cache is opt-in, which is exactly the kind of bug that
	 * waits.
	 */
	snprintf(dst->name, sizeof(dst->name), "%.*s.%s",
		 (int)(sizeof(dst->name) - strlen(part) - 2), src->name, part);
	dst->ne[1] = nrows;
	dst->data = (const uint8_t *)src->data + row0 * per;
	dst->nbytes = nrows * per;
	return 0;
}

/*
 * MD5, RFC 1321, for one purpose: saying whether a calibration file shipped
 * for a model belongs to the model file on disk. The zoo publishes md5s, so
 * that is the key the shipped file carries.
 */
struct md5c {
	uint32_t h[4];
	uint64_t len;
	unsigned char buf[64];
	unsigned nb;
};

static void md5_block(uint32_t h[4], const unsigned char *p)
{
	static const uint32_t K[64] = {
		0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf,
		0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af,
		0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e,
		0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
		0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6,
		0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8,
		0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
		0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
		0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039,
		0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97,
		0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d,
		0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
		0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391 };
	static const unsigned char R[64] = {
		7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
		5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
		4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
		6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21 };
	uint32_t w[16], a = h[0], b = h[1], c = h[2], d = h[3];

	for (int i = 0; i < 16; i++)
		w[i] = (uint32_t)p[4 * i] | (uint32_t)p[4 * i + 1] << 8 |
		       (uint32_t)p[4 * i + 2] << 16 | (uint32_t)p[4 * i + 3] << 24;
	for (int i = 0; i < 64; i++) {
		uint32_t f, t;
		int g;

		if (i < 16) { f = (b & c) | (~b & d); g = i; }
		else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) & 15; }
		else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) & 15; }
		else { f = c ^ (b | ~d); g = (7 * i) & 15; }
		t = d;
		d = c;
		c = b;
		f += a + K[i] + w[g];
		b += (f << R[i]) | (f >> (32 - R[i]));
		a = t;
	}
	h[0] += a; h[1] += b; h[2] += c; h[3] += d;
}

static void md5_init(struct md5c *c)
{
	c->h[0] = 0x67452301; c->h[1] = 0xefcdab89;
	c->h[2] = 0x98badcfe; c->h[3] = 0x10325476;
	c->len = 0;
	c->nb = 0;
}

static void md5_add(struct md5c *c, const unsigned char *p, size_t n)
{
	c->len += n;
	if (c->nb) {
		while (n && c->nb < 64) { c->buf[c->nb++] = *p++; n--; }
		if (c->nb < 64)
			return;
		md5_block(c->h, c->buf);
		c->nb = 0;
	}
	for (; n >= 64; p += 64, n -= 64)
		md5_block(c->h, p);
	memcpy(c->buf, p, n);
	c->nb = (unsigned)n;
}

static void md5_hex(struct md5c *c, char out[33])
{
	uint64_t bits = c->len * 8;
	unsigned char pad = 0x80, z = 0, l[8];

	md5_add(c, &pad, 1);
	while (c->nb != 56)
		md5_add(c, &z, 1);
	for (int i = 0; i < 8; i++)
		l[i] = (unsigned char)(bits >> (8 * i));
	md5_add(c, l, 8);
	for (int i = 0; i < 16; i++)
		snprintf(out + 2 * i, 3, "%02x",
			 (unsigned)(c->h[i / 4] >> (8 * (i % 4))) & 0xff);
}

/*
 * The model's md5, remembered beside the weight cache as "size mtime md5" so
 * it is read once per file and not once per load: hashing a gigabyte is
 * seconds on the board. 0 on success.
 */
static int model_md5(const char *path, char out[33])
{
	struct stat sb;
	char memo[1100], line[128];
	const char *xdg = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
	const char *base = path_name(path);
	unsigned long long ms, mt;
	char mh[40];
	FILE *f;

	if (stat(path, &sb))
		return -1;
	memo[0] = '\0';
	if (xdg && *xdg)
		snprintf(memo, sizeof(memo), "%s/charsiu/%s.md5", xdg, base);
	else if (home && *home)
		snprintf(memo, sizeof(memo), "%s/.cache/charsiu/%s.md5", home,
			 base);
	if (*memo && (f = fopen(memo, "r"))) {
		int ok = fgets(line, sizeof(line), f) &&
			 sscanf(line, "%llu %llu %39s", &ms, &mt, mh) == 3 &&
			 ms == (unsigned long long)sb.st_size &&
			 mt == (unsigned long long)sb.st_mtime &&
			 strlen(mh) == 32;

		fclose(f);
		if (ok) {
			memcpy(out, mh, 33);
			return 0;
		}
	}
	f = fopen(path, "rb");
	if (!f)
		return -1;
	{
		struct md5c c;
		unsigned char *buf = malloc(1 << 20);
		size_t got;

		if (!buf) {
			fclose(f);
			return -1;
		}
		md5_init(&c);
		while ((got = fread(buf, 1, 1 << 20, f)) > 0)
			md5_add(&c, buf, got);
		free(buf);
		fclose(f);
		md5_hex(&c, out);
	}
	if (*memo) {
		char dir[1100];
		char *sl;

		snprintf(dir, sizeof(dir), "%s", memo);
		sl = strrchr(dir, '/');
		if (sl) {
			char *up;

			*sl = '\0';
			/* ~/.cache itself may not be there on a fresh account */
			up = strrchr(dir, '/');
			if (up && up != dir) {
				*up = '\0';
				mkdir(dir, 0755);
				*up = '/';
			}
			mkdir(dir, 0755);
		}
		f = fopen(memo, "w");
		if (f) {
			fprintf(f, "%llu %llu %s\n",
				(unsigned long long)sb.st_size,
				(unsigned long long)sb.st_mtime, out);
			fclose(f);
		} else {
			/* seconds at every start, so it is said */
			fprintf(stderr, "charsiu: cannot write %s (%s): this model is "
				"hashed again at every start\n", memo, strerror(errno));
		}
	}
	return 0;
}
/*
 * Read the header of a step table: 0 and the md5 and size of the gguf it was
 * recorded on, or -1 when the file is not a charsiu table.
 */
static int aclip_header(const char *sib, char want[33],
			unsigned long long *want_size)
{
	char text[512], magic[8];
	uint32_t tl;
	FILE *f = fopen(sib, "rb");

	want[0] = '\0';
	*want_size = 0;
	if (!f)
		return -1;
	if (fread(magic, 1, sizeof(magic), f) != sizeof(magic) ||
	    memcmp(magic, "CSACLIP2", sizeof(magic)) ||
	    fread(&tl, sizeof(tl), 1, f) != 1) {
		fclose(f);
		return -1;
	}
	if (tl >= sizeof(text))
		tl = sizeof(text) - 1;
	tl = (uint32_t)fread(text, 1, tl, f);
	text[tl] = '\0';
	fclose(f);
	{
		const char *p = strstr(text, "md5=");
		const char *q = strstr(text, "size=");

		if (p)
			sscanf(p + 4, "%32[0-9a-f]", want);
		if (q)
			*want_size = strtoull(q + 5, NULL, 10);
	}
	return 0;
}

/*
 * Does <path>.aclip validate for the gguf at path? One of
 * CHARSIU_ACLIP_TABLE_*; md5 gets the gguf's md5 when it is MATCH. The md5 of
 * the table's header is compared first and the gguf is hashed only when the
 * size agrees (model_md5 remembers it, so that is once per file).
 */
static int aclip_table_state(const char *path, char sib[1100], char md5[33])
{
	char want[33];
	unsigned long long want_size;
	struct stat sb;
	int len = snprintf(sib, 1100, "%s.aclip", path);

	md5[0] = '\0';
	if (len < 0 || len >= 1100 || stat(sib, &sb))
		return CHARSIU_ACLIP_TABLE_NONE;
	if (aclip_header(sib, want, &want_size))
		return CHARSIU_ACLIP_TABLE_BAD;
	if (stat(path, &sb) || strlen(want) != 32 ||
	    want_size != (unsigned long long)sb.st_size)
		return CHARSIU_ACLIP_TABLE_OTHER;
	if (model_md5(path, md5) || strcmp(md5, want)) {
		md5[0] = '\0';
		return CHARSIU_ACLIP_TABLE_OTHER;
	}
	return CHARSIU_ACLIP_TABLE_MATCH;
}

int charsiu_model_md5(const char *path, char out[33])
{
	return model_md5(path, out);
}

#define R76_INT8_KV "0-999:attn_k+attn_v"
#define R76_INT8_NOTABLE "0-999:attn_k+attn_v+ffn_down"
#define R76_INT8_ALL "0-999"

/* CHARSIU_NPU_INT8_LAYERS is a rule's (the three above), set by
 * r76_int8_auto: the memory plan may take it back (mem_budget) */
static int r76_int8_ours;

/*
 * A MODEL THAT SEES PICTURES KEEPS EVERY LAYER AT EIGHT BITS ON THE RK3576.
 * That is a model with mmproj-<its name> beside it, or one the caller is about
 * to open a tower for (llama_expect_pictures).
 *
 * 96 labelled COCO pictures, one greedy sentence each, 248 objects to name, on
 * the CPU in the board's arithmetic; objects named (and named, not there):
 *
 *                          the CPU   eight bits  table, k and v
 *   SmolVLM-256M Q8_0      142 (36)   128 (41)     103 (35)
 *   SmolVLM-500M Q8_0      148 (41)   120 (31)     106 (31)
 *
 * The output head is not a layer and stays at four bits; with it at eight too
 * (CHARSIU_NPU_W4V=0) they name 137 and 134. Decode, TaishanPi 3M, the 256M:
 * 51 -> 45 tok/s. The memory plan may step the layers down.
 */
static int r76_sees, r76_expect;

void llama_expect_pictures(void)
{
	r76_expect = 1;
}

static int has_mmproj(const char *path)
{
	const char *b = path_name(path);
	char f[1100];
	int n = snprintf(f, sizeof(f), "%.*smmproj-%s", (int)(b - path), path, b);

	return n > 0 && (size_t)n < sizeof(f) && !access(f, R_OK);
}

/*
 * WHAT THIS PROCESS CHOSE FOR THIS MODEL AND ITS MEMORY. A conversation that
 * starts this program again (/set context, /model) hands its environment on,
 * and there these would read as the caller's: k and v at eight bits that the
 * plan may not take back, on whatever model, a mirror held to what the old
 * context left, or the last model's step table, which fits any tensor of the
 * same name and shape.
 */
static const char *env_ours[16];

static int env_is_ours(const char *name)
{
	for (size_t i = 0; i < sizeof(env_ours) / sizeof(env_ours[0]); i++)
		if (env_ours[i] && !strcmp(env_ours[i], name))
			return 1;
	return 0;
}

/* `name` is a literal. One the caller set stays the caller's. */
static void env_choose(const char *name, const char *value)
{
	if (!getenv(name) && !env_is_ours(name))
		for (size_t i = 0; i < sizeof(env_ours) / sizeof(env_ours[0]); i++)
			if (!env_ours[i]) {
				env_ours[i] = name;
				break;
			}
	setenv(name, value, 1);
}

int llama_env_ours(const char *entry)
{
	for (size_t i = 0; i < sizeof(env_ours) / sizeof(env_ours[0]); i++) {
		size_t n = env_ours[i] ? strlen(env_ours[i]) : 0;

		if (n && !strncmp(entry, env_ours[i], n) && entry[n] == '=')
			return 1;
	}
	return 0;
}

/*
 * The RK3576's eight-bit layers (charsiu_r76_int8_default), on the NPU only:
 * the desk's CPU reference keeps measuring what it is told to. Returns what
 * was set, or NULL.
 */
static const char *r76_int8_auto(const struct llama_model *m, const char *md5)
{
	const char *mix;
	char arch[64] = "";
	int ours = 0;

	if (!charsiu_env_flag("CHARSIU_NPU", 0) ||
	    charsiu_soc(NULL, 0) != CHARSIU_SOC_RK3576)
		return NULL;
	gguf_get_str(&m->gguf, "general.architecture", arch, sizeof(arch));
	mix = charsiu_r76_int8_default(md5, arch, &ours);
	if (r76_sees && !getenv("CHARSIU_NPU_INT8_LAYERS")) {
		mix = R76_INT8_ALL;
		ours = 1;
	}
	if (mix)
		env_choose("CHARSIU_NPU_INT8_LAYERS", mix);
	r76_int8_ours = mix && ours;
	if (r76_int8_ours && r76_sees)
		charsiu_details_say("charsiu: every layer at eight bits, because "
			"this model sees pictures; CHARSIU_NPU_INT8_LAYERS=none "
			"for all int4\n");
	else if (r76_int8_ours)
		charsiu_details_say("charsiu: k and v projections at eight bits "
			"in every layer, int4 on the rest: int4 costs them the "
			"most for their size; CHARSIU_NPU_INT8_LAYERS=none "
			"for all int4\n");
	return mix;
}

/*
 * INT4 WITHOUT A STEP TABLE ON THE RK3576: every tensor's group is the widest
 * divisor of its K (CHARSIU_NPU_W4_GROUP_FIT), and k, v and ffn_down stay at
 * eight bits. One plain step for up to 8960 weights is what made a small model
 * loop, and this is the only set of those tried that does not.
 *
 * Forty greedy questions, half of them Chinese, 110 tokens each, the CPU in
 * the board's configuration (tests/ci_loops.py); replies that loop:
 *
 *                          the CPU  plain int4  this  own table  table, k and v
 *   Qwen2.5-1.5B Q4_0         1        19        0       10            8
 *   Qwen3-0.6B Q4_0           0         6        0        0            0
 *   Llama-3.2-1B Q4_0         1         5        1        3            0
 *   gemma-3-1b Q4_0           1         7        1        0            0
 *
 * So a table is not made on the first run any more, which took minutes, and
 * qwen2 does not use one that is there; the rest keep theirs, with k and v at
 * eight bits on llama and gemma3. It costs decode: TaishanPi 3M under Windows,
 * Qwen2.5-1.5B 12.5 -> 10.5 tok/s, Qwen3-0.6B 23.8 -> 19.4.
 *
 * CHARSIU_ACLIP_SELFCAL=1 is the old way: this model's own table, made once.
 * CHARSIU_NPU_W4_ACLIP=0 is the plain steps. Returns 1 when it is chosen.
 */
static int r76_notable_auto(const struct llama_model *m, int table)
{
	const char *mix;
	char arch[64] = "";

	if (!charsiu_env_flag("CHARSIU_NPU", 0) ||
	    charsiu_soc(NULL, 0) != CHARSIU_SOC_RK3576)
		return 0;
	gguf_get_str(&m->gguf, "general.architecture", arch, sizeof(arch));
	mix = charsiu_r76_notable(table, arch);
	if (!mix)
		return 0;
	if (r76_sees)
		mix = R76_INT8_ALL;
	if (!getenv("CHARSIU_NPU_W4_GROUP_FIT"))
		env_choose("CHARSIU_NPU_W4_GROUP_FIT", "1");
	if (!getenv("CHARSIU_NPU_INT8_LAYERS")) {
		env_choose("CHARSIU_NPU_INT8_LAYERS", mix);
		r76_int8_ours = 1;
	}
	charsiu_details_say("charsiu: int4 without a step table: %s%s"
		"CHARSIU_NPU_W4_ACLIP=0 for plain int4\n",
		charsiu_env_flag("CHARSIU_NPU_W4_GROUP_FIT", 0) ?
		"groups that divide every row; " : "",
		!r76_int8_ours ? "" : r76_sees ? "every layer at eight bits, "
		"because this model sees pictures; " :
		"k, v and ffn_down at eight bits; ");
	return 1;
}

/*
 * INT4 STEPS CHOSEN BY CALIBRATION, ON WHEN THE MODEL'S OWN TABLE IS HERE.
 *
 * <model>.gguf.aclip is what charsiu-get fetches beside a zoo model: the step
 * CHARSIU_NPU_W4_ACLIP's search chose for every row and group of every int4
 * projection, recorded on the desk from calibration text that is not an
 * evaluation text, behind a header naming the md5 and size of the gguf it was
 * recorded on (npuquant.c, ACLIP_TABLE_MAGIC). When the gguf on disk is that
 * file, CHARSIU_NPU_W4_ACLIP is pointed at it. The table holds the search's
 * answer, so the board does not search: staging costs what it costs plain.
 *
 * The environment wins, as it does for .awq: CHARSIU_NPU_W4_ACLIP=0 is off,
 * any other value is what the caller asked for. A table for some other gguf is
 * declined out loud. Only an int4 run reads it at all.
 *
 * With no table beside the model the RK3576 does without (r76_notable_auto).
 * The RK3588, and the RK3576 with CHARSIU_ACLIP_SELFCAL=1, use the model's own
 * table from the cache, made once by charsiu_calibrate (src/aclipcal.c).
 */
static void aclip_auto(struct llama_model *m, const char *path)
{
	const char *w4 = getenv("CHARSIU_NPU_W4V"), *w4b = getenv("CHARSIU_NPU_W4");
	char sib[1100], md5[33];
	int table;

	if (getenv("CHARSIU_NPU_W4_ACLIP"))
		return;
	/* an offline weight file decides the int4 weights on its own */
	if (getenv("CHARSIU_W4_FILE") && *getenv("CHARSIU_W4_FILE"))
		return;
	if (!((w4 && *w4 && *w4 != '0') || (w4b && *w4b && *w4b != '0')))
		return;
	table = aclip_table_state(path, sib, md5);
	if (table == CHARSIU_ACLIP_TABLE_BAD)
		fprintf(stderr, "charsiu: %s is not a charsiu calibration "
			"file, so it is not used\n", sib);
	else if (table == CHARSIU_ACLIP_TABLE_OTHER)
		fprintf(stderr, "charsiu: %s was recorded on another file, so "
			"it is not used\n", sib);
	r76_sees = r76_expect || has_mmproj(path);
	if (r76_notable_auto(m, table))
		return;
	switch (table) {
	case CHARSIU_ACLIP_TABLE_NONE:
		/* no published table: this model's own (src/aclipcal.c). It
		 * sets only the int4 steps, never the RK3588 W4 decision or
		 * a validated per-model mix, which r88_weights_auto and the
		 * switch below take from the published table alone. Recorded
		 * here and run by llama_state_new, after the memory budget. */
		snprintf(m->selfcal, sizeof(m->selfcal), "%s", path);
		r76_int8_auto(m, NULL);
		return;
	case CHARSIU_ACLIP_TABLE_BAD:
	case CHARSIU_ACLIP_TABLE_OTHER:
		return;                 /* plain steps */
	}
	env_choose("CHARSIU_NPU_W4_ACLIP", sib);
	{
		const char *mix = r76_int8_auto(m, md5);

		if (charsiu_env_flag("CHARSIU_NPU", 0) &&
		    charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3576 &&
		    !charsiu_r76_asplit_default(md5))
			env_choose("CHARSIU_NPU_ASPLIT", "0");
		if (mix && !r76_int8_ours) {
			charsiu_details_say("charsiu: int4 steps chosen by "
				"calibration (%s), eight bits on %s; "
				"CHARSIU_NPU_INT8_LAYERS=none for all int4, "
				"CHARSIU_NPU_W4_ACLIP=0 for the plain steps\n",
				sib, mix);
			return;
		}
	}
	charsiu_details_say("charsiu: int4 steps chosen by calibration (%s); "
		"CHARSIU_NPU_W4_ACLIP=0 for the plain ones\n", sib);
}

/*
 * THE PER-MODEL DEFAULTS, ONLY WHERE A BOARD VALIDATED THEM. One table, keyed
 * by the md5 of the gguf (which is also the md5 the shipped step table's
 * header names), so a file is matched exactly and never by its name. Every
 * entry here applies only when <model>.gguf.aclip validates for that file.
 *
 * r88_w4, r88_int8: the RK3588 runs int4 weights (W4A8) by default, with this
 * CHARSIU_NPU_INT8_LAYERS mix. r486, TaishanPi 4M, 3 cores, release aclip-1
 * tables, KMAX/group 1024, every ppl fnv64 equal to the desk:
 *   Qwen3-0.6B Q8_0 (ggml-org)  decode 34.7 -> 44.8 tok/s, ppl +7.5%,
 *                               chat 29/30, with the mix
 *   Qwen3-1.7B Q8_0 (unsloth)   decode 14.6 -> 21.3 tok/s, ppl +2.6%,
 *                               chat 30/30, table alone
 * r76_int8: the RK3576 (int4 already) takes this mix by default. r487,
 * TaishanPi 3M, Qwen3-0.6B Q8_0 + table: ppl -7..-14%, chat 30/30 against
 * 26/30, decode -10%. A model that is not in this table: see R76_INT8_KV.
 *
 * r88_asplit: the int8 activation's outlier split (charsiu_act's osplit) on
 * the RK3588. Both Qwen3 entries were validated without it (r486-r488) and
 * r505 measured what it costs them there (-8% and -17% decode); with it off
 * they run exactly the arithmetic their chat checks passed on. Every other
 * model takes the split (SmolLM2-1.7B does not talk without it).
 * r76_asplit: the same on the RK3576's int8 device. The 0.6B's mix was
 * validated without the split, and with it ppl on three calibration texts
 * moved -3.2, -0.5 and +1.1%, so it keeps the output its chat check passed on.
 *
 * A model goes in only after a board ppl hash and a chat check on its own
 * file; plain RTN int4 without a table is 1.68x ppl on 0.6B
 * (docs/rk3588-notes.md#w4a8-accuracy-and-the-step-tables), so a model
 * that is merely "Qwen3 at another size" does not qualify, and neither does
 * the Q4_0 file of the same model.
 * A caller's CHARSIU_NPU_INT8_LAYERS (even empty) always wins.
 */
/*
 * PER-SoC DEFAULTS, the same rule: a knob is on only where a board's chat
 * check passed with it. pv_fma is CHARSIU_ATTN_PV_FMA (attn_pv_fma): RK3588
 * chat 30/30 on 0.6B and 1.7B (r488); RK3576 chat 30/30 on 1.7B (r490) and
 * 29/30 on 0.6B + table + int8 mix (r500, the one MISS a sampled reply
 * still thinking at 128 tokens; FMA=0 30/30), decode at 520 tokens +8%.
 * Any other SoC (and the desk) keeps the exact form.
 */
static const struct {
	enum charsiu_soc soc;
	int pv_fma;
} soc_defaults[] = {
	{ CHARSIU_SOC_RK3576, 1 },
	{ CHARSIU_SOC_RK3588, 1 },
};

static int soc_default_pv_fma(void)
{
	enum charsiu_soc soc = charsiu_soc(NULL, 0);
	size_t i;

	for (i = 0; i < sizeof(soc_defaults) / sizeof(soc_defaults[0]); i++)
		if (soc_defaults[i].soc == soc)
			return soc_defaults[i].pv_fma;
	return 0;
}

#define MIX_Q06 "0-6:ffn_down,14-27:attn"
static const struct {
	const char *md5, *name;
	int r88_w4;
	const char *r88_int8, *r76_int8;
	int r88_asplit;     /* CHARSIU_NPU_ASPLIT's default on the RK3588 */
	int r76_asplit;     /* and on the RK3576, for the r76_int8 mix */
} model_defaults[] = {
	{ "18cb0a3651e57aba6743882c7bfd09b0", "Qwen3-0.6B Q8_0", 1,
	  MIX_Q06, MIX_Q06, 0, 0 },
	{ "92c73a7fca33bef2890a40a45f703f8c", "Qwen3-1.7B Q8_0", 1,
	  NULL, NULL, 0, 1 },
};
#undef MIX_Q06

static int model_defaults_find(const char *md5)
{
	size_t i;

	for (i = 0; md5 && i < sizeof(model_defaults) / sizeof(model_defaults[0]);
	     i++)
		if (!strcmp(md5, model_defaults[i].md5))
			return (int)i;
	return -1;
}

/*
 * K AND V AT EIGHT BITS IN EVERY LAYER ON THE RK3576, FOR THE ARCHITECTURES IT
 * WAS MEASURED ON: llama and gemma3. That is the scope of the measurements and
 * not a property of the architectures. qwen3 is out because it does not hold
 * there: Qwen3-1.7B Q8_0's ppl goes 21.9 26.8 20.3 -> 24.0 26.0 20.6 on the
 * texts below, and Qwen3-0.6B's validated mix beats it on all three. qwen2,
 * phi3 (one matrix for q, k and v), smollm3 and gemma4 were not measured and
 * stay all int4. Another goes in with its own ppl, KL and chat runs.
 *
 * An int4 step covers 1024 inputs, and k and v pay for it out of proportion to
 * their size: with grouped heads they are a few percent of the weights. KL to
 * the gguf's own logits (TaishanPi 3M, 1024 tokens of calibration text) and
 * ppl on three texts that chose nothing (long, heldout3, wiki), all int4 ->
 * k and v at eight bits:
 *
 *   gemma-3-1b Q4_0      0.410 -> 0.371   54.6 51.1 51.8 -> 52.9 48.7 50.0
 *   SmolLM2-1.7B Q4_0    0.464 -> 0.334   23.2 16.3 19.2 -> 17.3 13.5 15.6
 *   Llama-3.2-1B Q8_0    0.347 -> 0.240   22.7 22.2 20.2 -> 22.2 21.0 17.9
 *
 * Decode pays 5% on Llama and 11% on SmolLM2, whose heads are not grouped.
 * No other fixed set held on every model: layers 0-1 and ffn_down make SmolLM2
 * worse (KL 0.496, 0.512), and attn_output with k and v makes gemma's ppl
 * worse than k and v alone. ffn_down in layers 0-1 on top of k and v is worth
 * another 0.10 on Llama, nothing on gemma, and costs SmolLM2 0.03.
 *
 * The int8 device needs the activation's outlier split for this (SmolLM2).
 */
const char *charsiu_r76_int8_default(const char *md5, const char *arch,
				     int *ours)
{
	int i = model_defaults_find(md5);

	*ours = 0;
	if (getenv("CHARSIU_NPU_INT8_LAYERS"))
		return NULL;
	if (i >= 0)
		return model_defaults[i].r76_int8;
	if (!arch || (strcmp(arch, "llama") && strcmp(arch, "gemma3")))
		return NULL;
	*ours = 1;
	return R76_INT8_KV;
}

const char *charsiu_r76_notable(int table, const char *arch)
{
	if (charsiu_env_flag("CHARSIU_ACLIP_SELFCAL", 0))
		return NULL;
	if (table == CHARSIU_ACLIP_TABLE_MATCH && (!arch || strcmp(arch, "qwen2")))
		return NULL;
	return R76_INT8_NOTABLE;
}

int charsiu_r76_asplit_default(const char *md5)
{
	int i = model_defaults_find(md5);

	return i < 0 || getenv("CHARSIU_NPU_ASPLIT") ? 1
						  : model_defaults[i].r76_asplit;
}

/*
 * The rule, without I/O, so tests/r88_w4_pick.c can drive every branch:
 * `table` is a CHARSIU_ACLIP_TABLE_* for <model>.gguf.aclip and `md5` the
 * gguf's md5 when it is MATCH. Reads the environment, sets nothing.
 *
 *   CHARSIU_NPU3588_W4=0         int8 (w8a8), whatever the model
 *   CHARSIU_NPU3588_W4=<not 0>   int4 on any model (the caller's choice;
 *                                no INT8_LAYERS default is added)
 *   unset                        int4 only when the table validates for
 *                                this gguf AND the gguf is an r88_w4 entry of
 *                                model_defaults,
 *                                and nothing the caller set (CHARSIU_NPU_W4V,
 *                                _W4_ACLIP, CHARSIU_W4_FILE, a group or
 *                                K slice other than 1024) says otherwise.
 *                                CHARSIU_NPU_W4V=1 alone keeps its old meaning
 *                                (w4 = -1: nothing decided here).
 */
/*
 * THE FIRST TWO LAYERS STAY EIGHT-BIT for a 4-bit gguf's int4: they carry a
 * large share of the quantisation damage for an eighth of the bytes or less
 * (docs/rk3588-notes.md#self-made-step-tables). Desk, charsiu_ppl_r88sim,
 * wikitext-2 test, 400 tokens, gemma-3-1b-it Q4_0 (whole-row groups for its
 * K 1152 / 6912):
 * CPU 37.25, w8a8 39.35, W4A8 on its own table 50.90, with 0-1 in int8
 * 47.53 (the head in int8 as well: 45.41 for another 151 MB a token, not
 * taken), plain steps 104.24; the shipped form (short last groups, 0-1 in
 * int8) 48.81, the RK3576's int4 default 49.99. SmolLM2-1.7B Q4_0: CPU
 * 10.40, w8a8 10.88, W4A8 table 14.63, with 0-1 14.27, RK3576 int4 14.25.
 */
#define SRC4_INT8 "0-1"

void charsiu_r88_w4_pick(int table, const char *md5, int src4,
			 struct charsiu_r88_w4 *p)
{
	const char *knob = getenv("CHARSIU_NPU3588_W4");
	const char *w4v = getenv("CHARSIU_NPU_W4V");
	const char *grp = getenv("CHARSIU_NPU_W4_GROUP");
	const char *kmax = getenv("CHARSIU_NPU_KMAX");
	const char *wf = getenv("CHARSIU_W4_FILE");
	int mi;

	memset(p, 0, sizeof(*p));
	p->w4 = 0;
	mi = model_defaults_find(md5);
	if (mi >= 0 && model_defaults[mi].r88_w4)
		p->model = model_defaults[mi].name;
	if (knob) {
		if (!charsiu_env_flag("CHARSIU_NPU3588_W4", 0)) {
			snprintf(p->why, sizeof(p->why), "CHARSIU_NPU3588_W4=%s",
				 knob);
			return;
		}
		p->w4 = 1;
		p->forced = 1;
		p->table = table == CHARSIU_ACLIP_TABLE_MATCH;
		snprintf(p->why, sizeof(p->why), "forced by CHARSIU_NPU3588_W4=%s",
			 knob);
		return;
	}
	if (w4v) {
		if (charsiu_env_flag("CHARSIU_NPU_W4V", 0))
			p->w4 = -1;
		else
			snprintf(p->why, sizeof(p->why), "CHARSIU_NPU_W4V=%s",
				 w4v);
		return;
	}
	if (getenv("CHARSIU_NPU_W4_ACLIP") || (wf && *wf)) {
		snprintf(p->why, sizeof(p->why), "%s is set, and the default "
			 "takes only the table beside the model",
			 getenv("CHARSIU_NPU_W4_ACLIP") ? "CHARSIU_NPU_W4_ACLIP"
							: "CHARSIU_W4_FILE");
		return;
	}
	if ((grp && strcmp(grp, "1024")) || (kmax && strcmp(kmax, "1024"))) {
		snprintf(p->why, sizeof(p->why), "the step tables are for "
			 "group and K slice 1024, not %s",
			 grp && strcmp(grp, "1024") ? grp : kmax);
		return;
	}
	switch (table) {
	case CHARSIU_ACLIP_TABLE_NONE:
		/*
		 * A 4-BIT GGUF RUNS 4-BIT ON THE NPU, ON ITS OWN STEP TABLE.
		 * In int8 its weights are twice the bytes the CPU reads from
		 * the q4_0 itself, and a decode token is a read of every
		 * weight: r524, TaishanPi 4M, gemma-3-1b Q4_0 decoded at
		 * 1.00x its CPU rate and SmolLM2-1.7B Q4_0 at 1.10x. Whoever
		 * made the file chose 4-bit weights already (in blocks of 32;
		 * these are groups of 1024, so the steps matter): they come
		 * from the model's own calibration, made once and cached
		 * (src/aclipcal.c, the RK3576's int4 recipe), and
		 * never plain round-to-nearest (which loops in a chat): with
		 * CHARSIU_ACLIP_SELFCAL=0, or when the calibration does not
		 * finish, the run stays int8.
		 */
		if (src4 && charsiu_env_flag("CHARSIU_ACLIP_SELFCAL", 1)) {
			p->w4 = 1;
			p->selfcal = 1;
			if (!getenv("CHARSIU_NPU_INT8_LAYERS"))
				p->int8_layers = SRC4_INT8;
			snprintf(p->why, sizeof(p->why), "the gguf is 4-bit "
				 "(q4_0/q4_1), steps from this model's own "
				 "calibration, eight bits on layers " SRC4_INT8);
			return;
		}
		snprintf(p->why, sizeof(p->why), "no step table (.aclip) "
			 "beside the model%s", src4 ? " and "
			 "CHARSIU_ACLIP_SELFCAL=0" : "");
		return;
	case CHARSIU_ACLIP_TABLE_BAD:
		snprintf(p->why, sizeof(p->why), "the .aclip beside the model "
			 "is not a charsiu step table");
		return;
	case CHARSIU_ACLIP_TABLE_OTHER:
		snprintf(p->why, sizeof(p->why), "the .aclip beside the model "
			 "was recorded on another file");
		return;
	}
	if (!p->model && src4) {
		/* a 4-bit gguf with a table made for it: the same reasoning
		 * as above, on the published steps */
		p->w4 = 1;
		p->table = 1;
		if (!getenv("CHARSIU_NPU_INT8_LAYERS"))
			p->int8_layers = SRC4_INT8;
		snprintf(p->why, sizeof(p->why), "the gguf is 4-bit "
			 "(q4_0/q4_1) and its step table validates, eight "
			 "bits on layers " SRC4_INT8);
		return;
	}
	if (!p->model) {
		snprintf(p->why, sizeof(p->why), "int4 is validated only on "
			 "Qwen3-0.6B and Qwen3-1.7B Q8_0");
		return;
	}
	p->w4 = 1;
	p->table = 1;
	if (!getenv("CHARSIU_NPU_INT8_LAYERS"))
		p->int8_layers = model_defaults[mi].r88_int8;
	snprintf(p->why, sizeof(p->why), "the step table validates for %s",
		 p->model);
}

/*
 * Are the gguf's layer projections 4-bit already? q4_0 or q4_1 on more than
 * half of the 2-D blk.* weights (a Q4_0 file keeps a few q4_1/q6_K/q8_0
 * tensors; the embedding and head are not blk.*).
 */
static int gguf_src4(const struct gguf *g)
{
	uint64_t q4 = 0, all = 0;

	for (uint64_t i = 0; i < g->n_tensors; i++) {
		const struct gguf_tensor *t = &g->t[i];

		if (strncmp(t->name, "blk.", 4) || t->n_dims < 2 || t->ne[1] < 2)
			continue;
		all++;
		if (t->type == GGML_Q4_0 || t->type == GGML_Q4_1 ||
		    (t->type >= GGML_Q2_K && t->type <= GGML_Q4_K))
			q4++;
	}
	return all && q4 * 2 > all;
}

/*
 * Does a layer projection have a K wider than the 1024 group that the group
 * does not divide (gemma-3-1b: 1152 and 6912)? The RK3588 int4 arm takes a
 * group only as wide as its K slice, so such a tensor needs the short last
 * group (CHARSIU_NPU_W4_GROUP_TAIL) or it stays on the CPU.
 */
static int gguf_ragged_k(const struct gguf *g)
{
	for (uint64_t i = 0; i < g->n_tensors; i++) {
		const struct gguf_tensor *t = &g->t[i];

		if (strncmp(t->name, "blk.", 4) || t->n_dims < 2 || t->ne[1] < 2)
			continue;
		if (t->ne[0] > 1024 && t->ne[0] % 1024)
			return 1;
	}
	return 0;
}

/* r88_weights_auto chose int4 for a 4-bit gguf on its own calibration */
static int r88_w4_selfcal;

/*
 * Apply charsiu_r88_w4_pick on an RK3588 with the NPU on: set what the int4
 * path needs and say in one line which weights run and why. Once a process.
 */
static void r88_weights_auto(const struct gguf *g, const char *path)
{
	static int done;
	struct charsiu_r88_w4 p;
	char sib[1100], md5[33];
	int table;

	if (done++ || !charsiu_env_flag("CHARSIU_NPU", 0) ||
	    !charsiu_env_flag("CHARSIU_NPU_QUANT", 0) ||
	    charsiu_soc(NULL, 0) != CHARSIU_SOC_RK3588)
		return;
	table = aclip_table_state(path, sib, md5);
	charsiu_r88_w4_pick(table, table == CHARSIU_ACLIP_TABLE_MATCH ? md5 : NULL,
			    gguf_src4(g), &p);
	/*
	 * The validated configuration of a model_defaults entry keeps the
	 * arithmetic it was validated with: the outlier split as the entry
	 * says, unless the caller named CHARSIU_NPU_ASPLIT.
	 */
	if (table == CHARSIU_ACLIP_TABLE_MATCH && !getenv("CHARSIU_NPU_ASPLIT")) {
		int mi = model_defaults_find(md5);

		if (mi >= 0 && !model_defaults[mi].r88_asplit) {
			env_choose("CHARSIU_NPU_ASPLIT", "0");
			fprintf(stderr, "charsiu: rk3588 int8 activation outlier split "
				"off for %s (validated without it); "
				"CHARSIU_NPU_ASPLIT=1 turns it on\n",
				model_defaults[mi].name);
		}
	}
	/* a published table was made with whole-row groups for a ragged K,
	 * which the int4 arm refuses: such a file stays int8 */
	if (p.w4 > 0 && p.table && !p.model && !p.forced && gguf_ragged_k(g)) {
		p.w4 = 0;
		p.int8_layers = NULL;
		snprintf(p.why, sizeof(p.why), "the step table beside this 4-bit "
			 "gguf has whole-row groups its K needs short ones for");
	}
	if (p.w4 < 0)
		return;
	if (!p.w4) {
		if (getenv("CHARSIU_NPU3588_W4"))
			charsiu_details_say("charsiu: rk3588 int8 weights (w8a8): "
				"%s\n", p.why);
		else
			charsiu_details_say("charsiu: rk3588 int8 weights (w8a8): "
				"%s; CHARSIU_NPU3588_W4=1 for int4\n", p.why);
		return;
	}
	if (!getenv("CHARSIU_NPU3588_W4"))
		env_choose("CHARSIU_NPU3588_W4", "1");
	env_choose("CHARSIU_NPU_W4V", "1");
	setenv("CHARSIU_NPU_W4_GROUP", "1024", 0);
	setenv("CHARSIU_NPU_KMAX", "1024", 0);
	if (p.table && !getenv("CHARSIU_NPU_W4_ACLIP") &&
	    !(getenv("CHARSIU_W4_FILE") && *getenv("CHARSIU_W4_FILE")))
		env_choose("CHARSIU_NPU_W4_ACLIP", sib);
	if (p.int8_layers)
		env_choose("CHARSIU_NPU_INT8_LAYERS", p.int8_layers);
	if (p.selfcal) {
		r88_w4_selfcal = 1;
		if (gguf_ragged_k(g) && !getenv("CHARSIU_NPU_W4_GROUP_TAIL"))
			env_choose("CHARSIU_NPU_W4_GROUP_TAIL", "1");
		charsiu_details_say("charsiu: rk3588 int4 weights (W4A8): %s; "
			"CHARSIU_NPU3588_W4=0 for int8\n", p.why);
		return;
	}
	if (!p.forced && !p.model)
		charsiu_details_say("charsiu: rk3588 int4 weights (W4A8): %s; "
			"CHARSIU_NPU3588_W4=0 for int8\n", p.why);
	else if (!p.forced)
		charsiu_details_say("charsiu: rk3588 int4 weights (W4A8) with the "
			"step table; CHARSIU_NPU3588_W4=0 for int8\n");
	else
		charsiu_details_say("charsiu: rk3588 int4 weights (W4A8), %s, %s\n",
			p.why, p.table ? "with the step table"
				       : "without a step table for this file");
}

int llama_load(struct llama_model *m, const char *path)
{
	char arch[64] = "llama";
	char key[128];
	uint32_t v;
	float f;

	memset(m, 0, sizeof(*m));
	if (gguf_open(&m->gguf, path) < 0)
		return -1;
	cpukern_file(m->gguf.map, m->gguf.map_size);

	/*
	 * AWQ NEEDS A FILE AND NOTHING POINTED AT ONE.
	 *
	 * The factor is built from mean |x_k| recorded by a calibration pass
	 * and read back through CHARSIU_AWQ_STATS. With that unset, npuquant
	 * does not decline -- it falls back to the column means of the
	 * WEIGHTS, which is the variant this project measured and rejected,
	 * and it does so silently. So a model that carries its own calibration
	 * beside it should not need the caller to say so.
	 *
	 * <model>.gguf.awq, next to the gguf. The environment still wins: this
	 * only fills in when nobody has chosen.
	 */
	if (!getenv("CHARSIU_AWQ_STATS")) {
		char sib[1024];
		int len = snprintf(sib, sizeof(sib), "%s.awq", path);

		if (len > 0 && (size_t)len < sizeof(sib)) {
			FILE *f = fopen(sib, "rb");

			if (f) {
				fclose(f);
				setenv("CHARSIU_AWQ_STATS", sib, 1);
				fprintf(stderr, "charsiu: AWQ statistics found "
					"beside the model, %s\n", sib);
			}
		}
	}

	/* what an earlier load left in the environment is this one's caller's */
	memset(env_ours, 0, sizeof(env_ours));
	r76_int8_ours = 0;
	r88_weights_auto(&m->gguf, path);
	aclip_auto(m, path);

	gguf_get_str(&m->gguf, "general.architecture", arch, sizeof(arch));
	/*
	 * qwen2 RUNS ON THE LLAMA GRAPH. Read out of the files rather than
	 * assumed: Qwen2.5-1.5B-Instruct declares the same nine weights a
	 * layer under the same names, ties its output head to the embedding
	 * the way Llama 3.2 1B does, and carries no softcapping or sliding
	 * window key at all. The whole difference is a bias on Q, K and V.
	 *
	 * THE ARCH NAME IS ALSO THE KEY PREFIX, so it has to stay whatever
	 * the file said: qwen2.embedding_length, not llama.embedding_length.
	 *
	 * qwen3 IS THE SAME GRAPH AGAIN, with the biases gone and a norm on
	 * Q and K instead. It is also the first one here whose head is not
	 * n_embd / n_head: 16 heads of 128 against an embedding of 1024.
	 *
	 * gemma2 is refused, and not over tensor names -- it declares
	 * attn_logit_softcapping 50.0, final_logit_softcapping 30.0 and a 4096
	 * sliding window, none of which this graph does.
	 */
	if (strcmp(arch, "llama") && strcmp(arch, "qwen2") &&
	    strcmp(arch, "qwen3") && strcmp(arch, "gemma3") &&
	    strcmp(arch, "gemma4") &&
	    strcmp(arch, "phi3") && strcmp(arch, "smollm3")) {
		/* no list here: a third copy of it is one more to drift
		 * (tests/arch_list.sh holds the two that exist together) */
		fprintf(stderr, "llama: architecture %s is not supported; "
			"charsiu pull lists models that run\n", arch);
		goto fail;
	}

#define GETU(suffix, dst, dflt) do {                                    \
		snprintf(key, sizeof(key), "%s." suffix, arch);          \
		if (gguf_get_u32(&m->gguf, key, &v))                     \
			v = (dflt);                                      \
		(dst) = v;                                               \
	} while (0)
#define GETF(suffix, dst, dflt) do {                                    \
		snprintf(key, sizeof(key), "%s." suffix, arch);          \
		if (gguf_get_f32(&m->gguf, key, &f))                     \
			f = (dflt);                                      \
		(dst) = f;                                               \
	} while (0)

	GETU("embedding_length", m->n_embd, 0);
	GETU("block_count", m->n_layer, 0);
	GETU("attention.head_count", m->n_head, 0);
	GETU("attention.head_count_kv", m->n_head_kv, m->n_head);
	GETU("feed_forward_length", m->n_ff, 0);
	snprintf(key, sizeof(key), "%s.feed_forward_length", arch);
	{
		const struct gguf_kv *ff = gguf_find(&m->gguf, key);

		if (ff && ff->type == GGUF_V_ARRAY &&
		    (ff->arr_type == GGUF_V_U32 || ff->arr_type == GGUF_V_I32) &&
		    ff->arr_len >= m->n_layer) {
			uint32_t i32, mx = 0;

			m->ff_arr = ff;
			/*
			 * THE LARGEST, not the first. Every buffer
			 * below is sized from m->n_ff and the widest
			 * layer is the one that has to fit; taking
			 * arr[0] gives 6144 where a later layer wants
			 * 12288, and the overrun is silent.
			 */
			for (uint32_t q = 0; q < m->n_layer; q++) {
				memcpy(&i32, (const uint8_t *)ff->arr
					     + (size_t)q * 4, 4);
				if (i32 > mx)
					mx = i32;
			}
			if (mx)
				m->n_ff = mx;
		}
	}
	GETU("context_length", m->n_ctx_train, 2048);
	GETU("rope.dimension_count", m->head_dim, m->n_head ? m->n_embd / m->n_head : 0);
	GETF("attention.layer_norm_rms_epsilon", m->rms_eps, 1e-5f);
	GETF("rope.freq_base", m->rope_base, 10000.0f);
#undef GETU
#undef GETF

	if (!m->n_embd || !m->n_layer || !m->n_head || !m->n_ff) {
		fprintf(stderr, "llama: the file is missing a shape key\n");
		goto fail;
	}
	if (!m->n_head_kv || m->n_head % m->n_head_kv) {
		fprintf(stderr, "llama: %u heads do not share %u kv heads\n",
			m->n_head, m->n_head_kv);
		goto fail;
	}
	if (m->head_dim & 1) {
		fprintf(stderr, "llama: an odd head dimension has no rope pairing\n");
		goto fail;
	}
	/*
	 * READ attention.key_length RATHER THAN TRUSTING rope.dimension_count
	 * TO BE THE HEAD. They agree on every architecture here -- qwen3 rotates
	 * the whole head -- but they are different questions, and a model that
	 * rotates part of a head would size the KV cache wrong if this used the
	 * rope width for it.
	 */
	{
		uint32_t kl;

		snprintf(key, sizeof(key), "%s.attention.key_length", arch);
		if (!gguf_get_u32(&m->gguf, key, &kl) && kl && !(kl & 1))
			m->head_dim = kl;
	}
	m->n_embd_attn = m->n_head * m->head_dim;
	m->head_dim_swa = m->head_dim;
	m->attn_scale = 1.0f / sqrtf((float)m->head_dim);
	m->n_layer_kv = m->n_layer;
	/*
	 * BY ARCHITECTURE, and there is no key in the file that says it --
	 * llama.cpp carries the same thing as a switch over the architecture
	 * enum. llama and smollm3 are the permuted, interleaved ones; qwen2,
	 * qwen3 and phi3 are not.
	 */
	/*
	 * EVERY BUFFER TAKES THE WIDER HEAD. gemma4's window layers are 256
	 * where its full ones are 512, and q, the KV cache and xb are one
	 * allocation each for all of them.
	 */
	if (m->head_dim_swa > m->head_dim)
		m->head_dim = m->head_dim_swa;
	m->n_embd_attn = m->n_head * m->head_dim;

	m->rope_neox = !strcmp(arch, "qwen2") || !strcmp(arch, "qwen3") ||
		       !strcmp(arch, "gemma3") || !strcmp(arch, "gemma4") ||
		       !strcmp(arch, "phi3");
	/*
	 * The control. The two pairings are the whole difference between
	 * "Paris. It is the largest city in France" and "a country in the
	 * world. The capital of the world", and a round that wants to see that
	 * for itself should not have to rebuild.
	 */
	{
		const char *e = getenv("CHARSIU_ROPE_NEOX");

		if (e)
			m->rope_neox = atoi(e);
	}

	/*
	 * ---- what gemma3 adds, all of it optional and absent elsewhere ----
	 *
	 * Read out of the file rather than switched on the architecture name
	 * wherever the file says it: a gemma3 with no sliding_window key is a
	 * full attention model and this makes it one.
	 */
	m->embd_scale = 1.0f;
	/*
	 * 10000, NOT rope_base, WHEN THE FILE DOES NOT SAY. gemma-3-1b-it
	 * carries sliding_window but no rope.freq_base_swa, and llama.cpp's
	 * gemma3 path -- unlike its gemma2, olmo2 and cohere2 paths -- does
	 * NOT seed the field from the model's own base first, so it keeps the
	 * struct default of 10000. That is the documented Gemma 3 design: the
	 * local layers rotate at 10k and the global ones at 1M. Defaulting to
	 * rope_base instead is invisible over a short prompt, where theta is
	 * small either way, and diverges as the context grows.
	 */
	m->rope_base_swa = 10000.0f;
#define GETU(suffix, dst, dflt) do {                                    \
		snprintf(key, sizeof(key), "%s." suffix, arch);          \
		if (gguf_get_u32(&m->gguf, key, &v))                     \
			v = (dflt);                                      \
		(dst) = v;                                               \
	} while (0)
#define GETF(suffix, dst, dflt) do {                                    \
		snprintf(key, sizeof(key), "%s." suffix, arch);          \
		if (gguf_get_f32(&m->gguf, key, &f))                     \
			f = (dflt);                                      \
		(dst) = f;                                               \
	} while (0)
	GETU("attention.sliding_window", m->n_swa, 0);
	/*
	 * THE PATTERN COUNTS FROM THE WINDOW LAYERS. llama.cpp's
	 * set_swa_pattern is `il % n < n - 1`, so with the gemma default of 6
	 * layers 0..4 slide and layer 5 sees everything -- five windows and a
	 * full one, not one window in six.
	 */
	GETU("attention.sliding_window_pattern", m->swa_pattern, 6);
	/*
	 * gemma4 WRITES THE SAME KEY AS AN ARRAY, one flag a layer, where
	 * gemma3 writes a scalar period. llama.cpp reads it with
	 * get_key_or_arr into is_swa_impl[] for exactly that reason.
	 *
	 * A scalar period cannot express what gemma4 does -- its pattern is
	 * not periodic -- so read the array where there is one and fall back
	 * to the period where there is not. The per layer flag is what the
	 * forward pass actually asks, so both forms end up in the same place.
	 */
	{
		const struct gguf_kv *sw;

		snprintf(key, sizeof(key), "%s.attention.sliding_window_pattern",
			 arch);
		sw = gguf_find(&m->gguf, key);
		if (sw && sw->type == GGUF_V_ARRAY && sw->arr_len >= m->n_layer)
			m->swa_arr = sw;
	}
	GETF("rope.freq_base_swa", m->rope_base_swa, 10000.0f);
	GETF("final_logit_softcapping", m->final_softcap, 0.0f);
#undef GETU
#undef GETF
	if (!m->n_swa)
		m->swa_pattern = 0;
	/*
	 * The controls, and they are real ones. CHARSIU_SWA=0 makes every
	 * layer a full one; a large CHARSIU_SWA_PATTERN makes every layer a
	 * window one, because the rule is `l % P < P - 1` and no layer index
	 * reaches P - 1. The second is what tells a long-context result apart
	 * from luck: with all 26 layers windowed to 512 there is no path for a
	 * fact 950 tokens back, so a run that still answers was never using
	 * the window in the first place.
	 */
	{
		const char *e = getenv("CHARSIU_SWA");

		if (e) {
			m->n_swa = (uint32_t)atoi(e);
			if (!m->n_swa)
				m->swa_pattern = 0;
			else if (!m->swa_pattern)
				m->swa_pattern = 6;
		}
		e = getenv("CHARSIU_SWA_PATTERN");
		if (e && m->n_swa)
			m->swa_pattern = (uint32_t)atoi(e);
	}
	if (!strcmp(arch, "gemma4")) {
		uint32_t v2;

		/*
		 * gemma4 SETS THE ATTENTION SCALE TO ONE. Its python is
		 * `self.scaling = 1.0`; the factor that would be 1/sqrt(head)
		 * is folded into the QK norms instead. Leaving 1/sqrt(head)
		 * here does not crash and does not read as wrong -- it
		 * flattens every softmax in the model by a constant.
		 */
		m->attn_scale = 1.0f;
		/*
		 * THE KEY IS embedding_length_per_layer_INPUT. llama.cpp's
		 * LLM_KV_EMBEDDING_LENGTH_PER_LAYER renders to that string, and
		 * the shorter name it reads like is in no file.
		 */
		snprintf(key, sizeof(key),
			 "%s.embedding_length_per_layer_input", arch);
		if (gguf_get_u32(&m->gguf, key, &v2))
			v2 = 0;
		m->n_embd_pl = v2;
		/*
		 * A WINDOW LAYER MAY HAVE A SHORTER HEAD. gemma4 declares
		 * attention.key_length_swa on its own, and the KV cache has to
		 * be sized for whichever of the two is larger.
		 */
		snprintf(key, sizeof(key), "%s.attention.key_length_swa", arch);
		if (gguf_get_u32(&m->gguf, key, &v2) || !v2 || (v2 & 1))
			v2 = m->head_dim;
		/* the cache and q, k, v are sized by head_dim alone */
		if (v2 > m->head_dim) {
			fprintf(stderr, "llama: a window head of %u is wider "
				"than the full one, %u\n", v2, m->head_dim);
			goto fail;
		}
		m->head_dim_swa = v2;
		/*
		 * THE LAYERS PAST THIS SHARE AN EARLIER LAYER'S KV, and have
		 * no wk or wv of their own. The key counts the SHARED ones, so
		 * the first that shares is n_layer minus it.
		 */
		snprintf(key, sizeof(key), "%s.attention.shared_kv_layers", arch);
		if (gguf_get_u32(&m->gguf, key, &v2))
			v2 = 0;
		m->n_layer_kv = v2 < m->n_layer ? m->n_layer - v2 : m->n_layer;
		m->v_norm = 1;
	}
	if (!strcmp(arch, "gemma3") || !strcmp(arch, "gemma4")) {
		/*
		 * sqrt(n_embd) ON THE EMBEDDING, and it is not a detail: at
		 * n_embd 1152 it is a factor of 34, so leaving it out feeds
		 * the first norm a vector 34 times too small.
		 *
		 * The norm GAINS need no such treatment. Gemma stores them as
		 * (w - 1) and the convert step adds the 1 back -- see
		 * conversion/gemma.py -- so what is in the gguf is already the
		 * gain this code multiplies by.
		 */
		m->embd_scale = sqrtf((float)m->n_embd);
		m->ffn_gelu = 1;
	}

	/*
	 * SAY WHICH MODEL, because the output is the only clue otherwise. A
	 * board decoding nonsense looked like a broken runtime until it turned
	 * out to be a particular file; the name and the architecture would have
	 * said so on the first line. The basename only: the full path is in the
	 * config and this is a status line, not a report.
	 */
	fprintf(stderr, "charsiu: %s (%s, %u layers)\n", path_name(path), arch,
		m->n_layer);

	m->tk = tokenizer_from_gguf(&m->gguf);
	if (!m->tk)
		goto fail;
	m->n_vocab = tokenizer_n_vocab(m->tk);

	m->tok_embd = need(&m->gguf, "token_embd.weight");
	m->out_norm = need(&m->gguf, "output_norm.weight");
	if (!m->tok_embd || !m->out_norm)
		goto fail;

	/* Llama 3.2 1B ties the output head to the embedding; larger ones do not */
	m->output = gguf_tensor(&m->gguf, "output.weight");
	if (!m->output || !m->output->nbytes)
		m->output = m->tok_embd;
	if (!shaped(m->tok_embd, m->n_embd, m->n_vocab) ||
	    !shaped(m->output, m->n_embd, m->n_vocab) ||
	    !shaped(m->out_norm, m->n_embd, 1))
		goto fail;

	m->rope_freqs = gguf_tensor(&m->gguf, "rope_freqs.weight");
	/*
	 * phi3 CALLS THEM SOMETHING ELSE, and has two sets: short factors for
	 * a context within its original 4096 and long ones beyond. rope_table
	 * already divides theta by factor[i] over hd/2, which is exactly the
	 * 48 floats phi3 stores, so the short set plugs straight in.
	 *
	 * Only the short set. A context past the original length wants the
	 * long one and would be wrong here; charsiu's default is 2048 and this
	 * refuses to pretend otherwise.
	 */
	if (!m->rope_freqs)
		m->rope_freqs = gguf_tensor(&m->gguf, "rope_factors_short.weight");
	if (m->rope_freqs && !m->rope_freqs->nbytes)
		m->rope_freqs = NULL;
	/* one factor a rotated pair */
	if (!shaped(m->rope_freqs, m->head_dim / 2, 1))
		goto fail;

	/*
	 * gemma4's per layer embedding tables. Absent everywhere else, and
	 * absent on a gemma4 that declares no per layer width.
	 */
	if (m->n_embd_pl) {
		m->pl_tok_embd = need(&m->gguf, "per_layer_token_embd.weight");
		m->pl_model_proj = need(&m->gguf, "per_layer_model_proj.weight");
		m->pl_proj_norm = need(&m->gguf, "per_layer_proj_norm.weight");
		if (!m->pl_tok_embd || !m->pl_model_proj || !m->pl_proj_norm)
			goto fail;
		if (!shaped(m->pl_tok_embd, (uint64_t)m->n_embd_pl * m->n_layer,
			    m->n_vocab) ||
		    !shaped(m->pl_model_proj, m->n_embd,
			    (uint64_t)m->n_embd_pl * m->n_layer) ||
		    !shaped(m->pl_proj_norm, m->n_embd_pl, 1))
			goto fail;
	}

	m->layers = calloc(m->n_layer, sizeof(*m->layers));
	if (!m->layers)
		goto fail;
	int last_kv[2] = { -1, -1 };   /* [0] full attention, [1] window */

	for (uint32_t l = 0; l < m->n_layer; l++) {
		struct llama_layer *L = &m->layers[l];

		/*
		 * RESOLVE THE WINDOW FLAG ONCE, HERE. The forward pass asks
		 * it every layer of every token and there are two ways a file
		 * can say it; deciding in the loop would put the two forms in
		 * the hot path and in two places.
		 */
		if (m->swa_arr) {
			const uint8_t *a = m->swa_arr->arr;
			unsigned w = m->swa_arr->arr_type == GGUF_V_U32 ||
				     m->swa_arr->arr_type == GGUF_V_I32 ? 4 :
				     m->swa_arr->arr_type == GGUF_V_U16 ||
				     m->swa_arr->arr_type == GGUF_V_I16 ? 2 : 1;
			uint32_t v32 = 0;

			memcpy(&v32, a + (size_t)l * w, w);
			L->swa = m->n_swa && v32 != 0;
		} else {
			L->swa = m->swa_pattern &&
				 (l % m->swa_pattern) < m->swa_pattern - 1;
		}
		/*
		 * WHOSE KV THIS LAYER READS. gemma4's last few layers carry
		 * no wk or wv and attend against the last layer that had them.
		 * -1 is "its own", which is every layer of everything else.
		 */
		L->kv_from = -1;
		/*
		 * THE LAYER'S OWN SHAPES, resolved here so the forward pass
		 * reads a field instead of a rule. Everything before gemma4
		 * takes the model's, which is what the fallback is.
		 */
		L->n_ff = m->n_ff;
		if (m->ff_arr) {
			uint32_t v32 = 0;

			memcpy(&v32, (const uint8_t *)m->ff_arr->arr
				     + (size_t)l * 4, 4);
			if (v32)
				L->n_ff = v32;
		}
		L->head_dim = L->swa ? m->head_dim_swa : m->head_dim;

#define T(field, suffix) do {                                            \
		snprintf(key, sizeof(key), "blk.%u." suffix ".weight", l); \
		L->field = need(&m->gguf, key);                          \
		if (!L->field)                                           \
			goto fail;                                       \
	} while (0)
		T(attn_norm, "attn_norm");
		if (!strcmp(arch, "phi3")) {
			const struct gguf_tensor *qkv, *fu;
			uint64_t hq = (uint64_t)m->n_head * m->head_dim;
			uint64_t hk = (uint64_t)m->n_head_kv * m->head_dim;

			snprintf(key, sizeof(key), "blk.%u.attn_qkv.weight", l);
			qkv = need(&m->gguf, key);
			snprintf(key, sizeof(key), "blk.%u.ffn_up.weight", l);
			fu = need(&m->gguf, key);
			if (!qkv || !fu)
				goto fail;
			/* q, then k, then v; gate, then up */
			if (subtensor(&L->split[0], qkv, 0, hq, "q") ||
			    subtensor(&L->split[1], qkv, hq, hk, "k") ||
			    subtensor(&L->split[2], qkv, hq + hk, hk, "v") ||
			    subtensor(&L->split[3], fu, 0, m->n_ff, "gate") ||
			    subtensor(&L->split[4], fu, m->n_ff, m->n_ff, "up")) {
				fprintf(stderr, "llama: %s will not split into "
					"q k v and gate up\n", qkv->name);
				goto fail;
			}
			L->wq = &L->split[0];
			L->wk = &L->split[1];
			L->wv = &L->split[2];
			L->gate = &L->split[3];
			L->up = &L->split[4];
		} else if (!strcmp(arch, "gemma4")) {
			/*
			 * ONLY wq IS ALWAYS THERE.
			 *
			 * gemma4's last layers share an earlier layer's KV and
			 * carry no attn_k at all; and attn_v is optional in
			 * EVERY layer, where its absence means V is K -- which
			 * llama.cpp spells `Vcur = Kcur` rather than as a
			 * separate projection.
			 */
			T(wq, "attn_q");
			snprintf(key, sizeof(key), "blk.%u.attn_k.weight", l);
			L->wk = gguf_tensor(&m->gguf, key);
			if (L->wk && !L->wk->nbytes)
				L->wk = NULL;
			snprintf(key, sizeof(key), "blk.%u.attn_v.weight", l);
			L->wv = gguf_tensor(&m->gguf, key);
			if (L->wv && !L->wv->nbytes)
				L->wv = NULL;
			/*
			 * THE LAST LAYER OF THE SAME KIND, not simply the
			 * last one.
			 *
			 * gemma4 keeps two caches, one for its window layers
			 * and one for its full ones -- llama.cpp builds it with
			 * build_attn_inp_kv_iswa -- and they are not even the
			 * same shape here: a window layer's head is 256 and a
			 * full one's is 512. E2B's first shared layer is 15,
			 * which is a WINDOW layer, and the last layer with a
			 * KV of its own is 14, which is a FULL one. Pointing
			 * the first at the second has it read 256 floats out
			 * of a slot written as 512, which is not a crash and
			 * not obviously wrong in the residual stream: the
			 * norms stayed between 0.75 and 2 the whole way down.
			 */
			if (L->wk) {
				last_kv[L->swa ? 1 : 0] = (int)l;
			} else if (last_kv[L->swa ? 1 : 0] < 0) {
				fprintf(stderr, "llama: layer %u shares a %s KV "
					"and no earlier layer has one\n", l,
					L->swa ? "window" : "full");
				goto fail;
			} else {
				L->kv_from = last_kv[L->swa ? 1 : 0];
			}
		} else {
			T(wq, "attn_q");
			T(wk, "attn_k");
			T(wv, "attn_v");
		}
		T(wo, "attn_output");
		/* optional: llama has none, qwen2 has all three */
#define B(field, suffix) do {                                            \
		snprintf(key, sizeof(key), "blk.%u." suffix ".bias", l); \
		L->field = gguf_tensor(&m->gguf, key);                   \
		if (L->field && !L->field->nbytes)                       \
			L->field = NULL;                                 \
	} while (0)
		B(bq, "attn_q");
		B(bk, "attn_k");
		B(bv, "attn_v");
#undef B
		/*
		 * optional WEIGHTS, not biases: qwen3 has both of these and
		 * nothing older has either.
		 */
#define OW(field, suffix) do {                                             \
		snprintf(key, sizeof(key), "blk.%u." suffix ".weight", l); \
		L->field = gguf_tensor(&m->gguf, key);                     \
		if (L->field && !L->field->nbytes)                         \
			L->field = NULL;                                   \
	} while (0)
		OW(q_norm, "attn_q_norm");
		OW(k_norm, "attn_k_norm");
		OW(attn_post_norm, "post_attention_norm");
		OW(ffn_post_norm, "post_ffw_norm");
		/*
		 * gemma4 only, and the names are SHORTER than the model wide
		 * ones they belong to: per_layer_token_embd and
		 * per_layer_model_proj sit at the top level, but a layer's
		 * three are blk.N.inp_gate, blk.N.proj and blk.N.post_norm.
		 * Guessing per_layer_* here found nothing, three times, and a
		 * tensor that is not found is simply not used -- the whole
		 * per-layer path was skipped and the model answered in a
		 * different language every token.
		 */
		OW(pl_inp_gate, "inp_gate");
		OW(pl_proj, "proj");
		OW(pl_post_norm, "post_norm");
		OW(out_scale, "layer_output_scale");
		OW(rope_freqs, "rope_freqs");
#undef OW
		/*
		 * EXCEPT WHERE THERE IS NO K. gemma4's shared KV layers carry
		 * neither attn_k nor attn_k_norm, and layer 15 of E2B is the
		 * first of them, so the symmetry this checks is the wrong
		 * symmetry there: it is q_norm against a K THAT EXISTS.
		 */
		if (L->wk && !L->q_norm != !L->k_norm) {
			fprintf(stderr, "llama: layer %u norms one of q and k "
				"and not the other\n", l);
			goto fail;
		}
		/*
		 * REFUSE A MIXTURE OF EXPERTS RATHER THAN COMPUTE HALF OF IT.
		 *
		 * A gemma4 MoE layer runs a dense MLP and an expert branch in
		 * PARALLEL and adds them. The dense half is the nine weights
		 * this graph already knows, so loading it and ignoring
		 * ffn_gate_inp would produce a model that runs, answers, and
		 * is quietly missing half of every expert layer. gemma-4-26B
		 * -A4B is the one that has them; E2B and E4B are dense.
		 */
		snprintf(key, sizeof(key), "blk.%u.ffn_gate_inp.weight", l);
		if (gguf_tensor(&m->gguf, key)) {
			fprintf(stderr, "llama: layer %u is a mixture of "
				"experts, which this graph does not build\n", l);
			goto fail;
		}
		T(ffn_norm, "ffn_norm");
		if (strcmp(arch, "phi3")) {
			T(gate, "ffn_gate");
			T(up, "ffn_up");
		}
		T(down, "ffn_down");
#undef T
		if (!layer_shaped(m, L))
			goto fail;
	}

	return 0;

fail:
	llama_free(m);
	return -1;
}

void llama_free(struct llama_model *m)
{
	if (!m)
		return;
	free(m->layers);
	tokenizer_free(m->tk);
	cpukern_forget(m->gguf.map, m->gguf.map_size);
	gguf_close(&m->gguf);
	memset(m, 0, sizeof(*m));
}

/* ---- state --------------------------------------------------------------- */

/*
 * The widest vector any matvec in this model takes as its INPUT: n_embd for
 * the projections, n_ff for ffn_down, and n_head * head_dim for attn_output,
 * which is the one that is not always n_embd.
 */
static uint32_t state_widest(const struct llama_model *m)
{
	uint32_t w = m->n_embd;

	if (m->n_ff > w)
		w = m->n_ff;
	if (m->n_embd_attn > w)
		w = m->n_embd_attn;
	return w;
}

/*
 * A WIDER K SLICE IS FREE ON SOME MODELS AND BUYS QUALITY ON OTHERS, and
 * which one a model is can be read off two integers.
 *
 * The read back is m * n * ks and ks is ceil(K / KMAX), so a wider slice is
 * directly less work -- the board measured KMAX 4096 taking Phi-3.5's read from
 * 11776 ms to 3484. But npudev's own note closes the free version of it: ONE
 * DISPATCH CANNOT COVER K WIDER THAN ONE QUANTISATION GROUP, so KMAX and
 * CHARSIU_NPU_W4_GROUP move together, and moving them changes how the weights
 * were quantised.
 *
 * EXCEPT WHERE THEY WERE NEVER GROUPED. npuquant falls back to one scale a
 * row when K % group is non-zero. A model whose every K misses every candidate
 * width is on that per-row path at all of them, so widening changes the
 * SLICING and not one weight -- and the board says so: gemma-3-1b (1152, 6912)
 * came back byte identical at 1024, 2048 and 4096 on three prompts, while
 * Phi-3.5 (3072, 8192) and SmolLM2-1.7B (2048, 8192) degraded, the latter to
 * "cold.  .  .  .  ." at 4096.
 *
 * AND THE COUNTING PROMPT COULD NOT SEE ANY OF THAT. An earlier round swept
 * KMAX with "1 2 3 ... 256" and reported text identical on all eight models,
 * because continuing a count is the least quantisation sensitive thing a
 * language model does. The degradation above was found only once the probe
 * asked something else.
 *
 * So: widen only when NO tensor's grouping changes, which for a model that is
 * ungrouped at the baseline means it is ungrouped everywhere. Anything else
 * keeps 1024 and can still be overridden by hand.
 */
static void llama_auto_kmax(const struct llama_model *m)
{
	/*
	 * 2048 ONLY, AND 4096 IS DELIBERATELY NOT HERE. Phase 13 put the
	 * batched path against the model's own token loop at 1024, 2048, 3072
	 * and 4096, on the three models whose K divides none of them -- so the
	 * quantiser emits the same bytes across the sweep and only the slicing
	 * moves. 2048 agrees on all three -- and it was never broken. A commit
	 * once credited a CBUF fix for it; that fix was in a function only a
	 * dump tool calls, job.c already had the rule, and 2048 had simply
	 * never been compared against the token loop before. Above it:
	 *
	 *   slice 2816   WRONG   (Qwen2.5 at KMAX 3072, surf 88)
	 *   slice 3072   right   (gemma-3-1b at KMAX 3072, surf 96)
	 *   slice 4096   WRONG   (both, surf 128)
	 *
	 * which is not a size threshold -- 3072 is larger than 2816 and works.
	 * Something else is wrong above 2048 and it has not been found, so the
	 * candidate list stops at the width the board has actually verified.
	 * CHARSIU_NPU_KMAX by hand still reaches anything.
	 *
	 * 2048 is also what the vendor uses for 81% of its own int4 dispatches.
	 *
	 * AND IT IS THE OPTIMUM, NOT A COMPROMISE, under the surface ceiling
	 * npudev enforces: (slice / 32) * m <= 5120, so a wider slice buys
	 * itself a narrower chunk. Scored on Qwen2.5-1.5B, where read work is
	 * sum over tensors of ceil(K / KMAX) * n and does not depend on m:
	 *
	 *   KMAX    max m    read      calls at that m
	 *   1024     160     100%      1.00x
	 *   2048      80      51%      1.00x
	 *   3072      53      46%      1.51x
	 *   4096      40      46%      2.00x
	 *
	 * Nearly all of the read is bought going 1024 -> 2048, and it is the
	 * last width that still allows a chunk of 80. Against the board's own
	 * measurement -- 19109 ms of batched matmul, 4925 read, 8003 fence, of
	 * which about 30% is the per call term -- 4096 at m = 40 saves 266 ms
	 * of read and pays about 2400 ms of call overhead for it.
	 *
	 * So this axis is finished. More would need the surface ceiling lifted,
	 * and that is the third CBUF window state nothing on disk has shown.
	 */
	static const unsigned cand[] = { 2048 };
	unsigned base = 1024, i, j;
	uint64_t k[8];
	char buf[16];
	unsigned nk = 0;

	if (getenv("CHARSIU_NPU_KMAX") || getenv("CHARSIU_NPU_W4_GROUP"))
		return;                 /* asked for by hand, leave it alone */

	/*
	 * SET THE BASELINE FIRST, ALWAYS, BEFORE DECIDING ANYTHING. Falling
	 * out of this function without setting them does NOT leave 1024: the
	 * code defaults are CHARSIU_NPU_KMAX 4096 in npudev.c and, in
	 * npuquant.c, a group of k -- one absmax over a whole row. No board
	 * round has ever run that pair; every probe pinned 1024/1024, which is
	 * exactly why nobody noticed the defaults had drifted away from it.
	 *
	 * Unpinning the probes and shipping this function together turned that
	 * into eight models of nine answering wrongly, and the six that this
	 * function DECLINED to widen were the six that got the untouched
	 * defaults. A function that decides not to act still has to say so.
	 */
	setenv("CHARSIU_NPU_KMAX", "1024", 1);
	setenv("CHARSIU_NPU_W4_GROUP", "1024", 1);

	/*
	 * THE WIDENING IS ON, AND WHAT TURNED IT ON WAS ONE PHASE. Phase 13
	 * compares the batched path against the model's own TOKEN LOOP at each
	 * width -- phases 10 and 12 compare batched against batched and are
	 * blind to a batched-path fault by construction, which is how a wide
	 * slice was called "identical" on three models and shipped wrong.
	 * CHARSIU_NPU_KMAX_AUTO=0 turns it off.
	 *
	 * The reasoning below is sound as far as the QUANTISER goes and the
	 * board agreed with it: at 1024, 2048 and 4096 the three models whose
	 * every K misses every width came back byte identical on three prompts.
	 * But that comparison, and the KMAX sweep in phase 10, put a BATCHED
	 * run against another BATCHED run. Phase 2 puts the batched path
	 * against the model's own token loop, and there Qwen2.5 and gemma-3-1b
	 * DISAGREE at 4096 -- both of them models this function had cleared,
	 * and both of them models phase 12 had called identical.
	 *
	 * So the weights are fine and something in the batched path is not, at
	 * a K slice wider than 1024. Until that is found, the widest safe slice
	 * is the one the board has always run.
	 */
	{
		const char *a = getenv("CHARSIU_NPU_KMAX_AUTO");

		if (a && *a == '0')
			return;
	}

	k[nk++] = m->n_embd;
	if (m->n_ff)
		k[nk++] = m->n_ff;
	/*
	 * EVERY LAYER'S OWN WIDTH, NOT THE MODEL'S. gemma4 gives each layer
	 * its own feed_forward_length -- 6144 for its first fifteen and 12288
	 * after -- and the model wide n_ff is only the fallback. Checking that
	 * one number would clear a model whose per layer widths include a
	 * grouped one, and this decision is only safe when it has seen every K
	 * that will be staged.
	 */
	if (m->layers)
		for (i = 0; i < m->n_layer; i++) {
			uint64_t f = m->layers[i].n_ff ? m->layers[i].n_ff
						       : m->n_ff;
			int seen = 0;

			for (j = 0; j < nk; j++)
				if (k[j] == f)
					seen = 1;
			if (seen || !f)
				continue;
			if (nk == sizeof(k) / sizeof(k[0]))
				return;   /* more widths than room: do not guess */
			k[nk++] = f;
		}

	for (i = 0; i < sizeof(cand) / sizeof(cand[0]); i++) {
		int safe = 1;

		for (j = 0; j < nk; j++) {
			/*
			 * Grouped at the baseline, or grouped at the candidate:
			 * either way the scale layout is not what it was.
			 */
			if (k[j] % base == 0 || k[j] % cand[i] == 0)
				safe = 0;
		}
		if (!safe)
			continue;
		snprintf(buf, sizeof(buf), "%u", cand[i]);
		setenv("CHARSIU_NPU_KMAX", buf, 1);
		setenv("CHARSIU_NPU_W4_GROUP", buf, 1);
		if (charsiu_diag())
			fprintf(stderr, "charsiu: K slices at %u -- no tensor "
				"of this model is grouped at any candidate "
				"width, so the weights are unchanged\n",
				cand[i]);
		return;
	}
}

static void r88_stage_all(struct llama_state *s);

/* ---- THE MEMORY BUDGET; the arithmetic and the why are in src/membudget.c */

static uint64_t env_u64(const char *name, uint64_t dflt)
{
	const char *e = getenv(name);

	return e && *e ? strtoull(e, NULL, 10) : dflt;
}

/* what npu3588's ent_pack allocates: channels in groups of 64, K in 32 */
static uint64_t r88_dev_bytes(uint64_t n, uint64_t k, unsigned bits)
{
	uint64_t np = (n + 63) / 64 * 64, kp = (k + 31) / 32 * 32;

	return np * kp * bits / 8 + 3 * 4096;
}

/*
 * What npudev's charsiu_npu_add allocates: per slice the weights, a
 * coefficient buffer (charsiu_coef_bytes, which CHARSIU_COEF_ELEMS sizes) and
 * a register page, each with a page of margin; the output slots; and, with a
 * CPU share, the CPU's packed rows, which stay on the host (*cq).
 */
static uint64_t r76_dev_bytes(uint64_t n, uint64_t k, unsigned bits, uint64_t *cq)
{
	uint64_t kmax = env_u64("CHARSIU_NPU_KMAX", 4096);
	uint64_t nmax = env_u64("CHARSIU_NPU_NMAX", 8192);
	const char *f = getenv("CHARSIU_NPU_CPU_FRAC");
	double frac = f ? atof(f) : 0.0;
	uint64_t nn = n, ks, ns, bytes;
	struct charsiu_matmul mm;

	if (!kmax)
		kmax = 4096;
	if (!nmax)
		nmax = 8192;
	*cq = 0;
	if (frac > 0.0 && frac <= 0.9 && bits == 4 && n >= 64) {
		uint64_t keep = (uint64_t)((double)n * (1.0 - frac)) & ~15ull;

		if (keep < 16)
			keep = 16;
		if (keep < n) {
			*cq = (n - keep) * ((k + 1) / 2);
			nn = keep;
		}
	}
	ks = (k + kmax - 1) / kmax;
	ns = (nn + nmax - 1) / nmax;
	memset(&mm, 0, sizeof(mm));
	mm.m = 1;
	mm.k = (unsigned)(k < kmax ? k : kmax);
	mm.n = (unsigned)(nn < nmax ? nn : nmax);
	mm.wdtype = bits == 4 ? CHARSIU_INT4 : CHARSIU_INT8;
	mm.adtype = bits == 4 ? CHARSIU_FP16 : CHARSIU_INT8;
	bytes = (nn + 1) / 2 * 2 * k * bits / 8;
	bytes += ns * ks * (charsiu_coef_bytes(&mm) + 3 * 4096);
	bytes += (ns * ks + 2) * (uint64_t)mm.n * 4 + 2 * 4096;
	return bytes;
}

/*
 * The budget's inputs for this model at this context, walking the list the
 * stagings walk. Returns the number of units (n_layer + 1), filled into u.
 * *mirror is the fp16 attention mirror a long prompt would build, which is
 * priced apart: it is a speed for long prompts, and is the first thing to go.
 */
static unsigned mem_inputs(const struct llama_model *m, int n_ctx, int r88,
			   struct charsiu_mem_in *in, struct charsiu_mem_unit *u,
			   uint64_t *mirror)
{
	uint64_t grp = env_u64("CHARSIU_NPU_W4_GROUP", 0);
	uint64_t kvn = (uint64_t)m->n_layer * (uint64_t)n_ctx * m->n_head_kv * m->head_dim;
	uint64_t total = 0, units_gguf = 0;
	const struct gguf_tensor *embd = gguf_tensor(&m->gguf, "token_embd.weight");

	memset(in, 0, sizeof(*in));
	for (unsigned l = 0; l <= m->n_layer; l++) {
		/* the head first: units[0] is the head, units[1 + l] layer l */
		struct charsiu_mem_unit *x = &u[l == m->n_layer ? 0 : l + 1];
		const struct gguf_tensor *list[9];
		unsigned nl = stage_list(m, l, list);

		memset(x, 0, sizeof(*x));
		for (unsigned i = 0; i < nl; i++) {
			const struct gguf_tensor *w = list[i];
			uint64_t n, k, g, host, cq = 0;
			unsigned bits;

			if (!w || w->type == GGML_F32 || w->type == GGML_F16)
				continue;
			n = w->ne[1];
			k = w->ne[0];
			if (n * k < npu_min_mac())
				continue;
			bits = npu_weight_bits(w->name);
			g = grp && grp < k ? grp : k;
			host = n * (bits == 4 ? (k + 1) / 2 : k);
			x->host += host;
			x->keep += n * ((k + g - 1) / g) * sizeof(float) + n * sizeof(int32_t);
			x->dev += r88 ? r88_dev_bytes(n, k, bits) : r76_dev_bytes(n, k, bits, &cq);
			x->keep += cq;
			x->gguf += w->nbytes;
			if (host > in->transient)
				in->transient = host;
		}
		units_gguf += x->gguf;
	}
	for (uint64_t i = 0; i < m->gguf.n_tensors; i++)
		total += m->gguf.t[i].nbytes;
	/* the embedding table is read a row a token, so it is not resident --
	 * unless it is also the head, which is in units[0] already */
	if (embd && embd != m->output)
		total -= embd->nbytes < total ? embd->nbytes : total;
	/* the KV cache, float, and its fp16 copy when CHARSIU_KV16 is on */
	in->fixed = kvn * 2 * sizeof(float) + (kv16_on() ? kvn * 2 * sizeof(uint16_t) : 0);
	/* the scratch state_new allocates, and room for the prompt's buffers */
	in->fixed += (uint64_t)m->n_head * n_ctx * sizeof(float)
		   + (uint64_t)m->n_vocab * sizeof(float) * 2 + (64ull << 20);
	/* norms and anything else the CPU reads from the gguf */
	in->fixed += total > units_gguf ? total - units_gguf : 0;
	/* per-core input, output and register buffers */
	in->npu_fixed = 64ull << 20;
	*mirror = kvn * 2 * sizeof(uint16_t);
	/* what one token of context adds to `fixed`: KV (and its fp16 copy)
	 * and the attention scratch, for the context that would fit */
	in->n_ctx = (unsigned)n_ctx;
	in->per_ctx = (uint64_t)m->n_layer * m->n_head_kv * m->head_dim *
		      (2 * sizeof(float) + (kv16_on() ? 2 * sizeof(uint16_t) : 0))
		    + (uint64_t)m->n_head * sizeof(float);
	in->nunit = m->n_layer + 1;
	in->unit = u;
	return in->nunit;
}

/* the owed calibration, once a model (charsiu_serve makes several states) */
static void selfcal_once(const struct llama_model *m)
{
	char path[sizeof(m->selfcal)];

	if (!m->selfcal[0])
		return;
	memcpy(path, m->selfcal, sizeof(path));
	((struct llama_model *)m)->selfcal[0] = '\0';
	if (!charsiu_aclip_selfcal(path)) {
		/* it set the table's path: from here on that is ours too */
		char *t = getenv("CHARSIU_NPU_W4_ACLIP");

		if (t && (t = strdup(t))) {
			unsetenv("CHARSIU_NPU_W4_ACLIP");
			env_choose("CHARSIU_NPU_W4_ACLIP", t);
			free(t);
		}
	} else if (r88_w4_selfcal) {
		/* int4 for a 4-bit gguf only on its own steps: without
		 * them, int8, as before (r88_weights_auto) */
		r88_w4_selfcal = 0;
		setenv("CHARSIU_NPU3588_W4", "0", 1);
		unsetenv("CHARSIU_NPU_W4V");
		fprintf(stderr, "charsiu: rk3588 int8 weights (w8a8): no step "
			"table for this model's int4\n");
	}
}

/*
 * THE PLAIN SENTENCE (src/membudget.c), for whoever does not see the technical
 * lines: a conversation, a question through the front door. The context that
 * would fit the whole model is offered only when the weights moved; the
 * mirror alone (all the weights on the NPU) gets no context.
 */
static void mem_plain(const struct charsiu_mem_in *in,
		      const struct charsiu_mem_plan *p, unsigned n_layer,
		      int mirror_off)
{
	char l1[512], l2[512];
	unsigned n, fit = 0;

	if (charsiu_mem_technical())
		return;
	if (p->mode != CHARSIU_MEM_FULL)
		fit = charsiu_mem_ctx_fit(in, 0, 0);
	/* no context fits two copies of the weights: one that fits every
	 * weight on the NPU once (the release plan) is still worth saying */
	if (!fit && (p->mode == CHARSIU_MEM_LAYERS || p->mode == CHARSIU_MEM_CPU))
		fit = charsiu_mem_ctx_npu(in, 512, NULL);
	n = charsiu_mem_plain(p, n_layer, mirror_off, fit,
			      charsiu_details_in_chat(), l1, l2, sizeof(l1));
	if (n)
		fprintf(stderr, "%s\n", l1);
	if (n > 1)
		fprintf(stderr, "%s\n", l2);
}

/*
 * The buffers llama_state_new sized by the context, at a smaller one. Run
 * before anything wrote to them (the memory budget), so nothing is copied;
 * calloc'd pages were never touched, so nothing was paid for the old size.
 */
static int state_ctx_shrink(struct llama_state *s, int n_ctx)
{
	const struct llama_model *m = s->m;
	size_t kvn = (size_t)m->n_layer * (size_t)n_ctx * m->n_head_kv * m->head_dim;
	float *k = calloc(kvn, sizeof(float)), *v = calloc(kvn, sizeof(float));
	float *att = calloc((size_t)m->n_head * n_ctx, sizeof(float));
	uint16_t *k16 = NULL, *v16 = NULL;

	if (s->kc16) {
		k16 = calloc(kvn, sizeof(uint16_t));
		v16 = calloc(kvn, sizeof(uint16_t));
	}
	if (!k || !v || !att || (s->kc16 && (!k16 || !v16))) {
		free(k); free(v); free(att); free(k16); free(v16);
		return -1;
	}
	free(s->kcache); free(s->vcache); free(s->att);
	s->kcache = k;
	s->vcache = v;
	s->att = att;
	if (s->kc16) {
		free(s->kc16); free(s->vc16);
		s->kc16 = k16;
		s->vc16 = v16;
	}
	s->n_ctx = n_ctx;
	return 0;
}

/*
 * ON THE RK3576 THE HOST CODES ARE DROPPED WHATEVER THE BUDGET SAYS.
 * npudev packs them into its own buffers (the CPU share, when there is
 * one, into its own cq) and reads only the scales after; the copy was
 * kept for a CPU fallback, which multiplies the gguf now. Phi-3.5:
 * 1.8 GB of a 4 GB board. CHARSIU_MEM_RELEASE=0 keeps them. Returns the bytes
 * dropped.
 */
static uint64_t mem_drop_host(struct charsiu_mem_in *in, struct charsiu_mem_unit *u)
{
	uint64_t dropped = 0;

	for (unsigned i = 0; i < in->nunit; i++) {
		dropped += u[i].host;
		u[i].host = 0;
	}
	in->npu_fixed += in->transient;
	in->transient = 0;
	in->can_release = 0;
	return dropped;
}

/*
 * Before anything is quantised or staged: what fits, and the one line that
 * says so. Returns 1 when the plan is the CPU alone. Also where the int4
 * self-calibration runs, so a model that cannot run on the NPU is not
 * calibrated for it first (r498: 1111 s, then the OOM killer).
 */
static int mem_budget(struct llama_state *s)
{
	const struct llama_model *m = s->m;
	int r88 = charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3588;
	struct charsiu_mem_unit *u;
	struct charsiu_mem_in in;
	struct charsiu_mem_plan p;
	uint64_t mirror, left, host_dropped = 0;
	const char *cf = getenv("CHARSIU_NPU3588_CPU_FRAC");
	char what[160], wname[64];
	int cpu = 0, mirror_off = 0;
	int kv8 = 0;                    /* 1 kept by a smaller context, -1 given up */
	unsigned kv8_ctx = 0, kv8_was = 0;
	unsigned share = (unsigned)env_u64("CHARSIU_MEM_SHARE", 0);
	int shared = 0;                 /* whole on the NPU, see charsiu_mem_shared */

	/* which weights the model runs, read off its last layer: an
	 * INT8_LAYERS default keeps the first ones at eight bits */
	snprintf(wname, sizeof(wname), "blk.%u.ffn_down.weight",
		 m->n_layer ? m->n_layer - 1 : 0);
	if (!charsiu_mem_budget_on()) {
		selfcal_once(m);
		return 0;
	}
	/* the RK3576 path's K slice is chosen by the model; choose it now */
	if (!r88)
		llama_auto_kmax(m);
	/* three sets: what runs, and up to two with fewer eight-bit tensors */
	u = calloc(4 * ((size_t)m->n_layer + 1), sizeof(*u));
	if (!u)
		return 0;
again:
	memset(u, 0, (m->n_layer + 1) * sizeof(*u));
	mem_inputs(m, s->n_ctx, r88, &in, u, &mirror);
	in.avail = charsiu_mem_available();
	in.margin = charsiu_mem_margin(in.avail);
	/* on the RK3588 the host codes are what the CPU's decode share reads:
	 * a share the caller asked for keeps them */
	in.can_release = !r88 || !cf || atof(cf) <= 0.0;
	/* only the RK3576 path: see mem_drop_host. Before the return below: it
	 * does not depend on the budget, and a port without /proc/meminfo
	 * (Windows) kept every code twice, 0.8 GB for a 1.5B at int4 */
	if (!r88 && charsiu_env_flag("CHARSIU_MEM_RELEASE", 1)) {
		host_dropped = mem_drop_host(&in, u);
		s->pool.release = 1;
	}
	if (!in.avail) {
		free(u);
		selfcal_once(m);
		return 0;          /* no /proc/meminfo: nothing to judge by */
	}
	charsiu_mem_plan(&in, &p);
	shared = !r88 && charsiu_mem_shared(&in, &p, charsiu_mem_total(), share);
	/*
	 * THE EIGHT BITS GO BEFORE A LAYER DOES, OR A CONTEXT SOMEBODY CHOSE;
	 * A CONTEXT NOBODY CHOSE GOES BEFORE THEM (charsiu_mem_kv8 has the
	 * limit and why). ffn_down first, which is most of them, then k and v.
	 * Only where they are this runtime's own default: a validated mix or
	 * the caller's INT8_LAYERS is not taken back.
	 */
	for (unsigned set = 1; !r88 && r76_int8_ours && set < 4 &&
	     (p.mode == CHARSIU_MEM_LAYERS || p.mode == CHARSIU_MEM_CPU); set++) {
		const char *e = getenv("CHARSIU_NPU_INT8_LAYERS");
		int all = e && !strcmp(e, R76_INT8_ALL);
		int down = e && !strcmp(e, R76_INT8_NOTABLE);
		const char *more = all ? R76_INT8_ALL :
				   down ? R76_INT8_NOTABLE : R76_INT8_KV;
		const char *bits = all ? "all of them" :
				   down ? "k, v and ffn_down" : "k and v";
		struct charsiu_mem_unit *u4 = u + set * ((size_t)m->n_layer + 1);
		struct charsiu_mem_in w4, t;
		uint64_t mirror4, dropped4 = 0;
		int was = s->n_ctx;

		/* npu_weight_bits reads the environment, so the next step down
		 * is priced with it set there */
		if (all || down)
			setenv("CHARSIU_NPU_INT8_LAYERS",
			       all ? R76_INT8_NOTABLE : R76_INT8_KV, 1);
		else
			unsetenv("CHARSIU_NPU_INT8_LAYERS");
		mem_inputs(m, s->n_ctx, r88, &w4, u4, &mirror4);
		w4.avail = in.avail;
		w4.margin = in.margin;
		w4.can_release = in.can_release;
		if (charsiu_env_flag("CHARSIU_MEM_RELEASE", 1))
			dropped4 = mem_drop_host(&w4, u4);
		if (charsiu_mem_kv8(&in, &w4, s->ctx_auto, &t) &&
		    !state_ctx_shrink(s, (int)t.n_ctx)) {
			setenv("CHARSIU_NPU_INT8_LAYERS", more, 1);
			in = t;
			mirror = mirror / (unsigned)was * t.n_ctx;
			kv8 = 1;
			kv8_ctx = t.n_ctx;
			kv8_was = (unsigned)was;
			charsiu_mem_tell("charsiu: memory: context %u instead of "
				"%d, so every weight stays on the NPU with %s "
				"at eight bits; -c chooses it\n", t.n_ctx, was,
				bits);
			charsiu_mem_plan(&in, &p);
			break;
		}
		if (!kv8)
			kv8_ctx = charsiu_mem_ctx_npu(&in, CHARSIU_MEM_CTX_FLOOR, NULL);
		kv8 = -1;
		r76_int8_ours = all || down;
		in = w4;
		mirror = mirror4;
		host_dropped = dropped4;
		charsiu_mem_tell(all ? "charsiu: memory: no room for every layer "
				"at eight bits; k, v and ffn_down are\n"
			      : down ? "charsiu: memory: no room for eight-bit "
				"ffn_down projections; they are int4\n"
			      : "charsiu: memory: no room for eight-bit "
				"k and v projections; every layer is int4\n");
		charsiu_mem_plan(&in, &p);
	}
	/*
	 * A CONTEXT NOBODY CHOSE DOES NOT PUSH THE MODEL OFF THE NPU. With no
	 * -c the context is the model's (at most CHARSIU_DEFAULT_CTX), and its
	 * float KV is priced in full; when that alone leaves no plan with
	 * every weight on the NPU, the largest context that does (at least
	 * CHARSIU_MEM_CTX_FLOOR) is taken instead, out loud. r513: Phi-3.5-mini at
	 * 4096 ran on the CPU alone (a 558-token prompt 90 s). A -c the
	 * caller gave is kept, and the plain sentence offers the context.
	 */
	if (s->ctx_auto && (p.mode == CHARSIU_MEM_LAYERS || p.mode == CHARSIU_MEM_CPU)) {
		struct charsiu_mem_in t;
		unsigned c = charsiu_mem_ctx_npu(&in, CHARSIU_MEM_CTX_FLOOR, &t);
		int was = s->n_ctx;

		if (!c && p.mode == CHARSIU_MEM_CPU &&
		    charsiu_mem_ctx_tight(&in, CHARSIU_MEM_CTX_FLOOR, &t))
			c = CHARSIU_MEM_CTX_FLOOR;
		if (c && !state_ctx_shrink(s, (int)c)) {
			in = t;
			mirror = mirror / (unsigned)was * c;
			charsiu_mem_plan(&in, &p);
			charsiu_mem_tell("charsiu: memory: context %u instead of "
				"%d, so every weight stays on the NPU (the KV "
				"cache at %d does not fit beside them); -c "
				"chooses it\n", c, was, was);
		}
	}
	if (charsiu_mem_tight(&in, &p))
		charsiu_mem_tell("charsiu: memory: neither the NPU nor the CPU "
			"leaves the margin free at -c %d; the NPU needs less "
			"(%.0f MB, the CPU %.0f) and fits in the %.0f MB "
			"available, so it is all on the NPU\n", s->n_ctx,
			p.need / 1048576.0, p.need_cpu / 1048576.0,
			in.avail / 1048576.0);
	/*
	 * THE INT4 OF A 4-BIT GGUF NEEDS ITS STEP TABLE BEFORE THE PLAN IS
	 * FINAL: the weights are int8 when the calibration does not finish,
	 * and int8 weights are twice the bytes (selfcal_once switches them).
	 * Not for a plan with no NPU in it.
	 */
	if (r88 && r88_w4_selfcal && m->selfcal[0] && p.mode != CHARSIU_MEM_CPU) {
		selfcal_once(m);
		if (!r88_w4_selfcal) {
			host_dropped = 0;
			goto again;
		}
	}
	/* CHARSIU_MEM_FLOOR_MB moves it (0 is off) */
	s->pool.mem_floor = getenv("CHARSIU_MEM_FLOOR_MB")
		? env_u64("CHARSIU_MEM_FLOOR_MB", 0) << 20
		: charsiu_mem_floor(&in, &p);
	/* staging goes under it here, and the system makes the room: only next to
	 * nothing, for seconds, is a system that has none to make */
	if (shared) {
		if (!getenv("CHARSIU_MEM_FLOOR_MB"))
			s->pool.mem_floor = 40u << 20;
		s->pool.mem_wait_ms = 5000;
		charsiu_mem_tell("charsiu: memory: %.0f MB needed at -c %d and %.0f MB "
			"available; the system pages other programs out for the "
			"rest, so it is all on the NPU (CHARSIU_MEM_SHARE)\n",
			p.need / 1048576.0, s->n_ctx, in.avail / 1048576.0);
	}
	snprintf(what, sizeof(what), "%s at -c %d (%s)",
		 r88 ? (npu_weight_bits(wname) == 4 ? "int4 W4A8" : "int8 w8a8")
		     : (npu_weight_bits(wname) == 4 ? "int4" : "int8"),
		 s->n_ctx, r88 ? "rk3588" : "rk3576");
	charsiu_mem_say(&in, &p, m->n_layer, what);
	{
		uint64_t dev = 0, host = 0, keep = 0, gg = 0;
		char line[640];

		host = host_dropped;
		for (unsigned i = 0; i < in.nunit; i++) {
			dev += in.unit[i].dev;
			host += in.unit[i].host;
			keep += in.unit[i].keep;
			gg += in.unit[i].gguf;
		}
		snprintf(line, sizeof(line), "charsiu: memory plan %s: device %.0f MB, host codes "
			"%.0f MB%s, host scales %.0f MB, gguf of the projections %.0f MB, "
			"fixed %.0f MB (KV and scratch), NPU buffers %.0f MB, attention "
			"mirror %.0f MB; avail %.0f MB, margin %.0f MB; need %.0f MB "
			"(full %.0f, cpu %.0f); %u of %u units staged\n",
			charsiu_mem_mode_name(p.mode), dev / 1048576.0, host / 1048576.0,
			host_dropped ? " (dropped after staging)" : "", keep / 1048576.0, gg / 1048576.0, in.fixed / 1048576.0,
			in.npu_fixed / 1048576.0, mirror / 1048576.0,
			in.avail / 1048576.0, in.margin / 1048576.0, p.need / 1048576.0,
			p.need_full / 1048576.0, p.need_cpu / 1048576.0, p.units, in.nunit);
		/* recorded for /details always, printed when asked for */
		charsiu_details_add("%s", line);
		if (charsiu_env_flag("CHARSIU_MEM_VERBOSE", 0))
			fputs(line, stderr);
	}
	/* short of memory already: the CPU reads the file, whose pages can go */
	cpukern_never(p.mode != CHARSIU_MEM_FULL);
	switch (p.mode) {
	case CHARSIU_MEM_CPU:
		cpu = 1;
		s->pool.lim_on = 1;
		s->pool.lim_layers = 0;
		s->pool.lim_head = 0;
		if (m->selfcal[0]) {
			charsiu_mem_tell("charsiu: no int4 calibration either: "
				"the NPU path does not fit\n");
			((struct llama_model *)m)->selfcal[0] = '\0';
		}
		mem_plain(&in, &p, m->n_layer, 0);
		free(u);
		return cpu;
	case CHARSIU_MEM_LAYERS:
		s->pool.lim_on = 1;
		s->pool.lim_layers = p.units - 1;
		s->pool.lim_head = 1;
		/* fall through */
	case CHARSIU_MEM_RELEASE:
		s->pool.release |= p.release;
		if (p.release && r88 && !cf)
			setenv("CHARSIU_NPU3588_CPU_FRAC", "0", 1);
		/*
		 * The split's float half reads the host codes this frees. An
		 * int8 code is one rounding of the gguf's value and comes
		 * back from the gguf (npu_outlier_recomputable); an int4 one
		 * went through the step search and does not.
		 */
		if (p.release && r88 && npu_weight_bits(wname) == 4)
			npu_osplit_off("the memory plan frees int4 host codes");
		break;
	default:
		break;
	}
	/*
	 * THE ATTENTION MIRROR LAST: what is left after the weights, or it is
	 * refused when a long prompt asks for it (attention on the CPU).
	 */
	left = p.room > p.need ? p.room - p.need : 0;
	if (shared)
		left = charsiu_mem_total() / 100 * share - p.need;
	if (mirror > left) {
		if (r88 && !getenv("CHARSIU_NPU3588_LATTN")) {
			setenv("CHARSIU_NPU3588_LATTN", "0", 1);
			charsiu_mem_tell("charsiu: memory: the long-prompt attention "
				"mirror (%.0f MB at -c %d) does not fit beside the "
				"weights; long prompts' attention stays on the CPU\n",
				mirror / 1048576.0, s->n_ctx);
			mirror_off = 1;
		} else if (!r88 && !getenv("CHARSIU_ATTN_NPU_MB")) {
			char buf[32];

			snprintf(buf, sizeof(buf), "%llu",
				 (unsigned long long)(left >> 20));
			env_choose("CHARSIU_ATTN_NPU_MB", buf);
			/* not printed, as before: recorded for /details */
			charsiu_details_add("charsiu: memory: the fp16 attention "
				"mirror (%.0f MB at -c %d) is held to the %s MB left "
				"beside the weights (CHARSIU_ATTN_NPU_MB)",
				mirror / 1048576.0, s->n_ctx, buf);
		}
	}
	/* a layer on the CPU is the bigger news, and has its own sentence */
	if (kv8 && p.mode == CHARSIU_MEM_FULL && !charsiu_mem_technical()) {
		char l[512];

		charsiu_mem_plain_kv8(kv8 > 0, kv8_ctx, kv8_was,
				      charsiu_details_in_chat(), l, sizeof(l));
		fprintf(stderr, "%s\n", l);
	}
	mem_plain(&in, &p, m->n_layer, mirror_off);
	free(u);
	selfcal_once(m);
	return 0;
}

/*
 * THE PROMPT ON THE NPU, EVERY DECODED TOKEN ON THE CPU: the RK356x, and an
 * RK3588 asked to (CHARSIU_NPU3588_DECODE_CPU). The CPU will multiply all of
 * the weights, so they are repacked from here on in the background, and the
 * first prompt or token stops it (cpukern_settle). In a chat that is while
 * somebody types.
 *
 * NOT BEHIND THE NPU'S PROMPT, WHICH WAS TRIED FIRST: on the TaishanPi 1M it
 * made decode 8.6 -> 11.2 tok/s at 24 tokens and the first token 7% later
 * (3703 -> 3975 ms, 4356 -> 4665), because that prompt already uses the cores
 * and the memory. What the background did not reach, decode repacks from its
 * first token (cpukern_decode_here).
 */
static void repack_for_decode(const struct llama_state *s)
{
	const struct llama_model *m = s->m;
	const struct gguf_tensor **w;
	uint64_t avail, both = 0;
	unsigned c = 0;

	if (!s->r356 &&
	    !(s->r88 && charsiu_env_flag("CHARSIU_NPU3588_DECODE_CPU", 0)))
		return;
	if (!charsiu_env_flag("CHARSIU_CPU_REPACK_BG", 1))
		return;
	w = malloc(((size_t)m->n_layer * 7 + 1) * sizeof(*w));
	if (!w)
		return;
	w[c++] = m->output;
	for (uint32_t l = 0; l < m->n_layer; l++) {
		const struct llama_layer *L = &m->layers[l];
		const struct gguf_tensor *t[7] = { L->wq, L->wk, L->wv, L->wo,
						   L->gate, L->up, L->down };

		for (int i = 0; i < 7; i++)
			if (t[i])
				w[c++] = t[i];
	}
	/*
	 * SOONER ONLY WHERE THE FILE AND ITS COPY BOTH STAY IN MEMORY. The
	 * layers are repacked over a few tokens, and until the last of them is
	 * done every token still reads the rest from the file. gemma-3-1b in
	 * Q8_0, 1.07 GB on a 2 GB TaishanPi 1M, lost those pages as the copy
	 * grew and read them from the eMMC again: 15 s of repacking in one run
	 * of two. There decode earns its repack as it always did.
	 */
	avail = charsiu_mem_available();
	for (unsigned i = 0; i < c; i++)
		both += w[i]->nbytes + (i ? cpukern_size(w[i]) : 0);
	if (!avail || both + charsiu_mem_margin(avail) <= avail)
		cpukern_decode_here(1, m->output);
	cpukern_background(w, c);
	free(w);
}

/*
 * CHARSIU_CPU_REPACK_LOAD=1, NO NPU: the layers are repacked here, on the
 * pool, and not inside the first prompt of 16 (q8_0: 24) tokens, which is
 * where cpukern_get makes them otherwise. The work is the same and only moves:
 * a one-shot run gains nothing in all, a chat's or a server's first answer
 * does, and a prompt's rate is then the kernels' alone, as llama-bench's is
 * (it repacks while it loads). Off by default: a model opened for one short
 * prompt would pay for a copy it never earns. The head is left to decode, a
 * prompt puts one row through it.
 */
static void repack_at_load(const struct llama_state *s)
{
	const struct llama_model *m = s->m;
	uint64_t avail, both = 0;

	if (s->r356 || s->r88 || s->pool.dev || npu_mode() ||
	    !charsiu_env_flag("CHARSIU_CPU_REPACK_LOAD", 0))
		return;
	avail = charsiu_mem_available();
	for (int make = 0; make < 2; make++) {
		for (uint32_t l = 0; l < m->n_layer; l++) {
			const struct llama_layer *L = &m->layers[l];
			const struct gguf_tensor *t[7] = { L->wq, L->wk, L->wv, L->wo,
							   L->gate, L->up, L->down };

			for (int i = 0; i < 7; i++) {
				if (!t[i])
					continue;
				if (make)
					cpukern_get(t[i], CPUKERN_NOW);
				else
					both += t[i]->nbytes + cpukern_size(t[i]);
			}
		}
		/* the file and its copy, as in repack_for_decode */
		if (avail && both + charsiu_mem_margin(avail) > avail)
			return;
	}
}

struct llama_state *llama_state_new(const struct llama_model *m, int n_ctx)
{
	struct llama_state *s = calloc(1, sizeof(*s));
	size_t kvn;
	int mem_cpu = 0;

	if (!s)
		return NULL;
	s->m = m;
	/*
	 * NOT the training context by default. Llama 3.2 trains at 131072, and
	 * a KV cache that long is 8.6 GB for a 1B model -- more than the board
	 * has. calloc gets away with it on a machine with overcommit because
	 * the pages are never touched, which is exactly the kind of thing that
	 * works until it is measured somewhere real.
	 */
	s->n_ctx = n_ctx > 0 ? n_ctx : (int)m->n_ctx_train;
	/* negative: a front end's own default, which nobody chose either */
	if (n_ctx <= 0 && s->n_ctx > (n_ctx ? -n_ctx : CHARSIU_DEFAULT_CTX))
		s->n_ctx = n_ctx ? -n_ctx : CHARSIU_DEFAULT_CTX;
	s->ctx_auto = n_ctx <= 0;
	s->pos = 0;

	kvn = (size_t)m->n_layer * (size_t)s->n_ctx * m->n_head_kv * m->head_dim;
	s->kcache = calloc(kvn, sizeof(float));
	s->vcache = calloc(kvn, sizeof(float));
	/*
	 * HALF AS MUCH AGAIN, NOT INSTEAD. The batched prompt's attention,
	 * the NPU mirror's catch-up and the KV_BITS simulation all read the
	 * float cache, so it stays; this is +50% of the KV memory when the
	 * switch is on (235 MB on Qwen3-0.6B at -c 2048) and nothing when it
	 * is off.
	 */
	if (kv16_on()) {
		s->kc16 = calloc(kvn, sizeof(uint16_t));
		s->vc16 = calloc(kvn, sizeof(uint16_t));
		if (!s->kc16 || !s->vc16) {
			llama_state_free(s);
			return NULL;
		}
	}
	s->x   = calloc(m->n_embd, sizeof(float));
	/*
	 * xb IS BOTH the normalised embedding and the attention output, and
	 * those are two different widths. Attention writes n_head * head_dim,
	 * which on qwen3 is larger than n_embd; sizing this by n_embd alone
	 * was correct for three architectures and is a heap overflow on the
	 * fourth.
	 */
	s->xb  = calloc(m->n_embd > m->n_embd_attn ? m->n_embd : m->n_embd_attn,
			sizeof(float));
	s->xb2 = calloc(m->n_embd, sizeof(float));
	s->hb  = calloc(m->n_ff, sizeof(float));
	s->hb2 = calloc(m->n_ff, sizeof(float));
	s->q   = calloc((size_t)m->n_head * m->head_dim, sizeof(float));
	s->k   = calloc((size_t)m->n_head_kv * m->head_dim, sizeof(float));
	s->v   = calloc((size_t)m->n_head_kv * m->head_dim, sizeof(float));
	s->att = calloc((size_t)m->n_head * s->n_ctx, sizeof(float));
	s->logits = calloc(m->n_vocab, sizeof(float));
	/*
	 * gemma4's per layer embeddings: one slice a layer, built once per
	 * token, plus two scratch vectors of the per layer width.
	 */
	if (m->n_embd_pl) {
		s->pl = calloc((size_t)m->n_embd_pl * m->n_layer, sizeof(float));
		s->plb = calloc((size_t)m->n_embd_pl * m->n_layer, sizeof(float));
		s->plc = calloc(m->n_embd_pl, sizeof(float));
		if (!s->pl || !s->plb || !s->plc) {
			llama_state_free(s);
			return NULL;
		}
	}

	{
		uint32_t widest = state_widest(m);

		if (charsiu_act_alloc(&s->act, (int)widest) < 0) {
			llama_state_free(s);
			return NULL;
		}
		/* only q4_1 (ggml type 3) reads the activation's block sums */
		s->act.nosum = 1;
		for (uint64_t i = 0; i < m->gguf.n_tensors; i++)
			if (m->gguf.t[i].type == 3)
				s->act.nosum = 0;
	}

	/* nine per layer plus the output head */
	s->pool.cap = m->n_layer * 9 + 2;
	s->pool.t = calloc(s->pool.cap, sizeof(*s->pool.t));
	s->pool.key = calloc(s->pool.cap, sizeof(*s->pool.key));
	s->pool.src = calloc(s->pool.cap, sizeof(*s->pool.src));
	s->pool.id = calloc(s->pool.cap, sizeof(*s->pool.id));
	if (!s->pool.t || !s->pool.key || !s->pool.src || !s->pool.id) {
		llama_state_free(s);
		return NULL;
	}

	/*
	 * charsiu_env_flag, BECAUSE `CHARSIU_NPU=0` USED TO OPEN THE NPU.
	 *
	 * This was `if (getenv("CHARSIU_NPU"))` -- an existence test, so the
	 * one spelling anybody would reach for to turn the device OFF turned it
	 * ON. Round 428 wanted a CPU control arm, wrote CHARSIU_NPU=0, and got
	 * the NPU with W4V unset, which is w8a8: ppl 272369 against int4's
	 * 75.17. Two arms of that round were bit-for-bit identical and that is
	 * what gave it away.
	 *
	 * Tonight's charsiu_env_flag sweep converted the twenty `!= NULL`
	 * switches and missed this shape entirely -- there are 51 of them in
	 * the tree and this is the one that matters, because it is the switch
	 * every board round sets.
	 */
	/*
	 * THE HOST REFERENCE MEASURES AN UNGROUPED QUANTISER UNLESS TOLD
	 * OTHERWISE, AND FOR A LONG TIME NOBODY SAID SO.
	 *
	 * llama_auto_kmax() pins KMAX and W4_GROUP to 1024, and it is called
	 * inside the branch below -- so `CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1`,
	 * which is how every quality number in this tree was measured, never
	 * reaches it and takes npuquant's code default of `grp = k`: one absmax
	 * over a whole row. Llama-3.2-1B int4 reads 41.5289 that way and
	 * 33.8071 at the group the board actually runs.
	 *
	 * auto_kmax's own comment warns that no board round has ever run the
	 * code defaults. It is right, and it misses that the HOST reference
	 * runs them every time.
	 *
	 * So the reference says which quantiser it is measuring. Once, on
	 * stderr, only in the mode where the question arises.
	 */
	if (!charsiu_env_flag("CHARSIU_NPU", 0) &&
	    charsiu_env_flag("CHARSIU_NPU_QUANT", 0) &&
	    !getenv("CHARSIU_NPU_W4_GROUP")) {
		static int said;

		if (!said++)
			fprintf(stderr, "charsiu: CPU reference with the "
				"quantiser, and CHARSIU_NPU_W4_GROUP is unset "
				"-- this measures ONE SCALE A ROW, not the "
				"group the NPU path pins to 1024. Set "
				"CHARSIU_NPU_W4_GROUP=1024 to measure what the "
				"board runs.\n");
	}
	/*
	 * THE MEMORY BUDGET, before either backend opens or anything is
	 * quantised: what fits in MemAvailable, said in one line (and the int4
	 * self-calibration, which only runs for a plan that uses the NPU).
	 */
	if (charsiu_env_flag("CHARSIU_NPU", 0) && npu_mode())
		mem_cpu = mem_budget(s);
	else
		selfcal_once(m);
	if (mem_cpu) {
		/* the CPU alone: no device, and the pool's limits keep every
		 * weight on the gguf path */
	} else if (charsiu_env_flag("CHARSIU_NPU", 0) &&
	    charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3588) {
		/*
		 * THE RK3588 TAKES ITS OWN BACKEND AND NOTHING ELSE. The RK3576
		 * device is never opened here (its stream times out on this
		 * chip), so pool.dev stays NULL and every RK3576 path -- int4,
		 * the two-core deal, the fp16 attention mirror -- is off by
		 * construction. The tensors are built by the pool and npu3588
		 * packs each one once from that copy -- here, at load (see
		 * r88_stage_all), so the first prompt does not pay it.
		 */
		s->r88 = npu3588_open();
	} else if (charsiu_env_flag("CHARSIU_NPU", 0) &&
		   charsiu_soc(NULL, 0) == CHARSIU_SOC_RK356X) {
		/*
		 * THE RK3566/RK3568 TAKES ONLY THE PROMPT BACKEND. Its NPU has
		 * no int32 output charsiu could make exact, so a prompt chunk's
		 * batched projections run in fp16 there (src/npu356x.c) and
		 * decode stays on the CPU, which is faster per token. No pool,
		 * no npu_tensor copies: the weights come from the gguf.
		 */
		s->r356 = npu356x_open();
		/*
		 * ONLY A Q8_0 MODEL GAINS FROM IT. Any other runs exactly as
		 * with CHARSIU_NPU=0, repacking included (npu356x.c, WHICH
		 * PROMPTS int8 TAKES), and says that this is meant.
		 */
		if (s->r356 && !npu356x_takes(s->r356, m->layers[0].gate)) {
			const char *q = m->layers[0].gate->type == GGML_Q4_0 ? "Q4_0" : "not Q8_0";
			char line[256];

			snprintf(line, sizeof(line), "charsiu: this file's weights are %s, and "
				 "the CPU reads their prompts at least as fast as this NPU: "
				 "everything runs on the CPU. The NPU is fine; it takes the "
				 "prompts of Q8_0 files", q);
			charsiu_details_add("%s", line);
			if (charsiu_diag())
				fprintf(stderr, "%s\n", line);
			npu356x_close(s->r356);
			s->r356 = NULL;
		}
	} else if (charsiu_env_flag("CHARSIU_NPU", 0)) {
		/* 262144, not 8192: see pool_maxn() in npupool.c. The two
		 * defaults have to agree or the gate and the open disagree
		 * about which tensors are allowed. Clamped to n_vocab below,
		 * so this asks for "no gate" rather than for a buffer. */
		const char *e = getenv("CHARSIU_NPU_MAXN");
		unsigned maxn = e ? (unsigned)atoi(e) : 262144;
		unsigned widest = state_widest(m);

		if (maxn > m->n_vocab)
			maxn = m->n_vocab;
		llama_auto_kmax(m);
		s->pool.dev = charsiu_npu_open(widest, maxn, s->pool.cap);
		if (!s->pool.dev) {
			/* on another SoC the open has already said why, once */
			if (charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3576)
				fprintf(stderr, "charsiu: no NPU; staying on the CPU\n");
		} else {
			/*
			 * SAY HOW MANY ARE COMING. Staging is about twenty
			 * seconds of silence and the heartbeat below only
			 * counts up, so a caller drawing a progress bar
			 * has no denominator. Seven projections a layer --
			 * q k v o gate up down -- plus the output head, which
			 * is 113 for the 16 layer model every board round uses
			 * and matches its logs exactly.
			 */
			fprintf(stderr, "charsiu: NPU open, routing tensors with "
				"n <= %u, staging %u\n",
				maxn, m->n_layer * 7 + 1);
		}
	}

	/*
	 * The int8 activation's outliers go to a float half (charsiu_act's
	 * osplit) wherever that half is added back: the CPU reference, the
	 * RK3588 backend, and the RK3576's int8 device under a width mix. Not
	 * with an RK3576 device opened for eight bits throughout, which
	 * multiplies q1 and nothing else.
	 */
	s->act.osplit = npu_osplit_on() &&
			(!s->pool.dev || charsiu_npu_splits(s->pool.dev));

	if (!s->kcache || !s->vcache || !s->x || !s->xb || !s->xb2 || !s->hb ||
	    !s->hb2 || !s->q || !s->k || !s->v || !s->att || !s->logits) {
		llama_state_free(s);
		return NULL;
	}

	pool_start(0);
	if (s->r88)
		npu3588_threads(s->r88, charsiu_threads());
	/* after the pool has started: the quantising fans out over it */
	if (s->r88 && charsiu_env_flag("CHARSIU_NPU3588_EAGER", 1))
		r88_stage_all(s);
	repack_for_decode(s);
	repack_at_load(s);
	charsiu_mem_report("after the load");
	return s;
}

void llama_state_free(struct llama_state *s)
{
	if (!s)
		return;
	charsiu_mem_report("at the end");
	free(s->kcache); free(s->vcache);
	free(s->kc16); free(s->vc16);
	free(s->x); free(s->xb); free(s->xb2);
	free(s->hb); free(s->hb2);
	free(s->q); free(s->k); free(s->v);
	free(s->pl);
	free(s->plb);
	free(s->plc);
	/*
	 * THE BATCHED PREFILL'S ROWS WERE NEVER FREED. They are allocated
	 * lazily on the first prompt that takes that path and nothing here ever
	 * mentioned them -- six buffers, and at a 32 row chunk of a wide feed
	 * forward that is megabytes a state. It never showed because a run
	 * makes one state and then exits, which is the kind of leak that waits
	 * for the server.
	 */
	free(s->bx); free(s->bxb); free(s->bxo);
	free(s->bhb); free(s->bhb2); free(s->bcs); free(s->bcstab); free(s->bcstab_have); free(s->qkgain); free(s->qkgain2);
	free(s->bq); free(s->bk); free(s->bv); free(s->bao);
	free(s->bfreq);
	free(s->bpl); free(s->bplg);

	attn_npu_free(s->anpu);
	free(s->att); free(s->batt); free(s->logits);
	charsiu_act_free(&s->act);
	if (s->pool.t && s->pool.n && getenv("CHARSIU_NPU_REPORT"))
		npu_report(s->pool.t, s->pool.n);
	/*
	 * The calibration dump: one record a tensor, name then k then the sum
	 * of |x| over every token the run saw. Written here because this is the
	 * only place that knows the run has finished.
	 */
	if (getenv("CHARSIU_CALIB") && s->pool.t) {
		FILE *f = fopen(getenv("CHARSIU_CALIB"), "wb");
		unsigned wrote = 0, xwrote = 0;

		for (unsigned i = 0; f && i < s->pool.n; i++) {
			struct npu_tensor *t = &s->pool.t[i];

			if (!t->astat || !t->acalls)
				continue;
			for (uint64_t j = 0; j < t->k; j++)
				t->astat[j] /= (double)t->acalls;
			fwrite(t->name, 1, sizeof(t->name), f);
			fwrite(&t->k, sizeof(t->k), 1, f);
			fwrite(t->astat, sizeof(double), t->k, f);
			wrote++;
			/*
			 * <file>.sq beside it, same record layout with 2k
			 * doubles: mean x*x then mean x. CHARSIU_NPU_W4_ACLIP
			 * reads it. The .awq file above is unchanged.
			 */
			if (t->asq) {
				char sp[256];
				FILE *sf;

				for (uint64_t j = 0; j < 2 * t->k; j++)
					t->asq[j] /= (double)t->acalls;
				snprintf(sp, sizeof(sp), "%s.sq",
					 getenv("CHARSIU_CALIB"));
				sf = fopen(sp, wrote > 1 ? "ab" : "wb");
				if (sf) {
					fwrite(t->name, 1, sizeof(t->name), sf);
					fwrite(&t->k, sizeof(t->k), 1, sf);
					fwrite(t->asq, sizeof(double),
					       2 * t->k, sf);
					fclose(sf);
				}
			}
			if (t->xcal && t->nxcal) {
				char xp[256];
				FILE *xf;

				snprintf(xp, sizeof(xp), "%s.x",
					 getenv("CHARSIU_CALIB"));
				/* truncate on the FIRST tensor that writes, not on tensor 0:
				 * keyed on i, a run whose first tensor has no vectors
				 * appends to the previous run's file. */
				xf = fopen(xp, xwrote++ ? "ab" : "wb");
				if (xf) {
					fwrite(t->name, 1, sizeof(t->name), xf);
					fwrite(&t->n, sizeof(t->n), 1, xf);
					fwrite(&t->k, sizeof(t->k), 1, xf);
					fwrite(&t->nxcal, sizeof(t->nxcal), 1, xf);
					fwrite(t->xcal, sizeof(float),
					       (size_t)t->nxcal * t->k, xf);
					fclose(xf);
				}
			}
			if (t->acov) {
				char hp[256];
				FILE *hf;

				snprintf(hp, sizeof(hp), "%s.cov",
					 getenv("CHARSIU_CALIB"));
				hf = fopen(hp, "wb");
				if (hf) {
					fwrite(&t->k, sizeof(t->k), 1, hf);
					fwrite(t->acov, sizeof(double),
					       (size_t)t->k * t->k, hf);
					fclose(hf);
					fprintf(stderr, "calib: covariance of %s"
						" (%llu^2) to %s\n", t->name,
						(unsigned long long)t->k, hp);
				}
			}
		}
		if (f) {
			fclose(f);
			fprintf(stderr, "calib: wrote %u tensors to %s\n",
				wrote, getenv("CHARSIU_CALIB"));
		}
	}
	llama_stages_report();
	if (s->pool.dev) {
		charsiu_npu_report(s->pool.dev);
		/*
		 * llama had NO batched breakdown at all. The five counters
		 * behind this have existed since they were written with no
		 * caller anywhere, and vision and whisper reach them only
		 * through charsiu_pool_report, which nothing on this path
		 * calls. It self-suppresses when no prompt took the batched
		 * path, so a decode-only run prints nothing new.
		 */
		if (charsiu_diag())
			charsiu_pool_report_batch(&s->pool, stderr);
	}
	charsiu_npu_close(s->pool.dev);
	if (s->r356) {
		npu356x_close(s->r356);
		s->r356 = NULL;
	}
	if (s->r88) {
		npu3588_report(s->r88);
		npu3588_close(s->r88);
		s->r88 = NULL;
	}
	if (s->pool.t) {
		for (unsigned i = 0; i < s->pool.n; i++)
			npu_tensor_free(&s->pool.t[i]);
		free(s->pool.t);
	}
	free(s->pool.key);
	free(s->pool.src);
	free(s->pool.id);
	free(s);
}

/* ---- where the token's time goes ----------------------------------------- *
 *
 * The hardware path is measured to the microsecond by npudev and the CPU's
 * share of a token is not measured at all: it is 21 ms by SUBTRACTION, which is
 * the kind of number this project has had to withdraw five times. Every stage
 * of the forward pass is stamped here instead, so the next thing moved off the
 * CPU is the one that is actually large.
 *
 * CHARSIU_STAGES turns it on. Two clock reads a stage, about 5 us a token, and
 * off by default so it cannot flatter or slow a timing round by accident.
 */
enum {
	ST_EMBD, ST_NORM1, ST_QKV, ST_ROPE, ST_ATTN, ST_WO, ST_RES1,
	ST_NORM2, ST_GATEUP, ST_SILU, ST_DOWN, ST_RES2, ST_NORMF, ST_HEAD,
	ST_N
};

static const char *stage_name[ST_N] = {
	"token embedding", "attn rmsnorm", "q k v", "rope + kv copy",
	"attention", "o proj", "residual", "ffn rmsnorm", "gate + up",
	"silu * up", "down", "residual", "final rmsnorm", "output head",
};

static double stage_ms[ST_N];
static unsigned stage_tok;
/*
 * THE BATCHED PROMPT HAD NO STAGES. The fourteen above are the token
 * loop's; batch_layers, which is where every prompt token goes, was never
 * instrumented, so on a board where Qwen3's prompt takes 1298 ms and its
 * batched matmul entry about 300 of them, nothing had ever said where the
 * other thousand went. Kept apart from the token loop's numbers because a
 * row of a batch and a decoded token do not cost the same thing.
 */
static double bstage_ms[ST_N], bstage_staged_ms;
static unsigned bstage_rows, bstage_chunks;
/* the serial block arm's attention, in three parts: scores, softmax, values */
static double battn_ms[3];
static double kv_put_ms;    /* a batched chunk's cache writes, inside ST_ATTN */
/*
 * THE MATMUL STAGES WERE TWICE THE NPU ENTRY. Phase 9 on the board,
 * 2026-09-04, Qwen3: the seven projection rows of the batched stage table
 * summed to 12.3 ms a row while the NPU's own batched entry reported 5.8, and
 * the 6.4 between them had no name -- a third of the prompt. A projection the
 * hardware refuses falls back to matvec a row at a time in silence, which is
 * the shape of that number; this says how many rows did, and how much of the
 * matmul stages was inside the entry, in its wrapper, or on the CPU.
 */
static double bmm_entry_ms, bmm_wrap_ms, bmm_fell_ms;
/* the device those entries went to, so the report can ask it for its own
 * split; llama_stages_report takes no state and this is the only thing it
 * needs that is not already a file static */
static struct charsiu_npu *bmm_dev;
static unsigned long bmm_fell_rows, bmm_calls;

void llama_stages_reset(void)
{
	memset(stage_ms, 0, sizeof(stage_ms));
	act_ms = 0.0;
	stage_tok = 0;
}

/*
 * STDERR, AND IT USED TO BE STDOUT. Three rounds tonight compared md5 sums
 * of `charsiu_run ... 2>/dev/null` and got four different hashes from one
 * binary, because this table -- milliseconds and all -- was printed on the
 * same stream as the generated text, interleaved with it. Neither redirecting
 * stderr nor stripping the `[load ...]` line could reach it.
 *
 * charsiu_npu_report has always used stderr. This is a diagnostic too, the
 * board scripts capture it with 2>&1 either way, and on stderr a text hash
 * cannot accidentally include a clock.
 */
void llama_stages_report(void)
{
	double tot = 0;
	unsigned i;

	if (stage_on <= 0 || (!stage_tok && !bstage_rows))
		return;
	if (bstage_rows) {
		double bt = 0;

		for (i = 0; i < ST_N; i++)
			bt += bstage_ms[i];
		fprintf(stderr, "charsiu batched stages: %u rows in %u chunks, %.2f ms a row"
		       " (%.0f ms; %.0f ms of staging excluded)\n", bstage_rows,
		       bstage_chunks, bt / bstage_rows, bt, bstage_staged_ms);
		for (i = 0; i < ST_N; i++)
			if (bstage_ms[i] > 0.0)
				fprintf(stderr, "  %-16s %8.2f ms a row     %5.1f%%\n",
				       stage_name[i], bstage_ms[i] / bstage_rows,
				       100.0 * bstage_ms[i] / bt);
		fprintf(stderr, "  (\"residual\" after o proj carries the ffn rmsnorm too, and"
		       " \"rope + kv copy\" only the rope)\n");
		if (kv_put_ms > 0.0)
			fprintf(stderr, "  %-16s %8.2f ms a row     (inside attention)\n",
				"kv cache write", kv_put_ms / bstage_rows);
		if (bmm_calls)
			fprintf(stderr, "  %-16s %lu calls: %.2f ms a row inside the NPU entry, "
			       "%.2f in its wrapper (staging included), %.2f on the CPU (%lu rows fell back)\n",
			       "matmul rows:", bmm_calls, bmm_entry_ms / bstage_rows,
			       bmm_wrap_ms / bstage_rows, bmm_fell_ms / bstage_rows,
			       bmm_fell_rows);
		if (battn_ms[0] + battn_ms[1] + battn_ms[2] > 0.0)
			fprintf(stderr, "  %-16s scores %.2f  softmax %.2f  values %.2f ms a row"
			       "  (the serial block arm's split)\n", "attention:",
			       battn_ms[0] / bstage_rows, battn_ms[1] / bstage_rows,
			       battn_ms[2] / bstage_rows);
		/*
		 * AND WHAT THE 60% INSIDE THE NPU ENTRY IS MADE OF, because
		 * "the matmuls" is not an answer anybody can act on.
		 *
		 * The entry packs the activation, submits, waits, and reads
		 * back; npudev has counted all four since the width work, and
		 * nothing outside bench_batch has ever printed them. A prompt
		 * that spends 5.3 ms a row here is either waiting for the
		 * hardware -- in which case the lever is the hardware -- or
		 * packing on the CPU, which is a different repair entirely.
		 * The remainder is printed beside them for the same reason the
		 * probe prints one: a breakdown that does not say what it
		 * failed to account for invites optimising the wrong third.
		 */
		if (bmm_calls && bmm_dev) {
			double pk, sb, fn, rd;

			/* reset = 0. npudev prints its own report AFTER
			 * this one and reads the same four counters; resetting
			 * here left it dividing by what was left over, and its
			 * "57 ms submitting and waiting" against a fence of
			 * 189 was the first sign. Two reports sharing a counter
			 * have to agree on who clears it, and the one that
			 * prints first is not automatically the owner. */
			charsiu_npu_batch_split(bmm_dev, &pk, &sb, &fn,
						&rd, 0);
			double ga, pc;
			/*
			 * THE FIFTH SEGMENT, which bench_batch has printed
			 * since it was written and this table never did. Qwen3
			 * left 0.36 ms a row unaccounted here against Llama's
			 * 0.04, and the difference is layer count: `prep` is
			 * per call -- batch_bufs, the output buffer, the byte
			 * of Y per n slice -- and 28 layers make more calls a
			 * row than 16. A residue with a known name should not
			 * be printed as a residue.
			 */
			double pr = charsiu_npu_batch_prep(bmm_dev, 0);
			/*
			 * THE SIXTH SEGMENT, AND int8 IS WHY IT NEEDED ONE.
			 *
			 * charsiu_npu_batch_scale has existed as long as the
			 * pool's own report, which has printed it all along;
			 * this table never asked for it, so the per channel
			 * tail multiply sat in `unaccounted`. That cost
			 * nothing while every board round ran int4, because
			 * grouped int4 SKIPS that branch -- its scale rides in
			 * with the slice -- and it is the one segment the two
			 * formats do not share. Round 143 put int8's TTFT 10
			 * to 26% behind int4's and this is the first place to
			 * look. Same lesson as `prep` one field to the left.
			 */
			double sc = charsiu_npu_batch_scale(bmm_dev, 0);

			fprintf(stderr, "  %-16s pack %.2f  submit %.2f  fence %.2f"
			       "  read %.2f  scale %.2f  prep %.2f"
			       "  unaccounted %.2f ms a row\n",
			       "of the entry:", pk / bstage_rows,
			       sb / bstage_rows, fn / bstage_rows,
			       rd / bstage_rows, sc / bstage_rows,
			       pr / bstage_rows,
			       (bmm_entry_ms - pk - sb - fn - rd - sc - pr)
			       / bstage_rows);
			/*
			 * THE FENCE BY WIDTH, INSIDE ONE RUN OF ONE MODEL.
			 *
			 * Dividing each model's MACs a row by its fence gives
			 * 0.72 TMAC/s on Llama (widest 8192), 0.37 on Qwen3
			 * (3072) and 0.20 on SmolLM2 (1536) -- which looks like
			 * a fixed per dispatch cost. Three models that differ
			 * in layer count, K and KV heads is not a measurement
			 * of that, and a rule fitted across models died today.
			 * Here the only thing that changes between rows is the
			 * width: Llama's k and v are 512, its q and o 2048, its
			 * gate, up and down 8192, same pass, same clock.
			 */
			{
				unsigned wd[8], wc[8], nw, wi;
				double wms[8], wg[8];

				nw = charsiu_npu_batch_fence_widths(bmm_dev, wd,
					wms, wg, wc, 8, 0);
				for (wi = 0; wi < nw; wi++)
					fprintf(stderr, "  %-16s n %5u  fence %7.1f ms"
					       " over %5u calls  %8.1f GMAC"
					       "  %5.2f TMAC/s\n",
					       wi ? "" : "of the fence:",
					       wd[wi], wms[wi], wc[wi], wg[wi],
					       wms[wi] > 0.0
					         ? wg[wi] / 1000.0
					           / (wms[wi] / 1000.0)
					         : 0.0);
			}
			charsiu_npu_batch_gather_split(bmm_dev, &ga, &pc, 0);
			fprintf(stderr, "  %-16s gather %.2f  packer %.2f  the rest"
			       " %.2f ms a row\n", "of the pack:",
			       ga / bstage_rows, pc / bstage_rows,
			       (pk - ga - pc) / bstage_rows);
			/*
			 * AND WHAT `packer` IS MADE OF, which has never been
			 * printed on this path.
			 *
			 * npudev.c has split it since 2026-09-04 and says why:
			 * "the fp16 packer moves the 160 KB a call takes in
			 * about 7 us. Whatever the other 790 us are -- the
			 * register streams emitted per slot, the two FINI
			 * ioctls a device, the copies -- this splits them, so
			 * the next round can say."
			 *
			 * The next round did not say, because
			 * charsiu_npu_batch_pack_split is reached only through
			 * charsiu_pool_report, which vision and whisper call
			 * and llama does not. So on gemma4 `packer` reads 1.35
			 * ms a row, 1.04 ms a CALL, against a conversion that
			 * costs 7 us -- and the other 99% has had a counter
			 * waiting for a reader for three days.
			 */
			{
				double em = 0.0, fi = 0.0;

				charsiu_npu_batch_pack_split(bmm_dev, &em,
							     &fi, 0);
				/*
				 * THESE SPLIT `the rest`, NOT `packer`.
				 * npudev's tpe starts AFTER bpackcall_us is
				 * banked, so emit and fini do not overlap the
				 * packer call at all -- and the board agrees to
				 * the hundredth: emit 0.07 + fini 0.31 = 0.38,
				 * which is `the rest` exactly. Printing
				 * `pc - em - fi` as "the packer itself" was a
				 * subtraction across disjoint intervals, and it
				 * was wrong for the ten minutes it existed.
				 */
				if (em > 0.0 || fi > 0.0)
					fprintf(stderr, "  %-16s emit %.2f  fini"
						" %.2f ms a row  (these two are"
						" `the rest` above)\n",
						"of that rest:",
						em / bstage_rows,
						fi / bstage_rows);
			}
			/*
			 * AND OF THE FENCE, when the probe was asked for.
			 * prep_bo waits and then invalidates the whole output
			 * buffer, so this row says how much of "fence" was the
			 * hardware and how much was cache maintenance the read
			 * back is usually blamed for. Silent when off: a zero
			 * here would read as "the invalidate is free", which is
			 * not what an unasked probe knows.
			 */
			{
				double iv, gib;
				unsigned nc;

				charsiu_npu_batch_fence_split(bmm_dev, &iv,
							      &gib, &nc, 0);
				if (nc)
					fprintf(stderr, "  %-16s invalidate %.2f  the "
					       "wait %.2f ms a row  (%.2f GiB "
					       "over %u preps, %.2f GB/s)\n",
					       "of the fence:",
					       iv / bstage_rows,
					       (fn - iv) / bstage_rows, gib, nc,
					       iv > 0.0 ? gib * 1073741824.0
							  / (iv * 1e6)
						        : 0.0);
			}
		}
	}
	if (!stage_tok)
		return;
	for (i = 0; i < ST_N; i++)
		tot += stage_ms[i];
	fprintf(stderr, "charsiu stages: %u tokens, %.1f ms a token\n",
	       stage_tok, tot / stage_tok);
	for (i = 0; i < ST_N; i++)
		fprintf(stderr, "  %-16s %8.2f ms a token   %5.1f%%\n", stage_name[i],
		       stage_ms[i] / stage_tok, 100.0 * stage_ms[i] / tot);
	fprintf(stderr, "  %-16s %8.2f ms a token          (inside the rows above)\n",
	       "quantising x", act_ms / stage_tok);
}

/* ---- the forward pass ---------------------------------------------------- */

/*
 * THE TWO INNER KERNELS OF ATTENTION, in one place, because two loops use
 * them: the token loop's attn_heads below, a row at a time, and the batched
 * prompt's attn_block, several rows a pass over the cache. Whatever they
 * compute they compute bit for bit the same in both, which is what lets the
 * batched prompt be checked against the token loop by text alone.
 */
static inline float attn_dot(const float *qh, const float *kt, uint32_t hd)
{
	float a = 0.0f;
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	/*
	 * OPT OUT ONLY. A dot product is a reduction and four lanes add it
	 * up in a different ORDER; that is a last bit, and a last bit moved a
	 * token on the host. It did not on the board in round 370, and it is
	 * the default since 372. CHARSIU_EXACT_ATTN goes back.
	 */
	if (fast_attn()) {
		float32x4_t a0 = vdupq_n_f32(0.0f);
		float32x4_t a1 = vdupq_n_f32(0.0f);

		for (; i + 8 <= hd; i += 8) {
			a0 = vfmaq_f32(a0, vld1q_f32(qh + i), vld1q_f32(kt + i));
			a1 = vfmaq_f32(a1, vld1q_f32(qh + i + 4),
				       vld1q_f32(kt + i + 4));
		}
		a = vaddvq_f32(vaddq_f32(a0, a1));
	}
#endif
	for (; i < hd; i++)
		a += qh[i] * kt[i];
	return a;
}

static inline void attn_axpy(float *out, float a, const float *vt, uint32_t hd)
{
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	/*
	 * Each i lands in its own accumulator, so there is no reduction and
	 * no order to change. The barrier keeps the multiply and the add
	 * separately rounded, which is what the scalar line below compiles to.
	 */
	if (!cpu_plain()) {
		float32x4_t av = vdupq_n_f32(a);

		for (; i + 4 <= hd; i += 4) {
			float32x4_t p = vmulq_f32(av, vld1q_f32(vt + i));

			__asm__("" : "+w"(p));
			vst1q_f32(out + i, vaddq_f32(vld1q_f32(out + i), p));
		}
	}
#endif
	for (; i < hd; i++)
		out[i] += a * vt[i];
}

/*
 * FOUR POSITIONS A PASS, THE SAME BITS. The serial block arm's split on the
 * board (phase 9, 2026-09-03) put the values loop at half of attention and
 * the scores at most of the rest: attn_axpy reads and writes `out` through L1
 * once per position, and attn_dot's two accumulator chains wait on fma
 * latency. These do four positions per pass -- one load and one store of
 * `out` for four, four independent dot chains sharing the q loads -- and
 * per element they perform exactly the operations of four single calls in
 * the same order: each product rounded once, each add rounded once, the
 * accumulators laid out as attn_dot lays them. So the token loop, which
 * keeps the single-position kernels, still agrees bit for bit.
 */
static inline void attn_dot4(const float *qh, const float *k0, const float *k1,
			     const float *k2, const float *k3, uint32_t hd,
			     float *o)
{
	float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (fast_attn()) {
		float32x4_t p0 = vdupq_n_f32(0.0f), q0 = vdupq_n_f32(0.0f);
		float32x4_t p1 = vdupq_n_f32(0.0f), q1 = vdupq_n_f32(0.0f);
		float32x4_t p2 = vdupq_n_f32(0.0f), q2 = vdupq_n_f32(0.0f);
		float32x4_t p3 = vdupq_n_f32(0.0f), q3 = vdupq_n_f32(0.0f);

		for (; i + 8 <= hd; i += 8) {
			float32x4_t qa = vld1q_f32(qh + i), qb = vld1q_f32(qh + i + 4);

			p0 = vfmaq_f32(p0, qa, vld1q_f32(k0 + i));
			q0 = vfmaq_f32(q0, qb, vld1q_f32(k0 + i + 4));
			p1 = vfmaq_f32(p1, qa, vld1q_f32(k1 + i));
			q1 = vfmaq_f32(q1, qb, vld1q_f32(k1 + i + 4));
			p2 = vfmaq_f32(p2, qa, vld1q_f32(k2 + i));
			q2 = vfmaq_f32(q2, qb, vld1q_f32(k2 + i + 4));
			p3 = vfmaq_f32(p3, qa, vld1q_f32(k3 + i));
			q3 = vfmaq_f32(q3, qb, vld1q_f32(k3 + i + 4));
		}
		a0 = vaddvq_f32(vaddq_f32(p0, q0));
		a1 = vaddvq_f32(vaddq_f32(p1, q1));
		a2 = vaddvq_f32(vaddq_f32(p2, q2));
		a3 = vaddvq_f32(vaddq_f32(p3, q3));
	}
#endif
	for (; i < hd; i++) {
		a0 += qh[i] * k0[i];
		a1 += qh[i] * k1[i];
		a2 += qh[i] * k2[i];
		a3 += qh[i] * k3[i];
	}
	o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
}

/*
 * EIGHT POSITIONS, AND IT IS BIT EXACT WITH THE FOUR WIDE FORM.
 *
 * The values half is 47% of attention on Llama and attention is 30% of a
 * prefilled row, and this loop is not FMA bound: per four output floats it does
 * four multiplies, four adds, four V loads and ONE LOAD AND STORE OF THE
 * OUTPUT. Widening the group halves that output traffic per multiply.
 *
 * AND IT CHANGES NO ARITHMETIC. The additions still happen in the order a0,
 * a1, a2 ... -- what goes away is a store and a reload of a float32 between the
 * fourth and the fifth, and a float32 that goes to memory and comes back is the
 * same float32. The multiplies keep the barrier that stops the compiler
 * contracting them into an fmla, for the same reason attn_axpy4 has it: an fmla
 * rounds once where this rounds twice, and the board has measured that
 * difference at 227529 elements in a million.
 *
 * CHARSIU_ATTN_AXPY8=0 is the control.
 */
static inline void attn_axpy8(float *out, const float *a, const float *v,
			      size_t kstride, uint32_t hd)
{
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (!cpu_plain()) {
		const float *v0 = v, *v1 = v + kstride, *v2 = v + 2 * kstride;
		const float *v3 = v + 3 * kstride, *v4 = v + 4 * kstride;
		const float *v5 = v + 5 * kstride, *v6 = v + 6 * kstride;
		const float *v7 = v + 7 * kstride;
		float32x4_t a0 = vdupq_n_f32(a[0]), a1 = vdupq_n_f32(a[1]);
		float32x4_t a2 = vdupq_n_f32(a[2]), a3 = vdupq_n_f32(a[3]);
		float32x4_t a4 = vdupq_n_f32(a[4]), a5 = vdupq_n_f32(a[5]);
		float32x4_t a6 = vdupq_n_f32(a[6]), a7 = vdupq_n_f32(a[7]);

		for (; i + 4 <= hd; i += 4) {
			float32x4_t o = vld1q_f32(out + i), p;

#define AX(A, V)                                        			p = vmulq_f32(A, vld1q_f32((V) + i)); 			__asm__("" : "+w"(p));                			o = vaddq_f32(o, p)
			AX(a0, v0); AX(a1, v1); AX(a2, v2); AX(a3, v3);
			AX(a4, v4); AX(a5, v5); AX(a6, v6); AX(a7, v7);
#undef AX
			vst1q_f32(out + i, o);
		}
	}
#endif
	for (; i < hd; i++) {
		float o = out[i];
		unsigned q;

		for (q = 0; q < 8; q++)
			o += a[q] * v[(size_t)q * kstride + i];
		out[i] = o;
	}
}

static int attn_axpy8_on(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_AXPY8");

		/* ON. Llama's attention 2.34 -> 2.16 and Qwen3's 8.13 ->
		 * 7.60, with both models' text md5 unchanged on the board and
		 * tests/axpy8 finding no shape out of 520 that differs in a
		 * bit. CHARSIU_ATTN_AXPY8=0 is the control. */
		v = e ? atoi(e) != 0 : 1;
	}
	return v;
}

static inline void attn_axpy4(float *out, const float *a, const float *v0,
			      const float *v1, const float *v2, const float *v3,
			      uint32_t hd)
{
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (!cpu_plain()) {
		float32x4_t a0 = vdupq_n_f32(a[0]), a1 = vdupq_n_f32(a[1]);
		float32x4_t a2 = vdupq_n_f32(a[2]), a3 = vdupq_n_f32(a[3]);

		for (; i + 4 <= hd; i += 4) {
			float32x4_t o = vld1q_f32(out + i), p;

			p = vmulq_f32(a0, vld1q_f32(v0 + i));
			__asm__("" : "+w"(p));
			o = vaddq_f32(o, p);
			p = vmulq_f32(a1, vld1q_f32(v1 + i));
			__asm__("" : "+w"(p));
			o = vaddq_f32(o, p);
			p = vmulq_f32(a2, vld1q_f32(v2 + i));
			__asm__("" : "+w"(p));
			o = vaddq_f32(o, p);
			p = vmulq_f32(a3, vld1q_f32(v3 + i));
			__asm__("" : "+w"(p));
			vst1q_f32(out + i, vaddq_f32(o, p));
		}
	}
#endif
	for (; i < hd; i++) {
		float o = out[i];

		o += a[0] * v0[i];
		o += a[1] * v1[i];
		o += a[2] * v2[i];
		o += a[3] * v3[i];
		out[i] = o;
	}
}

/*
 * ATTENTION, ONE RANGE OF HEADS AT A TIME.
 *
 * Each head reads the whole K and V cache but writes only its own hd floats of
 * xb and its own row of att, so the heads are independent and the split needs
 * no locking and changes no arithmetic: the sum over t inside a head keeps its
 * order, which is what would have moved the tokens.
 */
struct attn_job {
	struct llama_state *s;
	uint32_t l;
	int pos;
	/*
	 * The OLDEST position this layer may look at. 0 on a full layer, which
	 * is every layer of every architecture but gemma3's window ones.
	 */
	int t0;
	/*
	 * hd IS THIS LAYER'S HEAD AND hdmax IS THE CACHE'S STRIDE, and on
	 * gemma4 they differ: its window layers have a 256 long head and its
	 * full ones 512, while the KV cache is one allocation with one stride
	 * for all of them. Indexing the cache by the live head would make
	 * layer 4 read where layer 0 wrote.
	 */
	uint32_t hd, hdmax, kvdim, gqa, nkv;
	/*
	 * THE QUERY, EXPLICIT. attn_heads read s->q, which made the caller's
	 * job to have put this row's roped q there -- a per row scratch buffer
	 * the batched loop only filled by copying a row of s->bq into it and
	 * copying it back afterwards. With the rope done in place that copy is
	 * gone, and the query has to arrive as what it is: a pointer.
	 *
	 * Decode passes s->q and is unchanged.
	 */
	const float *q;
	float scale;
};

/*
 * ONE PASS OVER THE KV CACHE PER GROUP, NOT PER HEAD.
 *
 * This model has 32 query heads and 8 key/value heads, so four queries share
 * every kv row -- and the loop below used to walk the whole cache once for each
 * of them, reading every row four times. That was invisible at the sixty-odd
 * positions every round since 352 has run at, and round 372 made it visible:
 * at 384 tokens attention was 36.90 ms a token, 33% of the whole thing and the
 * largest single row in the table, against 4.53 ms at 64.
 *
 * It also grew 8.15x while the average position grew 5.27x. Superlinear is the
 * signature of falling out of cache: the kv cache is 4.6 MB at position 70 and
 * 25.6 MB at 390, so the redundant reads stop being free exactly when there
 * start to be a lot of them.
 *
 * Processing a group together reads each row once. The ARITHMETIC IS
 * UNTOUCHED: every head still sums over the same i in the same order and over
 * the same t in the same order, and only the interleaving changes, so this
 * cannot move a token.
 */
static void attn_heads(void *vj, uint64_t h0, uint64_t nh)
{
	const struct attn_job *j = vj;
	struct llama_state *s = j->s;
	uint32_t hd = j->hd, hdmax = j->hdmax, gqa = j->gqa, nkv = j->nkv;
	int pos = j->pos, t0 = j->t0;
	uint64_t h = h0, end = h0 + nh;
	const float *kbase, *vbase;
	size_t kstride;

	while (h < end) {
		uint32_t kvh = (uint32_t)h / gqa;
		/* the queries of this kv head that fall inside the range */
		uint64_t g0 = h, g1 = (uint64_t)(kvh + 1) * gqa;
		unsigned n, q;

		/*
		 * CHARSIU_ATTN_PERHEAD takes the group back down to one, which
		 * IS the old walk: dot loop, softmax, accumulate loop, per
		 * head, reading every kv row once for each of the four queries
		 * that share it. It is here so the round can measure this
		 * change rather than assume it -- the arithmetic is identical
		 * either way, so nothing else could tell them apart.
		 */
		if (attn_perhead())
			g1 = g0 + 1;
		if (g1 > end)
			g1 = end;

		/*
		 * ONE BRANCH A GROUP, NOT ONE A POSITION. Both layouts are a
		 * base and a stride; picking them here keeps the t loop free
		 * of the question.
		 */
		if (kv_posmajor()) {
			size_t b = (size_t)j->l * s->n_ctx * j->kvdim
				 + (size_t)kvh * hd;

			kbase = s->kcache + b;
			vbase = s->vcache + b;
			kstride = j->kvdim;
		} else {
			size_t b = (size_t)(j->l * nkv + kvh) * s->n_ctx
				 * hdmax;

			kbase = s->kcache + b;
			vbase = s->vcache + b;
			kstride = hdmax;
		}
		n = (unsigned)(g1 - g0);
		h = g1;

		for (int t = t0; t <= pos; t++) {
			const float *kt = kbase + (size_t)t * kstride;

			for (q = 0; q < n; q++) {
				const float *qh = j->q + (g0 + q) * hd;

				s->att[(size_t)(g0 + q) * s->n_ctx + t] =
					attn_dot(qh, kt, hd) * j->scale;
			}
		}

		for (q = 0; q < n; q++) {
			/*
			 * SOFTMAX OVER THE WINDOW, not over the cache. The
			 * positions before t0 were never scored, so including
			 * them would normalise against whatever the buffer
			 * happens to hold from an earlier token.
			 */
			softmax(s->att + (size_t)(g0 + q) * s->n_ctx + t0,
				pos + 1 - t0);
			memset(s->xb + (g0 + q) * hd, 0, hd * sizeof(float));
		}

		for (int t = t0; t <= pos; t++) {
			const float *vt = vbase + (size_t)t * kstride;

			for (q = 0; q < n; q++) {
				attn_axpy(s->xb + (g0 + q) * hd,
					  s->att[(size_t)(g0 + q) * s->n_ctx + t],
					  vt, hd);
			}
		}
	}
}

/*
 * ---- THE GROUPED DECODE KERNEL: CHARSIU_ATTN_GQA, AND CHARSIU_KV16 ----
 *
 * WHAT attn_heads COSTS, AND WHY IT IS NOT THE BYTES. On the CM5, Qwen3-0.6B,
 * decode attention is 77 ms a token at 1480 positions, 63% of the token, over a
 * float cache of 229 kB a position: 4.4 GB/s, several times under what the
 * board's memory gives. attn_heads already reads each kv row once per GROUP
 * (the paragraph above it), so the shortfall is not repeated reads. It is the
 * shape of the two inner calls. attn_dot is one position against one query in
 * two accumulator chains, so it waits on the fma latency sixteen times a
 * position; attn_axpy loads and stores the whole output row for every
 * position. Both are the forms attn_block_heads already replaced for the
 * batched prompt with attn_dot4 and attn_axpy8 -- four positions a pass, eight
 * positions per load and store of the output -- and decode never got them.
 *
 * SO THIS IS THOSE KERNELS, PLUS THE GROUP. For one kv head it takes every
 * query that reads it (the gqa heads of a decode row; the gqa heads of every
 * row of a speculative verify pass, m <= 8) and walks K once in blocks of four
 * positions and V once in blocks of eight, with the two heads of one row going
 * through pair kernels that share each K and V load between them.
 *
 * AND IT IS BIT IDENTICAL TO attn_heads, not close to it. Per (query,
 * position) the score is attn_dot's arithmetic exactly: the same two lane
 * accumulators split at i % 8 < 4, the same horizontal add, the same scalar
 * tail, the same `* scale` afterwards. The softmax is softmax() over the same
 * window. The output is o += round(p * v) in ascending t, separately rounded,
 * which is attn_axpy's arithmetic and attn_axpy8's. Only the issue order of
 * independent operations moves. tests/dattn_exact.c compares the two kernels
 * bit for bit over head sizes, group sizes, lengths, windows and verify rows.
 *
 * CHARSIU_KV16 IS THE SAME KERNEL READING HALVES. The blocks of four K rows and
 * eight V rows are widened to fp32 into a stack scratch that stays in L1 and
 * then go through the same arithmetic, so a half cache gives exactly what the
 * float kernel gives on a float cache whose values were rounded through fp16
 * -- which is what tests/dattn_exact.c checks for that arm, and is why the
 * only question CHARSIU_KV16 asks the board is the rounding's perplexity.
 *
 * WHY A SECOND CACHE AND NOT THE NPU's fp16 MIRROR (struct attn_npu). Four
 * reasons, each enough:
 *   1. it exists only when CHARSIU_ATTN_NPU took the prompt on an NPU build,
 *      and the decode attention has to work on every run;
 *   2. it is in the hardware's weight tiling, and the V surface is TRANSPOSED
 *      (a position is one element of each of head_dim output channels, in
 *      groups of 16 channels by a k group of positions) with a reduction extent
 *      that moves on the doubling ladder and repacks;
 *   3. decode was deliberately taken OFF it: appending to it every token was
 *      priced on the board at 24.63 -> 20.84 tok/s on Qwen3, and
 *      attn_npu_catchup fills the hole lazily on the next batched layer. Reading
 *      it from decode would put that append back, plus a whole buffer object
 *      marked dirty for the next sync, every token;
 *   4. it is a DRM buffer object whose CPU mapping attribute nothing in this
 *      tree has measured, and a cache read through a write combined mapping
 *      would be many times slower than the float cache it replaces.
 * The price of the second cache is memory, +50% of the KV (see
 * llama_state_new). The float cache stays, because the batched prompt, the
 * mirror's catch-up and the KV_BITS simulations read it.
 */
#define GQA_HDMAX 512    /* gemma4's full layers; a larger head falls back */
#define GQA_QMAX 16      /* queries a pass over one kv head's cache */

static inline uint16_t kv16_f2h(float f)
{
	/*
	 * ROUND TO NEAREST EVEN, subnormals kept: what FCVTN does under the
	 * FPCR Linux gives a process, so the CHARSIU_NO_NEON build stores the
	 * same bits as the vector one (tests/dattn_exact.c checks the two
	 * against each other). charsiu_f2h TRUNCATES and is the NPU's packer;
	 * it is not reused here on purpose.
	 */
	uint32_t u, sign;
	uint16_t o;

	memcpy(&u, &f, 4);
	sign = u & 0x80000000u;
	u ^= sign;
	if (u >= 0x47800000u) {                 /* >= 65536, inf, nan */
		o = u > 0x7f800000u ? 0x7e00 : 0x7c00;
	} else if (u < 0x38800000u) {           /* a half subnormal or 0 */
		float t;

		memcpy(&t, &u, 4);
		t += 0.5f;
		memcpy(&u, &t, 4);
		o = (uint16_t)(u - 0x3f000000u);
	} else {
		uint32_t odd = (u >> 13) & 1u;

		u += 0xc8000fffu;                   /* rebias, and half an ulp */
		u += odd;
		o = (uint16_t)(u >> 13);
	}
	return (uint16_t)(o | (sign >> 16));
}

static inline float kv16_h2f(uint16_t h)
{
	uint32_t u = (uint32_t)(h & 0x7fff) << 13, e = u & 0x0f800000u;
	float f;

	u += 0x38000000u;
	if (e == 0x0f800000u) {
		u += 0x38000000u;                   /* inf, nan */
	} else if (e == 0) {
		float m;
		uint32_t mu = 0x38800000u;

		u += 0x00800000u;
		memcpy(&f, &u, 4);
		memcpy(&m, &mu, 4);
		f -= m;
		memcpy(&u, &f, 4);
	}
	u |= (uint32_t)(h & 0x8000) << 16;
	memcpy(&f, &u, 4);
	return f;
}

static void kv16_put(uint16_t *d, const float *x, uint32_t n)
{
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	for (; i + 4 <= n; i += 4)
		vst1_u16(d + i, vreinterpret_u16_f16(
				 vcvt_f16_f32(vld1q_f32(x + i))));
#endif
	for (; i < n; i++)
		d[i] = kv16_f2h(x[i]);
}

static void kv16_get(float *d, const uint16_t *x, uint32_t n)
{
	uint32_t i = 0;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	for (; i + 8 <= n; i += 8) {
		float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(x + i));

		vst1q_f32(d + i, vcvt_f32_f16(vget_low_f16(h)));
		vst1q_f32(d + i + 4, vcvt_high_f32_f16(h));
	}
#endif
	for (; i < n; i++)
		d[i] = kv16_h2f(x[i]);
}

/*
 * attn_dot4 FOR TWO QUERIES, the K loads shared. Per (query, position) the
 * same operations in the same order as attn_dot4, and so as attn_dot.
 */
static inline void attn_dot4x2(const float *qa, const float *qb,
			       const float *k0, const float *k1,
			       const float *k2, const float *k3, uint32_t hd,
			       float *oa, float *ob)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (fast_attn()) {
		float32x4_t a0 = vdupq_n_f32(0.0f), a0h = vdupq_n_f32(0.0f);
		float32x4_t a1 = vdupq_n_f32(0.0f), a1h = vdupq_n_f32(0.0f);
		float32x4_t a2 = vdupq_n_f32(0.0f), a2h = vdupq_n_f32(0.0f);
		float32x4_t a3 = vdupq_n_f32(0.0f), a3h = vdupq_n_f32(0.0f);
		float32x4_t b0 = vdupq_n_f32(0.0f), b0h = vdupq_n_f32(0.0f);
		float32x4_t b1 = vdupq_n_f32(0.0f), b1h = vdupq_n_f32(0.0f);
		float32x4_t b2 = vdupq_n_f32(0.0f), b2h = vdupq_n_f32(0.0f);
		float32x4_t b3 = vdupq_n_f32(0.0f), b3h = vdupq_n_f32(0.0f);
		float s[8];
		uint32_t i = 0;

		for (; i + 8 <= hd; i += 8) {
			float32x4_t xa = vld1q_f32(qa + i), xah = vld1q_f32(qa + i + 4);
			float32x4_t xb = vld1q_f32(qb + i), xbh = vld1q_f32(qb + i + 4);
			float32x4_t k, kh;

			k = vld1q_f32(k0 + i); kh = vld1q_f32(k0 + i + 4);
			a0 = vfmaq_f32(a0, xa, k); a0h = vfmaq_f32(a0h, xah, kh);
			b0 = vfmaq_f32(b0, xb, k); b0h = vfmaq_f32(b0h, xbh, kh);
			k = vld1q_f32(k1 + i); kh = vld1q_f32(k1 + i + 4);
			a1 = vfmaq_f32(a1, xa, k); a1h = vfmaq_f32(a1h, xah, kh);
			b1 = vfmaq_f32(b1, xb, k); b1h = vfmaq_f32(b1h, xbh, kh);
			k = vld1q_f32(k2 + i); kh = vld1q_f32(k2 + i + 4);
			a2 = vfmaq_f32(a2, xa, k); a2h = vfmaq_f32(a2h, xah, kh);
			b2 = vfmaq_f32(b2, xb, k); b2h = vfmaq_f32(b2h, xbh, kh);
			k = vld1q_f32(k3 + i); kh = vld1q_f32(k3 + i + 4);
			a3 = vfmaq_f32(a3, xa, k); a3h = vfmaq_f32(a3h, xah, kh);
			b3 = vfmaq_f32(b3, xb, k); b3h = vfmaq_f32(b3h, xbh, kh);
		}
		s[0] = vaddvq_f32(vaddq_f32(a0, a0h));
		s[1] = vaddvq_f32(vaddq_f32(a1, a1h));
		s[2] = vaddvq_f32(vaddq_f32(a2, a2h));
		s[3] = vaddvq_f32(vaddq_f32(a3, a3h));
		s[4] = vaddvq_f32(vaddq_f32(b0, b0h));
		s[5] = vaddvq_f32(vaddq_f32(b1, b1h));
		s[6] = vaddvq_f32(vaddq_f32(b2, b2h));
		s[7] = vaddvq_f32(vaddq_f32(b3, b3h));
		for (; i < hd; i++) {
			s[0] += qa[i] * k0[i];
			s[1] += qa[i] * k1[i];
			s[2] += qa[i] * k2[i];
			s[3] += qa[i] * k3[i];
			s[4] += qb[i] * k0[i];
			s[5] += qb[i] * k1[i];
			s[6] += qb[i] * k2[i];
			s[7] += qb[i] * k3[i];
		}
		memcpy(oa, s, 4 * sizeof(float));
		memcpy(ob, s + 4, 4 * sizeof(float));
		return;
	}
#endif
	attn_dot4(qa, k0, k1, k2, k3, hd, oa);
	attn_dot4(qb, k0, k1, k2, k3, hd, ob);
}

/*
 * attn_axpy8 FOR TWO OUTPUTS, the V loads shared. Each output element still
 * takes its eight products in ascending t, each multiply and add separately
 * rounded, the barrier keeping the compiler from fusing them.
 */
static inline void attn_axpy8x2(float *oa, float *ob, const float *pa,
				const float *pb, const float *v,
				size_t vstride, uint32_t hd)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (!cpu_plain()) {
		float32x4_t wa[8], wb[8];
		uint32_t i = 0;
		unsigned q;

		for (q = 0; q < 8; q++) {
			wa[q] = vdupq_n_f32(pa[q]);
			wb[q] = vdupq_n_f32(pb[q]);
		}
		for (; i + 4 <= hd; i += 4) {
			float32x4_t xa = vld1q_f32(oa + i), xb = vld1q_f32(ob + i);

			for (q = 0; q < 8; q++) {
				float32x4_t vv = vld1q_f32(v + q * vstride + i);
				float32x4_t ta = vmulq_f32(wa[q], vv);
				float32x4_t tb = vmulq_f32(wb[q], vv);

				__asm__("" : "+w"(ta), "+w"(tb));
				xa = vaddq_f32(xa, ta);
				xb = vaddq_f32(xb, tb);
			}
			vst1q_f32(oa + i, xa);
			vst1q_f32(ob + i, xb);
		}
		for (; i < hd; i++) {
			float x = oa[i], y = ob[i];

			for (q = 0; q < 8; q++) {
				x += pa[q] * v[q * vstride + i];
				y += pb[q] * v[q * vstride + i];
			}
			oa[i] = x;
			ob[i] = y;
		}
		return;
	}
#endif
	attn_axpy8(oa, pa, v, vstride, hd);
	attn_axpy8(ob, pb, v, vstride, hd);
}

/*
 * THE SAME TWO PAIR KERNELS READING HALVES, widened in registers.
 *
 * Widening a block into a scratch first and then running the float kernels
 * on it was the first version, and on the desk it was SLOWER than the float
 * cache it halves (0.85x at 512 positions): every element was stored to L1
 * and loaded back once per query on top of the conversion. Here each 8 halves
 * are loaded once and widened once into two registers that both queries use.
 * The widening is exact, so the arithmetic after it is the float kernels'
 * to the bit and tests/dattn_exact.c holds the two together. Only the full
 * blocks come here; a block a query only partly sees still goes through the
 * scratch and the single position kernels.
 */
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
static inline void h8(const uint16_t *p, float32x4_t *lo, float32x4_t *hi)
{
	float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p));

	*lo = vcvt_f32_f16(vget_low_f16(h));
	*hi = vcvt_high_f32_f16(h);
}
#endif

/*
 * G IS 1 OR 2 AND ALWAYS A CONSTANT AT THE CALL, so the loops over it unroll
 * and the accumulators stay in registers: a single query (an odd group, or a
 * model with no GQA) does not pay for a second one it would throw away.
 */
static inline __attribute__((always_inline)) void
attn_dot4_hg(const float *const *qs, unsigned G, const uint16_t *k0,
	     size_t ks, uint32_t hd, float *const *os)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (fast_attn() && hd % 8 == 0) {
		float32x4_t lo[2][4], hi[2][4];
		uint32_t i;
		unsigned r, g;

		for (g = 0; g < G; g++)
			for (r = 0; r < 4; r++)
				lo[g][r] = hi[g][r] = vdupq_n_f32(0.0f);
		for (i = 0; i < hd; i += 8) {
			float32x4_t xl[2], xh[2];

			for (g = 0; g < G; g++) {
				xl[g] = vld1q_f32(qs[g] + i);
				xh[g] = vld1q_f32(qs[g] + i + 4);
			}
			for (r = 0; r < 4; r++) {
				float32x4_t k, kh;

				h8(k0 + r * ks + i, &k, &kh);
				for (g = 0; g < G; g++) {
					lo[g][r] = vfmaq_f32(lo[g][r], xl[g], k);
					hi[g][r] = vfmaq_f32(hi[g][r], xh[g], kh);
				}
			}
		}
		for (g = 0; g < G; g++)
			for (r = 0; r < 4; r++)
				os[g][r] = vaddvq_f32(vaddq_f32(lo[g][r],
								hi[g][r]));
		return;
	}
#endif
	{
		float buf[4 * GQA_HDMAX];
		unsigned r, g;

		for (r = 0; r < 4; r++)
			kv16_get(buf + r * hd, k0 + r * ks, hd);
		for (g = 0; g < G; g++)
			attn_dot4(qs[g], buf, buf + hd, buf + 2 * hd,
				  buf + 3 * hd, hd, os[g]);
	}
}

static inline __attribute__((always_inline)) void
attn_axpy8_hg(float *const *os, const float *const *ps, unsigned G,
	      const uint16_t *v, size_t vs, uint32_t hd)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (!cpu_plain() && hd % 8 == 0) {
		uint32_t i;
		unsigned q, g;
		int fused = dattn_fma_on();

		for (i = 0; i < hd; i += 8) {
			float32x4_t xl[2], xh[2];

			for (g = 0; g < G; g++) {
				xl[g] = vld1q_f32(os[g] + i);
				xh[g] = vld1q_f32(os[g] + i + 4);
			}
			for (q = 0; q < 8; q++) {
				float32x4_t vl, vh;

				h8(v + q * vs + i, &vl, &vh);
				for (g = 0; g < G; g++) {
					float32x4_t t0, t1;

					if (fused) {
						xl[g] = vfmaq_n_f32(xl[g], vl, ps[g][q]);
						xh[g] = vfmaq_n_f32(xh[g], vh, ps[g][q]);
						continue;
					}
					t0 = vmulq_n_f32(vl, ps[g][q]);
					t1 = vmulq_n_f32(vh, ps[g][q]);
					__asm__("" : "+w"(t0), "+w"(t1));
					xl[g] = vaddq_f32(xl[g], t0);
					xh[g] = vaddq_f32(xh[g], t1);
				}
			}
			for (g = 0; g < G; g++) {
				vst1q_f32(os[g] + i, xl[g]);
				vst1q_f32(os[g] + i + 4, xh[g]);
			}
		}
		return;
	}
#endif
	{
		float buf[8 * GQA_HDMAX];
		unsigned r, g;

		for (r = 0; r < 8; r++)
			kv16_get(buf + r * hd, v + r * vs, hd);
		for (g = 0; g < G; g++)
			attn_axpy8(os[g], ps[g], buf, hd, hd);
	}
}

/*
 * FOUR QUERIES OF ONE KV HEAD, THE HALVES WIDENED ONCE FOR ALL FOUR.
 *
 * A group of four (Qwen3-4B: 32 query heads on 8 kv heads) used to take the
 * "more than one pair" road in attn_gqa_group: every block of halves widened
 * into an L1 scratch, then two pairs running the float kernels on it. On the
 * desk (tools/dattn_bench -L 36 -G 4) that made the half cache SLOWER than the
 * float cache it halves at 3864 positions, and on the TaishanPi 4M the 4B's
 * decode attention costs about 2.2x the 0.6B's per position and layer (r483
 * against r503) for the same kv bytes: the work went up with the queries, so
 * the scratch round trip, not the memory, was what it waited on.
 *
 * Here each eight halves are loaded and widened once into two registers that
 * all four queries read. The scores go two positions at a time, because four
 * queries by four positions by two lane accumulators is 32 registers, every
 * one the machine has; two positions is 16 plus the K and q registers.
 * Per (query, position) the arithmetic is attn_dot's exactly -- the same two
 * accumulators split at i % 8 < 4, the same fused multiply-adds in ascending
 * i, the same horizontal add -- so tests/dattn_exact.c holds it to the bit.
 * The values keep eight outputs a query in registers over the block's eight
 * positions, each product rounded and then added (the barrier is the asm: an
 * asm result cannot be contracted into an fmla), in ascending t: attn_axpy8's
 * arithmetic, attn_axpy's order. hd % 8 == 0 only; the caller checks.
 *
 * THE UNROLL PRAGMAS ARE LOAD BEARING. Without them GCC -O2 kept the
 * accumulator arrays on the stack and the first version ran at half the speed
 * of the road it replaces (desk, the same bench); with them every one is a
 * register and it runs 1.4-1.7x faster than that road.
 *
 * CHARSIU_ATTN_QUAD=0 is the old road (pairs over the scratch), for an A/B.
 */
static int attn_quad_v = -1;    /* file scope: tools/dattn_bench flips it */

static int attn_quad_on(void)
{
	if (attn_quad_v < 0)
		attn_quad_v = charsiu_env_flag("CHARSIU_ATTN_QUAD", 1);
	return attn_quad_v;
}

/*
 * CHARSIU_DATTN_FMA=1 (NOT EXACT, default off): the grouped decode kernel's
 * values over the half cache as one fused multiply-add a product, the decode
 * twin of CHARSIU_ATTN_PV_FMA (which only the batched prompt's tiles take);
 * both attn_axpy8_hq and the pair kernel attn_axpy8_hg (a group of one or two)
 * take it, the scalar fallbacks do not. The outputs move by about an ulp of
 * fp32; what it buys is one FP operation a product instead of two on the half
 * of the kernel that is all FP issue.
 */
static int dattn_fma_v = -1;

static int dattn_fma_on(void)
{
	if (dattn_fma_v < 0)
		dattn_fma_v = charsiu_env_flag("CHARSIU_DATTN_FMA", 0);
	return dattn_fma_v;
}

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
static inline __attribute__((always_inline)) void
attn_dot2_hq(const float *const *qs, const uint16_t *k0, size_t ks,
	     uint32_t hd, float *const *os, unsigned r0)
{
	float32x4_t lo[4][2], hi[4][2];
	uint32_t i;
	unsigned g, r;

	_Pragma("GCC unroll 4")
	for (g = 0; g < 4; g++)
		_Pragma("GCC unroll 2")
		for (r = 0; r < 2; r++)
			lo[g][r] = hi[g][r] = vdupq_n_f32(0.0f);
	for (i = 0; i < hd; i += 8) {
		float32x4_t ka, kah, kb, kbh;

		h8(k0 + i, &ka, &kah);
		h8(k0 + ks + i, &kb, &kbh);
		_Pragma("GCC unroll 4")
		for (g = 0; g < 4; g++) {
			float32x4_t xl = vld1q_f32(qs[g] + i);
			float32x4_t xh = vld1q_f32(qs[g] + i + 4);

			lo[g][0] = vfmaq_f32(lo[g][0], xl, ka);
			hi[g][0] = vfmaq_f32(hi[g][0], xh, kah);
			lo[g][1] = vfmaq_f32(lo[g][1], xl, kb);
			hi[g][1] = vfmaq_f32(hi[g][1], xh, kbh);
		}
	}
	_Pragma("GCC unroll 4")
	for (g = 0; g < 4; g++)
		_Pragma("GCC unroll 2")
		for (r = 0; r < 2; r++)
			os[g][r0 + r] = vaddvq_f32(vaddq_f32(lo[g][r], hi[g][r]));
}

#define QPV_MUL(P, X, W, L)						\
	__asm__("fmul %0.4s, %1.4s, %2.s[" #L "]" : "=w"(P) : "w"(X), "w"(W))
#define QPV_FMA(O, X, W, L)						\
	__asm__("fmla %0.4s, %1.4s, %2.s[" #L "]" : "+w"(O) : "w"(X), "w"(W))

static inline __attribute__((always_inline)) void
attn_axpy8_hq(float *const *os, const float *const *ps, const uint16_t *v,
	      size_t vs, uint32_t hd, int fused)
{
	uint32_t i;
	unsigned g, q;

	for (i = 0; i < hd; i += 8) {
		float32x4_t xl[4], xh[4];

		_Pragma("GCC unroll 4")
		for (g = 0; g < 4; g++) {
			xl[g] = vld1q_f32(os[g] + i);
			xh[g] = vld1q_f32(os[g] + i + 4);
		}
		_Pragma("GCC unroll 2")
		for (q = 0; q < 8; q += 4) {
			float32x4_t w[4];

			_Pragma("GCC unroll 4")
			for (g = 0; g < 4; g++)
				w[g] = vld1q_f32(ps[g] + q);
#define QPV(L)								\
			{						\
				float32x4_t vl, vh;			\
									\
				h8(v + (q + L) * vs + i, &vl, &vh);	\
				_Pragma("GCC unroll 4")		\
				for (g = 0; g < 4; g++) {		\
					float32x4_t t0, t1;		\
									\
					if (fused) {			\
						QPV_FMA(xl[g], vl, w[g], L); \
						QPV_FMA(xh[g], vh, w[g], L); \
						continue;		\
					}				\
					QPV_MUL(t0, vl, w[g], L);	\
					QPV_MUL(t1, vh, w[g], L);	\
					xl[g] = vaddq_f32(xl[g], t0);	\
					xh[g] = vaddq_f32(xh[g], t1);	\
				}					\
			}
			QPV(0) QPV(1) QPV(2) QPV(3)
#undef QPV
		}
		_Pragma("GCC unroll 4")
		for (g = 0; g < 4; g++) {
			vst1q_f32(os[g] + i, xl[g]);
			vst1q_f32(os[g] + i + 4, xh[g]);
		}
	}
}
#undef QPV_MUL
#undef QPV_FMA
#endif

/* one query of a group: where it reads, where it writes, what it may see */
struct gqa_q {
	const float *q;   /* hd floats, roped */
	float *sc;        /* its scores, indexed by ABSOLUTE position */
	float *out;       /* hd floats */
	int tlo, pos;     /* the window, inclusive at both ends */
};

/* the next query shares this one's window, so the pair kernels may take both */
static inline int gqa_paired(const struct gqa_q *Q, unsigned i, unsigned nq)
{
	return i + 1 < nq && Q[i + 1].tlo == Q[i].tlo
	    && Q[i + 1].pos == Q[i].pos;
}

/*
 * EVERY QUERY OF ONE KV HEAD, ONE PASS OVER ITS K AND ONE OVER ITS V.
 *
 * kf/vf is the float cache of this kv head at position 0, or kh/vh the half
 * one; exactly one pair is non NULL. ks is the stride between two positions
 * in whichever it is. The blocks are aligned on the lowest position any query
 * sees; a block a query only partly sees goes position by position through
 * attn_dot and attn_axpy, which is not a different answer (see attn_block_heads,
 * which makes the same split).
 */
/*
 * CHARSIU_ATTN_PF=N: prefetch the float cache N positions ahead of the K and
 * V walks of the grouped decode kernel (0, the default, is off). The two
 * walks are sequential streams, but a single A72 thread reached 3.6 GB/s on
 * them against 8.6 for a bare reader, and four threads 5.8 against ~11: the
 * loop is waiting on the line it is about to use. A prefetch reads nothing
 * the kernel does not read and changes no arithmetic.
 *
 * MEASURED SLOWER, so off: 16 positions ahead took Qwen3-0.6B's attention
 * from 6.27 to 6.92 ms a token in both rounds. The hardware prefetcher was
 * already on these streams; the software one only adds issue slots.
 */
static int attn_pf_rows(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_PF");

		v = e && *e ? atoi(e) : 0;
		if (v < 0)
			v = 0;
	}
	return v;
}

static inline void attn_pf(const float *base, size_t ks, int t0, int nt,
			   int tmax, uint32_t hd)
{
	for (int t = t0; t < t0 + nt && t <= tmax; t++) {
		const char *p = (const char *)(base + (size_t)t * ks);

		for (uint32_t o = 0; o < hd * 4u; o += 64)
			__builtin_prefetch(p + o, 0, 3);
	}
}

static void attn_gqa_group(const struct gqa_q *Q, unsigned nq,
			   const float *kf, const float *vf,
			   const uint16_t *kh, const uint16_t *vh, size_t ks,
			   uint32_t hd, float scale)
{
	float buf[8 * GQA_HDMAX];
	int tmin = Q[0].tlo, tmax = Q[0].pos;
	unsigned i;
	/*
	 * WIDEN IN REGISTERS FOR ONE PAIR, INTO L1 FOR MORE. In registers
	 * each half is widened once per pair that reads it, which is once for
	 * a decode row and six times for a six row verify pass -- and on the
	 * desk that made the verify pass 0.55x of the float kernel. With more
	 * than one pair the block is widened once into buf and every pair runs
	 * the float kernels on it. Either way is exact; this is only cost.
	 */
	int inreg = nq <= 2;
	int pf = kf ? attn_pf_rows() : 0;
	/*
	 * FOUR QUERIES ON ONE WINDOW over the half cache (a decode row of a
	 * group of four): attn_dot2_hq and attn_axpy8_hq take every full
	 * block, in registers; a partial block goes the in-register road's
	 * per-query way below.
	 */
	int quad = 0;

	for (i = 1; i < nq; i++) {
		if (Q[i].tlo < tmin)
			tmin = Q[i].tlo;
		if (Q[i].pos > tmax)
			tmax = Q[i].pos;
	}
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (kh && nq == 4 && hd % 8 == 0 && fast_attn() && !cpu_plain()
	    && attn_quad_on() && gqa_paired(Q, 0, 4) && gqa_paired(Q, 1, 4)
	    && gqa_paired(Q, 2, 4)) {
		quad = 1;
		inreg = 1;
	}
#endif

	if (pf)
		attn_pf(kf, ks, tmin, pf, tmax, hd);
	for (int t = tmin; t <= tmax; t += 4) {
		int nt = tmax - t + 1 < 4 ? tmax - t + 1 : 4;
		const uint16_t *kb = kh ? kh + (size_t)t * ks : NULL;
		const float *k[4];
		int r, conv = 0;

		if (pf)
			attn_pf(kf, ks, t + pf, 4, tmax, hd);

		if (kb && !inreg) {
			for (r = 0; r < nt; r++)
				kv16_get(buf + (size_t)r * hd,
					 kb + (size_t)r * ks, hd);
			kb = NULL;
			conv = 1;
		}

		for (r = 0; r < 4; r++)
			k[r] = kf ? kf + (size_t)(t + (r < nt ? r : 0)) * ks
				  : buf + (size_t)(r < nt ? r : 0) * hd;
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		if (quad && nt == 4 && t >= Q[0].tlo && t + 3 <= Q[0].pos) {
			const float *qs[4] = { Q[0].q, Q[1].q, Q[2].q, Q[3].q };
			float o[4][4];
			float *os[4] = { o[0], o[1], o[2], o[3] };

			attn_dot2_hq(qs, kb, ks, hd, os, 0);
			attn_dot2_hq(qs, kb + 2 * ks, ks, hd, os, 2);
			for (i = 0; i < 4; i++)
				for (r = 0; r < 4; r++)
					Q[i].sc[t + r] = o[i][r] * scale;
			continue;
		}
#endif
		for (i = 0; i < nq; i++) {
			const struct gqa_q *a = &Q[i];

			if (nt == 4 && t >= a->tlo && t + 3 <= a->pos) {
				float o[4], p[4];
				int two = gqa_paired(Q, i, nq);
				const struct gqa_q *b = two ? &Q[i + 1] : a;

				if (kb) {
					const float *qs[2] = { a->q, b->q };
					float *os[2] = { o, p };

					if (two)
						attn_dot4_hg(qs, 2, kb, ks, hd, os);
					else
						attn_dot4_hg(qs, 1, kb, ks, hd, os);
				} else if (two) {
					attn_dot4x2(a->q, b->q, k[0], k[1],
						    k[2], k[3], hd, o, p);
				} else {
					attn_dot4(a->q, k[0], k[1], k[2], k[3],
						  hd, o);
				}
				for (r = 0; r < 4; r++)
					a->sc[t + r] = o[r] * scale;
				if (two) {
					for (r = 0; r < 4; r++)
						b->sc[t + r] = p[r] * scale;
					i++;
				}
				continue;
			}
			/* a partial block: the halves widened once, here */
			if (kb && !conv) {
				for (r = 0; r < nt; r++)
					kv16_get(buf + (size_t)r * hd,
						 kb + (size_t)r * ks, hd);
				conv = 1;
			}
			for (r = 0; r < nt; r++)
				if (t + r >= a->tlo && t + r <= a->pos)
					a->sc[t + r] =
						attn_dot(a->q, k[r], hd) * scale;
		}
	}

	if (pf && vf)
		attn_pf(vf, ks, tmin, pf, tmax, hd);
	for (i = 0; i < nq; i++) {
		softmax(Q[i].sc + Q[i].tlo, Q[i].pos + 1 - Q[i].tlo);
		memset(Q[i].out, 0, hd * sizeof(float));
	}

	for (int t = tmin; t <= tmax; t += 8) {
		int nt = tmax - t + 1 < 8 ? tmax - t + 1 : 8;
		const uint16_t *vb = vh ? vh + (size_t)t * ks : NULL;
		const float *v = vf ? vf + (size_t)t * ks : buf;
		size_t vs = vf ? ks : hd;
		int r, conv = 0;

		if (pf && vf)
			attn_pf(vf, ks, t + pf, 8, tmax, hd);

		if (vb && !inreg) {
			for (r = 0; r < nt; r++)
				kv16_get(buf + (size_t)r * hd,
					 vb + (size_t)r * ks, hd);
			vb = NULL;
			conv = 1;
		}
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		if (quad && nt == 8 && t >= Q[0].tlo && t + 7 <= Q[0].pos) {
			float *os[4] = { Q[0].out, Q[1].out, Q[2].out,
					 Q[3].out };
			const float *ps[4] = { Q[0].sc + t, Q[1].sc + t,
					       Q[2].sc + t, Q[3].sc + t };

			if (dattn_fma_on())
				attn_axpy8_hq(os, ps, vb, ks, hd, 1);
			else
				attn_axpy8_hq(os, ps, vb, ks, hd, 0);
			continue;
		}
#endif

		for (i = 0; i < nq; i++) {
			const struct gqa_q *a = &Q[i];

			if (nt == 8 && t >= a->tlo && t + 7 <= a->pos) {
				int two = gqa_paired(Q, i, nq);
				const struct gqa_q *b = two ? &Q[i + 1] : a;

				if (vb) {
					float *os[2] = { a->out, b->out };
					const float *ps[2] = { a->sc + t,
							       b->sc + t };

					if (two)
						attn_axpy8_hg(os, ps, 2, vb, ks, hd);
					else
						attn_axpy8_hg(os, ps, 1, vb, ks, hd);
				} else if (two) {
					attn_axpy8x2(a->out, b->out, a->sc + t,
						     b->sc + t, v, vs, hd);
				} else {
					attn_axpy8(a->out, a->sc + t, v, vs, hd);
				}
				if (two)
					i++;
				continue;
			}
			if (vb && !conv) {
				for (r = 0; r < nt; r++)
					kv16_get(buf + (size_t)r * hd,
						 vb + (size_t)r * ks, hd);
				conv = 1;
			}
			for (r = 0; r < nt; r++)
				if (t + r >= a->tlo && t + r <= a->pos)
					attn_axpy(a->out, a->sc[t + r],
						  v + (size_t)r * vs, hd);
		}
	}
}

/*
 * Where one kv head's cache starts, in whichever cache this run reads. The
 * half cache is head major whatever CHARSIU_KV_POSMAJOR says.
 */
static void gqa_bases(struct llama_state *s, uint32_t l, uint32_t kvh,
		      uint32_t hd, uint32_t hdmax, uint32_t kvdim,
		      uint32_t nkv, const float **kf, const float **vf,
		      const uint16_t **kh, const uint16_t **vh, size_t *ks)
{
	if (s->kc16 && kv16_on()) {
		size_t b = (size_t)(l * nkv + kvh) * s->n_ctx * hdmax;

		*kf = *vf = NULL;
		*kh = s->kc16 + b;
		*vh = s->vc16 + b;
		*ks = hdmax;
		return;
	}
	*kh = *vh = NULL;
	if (kv_posmajor()) {
		size_t b = (size_t)l * s->n_ctx * kvdim + (size_t)kvh * hd;

		*kf = s->kcache + b;
		*vf = s->vcache + b;
		*ks = kvdim;
	} else {
		size_t b = (size_t)(l * nkv + kvh) * s->n_ctx * hdmax;

		*kf = s->kcache + b;
		*vf = s->vcache + b;
		*ks = hdmax;
	}
}

/*
 * THE TOKEN LOOP'S ENTRY, the same contract as attn_heads: a range of query
 * heads, the scores in s->att, the output in s->xb. A range that cuts a group
 * takes the part of the group inside it, as attn_heads does.
 */
static void attn_gqa_heads(void *vj, uint64_t h0, uint64_t nh)
{
	const struct attn_job *j = vj;
	struct llama_state *s = j->s;
	uint64_t h = h0, end = h0 + nh;

	while (h < end) {
		uint32_t kvh = (uint32_t)h / j->gqa;
		uint64_t g1 = (uint64_t)(kvh + 1) * j->gqa;
		struct gqa_q Q[GQA_QMAX];
		const float *kf, *vf;
		const uint16_t *kh, *vh;
		size_t ks;
		unsigned n = 0;

		if (g1 > end)
			g1 = end;
		if (g1 - h > GQA_QMAX)
			g1 = h + GQA_QMAX;
		gqa_bases(s, j->l, kvh, j->hd, j->hdmax, j->kvdim, j->nkv,
			  &kf, &vf, &kh, &vh, &ks);
		for (; h < g1; h++, n++)
			Q[n] = (struct gqa_q){ j->q + h * j->hd,
					       s->att + (size_t)h * s->n_ctx,
					       s->xb + h * j->hd, j->t0, j->pos };
		attn_gqa_group(Q, n, kf, vf, kh, vh, ks, j->hd, j->scale);
	}
}

/*
 * THE BATCHED PROMPT'S ATTENTION, SEVERAL ROWS A PASS OVER THE CACHE.
 *
 * Phase 9 on the board, 2026-09-03, a 915 token prompt: attention was 72% of
 * Qwen3's prefill, 61% of tinyllama's, 43% of Phi-3.5's -- 33 ms a row on
 * Qwen3 against 3 for its q, k and v together. batch_layers called attn_heads
 * once per row, so a row streamed the whole K and V cache before it and the
 * next row streamed it again: n passes over a cache that grows with n, which
 * is the quadratic term with the worst constant it can have.
 *
 * This walks the cache once per CHARSIU_ATTN_BLOCK rows (8). For each row it
 * scores exactly the positions the row loop scored, in the same order, with
 * the same attn_dot; softmaxes the same window; and accumulates V in the same
 * ascending t with the same attn_axpy. Only the loop nest moved. The vision
 * tower's attention took the same step and moved 3.71x on the host and 10.32x
 * on the board, for the same reason: bytes.
 *
 * CHARSIU_ATTN_BLOCK=0 is the row-at-a-time control, and phase 2 -- the
 * batched prompt against its own token loop, nine models -- is the check.
 */
static int attn_block_rows(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_BLOCK");

		/*
		 * EIGHT ROWS A PASS, ON THE POOL, AND THE BOARD IS WHY, TWICE.
		 *
		 * The block alone was SLOWER: 44 ms a row on Qwen3 against 33 a
		 * row at a time (phase 9, 2026-09-03), slower on four models
		 * of eight. The bytes argument behind it was wrong: a row of
		 * Qwen3 reads 3.7 MB of cache in 33 ms, 113 MB/s against a
		 * 9 GB/s roof, so the row loop was never streaming-bound; it is
		 * arithmetic -- 52 million multiply-adds a row across 28 layers
		 * at about one a cycle -- and reordering the loops changes none
		 * of it.
		 *
		 * The block on the pool, one head range a thread over the whole
		 * chunk, is what the arithmetic wanted, and the same night:
		 *
		 *   attention, ms a row    row loop   block+pool
		 *   Qwen3-0.6B                34.2        14.6    2.3x
		 *   Phi-3.5                   64.5        23.0    2.8x
		 *   gemma4-E2B                44.1        16.0    2.8x
		 *   tinyllama                 31.8        12.8    2.5x
		 *   SmolLM2-135M              12.5         5.1    2.4x
		 *
		 * every one of eight, the whole prompt 1.3 to 1.9x. The serial
		 * arm's own split says scores 45%, values 50%, softmax the rest,
		 * so the expf is not the next lever; the axpy's traffic through
		 * L1 is. 0 is the row-at-a-time control; the pool is
		 * CHARSIU_ATTN_BLOCK_POOL=0 to switch off on its own.
		 *
		 * AND 8 WAS SWEPT, 2026-09-05, board_attn_block.sh -- because
		 * "the axpy's traffic through L1" above predicts a wider block
		 * keeps winning, and it does not. ms a row, two passes each,
		 * alternating, governor pinned, text identical at every block:
		 *
		 *   block             4       8      16      32
		 *   Qwen3-0.6B     7.81    6.62    6.64    6.62
		 *                  7.88    7.21    7.29    6.84
		 *   SmolLM2-135M   2.93    2.92    3.07    3.07
		 *                  2.93    2.96    2.79    3.09
		 *   gemma-3-1b     6.86    6.51    6.28    6.11
		 *                  6.84    6.50    6.28    6.10
		 *
		 * 4 is worse everywhere, so 8 is already past the knee. Only
		 * gemma-3-1b keeps falling, and its repeats agree to 0.01 ms, so
		 * the 6.2% from 8 to 32 is real -- but attention is 41.9% of its
		 * prompt, which makes it 2.6% of one model, against nothing on
		 * the other two. Not worth moving the default.
		 *
		 * What that says is that the cost here is the arithmetic and not
		 * the order the cache is read in, which is what the paragraph
		 * above suspected and this measures. Attention gets materially
		 * cheaper by leaving the CPU, not by being reordered on it: the
		 * vendor runs both halves of it on the NPU in fp16, 4940 of the
		 * 8808 dispatches in its own model file.
		 */
		v = e ? atoi(e) : 8;
		if (v < 0)
			v = 0;
	}
	return v;
}

/*
 * ITS OWN NAME. CHARSIU_ATTN_POOL already exists and gates the TOKEN
 * loop's attention, the one round 368 measured at 22.70 ms a token pooled
 * against 7.75 serial; an arm that set it to test this would have slowed
 * decode in the same run and read the two together.
 */
static int attn_block_pool(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_BLOCK_POOL");

		v = !(e && *e == '0');
	}
	return v;
}

struct attn_block_job {
	struct llama_state *s;
	uint32_t l;          /* the cache's layer (kv_from resolved) */
	int pos0, n;         /* row r sits at position pos0 + r */
	int swa, n_swa;      /* a window layer sees the last n_swa positions */
	uint32_t hd, hdmax, kvdim, gqa, nkv, n_head;
	float scale;
	const float *q;      /* [n][n_head * hd], roped */
	float *out;          /* [n][n_head * hd] */
	int R;               /* rows a pass over the cache */
	int kv_rows;         /* attn_kv_units: rows of the chunk a unit */
	int kv_stride;       /* and its scores rows' stride in floats */
	int kv_failed;       /* a worker could not get its scratch */
};

/*
 * One range of heads over every row of the chunk, in row blocks of R. Heads
 * are independent -- each reads the cache and writes its own hd floats of
 * every row -- so this is the unit the pool splits, and a head's arithmetic
 * per (row, position) is attn_heads' exactly: attn_dot, softmax over the
 * same window, attn_axpy in ascending t.
 */
/*
 * THE UNIT IS (HEAD, ROW BLOCK), NOT THE HEAD, AND THE HEAD COUNT IS WHY.
 *
 * This pooled over heads, so the threads only divide evenly when the head
 * count does. Over the models on the card that is not a detail:
 *
 *   qwen3 16 heads -> 100%     tinyllama 32 -> 100%
 *   gemma-3-1b 4   ->  50%     SmolLM2-135M 9 ->  56%
 *
 * Half of eight threads idle on gemma-3-1b, and prefill's attention is 18.2%
 * of a row -- 0.97 ms against a 0.67 ms gap to the vendor. It is also neither
 * bandwidth nor arithmetic bound where it runs: 0.76 GB/s of KV and 0.38
 * GMAC/s, against 11.9 GB/s the threads reach.
 *
 * Row blocks are independent for the same reason heads are -- each reads the
 * cache and writes its own rows -- so the unit is their product, which is
 * n_head * ceil(n/R) and is 192 on qwen3 at a 90 row chunk. That divides.
 *
 * THE SCRATCH HAD TO FOLLOW. `sc` was indexed by head, which is only safe
 * while one worker owns a whole head; it is indexed by the flat (h, rb) unit
 * now, so the buffer grows by ceil(n/R). CHARSIU_ATTN_HR=0 is the old
 * head-only split, in the same binary, because a change that reorders work
 * across threads has to be able to prove it did not reorder arithmetic.
 */
static int attn_hr(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_HR", 1);
	return v;
}

/*
 * THE ROWS OF A BLOCK THROUGH THE KERNELS TOGETHER: CHARSIU_ATTN_TILE.
 *
 * The board's split of a 124 token Qwen3 prompt (2026-11-25): attention 1.31
 * ms a row, 162 of 654 ms, about 22 GFLOP/s over four A72s -- a sixth of what
 * their fmas can do. What the kernels ask of a core, counted from the code
 * and not measured on the board: attn_dot4 is five vector loads for every
 * four fmas, one q and four K; attn_axpy8 loads and stores the output row once
 * per eight positions, nine loads and a store for sixteen multiplies and
 * adds, and chains its eight adds through one register.
 *
 * Both halves of a block of rows read the same K and V, so this is the
 * register tile:
 *
 *   scores  three rows against one quad of keys: seven loads for twelve
 *           fmas, 24 accumulators laid out as attn_dot4 lays them;
 *   values  four rows over every position they all see, eight output floats
 *           a row held in registers from the first position to the last:
 *           three loads for sixteen multiplies and sixteen adds, eight
 *           independent add chains, no output traffic between positions.
 *
 * ON THE DESK, NOT THE BOARD (tests/attn_tile.c --bench, one thread, the
 * Qwen3 shape at 124 rows, 28 layers): scores 17.2 -> 11.3 ms, softmax 3.1
 * either way, values 18.5 -> 15.1, the whole 38.9 -> 29.8, 1.31x. The values
 * half there is at 93% of what the desk's core multiplies and adds at, and
 * the multiply and the add have to stay two rounded operations, so the desk
 * cannot show 2x at all: even both halves at the core's peak leave 24 ms.
 * What the board gives is the board's to say, against CHARSIU_ATTN_TILE=0.
 *
 * AND NO OUTPUT MOVES A BIT. Per (row, position) the score is attn_dot4's lane
 * -- the two accumulators split at i % 8 < 4, the same horizontal add, the
 * same `* scale` after -- and so attn_dot's. The softmax is the same call over
 * the same window. Each output element is o += round(a * v) in ascending t,
 * separately rounded, exactly as attn_axpy8 and attn_axpy add it; a float32
 * kept in a register across positions is the same float32 that the old loop
 * stored and loaded back between eights. tests/attn_tile.c holds the two
 * against each other with memcmp, every arm.
 *
 * CHARSIU_ATTN_TILE=0 is the untiled kernel, in the same binary.
 */
static int attn_tile_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_TILE", 1);
	return v;
}

#define ATTN_QK_ROWS 3
#define ATTN_PV_ROWS 4

/*
 * attn_dot4 FOR UP TO THREE ROWS, every K and q load shared, each row's four
 * scores scaled into os[g]. M IS ALWAYS A CONSTANT AT THE CALL, as in
 * attn_dot4_hg, so the loops over it unroll and the accumulators stay in
 * registers (the pragmas are what makes -O2 do that; without them the tile
 * lived on the stack and the desk ran it 2.4x SLOWER than the kernel it
 * replaced). A
 * ragged head (hd % 8) and the exact arm take attn_dot4 itself, a row at a
 * time.
 */
static inline __attribute__((always_inline)) void
attn_dot4_rows(const float *const *qs, unsigned M, const float *k0,
	       size_t ks, uint32_t hd, float scale, float *const *os)
{
	unsigned g, r;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	if (fast_attn() && hd % 8 == 0) {
		float32x4_t lo[ATTN_QK_ROWS][4], hi[ATTN_QK_ROWS][4];
		const float *k1 = k0 + ks, *k2 = k1 + ks, *k3 = k2 + ks;
		uint32_t i;

		_Pragma("GCC unroll 4")
		for (g = 0; g < M; g++)
			_Pragma("GCC unroll 4")
			for (r = 0; r < 4; r++)
				lo[g][r] = hi[g][r] = vdupq_n_f32(0.0f);
		for (i = 0; i < hd; i += 8) {
			float32x4_t x[ATTN_QK_ROWS], k;

#define QK(ACC, KR, OFF)						\
			k = vld1q_f32((KR) + i + (OFF));		\
			_Pragma("GCC unroll 4")				\
			for (g = 0; g < M; g++)				\
				ACC = vfmaq_f32(ACC, x[g], k);
			_Pragma("GCC unroll 4")
			for (g = 0; g < M; g++)
				x[g] = vld1q_f32(qs[g] + i);
			QK(lo[g][0], k0, 0) QK(lo[g][1], k1, 0)
			QK(lo[g][2], k2, 0) QK(lo[g][3], k3, 0)
			_Pragma("GCC unroll 4")
			for (g = 0; g < M; g++)
				x[g] = vld1q_f32(qs[g] + i + 4);
			QK(hi[g][0], k0, 4) QK(hi[g][1], k1, 4)
			QK(hi[g][2], k2, 4) QK(hi[g][3], k3, 4)
#undef QK
		}
		/*
		 * THE HORIZONTAL ADD, FOUR AT ONCE. vaddvq_f32 is two faddp,
		 * (l0 + l1) + (l2 + l3); two levels of pairwise adds across the
		 * four sums put exactly that in each lane. The `* scale` is
		 * then one multiply a lane, rounded as the scalar one is.
		 */
		_Pragma("GCC unroll 4")
		for (g = 0; g < M; g++) {
			float32x4_t s0 = vaddq_f32(lo[g][0], hi[g][0]);
			float32x4_t s1 = vaddq_f32(lo[g][1], hi[g][1]);
			float32x4_t s2 = vaddq_f32(lo[g][2], hi[g][2]);
			float32x4_t s3 = vaddq_f32(lo[g][3], hi[g][3]);
			float32x4_t z = vpaddq_f32(vpaddq_f32(s0, s1),
						   vpaddq_f32(s2, s3));

			vst1q_f32(os[g], vmulq_n_f32(z, scale));
		}
		return;
	}
#endif
	for (g = 0; g < M; g++) {
		float o[4];

		attn_dot4(qs[g], k0, k0 + ks, k0 + 2 * ks, k0 + 3 * ks, hd, o);
		for (r = 0; r < 4; r++)
			os[g][r] = o[r] * scale;
	}
}

/* the rows queued against one quad of keys, and what each of them sees */
struct attn_qk_tile {
	const float *q[ATTN_QK_ROWS];
	float *sr[ATTN_QK_ROWS];
	int tlo[ATTN_QK_ROWS], pos[ATTN_QK_ROWS];
	unsigned m;
};

static void attn_qk_flush(struct attn_qk_tile *T, const float *k0, size_t ks,
			  int t, uint32_t hd, float scale)
{
	float tmp[ATTN_QK_ROWS][4], *dst[ATTN_QK_ROWS];
	unsigned g;
	int c;

	/* a row that sees the whole quad is written in place */
	for (g = 0; g < T->m; g++)
		dst[g] = t >= T->tlo[g] && t + 3 <= T->pos[g]
		       ? T->sr[g] + t : tmp[g];
	switch (T->m) {
	case 3: attn_dot4_rows(T->q, 3, k0, ks, hd, scale, dst); break;
	case 2: attn_dot4_rows(T->q, 2, k0, ks, hd, scale, dst); break;
	case 1: attn_dot4_rows(T->q, 1, k0, ks, hd, scale, dst); break;
	default: return;
	}
	/*
	 * ONLY THE POSITIONS THE ROW SEES ARE STORED. A row whose window
	 * covers part of the quad was computed for all four, which is free in
	 * a tile, and a lane of attn_dot4 is attn_dot to the bit, so the ones
	 * it keeps are what the single position call gave. The others were
	 * never read, so computing them changes nothing either: all four keys
	 * are at or below the block's last position, which this chunk wrote.
	 */
	for (g = 0; g < T->m; g++)
		if (dst[g] == tmp[g])
			for (c = 0; c < 4; c++)
				if (t + c >= T->tlo[g] && t + c <= T->pos[g])
					T->sr[g][t + c] = tmp[g][c];
	T->m = 0;
}

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
/*
 * THE VALUES OF UP TO FOUR ROWS OVER c CONSECUTIVE POSITIONS THEY ALL SEE.
 * ps[g] is row g's weight at the first of them, v that position's V row.
 * Eight output floats a row stay in registers over all c positions, each
 * taking its products in ascending t. The multiply is by a lane of the
 * weights, the same single rounding of the same product as attn_axpy8's
 * broadcast, and it is written in asm for two reasons: GCC turns the lane
 * intrinsic back into a broadcast held in a register per weight, which for
 * four rows is sixteen registers and spilled the tile; and an asm result
 * cannot be contracted into an fmla, which is the barrier attn_axpy8 needs.
 * Sixteen floats a row was the first version and spilled four accumulators
 * to the stack every pass. hd % 8 == 0 only.
 */
#define PV_MUL(P, X, W, L)						\
	__asm__("fmul %0.4s, %1.4s, %2.s[" #L "]" : "=w"(P) : "w"(X), "w"(W))
/* the fused form (CHARSIU_ATTN_PV_FMA, default on both boards): one rounding, not two */
#define PV_FMA(O, X, W, L)						\
	__asm__("fmla %0.4s, %1.4s, %2.s[" #L "]" : "+w"(O) : "w"(X), "w"(W))

static inline __attribute__((always_inline)) void
attn_pv_rows(float *const *os, const float *const *ps, unsigned M,
	     const float *v, size_t vs, int c, uint32_t hd, int fused)
{
	unsigned g;
	uint32_t i;
	int q;

	for (i = 0; i < hd; i += 8) {
		float32x4_t o0[ATTN_PV_ROWS], o1[ATTN_PV_ROWS];

		_Pragma("GCC unroll 4")
		for (g = 0; g < M; g++) {
			o0[g] = vld1q_f32(os[g] + i);
			o1[g] = vld1q_f32(os[g] + i + 4);
		}
#define PV(L, Q)							\
		{							\
			const float *vq = v + (size_t)(Q) * vs + i;	\
			float32x4_t x0 = vld1q_f32(vq);			\
			float32x4_t x1 = vld1q_f32(vq + 4);		\
									\
			_Pragma("GCC unroll 4")				\
			for (g = 0; g < M; g++) {			\
				float32x4_t p0, p1;			\
									\
				if (fused) {				\
					PV_FMA(o0[g], x0, w[g], L);	\
					PV_FMA(o1[g], x1, w[g], L);	\
					continue;			\
				}					\
				PV_MUL(p0, x0, w[g], L);		\
				PV_MUL(p1, x1, w[g], L);		\
				o0[g] = vaddq_f32(o0[g], p0);		\
				o1[g] = vaddq_f32(o1[g], p1);		\
			}						\
		}
		for (q = 0; q + 4 <= c; q += 4) {
			float32x4_t w[ATTN_PV_ROWS];

			_Pragma("GCC unroll 4")
			for (g = 0; g < M; g++)
				w[g] = vld1q_f32(ps[g] + q);
			PV(0, q) PV(1, q + 1) PV(2, q + 2) PV(3, q + 3)
		}
		for (; q < c; q++) {
			float32x4_t w[ATTN_PV_ROWS];

			_Pragma("GCC unroll 4")
			for (g = 0; g < M; g++)
				w[g] = vld1q_dup_f32(ps[g] + q);
			PV(0, q)
		}
#undef PV
		_Pragma("GCC unroll 4")
		for (g = 0; g < M; g++) {
			vst1q_f32(os[g] + i, o0[g]);
			vst1q_f32(os[g] + i + 4, o1[g]);
		}
	}
}
#undef PV_MUL
#undef PV_FMA

/*
 * CHARSIU_ATTN_PV_FMA (NOT EXACT; DEFAULT ON THE RK3588 AND RK3576, soc_defaults;
 * CHARSIU_ATTN_PV_FMA=0 is the exact two-rounding form): the values half of
 * the prompt's attention as one fused multiply-add a product instead of a
 * multiply and an add. Above, the values half "may not fuse" because every
 * output must be the same o += a * v, rounded twice, that attn_axpy8 and the
 * token loop compute; fused it is rounded once, so the outputs move by about
 * an ulp of fp32 and charsiu_ppl's fnv64 moves with them. What it buys is the
 * floor named above: two FP operations for four products become one, on a
 * stage that is about 55% of the kernel (tests/attn_tile.c --bench, one
 * thread). Only the batched prompt's tiles take it (attn_block_heads and the
 * kv unit); the token loop and the grouped verify kernel do not, so a prompt
 * and its own decode differ by those ulps under this flag. RK3588: prompt
 * -4..-5% at 127 tokens, -17% at 2049, chat 30/30 on Qwen3-0.6B and 1.7B
 * (r488). RK3576: decode at 520 tokens 20.0 -> 21.8 tok/s, chat 29/30 and
 * 30/30 (r500, r490).
 */
static int attn_pv_fma(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_PV_FMA",
				     soc_default_pv_fma());
	return v;
}

static void attn_pv_tile(float *const *os, const float *const *ps,
			 unsigned m, const float *v, size_t vs, int c,
			 uint32_t hd)
{
	if (c <= 0)
		return;
	if (attn_pv_fma()) {
		switch (m) {
		case 4: attn_pv_rows(os, ps, 4, v, vs, c, hd, 1); break;
		case 3: attn_pv_rows(os, ps, 3, v, vs, c, hd, 1); break;
		case 2: attn_pv_rows(os, ps, 2, v, vs, c, hd, 1); break;
		case 1: attn_pv_rows(os, ps, 1, v, vs, c, hd, 1); break;
		default: break;
		}
		return;
	}
	switch (m) {
	case 4: attn_pv_rows(os, ps, 4, v, vs, c, hd, 0); break;
	case 3: attn_pv_rows(os, ps, 3, v, vs, c, hd, 0); break;
	case 2: attn_pv_rows(os, ps, 2, v, vs, c, hd, 0); break;
	case 1: attn_pv_rows(os, ps, 1, v, vs, c, hd, 0); break;
	default: break;
	}
}
#endif

static int attn_pv_tiled(uint32_t hd)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	return attn_tile_on() && attn_axpy8_on() && !cpu_plain()
	       && hd % 8 == 0;
#else
	(void)hd;
	return 0;
#endif
}

/* the tiles above when CHARSIU_ATTN_TILE is on, the kernels below them when not */
static void attn_block_heads(void *ctx, uint64_t u0, uint64_t nu)
{
	struct attn_block_job *j = ctx;
	struct llama_state *s = j->s;
	uint32_t hd = j->hd, hdmax = j->hdmax, gqa = j->gqa, nkv = j->nkv;
	int R = j->R, n = j->n;
	size_t qstride = (size_t)j->n_head * hd;
	int timed = stage_on > 0 && !attn_block_pool();
	int nblk = attn_hr() ? (n + R - 1) / R : 1;
	int tile = attn_tile_on(), pvtile = attn_pv_tiled(hd);
	uint64_t u;

	for (u = u0; u < u0 + nu; u++) {
		uint32_t h = (uint32_t)(attn_hr() ? u / (unsigned)nblk : u);
		int only = attn_hr() ? (int)(u % (unsigned)nblk) : -1;
		uint32_t kvh = h / gqa;
		const float *kbase, *vbase;
		size_t kstride;
		float *sc = s->batt + (size_t)u * R * s->n_ctx;

		if (kv_posmajor()) {
			size_t b = (size_t)j->l * s->n_ctx * j->kvdim
				 + (size_t)kvh * hd;

			kbase = s->kcache + b;
			vbase = s->vcache + b;
			kstride = j->kvdim;
		} else {
			size_t b = (size_t)(j->l * nkv + kvh) * s->n_ctx * hdmax;

			kbase = s->kcache + b;
			vbase = s->vcache + b;
			kstride = hdmax;
		}
		/* one block when the unit names it, the whole range when the
		 * split is head-only */
		int rb0 = only >= 0 ? only * R : 0;
		int rbN = only >= 0 ? (rb0 + R < n ? rb0 + R : n) : n;

		for (int rb = rb0; rb < rbN; rb += R) {
			int re = rb + R < n ? rb + R : n;
			int tlo_first = j->swa && j->pos0 + rb + 1 > j->n_swa
				      ? j->pos0 + rb + 1 - j->n_swa : 0;
			int tmax = j->pos0 + re - 1;
			double t0 = timed ? now_ms() : 0.0, t1;

			for (int t = tlo_first; t <= tmax; t += 4) {
				const float *k0 = kbase + (size_t)t * kstride;
				int quad = t + 3 <= tmax;
				struct attn_qk_tile T;

				T.m = 0;
				for (int r = rb; r < re; r++) {
					int pos = j->pos0 + r;
					int tlo = j->swa && pos + 1 > j->n_swa
						? pos + 1 - j->n_swa : 0;
					const float *qh = j->q + (size_t)r * qstride + h * hd;
					float *sr = sc + (size_t)(r - rb) * s->n_ctx;

					/* a whole quad in the cache: the row
					 * joins a tile if it sees any of it */
					if (tile && quad) {
						if (t + 3 < tlo || t > pos)
							continue;
						T.q[T.m] = qh;
						T.sr[T.m] = sr;
						T.tlo[T.m] = tlo;
						T.pos[T.m] = pos;
						if (++T.m == ATTN_QK_ROWS)
							attn_qk_flush(&T, k0, kstride,
								      t, hd, j->scale);
						continue;
					}
					if (quad && t >= tlo && t + 3 <= pos) {
						float o[4];

						attn_dot4(qh, k0, k0 + kstride,
							  k0 + 2 * kstride, k0 + 3 * kstride,
							  hd, o);
						sr[t] = o[0] * j->scale;
						sr[t + 1] = o[1] * j->scale;
						sr[t + 2] = o[2] * j->scale;
						sr[t + 3] = o[3] * j->scale;
						continue;
					}
					for (int u = t; u < t + 4 && u <= tmax; u++) {
						if (u < tlo || u > pos)
							continue;
						sr[u] = attn_dot(qh, kbase + (size_t)u * kstride,
								 hd) * j->scale;
					}
				}
				attn_qk_flush(&T, k0, kstride, t, hd, j->scale);
			}
			if (timed) { t1 = now_ms(); battn_ms[0] += t1 - t0; t0 = t1; }
			for (int r = rb; r < re; r++) {
				int pos = j->pos0 + r;
				int tlo = j->swa && pos + 1 > j->n_swa
					? pos + 1 - j->n_swa : 0;

				softmax(sc + (size_t)(r - rb) * s->n_ctx + tlo,
					pos + 1 - tlo);
				memset(j->out + (size_t)r * qstride + h * hd, 0,
				       hd * sizeof(float));
			}
			if (timed) { t1 = now_ms(); battn_ms[1] += t1 - t0; t0 = t1; }
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
			/*
			 * FOUR CONSECUTIVE ROWS AT A TIME. Their windows are
			 * [tlo, pos] with both ends rising by row, so all four
			 * see [lo, hi] = [the last row's tlo, the first row's
			 * pos], and each row's own positions are a few before
			 * that (a sliding window) and a few after. Each row
			 * takes them in the order before, shared, after, which
			 * is ascending t.
			 */
			for (int r0 = rb; pvtile && r0 < re; r0 += ATTN_PV_ROWS) {
				int r1 = r0 + ATTN_PV_ROWS < re ? r0 + ATTN_PV_ROWS : re;
				int lo = 0, hi = tmax;
				float *os[ATTN_PV_ROWS];
				const float *ps[ATTN_PV_ROWS];
				unsigned m = 0;

				for (int r = r0; r < r1; r++) {
					int pos = j->pos0 + r;
					int tlo = j->swa && pos + 1 > j->n_swa
						? pos + 1 - j->n_swa : 0;

					if (tlo > lo)
						lo = tlo;
					if (pos < hi)
						hi = pos;
				}
				for (int r = r0; r < r1; r++) {
					int pos = j->pos0 + r;
					int tlo = j->swa && pos + 1 > j->n_swa
						? pos + 1 - j->n_swa : 0;
					float *out = j->out + (size_t)r * qstride + h * hd;
					const float *sr = sc + (size_t)(r - rb) * s->n_ctx;
					/* the positions before the shared run,
					 * or all of them when there is none */
					int b = lo <= hi ? lo - 1 : pos;
					const float *pa = sr + tlo;

					attn_pv_tile(&out, &pa, 1,
						     vbase + (size_t)tlo * kstride,
						     kstride, b - tlo + 1, hd);
					os[m] = out;
					ps[m++] = sr + lo;
				}
				if (lo > hi)
					continue;
				attn_pv_tile(os, ps, m, vbase + (size_t)lo * kstride,
					     kstride, hi - lo + 1, hd);
				for (int r = r0; r < r1; r++) {
					int pos = j->pos0 + r;
					float *out = os[r - r0];
					const float *pa = sc + (size_t)(r - rb) * s->n_ctx
							+ hi + 1;

					attn_pv_tile(&out, &pa, 1,
						     vbase + (size_t)(hi + 1) * kstride,
						     kstride, pos - hi, hd);
				}
			}
#endif
			if (!pvtile) {
			int step = attn_axpy8_on() ? 8 : 4;

			for (int t = tlo_first; t <= tmax; t += step) {
				const float *v0 = vbase + (size_t)t * kstride;
				int wide = t + step - 1 <= tmax;

				for (int r = rb; r < re; r++) {
					int pos = j->pos0 + r;
					int tlo = j->swa && pos + 1 > j->n_swa
						? pos + 1 - j->n_swa : 0;
					float *out = j->out + (size_t)r * qstride + h * hd;
					const float *sr = sc + (size_t)(r - rb) * s->n_ctx;

					/*
					 * THE PARTIAL WINDOW GOES ONE
					 * POSITION AT A TIME AND THAT IS NOT A
					 * DIFFERENT ANSWER: every form here
					 * adds a0, a1, a2 ... in that order,
					 * and the only thing the wide forms
					 * remove is a store and a reload of a
					 * float32 in between.
					 */
					if (wide && t >= tlo && t + step - 1 <= pos) {
						if (step == 8)
							attn_axpy8(out, sr + t, v0,
								   kstride, hd);
						else
							attn_axpy4(out, sr + t, v0,
								   v0 + kstride,
								   v0 + 2 * kstride,
								   v0 + 3 * kstride, hd);
						continue;
					}
					for (int u = t; u < t + step && u <= tmax; u++) {
						if (u < tlo || u > pos)
							continue;
						attn_axpy(out, sr[u],
							  vbase + (size_t)u * kstride, hd);
					}
				}
			}
			}
			if (timed) { t1 = now_ms(); battn_ms[2] += t1 - t0; }
		}
	}
}

/*
 * THE UNIT IS A KV HEAD: CHARSIU_ATTN_KV.
 *
 * attn_block_heads walks one query head over a block of eight rows. On the
 * A72 the tiles in it bought nothing (2026-11-25), and what the board's
 * cores were doing instead of arithmetic is where the bytes go:
 *
 *   - both query heads of a GQA group read the same K and V, once each;
 *   - the values tile runs every head-dim slice over every position, so a
 *     head's V (62 KB at 124 positions) comes in from L2 again for every
 *     four rows;
 *   - the scores rows sit n_ctx floats apart, 4, 8 or 16 KB -- the A72's
 *     L1 way is 16 KB, so at n_ctx 4096 every row of a block is one set.
 *
 * So the unit here is (kv head, block of rows), every query head of the
 * group inside it; the scores tile is up to ATTN_KV_M rows against
 * ATTN_KV_P keys with each q and each key loaded once for the tile; the
 * values loop goes a block of ATTN_KV_TB positions at a time with every row
 * of the unit inside it, so a block of V is read into L1 once per unit; and
 * the scores live in a scratch per thread, its rows an odd number of cache
 * lines apart.
 *
 * WHAT THE A72 SAID (2026-11-25, tests/attn_tile.c --bench on the board,
 * Qwen3-0.6B's shape, 124 rows in a 1024 cache, ms a row): one core, scores
 * 1.28 -> 1.05, values 1.58 -> 1.32, softmax 0.24 -> 0.22; four cores 1.25 ->
 * 0.86-0.93, and at 244 rows 2.52 -> 1.53-1.71. Its core issues ONE 128 bit
 * FP operation a cycle (fmla, fmul and fadd alike, measured), so the values
 * half, which may not fuse, is the floor: two operations for four products.
 *
 * AND NO OUTPUT MOVES A BIT. A score is attn_dot4's lane: the lo chain over
 * i % 8 < 4 and the hi chain over the rest, each an fma from zero in
 * ascending i, added lo + hi, reduced (s0 + s1) + (s2 + s3), then `* scale`.
 * Here the lo chain runs first and is parked while the hi chain runs, which
 * moves a store and a load and no arithmetic. The softmax is the same call
 * over the same window. Each output element is the same sequence of
 * separately rounded o += a * v in ascending t: the position blocks go in
 * ascending order, inside a block a row takes the positions before the shared
 * run, the shared run, the positions after it, and between blocks the float
 * goes to memory and back unchanged. Only which unit does it and when moves.
 *
 * The units go largest first in chunks of one, because a unit's cost is its
 * last row's position and the dynamic split otherwise ends on a big one.
 *
 * CHARSIU_ATTN_KV=0 is attn_block_heads, in the same binary, and
 * tests/attn_tile.c holds the two against each other with memcmp.
 */
static int attn_kv_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_KV", 1);
	return v;
}

/*
 * THE BLOCK OF K OR V A UNIT IS ON, COPIED TO ROWS hd + 8 FLOATS APART.
 * The cache's rows are hdmax floats apart, 512 bytes on every model with a
 * 128 head, and the A72 ran the same scores loop 16% slower over keys 512
 * bytes apart than over keys 544 apart (0.750 against 0.628 ns an fmla, one
 * core, all of it in L1, 2026-11-25). Every row of the unit reads the block,
 * so the copy is paid once for up to ATTN_KV_QMAX of them. A copy moves no
 * value. CHARSIU_ATTN_KV_PACK=0 reads the cache in place.
 */
static int attn_kv_pack(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_KV_PACK", 1);
	return v;
}

/* rows of the chunk a unit takes, before the group multiplies them */
static int attn_kv_rows(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_KV_ROWS");

		v = e ? atoi(e) : 16;
		if (v < 1)
			v = 1;
		if (v > 64)
			v = 64;
	}
	return v;
}

/* positions of V a values block reads into L1 */
static int attn_kv_tb(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_KV_TB");

		v = e ? atoi(e) : 32;
		if (v < 4)
			v = 4;
	}
	return v;
}

#define ATTN_KV_M 4
#define ATTN_KV_P 5
#define ATTN_KV_QMAX 256     /* query rows a unit: rows times the group */

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
/*
 * M rows against P consecutive keys, both constants at the call. The lo chain
 * of every (row, key) first, parked in `lo`, then the hi chain; the sum and
 * the reduction are attn_dot4_rows' to the instruction.
 */
static inline __attribute__((always_inline)) void
attn_kv_qk(const float *const *qs, unsigned M, const float *k0, size_t ks,
	   unsigned P, uint32_t hd, float scale, float *const *os)
{
	float32x4_t lo[ATTN_KV_M][ATTN_KV_P], acc[ATTN_KV_M][ATTN_KV_P];
	unsigned g, p;
	uint32_t i;

#define KV_PASS(OFF)							\
	_Pragma("GCC unroll 8")						\
	for (g = 0; g < M; g++)						\
		_Pragma("GCC unroll 8")					\
		for (p = 0; p < P; p++)					\
			acc[g][p] = vdupq_n_f32(0.0f);			\
	for (i = (OFF); i < hd; i += 8) {				\
		float32x4_t x[ATTN_KV_M];				\
									\
		_Pragma("GCC unroll 8")					\
		for (g = 0; g < M; g++)					\
			x[g] = vld1q_f32(qs[g] + i);			\
		_Pragma("GCC unroll 8")					\
		for (p = 0; p < P; p++) {				\
			float32x4_t k = vld1q_f32(k0 + p * ks + i);	\
									\
			_Pragma("GCC unroll 8")				\
			for (g = 0; g < M; g++)				\
				acc[g][p] = vfmaq_f32(acc[g][p], x[g], k);\
		}							\
	}
	KV_PASS(0)
	_Pragma("GCC unroll 8")
	for (g = 0; g < M; g++)
		_Pragma("GCC unroll 8")
		for (p = 0; p < P; p++)
			lo[g][p] = acc[g][p];
	KV_PASS(4)
#undef KV_PASS
	_Pragma("GCC unroll 8")
	for (g = 0; g < M; g++) {
		_Pragma("GCC unroll 8")
		for (p = 0; p + 4 <= P; p += 4) {
			float32x4_t s0 = vaddq_f32(lo[g][p], acc[g][p]);
			float32x4_t s1 = vaddq_f32(lo[g][p + 1], acc[g][p + 1]);
			float32x4_t s2 = vaddq_f32(lo[g][p + 2], acc[g][p + 2]);
			float32x4_t s3 = vaddq_f32(lo[g][p + 3], acc[g][p + 3]);
			float32x4_t z = vpaddq_f32(vpaddq_f32(s0, s1),
						   vpaddq_f32(s2, s3));

			vst1q_f32(os[g] + p, vmulq_n_f32(z, scale));
		}
		_Pragma("GCC unroll 8")
		for (p = P & ~3u; p < P; p++)
			os[g][p] = vaddvq_f32(vaddq_f32(lo[g][p], acc[g][p]))
				 * scale;
	}
}

#define KVQK_1(MM, PP)							\
	case PP:							\
		if (PP <= ATTN_KV_P)					\
			attn_kv_qk(qs, MM, k0, ks, PP > ATTN_KV_P ? 1 : PP,\
				   hd, scale, os);			\
		break;
#define KVQK_P(MM)							\
	switch (P) {							\
	KVQK_1(MM, 1) KVQK_1(MM, 2) KVQK_1(MM, 3) KVQK_1(MM, 4)	\
	KVQK_1(MM, 5) KVQK_1(MM, 6)					\
	default: break;							\
	}
#define KVQK_M(MM)							\
	case MM:							\
		if (MM <= ATTN_KV_M) {					\
			KVQK_P(MM > ATTN_KV_M ? 1 : MM)			\
		}							\
		break;

static void attn_kv_qk_tile(const float *const *qs, unsigned M,
			    const float *k0, size_t ks, unsigned P,
			    uint32_t hd, float scale, float *const *os)
{
	switch (M) {
	KVQK_M(1) KVQK_M(2) KVQK_M(3) KVQK_M(4) KVQK_M(5) KVQK_M(6)
	default: break;
	}
}
#undef KVQK_M
#undef KVQK_1
#undef KVQK_P

/*
 * CHARSIU_ATTN_EMU16=mask (DIAGNOSTIC, default 0, NOT EXACT when set): the
 * prompt's CPU attention (attn_kv_units) with the roundings an fp16 NPU
 * attention would make, one bit each, so a perplexity can name which of them
 * costs quality: 1 the q rows, 2 the keys, 4 the values, 8 the probabilities
 * (after the fp32 softmax). Every product and sum stays fp32, which is what
 * the RK3588's fp16 matmul does (exact to fp32 on silicon, r450). 16 rounds
 * the SCORES (scaled, before the softmax) to fp16, which no planned arm
 * does; it is there to price an fp16 score output. Everything else in the
 * kernel is as it is with the mask 0, and 0 is the same code as before.
 */
static int attn_emu16(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_EMU16");

		v = e && *e ? atoi(e) & 31 : 0;
		if (v)
			fprintf(stderr, "charsiu: CHARSIU_ATTN_EMU16=%d: the prompt's "
				"CPU attention rounds%s%s%s%s%s to fp16 (diagnostic)\n", v,
				v & 1 ? " q" : "", v & 2 ? " k" : "",
				v & 4 ? " v" : "", v & 8 ? " p" : "",
				v & 16 ? " scores" : "");
	}
	return v;
}

static void emu16_round(float *x, size_t n)
{
	size_t i = 0;
#if defined(__aarch64__)
	for (; i + 4 <= n; i += 4)
		vst1q_f32(x + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(x + i))));
#endif
	for (; i < n; i++)
		x[i] = (float)(__fp16)x[i];
}

static __thread float *attn_emu_q;
static __thread size_t attn_emu_qcap;

/* the thread's scores scratch, kept for the next unit */
static __thread float *attn_kv_sc;
static __thread size_t attn_kv_cap;
static __thread float *attn_kv_kp;   /* the packed block of K or V */
static __thread size_t attn_kv_kpcap;

struct attn_kv_q {
	const float *q;
	float *sr;           /* this row's scores, indexed by position */
	float *out;
	int tlo, pos;
};

static void attn_kv_units(void *ctx, uint64_t u0, uint64_t nu)
{
	struct attn_block_job *j = ctx;
	struct llama_state *s = j->s;
	uint32_t hd = j->hd, gqa = j->gqa, nkv = j->nkv;
	int RB = j->kv_rows, n = j->n, S = j->kv_stride;
	int nblk = (n + RB - 1) / RB, TB = attn_kv_tb();
	size_t qstride = (size_t)j->n_head * hd;
	size_t need = (size_t)RB * gqa * S;
	int timed = stage_on > 0 && !attn_block_pool();
	int emu = attn_emu16();
	int pack = attn_kv_pack() || (emu & 6), KB = ATTN_KV_P * 4;
	size_t PS = (size_t)hd + 8;
	size_t kpneed = (size_t)(TB > KB ? TB : KB) * PS;
	struct attn_kv_q Q[ATTN_KV_QMAX];
	uint64_t u;

	if (attn_kv_cap < need) {
		free(attn_kv_sc);
		attn_kv_sc = malloc(need * sizeof(float));
		attn_kv_cap = attn_kv_sc ? need : 0;
		if (!attn_kv_sc) {
			__atomic_store_n(&j->kv_failed, 1, __ATOMIC_RELAXED);
			return;
		}
	}
	if ((emu & 1) && attn_emu_qcap < (size_t)ATTN_KV_QMAX * hd) {
		free(attn_emu_q);
		attn_emu_q = malloc((size_t)ATTN_KV_QMAX * hd * sizeof(float));
		attn_emu_qcap = attn_emu_q ? (size_t)ATTN_KV_QMAX * hd : 0;
		if (!attn_emu_q) {
			__atomic_store_n(&j->kv_failed, 1, __ATOMIC_RELAXED);
			return;
		}
	}
	if (pack && attn_kv_kpcap < kpneed) {
		free(attn_kv_kp);
		attn_kv_kp = malloc(kpneed * sizeof(float));
		attn_kv_kpcap = attn_kv_kp ? kpneed : 0;
		if (!attn_kv_kp) {
			__atomic_store_n(&j->kv_failed, 1, __ATOMIC_RELAXED);
			return;
		}
	}
	for (u = u0; u < u0 + nu; u++) {
		/* largest first: the last row block of every kv head */
		int b = nblk - 1 - (int)(u / nkv);
		uint32_t kvh = (uint32_t)(u % nkv);
		int rb = b * RB, re = rb + RB < n ? rb + RB : n;
		int tlo_first = j->swa && j->pos0 + rb + 1 > j->n_swa
			      ? j->pos0 + rb + 1 - j->n_swa : 0;
		int tmax = j->pos0 + re - 1;
		const float *kbase, *vbase;
		size_t kstride;
		int nq = 0, a, lo_q, hi_q, t;
		double t0 = timed ? now_ms() : 0.0, t1;

		if (kv_posmajor()) {
			size_t base = (size_t)j->l * s->n_ctx * j->kvdim
				    + (size_t)kvh * hd;

			kbase = s->kcache + base;
			vbase = s->vcache + base;
			kstride = j->kvdim;
		} else {
			size_t base = (size_t)(j->l * nkv + kvh) * s->n_ctx
				    * j->hdmax;

			kbase = s->kcache + base;
			vbase = s->vcache + base;
			kstride = j->hdmax;
		}
		/* row major, the group inside: windows never fall with qi */
		for (int r = rb; r < re; r++) {
			int pos = j->pos0 + r;
			int tlo = j->swa && pos + 1 > j->n_swa
				? pos + 1 - j->n_swa : 0;

			for (uint32_t g = 0; g < gqa; g++, nq++) {
				uint32_t h = kvh * gqa + g;

				Q[nq].q = j->q + (size_t)r * qstride + h * hd;
				Q[nq].sr = attn_kv_sc + (size_t)nq * S;
				Q[nq].out = j->out + (size_t)r * qstride + h * hd;
				Q[nq].tlo = tlo;
				Q[nq].pos = pos;
				if (emu & 1) {
					float *qe = attn_emu_q + (size_t)nq * hd;

					memcpy(qe, Q[nq].q, hd * sizeof(float));
					emu16_round(qe, hd);
					Q[nq].q = qe;
				}
			}
		}

		/*
		 * SCORES. Every row whose window meets [t, t + P) joins the
		 * tile and gets all P scores stored; the ones outside its
		 * window land in its own scratch row below tmax and are never
		 * read.
		 */
		lo_q = 0;
		hi_q = -1;
		for (int kb0 = tlo_first; kb0 <= tmax; kb0 += KB) {
		int kb1 = kb0 + KB - 1 < tmax ? kb0 + KB - 1 : tmax;
		const float *kb = kbase + (size_t)kb0 * kstride;
		size_t kst = kstride;

		if (pack) {
			for (int c = 0; c <= kb1 - kb0; c++)
				memcpy(attn_kv_kp + (size_t)c * PS,
				       kb + (size_t)c * kstride,
				       hd * sizeof(float));
			if (emu & 2)
				for (int c = 0; c <= kb1 - kb0; c++)
					emu16_round(attn_kv_kp + (size_t)c * PS, hd);
			kb = attn_kv_kp;
			kst = PS;
		}
		for (t = kb0; t <= kb1; t += ATTN_KV_P) {
			unsigned P = t + ATTN_KV_P - 1 <= kb1
				   ? ATTN_KV_P : (unsigned)(kb1 - t + 1);
			const float *k0 = kb + (size_t)(t - kb0) * kst;

			while (lo_q < nq && Q[lo_q].pos < t)
				lo_q++;
			while (hi_q + 1 < nq && Q[hi_q + 1].tlo <= t + (int)P - 1)
				hi_q++;
			for (a = lo_q; a <= hi_q; a += ATTN_KV_M) {
				unsigned m = hi_q - a + 1 < ATTN_KV_M
					   ? (unsigned)(hi_q - a + 1) : ATTN_KV_M;
				const float *qs[ATTN_KV_M];
				float *os[ATTN_KV_M];

				for (unsigned g = 0; g < m; g++) {
					qs[g] = Q[a + g].q;
					os[g] = Q[a + g].sr + t;
				}
				attn_kv_qk_tile(qs, m, k0, kst, P, hd,
						j->scale, os);
			}
		}
		}
		if (timed) { t1 = now_ms(); battn_ms[0] += t1 - t0; t0 = t1; }
		for (a = 0; a < nq; a++) {
			if (emu & 16)
				emu16_round(Q[a].sr + Q[a].tlo,
					    (size_t)(Q[a].pos + 1 - Q[a].tlo));
			softmax(Q[a].sr + Q[a].tlo, Q[a].pos + 1 - Q[a].tlo);
			if (emu & 8)
				emu16_round(Q[a].sr + Q[a].tlo,
					    (size_t)(Q[a].pos + 1 - Q[a].tlo));
			memset(Q[a].out, 0, hd * sizeof(float));
		}
		if (timed) { t1 = now_ms(); battn_ms[1] += t1 - t0; t0 = t1; }

		/*
		 * VALUES, a block of positions at a time, every row of the unit
		 * inside it, four rows a tile. Inside a block a row's positions
		 * are [s, e]; the tile shares [max s, min e] and each row takes
		 * its own before and after alone, which is ascending t.
		 */
		for (int b0 = tlo_first; b0 <= tmax; b0 += TB) {
			int b1 = b0 + TB - 1 < tmax ? b0 + TB - 1 : tmax;
			/* position t of this block's V is vb + (t - b0) * vst */
			const float *vb = vbase + (size_t)b0 * kstride;
			size_t vst = kstride;

			if (pack) {
				for (int c = 0; c <= b1 - b0; c++)
					memcpy(attn_kv_kp + (size_t)c * PS,
					       vb + (size_t)c * kstride,
					       hd * sizeof(float));
				if (emu & 4)
					for (int c = 0; c <= b1 - b0; c++)
						emu16_round(attn_kv_kp + (size_t)c * PS, hd);
				vb = attn_kv_kp;
				vst = PS;
			}

			for (a = 0; a < nq; a += ATTN_PV_ROWS) {
				int m = nq - a < ATTN_PV_ROWS ? nq - a : ATTN_PV_ROWS;
				int sv[ATTN_PV_ROWS], ev[ATTN_PV_ROWS];
				int lo = b0, hi = b1, any = 0;
				float *os[ATTN_PV_ROWS];
				const float *ps[ATTN_PV_ROWS];

				for (int g = 0; g < m; g++) {
					sv[g] = Q[a + g].tlo > b0 ? Q[a + g].tlo : b0;
					ev[g] = Q[a + g].pos < b1 ? Q[a + g].pos : b1;
					if (sv[g] <= ev[g])
						any = 1;
					if (sv[g] > lo)
						lo = sv[g];
					if (ev[g] < hi)
						hi = ev[g];
				}
				if (!any)
					continue;
				if (lo > hi) {
					for (int g = 0; g < m; g++) {
						float *out = Q[a + g].out;
						const float *pa = Q[a + g].sr + sv[g];

						attn_pv_tile(&out, &pa, 1,
							     vb + (size_t)(sv[g] - b0) * vst,
							     vst, ev[g] - sv[g] + 1, hd);
					}
					continue;
				}
				for (int g = 0; g < m; g++) {
					float *out = Q[a + g].out;
					const float *pa = Q[a + g].sr + sv[g];

					attn_pv_tile(&out, &pa, 1,
						     vb + (size_t)(sv[g] - b0) * vst,
						     vst, lo - sv[g], hd);
					os[g] = out;
					ps[g] = Q[a + g].sr + lo;
				}
				attn_pv_tile(os, ps, (unsigned)m,
					     vb + (size_t)(lo - b0) * vst,
					     vst, hi - lo + 1, hd);
				for (int g = 0; g < m; g++) {
					float *out = os[g];
					const float *pa = Q[a + g].sr + hi + 1;

					attn_pv_tile(&out, &pa, 1,
						     vb + (size_t)(hi + 1 - b0) * vst,
						     vst, ev[g] - hi, hd);
				}
			}
		}
		if (timed) { t1 = now_ms(); battn_ms[2] += t1 - t0; }
	}
}
#endif

/*
 * Whether this job can take the kv unit, and its shape if so. The scores
 * scratch's row stride is the chunk's extent rounded to 16 floats and made an
 * odd number of 64 byte lines, so consecutive rows walk through the L1 sets.
 */
static int attn_kv_plan(struct attn_block_job *j)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	int RB = attn_kv_rows(), S;

	if (!attn_kv_on() || !attn_tile_on() || !attn_hr() || !fast_attn()
	    || !attn_pv_tiled(j->hd) || j->gqa == 0
	    || (size_t)RB * j->gqa > ATTN_KV_QMAX)
		return 0;
	S = ((j->pos0 + j->n + 15) / 16) * 16;
	if ((S / 16) % 2 == 0)
		S += 16;
	j->kv_rows = RB;
	j->kv_stride = S;
	j->kv_failed = 0;
	return 1;
#else
	(void)j;
	return 0;
#endif
}

/*
 * ATTENTION ON THE NPU, IN FP16, WHICH IS HOW THE VENDOR RUNS IT.
 *
 * 56% of what the vendor's own model file asks this hardware to do is fp16,
 * and 2908 of those dispatches carry oc = head_dim. charsiu has run attention
 * on the CPU, where it is 30 to 52% of a prompt.
 *
 * The shape of it, and why each half is a group:
 *
 *   scores  X = the chunk's q rows for head h, m by head_dim
 *           W = that head's K cache, a (k = head_dim, n = positions) weight
 *           Y = m by positions
 *   softmax on the CPU, in place, over [tlo, pos] with everything else zeroed
 *   values  X = those probabilities, m by positions
 *           W = that head's V cache, a (k = positions, n = head_dim) weight
 *           Y = m by head_dim, straight back into the attention output
 *
 * Every head is independent of every other, so each half is ONE submit and one
 * fence: 2 waits a layer where a loop would pay 2H. That is the whole reason
 * the group exists; the board measured 8 to 19x for it.
 *
 * THE TWO CACHES ARE SHAPED DIFFERENTLY AND ONLY ONE MAY GROW.
 *
 * A GROUP offset does not depend on n while every group of 16 output channels
 * is full, and always depends on k. For the K cache a POSITION is an output
 * channel, so it can be appended to and run at whatever multiple of 16 it has
 * reached. For the V cache a position is part of the reduction, so its k
 * cannot move: it is allocated at the context length and the matmul always
 * runs there, with the probabilities past the last token zeroed by the pack
 * (see xtri0, and the paragraph below). That costs
 * a fetch of the whole V surface every call and buys never repacking.
 *
 * WHY THE PROBABILITIES SIT IN A SCRATCH WHOSE ROWS ARE THE CONTEXT LENGTH
 * APART. They are the values matmul's activation, and that matmul runs at
 * k = the context length, so a row must BE that long.
 *
 * AND WHAT MAKES THE TAIL ZERO MOVED, 2026-09-13. This paragraph used to
 * say the scratch is zeroed once at allocation, rewritten only inside
 * [0, npad), and that "the softmax below masks to [tlo, pos] and zeroes the
 * rest" -- and the second half of that stopped being true when the trailing
 * zero loop was removed. Past pos the scratch now holds the RAW scores the
 * matmul wrote. What makes those columns contribute nothing is the PACK: the
 * values op carries xtri0, and charsiu_fp16_matmul_group memsets from
 * xtri0 + r to the end of the row. The zeros are in the device buffer, not
 * here.
 *
 * Sliding window layers still need nothing special. The scores are computed
 * for every column either way, the softmax masks [0, tlo) to zero itself --
 * that loop is still here, it is only the TRAILING one that went -- and
 * everything past pos is the pack's memset.
 */
/* why a layer did not take the NPU path; one counter each, printed by name */
enum {
	AN_R_SHAPE,      /* no pool, no rows, or more heads than a group holds */
	AN_R_HEAD_DIM,   /* this layer's head_dim is not the one the pool holds */
	AN_R_LAYER,      /* layer index or kv head count outside the pool */
	AN_R_EXTENT,     /* nothing to attend to, or past the K surface */
	AN_R_KV,         /* past the V surface's reduction extent */
	AN_R_UNPACKED,   /* the mirror does not hold the live positions yet */
	AN_R_CEILING,    /* more KV positions than CHARSIU_ATTN_NPU_MAX */
	AN_R_N
};
static const char *const an_reason[AN_R_N] = {
	"shape", "head_dim", "layer index", "K extent", "V extent",
	"not packed", "past the ceiling"
};

struct attn_npu {
	/*
	 * TWO HANDLES ON ONE DEVICE, AND THE REASON IS THE CACHE SYNCS.
	 *
	 * charsiu_bo_prep and _fini are dma_sync over a WHOLE buffer object,
	 * and charsiu_fp16's `want` grows its five buffers and never shrinks
	 * them -- so one handle serving both attention matmuls sizes every
	 * buffer for the larger of the two shapes and then syncs that size for
	 * both. At 852 tokens the scores group needs 393 kB of input and pays
	 * for 5.2 MB; the values group needs 655 kB of output and pays for
	 * 8.6 MB. Thirteen times, each way, four syncs a call.
	 *
	 * This is the third time the tree has met it -- round 318's shared
	 * output buffer and round 366's per-device sizing are the same
	 * sentence -- and the fix is the same one: give each shape its own
	 * buffer object. charsiu_fp16_open_on borrows the device, so the
	 * second handle costs no second file descriptor.
	 *
	 * THE K SURFACES BELONG TO f AND THE V SURFACES TO fv, because a
	 * job names the buffers it reads by handle and a handle is per file.
	 */
	struct charsiu_fp16 *f;        /* the scores matmul: q . K */
	struct charsiu_fp16 *fv;       /* the values matmul: p . V */
	/* the second pair, so one group can be in flight while the other's
	 * answers are being reduced; NULL when CHARSIU_ATTN_PIPE is 1 */
	struct charsiu_fp16 *f2, *fv2;
	struct charsiu_fp16_w **kb, **vb;   /* [n_layer * nkv] */
	unsigned n_layer, nkv, hd, nk, kv, mmax;
	/*
	 * kv IS THE V SURFACE'S REDUCTION EXTENT AND IT USED TO BE THE
	 * CONTEXT LENGTH FOR THE LIFE OF THE RUN.
	 *
	 * The values matmul runs at k = kv whatever the prompt has reached, so
	 * a 2048 context with 916 live positions fetched 2.2x the surface it
	 * needed on EVERY call -- and, because the input surface ceiling is
	 * (k/32)*m <= 5120, it also halved the rows a pass. The board measured
	 * both: Qwen3's fp16 attention is 7.61 ms a row at -c 2048 and 5.97 at
	 * -c 1024, against a CPU arm that does not move (8.46, 8.39).
	 *
	 * So kv now GROWS, on a doubling ladder, up to kvmax. Every growth
	 * repacks the live positions, which is why the ladder doubles: at most
	 * log2 of the context many repacks in a whole run.
	 */
	unsigned kvmax;
	/* the rungs this run actually stood on, because the ladder's shape is
	 * the thing being tuned and a count of repacks does not show it */
	unsigned rung[20], nrung;
	/* the shared buffers have been sized for the widest group this run
	 * will ask for; see attn_reserve_mode */
	int reserved;
	/*
	 * "FELL BACK ON 0" WAS TRUE AND MEANT NOTHING. `fallbacks` counts
	 * the two charsiu_fp16_matmul_group failures and nothing else, while
	 * five earlier `return -1`s send a layer to the CPU without touching
	 * any counter. On gemma-4 that read "ran 77 layers and fell back on 0"
	 * while 308 of 385 layer-calls had silently gone to the CPU, because
	 * its sliding-window layers are head_dim 256 against the 512 this pool
	 * was built for. The number that was printed was the number that was
	 * easy to count.
	 *
	 * One counter a reason, printed with the reason, so a refusal is
	 * visible as a refusal. Same discipline as npudev.c's whine().
	 */
	unsigned long refused[AN_R_N];
	/*
	 * THE LAYER'S OWN HEAD, BESIDE a->hd WHICH IS THE CACHE'S STRIDE.
	 *
	 * They are the same number on every model but gemma4, whose window
	 * layers are 256 long and whose full ones are 512 -- and m->head_dim
	 * is already the LARGER of the two, because the float cache is one
	 * allocation at one stride. That is why a->hd stays what it was: the
	 * cache arithmetic in attn_kcache_at and attn_vcache_at is correct
	 * only at the stride, and indexing it by the live head would make
	 * layer 4 read where layer 0 wrote.
	 *
	 * What was sized by a->hd and should not have been is the MIRROR: a
	 * 256 long head packed into a 512 wide fp16 buffer is 256 columns of
	 * whatever was there. The mirror refused those layers rather than get
	 * it wrong, which was the right call with nothing measured; r394 and
	 * r395 measured it, and the refused head_dim is the one that wins.
	 */
	unsigned *lhd;                      /* [n_layer], this layer's head */
	unsigned char *dirty;               /* a layer with unflushed appends */
	/*
	 * HOW MANY POSITIONS EACH LAYER'S MIRROR ACTUALLY HOLDS.
	 *
	 * The decode path used to append here as well, deliberately, so that a
	 * prompt continued after a generation would not read a cache with a
	 * hole in it. The board priced that: with the mirror on, decode fell
	 * 24.63 to 20.84 tok/s on Qwen3 and 8.70 to 7.57 on Gemma4 -- a
	 * generation paying to fill a surface it never reads, because
	 * attn_npu_layer runs only on the batched path.
	 *
	 * So decode does not append any more, and this is what makes that safe:
	 * the layer notices its mirror is behind and packs the missing
	 * positions out of the float cache, which is written on every path. The
	 * hole is filled where it is needed rather than everywhere it might be.
	 */
	unsigned *packed;                   /* [n_layer], positions mirrored */
	unsigned long layers, fallbacks;
	/* MEASURED, NOT SUBTRACTED. The softmax between the two matmuls was
	 * bounded at first by taking the stage table's attention and removing
	 * what charsiu_fp16_times accounts for -- which is a residual, and
	 * this tree has been wrong three times in one day by calling one a
	 * measurement. It has its own clock now. */
	double t_soft;
	/* and the rest of the layer, so "attention minus what is accounted"
	 * is never again a number anybody reasons from */
	double t_layer, t_kv, t_pack1, t_pack2;
	/* OUTSIDE t_layer ON PURPOSE: a growth is not a layer's work,
	 * it is the ladder's, and charging it to the layer is what would
	 * hide a step that buys extent and pays for it in repacks. */
	double t_grow, t_grow_alloc;
	/* set the moment one growth has to fall back to the packer,
	 * so the line above names the path that was actually run */
	unsigned grow_packed;
	/* HOW MANY SURFACES A RUNG MOVED WITHOUT ALLOCATING ONE. The
	 * difference between this and n_layer * n_kv a rung is what the
	 * ladder still pays the allocator, and a reader who cannot see the
	 * split will read a cheap rung and an expensive one the same way. */
	unsigned long inplace;
	/*
	 * ONE ROW OF EXPONENTIALS PER OP, so the softmax's intermediate
	 * never reaches DRAM. FP16_GROUP_MAX rows of kvmax floats, which at a
	 * 1024 context is 128 kB, and the pool splits the values pack one op
	 * to a worker so no two workers share a row.
	 */
	float *softbuf;
	int off;                            /* tried and refused */
};

/*
 * OFF, auto, OR ON -- AND OFF IS THE DEFAULT FOR A REASON THAT IS NOT SPEED.
 *
 * fp16 attention on the NPU is now a large win on a wide head and a loss on a
 * narrow one, and the board has four points, monotone in head_dim:
 *
 *   hd 256  gemma-3-1b   attention 6.29 -> 1.50, the whole prefill -37%
 *   hd 128  Qwen3-0.6B   attention 8.13 -> 5.51, the whole prefill -14%
 *   hd  64  Llama-3.2-1B attention 2.16 -> 3.72, a LOSS
 *   hd  64  SmolLM2-135M attention 2.59 -> 3.13, a LOSS
 *
 * A wider head is a wider matmul and this hardware wants width.
 *
 * AND THAT IS ONLY HALF A RULE, WHICH `auto` SHIPPED AS THOUGH IT WERE THE
 * WHOLE ONE. Every number above is a 916 or 918 token prompt. On the vendor's
 * protocol -- a 110 token prompt and 64 generated tokens -- the same gate turns
 * the same models ON and LOSES:
 *
 *   Qwen3   TTFT 707 -> 954,  decode 24.63 -> 20.84
 *   Gemma4  TTFT 2408 -> 2527, decode 8.70 -> 7.57
 *   TinyLLAMA and Phi-3.5, which the gate leaves off, do not move at all
 *
 * Two costs the long prompt hid. The mirror has to be BUILT -- every position
 * of every layer packed into the fp16 surfaces -- and on 110 positions that
 * outweighs what the attention saves. And the DECODE path appends to the mirror
 * too (see the call in llama_forward: a prompt continued after a generation
 * would otherwise read a cache with a hole in it), so a generation pays to fill
 * a mirror it never reads.
 *
 * So the envelope is a WIDE HEAD AND A LONG PROMPT, and where the second one
 * starts is not known: 110 loses and 916 wins and nothing has been run in
 * between. `auto` is withdrawn until it is, because a threshold placed between
 * two points eight times apart is the chunk formula again.
 *
 * AND IT IS OFF BY DEFAULT FOR A SEPARATE REASON: it is not bit exact.
 * Everything else turned on in this tree today shipped on a hash that did not
 * move. This computes attention in fp16 where the CPU computes it in fp32, so
 * the text can differ, and that is a call about the answer, not the clock.
 */
/*
 * THE OTHER HALF OF THE RULE IS A LENGTH, AND IT IS MEASURED NOW.
 *
 * `auto` was withdrawn because "head_dim >= 128" was only half of it. r400
 * then measured the other half and got a NEGATIVE answer at head_dim 64: the
 * NPU arm was 1.19 to 1.23 times the CPU arm over an eight-fold range of
 * prompt length, FLAT, and a flat ratio has no crossover to find.
 *
 * THAT ANSWER WAS ABOUT THE CODE, NOT THE HARDWARE, and r401 overturned it.
 * The ratio was flat because the fp16 path's per-element costs -- the pack,
 * the poison, the readback, the softmax between the two matmuls -- grew with
 * the prompt exactly as the CPU arm's arithmetic does. With those on the pool
 * and the poison down to one sentinel a row, the ratio falls with length and
 * crosses:
 *
 *     tokens     52     102     202     452     852
 *     NPU/CPU  1.202   1.182   1.133   1.043   0.967
 *
 * AND THE CROSSOVER MOVES EVERY TIME THE ARM GETS FASTER, so the number
 * here is dated, not derived. Giving each attention matmul its own fp16
 * handle -- so neither sizes the other's buffers for the cache syncs -- moved
 * it again within the same day:
 *
 *     tokens      52     102     202     302     452     852   crossover
 *     first        1.202   1.182   1.133     -     1.043   0.967    ~680
 *     two handles  1.196   1.174   1.108     -     1.002   0.916    ~452
 *     in place     1.204   1.162   1.092     -     0.977   0.886    ~402
 *     final        1.207   1.153   1.087   1.035   0.964   0.864    ~376
 *
 * Llama-3.2-1B, head_dim 64, three repeats an arm, alternating, one boot,
 * clock pinned. The threshold has been re-derived from this curve four times
 * in one day, which is the point: it is a DATED NUMBER, not a derived one.
 *
 * 448 WAS THE NEAREST ROUND NUMBER BELOW THE SHORTEST LENGTH MEASURED TO
 * WIN, AND IT IS 320 NOW. The 448 reading came from a sweep whose CPU column
 * was the EMPTY environment -- which stopped being the CPU arm the moment
 * `auto` became the default, so at 452 and up it was the NPU arm in both
 * columns. r412 re-measured with both arms naming the knob, four repeats,
 * same boot, same binary:
 *
 *     tokens   CPU ms        range     NPU ms        range   margin  spread
 *        252     1766   1744..1786       1759   1754..1766   +0.4%    2.4%
 *        302     2138   2100..2146       2088   2082..2092   +2.3%    2.2%
 *        352     2534   2510..2553       2390   2386..2396   +5.7%    1.7%
 *        452     3402   3359..3415       3036   3026..3044  +10.8%    1.6%
 *
 * THE SPREAD COLUMN IS PART OF THE READING. 302 is ahead in all four pairs
 * and its margin is the size of the noise on the arm it is measured against,
 * so it is level and 320 sits above it. 352 is the shortest length where the
 * margin clears the spread.
 *
 * AND 320 HAD THE DEFECT 448 HAD. It came from r412 section 2, which the
 * round's own header says ran on the r411 shipping binary with nothing
 * rebuilt -- and section 7 of the SAME round landed the in place ladder, which
 * makes this arm faster at every length it is on. Nobody re-ran the threshold.
 * The rule was in this file ("If this arm gets faster again, re-measure") and
 * in that round's section 10, and neither fired, because both halves were
 * right separately and only the ORDER was wrong.
 *
 * RE-MEASURED ON THE ARM THAT SHIPS (r413, commit 58d2d360d971, three GQA
 * models, three repeats an arm alternating, one boot):
 *
 *     tokens   Llama-3.2-1B   Qwen3-0.6B   gemma-3-1b
 *        252         +1.4%        -0.4%        +4.6%
 *        272         +2.9%        +3.5%        +4.8%
 *        302         +5.9%        +6.6%        +7.4%
 *        352         +7.7%       +11.6%        +9.7%
 *
 * GRADED AGAINST 2.5% AND NOT AGAINST THE SPREAD THIS TABLE PRINTS. Three
 * readings put the spread at 0.2 to 1.7%; twenty readings of ONE arm at one
 * length on one boot, changing nothing, put it at 2.5% (r413 section 5). Three
 * samples underestimate it, so the floor is the honest test and 252 is inside
 * it on two of the three models. 272 is the shortest length where all three
 * clear, and that is why this is 272 and not 256.
 *
 * If this arm gets faster again, re-measure. Do not scale this number.
 *
 * AND IT IS LENGTH ONLY, with no head_dim clause, even though r395 found
 * the NPU arm ahead at head_dim 256 -- with the SLOWER code. That inference
 * still holds (nothing here touches the CPU arm, so a faster NPU arm cannot
 * have lost ground), but "still ahead" is not a crossover length, and this
 * board has no head_dim 256 model on it to measure one. A clause nobody has
 * measured is what got `auto` withdrawn the first time.
 */
/* 0 = no cap. See the probe note beside a->mmax. */
static unsigned attn_npu_mmax_cap(void)
{
	static long v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_NPU_MMAX");

		v = e && *e ? atol(e) : 0;
		if (v < 0)
			v = 0;
	}
	return (unsigned)v;
}

/*
 * THE LADDER OVERSHOOTS AND THE HINT SAYS BY HOW MUCH. kv doubles, so a
 * 852 token prompt finishes its prefill on the 1024 rung and every row from
 * position 512 on pays a reduction extent 19% longer than any of them needs.
 * The vendor's own file grows this length in steps of 32 instead.
 *
 * AND THE OBVIOUS FIX IS THE WRONG ONE: starting kv AT the prompt total is
 * SLOWER, not faster. Cost is the sum of kv over positions, so a ladder that
 * begins at 864 charges the first 512 rows 864 apiece where the doubling one
 * charges them 32, 64, ... 512 -- 736k units against 523k, 1.4x worse. What
 * the hint is good for is the CEILING, not the floor: keep the ladder, and
 * refuse to climb past what the prompt will actually use.
 *
 * The step is a knob because the repack is not free either (one BO alloc per
 * layer per kv head, then every live position packed again), so where the
 * optimum sits between "few repacks, much overshoot" and the vendor's 32 is a
 * board question and not an arithmetic one.
 */
/* SEPARATE FROM THE STEP, so an arm can be exactly today: step 200, cap
 * off. Two knobs on one line is how a sweep stops being able to name which
 * half moved. */
static int attn_npu_kv_cap_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_KV_CAP", 1);
	return v;
}

/* the block copy, with an off switch: an arm that cannot be turned off cannot
 * be priced, and this one replaces a path that is known correct */
/*
 * 0 off, 1 at open (measured at -478 ms, see the note by the open-time block),
 * 2 at the first layer call, where m and the prompt's own ceiling are known
 * and the reservation is exactly what growing would have reached.
 */
static int attn_reserve_mode(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_RESERVE");

		v = e && *e ? atoi(e) : 0;
		if (v < 0)
			v = 0;
	}
	return v;
}

static int attn_npu_kv_copy(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_KV_COPY", 1);
	return v;
}

static unsigned attn_npu_kv_step(void)
{
	static long v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_KV_STEP");

		v = e && *e ? atol(e) : 200;
		if (v < 110)
			v = 110;
	}
	return (unsigned)v;
}

static unsigned attn_npu_max_tokens(void)
{
	static long v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_NPU_MAX");

		/* 0, no ceiling, since r494 confirmed the surface fix */
		v = e && *e ? atol(e) : 0;
		if (v < 0)
			v = 0;
	}
	return (unsigned)v;
}

static unsigned attn_npu_min_tokens(void)
{
	static long v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_NPU_MIN");

		v = e && *e ? atol(e) : 272;
		if (v < 0)
			v = 0;
	}
	return (unsigned)v;
}

/*
 * AND A MODEL THAT SHARES NO KV HEAD IS A DIFFERENT QUESTION, WHICH IS
 * WHY IT GETS ITS OWN ANSWER AND NOT A SCALED ONE.
 *
 * r412, 352 tokens, three repeats an arm, arms alternating, one boot:
 *
 *     Phi-3.5-mini    32 heads, 32 kv   8768 -> 10158   -15.9%, spread 1.4%
 *     SmolLM2-1.7B    32 heads, 32 kv   4099 ->  4558   -11.2%, spread 1.5%
 *     Qwen3-0.6B      16 heads,  8 kv   2550 ->  2354    +7.7%, spread 0.6%
 *     Llama-3.2-1B    32 heads,  8 kv   2534 ->  2390    +5.7%, spread 1.7%
 *     gemma-3-1b       4 heads,  1 kv   2489 ->  2280    +8.4%, spread 0.5%
 *
 * The two that lose are exactly the two with no GQA, and the mechanism says
 * why in one line: the mirror costs one pack per position per layer per KV
 * head, and the attention it buys is done per QUERY head. A model that shares
 * nothing pays the whole mirror for the least work.
 *
 * AND THE QUANTITATIVE VERSION OF THAT STORY IS DEAD. "Crossover scales as
 * 1/gqa" was written down before the rows ran and predicted Qwen3 (gqa 2)
 * would lose at 352. It wins by 7.7%. So this is not a scaled threshold. It
 * is a SECOND one, measured on the two models that have it.
 *
 * AND THE FIRST ANSWER TO THIS WAS A REFUSAL, WHICH WAS WRONG WITHIN THE
 * HOUR. It turned the arm off for gqa 1 outright, on the ground that no
 * measured length had it winning -- true of the arm as it stood, and the
 * sentence names its own expiry. The in place ladder landed, nobody re-asked,
 * and the same two models then won:
 *
 *     Phi-3.5-mini   451   11749 -> 11481   +2.3%, spread 0.2%
 *                    851   25964 -> 21985  +15.3%, spread 0.7%
 *     SmolLM2-1.7B   451    5574 ->  5420   +2.8%, spread 1.2%
 *                    851   12859 -> 10358  +19.4%, spread 2.5%
 *
 * 452 is the shortest measured win for both, so 448, by the same rule that
 * puts the other threshold at 320. That it is the SAME 448 this round spent
 * its morning removing is a coincidence and not a vindication: the sweep that
 * produced the old one compared an arm against itself at exactly that length.
 *
 * IT IS TWO MODELS, both 32/32. A gqa 1 model with four heads has never
 * been run, and 352 is a loss for both of these, so the number below is a
 * floor that has been measured from both sides and nothing more.
 */
static unsigned attn_npu_min_tokens_mha(void)
{
	static long v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_NPU_MHA_MIN");

		v = e && *e ? atol(e) : 448;
		if (v < 0)
			v = 0;
	}
	return (unsigned)v;
}

/* how long a prompt this model needs before the arm pays, which is one of two
 * numbers and not a scale between them */
static unsigned attn_npu_min_for(const struct llama_model *m)
{
	unsigned kvh = m->n_head_kv ? m->n_head_kv : m->n_head;

	return kvh >= m->n_head ? attn_npu_min_tokens_mha()
			        : attn_npu_min_tokens();
}

/*
 * AND auto IS THE DEFAULT NOW, WHICH IS THE FIRST TIME THIS ARM HAS BEEN ON
 * WITHOUT BEING ASKED FOR.
 *
 * Ten models on one board, 852 token prompt, clock pinned, auto against the
 * CPU arm. Leading with the one that did not win:
 *
 *     Phi-3.5-mini       -0.3%      SmolLM2-135M      +12.9%
 *     SmolLM2-1.7B       +2.3%      tinyllama-1.1B    +17.0%
 *     Llama-3.2-1B Q4_0 +13.2%      Qwen2.5-1.5B      +17.5%
 *     Llama-3.2-1B Q8_0 +13.5%      gemma-3-1b        +19.8%
 *                                   gemma-4-E2B       +28.5%
 *                                   Qwen3-0.6B        +28.6%
 *
 * The gain tracks attention's SHARE of the prompt, which is why the two that
 * do not move are the two largest models: their matmuls dominate. Nothing
 * loses outside noise, every one is text identical to the CPU arm, and none
 * of the ten refuses a single layer.
 *
 * TWO OF THOSE TEN REACH THIS ARM ONLY FROM 448 TOKENS UP, and the table is
 * kept because it is what was measured. Phi-3.5-mini and SmolLM2-1.7B share no
 * KV head, and r412 found them 15.9% and 11.2% BEHIND the CPU arm at 352
 * tokens and 15.3% and 19.4% AHEAD of it at 852; attn_npu_min_for gives them
 * their own threshold. Their rows above are the two at the top of the "did not
 * win" list, which is the same fact read at one length with a slower arm.
 *
 * AND THE TWO THINGS A DEFAULT HAS TO ANSWER THAT SPEED DOES NOT:
 *
 *   quality  perplexity on tests/corpus/long.txt, batched, Llama-3.2-1B Q4_0:
 *            40.9987 off, 40.9213 on, reproduced exactly twice. Deterministic,
 *            so that is a numerics difference and not an improvement to claim
 *            -- but it is not a cost either, which is the question.
 *   memory   peak 1474 -> 1459 MB on Llama, 2671 -> 2670 on gemma-4.
 *
 * BELOW THE THRESHOLD auto AND off RUN THE SAME CODE. attn_npu_get returns
 * NULL before the mirror is built, so a short prompt is not "about the same
 * speed", it is the same path. That is what makes a default defensible from
 * one board: the change is confined to prompts long enough to have been
 * measured winning.
 *
 * AND IT ONLY REACHES A CALLER THAT SAYS HOW LONG THE PROMPT IS. `auto`
 * needs llama_prefill_hint; a tool that does not call it gets 0 and stays on
 * the CPU arm. That is a deliberate rollout and not an oversight.
 *
 * CHARSIU_ATTN_NPU=0 turns it off, =1 forces it on at every length.
 *
 * 0 off, 1 on for every layer, 2 decide per prompt on its length.
 */
static int attn_npu_want_for(unsigned head_dim)
{
	static int v = -2;

	if (v == -2) {
		const char *e = getenv("CHARSIU_ATTN_NPU");

		if (!e || !*e)
			v = 2;
		else if (!strcmp(e, "auto"))
			v = 2;
		else
			v = atoi(e) != 0;
	}
	(void)head_dim;
	return v;
}



/*
 * A SIMULATION, AND IT MAKES NOTHING FASTER.
 *
 * r404 measured what an int8 or int4 KV surface would be worth on the
 * hardware -- 2.4x on the scores matmul, 1.8x on the values one -- and that is
 * the largest remaining lever on prefill. Building it is a real project: a
 * different packer, a scale per surface, a different weight dtype in the job,
 * and every number in the tree re-measured. This asks the question that gates
 * it, on a desk, before any of that: WHAT DOES IT COST IN QUALITY?
 *
 * CHARSIU_KV_BITS=8 (or 4) rounds each head's hd floats through a symmetric
 * absmax quantiser as they enter the cache, which is exactly what such a
 * surface would hold, and then leaves them as floats. Perplexity then measures
 * the damage with nothing else changed.
 *
 * It is applied BEFORE the mirror is appended as well, so both attention
 * arms see the same numbers. A simulation that only one arm sees would compare
 * two changes at once.
 */
static int kv_bits(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_KV_BITS");

		v = e && *e ? atoi(e) : 0;
		if (v != 4 && v != 8)
			v = 0;
	}
	return v;
}

/*
 * AND THE V SURFACE'S SCALE LIVES ON THE OTHER AXIS, which is what r406
 * flagged and what this answers.
 *
 * The coefficient buffer holds one scale per OUTPUT CHANNEL. For the scores
 * matmul the output channels are POSITIONS, so kv_round above -- one scale a
 * position, shared across head_dim -- is exactly right. For the values matmul
 * they are HEAD_DIM INDICES: one scale per index, shared across every position
 * in the context. A scale shared across a whole context is far coarser than
 * one shared across 64 elements of one position, and V's magnitude varies with
 * position, so r406's values row was a LOWER BOUND on the damage.
 *
 * This simulates the real axis. It keeps the unrounded V in a shadow, tracks a
 * running absmax per channel, and when a channel's max GROWS it re-rounds
 * every earlier position of that channel from the shadow -- which is what a
 * real surface would do, because it would have to repack when its scale moved.
 * The shadow is why: the cache itself holds rounded values by then, and
 * re-rounding a rounded value is not the same operation.
 *
 * It is a simulation and it makes nothing faster. CHARSIU_KV_V_AXIS=chan.
 */
static int kv_v_chan(void)
{
	static int v = -1;

	if (v < 0)
		v = getenv("CHARSIU_KV_V_AXIS")
		    && !strcmp(getenv("CHARSIU_KV_V_AXIS"), "chan");
	return v;
}

struct kv_chan {
	float *orig;       /* the unrounded V, same shape as vcache */
	float *mx;         /* [n_layer][nkv][hd] running absmax */
	size_t cells;
};

static struct kv_chan g_kvc;

static void kv_round_chan(struct llama_state *s, const struct llama_model *m,
			  uint32_t l, uint32_t kh, unsigned hd,
			  unsigned hdmax, int pos, const float *src, int bits)
{
	size_t base = ((size_t)(l * m->n_head_kv + kh) * s->n_ctx);
	float *mx;
	unsigned d;
	int lv = (1 << (bits - 1)) - 1;

	if (!g_kvc.orig) {
		g_kvc.cells = (size_t)m->n_layer * m->n_head_kv
			    * s->n_ctx * hdmax;
		g_kvc.orig = calloc(g_kvc.cells, sizeof(float));
		g_kvc.mx = calloc((size_t)m->n_layer * m->n_head_kv * hdmax,
				  sizeof(float));
		if (!g_kvc.orig || !g_kvc.mx)
			return;
	}
	mx = g_kvc.mx + (size_t)(l * m->n_head_kv + kh) * hdmax;
	memcpy(g_kvc.orig + (base + pos) * hdmax, src, hd * sizeof(float));
	for (d = 0; d < hd; d++) {
		float a = src[d] < 0.0f ? -src[d] : src[d];
		int grew = a > mx[d];

		if (grew)
			mx[d] = a;
		if (mx[d] == 0.0f)
			continue;
		/* EVERY EARLIER POSITION OF THIS CHANNEL, from the shadow.
		 * A real surface repacks when its scale moves, and the cache
		 * holds rounded values by now. */
		if (grew) {
			float sc = mx[d] / (float)lv, inv = 1.0f / sc;
			int q;

			for (q = 0; q < pos; q++) {
				float o = g_kvc.orig[(base + q) * hdmax + d];
				float t = o * inv;
				int r = (int)(t < 0.0f ? t - 0.5f : t + 0.5f);

				s->vcache[(base + q) * hdmax + d] =
					(float)r * sc;
			}
		}
		{
			float sc = mx[d] / (float)lv;
			float t = src[d] / sc;
			int r = (int)(t < 0.0f ? t - 0.5f : t + 0.5f);

			s->vcache[(base + pos) * hdmax + d] = (float)r * sc;
		}
	}
}

static void kv_round(float *dst, const float *src, unsigned hd, int bits)
{
	float mx = 0.0f, sc, inv;
	unsigned i;

	for (i = 0; i < hd; i++) {
		float a = src[i] < 0.0f ? -src[i] : src[i];

		if (a > mx)
			mx = a;
	}
	if (mx == 0.0f) {
		memcpy(dst, src, hd * sizeof(*dst));
		return;
	}
	/* symmetric, so the level count is 2^(bits-1) - 1 either side */
	sc = mx / (float)((1 << (bits - 1)) - 1);
	inv = 1.0f / sc;
	for (i = 0; i < hd; i++) {
		float q = src[i] * inv;
		int r = (int)(q < 0.0f ? q - 0.5f : q + 0.5f);

		dst[i] = (float)r * sc;
	}
}

static int attn_npu_soft_pool(void);
static unsigned attn_pipe_groups(void);

static void attn_npu_free(struct attn_npu *a)
{
	unsigned i;

	if (!a)
		return;
	if (a->layers || a->fallbacks) {
		unsigned long ref = 0;
		int r;

		for (r = 0; r < AN_R_N; r++)
			ref += a->refused[r];
		fprintf(stderr, "charsiu: fp16 attention ran %lu layers, fell "
			"back on %lu, refused %lu\n", a->layers, a->fallbacks, ref);
		if (a->t_layer > 0.0)
			fprintf(stderr, "charsiu:   of %.0f ms in the layer:"
				" kv surfaces %.0f  scores group %.0f"
				"  softmax %.0f (%s)  values group %.0f"
				"  unaccounted %.0f ms\n",
				a->t_layer, a->t_kv, a->t_pack1, a->t_soft,
				attn_npu_soft_pool() ? "pooled" : "one core",
				a->t_pack2, a->t_layer - a->t_kv - a->t_pack1
					  - a->t_soft - a->t_pack2);
		if (a->nrung) {
			unsigned r2;

			fprintf(stderr, "charsiu:   V surface ladder:");
			for (r2 = 0; r2 < a->nrung; r2++)
				fprintf(stderr, " %u", a->rung[r2]);
			fprintf(stderr, "  (%u repacks, %.0f ms: %.0f in"
				" alloc, %.0f in %s; %lu of %u surfaces"
				" moved in place)\n", a->nrung - 1,
				a->t_grow, a->t_grow_alloc,
				a->t_grow - a->t_grow_alloc,
				a->grow_packed ? "the packer" : "block copy",
				a->inplace,
				(a->nrung - 1) * a->n_layer * a->nkv);
		}
		/* BY REASON, because "refused 308" is the number that made
		 * gemma-4 look like a head_dim 512 measurement when 28 of its
		 * 35 layers are head_dim 256 and never reached the hardware. */
		for (r = 0; r < AN_R_N; r++)
			if (a->refused[r])
				fprintf(stderr, "charsiu:   %-12s %lu\n",
					an_reason[r], a->refused[r]);
	}
	/* BEFORE THE BUFFERS GO. A layer that gave up mid group left a job
	 * writing into an output buffer this is about to free. */
	charsiu_fp16_drain(a->f);
	charsiu_fp16_drain(a->fv);
	charsiu_fp16_drain(a->f2);
	charsiu_fp16_drain(a->fv2);
	for (i = 0; a->f && i < a->n_layer * a->nkv; i++) {
		if (a->kb)
			charsiu_fp16_w_free(a->f, a->kb[i]);
		if (a->vb)
			charsiu_fp16_w_free(a->fv, a->vb[i]);
	}
	/* fv FIRST. It BORROWS f's device, and charsiu_fp16_close on the
	 * owner closes that device -- the other order frees fv's buffer
	 * objects through a file descriptor that is already shut. Same rule
	 * for the second pair: every borrower before the owner. */
	if (a->fv2)
		charsiu_fp16_close(a->fv2);
	if (a->f2)
		charsiu_fp16_close(a->f2);
	if (a->fv)
		charsiu_fp16_close(a->fv);
	if (a->f)
		charsiu_fp16_close(a->f);
	free(a->kb);
	free(a->vb);
	free(a->lhd);
	free(a->dirty);
	free(a->packed);
	free(a->softbuf);
	free(a);
}

/*
 * ONE ATTEMPT, THEN NEVER AGAIN. Opening the device and allocating a few
 * hundred buffer objects is not something to retry a token at a time, so a
 * refusal is recorded in the handle and every later call reads it.
 */
/* defined with the ladder it belongs to; the mirror is allocated here and
 * climbed there, and both have to agree about the ceiling */
static unsigned attn_npu_kv_room(const struct llama_state *s,
				 const struct attn_npu *a);

static struct attn_npu *attn_npu_get(struct llama_state *s)
{
	const struct llama_model *m = s->m;
	struct attn_npu *a;
	unsigned hd, i, nbuf;
	size_t mb;

	if (s->anpu) {
		/*
		 * A MIRROR ONE LONG PROMPT BUILT IS NOT THE NEXT SHORT ONE'S.
		 * The threshold was only asked until a mirror existed, so in a
		 * server every prompt after the first long one took this arm.
		 * TaishanPi 3M, Qwen3-0.6B, new tokens at the position they
		 * end at, mirror against CPU attention, seconds:
		 *
		 *    119 at  129   0.64  0.43      68 at 1387   0.64  1.18
		 *     25 at  576   0.62  0.30     154 at 1536   1.44  2.84
		 *     25 at 1339   1.03  0.52
		 *
		 * The CPU's side is rows times positions, so that is what is
		 * asked: as much of it as a new prompt of the threshold's length
		 * has. Building one still takes the length, below.
		 */
		if (s->mirror_again && s->prompt_total > 0 && m &&
		    attn_npu_want_for(m->head_dim) == 2) {
			uint64_t n = (uint64_t)s->prompt_total;
			uint64_t t = attn_npu_min_for(m);

			if (n * (2 * (uint64_t)s->prompt_pos + n) < t * t)
				return NULL;
		}
		return s->anpu->off ? NULL : s->anpu;
	}
	/* the model FIRST, because `auto` is a decision about its head_dim
	 * and there is nothing to decide without it */
	if (!m)
		return NULL;
	{
		int want = attn_npu_want_for(m->head_dim ? m->head_dim
					     : m->n_embd / m->n_head);

		if (!want)
			return NULL;
		/*
		 * NO NPU MEANS NO NPU. Without the pool's device this used to
		 * open one of its own (the probes' path below), so a run with
		 * CHARSIU_NPU unset or 0 -- the CPU arm of every comparison --
		 * still put a long prompt's attention on the hardware in fp16.
		 * r487 found it that way: the "CPU only" arm varied run to run
		 * exactly like the NPU arm, and CHARSIU_ATTN_NPU=0 was the only
		 * arm that repeated. `auto` now needs CHARSIU_NPU on; an
		 * explicit CHARSIU_ATTN_NPU=1 still opens its own device, which
		 * is what the probes ask for.
		 */
		if (want == 2 && !charsiu_env_flag("CHARSIU_NPU", 0))
			return NULL;
		/*
		 * THE DECISION IS HERE, BEFORE THE MIRROR EXISTS, AND THAT
		 * IS THE WHOLE POINT. r401 put the length test inside
		 * attn_npu_layer instead and measured it: at 202 tokens every
		 * threshold cost 107 ms MORE than the CPU arm while refusing
		 * every single layer, because the K and V surfaces are still
		 * allocated and still fed by attn_npu_append, which builds the
		 * mirror itself. A refusal that leaves the cost behind is not
		 * a refusal.
		 *
		 * AND IT IS ALL OR NOTHING FOR THE PROMPT. Choosing per
		 * chunk sounds better and is not: at 852 tokens no threshold
		 * beat simply being on (7755 to 7911 against 7782), because
		 * the early chunks lose little and the upkeep is paid either
		 * way.
		 */
		if (want == 2 && (s->prompt_total <= 0 ||
				  (unsigned)s->prompt_total
					< attn_npu_min_for(m)))
			return NULL;
		/*
		 * AND A CEILING, CHARSIU_ATTN_NPU_MAX (KV positions; default 0 =
		 * none since r494), WHICH WAS 512 WHILE PAST IT THE ANSWER WAS WRONG.
		 *
		 * r492 (TaishanPi 3M, Qwen3-0.6B, 1788-token prompt,
		 * CHARSIU_ATTN_NPU_CHECK=2 on layers 14 and 0): every chunk
		 * ending at or below 456 positions matched a CPU emulation of
		 * the fp16 path to rms 1e-6 and repeated to the bit; every chunk
		 * from 456..603 on had 3800-8600 cells that differed between two
		 * runs on the same inputs and values like 887, 1001, 6539 where
		 * the emulation says 1 or 2 -- 55 to 97 thousand cells a chunk
		 * over 1% of their row. That is corruption, and it is why the
		 * text never repeated past it (r484, r487; r492's 1014-token
		 * prompt did not repeat either). The last good chunk kept the V
		 * surface on its 512 rung and the scores under 464 columns; the
		 * first bad one is the first on the 1024 rung (the values matmul
		 * reduces over 1024 and its fp16 weight surface is 256 KB a head
		 * against 128). The cause, read off the code: the row block was
		 * sized with k in fp16 elements against a ceiling measured in
		 * bytes, so that chunk asked the hardware for a 9472-entry input
		 * surface where 5120 is the last value measured right -- see the
		 * note where a->mmax is set, now fixed, and the guard in
		 * charsiu_fp16_matmul_group_submit. r494 (TaishanPi 3M) ran the
		 * fix: bare matmuls exact within 5120 surface entries, all 72
		 * chunks of a 1788-token prompt identical across NPU runs (gap
		 * to the fp16 emulation 0.054), 1014- and 1125-token prompts
		 * repeating. So the default ceiling is 0, none; the knob and
		 * the submit-time guard stay. With a ceiling set, the gate here refuses a prompt longer than the
		 * ceiling, so no mirror is built for it, and attn_npu_layer
		 * refuses any chunk whose END passes it (a second turn on a long
		 * context). r487 priced the CPU arm at 23.7-24.2 s against
		 * 11.7-12.1 s for 1788 tokens -- that speed was a wrong answer.
		 */
		if (want == 2 && attn_npu_max_tokens() &&
		    (unsigned)s->prompt_total > attn_npu_max_tokens()) {
			static int said;

			if (!said++)
				fprintf(stderr, "charsiu: a %d-token prompt's "
					"attention stays on the CPU, above the "
					"ceiling CHARSIU_ATTN_NPU_MAX=%u KV "
					"positions sets (0 or unset: none)\n",
					s->prompt_total,
					attn_npu_max_tokens());
			return NULL;
		}
	}
	a = calloc(1, sizeof(*a));
	if (!a)
		return NULL;
	s->anpu = a;
	a->off = 1;                       /* until everything below works */
	/* the cache's stride, which is what the float cache is written at:
	 * a window layer with a smaller head_dim refuses in attn_npu_layer
	 * rather than being squeezed in beside it */
	hd = m->head_dim ? m->head_dim : m->n_embd / m->n_head;
	a->hd = hd;
	a->nkv = m->n_head_kv;
	a->n_layer = m->n_layer;
	a->nk = ((unsigned)s->n_ctx + 15u) & ~15u;
	a->kvmax = ((unsigned)s->n_ctx + 31u) & ~31u;
	/* the smallest rung the unit will take; attn_npu_fit climbs from here */
	a->kv = a->kvmax < 32u ? a->kvmax : 32u;
	a->rung[a->nrung++] = a->kv;
	/*
	 * THE SURFACE CEILING IS WHAT CAPS THE ROW BLOCK. The hardware takes
	 * an input surface of up to 5120 CBUF entries -- measured, and the
	 * vendor's own file never exceeds it -- and the values matmul's k is
	 * the V surface's extent.
	 *
	 * IN BYTES, AND AN fp16 ELEMENT IS TWO OF THEM. The ceiling was
	 * measured on int8, where npudev writes it (k_bytes / 32) * m, and
	 * this copied the formula with k in ELEMENTS: every row block was
	 * allowed twice the surface the hardware takes. At a 512 rung that
	 * was 320 rows and the 148-row chunk stayed at 4736 entries, inside
	 * the line; at the 1024 rung it allowed 160 and the same chunk asked
	 * for 9472, in the region npudev measured WRONG (6144 and up). r492
	 * saw exactly that: exact to rms 1e-6 through the 304..455 chunk,
	 * values of 887 to 8356 against an emulation of 1 to 2 from the
	 * first chunk on the 1024 rung. (k * 2 / 32) * m is the surface.
	 */
	a->mmax = a->kv ? 5120u / (a->kv / 16u) : 0;
	/*
	 * A PROBE, AND IT ONLY EVER MAKES THINGS SMALLER. The fp16 attention
	 * fence is 2881 us for a 32 task submit whose tasks are 2.3 MMAC each
	 * -- about 4.6 us of arithmetic at the rate the int4 path gets out of
	 * the same silicon in the same process. If that 90 us a task is
	 * overhead rather than work, then halving mmax should roughly DOUBLE
	 * the fence at constant total arithmetic, and the answer decides
	 * whether merging heads is worth writing.
	 */
	if (attn_npu_mmax_cap() && a->mmax > attn_npu_mmax_cap())
		a->mmax = attn_npu_mmax_cap();
	if (hd < 32 || a->nk < 32 || a->kv < 32 || !a->nkv || !a->mmax)
		return NULL;
	a->lhd = calloc(a->n_layer, sizeof(*a->lhd));
	if (!a->lhd)
		return NULL;
	/* a layer that states nothing takes the model's, which is the rule
	 * llama_load already applies when it fills L->head_dim */
	for (i = 0; i < a->n_layer; i++) {
		a->lhd[i] = m->layers && m->layers[i].head_dim
			  ? m->layers[i].head_dim : hd;
		if (a->lhd[i] < 32 || a->lhd[i] > hd)
			return NULL;    /* below the atom, or wider than the
					 * stride the cache was built at */
	}
	/* the CEILING is what the memory cap has to be judged against: kv
	 * starts at one rung but a long enough run climbs to kvmax, and a cap
	 * that only checked the first rung would refuse later, mid answer.
	 * AND IT IS SUMMED PER LAYER NOW. Sizing every layer at the stride
	 * over-counted gemma4 by a third -- 28 of its 35 layers mirror a 256
	 * long head, not the 512 the cache is strided at -- which is a cap
	 * that refuses a run the hardware would have taken. */
	mb = 0;
	for (i = 0; i < a->n_layer; i++)
		mb += (size_t)a->nkv * ((size_t)a->lhd[i] * a->nk
					+ (size_t)a->kvmax * a->lhd[i]) * 2;
	{
		const char *e = getenv("CHARSIU_ATTN_NPU_MB");
		size_t cap = (size_t)(e ? atoi(e) : 2048) * 1024 * 1024;

		if (mb > cap) {
			fprintf(stderr, "charsiu: the fp16 KV mirror wants "
				"%zu MB and the cap is %zu; set "
				"CHARSIU_ATTN_NPU_MB or a smaller context\n",
				mb / (1024 * 1024), cap / (1024 * 1024));
			return NULL;
		}
	}
	/* BORROW THE POOL'S DEVICE. Opening a second one costs decode 12 to
	 * 14% for a handle it never submits through; see charsiu_fp16_open_on */
	a->f = charsiu_fp16_open_on(charsiu_npu_device(s->pool.dev));
	if (!a->f)
		a->f = charsiu_fp16_open();   /* no pool: the probes' path */
	if (a->f) {
		a->fv = charsiu_fp16_open_on(charsiu_fp16_device(a->f));
		charsiu_fp16_name(a->f, "scores");
		charsiu_fp16_name(a->fv, "values");
		if (!a->fv) {
			charsiu_fp16_close(a->f);
			a->f = NULL;
		}
	}
	/* THE SECOND PAIR ONLY WHEN IT WILL BE USED. They borrow the same
	 * device, but each carries its own five shared buffers, and a unit
	 * that is never submitted through still pays for them. */
	if (a->f && attn_pipe_groups() > 1) {
		a->f2 = charsiu_fp16_open_on(charsiu_fp16_device(a->f));
		a->fv2 = charsiu_fp16_open_on(charsiu_fp16_device(a->f));
		charsiu_fp16_name(a->f2, "scores2");
		charsiu_fp16_name(a->fv2, "values2");
		if (!a->f2 || !a->fv2) {
			fprintf(stderr, "charsiu: the pipelined attention "
				"wanted a second unit pair and did not get "
				"it; running one group\n");
			charsiu_fp16_close(a->fv2);
			charsiu_fp16_close(a->f2);
			a->f2 = a->fv2 = NULL;
		}
	}
	if (!a->f)
		return NULL;
	nbuf = a->n_layer * a->nkv;
	a->kb = calloc(nbuf, sizeof(*a->kb));
	a->vb = calloc(nbuf, sizeof(*a->vb));
	a->dirty = calloc(a->n_layer, 1);
	a->packed = calloc(a->n_layer, sizeof(*a->packed));
	a->softbuf = calloc((size_t)FP16_GROUP_MAX * a->kvmax,
			    sizeof(*a->softbuf));
	if (!a->kb || !a->vb || !a->dirty || !a->packed || !a->softbuf)
		return NULL;
	for (i = 0; i < nbuf; i++) {
		unsigned lhd = a->lhd[i / a->nkv];

		a->kb[i] = charsiu_fp16_w_alloc(a->f, lhd, a->nk);
		/* THE ROOM IS TAKEN ONCE, HERE, so the first rung is
		 * already an in place move. The K surface needs none: its
		 * growth is along n, which no offset depends on. */
		a->vb[i] = charsiu_fp16_w_alloc_room(a->fv, a->kv, lhd,
						     attn_npu_kv_room(s, a));
		if (!a->kb[i] || !a->vb[i]) {
			fprintf(stderr, "charsiu: the fp16 KV mirror ran out "
				"at buffer %u of %u\n", i, nbuf);
			return NULL;
		}
	}
	a->off = 0;
	/*
	 * RESERVED AT THE WIDEST GROUP, AND IT LOSES. DEFAULT OFF.
	 *
	 * The idea was sound and the size was not. Growing into the buffers
	 * costs 73 ms of `plan` on the scores unit and 19 on the values one at
	 * 852 tokens -- five reallocations of five buffer objects, the largest
	 * 21 MB -- and reserving removes all of it: plan 73 -> 1, 19 -> 1.
	 *
	 * It also made every prep and every fini charge the RESERVED size.
	 * Same binary, 852 tokens, three repeats:
	 *
	 *     CHARSIU_ATTN_RESERVE=1   PIPE=1 7027  PIPE=2 6794
	 *     CHARSIU_ATTN_RESERVE=0   PIPE=1 6661  PIPE=2 6316
	 *
	 * 478 ms, and the stage table says where: the scores fence 503 -> 738
	 * and the values psync 67 -> 167, both whole-buffer dma_syncs.
	 *
	 * THE SIZE IS THE FAULT, NOT THE IDEA. The ceiling arithmetic below
	 * is right about the LADDER -- m * n is the same 160 * 1024 on every
	 * rung -- and wrong about the caller: charsiu_run's prefill chunk is
	 * 80 rows, so a real group is 80 * 864 and this reserves 2.4x it. A
	 * version that waits for the first layer call and reserves at ITS m
	 * would be correctly sized, and has not been measured.
	 *
	 * This is the fourth time this tree has paid a whole-buffer sync for a
	 * buffer bigger than the work: see the note in npufp16.c.
	 */
	{
		unsigned mm = a->kvmax >= 32 ? 5120u / (a->kvmax / 32u) : 1;
		unsigned nops = m->n_head ? m->n_head : 1;
		unsigned G = a->f2 && a->fv2 ? attn_pipe_groups() : 1;
		struct charsiu_fp16_op r[FP16_GROUP_MAX];

		if (attn_npu_mmax_cap() && mm > attn_npu_mmax_cap())
			mm = attn_npu_mmax_cap();
		if (nops > FP16_GROUP_MAX)
			nops = FP16_GROUP_MAX;
		/* A UNIT ONLY EVER SEES ITS OWN GROUP, so reserving the
		 * whole head count would allocate twice what any of them
		 * runs */
		if (G > 1)
			nops = (nops + G - 1) / G;
		if (mm && a->nk >= 32 && hd >= 32 &&
		    attn_reserve_mode() == 1) {
			for (i = 0; i < nops; i++) {
				memset(&r[i], 0, sizeof(r[i]));
				r[i].m = mm;
				r[i].k = hd;
				r[i].n = a->nk;
				r[i].Wbuf = a->kb[0];
			}
			charsiu_fp16_reserve(a->f, r, nops);
			if (a->f2)
				charsiu_fp16_reserve(a->f2, r, nops);
			for (i = 0; i < nops; i++) {
				r[i].k = a->kvmax;
				r[i].n = hd;
				r[i].Wbuf = a->vb[0];
			}
			charsiu_fp16_reserve(a->fv, r, nops);
			if (a->fv2)
				charsiu_fp16_reserve(a->fv2, r, nops);
		}
	}
	charsiu_note("attention: the fp16 mirror is open", a->n_layer, a->nkv);
	return a;
}

/*
 * One position of the float V cache, addressed the way attn_block_heads and
 * attn_heads address it. `a->hd` IS the cache's stride hdmax -- attn_npu_get
 * builds it from the same expression llama_forward does and refuses any layer
 * whose head differs -- so this needs no new field to stay in step with them.
 */
static const float *attn_vcache_at(struct llama_state *s, unsigned l,
				   unsigned kh, unsigned hd, unsigned pos)
{
	if (kv_posmajor()) {
		size_t kvdim = (size_t)s->anpu->nkv * hd;

		return s->vcache + (size_t)l * s->n_ctx * kvdim
		     + (size_t)kh * hd + (size_t)pos * kvdim;
	}
	return s->vcache
	     + ((size_t)l * s->anpu->nkv + kh) * s->n_ctx * hd
	     + (size_t)pos * hd;
}

/* the same position of the float K cache; the two caches share a layout */
static const float *attn_kcache_at(struct llama_state *s, unsigned l,
				   unsigned kh, unsigned hd, unsigned pos)
{
	if (kv_posmajor()) {
		size_t kvdim = (size_t)s->anpu->nkv * hd;

		return s->kcache + (size_t)l * s->n_ctx * kvdim
		     + (size_t)kh * hd + (size_t)pos * kvdim;
	}
	return s->kcache
	     + ((size_t)l * s->anpu->nkv + kh) * s->n_ctx * hd
	     + (size_t)pos * hd;
}

/*
 * GROW THE V SURFACE TO COVER `want` POSITIONS, REPACKING WHAT IS LIVE.
 *
 * A GROUP offset depends on the reduction extent, so every element of the V
 * surface moves when kv changes and there is no incremental form of this. What
 * makes it affordable is the LADDER: kv doubles, so a run reaches the context
 * length in at most log2 of it many repacks, and each one costs a pass over the
 * positions that already exist.
 *
 * THE REPACK CALLS THE SAME PACKER THE APPEND DOES. It would be easy to
 * write the new layout out by hand here and easy to get it wrong; instead this
 * walks the float V cache -- which is the source of truth and is written on
 * every path -- and hands each position to charsiu_fp16_pack_vcol exactly as
 * attn_npu_append does. There is one layout in this file and this is not a
 * second copy of it.
 *
 * AND THE PROBABILITY SCRATCH IS RE-ZEROED. Its rows are kv apart, so a
 * changed kv reinterprets every byte in it; the zeros past the last token are
 * what makes the values matmul legal (see the note in attn_npu_layer), and a
 * stale row boundary would put the previous rung's numbers where those zeros
 * have to be. Its SIZE does not change -- mmax * kv is 5120 * 32 whatever rung
 * this is on -- so this is a memset and not a reallocation.
 *
 * Returns 0 if kv now covers `want`, -1 if it cannot.
 */
static double attn_npu_now_ms(void);

/*
 * THE ROOM A V SURFACE CAN BE GIVEN UP FRONT, which is the prompt's own
 * ceiling and nothing else. A surface allocated with this much room climbs the
 * ladder WHERE IT LIES: charsiu_fp16_regrow_vcols moves the blocks in place
 * and charsiu_fp16_w_set_k says the layout changed. What that removes is an
 * allocation and a free of n_layer * n_kv buffer objects at every rung --
 * 128 of them on Llama-3.2-1B and 1024 on a 32 layer model with no GQA, which
 * is why the models that lose to this arm are exactly the ones without GQA.
 *
 * 0 MEANS "NO ROOM TO RESERVE" and the caller allocates a fresh surface at
 * each rung, which is what this did before. That is the honest answer when
 * there is no prompt hint: the ladder then has no ceiling to aim at, and
 * reserving kvmax would allocate the whole context for a prompt that may be
 * twenty tokens long.
 *
 * AND IT IS GATED ON THE BLOCK COPY. In place growth is the block copy; with
 * the copier off the packer rewrites every live position, which in the same
 * buffer would leave the bytes past `live` as they were.
 */
static unsigned attn_npu_kv_room(const struct llama_state *s,
				 const struct attn_npu *a)
{
	unsigned cap;

	if (!attn_npu_kv_copy() || !attn_npu_kv_cap_on() ||
	    s->prompt_total <= 0)
		return 0;
	cap = ((unsigned)s->prompt_total + 31u) & ~31u;
	if (cap > a->kvmax)
		cap = a->kvmax;
	return cap;
}

static int attn_npu_fit(struct llama_state *s, struct attn_npu *a,
			unsigned want)
{
	unsigned kv = a->kv, i, l, kh, p;
	/* every position already in the float cache; this one is not in it
	 * yet, which is why the packer below stops one short of `want` */
	unsigned live = want ? want - 1 : 0;
	int copied = attn_npu_kv_copy();
	double tg0, tg1, tga = 0.0;
	unsigned step = attn_npu_kv_step();
	unsigned room;
	unsigned cap = (s->prompt_total > 0 && attn_npu_kv_cap_on())
		     ? (((unsigned)s->prompt_total + 31u) & ~31u) : 0u;

	if (cap > a->kvmax)
		cap = a->kvmax;
	if (want <= a->kv)
		return 0;
	if (want > a->kvmax)
		return -1;
	while (kv < want) {
		unsigned nx = (unsigned)(((uint64_t)kv * step) / 100u);

		/* 32 is the surface's grain and also the smallest step that
		 * makes progress, so a step percentage that rounds down to
		 * nothing still climbs */
		nx = (nx + 31u) & ~31u;
		if (nx <= kv)
			nx = kv + 32u;
		kv = nx;
		if (kv >= a->kvmax) {
			kv = a->kvmax;
			break;
		}
	}
	/*
	 * THE PROMPT'S OWN CEILING, AND ONLY WHILE THE PROMPT IS WHAT IS
	 * BEING SERVED. `want` past it means generation has run off the end of
	 * the hint, and then the ladder is all there is again.
	 */
	if (cap && want <= cap && kv > cap)
		kv = cap;
	if (kv > a->kvmax)
		kv = a->kvmax;

	tg0 = attn_npu_now_ms();
	room = attn_npu_kv_room(s, a);
	for (i = 0; i < a->n_layer * a->nkv; i++) {
		struct charsiu_fp16_w *w;
		unsigned lhd = a->lhd[i / a->nkv];
		double ta;

		/*
		 * THE RUNG THAT COSTS NO BUFFER OBJECT. If this surface was
		 * allocated with room for the new extent, the blocks move
		 * where they lie and set_k records the new layout. A refusal
		 * from either falls through to the allocating path below,
		 * which is always correct.
		 */
		if (copied && charsiu_fp16_w_room(a->vb[i]) >= kv) {
			uint16_t *vm = charsiu_fp16_w_map(a->vb[i]);
			int ok;

			if (live) {
				ok = !charsiu_fp16_regrow_vcols(vm, kv, vm,
						a->kv, lhd, live);
			} else {
				/* nothing packed yet, so nothing to move --
				 * but a surface reused between two prompts
				 * still holds the last one's bytes, and the
				 * new layout would expose them. */
				struct charsiu_matmul mr = { 1, kv, lhd,
						CHARSIU_FP16, CHARSIU_FP16 };

				memset(vm, 0, charsiu_weight_bytes(&mr));
				ok = 1;
			}
			if (ok && !charsiu_fp16_w_set_k(a->vb[i], kv)) {
				a->inplace++;
				continue;
			}
			/*
			 * AND A FAILURE HERE POISONS THE COPY PATH BELOW.
			 * charsiu_fp16_regrow_vcols validates before it moves
			 * anything, but a refusal from inside the loop would
			 * leave this surface half moved -- and the allocating
			 * path would then copy those bytes into the new buffer
			 * and never know. The packer reads the float cache,
			 * which is whole either way, so that is what has to
			 * run.
			 */
			copied = 0;
		}
		ta = attn_npu_now_ms();
		w = charsiu_fp16_w_alloc_room(a->fv, kv, lhd, room);

		if (!w) {
			fprintf(stderr, "charsiu: the fp16 V surface would not "
				"grow to %u positions\n", kv);
			return -1;
		}
		tga += attn_npu_now_ms() - ta;
		/*
		 * THE RUNG'S BYTES ARE THE NEXT RUNG'S BYTES AT ANOTHER
		 * BASE. The padded extent appears in one term of the offset,
		 * so the positions already packed are already in order and
		 * only the output channel groups move. tests/fp16_regrow.c
		 * holds that against the packer, 1584 shapes byte for byte.
		 *
		 * BEFORE THE FREE, obviously, and out of the map that is
		 * about to go away. A refusal here is not a fault: `copied`
		 * falls to 0 and the packer below does the whole job.
		 */
		if (copied && live
		    && charsiu_fp16_regrow_vcols(charsiu_fp16_w_map(w), kv,
				charsiu_fp16_w_map(a->vb[i]), a->kv,
				lhd, live))
			copied = 0;
		charsiu_fp16_w_free(a->fv, a->vb[i]);
		a->vb[i] = w;
	}
	a->kv = kv;
	if (a->nrung < sizeof(a->rung) / sizeof(a->rung[0]))
		a->rung[a->nrung++] = kv;
	a->mmax = 5120u / (kv / 16u);   /* fp16: two bytes an element, see the open */
	if (attn_npu_mmax_cap() && a->mmax > attn_npu_mmax_cap())
		a->mmax = attn_npu_mmax_cap();
	if (!a->mmax)
		return -1;

	/* every position that already exists, through the packer the append
	 * path uses, out of the float cache that both paths write -- unless
	 * the block copy above already moved them all */
	for (l = 0; !copied && l < a->n_layer; l++) {
		for (kh = 0; kh < a->nkv; kh++) {
			uint16_t *map = charsiu_fp16_w_map(
					a->vb[l * a->nkv + kh]);

			/* TWO DIFFERENT WIDTHS ON ONE LINE: the mirror is
			 * packed at the LAYER's head and the float cache is
			 * addressed at the STRIDE. They differ on gemma4. */
			for (p = 0; p < live; p++)
				charsiu_fp16_pack_vcol(map, a->kv, a->lhd[l], p,
					attn_vcache_at(s, l, kh, a->hd, p));
		}
	}
	/* EITHER WAY. The surface moved, so every layer's upload is stale
	 * whether the bytes got there by a copy or by the packer. */
	for (l = 0; l < a->n_layer; l++)
		a->dirty[l] = 1;
	a->grow_packed += !copied;
	tg1 = attn_npu_now_ms();
	a->t_grow += tg1 - tg0;
	/* alloc and free against pack, because the two have different fixes:
	 * one is 128 buffer objects a rung, the other is every live position */
	a->t_grow_alloc += tga;
	charsiu_note("attention: the V surface grew", kv, a->mmax);
	return 0;
}

/*
 * One position of one head, into both caches, where llama.c already writes the
 * float ones. The layouts are charsiu_fp16_pack_krow and _vcol; the runtime
 * does not restate them.
 */
static void attn_npu_append(struct llama_state *s, uint32_t l, uint32_t kh,
			    uint32_t hd, int pos, const float *k,
			    const float *v)
{
	struct attn_npu *a = attn_npu_get(s);
	unsigned i;

	if (!a || pos < 0 || (unsigned)pos >= a->nk)
		return;
	if (l >= a->n_layer || kh >= a->nkv || hd != a->lhd[l])
		return;
	/* the ladder is climbed HERE, where the first position that does not
	 * fit arrives, and the repack covers [0, pos) -- which is every
	 * position already in the float cache, this one not being in it yet */
	if ((unsigned)pos >= a->kv && attn_npu_fit(s, a, (unsigned)pos + 1))
		return;
	i = l * a->nkv + kh;
	charsiu_fp16_pack_krow(charsiu_fp16_w_map(a->kb[i]), a->lhd[l], a->nk,
			       (unsigned)pos, k);
	charsiu_fp16_pack_vcol(charsiu_fp16_w_map(a->vb[i]), a->kv, a->lhd[l],
			       (unsigned)pos, v);
	a->dirty[l] = 1;
	/* ON THE LAST KV HEAD, because a position is only mirrored once
	 * every head of it is, and the catch-up below trusts this number.
	 * AND ONLY WHEN IT IS THE NEXT ONE: decode and verify passes do not
	 * append, so the first chunk of a later prompt arrives above a gap,
	 * and moving the mark over it would tell the catch-up the generated
	 * positions were already packed. */
	if (kh + 1 == a->nkv && a->packed[l] == (unsigned)pos)
		a->packed[l] = (unsigned)pos + 1;
}

/*
 * FILL WHAT DECODE NO LONGER APPENDS, WHERE IT IS NEEDED.
 *
 * Every position of this layer below `need` has to be in the mirror before the
 * layer runs, and the ones a generation produced are not: decode stopped
 * appending because it was paying to fill a surface only the batched path
 * reads. They are all in the FLOAT caches, which every path writes, so they are
 * packed here through the same two packers the append path uses -- there is one
 * copy of those layouts in this file and this is not a second.
 *
 * The cost lands on the first batched layer after a generation, once, instead
 * of on every token of it.
 */
static void attn_npu_catchup(struct llama_state *s, struct attn_npu *a,
			     unsigned l, unsigned need)
{
	unsigned kh, p;

	if (a->packed[l] >= need)
		return;
	if (need > a->nk || need > a->kv)
		return;                 /* the caller refuses on the same test */
	for (kh = 0; kh < a->nkv; kh++) {
		unsigned i = l * a->nkv + kh;
		uint16_t *km = charsiu_fp16_w_map(a->kb[i]);
		uint16_t *vm = charsiu_fp16_w_map(a->vb[i]);

		for (p = a->packed[l]; p < need; p++) {
			charsiu_fp16_pack_krow(km, a->lhd[l], a->nk, p,
					       attn_kcache_at(s, l, kh,
							      a->hd, p));
			charsiu_fp16_pack_vcol(vm, a->kv, a->lhd[l], p,
					       attn_vcache_at(s, l, kh,
							      a->hd, p));
		}
	}
	charsiu_note("attention: the mirror caught up", l, need - a->packed[l]);
	a->packed[l] = need;
	a->dirty[l] = 1;
}

/*
 * THE SOFTMAX BETWEEN THE TWO MATMULS WAS THE BIGGEST THING IN THIS ARM
 * AND NOTHING WAS COUNTING IT.
 *
 * The fp16 counters account for 2129 ms of an 852 token prompt's attention;
 * the stage table puts the whole stage at 4669 ms. The other 2540 ms is the
 * loop below, and it was a bare `for (h) for (r)` -- the one stage of this
 * path that never used the pool, sitting between two that do. Same shape as
 * `silu * up`, which was 11% of a batched prompt for the same reason.
 *
 * A unit is one (head, row). Rows cost O(pos), so a worker handed a
 * contiguous span would be unbalanced if the span were part of a head -- but
 * H * m units over four workers is whole heads each, and every head has the
 * same distribution of rows, so the split is even by construction.
 */
static double attn_npu_now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

struct attn_npu_soft {
	struct attn_npu *a;
	const struct attn_block_job *j;
	unsigned m, rb, npad;
	float *sc[FP16_GROUP_MAX];   /* head h's scores, where they lie */
};

static void attn_npu_soft_units(void *ctx, uint64_t u0, uint64_t n)
{
	struct attn_npu_soft *c = ctx;
	const struct attn_block_job *j = c->j;
	uint64_t u;

	for (u = u0; u < u0 + n; u++) {
		unsigned h = (unsigned)(u / c->m), r = (unsigned)(u % c->m);
		/* WHERE THE SCORES MATMUL LEFT THEM, not in a copy of them.
		 * The rows are npad apart here and not kv, because this is
		 * the answer's own layout; the values pack is told the same
		 * stride and never reads past a row because xtri0 stops it
		 * at pos + 1 <= npad. */
		float *sr = c->sc[h] + (size_t)r * c->npad;
		int pos = j->pos0 + (int)c->rb + (int)r;
		int tlo = j->swa && pos + 1 > j->n_swa
			? pos + 1 - j->n_swa : 0;
		int t;

		/* the scale the CPU arm applies inside attn_dot rides
		 * along inside the softmax here -- see softmax_scaled. It was
		 * a pass of its own over the row, and the row is the context
		 * length. */
		for (t = 0; t < tlo; t++)
			sr[t] = 0.0f;
		softmax_scaled(sr + tlo, pos + 1 - tlo, j->scale);
		/*
		 * AND THE TAIL IS NOT ZEROED HERE ANY MORE. It used to be
		 * `for (t = pos + 1; t < npad; t++) sr[t] = 0.0f`, which is
		 * 58% of the row at 852 tokens and k = 1024 -- and the only
		 * reader of it is the values pack, which is told the same
		 * triangle through xtri0 and memsets its own destination.
		 * Zeroing the source so the pack can convert a zero into a
		 * zero was the work being done twice.
		 *
		 * THE ORDER THIS WAS DONE IN IS THE ARGUMENT. The promise
		 * was verified on hardware FIRST, while this loop still
		 * enforced it: r400 ran CHARSIU_FP16_TRI_CHECK=1 at 852
		 * tokens, read back all 98,114,560 elements the pack was told
		 * to skip, and every one was zero. Only then was the
		 * enforcement removed. What is left past pos is now the RAW
		 * scores the matmul wrote, so the pack's memset is no longer
		 * an optimisation -- it is what makes the answer right, which
		 * is why xtri0 has no knob.
		 */
	}
}

/*
 * THE SOFTMAX, RUN INSIDE THE VALUES PACK INSTEAD OF BEFORE IT.
 *
 * The shipped order is: the scores matmul leaves m by npad floats in a device
 * buffer, the softmax rewrites them in place, and the values pack reads them
 * all back and writes halves. That middle array is the largest thing in a
 * prompt and it crosses DRAM twice for no reason: the softmax has the number
 * in a register at the moment the pack wants it.
 *
 * charsiu_fp16_op.fill is the hook. npufp16 keeps the offsets, the bound and
 * the causal tail -- xtri0 still memsets [pos + 1, k) exactly as it did -- and
 * asks for the live part. So this writes the same values the pack would have
 * converted, and softmax_scaled_half keeps the arithmetic identical.
 *
 * n IS pos + 1 AND THE CALLBACK OWES EVERY ONE OF THEM. The sliding-window
 * zeros below used to be written into the scores buffer by the softmax pass;
 * nothing writes them now except this, and a short write leaves the previous
 * group's halves in place.
 *
 * CHARSIU_ATTN_FUSE_SOFTMAX=0 puts the separate pass back.
 */
static int attn_fuse_softmax(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_FUSE_SOFTMAX", 1);
	return v;
}

static void attn_npu_fill(void *ctx, uint16_t *dst, unsigned op, unsigned r,
			  unsigned n)
{
	struct attn_npu_soft *c = ctx;
	const struct attn_block_job *j = c->j;
	const float *sr = c->sc[op] + (size_t)r * c->npad;
	int pos = j->pos0 + (int)c->rb + (int)r;
	int tlo = j->swa && pos + 1 > j->n_swa ? pos + 1 - j->n_swa : 0;
	int live = (int)n - tlo;

	if ((unsigned)tlo > n)
		tlo = (int)n;
	memset(dst, 0, (size_t)tlo * 2);
	if (live > 0)
		softmax_scaled_half(sr + tlo,
				    c->a->softbuf + (size_t)op * c->a->kvmax,
				    dst + tlo, live, j->scale);
}

/*
 * THE FENCE IS A SLEEPING ioctl AND THE SOFTMAX IS FOUR BUSY CORES, AND
 * THEY HAPPEN ONE AFTER THE OTHER.
 *
 * r407 read the layer: scores fence 504 ms, values pack 477 (which is the
 * softmax since r409 fused it), values fence 385. Every millisecond of the
 * two fences is four idle cores, and every millisecond of the pack is an idle
 * NPU. Nothing makes them exclusive except that one function does both halves
 * of a group.
 *
 * The heads are independent, so splitting them into G groups over G units
 * lets group g+1's scores run on the hardware while group g's softmax runs on
 * the CPU. The hardware order does not change -- one job per submit, the
 * driver serialises them on one fd -- so this is not the two cores in flight
 * together, which corrupts.
 *
 * 1 IS NOT QUITE TODAY: at G = 1 the sentinels for the next call are
 * written while the values job is still running rather than after it, which
 * is free but real. The arm to compare is 1 against 2 inside ONE binary.
 */
static unsigned attn_pipe_groups(void)
{
	static long v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ATTN_PIPE");

		/* TWO IS THE DEFAULT SINCE r411. Nine models on the board,
		 * batched against their own token loops, identical at 1, 2 and
		 * 4; Llama at 852 tokens identical at all three; and 4 is not
		 * faster than 2 (6311 against 6320, layer 1441 against 1402).
		 */
		v = e && *e ? atol(e) : 2;
		if (v < 1)
			v = 1;
		if (v > 8)
			v = 8;
		/* TWO UNITS, ANY NUMBER OF GROUPS. The ring is two deep
		 * because a group's values are collected one iteration later,
		 * so unit u is free again by the time group u + 2 wants it. */
	}
	return (unsigned)v;
}

/* the arm is named in both directions: =0 is the bare loop it replaced */
static int attn_npu_soft_pool(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_NPU_POOL", 1);
	return v;
}

/*
 * THE SCORES MATMUL IS A WRITE, AND IT WAS WRITING A RECTANGLE WHERE THE
 * ANSWER IS A TRIANGLE.
 *
 * r407 held the OUTPUT WIDTH still and re-measured the dtype factor that this
 * whole road was built on: at m=78 k=64 n=864 the fp16 arm is 166 us and the
 * int8 arm is 172 and 159 -- the same. r404's "2.4x for an int8 KV surface"
 * was its fp16 arm writing four bytes an output and its int8 arm writing one,
 * and the weight dtype was worth nothing at all.
 *
 * What that measurement leaves behind is the real shape of the cost. Holding
 * m and k still and moving only n: 864 -> 174 us, 432 -> 94, 224 -> 61,
 * 112 -> 42. About 22 us of fixed cost and 0.176 us a column, which at this
 * shape is 74% of the fence in the output write and the weight fetch.
 *
 * And n did not have to be the whole prompt. A chunk of rows starting at
 * position p0 attends to nothing after its own last row, so every column past
 * p0 + m is computed, written, and then MEMSET BY THE VALUES PACK -- xtri0 has
 * been telling the pack that since r400. The scores matmul was the one stage
 * that did not know.
 *
 * THE ROUNDING IS NOT COSMETIC. charsiu_fp16_woffset stops depending on n
 * once every n group is full, which is what lets one surface be appended to
 * and run at many widths -- and the group is 16. A width that is not a
 * multiple of 16 is a different permutation of the same bytes, so this rounds
 * UP to 16 and never down. 32 is the floor the unit refuses below.
 *
 * AND IT IS WORTH EXACTLY NOTHING AT THE SHIPPED BLOCK SIZE, MEASURED.
 * r407, four prompt lengths, arms alternating: the scores fence is 19/19,
 * 70/70, 216/216, 385/385 ms and TTFT 0.999, 0.985, 0.993, 1.000. Identical
 * text.
 *
 * The reason is in this function and not in the hardware. T is pos0 + j->n --
 * the block's OWN last position, not the prompt's -- so npad is already the
 * causal width of the block. The rb loop is what this could narrow, and it
 * runs once: llama_prefill_chunk_cap is 163840/1024 = 160 on this model and
 * a->mmax is 5120/(kv/32) = 160 too, so j->n never exceeds mmax.
 *
 * AND SUB-CHUNKING TO MAKE IT LIVE IS A NET LOSS, by arithmetic rather than
 * by a round: at 852 tokens, splitting the 160 row block in two takes the
 * columns computed from 537600 to 499200, 7%, while doubling the task count --
 * which r403 priced at 0.27 ms a row per doubling, 10% of attention.
 *
 * It stays on because it is never MORE work and it pays if a->mmax ever falls
 * below the chunk cap (a longer context lowers mmax). The measurement is here
 * so the next reader does not spend a round rediscovering the zero.
 */
static int attn_npu_causal_n(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_ATTN_NPU_CAUSAL_N", 1);
	return v;
}

/*
 * ONE GROUP OF HEADS: take its scores off the hardware, reduce them, and put
 * its values on. Everything the caller has to keep is in the struct, because
 * the caller runs two of these interleaved and a local would be one group's.
 */
struct attn_group {
	struct attn_npu *a;
	struct attn_block_job *j;
	struct charsiu_fp16 *fs, *fvs;
	struct attn_npu_soft *sc;
	size_t qstride;
	unsigned h0, ng, m, rb, cn, hd;
	double *tg0;
};

static int attn_npu_group(struct attn_group *g)
{
	struct attn_npu *a = g->a;
	struct attn_block_job *j = g->j;
	struct charsiu_fp16_op vop[FP16_GROUP_MAX];
	unsigned h;
	double ts;

	if (charsiu_fp16_matmul_group_wait(g->fs))
		return -1;
	a->t_pack1 += attn_npu_now_ms() - *g->tg0;
	*g->tg0 = attn_npu_now_ms();

	g->sc->a = a;
	g->sc->j = j;
	g->sc->m = g->m;
	g->sc->rb = g->rb;
	g->sc->npad = g->cn;
	ts = attn_npu_now_ms();
	for (h = 0; h < g->ng; h++) {
		g->sc->sc[h] = charsiu_fp16_out_w(g->fs, h);
		if (!g->sc->sc[h])
			return -1;
	}
	/* with the fused arm the softmax happens inside the values pack
	 * below, one pass instead of two over the largest array in the prompt */
	if (attn_fuse_softmax())
		;
	else if (attn_npu_soft_pool())
		charsiu_parallel_for(attn_npu_soft_units, g->sc,
				     (uint64_t)g->ng * g->m);
	else
		attn_npu_soft_units(g->sc, 0, (uint64_t)g->ng * g->m);
	a->t_soft += attn_npu_now_ms() - ts;

	for (h = 0; h < g->ng; h++) {
		memset(&vop[h], 0, sizeof(vop[h]));
		vop[h].X = charsiu_fp16_out_w(g->fs, h);
		/* THE ANSWER'S OWN STRIDE, which is the width the scores
		 * matmul ran at and not the prompt's. */
		vop[h].xstride = g->cn;
		if (attn_fuse_softmax()) {
			vop[h].fill = attn_npu_fill;
			vop[h].fill_ctx = g->sc;
		}
		/*
		 * ROW r IS POSITION pos0 + rb + r AND ATTENDS TO NOTHING
		 * AFTER ITSELF, AND THE PACK IS WHAT ENFORCES THAT NOW.
		 *
		 * The loop above used to zero [pos+1, npad) itself and
		 * [npad, kv) came from the scratch's calloc, so this promise
		 * was merely an optimisation: the pack could memset a tail
		 * that was already zero instead of converting it. That
		 * trailing loop is gone -- it was 58% of a row, in the one
		 * stage of this path with no pool behind it -- so past pos
		 * this scratch holds the RAW scores the matmul wrote, and the
		 * memset in the pack is what makes those positions contribute
		 * nothing.
		 *
		 * Which also means the calloc is no longer load bearing,
		 * and the promise is no longer optional. The order that made
		 * the swap safe is in r400/r401: the tail was READ BACK on
		 * hardware and found zero while the loop still wrote it, and
		 * only then was the loop removed.
		 */
		vop[h].xtri0 = (unsigned)j->pos0 + g->rb + 1;
		/* THE HEAD IS GLOBAL, THE OP INDEX IS NOT: the kv head a
		 * query head shares is (h0 + h) / gqa, and getting that wrong
		 * reads another head's values and still produces fluent text */
		vop[h].Wbuf = a->vb[j->l * a->nkv + (g->h0 + h) / j->gqa];
		vop[h].Y = j->out + (size_t)g->rb * g->qstride
			 + (size_t)(g->h0 + h) * g->hd;
		vop[h].ystride = (unsigned)g->qstride;
		vop[h].m = g->m;
		vop[h].k = a->kv;
		vop[h].n = g->hd;
	}
	if (charsiu_fp16_matmul_group_submit(g->fvs, vop, g->ng))
		return -1;
	/* THE VALUES PACK HAS NOW FINISHED READING THE SCORES, and this is
	 * the only moment at which the next call's sentinels can be written:
	 * after the softmax stopped overwriting them and before the buffer
	 * goes back to the device. It saves two whole-buffer dma_syncs a
	 * call. */
	charsiu_fp16_poison_and_release(g->fs);
	/* THE TWO BUCKETS HAVE TO STAY WHAT THEY SAY. Charging everything
	 * between two scores waits to `scores` put the values pack in the
	 * scores column the moment the groups interleaved -- 832 against 527,
	 * which is the pair the other way round. t_pack1 is now the wait for
	 * THIS group's scores and t_pack2 is everything the values side
	 * costs. */
	a->t_pack2 += attn_npu_now_ms() - *g->tg0;
	*g->tg0 = attn_npu_now_ms();
	return 0;
}

/*
 * A whole layer of attention for a chunk of rows, or -1 to say the CPU should
 * do it. Returning -1 is always safe; the float cache is written either way.
 */
static int attn_npu_layer(struct attn_block_job *j)
{
	struct llama_state *s = j->s;
	struct attn_npu *a = attn_npu_get(s);
	struct charsiu_fp16_op op[FP16_GROUP_MAX];
	unsigned H = j->n_head, hd = j->hd, i, h, rb;
	unsigned T, npad;
	double tl0 = 0.0, tk0 = 0.0, tg0;

	/* ONE REASON A TEST. These used to be two compound conditions, so
	 * even a counter on them could not have said WHICH clause refused --
	 * and the clause that mattered on gemma-4 was head_dim, sharing a line
	 * with two others. */
	if (!a)
		return -1;                      /* no pool: nothing to count on */
	if (j->n <= 0 || H > FP16_GROUP_MAX) {
		a->refused[AN_R_SHAPE]++; return -1;
	}
	if (j->l >= a->n_layer || hd != a->lhd[j->l]) {
		a->refused[AN_R_HEAD_DIM]++; return -1;
	}
	if (j->l >= a->n_layer || j->nkv != a->nkv) {
		a->refused[AN_R_LAYER]++; return -1;
	}
	T = (unsigned)(j->pos0 + j->n);
	npad = (T + 15u) & ~15u;
	/* a matmul under the two byte feature atom on either axis is one
	 * that wedged both cores, so the unit refuses it and so does this: a
	 * prompt shorter than 32 positions runs on the CPU and always will */
	if (T == 0 || npad < 32 || npad > a->nk) {
		a->refused[AN_R_EXTENT]++; return -1;
	}
	/*
	 * AND THE V SURFACE HAS TO COVER T. The appends climb the ladder as
	 * positions arrive, so it normally does; if a growth ever failed, the
	 * appends returned without writing and this surface is stale. Falling
	 * back to the CPU is always safe -- the float cache is written either
	 * way -- and a stale surface is a wrong answer.
	 */
	if (T > a->kv) {
		a->refused[AN_R_KV]++; return -1;
	}
	/* the ceiling counts the KV positions at the END of this chunk, not
	 * the prompt: see the note at the gate in attn_npu_get */
	if (attn_npu_want_for(hd) == 2 && attn_npu_max_tokens() &&
	    T > attn_npu_max_tokens()) {
		a->refused[AN_R_CEILING]++; return -1;
	}
	tl0 = attn_npu_now_ms();
	tk0 = tl0;
	/* before anything reads the mirror: a generation between two prompts
	 * left positions in the float cache and not in here */
	attn_npu_catchup(s, a, j->l, T);
	if (a->packed[j->l] < T) {
		a->refused[AN_R_UNPACKED]++;
		return -1;              /* could not fill it: the CPU is safe */
	}

	/*
	 * THE CACHES GO TO THE DEVICE ONCE A LAYER, NOT ONCE A TOKEN. fini
	 * is dma_sync_sgtable_for_device over the WHOLE buffer object -- the
	 * board measured 6.5 GB/s -- so one per append would be the entire
	 * cache per token. No prep: the hardware only ever reads these, so the
	 * CPU's copy is never stale and there is nothing to invalidate.
	 */
	if (a->dirty[j->l]) {
		for (i = 0; i < a->nkv; i++) {
			charsiu_fp16_w_end(a->f, a->kb[j->l * a->nkv + i]);
			charsiu_fp16_w_end(a->fv, a->vb[j->l * a->nkv + i]);
		}
		a->dirty[j->l] = 0;
	}
	a->t_kv += attn_npu_now_ms() - tk0;

	for (rb = 0; rb < (unsigned)j->n; rb += a->mmax) {
		unsigned m = (unsigned)j->n - rb < a->mmax
			   ? (unsigned)j->n - rb : a->mmax;
		/* the columns THIS chunk can reach, rounded to the n group.
		 * Everything past it is a score no row of this chunk will
		 * ever read: the softmax stops at pos + 1 and the values pack
		 * memsets from xtri0 + r. */
		unsigned cn = (unsigned)j->pos0 + rb + m;

		cn = (cn + 15u) & ~15u;
		if (cn < 32u)
			cn = 32u;
		if (cn > npad || !attn_npu_causal_n())
			cn = npad;
		/*
		 * THE SCRATCH THAT USED TO BE HERE IS GONE, AND SO IS THE
		 * TRAP IT CARRIED.
		 *
		 * It was [H][mmax][kv] floats, and this paragraph warned that
		 * indexing a head's block by the CURRENT m rather than by mmax
		 * moves every row boundary, so a chunk with fewer rows than
		 * the last one lands a row's tail on the previous chunk's
		 * probabilities and every token after it attends to positions
		 * that are not in its prompt. That was a real fault and the
		 * comment was the only thing holding it off.
		 *
		 * The scores now stay in the device buffer the matmul wrote
		 * them into, laid out by ITS plan rather than by a stride this
		 * file chooses -- so there is no stride here to get wrong, no
		 * 10.5 MB allocation, and no tail inherited from the last
		 * chunk. What makes the values matmul legal past the last
		 * token is xtri0 and the pack's memset, not a calloc.
		 */
		size_t qstride = (size_t)H * hd;
		for (h = 0; h < H; h++) {
			memset(&op[h], 0, sizeof(op[h]));
			op[h].X = j->q + (size_t)rb * qstride + (size_t)h * hd;
			op[h].xstride = (unsigned)qstride;
			op[h].Wbuf = a->kb[j->l * a->nkv + h / j->gqa];
			/* A NULL Y LEAVES THE ANSWER IN THE DEVICE BUFFER,
			 * which the softmax below then reduces over in place.
			 * The copy this replaces was 1.5 GB and 245 ms of
			 * `read` at 852 tokens, and a softmax reads every one
			 * of those floats either way. Safe only because the
			 * values matmul runs on a DIFFERENT handle: the
			 * buffer is held until the next group on this one. */
			op[h].Y = NULL;
			op[h].ystride = 0;
			op[h].m = m;
			op[h].k = hd;
			op[h].n = cn;
		}
		/*
		 * THE HEADS IN G GROUPS, SO ONE GROUP'S SOFTMAX RUNS WHILE
		 * THE NEXT GROUP'S SCORES ARE ON THE HARDWARE.
		 *
		 * The order the hardware sees is S(0) S(1) V(0) V(1), one job
		 * a submit, serialised on one file descriptor -- the same work
		 * in the same sequence. What changes is that the CPU is inside
		 * group 0's pack while the NPU is inside group 1's scores,
		 * instead of asleep in an ioctl.
		 */
		{
		unsigned G = attn_pipe_groups(), g, gh, n0;
		struct charsiu_fp16 *fs[2], *fvs[2];
		struct attn_npu_soft scg[2];
		struct attn_group gj;

		/*
		 * ONE ROW HAS NOTHING TO HIDE. What the split buys is a
		 * softmax long enough to cover the next group's scores, and
		 * what it costs is a second plan, emit, poison and submit --
		 * about 0.85 ms a group call at 852 tokens. At m = 1 the
		 * softmax is one row of the layer's ~1 ms, so decode would pay
		 * the overhead twice for nothing to overlap.
		 */
		if (!a->f2 || !a->fv2 || G > H || m < 2)
			G = 1;
		gh = (H + G - 1) / G;
		n0 = H < gh ? H : gh;
		fs[0] = a->f;   fs[1] = G > 1 ? a->f2 : a->f;
		fvs[0] = a->fv; fvs[1] = G > 1 ? a->fv2 : a->fv;

		/*
		 * THE SAME RESERVATION, SIZED FROM THE CALL INSTEAD OF FROM
		 * THE CEILING. The open-time version guessed m from the input
		 * surface ceiling and got 160 where the caller uses 80, so
		 * every whole-buffer sync afterwards charged 2.4x the work.
		 * Here m is the chunk's own, and the two extents are capped
		 * the way the ladder caps them, so this asks for exactly what
		 * growing into it would have reached -- and pays none of the
		 * five reallocations on the way.
		 */
		if (attn_reserve_mode() == 2 && !a->reserved) {
			struct charsiu_fp16_op r[FP16_GROUP_MAX];
			unsigned q, rn = a->nk, rk = a->kvmax;

			a->reserved = 1;
			if (s->prompt_total > 0) {
				unsigned t16 = ((unsigned)s->prompt_total + 15u)
					     & ~15u;
				unsigned t32 = ((unsigned)s->prompt_total + 31u)
					     & ~31u;

				if (t16 < rn)
					rn = t16;
				if (t32 < rk)
					rk = t32;
			}
			for (q = 0; q < n0; q++) {
				memset(&r[q], 0, sizeof(r[q]));
				r[q].m = m;
				r[q].k = hd;
				r[q].n = rn;
				r[q].Wbuf = a->kb[0];
			}
			charsiu_fp16_reserve(fs[0], r, n0);
			if (G > 1)
				charsiu_fp16_reserve(fs[1], r, n0);
			for (q = 0; q < n0; q++) {
				r[q].k = rk;
				r[q].n = hd;
				r[q].Wbuf = a->vb[0];
			}
			charsiu_fp16_reserve(fvs[0], r, n0);
			if (G > 1)
				charsiu_fp16_reserve(fvs[1], r, n0);
		}
		tg0 = attn_npu_now_ms();
		if (charsiu_fp16_matmul_group_submit(fs[0], op, n0)) {
			a->fallbacks++;
			return -1;
		}
		gj.a = a; gj.j = j; gj.m = m; gj.rb = rb; gj.cn = cn;
		gj.hd = hd; gj.qstride = qstride; gj.tg0 = &tg0;
		for (g = 0; g < G; g++) {
			unsigned u = g & 1, h0 = g * gh;

			/* THE NEXT GROUP GOES IN BEFORE THIS ONE'S PACK,
			 * and that ordering is the whole feature: queued
			 * behind work that is already running it costs
			 * nothing to submit, and it is what the hardware
			 * chews on while the softmax has the cores. */
			if (g + 1 < G) {
				unsigned h1 = (g + 1) * gh;
				unsigned n1 = H - h1 < gh ? H - h1 : gh;

				if (charsiu_fp16_matmul_group_submit(
					    fs[(g + 1) & 1], op + h1, n1)) {
					a->fallbacks++;
					return -1;
				}
			}
			gj.fs = fs[u];
			gj.fvs = fvs[u];
			gj.h0 = h0;
			gj.ng = H - h0 < gh ? H - h0 : gh;
			gj.sc = &scg[u];
			if (attn_npu_group(&gj)) {
				a->fallbacks++;
				return -1;
			}
			/* ONE GROUP BEHIND. Collecting this group's values
			 * here would put the CPU back to sleep in the ioctl
			 * with the next group's pack still to do. */
			if (g && charsiu_fp16_matmul_group_wait(fvs[!u])) {
				a->fallbacks++;
				return -1;
			}
			a->t_pack2 += attn_npu_now_ms() - tg0;
			tg0 = attn_npu_now_ms();
		}
		if (charsiu_fp16_matmul_group_wait(fvs[(G - 1) & 1])) {
			a->fallbacks++;
			return -1;
		}
		a->t_pack2 += attn_npu_now_ms() - tg0;
		}
	}
	a->layers++;
	a->t_layer += attn_npu_now_ms() - tl0;
	return 0;
}

/*
 * THE ELEMENTWISE STAGES WERE THE LAST SINGLE THREADED THING IN A BATCHED
 * PROMPT, AND ONE OF THEM IS 11% OF IT.
 *
 * The stage table for a 512 row prompt on Llama-3.2-1B: the matmuls 57%, the
 * attention 27%, and `silu * up` 1.07 ms a row at 11.4% -- third largest, and
 * a bare `for (r)` loop with charsiu_parallel_for sitting beside it. The
 * attention has used the pool for 3.5x since the block work; this stage never
 * did. Rows do not touch each other here: row r reads and writes its own nff
 * floats of two buffers and nothing else.
 *
 * CHARSIU_ROW_POOL=0 is the control arm, because a pool call is a barrier and
 * a stage can be too small to pay for one.
 */
/*
 * 262144 tanhf CALLS A TOKEN, SINGLE THREADED, INSIDE `output head`.
 *
 * gemma4 declares final_logit_softcapping and gemma3 does not, and that one
 * line of metadata is the whole of why their heads price differently. Every
 * stage of both models lands on one line fitted from gemma4's largest call and
 * its smallest -- us a call = 79 + 54.8 a MB, 18.2 GB/s -- within 27 us:
 *
 *   gemma3 head   169.9 MB   predicted  9390 us   measured  9380
 *   gemma4 head   226.5 MB   predicted 12496 us   measured 17710   +5214
 *
 * 5.21 ms above the line on ONE call, 5.2% of a 100.9 ms token, and the NPU
 * cannot be the reason: round 411 moved gemma4's head to a single K slice and
 * it gave back 0.53 ms of the 5.21. The rest is this loop, which is not on the
 * NPU at all and was never charged to anything but the head it sits under.
 *
 * The squash is exact here, not approximated -- tanhf, the same call, in the
 * same order -- because the answer must not move. All this changes is which
 * core evaluates it.
 *
 * CHARSIU_SOFTCAP_POOL=0 is the control arm, and the threshold is real: the
 * pool call is a barrier and a 32000 wide vocabulary may not pay for one.
 */
struct softcap_job {
	float *y;
	float c;
};

static void softcap_rows(void *ctx, uint64_t i0, uint64_t ni)
{
	const struct softcap_job *j = ctx;
	float *y = j->y;
	uint64_t i;

	for (i = i0; i < i0 + ni; i++)
		y[i] = tanhf(y[i] / j->c) * j->c;
}

static void softcap_logits(float *y, size_t n, float c)
{
	struct softcap_job j = { y, c };
	const char *e = getenv("CHARSIU_SOFTCAP_POOL");
	unsigned min = 8192;

	if (c <= 0.0f)
		return;
	if (e && *e)
		min = *e == '0' ? (unsigned)-1 : 0;
	if (charsiu_threads() > 1 && n > min)
		charsiu_parallel_for(softcap_rows, &j, (uint64_t)n);
	else
		softcap_rows(&j, 0, (uint64_t)n);
}

/*
 * `silu * up` IS 3.50 ms A TOKEN ON gemma4 AND IT NEVER SAW THE POOL.
 *
 * The join is elementwise -- element i reads hb[i] and hb2[i] and writes
 * hb[i], and touches nothing else -- so it is the same shape as the tail
 * per-channel scale and the rope table, both of which turned out to be whole
 * percent of a token once anything looked at them.
 *
 * It is already vectorised: silu_mul and gelu_mul both have NEON paths on by
 * default. What it is not is SPLIT. Decode calls it once a layer on the whole
 * n_ff, 35 times a token on gemma4, on one core while seven sit idle:
 *
 *   gemma4   337920 elements a token (15 layers of 6144, 20 of 12288)   3.50 ms
 *   gemma3   179712 elements a token (26 of 6912)                       1.87 ms
 *
 * 10.4 ns an element in both, which is the same rate on two models and so is a
 * property of the loop rather than of either.
 *
 * THE HOST AND THE BOARD DISAGREE, AND THE BOARD IS THE ONE THAT SHIPS.
 *
 *                          silu * up a token       decode
 *   host, gemma-3-1b     0.18 -> 1.91   10x WORSE     --
 *   board, gemma-3-1b    1.90 -> 1.48   -22%      22.51 -> 22.66  +0.7%
 *   board, gemma-4-E2B   3.57 -> 2.28   -36%       9.97 -> 10.07  +1.0%
 *
 * Three paired reps each, text identical. The direction was PREDICTED before
 * the board round from the one number the two platforms do not share: the
 * serial loop is 10.4 ns an element on the board against 1.0 on the host, so
 * the same barrier has ten times the work to hide behind.
 *
 * I still had it default-ON first, from an analogy to the rope and tail
 * scale wins, with nothing measured either way. The host then said 10x worse.
 * The analogy was worth nothing in both directions -- it was right about the
 * board by luck and wrong about the host -- and llama.c's own note on the
 * batched version of this stage already said which way to think: a pool call
 * is a barrier and a stage can be too small to pay for one.
 *
 * WHERE THE THRESHOLD COMES FROM, and it is not a guess now. Both models
 * back out the SAME barrier from their own two arms -- P = W/T + L*B with
 * T = 8 gives 47.8 us on gemma3's 26 layers and 52.4 on gemma4's 35 -- so
 *
 *   n * 10.5 ns * (1 - 1/8) > 48 us   ->   n > 5224 elements
 *
 * 6144 is the DEFAULT because it is the narrowest width actually measured on
 * the board, not because it is the break-even. Nothing narrower has run:
 * Qwen3's n_ff is 3072 and TinyLLAMA's 5632, and both sit below it untested,
 * which is where they stay until a round says otherwise.
 *
 * gemma4's per-layer embedding calls gelu_mul on 256 elements directly, 35
 * times a token, and does NOT come through here. Routing it would pay eight
 * wake-ups for 256 multiplies.
 *
 * CHARSIU_ACT_POOL=1 forces the split, =0 refuses it, CHARSIU_ACT_POOL_MIN
 * moves the width.
 */
struct act_mul_job {
	float *hb;
	const float *hb2;
	int gelu;
};

/*
 * A TOKEN'S ROPE AND ITS CACHE WRITE, A HEAD AN ITEM: q's heads first, then the
 * kv heads, each roped and stored as the loop in the layer does. One thread did
 * them all, 17 us a layer on an A76. Every head is its own floats, so the
 * same bits. Default on the RK3588 only, the one
 * it was measured on; CHARSIU_DEC_ROPE_POOL=0 is the one thread.
 */
struct rope_heads_job {
	struct llama_state *s;
	const struct llama_model *m;
	const float *cs;
	uint32_t l, hd, hdmax;
	int pos;
};

static void rope_heads(void *ctx, uint64_t i0, uint64_t ni)
{
	const struct rope_heads_job *j = ctx;
	struct llama_state *s = j->s;
	const struct llama_model *m = j->m;
	uint32_t hd = j->hd;

	for (uint64_t i = i0; i < i0 + ni; i++) {
		uint32_t kh;
		size_t off;

		if (i < m->n_head) {
			rope(s->q + i * hd, 1, hd, j->cs, m->rope_neox);
			continue;
		}
		kh = (uint32_t)(i - m->n_head);
		off = ((size_t)(j->l * m->n_head_kv + kh) * s->n_ctx + j->pos) * j->hdmax;
		rope(s->k + kh * hd, 1, hd, j->cs, m->rope_neox);
		memcpy(s->kcache + off, s->k + kh * hd, hd * sizeof(float));
		memcpy(s->vcache + off, s->v + kh * hd, hd * sizeof(float));
		if (s->kc16) {
			kv16_put(s->kc16 + off, s->kcache + off, hd);
			kv16_put(s->vc16 + off, s->vcache + off, hd);
		}
	}
}

static int dec_rope_pool(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_DEC_ROPE_POOL",
				     charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3588);
	return v && charsiu_threads() > 1;
}

static void act_mul_rows(void *ctx, uint64_t i0, uint64_t ni)
{
	const struct act_mul_job *j = ctx;

	if (j->gelu)
		gelu_mul(j->hb + i0, j->hb2 + i0, (uint32_t)ni);
	else
		silu_mul(j->hb + i0, j->hb2 + i0, (uint32_t)ni);
}

static int act_pool_min(void)
{
	static int v = -2;

	if (v == -2) {
		const char *e = getenv("CHARSIU_ACT_POOL_MIN");

		/*
		 * 6144 WAS THE ANSWER, NOT THE RULE. It came off two models'
		 * measured barrier on 2026-09-08 and it is only right at the
		 * thread count it was measured at. charsiu_pool_min derives it
		 * from the barrier, the rate and the threads actually running:
		 * 107.52 elements a microsecond is what 6144 implies at eight
		 * threads and a 50 us barrier, so this is bit-identical there
		 * and follows the pool everywhere else. See gguf.c.
		 */
		v = e && *e ? atoi(e)
			    : (int)charsiu_pool_min(107.52, charsiu_threads());
		/* the RK3588's pool is hot between a token's NPU rounds: 2048
		 * and up gain (TaishanPi 4M, n 3072 and 4864, +0.5 to 2%) */
		if (!(e && *e) && charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3588 &&
		    (v < 0 || v > 2048))
			v = 2048;
	}
	return v;
}

static void act_mul(float *hb, const float *hb2, uint32_t n, int gelu)
{
	struct act_mul_job j = { hb, hb2, gelu };
	const char *e = getenv("CHARSIU_ACT_POOL");
	int m = act_pool_min();
	int pool = e && *e ? *e != '0' : (m >= 0 && (int)n >= m);

	/*
	 * The NEON paths above step four at a time and fall through to a
	 * scalar tail, so a range that is not a multiple of four is still
	 * exact -- but every range starting on a multiple of four keeps the
	 * whole split on the vector path. Hence the grain.
	 */
	if (pool && charsiu_threads() > 1)
		charsiu_parallel_for_grain(act_mul_rows, &j, (uint64_t)n, 4);
	else
		act_mul_rows(&j, 0, (uint64_t)n);
}

struct silu_rows_job {
	struct llama_state *s;
	int gelu;
	uint32_t nff;
};

static void silu_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	struct silu_rows_job *j = ctx;
	uint64_t r;

	for (r = r0; r < r0 + nr; r++) {
		float *a = j->s->bhb + r * j->nff;
		const float *b = j->s->bhb2 + r * j->nff;

		if (j->gelu)
			gelu_mul(a, b, j->nff);
		else
			silu_mul(a, b, j->nff);
	}
}

/*
 * CHARSIU_NPU3588_JOIN (default 1, exact; =0 the separate pass): the RK3588
 * backend joins gate and up, hb = silu(hb) * hb2, itself (npu3588_join_next)
 * -- inside its int4 sum items while the two outputs are in cache, or after
 * its outlier fix -- with this file's own silu_mul, so the bits are the
 * separate pass's. r519/r526's prompt tables put "silu * up" at 0.31-0.33
 * ms a row of Qwen3-4B's 8.66-8.93, one more read of hb and hb2 and write of
 * hb, 128 rows by 9728 a chunk, every layer. silu only: gelu models keep
 * the pass.
 */
static int r88_join_on(const struct llama_state *s, const struct llama_model *m)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU3588_JOIN", 1);
	return v && s->r88 && !m->ffn_gelu;
}

/*
 * The rest of the elementwise stages, on the same pool and behind the same
 * gate. Measured after silu went first: attn rmsnorm 0.10, the residual after
 * the o projection 0.16 (it carries the ffn rmsnorm too), the residual after
 * down 0.04 -- 0.30 ms a row of an 8.58 ms row, and every one of them a row
 * loop over independent rows.
 */
struct norm_rows_job {
	struct llama_state *s;
	const struct llama_model *m;
	const struct llama_layer *L;
};

static void norm1_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	struct norm_rows_job *j = ctx;
	uint64_t r;

	for (r = r0; r < r0 + nr; r++)
		rmsnorm(j->s->bxb + r * j->m->n_embd,
			j->s->bx + r * j->m->n_embd, j->L->attn_norm,
			j->m->n_embd, j->m->rms_eps);
}

static void res1_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	struct norm_rows_job *j = ctx;
	uint64_t r;

	for (r = r0; r < r0 + nr; r++) {
		float *xr = j->s->bx + r * j->m->n_embd;
		float *o = j->s->bxo + r * j->m->n_embd;
		uint32_t i;

		if (j->L->attn_post_norm)
			rmsnorm(o, o, j->L->attn_post_norm, j->m->n_embd,
				j->m->rms_eps);
		for (i = 0; i < j->m->n_embd; i++)
			xr[i] += o[i];
		rmsnorm(j->s->bxb + r * j->m->n_embd, xr, j->L->ffn_norm,
			j->m->n_embd, j->m->rms_eps);
	}
}

static void res2_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	struct norm_rows_job *j = ctx;
	uint64_t r;

	for (r = r0; r < r0 + nr; r++) {
		float *xr = j->s->bx + r * j->m->n_embd;
		float *o = j->s->bxo + r * j->m->n_embd;
		uint32_t i;

		if (j->L->ffn_post_norm)
			rmsnorm(o, o, j->L->ffn_post_norm, j->m->n_embd,
				j->m->rms_eps);
		for (i = 0; i < j->m->n_embd; i++)
			xr[i] += o[i];
	}
}

static int rope_pool(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ROPE_POOL");

		v = !(e && *e == '0');
	}
	return v;
}

static int rope_tab_cache(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ROPE_TAB");

		v = !(e && *e == '0');
	}
	return v;
}

static int row_pool(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ROW_POOL");

		v = !(e && *e == '0');
	}
	return v;
}

/*
 * THE FEWEST ROWS WORTH A FAN OUT, for the per row stages of the batched
 * loop: the two norms with their residuals, the rope and silu * up.
 *
 * A charsiu_parallel_for is a broadcast, a wakeup per worker and a barrier
 * that waits for the slowest core (an A53), against a stage whose work at
 * m = 6 is six rows of n_embd. A verify pass makes five of these a layer, 140
 * on Qwen3, and npudev.c's read back already lost to the pool for exactly
 * this reason -- too little work a dispatch. Its price HERE has not been
 * measured, which is why this is a knob.
 *
 * A THRESHOLD AND NOT A GUESS: the default is 2, which is exactly the old
 * `n > 1`, so nothing moves until the board has measured where the crossover
 * is (CHARSIU_ROW_POOL_MIN=9 runs every verify pass inline). Inline or pooled
 * cannot change a value: every row is computed by the same function, start
 * to end, on one thread either way, and no row reads another.
 */
static unsigned row_pool_min(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_ROW_POOL_MIN");

		v = e && *e ? atoi(e) : 2;
		if (v < 2)
			v = 2;
	}
	return (unsigned)v;
}

static int row_pool_for(int n)
{
	return row_pool() && n > 1 && (unsigned)n >= row_pool_min();
}

/*
 * THE ROPE STAGE FOR EVERY ROW, ON THE POOL.
 *
 * IT IS ONLY PARALLEL BECAUSE THE ROPE STOPPED GOING THROUGH A SHARED
 * SCRATCH. While q, k and v were copied into s->q, s->k and s->v, every row
 * wrote the same three buffers and this could not be split at all. In place
 * they are one contiguous row each of s->bq, s->bk and s->bv, so a row touches
 * nothing another row touches.
 *
 * THE TABLE FLAGS ARE SAFE FOR THE SAME REASON: bcstab_have is indexed by
 * (variant, row) and a thread owns whole rows.
 *
 * WHAT IS NOT IN HERE. The KV cache write is per row and would
 * parallelise, but attn_npu_append beside it will not: it mutates a->dirty and
 * a->packed, and attn_npu_fit can REALLOCATE the mirror mid-loop. Both stay in
 * the serial loop rather than splitting a pair that has to see one instant.
 */
struct rope_rows_job {
	struct llama_state *s;
	const struct llama_model *m;
	const struct llama_layer *L;
	uint32_t hd, hdmax;
	int pos0, swa, n;
	const float *freqf;
	/* dequantised once a layer by the caller; NULL where there is none */
	const float *qgain, *kgain;
};

static void rope_rows(void *ctx, uint64_t r0, uint64_t nr)
{
	const struct rope_rows_job *j = ctx;
	struct llama_state *s = j->s;
	const struct llama_model *m = j->m;
	const struct llama_layer *L = j->L;
	uint32_t hd = j->hd, hdmax = j->hdmax;
	const float *freqf = j->freqf;
	int swa = j->swa, n = j->n;
	uint64_t rr;

	(void)hdmax; (void)swa;
	for (rr = r0; rr < r0 + nr; rr++) {
		int r = (int)rr;
		int pos = j->pos0 + r;


		/*
		 * A WINDOW LAYER ROTATES AT ITS OWN BASE AND ITS OWN
		 * HEAD. gemma3's window layers turn at 10000 and its
		 * full ones at the model's own 1000000, and the file
		 * carries no key saying so.
		 *
		 * AND WITH NO FREQUENCY FACTORS. llama.cpp gives
		 * rope_freqs to the FULL layers only; this handed them
		 * to both, which scales a frequency table a window
		 * layer was never built for. It could not show on
		 * gemma3, which carries no such tensor, and gemma4 is
		 * the first model to arrive here with both a window and
		 * a shorter window head.
		 *
		 * The condition is the token loop's, word for word:
		 * a second table exists only where the base or the head
		 * actually differs, and where it does not a window
		 * layer takes the full one, factors and all.
		 */
		int swatab = swa && (m->swa_pattern || m->swa_arr) &&
			     (m->rope_base_swa != m->rope_base ||
			      m->head_dim_swa != m->head_dim);

		/* BUILT ONCE PER (POSITION, VARIANT) AND REUSED BY
		 * EVERY LAYER. See the allocation. */
		unsigned tv = swatab ? 1u : 0u;
		float *cs = s->bcstab
			  + ((size_t)tv * (size_t)n + (size_t)r)
			    * hdmax;

		/* THE CONTROL, in the same binary: CHARSIU_ROPE_TAB=0
		 * rebuilds the table every row of every layer, the way
		 * it was, so the two arms can be interleaved in one
		 * session and on the host. */
		if (!rope_tab_cache() ||
		    !s->bcstab_have[(size_t)tv * (size_t)n + r]) {
			rope_table(cs,
				   swatab ? m->head_dim_swa : hdmax,
				   pos,
				   swatab ? m->rope_base_swa
					  : m->rope_base,
				   swatab ? NULL : freqf);
			s->bcstab_have[(size_t)tv * (size_t)n + r] = 1;
		}
		/*
		 * IN PLACE, NOT THROUGH THE PER ROW SCRATCH.
		 *
		 * This copied q, k and v out of the batched buffers
		 * into s->q, s->k and s->v, transformed them there,
		 * and copied q back -- purely so the token loop's own
		 * helpers could be reused unchanged. The batched
		 * buffers already hold one contiguous row each, so
		 * every one of those copies was moving data to where
		 * it already was.
		 *
		 * On Qwen3 that is 8 kB of q in, 8 kB back, and 4 kB
		 * each of k and v, per row PER LAYER: 672 kB a row over
		 * 28 layers, 74 MB across a 110 token prompt.
		 *
		 * bk AND bv HOLD NOTHING WHEN THERE IS NO wk, and the
		 * property that mattered survives: the token loop
		 * leaves s->k and s->v from the previous layer and
		 * never reads them, and these pointers likewise address
		 * whatever the last projecting layer wrote. A shared KV
		 * layer reads L->kv_from's cache either way.
		 */
		float *qr = s->bq + (size_t)r * m->n_head * hd;
		float *kr = s->bk + (size_t)r * m->n_head_kv * hd;
		float *vr = s->bv + (size_t)r * m->n_head_kv * hd;

		/*
		 * BIAS, THEN NORM, THEN ROPE -- the one order in
		 * here that is not interchangeable, and it is copied
		 * from the token loop rather than reasoned about
		 * again. Rope mixes element 2i with 2i+1, so norming
		 * after it divides a rotated pair by a sum of squares
		 * the rotation already changed; and rotating a biased
		 * vector is not biasing a rotated one.
		 */
		if (L->bq) {
			add_bias(qr, L->bq, m->n_head * hd);
			/* NO K MEANS NO K BIAS. The token loop adds
			 * all three unguarded and would dereference
			 * NULL here; no file in the zoo has both a
			 * shared KV and attention biases, so neither
			 * loop has ever reached it. */
			if (L->wk) {
				add_bias(kr, L->bk,
					 m->n_head_kv * hd);
				add_bias(vr, L->bv,
					 m->n_head_kv * hd);
			}
		}
		if (L->q_norm) {
			qk_norm_gain(qr, m->n_head, hd, j->qgain,
				m->rms_eps);
			if (L->wk)
				qk_norm_gain(kr, m->n_head_kv, hd,
					j->kgain, m->rms_eps);
		}
		/*
		 * THE VALUE NORM IS THE SAME CALL, and refusing a
		 * model for it was right only while this line did not
		 * exist. gemma4 norms V with no gain -- llama.cpp
		 * writes it as a bare rms_norm, so there is no weight
		 * to find and the only place it exists is the graph --
		 * and it is qk_norm with a NULL gain, per row, in the
		 * same position the token loop puts it.
		 */
		if (m->v_norm && L->wk)
			qk_norm_gain(vr, m->n_head_kv, hd, NULL,
				m->rms_eps);
		rope(qr, m->n_head, hd, cs, m->rope_neox);
		if (L->wk)
			rope(kr, m->n_head_kv, hd, cs,
			     m->rope_neox);
	}
}

/* the CPU attention time inside verify passes, for CHARSIU_SPEC_TRACE */
static double verify_attn_ms;

/*
 * THE RK3588'S fp16 ATTENTION (CHARSIU_NPU3588_ATTN=1), after the RK3576's
 * arm has said no. The same contract as attn_npu_layer: 0 with j->out
 * written, -1 leaves it to the CPU arm, which is always safe because the
 * float cache it reads is written either way. Window layers stay on the CPU.
 */
static void attn_npu3588_job(struct attn_block_job *j, struct npu3588_attn_job *ap)
{
	struct llama_state *s = j->s;
	struct npu3588_attn_job a;

	memset(&a, 0, sizeof(a));
	a.m = (unsigned)j->n;
	a.n_head = j->n_head;
	a.nkv = j->nkv;
	a.hd = j->hd;
	a.pos0 = j->pos0;
	a.scale = j->scale;
	a.q = j->q;
	a.qstride = (size_t)j->n_head * j->hd;
	a.out = j->out;
	a.ostride = (size_t)j->n_head * j->hd;
	if (kv_posmajor()) {
		size_t b = (size_t)j->l * s->n_ctx * j->kvdim;

		a.k = s->kcache + b;
		a.v = s->vcache + b;
		a.kvt = j->kvdim;
		a.kvh = j->hd;
	} else {
		size_t b = (size_t)j->l * j->nkv * s->n_ctx * j->hdmax;

		a.k = s->kcache + b;
		a.v = s->vcache + b;
		a.kvt = j->hdmax;
		a.kvh = (size_t)s->n_ctx * j->hdmax;
	}
	*ap = a;
}

static int attn_npu3588(struct attn_block_job *j)
{
	struct llama_state *s = j->s;
	struct npu3588_attn_job a;

	if (!s->r88 || !npu3588_attn_on(s->r88) || j->swa || j->n <= 0)
		return -1;
	attn_npu3588_job(j, &a);
	return npu3588_attn(s->r88, &a);
}

/*
 * THE RK3588'S LONG-PROMPT ATTENTION (CHARSIU_NPU3588_LATTN, default on from
 * r493, not exact; =0 for the CPU arm): a chunk whose context pos0 + n reaches
 * CHARSIU_NPU3588_LATTN_MIN. Below it, and on a window layer, nothing here
 * runs and the CPU arm is the same code it was. The mirror is indexed by the
 * cache's layer (j->l), so a layer that reads an earlier layer's cache
 * re-mirrors the same positions, which is redundant and correct.
 */
static int attn_lattn3588(struct attn_block_job *j)
{
	struct llama_state *s = j->s;
	struct npu3588_attn_job a;

	if (!s->r88 || j->swa || j->n <= 0 ||
	    !npu3588_lattn_wants(s->r88, (unsigned)(j->pos0 + j->n)))
		return -1;
	attn_npu3588_job(j, &a);
	return npu3588_lattn(s->r88, &a, j->l, s->m->n_layer, (unsigned)s->n_ctx);
}

/*
 * CHARSIU_NPU3588_DATTN (NOT EXACT: q, k and the probabilities in fp16; ON by
 * default on the RK3588 from CHARSIU_NPU3588_DATTN_MIN = 3072 positions of
 * context; =0 is the CPU kernel at every length): a DECODE row's attention
 * on the NPU, npu3588_dattn_begin/_mid/_end over the long-prompt arm's fp16
 * mirror (npu3588.c says what it rounds). Kv heads [0, g) go there and the
 * rest to the CPU's kernel, which runs in two halves around the NPU's
 * softmax step; g is CHARSIU_NPU3588_DATTN_KV, every kv head by default (0
 * is every head on the CPU). Full layers only.
 *
 * WHY ON, AND FROM 3072. r530 (TaishanPi 4M, Qwen3-4B W4A8, 3800 tokens of
 * history): every head on the NPU over 1024-position key blocks
 * (CHARSIU_NPU3588_LATTN_KB) with the mirror appended by cache line
 * (CHARSIU_NPU3588_DATTN_DCC) took 1.08-1.10 ms a layer against the CPU quad
 * kernel's 1.31, 7.53-7.70 tok/s against 7.17; the splits lost. r532: even
 * at ~2000 tokens, slower and noisy at ~1000, +5..9% at 3800. Perplexity of
 * the token loop past a prompt (r532, gate-4b), NPU against CPU, WikiText-2
 * 948 targets after 1100 tokens / p3800.txt 900 after 2900: Qwen3-0.6B
 * -0.6% / +0.9%, Qwen3-1.7B +0.8% / +1.7%, Qwen3-4B +0.36% / +0.53%.
 *
 * WHY BOTH. r508 put Qwen3-4B's decode attention at 3800 tokens on the CPU's
 * four-query kernel at 47 ms a token, compute bound (one A76 3.2 GB/s of the
 * half cache, four 12 GB/s, against 26 GB/s the four can read), and on the
 * NPU through the prompt arm at about 4.5 ms a layer (a loss). rocket raises
 * an interrupt a task, so the NPU's side carries a fixed cost a key block
 * whatever the bytes; the two engines are limited by different things, so
 * heads split between them add their rates rather than share one.
 */
static int dattn_npu_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU3588_DATTN", 1);
	return v;
}

static unsigned dattn_min(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU3588_DATTN_MIN");

		v = e && *e ? atoi(e) : 3072;
		if (v < 1)
			v = 1;
	}
	return (unsigned)v;
}

static unsigned dattn_kv(unsigned nkv)
{
	static int v = -2;

	if (v == -2) {
		const char *e = getenv("CHARSIU_NPU3588_DATTN_KV");

		v = e && *e ? atoi(e) : -1;
	}
	if (v < 0)
		return nkv;
	return (unsigned)v < nkv ? (unsigned)v : nkv;
}

static void attn_range(void (*fn)(void *, uint64_t, uint64_t), void *aj,
		       uint64_t h0, uint64_t h1, int pos, unsigned grain);

static void attn_decode_job(const struct attn_job *aj, uint32_t n_head,
			    struct npu3588_attn_job *a)
{
	struct llama_state *s = aj->s;

	memset(a, 0, sizeof(*a));
	a->m = 1;
	a->n_head = n_head;
	a->nkv = aj->nkv;
	a->hd = aj->hd;
	a->pos0 = aj->pos;
	a->scale = aj->scale;
	a->q = aj->q;
	a->qstride = (size_t)n_head * aj->hd;
	a->out = s->xb;
	a->ostride = (size_t)n_head * aj->hd;
	if (kv_posmajor()) {
		size_t b = (size_t)aj->l * s->n_ctx * aj->kvdim;

		a->k = s->kcache + b;
		a->v = s->vcache + b;
		a->kvt = aj->kvdim;
		a->kvh = aj->hd;
	} else {
		size_t b = (size_t)aj->l * aj->nkv * s->n_ctx * aj->hdmax;

		a->k = s->kcache + b;
		a->v = s->vcache + b;
		a->kvt = aj->hdmax;
		a->kvh = (size_t)s->n_ctx * aj->hdmax;
	}
}

/*
 * The split decode attention; 0 when every head was computed (NPU and CPU),
 * -1 when the NPU took nothing (the caller runs the CPU over every head).
 */
static int attn_decode3588(void (*fn)(void *, uint64_t, uint64_t),
			   struct attn_job *aj, uint32_t n_head, unsigned grain)
{
	struct llama_state *s = aj->s;
	struct npu3588_attn_job a;
	unsigned g, gqa = aj->gqa;
	uint64_t h0, mid;

	if (!dattn_npu_on() || !s->r88 || aj->t0 != 0 || !gqa ||
	    (unsigned)aj->pos + 1 < dattn_min())
		return -1;
	g = dattn_kv(aj->nkv);
	if (!g)
		return -1;
	attn_decode_job(aj, n_head, &a);
	if (npu3588_dattn_begin(s->r88, &a, aj->l, s->m->n_layer,
				(unsigned)s->n_ctx, 0, g))
		return -1;
	h0 = (uint64_t)g * gqa;
	mid = h0 + (n_head - h0) / gqa / 2 * gqa;
	attn_range(fn, aj, h0, mid, aj->pos, grain);
	if (npu3588_dattn_mid(s->r88)) {
		attn_range(fn, aj, mid, n_head, aj->pos, grain);
		attn_range(fn, aj, 0, h0, aj->pos, grain);
		return 0;
	}
	attn_range(fn, aj, mid, n_head, aj->pos, grain);
	if (npu3588_dattn_end(s->r88))
		attn_range(fn, aj, 0, h0, aj->pos, grain);
	return 0;
}

static int attn_npu_any(struct attn_block_job *j)
{
	if (!attn_lattn3588(j))
		return 0;
	if (!attn_npu_layer(j))
		return 0;
	return attn_npu3588(j);
}


/*
 * CHARSIU_ATTN_NPU_CHECK=2: IS THE fp16 ATTENTION WRONG, OR ONLY NOT REPEATABLE?
 *
 * r487 (TaishanPi 3M): a 1788-token prompt gave a different greedy text on
 * every run while CHARSIU_ATTN_NPU=0 repeated, and so did CHARSIU_NPU=0,
 * which left this path on. =1 above compares against the fp32 CPU arm, which
 * cannot tell an fp16 rounding from a wrong word: the two arms differ by
 * fp16 everywhere. This compares against a CPU EMULATION of what the NPU
 * path computes -- q and K rounded to fp16, the scores in double rounded to
 * float, the same softmax_scaled, the probabilities and V rounded to fp16,
 * the values in double -- so what is left is the hardware's own accumulation,
 * and runs the NPU arm a SECOND time on the same inputs to see whether it
 * agrees with itself. One line a layer a chunk:
 *
 *   rep    cells that differ between the two NPU runs, and the largest gap
 *   emu    the largest gap to the emulation, the rms gap, the largest
 *          |value|, and cells over 1e-2 of their row's largest |value|
 *          (an accumulation-order difference is ~1e-6 of it; a wrong word
 *          is not), with the worst cell's row, head and channel
 *   nan    non-finite cells in either NPU run
 *
 * The CPU's fp32 answer is what the run keeps, so the text is the CPU arm's.
 * Only the default cache layout and full-attention layers are checked, and
 * only CHARSIU_ATTN_NPU_CHECK_LAYER (14 unless set); a model with fewer
 * layers than that is simply not checked.
 */
static int attn_npu_check2(struct attn_block_job *j)
{
	struct llama_state *s = j->s;
	size_t cells = (size_t)j->n * j->n_head * j->hd;
	size_t qstride = (size_t)j->n_head * j->hd;
	float *o1 = malloc(cells * sizeof(float));
	float *o2 = malloc(cells * sizeof(float));
	float *emu = malloc(cells * sizeof(float));
	float *sc = malloc((size_t)(j->pos0 + j->n) * sizeof(float));
	float *k16 = NULL, *v16 = NULL;
	size_t T = (size_t)(j->pos0 + j->n), nrep = 0, nnan = 0, nbig = 0;
	double repmax = 0, emax = 0, esq = 0, vmax = 0;
	size_t wr = 0, wh = 0, wc = 0;
	float *cpu = NULL;
	double cmax = 0;
	int rc = -1, have = 0;

	if (!o1 || !o2 || !emu || !sc || kv_posmajor())
		goto out;
	/* the CPU arm FIRST, so its distance to the emulation says whether
	 * the emulation itself is sane -- on a desk with no NPU that is the
	 * only line there is, and it is what tests the emulation */
	memset(j->out, 0, cells * sizeof(float));
	if (attn_block_cpu(j))
		goto out;
	cpu = malloc(cells * sizeof(float));
	if (!cpu)
		goto out;
	memcpy(cpu, j->out, cells * sizeof(float));
	if (!attn_npu_any(j)) {
		memcpy(o1, j->out, cells * sizeof(float));
		if (!attn_npu_any(j)) {
			memcpy(o2, j->out, cells * sizeof(float));
			have = 2;
		} else {
			memcpy(o2, o1, cells * sizeof(float));
			have = 1;
		}
	} else {
		memcpy(o1, cpu, cells * sizeof(float));   /* no NPU: emu vs cpu only */
		memcpy(o2, cpu, cells * sizeof(float));
	}
	k16 = malloc(T * j->hd * sizeof(float));
	v16 = malloc(T * j->hd * sizeof(float));
	if (!k16 || !v16)
		goto out;
	for (uint32_t h = 0; h < j->n_head; h++) {
		uint32_t kvh = h / j->gqa;
		size_t b = (size_t)(j->l * j->nkv + kvh) * s->n_ctx * j->hdmax;

		for (size_t t = 0; t < T; t++)
			for (uint32_t c = 0; c < j->hd; c++) {
				k16[t * j->hd + c] = charsiu_half_to_float(
					charsiu_float_to_half(
					s->kcache[b + t * j->hdmax + c]));
				v16[t * j->hd + c] = charsiu_half_to_float(
					charsiu_float_to_half(
					s->vcache[b + t * j->hdmax + c]));
			}
		for (int r = 0; r < j->n; r++) {
			int pos = j->pos0 + r;
			const float *q = j->q + (size_t)r * qstride + h * j->hd;
			float *e = emu + (size_t)r * qstride + h * j->hd;
			double rowmax = 0;

			for (int t = 0; t <= pos; t++) {
				double d = 0;

				for (uint32_t c = 0; c < j->hd; c++)
					d += (double)charsiu_half_to_float(
						charsiu_float_to_half(q[c]))
					   * k16[(size_t)t * j->hd + c];
				sc[t] = (float)d;
			}
			softmax_scaled(sc, pos + 1, j->scale);
			for (uint32_t c = 0; c < j->hd; c++) {
				double d = 0;

				for (int t = 0; t <= pos; t++)
					d += (double)charsiu_half_to_float(
						charsiu_float_to_half(sc[t]))
					   * v16[(size_t)t * j->hd + c];
				e[c] = (float)d;
				if (fabs(d) > rowmax)
					rowmax = fabs(d);
			}
			for (uint32_t c = 0; c < j->hd; c++) {
				size_t i = (size_t)r * qstride + h * j->hd + c;
				double g = fabs((double)o1[i] - (double)e[c]);

				if (!isfinite(o1[i]) || !isfinite(o2[i]))
					nnan++;
				if (memcmp(&o1[i], &o2[i], sizeof(float))) {
					double rg = fabs((double)o1[i] - o2[i]);

					nrep++;
					if (rg > repmax || rg != rg)
						repmax = rg;
				}
				if (fabs((double)cpu[i] - e[c]) > cmax)
					cmax = fabs((double)cpu[i] - e[c]);
				esq += g * g;
				if (g > 1e-2 * (rowmax > 0 ? rowmax : 1))
					nbig++;
				if (g > emax) {
					emax = g;
					wr = (size_t)r; wh = h; wc = c;
				}
				if (fabs(e[c]) > vmax)
					vmax = fabs(e[c]);
			}
		}
	}
	fprintf(stderr, "charsiu: attn check layer %u rows %d..%d: %s rep "
		"%zu/%zu differ (max %.3g) | emu max %.3g rms %.3g of |v| %.3g, "
		"%zu over 1e-2 of row, worst row %zu head %zu ch %zu (npu %.6g "
		"emu %.6g) | nan %zu | cpu-fp32 to emu max %.3g\n", j->l,
		j->pos0, j->pos0 + j->n - 1,
		have == 2 ? "npu x2" : have ? "npu x1" : "NO NPU (cpu as npu)",
		nrep, cells, repmax, emax, sqrt(esq / (double)cells), vmax, nbig,
		wr, wh, wc, (double)o1[wr * qstride + wh * j->hd + wc],
		(double)emu[wr * qstride + wh * j->hd + wc], nnan, cmax);
	memcpy(j->out, cpu, cells * sizeof(float));
	rc = 0;
out:
	free(o1); free(o2); free(emu); free(sc); free(k16); free(v16);
	free(cpu);
	return rc;
}

static int attn_block(struct attn_block_job *j)
{
	int R = attn_block_rows(), n = j->n;

	if (R <= 0 || n <= 0)
		return 0;
	if (R > n)
		R = n;
	/* BEFORE either arm runs: the CPU one sizes its scores buffer from
	 * j->R, and the check arm calls it directly */
	j->R = R;
	/* a verify pass stays on the CPU arm: see in_verify */
	if (j->s->in_verify) {
		double t0 = now_ms();
		int rc = attn_block_cpu(j);

		verify_attn_ms += now_ms() - t0;
		return rc;
	}
	/*
	 * THIS IS NOT A BIT EXACT SUBSTITUTION AND MUST NOT BE CHECKED AS
	 * ONE. Every matmul the group runs was proved identical to the same
	 * matmul alone, but the CPU arm carries the whole of attention in
	 * fp32 and this carries the inputs in fp16, so the two agree to fp16
	 * and not further. Tokens may differ where a logit is close.
	 *
	 * CHARSIU_ATTN_NPU_CHECK runs BOTH arms on the same rows and reports
	 * how far apart they land, keeping the CPU's answer so the text stays
	 * the reference text. That is the instrument for "is this attention
	 * or is it noise"; comparing the sentences alone cannot tell a
	 * rounding difference from a cache written in the wrong order.
	 */
	if (attn_npu_check() >= 2) {
		/* one layer, CHARSIU_ATTN_NPU_CHECK_LAYER (default 14): the
		 * emulation is a double loop over every position of every row,
		 * seconds a chunk at 1700 tokens; the other layers run the
		 * ordinary path so the run is the run being diagnosed */
		const char *e = getenv("CHARSIU_ATTN_NPU_CHECK_LAYER");
		uint32_t cl = e && *e ? (uint32_t)atoi(e) : 14u;

		if (j->l == cl && !j->swa) {
			if (attn_npu_check2(j) == 0)
				return 0;
			return attn_block_cpu(j);
		}
		if (!attn_npu_any(j))
			return 0;
		return attn_block_cpu(j);
	}
	if (attn_npu_check()) {
		size_t cells = (size_t)n * j->n_head * j->hd;
		float *mine = malloc(cells * sizeof(float));

		if (mine && !attn_npu_any(j)) {
			double worst = 0, ref = 0;
			size_t i;

			memcpy(mine, j->out, cells * sizeof(float));
			memset(j->out, 0, cells * sizeof(float));
			if (attn_block_cpu(j)) {
				free(mine);
				return -1;
			}
			for (i = 0; i < cells; i++) {
				double d = fabs((double)mine[i]
						- (double)j->out[i]);

				if (d > worst)
					worst = d;
				if (fabs((double)j->out[i]) > ref)
					ref = fabs((double)j->out[i]);
			}
			fprintf(stderr, "charsiu: fp16 attention layer %u, "
				"%d rows: worst %.4g against a largest of "
				"%.4g (%.2g relative)\n", j->l, n, worst, ref,
				ref > 0 ? worst / ref : 0.0);
			free(mine);
			return 0;
		}
		free(mine);
	} else if (!attn_npu_any(j)) {
		/* falling back is always safe: the float cache is written
		 * either way and the CPU arm reads only it */
		return 0;
	}
	return attn_block_cpu(j);
}

/*
 * THE VERIFY ROWS THROUGH THE GROUPED KERNEL. A speculative pass is 2 to 8
 * rows at consecutive positions over one cache, so every query of every row
 * that reads a kv head goes through ONE pass over that head's K and V, where
 * attn_block_heads makes one pass a query head. Row r of the chunk sees
 * [tlo(r), pos0 + r], the two heads of one row share it and pair.
 *
 * The unit is (kv head, a slice of the rows). With at least as many kv heads
 * as threads a unit is a whole kv head and the cache is read once; with fewer
 * (gemma-3-1b has one) the rows are split so the threads have work, and each
 * slice reads the head again -- the trade attn_block_heads makes per head.
 */
#define GQA_VERIFY_ROWS 8

struct gqa_rows_job {
	struct attn_block_job *j;
	unsigned split;      /* row slices a kv head */
};

static void attn_gqa_rows(void *ctx, uint64_t u0, uint64_t nu)
{
	struct gqa_rows_job *g = ctx;
	struct attn_block_job *j = g->j;
	struct llama_state *s = j->s;
	size_t qstride = (size_t)j->n_head * j->hd;
	uint64_t u;

	for (u = u0; u < u0 + nu; u++) {
		uint32_t kvh = (uint32_t)(u / g->split);
		unsigned part = (unsigned)(u % g->split);
		int r0 = (int)(part * (unsigned)j->n / g->split);
		int r1 = (int)((part + 1) * (unsigned)j->n / g->split);
		const float *kf, *vf;
		const uint16_t *kh, *vh;
		size_t ks;
		struct gqa_q Q[GQA_QMAX];
		unsigned n = 0;

		gqa_bases(s, j->l, kvh, j->hd, j->hdmax, j->kvdim, j->nkv,
			  &kf, &vf, &kh, &vh, &ks);
		for (int r = r0; r < r1; r++) {
			int pos = j->pos0 + r;
			int tlo = j->swa && pos + 1 > j->n_swa
				? pos + 1 - j->n_swa : 0;

			for (uint32_t h = kvh * j->gqa; h < (kvh + 1) * j->gqa;
			     h++) {
				if (n == GQA_QMAX) {
					attn_gqa_group(Q, n, kf, vf, kh, vh, ks,
						       j->hd, j->scale);
					n = 0;
				}
				/* the scores where attn_block_heads keeps
				 * them: unit h, row r of its one block */
				Q[n++] = (struct gqa_q){
					j->q + (size_t)r * qstride + h * j->hd,
					s->batt + ((size_t)h * j->R + r)
						  * s->n_ctx,
					j->out + (size_t)r * qstride + h * j->hd,
					tlo, pos };
			}
		}
		if (n)
			attn_gqa_group(Q, n, kf, vf, kh, vh, ks, j->hd,
				       j->scale);
	}
}

static int attn_block_cpu(struct attn_block_job *j)
{
	struct llama_state *s = j->s;
	int R = j->R;
	int verify = attn_gqa_on() && j->n <= GQA_VERIFY_ROWS && R == j->n
		     && j->hd <= GQA_HDMAX;

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	/*
	 * A PROMPT CHUNK THROUGH THE KV UNIT, when it can take it; a worker
	 * that could not get its scratch leaves the job to the head kernel
	 * below, which rewrites every output it touched.
	 */
	if (!verify && attn_kv_plan(j)) {
		int RB = j->kv_rows;
		uint64_t nu = (uint64_t)j->nkv * ((j->n + RB - 1) / RB);

		if (attn_block_pool())
			pool_run_chunk(attn_kv_units, j, nu, 1, 1);
		else
			attn_kv_units(j, 0, nu);
		if (!j->kv_failed)
			return 0;
	}
#endif
	/* scores: [n_head][R][n_ctx], each head's block its own */
	{
		/* THE SCRATCH IS PER UNIT NOW, and the unit is (head, row
		 * block), so it grows by ceil(n/R). A head-indexed buffer was
		 * only safe while one worker owned a whole head. */
		unsigned nblk = attn_hr() ? (unsigned)((j->n + R - 1) / R) : 1;
		size_t want = (size_t)j->n_head * nblk * R * s->n_ctx;

		if (!s->batt || s->batt_rows < (unsigned)R
		    || s->batt_units < (size_t)j->n_head * nblk) {
			free(s->batt);
			s->batt = malloc(want * sizeof(float));
			if (!s->batt) {
				s->batt_rows = 0;
				s->batt_units = 0;
				return -1;
			}
			s->batt_rows = (unsigned)R;
			s->batt_units = (size_t)j->n_head * nblk;
		}
		/*
		 * A VERIFY PASS, OR A PROMPT CHUNK THAT SHORT, through the
		 * grouped kernel. R == n here (attn_block clamps it), so the
		 * scratch above is one block a head and attn_gqa_rows indexes
		 * it the way attn_block_heads would.
		 */
		if (verify) {
			unsigned th = (unsigned)charsiu_threads();
			struct gqa_rows_job g = { j, 1 };

			if (attn_block_pool() && th > j->nkv)
				g.split = (th + j->nkv - 1) / j->nkv;
			if (g.split > (unsigned)j->n)
				g.split = (unsigned)j->n;
			if (attn_block_pool())
				charsiu_parallel_for(attn_gqa_rows, &g,
						     (uint64_t)j->nkv * g.split);
			else
				attn_gqa_rows(&g, 0, (uint64_t)j->nkv * g.split);
			return 0;
		}
		if (attn_block_pool())
			charsiu_parallel_for(attn_block_heads, j,
					     (uint64_t)j->n_head * nblk);
		else
			attn_block_heads(j, 0, (uint64_t)j->n_head * nblk);
	}
	return 0;
}

/*
 * A PROMPT IN CHUNKS, WHICH IS WHERE THE BATCHED MATMUL PAYS.
 *
 * Every projection in a prompt is the same weights against a different row, so
 * a token at a time re-streams the whole model per token. The probe measures
 * 5.14x at m = 32 on the projections alone.
 *
 * THIS IS A SECOND COPY OF THE LAYER LOOP AND IT IS DELIBERATELY BLIND.
 *
 * llama_forward carries seven architectures: gemma3's sliding window and two
 * rope bases, gemma4's per layer embeddings and shared KV, qwen3's q and k
 * norms, biases, post norms, the softcaps. Reimplementing all of that here is
 * how two copies quietly stop agreeing. So this handles the plain case and
 * REFUSES the rest, once and up front, and the caller falls back to the token
 * loop -- which is correct for all seven and merely slower.
 *
 * WHAT IS BATCHED: the feed forward, 63% of the projection time (gate and up
 * 39%, down 24%). q, k, v and o stay one row at a time, because batching those
 * means duplicating the attention half too, and that is where the architectures
 * differ. Rows are still walked in order inside a layer: row r's attention
 * reads the KV that the rows before it wrote.
 *
 * AND THE HEAD IS NOT BATCHED AT ALL. A prompt needs logits for its last
 * token and no other, so the widest projection in the model is skipped n - 1
 * times rather than made n times wider.
 */
static int npu_id_for(struct llama_state *s, const struct gguf_tensor *w)
{
	const struct npu_tensor *nt;

	if (!npu_mode() || !s->pool.dev || w->type == GGML_F32 || w->type == GGML_F16)
		return -1;
	nt = npu_get(s, w);
	if (!nt)
		return -1;
	for (unsigned i = 0; i < s->pool.n; i++)
		if (&s->pool.t[i] == nt)
			return s->pool.id[i];
	return -1;
}

/*
 * n rows on the RK3588 backend, 1 if it took them. Each row is quantised on
 * its own, as the token loop's matvec would, so a refusal and the per-row
 * fallback after it compute the same bits.
 */
static int r88_rows(struct llama_state *s, const struct gguf_tensor *w,
		    const float *X, int n, float *Y, uint32_t k, uint32_t nout)
{
	const struct npu_tensor *nt;

	/* a verify row must compute what the single step computes */
	if (!s->r88 || !npu_mode() || !s->act.q1 || n < 1 ||
	    w->type == GGML_F32 || w->type == GGML_F16 || r88_decode_cpu(s))
		return 0;
	nt = npu_get(s, w);
	/* the rows are k apart and the answers nout apart: both the tensor's */
	if (!nt || nt->k != k || nt->n != nout)
		return 0;
	return !npu3588_matmul(s->r88, nt, X, (unsigned)n, Y);
}

/*
 * The members of a batched group on the RK3588 backend as one round a chunk
 * (npu3588_matmul_group), each gated as r88_rows gates it; whatever the round
 * did not do goes through matmul_rows on its own, which is the per tensor path
 * this replaces. Returns 1 when some round ran, so the caller does not run the
 * members again, and 0 -- nothing done, nothing written -- otherwise.
 */
static int matmul_rows(struct llama_state *s, const struct gguf_tensor *w,
		       const float *X, int n, float *Y, uint32_t k,
		       uint32_t nout);
static int r88_rows_group(struct llama_state *s,
			  const struct gguf_tensor *const *ws,
			  float *const *Ys, unsigned nt, const float *X, int n,
			  double t0)
{
	const struct npu_tensor *gt[NPU3588_GROUP_MAX];
	float *gy[NPU3588_GROUP_MAX];
	unsigned idx[NPU3588_GROUP_MAX], ng = 0, got, done = 0;

	if (!npu_mode() || !s->act.q1 || nt > NPU3588_GROUP_MAX ||
	    r88_decode_cpu(s))
		return 0;
	for (unsigned i = 0; i < nt; i++) {
		const struct gguf_tensor *w = ws[i];
		const struct npu_tensor *t;

		if (w->type == GGML_F32 || w->type == GGML_F16)
			continue;
		t = npu_get(s, w);
		/* the rows are k apart and the answers nout apart: both the tensor's */
		if (!t || t->k != w->ne[0] || t->n != w->ne[1])
			continue;
		gt[ng] = t;
		gy[ng] = Ys[i];
		idx[ng++] = i;
	}
	if (ng < 2)
		return 0;
	got = npu3588_matmul_group(s->r88, gt, ng, X, (unsigned)n, gy);
	if (!got)
		return 0;
	bmm_calls++;
	for (unsigned j = 0; j < ng; j++)
		if (got & (1u << j))
			done |= 1u << idx[j];
	if (stage_on > 0)
		bmm_wrap_ms += now_ms() - t0;
	for (unsigned i = 0; i < nt; i++)
		if (!(done & (1u << i)))
			matmul_rows(s, ws[i], X, n, Ys[i], (uint32_t)ws[i]->ne[0],
				    (uint32_t)ws[i]->ne[1]);
	return 1;
}

/*
 * n ROWS THROUGH ONE MATRIX ON THE CPU, the weights read from memory once
 * (cpukern_rows_m) instead of once a row: every row's activation is quantised
 * first, over the pool, then the matrix's rows are cut across it. The same
 * bits as n calls of matvec. Returns nonzero when it does not apply and
 * nothing was written: the NPU's number format, one row, no repacked weights.
 * CHARSIU_CPU_BATCH=0 is a row at a time, and a number from 2 to 512 is the
 * most rows a pass over the weights takes. At 64 a prompt chunk of 80
 * (llama_prefill_chunk_default) is two passes, 64 and 16.
 */
#define CPU_BATCH 64
#define CPU_BATCH_MAX 512

static int cpu_batch(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_CPU_BATCH");

		v = e ? atoi(e) : 1;
		if (v < 2)
			v = charsiu_env_flag("CHARSIU_CPU_BATCH", 1) ? CPU_BATCH : 0;
		if (v > CPU_BATCH_MAX)
			v = CPU_BATCH_MAX;
	}
	return v;
}

struct mmc_job {
	const struct cpukern *ck;
	struct charsiu_act *a;
	const float *x;
	float *y;
	uint32_t k, nout;
	unsigned m;
	int nosum;
};

static void mmc_quant(void *ctx, uint64_t j0, uint64_t n)
{
	struct mmc_job *g = ctx;

	for (uint64_t j = j0; j < j0 + n; j++) {
		charsiu_act_set(&g->a[j], g->x + j * g->k, (int)g->k);
		g->a[j].nosum = g->nosum;
		charsiu_act_blocks(&g->a[j]);
	}
}

static void mmc_rows(void *ctx, uint64_t r0, uint64_t n)
{
	struct mmc_job *g = ctx;

	cpukern_rows_m(g->ck, g->a, g->m, g->y, g->nout, r0, n);
}

static int matmul_cpu(struct llama_state *s, const struct gguf_tensor *w,
		      const float *X, int n, float *Y, uint32_t k, uint32_t nout)
{
	const int most = cpu_batch();
	static struct charsiu_act *acts;
	static uint32_t wide;
	struct mmc_job g;

	if (!most || n < 2 || npu_mode() || w->ne[0] != k || w->ne[1] != nout)
		return -1;
	g.ck = cpukern_get(w, (unsigned)n);
	if (!g.ck)
		return -1;
	if (wide < k) {
		struct charsiu_act *na = calloc(most, sizeof(*na));

		for (int j = 0; na && j < most; j++)
			if (charsiu_act_alloc(&na[j], (int)k) < 0) {
				while (j--)
					charsiu_act_free(&na[j]);
				free(na);
				na = NULL;
			}
		if (!na)
			return -1;
		for (int j = 0; acts && j < most; j++)
			charsiu_act_free(&acts[j]);
		free(acts);
		acts = na;
		wide = k;
	}
	/* on this thread first: charsiu_act_set reads its knobs once */
	charsiu_act_set(&acts[0], X, (int)k);
	g.a = acts;
	g.k = k;
	g.nout = nout;
	g.nosum = s->act.nosum;
	for (int r = 0; r < n; r += most) {
		g.m = (unsigned)(n - r < most ? n - r : most);
		g.x = X + (size_t)r * k;
		g.y = Y + (size_t)r * nout;
		pool_run(mmc_quant, &g, g.m, 1);
		pool_run(mmc_rows, &g, nout, CPUKERN_ROWS);
	}
	return 0;
}

int llama_npu_is_rk3588(const struct llama_state *s)
{
	return s && s->r88;
}

/* the RK3566/RK3568's prompt backend; a row it could not hold is done here */
static int r356_rows(struct llama_state *s, const struct gguf_tensor *w,
		     const float *X, int n, float *Y, uint32_t k, uint32_t nout,
		     int same)
{
	const unsigned *bad;
	unsigned nbad;

	if (!s->r356 || w->ne[0] != k || w->ne[1] != nout)
		return 0;
	if (same ? npu356x_matmul_same(s->r356, w, X, (unsigned)n, Y)
		 : npu356x_matmul(s->r356, w, X, (unsigned)n, Y))
		return 0;
	nbad = npu356x_bad_rows(s->r356, &bad);
	for (unsigned i = 0; i < nbad; i++)
		matvec(s, w, X + (size_t)bad[i] * k, Y + (size_t)bad[i] * nout);
	return 1;
}

/* n rows through one set of weights, or the same thing a row at a time */
/* whether the hardware would take a batch of this tensor, without trying one */
static int will_batch(struct llama_state *s, const struct gguf_tensor *w)
{
	return npu_id_for(s, w) >= 0 && charsiu_npu_batches(s->pool.dev);
}

/*
 * OFF BY DEFAULT, and the default is the one the board preferred. See the
 * long note at the call site: fewer fences lost to more weight refetches.
 */
static int prefill_grouped(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_PREFILL_GROUPED", 0);
	return v;
}

/*
 * Returns 1 when the hardware took the whole batch and 0 when this fell back to
 * a row at a time.
 *
 * THE CALLER NEEDS TO KNOW. q, k and v all multiply one RMSNorm output, and
 * matvec_pair sends the three of them in ONE submit -- round 321 measured the
 * fence at 94% of the hardware path and that grouping took 113 fences a token
 * down to 65. Calling matmul_rows three times instead turns n grouped submits
 * into 3n separate ones the moment the batch is refused, which on int4 is
 * always. I did that to this loop two commits ago.
 */
/*
 * `defer` LEAVES THE ANSWER IN THE DEVICE BUFFER for the NEXT matmul's
 * submit to gather behind, which is 1.93 ms a row of CPU work moved into
 * 1.82 ms a row of sleeping fence (r407). It is only legal when the very next
 * thing the caller does is another matmul that does not read Y -- gate before
 * up, q before k -- and the caller owes a charsiu_npu_flush before the
 * consumer, because the next matmul can be REFUSED and then nothing on the
 * hardware path will do it.
 */
static int matmul_rows_x(struct llama_state *s, const struct gguf_tensor *w,
			 const float *X, int n, float *Y, uint32_t k,
			 uint32_t nout, int defer)
{
	double t0 = stage_on > 0 ? now_ms() : 0.0, w0;
	int id = npu_id_for(s, w);   /* stages the tensor on first use */

	bmm_calls++;
	if (id < 0)     /* the _same calls after this one must repack */
		charsiu_npu_new_input(s->pool.dev);
	if (id >= 0) {
		w0 = stage_on > 0 ? charsiu_npu_batch_wall(s->pool.dev, 0) : 0.0;
		if (!(defer ? charsiu_npu_matmul_defer(s->pool.dev, id, X,
						       (unsigned)n, Y)
			    : charsiu_npu_matmul(s->pool.dev, id, X,
						 (unsigned)n, Y))) {
			if (stage_on > 0) {
				double dw = charsiu_npu_batch_wall(s->pool.dev, 0) - w0;

				bmm_entry_ms += dw;
				bmm_dev = s->pool.dev;
				bmm_wrap_ms += now_ms() - t0 - dw;
			}
			return 1;
		}
	}
	if (r88_rows(s, w, X, n, Y, k, nout))
		return 1;
	if (r356_rows(s, w, X, n, Y, k, nout, 0))
		return 1;
	if (stage_on > 0)
		bmm_fell_rows += (unsigned long)n;
	/*
	 * AND IT HAS TO WORK WITHOUT THE NPU, or the loop restructuring
	 * above can only ever be checked on the board.
	 *
	 * BUT NOT ONE ROW AT A TIME. This fell back to n calls to matvec,
	 * which reads every weight row n times -- and the board's own numbers
	 * say what that costs: with CHARSIU_NPU_W4V=1, which is the default and
	 * what Rockchip's table compares against, charsiu_npu_matmul REFUSES
	 * every batch because w4a16 makes one row, so this fallback IS the
	 * prefill. Qwen3 0.6B prefilled at 46 ms a token against a decode of
	 * 63: a token loop with the output head skipped, which is exactly what
	 * the numbers looked like.
	 *
	 * AND gguf_matmul IS NOT THE ANSWER, MEASURED. It reads each weight
	 * row once for all m rows, which is the right idea and the wrong
	 * function: matvec here is LLAMA'S matvec, not gguf_matvec. It uses the
	 * requantised NPU copy when npu_mode is on and the activation's own q1
	 * form, and gguf_matmul knows about neither -- with the activations
	 * unquantised it falls into the scalar float path and dequantises the
	 * weight per row anyway.
	 *
	 *   tinyllama   4880 ms against 1203        FOUR TIMES SLOWER
	 *   qwen2.5     1723 ms against  775
	 *   qwen3       2141 ms against  940, and the text CHANGED
	 *
	 * Two of the four also stopped matching the token loop, which is what
	 * "a different function" looks like from outside. Batching this path
	 * properly means teaching llama's own matvec to take m rows, not
	 * routing around it.
	 */
	/* on the gguf's own weights: matvec's bits, every weight read once */
	if (matmul_cpu(s, w, X, n, Y, k, nout))
		for (int r = 0; r < n; r++)
			matvec(s, w, X + (size_t)r * k, Y + (size_t)r * nout);
	if (stage_on > 0)
		bmm_fell_ms += now_ms() - t0;
	return 0;
}

/*
 * The same call with the input declared unchanged since the previous batched
 * one -- k and v after q, up after gate. The CPU fallback is the same loop.
 */
/*
 * WHICH OF THE THREE SITES MAY REUSE, so a board round can bisect. Every
 * site reuses unless CHARSIU_REUSE_SITES names a subset: any of k, v, up,
 * comma separated. Phase 2 broke Phi-3.5 and gemma4 with all three on, and
 * phase 22 walking the sites is what found the key with no expiry
 * (reusekey.h): k and up broke, and only on the core the leader had not
 * packed.
 */
static int reuse_site(char which)
{
	static const char *sites = NULL;
	static int asked = 0;

	if (!asked) {
		sites = getenv("CHARSIU_REUSE_SITES");
		asked = 1;
	}
	if (!sites || !*sites)
		return 1;
	switch (which) {
	case 'k': return strstr(sites, "k") != NULL && !strstr(sites, "kv-");
	case 'v': return strstr(sites, "v") != NULL;
	case 'u': return strstr(sites, "up") != NULL;
	}
	return 1;
}

static int matmul_rows(struct llama_state *s, const struct gguf_tensor *w,
		       const float *X, int n, float *Y, uint32_t k,
		       uint32_t nout)
{
	return matmul_rows_x(s, w, X, n, Y, k, nout, 0);
}

/*
 * THE OUTPUT HEAD OF A GREEDY VERIFY, WHERE ONLY THE ARGMAX OF A ROW SURVIVES.
 * best[r] is llama_argmax of row r after the softcap, on either path; Y is
 * scratch. On the hardware the tail scale, the softcap and the argmax are one
 * read of Y (src/argmaxrow.h); on the CPU it is the full logits, the softcap
 * over all of them and llama_argmax, which is exactly what the caller did
 * before, so the fallback cannot differ from it. Stage accounting is
 * matmul_rows_x's, line for line.
 */
static int matmul_rows_argmax(struct llama_state *s,
			      const struct gguf_tensor *w, const float *X,
			      int n, float *Y, uint32_t k, uint32_t nout,
			      float cap, int32_t *best)
{
	double t0 = stage_on > 0 ? now_ms() : 0.0, w0;
	int id = npu_id_for(s, w);

	bmm_calls++;
	if (id >= 0) {
		w0 = stage_on > 0 ? charsiu_npu_batch_wall(s->pool.dev, 0) : 0.0;
		if (!charsiu_npu_matmul_argmax(s->pool.dev, id, X, (unsigned)n,
					       Y, cap, best)) {
			if (stage_on > 0) {
				double dw = charsiu_npu_batch_wall(s->pool.dev, 0) - w0;

				bmm_entry_ms += dw;
				bmm_dev = s->pool.dev;
				bmm_wrap_ms += now_ms() - t0 - dw;
			}
			return 1;
		}
	}
	if (stage_on > 0)
		bmm_fell_rows += (unsigned long)n;
	/* on the gguf's own weights: matvec's bits, every weight read once */
	if (matmul_cpu(s, w, X, n, Y, k, nout))
		for (int r = 0; r < n; r++)
			matvec(s, w, X + (size_t)r * k, Y + (size_t)r * nout);
	softcap_logits(Y, (size_t)n * nout, cap);
	for (int r = 0; r < n; r++)
		best[r] = llama_argmax(Y + (size_t)r * nout, nout);
	if (stage_on > 0)
		bmm_fell_ms += now_ms() - t0;
	return 0;
}

static int matmul_rows_defer(struct llama_state *s,
			     const struct gguf_tensor *w, const float *X,
			     int n, float *Y, uint32_t k, uint32_t nout)
{
	return matmul_rows_x(s, w, X, n, Y, k, nout, 1);
}

static int matmul_rows_same_x(struct llama_state *s,
			      const struct gguf_tensor *w, const float *X,
			      int n, float *Y, uint32_t k, uint32_t nout,
			      char site, int defer)
{
	int id = npu_id_for(s, w);

	if (!reuse_site(site))
		return matmul_rows_x(s, w, X, n, Y, k, nout, defer);
	double t0 = stage_on > 0 ? now_ms() : 0.0, w0;
	/* id was taken above, before t0: the staging on first use is not in this
	 * wrapper's column, and the stage clock subtracts it on its own */

	bmm_calls++;
	if (id >= 0) {
		w0 = stage_on > 0 ? charsiu_npu_batch_wall(s->pool.dev, 0) : 0.0;
		if (!(defer ? charsiu_npu_matmul_same_defer(s->pool.dev, id, X,
							   (unsigned)n, Y)
			    : charsiu_npu_matmul_same(s->pool.dev, id, X,
						      (unsigned)n, Y))) {
			if (stage_on > 0) {
				double dw = charsiu_npu_batch_wall(s->pool.dev, 0) - w0;

				bmm_entry_ms += dw;
				bmm_dev = s->pool.dev;
				bmm_wrap_ms += now_ms() - t0 - dw;
			}
			return 1;
		}
	}
	if (r88_rows(s, w, X, n, Y, k, nout))
		return 1;
	if (r356_rows(s, w, X, n, Y, k, nout, 1))
		return 1;
	if (stage_on > 0)
		bmm_fell_rows += (unsigned long)n;
	/* on the gguf's own weights: matvec's bits, every weight read once */
	if (matmul_cpu(s, w, X, n, Y, k, nout))
		for (int r = 0; r < n; r++)
			matvec(s, w, X + (size_t)r * k, Y + (size_t)r * nout);
	if (stage_on > 0)
		bmm_fell_ms += now_ms() - t0;
	return 0;
}

static int matmul_rows_same_defer(struct llama_state *s,
				  const struct gguf_tensor *w, const float *X,
				  int n, float *Y, uint32_t k, uint32_t nout,
				  char site)
{
	return matmul_rows_same_x(s, w, X, n, Y, k, nout, site, 1);
}

/*
 * SPLIT THE ROWS SO THERE IS ALWAYS SOMETHING TO HIDE THE GATHER BEHIND.
 *
 * The deferral above only pays where the caller has a second INDEPENDENT
 * matmul to issue -- gate/up and q/k/v -- and that covers about a quarter of
 * the gather. Rows are independent ALWAYS: chunk rows [0, h) and [h, n) of one
 * tensor read different activations and write different rows of Y, so the
 * first half's answer can be gathered while the second half's job runs, on
 * every tensor including the ones with no partner.
 *
 * IT IS NOT FREE ON THE HARDWARE SIDE. charsiu_int4 --cost at the gate/up
 * shape, k=2048 n=8192, fp16 activations, two passes each:
 *
 *     m = 78   4792 / 4801 us      m = 39   2925 / 2925      m = 20  1976
 *
 * so two halves cost 22% more NPU time than one whole. The trade is only worth
 * making because the gather is LARGER than the fence it hides behind (1.93
 * against 1.82 a row), and 22% of the smaller one buys overlap on the bigger.
 *
 * BOTH HALVES MUST BE EVEN. w4_batch_why_not refuses an odd width -- the
 * accumulator surface is organised in PAIRS of rows and no integer P works for
 * an odd m, which tools/acc_index_check asserts rather than prints.
 *
 * AND BOTH DEFER. The tail is flushed by the caller's charsiu_npu_flush,
 * which every site that uses this already owes.
 *
 * AND THE BOARD SAYS NO: 9153 / 9004 ms against 6829 / 6631, text
 * identical. The arithmetic that predicted a win was right about the hardware
 * and wrong about the CPU, and the entry split says exactly where:
 *
 *     no split      pack 0.81   fence 1.33   read 2.05 ms a row
 *     ROWSPLIT=8    pack 1.46   fence 1.13   read 4.35
 *
 * The FENCE did fall -- the overlap works -- and the gather more than DOUBLED
 * for the same total bytes, with the pack close behind. Both are per CALL
 * costs that do not scale with m: charsiu_pack_input fills the whole input
 * buffer with the zero point before writing anything, and the read walks Y
 * once per slot. Halving the rows doubles the calls and pays each of those
 * twice, which is larger than all the fence there was to hide.
 *
 * Same shape as the dma_sync note in npufp16.c: a cost charged on the WHOLE
 * buffer does not halve when the work does. Default 0; the code is kept so the
 * next person to have this idea can run it rather than write it again.
 */
/*
 * WHICH CALL SITES MAY DEFER, so the residual failures can be attributed to
 * one of them. r408's bisection put 4 of 9 model failures in the pack region
 * and 5 somewhere before the next call even starts; this splits the second
 * group by where it was deferred.
 *
 *   CHARSIU_DEFER_SITE=qkv    only q, k and v
 *   CHARSIU_DEFER_SITE=ffn    only gate and up
 *   anything else, or unset   both
 */
static int defer_site(char c)
{
	static const char *v;

	if (!v) {
		v = getenv("CHARSIU_DEFER_SITE");
		if (!v)
			v = "";
	}
	if (!*v)
		return 1;
	return c == 'q' ? !strcmp(v, "qkv") : !strcmp(v, "ffn");
}

static int rowsplit_min(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_ROWSPLIT");

		/* 0 disables it; otherwise the smallest n worth splitting */
		v = e ? atoi(e) : 0;
	}
	return v;
}

static int matmul_rows_split(struct llama_state *s,
			     const struct gguf_tensor *w, const float *X,
			     int n, float *Y, uint32_t k, uint32_t nout,
			     char site, int same, char group)
{
	int lo = rowsplit_min(), h;

	if (!defer_site(group))
		return same ? matmul_rows_same_x(s, w, X, n, Y, k, nout,
						 site, 0)
			    : matmul_rows(s, w, X, n, Y, k, nout);
	h = (n / 2) & ~1;
	if (!lo || n < lo || h < 2 || n - h < 2)
		return same ? matmul_rows_same_defer(s, w, X, n, Y, k, nout,
						     site)
			    : matmul_rows_defer(s, w, X, n, Y, k, nout);
	/* the FIRST half takes the `same` reuse key if there is one; the
	 * second is a different X and would miss anyway */
	if (same)
		matmul_rows_same_defer(s, w, X, h, Y, k, nout, site);
	else
		matmul_rows_defer(s, w, X, h, Y, k, nout);
	return matmul_rows_defer(s, w, X + (size_t)h * k, n - h,
				 Y + (size_t)h * nout, k, nout);
}

/*
 * q/k/v OR gate/up AS ONE NPU CALL: charsiu_npu_matmul_group.
 *
 * ON BY DEFAULT since the board A/B of 2026-11-24 (CM5, Qwen3-0.6B int4):
 * faster than the per tensor calls in every speculative run, 0 fall backs,
 * plain decode untouched (m = 1 never comes here). CHARSIU_NPU_BATCH_GROUP=0
 * restores the per tensor calls. UNMEASURED ON BATCHED PREFILL, which goes
 * through here too at its own widths. It is for the speculative verify pass, m = 2..8 rows, where each of
 * these projections is one slot on Qwen3-0.6B and one slot is one core: the
 * per tensor calls below keep one core busy at a time and pay a pack and a
 * fence each. The group packs X once a device, submits both devices and
 * fences once. The arithmetic is the same slots on the same cores, so the
 * text must not move; the board says whether the time does.
 *
 * Returns 1 when the hardware did every member, all of Ys written, and 0
 * when it did NONE of them usefully -- switched off, a tensor not staged,
 * any member refused at this width -- and the caller must then run its per
 * tensor calls exactly as it does with the switch off. Nothing is deferred:
 * the caller's charsiu_npu_flush after it is a no-op, and harmless.
 *
 * NOT TOGETHER WITH CHARSIU_NPU_ROWSPLIT, which is a different experiment on
 * the same calls; with that set this always says 0.
 */
static int batch_group(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_BATCH_GROUP", 1);
	return v;
}

static int matmul_rows_group(struct llama_state *s,
			     const struct gguf_tensor *const *ws,
			     float *const *Ys, unsigned nt, const float *X,
			     int n)
{
	int ids[4];
	double t0, w0;

	if (!batch_group() || rowsplit_min() || nt < 2 || nt > 4 || n < 2)
		return 0;
	t0 = stage_on > 0 ? now_ms() : 0.0;
	if (!s->pool.dev && s->r88)
		return r88_rows_group(s, ws, Ys, nt, X, n, t0);
	for (unsigned i = 0; i < nt; i++) {
		ids[i] = npu_id_for(s, ws[i]);   /* stages on first use */
		if (ids[i] < 0)
			return 0;
	}
	w0 = stage_on > 0 ? charsiu_npu_batch_wall(s->pool.dev, 0) : 0.0;
	if (charsiu_npu_matmul_group(s->pool.dev, ids, nt, X, (unsigned)n, Ys))
		return 0;
	/* ONE ENTRY, so one call: the count is what this is meant to cut */
	bmm_calls++;
	if (stage_on > 0) {
		double dw = charsiu_npu_batch_wall(s->pool.dev, 0) - w0;

		bmm_entry_ms += dw;
		bmm_dev = s->pool.dev;
		bmm_wrap_ms += now_ms() - t0 - dw;
	}
	return 1;
}

/*
 * WHY IT WILL NOT, NOT JUST THAT IT WILL NOT. A refusal that returns 0 makes
 * the caller fall back silently, and a board log then shows a batched run and a
 * control run at the same rate with nothing to say which of the two things that
 * means: the flag did nothing, or the architecture was never batchable and both
 * halves ran the same code. That cost a whole round on Phi-3.5, where wk and wv
 * are fused and this refuses on the first layer.
 *
 * The string is the reason and NULL means it will batch.
 */
const char *llama_batch_why_not(const struct llama_model *m)
{
	/*
	 * EVERY REASON, NOT THE FIRST ONE. Returning the first costs a
	 * board round each time it is fixed: gemma4 came back "a value norm",
	 * and the round after that would have said "KV shared between layers",
	 * and the one after that something else again. One line should say the
	 * whole distance to a batched prompt.
	 */
	static char buf[256];
	size_t n = 0;

	/*
	 * THE MODEL IS UNUSED TODAY AND THE PARAMETER STAYS. Every refusal
	 * that ever lived here was a property of the model, and the next one
	 * will be too; taking it out would make putting one back an API change
	 * across four call sites and two tools, at the moment somebody is
	 * trying to write down a fault rather than refactor.
	 */
	(void)m;
	buf[0] = 0;
#define WHY(cond, txt) do {                                                 \
		if (cond) {                                                 \
			int w_ = snprintf(buf + n, sizeof(buf) - n, "%s%s",  \
					  n ? ", " : "", txt);              \
			if (w_ > 0 && (size_t)w_ < sizeof(buf) - n)         \
				n += (size_t)w_;                            \
		}                                                           \
	} while (0)

	WHY(kv_posmajor(), "a position major KV cache");
	/*
	 * GEMMA4 AND PHI3 CAME OFF THIS LIST ON 2026-08-30, and what they
	 * were refused for was never true of either of them.
	 *
	 * gemma4 was refused for its per layer embeddings and phi3 for having
	 * q, k and v as views of one attn_qkv. Both notes said, in as many
	 * words, that this was a hypothesis about the cause and only a fact
	 * about the model. Both hypotheses are dead:
	 *
	 *  - phi3's batched matmul is EXACT at every even width: 225 tensors,
	 *    18000 of 18000 rows at m = 80, worst relative 1.61e-04. Being a
	 *    view had nothing to do with it.
	 *  - gemma4's failures were every one of them an ODD last chunk. Its
	 *    88 token prompt tails at 24 and came back clean ten times; the
	 *    rounds that called it wrong were reading a 89 token prompt --
	 *    one trailing space in a test script -- which tails at 25.
	 *
	 * What was actually wrong is two things, and neither is a property of
	 * an architecture:
	 *
	 *  1. an odd batch width has no expression on the accumulator surface,
	 *     which is organised in pairs of rows. The chunker only emits even
	 *     widths now and npudev refuses the rest.
	 *  2. the two NPU cores corrupt each other when their submits overlap.
	 *     phi3 at width 24: 13 of 16 wrong overlapped, 0 of 16 with one
	 *     core, 0 of 16 with the submits serialised. Serialised is the
	 *     default now.
	 *
	 * WHAT WOULD PUT SOMETHING BACK HERE. This list is empty but for a
	 * debug switch, so the next architecture will not be refused by it --
	 * it will be MISSED by it, the way blk.N.layer_output_scale was: a
	 * tensor this loop did not apply, on a model nothing refused. A new
	 * architecture means reading llama_forward against this loop line by
	 * line, and then board_text_all.sh on the card, which is the check
	 * that found phi3 on its first run.
	 */
#undef WHY
	if (n)
		return buf;
	/*
	 * FOUR REFUSALS LEFT THIS LIST ON 2026-08-28, and what they cost is
	 * why. Rockchip publish Qwen3-0.6B at 468 ms to the first token on this
	 * board; charsiu took 7354, because a query norm sent the whole prompt
	 * through the token loop. Of the five models in their table that this
	 * tree can run, FOUR were refused -- biases, a query norm, a fused K
	 * and V, per layer embeddings -- and only TinyLLAMA batched.
	 *
	 * The four removed are the ones that are the SAME PER ROW OPERATION the
	 * token loop already does, applied in the same order: a bias, a query
	 * and key norm, the two post norms, and the logit softcap. Refusing
	 * them was right while they were unwritten and became the dominant cost
	 * the moment there was a scoreboard.
	 *
	 * AN ABSENT K OR V AND A SHARED KV LEFT THIS LIST on 2026-08-29, and
	 * neither was a different computation either. gemma4 makes attn_v
	 * optional in every layer, where its absence means V IS K, and drops
	 * attn_k entirely in its last ones, where the layer attends against
	 * L->kv_from's cache -- both of which the token loop has done since
	 * gemma4 landed. What the batched loop had to learn was to ask, three
	 * times, the question the token loop asks: skip the projections that
	 * are not there, skip the cache write, and read the cache the layer
	 * names.
	 *
	 * A VARYING FEED FORWARD WIDTH LEFT THIS LIST on 2026-08-29, and it
	 * was never a computation at all -- it was one buffer sized from
	 * layers[0] instead of from the widest layer. m->n_ff has been the max
	 * since gemma4 landed, so the fix was to allocate from it and read
	 * L->n_ff in the loop, which is what the token loop already did.
	 *
	 * PER LAYER EMBEDDINGS LEFT THIS LIST on 2026-08-29 and they WERE a
	 * computation -- the only one of the five that was. They are a second
	 * embedding table, a projection of the first, a norm a layer slice, and
	 * a gated residual at the bottom of every layer, which is the whole of
	 * what "E2B" means. What made them batchable was that all of it is per
	 * ROW: two matmuls that take n rows and scalar work that does not.
	 *
	 * THE LIST IS NOW EMPTY BUT FOR A DEBUG SWITCH, so the next
	 * architecture will not be refused by it -- it will be MISSED by it,
	 * the way blk.N.layer_output_scale was: a tensor this loop did not
	 * apply, on a model nothing else refused. A new architecture means
	 * reading llama_forward against this loop line by line, not trusting
	 * a NULL from here.
	 *
	 * THE SLIDING WINDOW LEFT THIS LIST TOO, and it was the reason Phi3
	 * and Gemma4 took 23.6 s and 17.6 s to a first token against
	 * Rockchip's 1.8 and 1.2. It is not a mask this loop had to learn: the
	 * attention already takes t0, the oldest position a layer may look at,
	 * because the token loop has passed it since gemma3 landed. What was
	 * missing was passing it, and choosing the window layers' own rope
	 * table and head.
	 */
	return NULL;
}

static int batch_ok(const struct llama_model *m)
{
	const char *why = llama_batch_why_not(m);

	if (!why)
		return 1;
	/*
	 * A REFUSAL WITH NO WAY PAST IT CANNOT BE TESTED.
	 *
	 * gemma4 and phi3 are refused because the board says their batched
	 * prompt is wrong, and each refusal names the property that
	 * distinguishes the model -- per layer embeddings, and weights that are
	 * views. Neither is proven guilty, and the standing alternative is that
	 * neither is guilty at all: m = 8 was four orders out on EVERY model
	 * until CHARSIU_NPU_ONEDEV made it bit exact, so this hardware has one
	 * known way to be wrong at m > 1 that has nothing to do with the model.
	 * If a forced phi3 comes back right on one core, both refusals are
	 * about the wrong thing.
	 *
	 * That experiment needs the refused arm to REACH the hardware, the same
	 * way CHARSIU_NPU_W4_BATCH=height lets the wrong axis through. It says
	 * so on stderr every run: this is a probe switch, and a number measured
	 * under it is a number about a model that is still refused.
	 */
	if (charsiu_env_flag("CHARSIU_BATCH_FORCE", 0)) {
		static int said;

		if (!said++)
			fprintf(stderr, "charsiu: CHARSIU_BATCH_FORCE -- "
				"batching a model that is REFUSED (%s). Its "
				"output is not trusted; check the text.\n", why);
		return 1;
	}
	return 0;
}

/*
 * ROW r OF A BATCHED CHUNK INTO LAYER l's CACHE, at position pos: the float
 * cache (rounded when kv_bits), the half cache and the fp16 mirror, from the
 * row's roped k and its v where the projections left them. The batched layer
 * loop calls it a row at a time after the rope, and the prompt pipeline over
 * its half's rows, so the two cannot write the cache two ways.
 */
static void kv_put_row(struct llama_state *s, const struct llama_model *m,
		       const struct llama_layer *L, uint32_t l, uint32_t hd,
		       uint32_t hdmax, int r, int pos)
{
	const float *kr = s->bk + (size_t)r * m->n_head_kv * hd;
	const float *vr = s->bv + (size_t)r * m->n_head_kv * hd;

	/* the cache is strided by hdmax, written at hd, and
	 * a shared KV layer has nothing of its own to store:
	 * it reads what L->kv_from wrote. Writing here would
	 * put this layer's q-only garbage over the slot the
	 * layer it borrows from just filled. */
	if (L->wk)
		for (uint32_t kh = 0; kh < m->n_head_kv; kh++) {
			size_t off = ((size_t)(l * m->n_head_kv
				      + kh)
				      * s->n_ctx + pos) * hdmax;

			const float *ks = kr + kh * hd;
			const float *vs = vr + kh * hd;

			/* NOT BY MOVING kr. The first draft
			 * rebased kr inside this loop, which
			 * made head kh+1 read one head_dim on
			 * from head kh's slot instead of a
			 * whole context away. A simulation with
			 * that in it would have been measured
			 * and believed. */
			if (kv_bits()) {
				kv_round(s->kcache + off, ks,
					 hd, kv_bits());
				if (kv_v_chan())
					kv_round_chan(s, m, l,
						kh, hd, hdmax,
						pos, vs,
						kv_bits());
				else
					kv_round(s->vcache
						 + off, vs, hd,
						 kv_bits());
				ks = s->kcache + off;
				vs = s->vcache + off;
			} else {
				memcpy(s->kcache + off, ks,
				       hd * sizeof(float));
				memcpy(s->vcache + off, vs,
				       hd * sizeof(float));
			}
			/* the half cache, from the same
			 * numbers the float one now holds */
			if (s->kc16) {
				kv16_put(s->kc16 + off, ks, hd);
				kv16_put(s->vc16 + off, vs, hd);
			}
			/* the fp16 mirror is written HERE and
			 * not from the float cache: the same
			 * source, the same instant, so the two
			 * cannot drift by a rope or a norm */
			/* NOT FROM A VERIFY PASS: nothing in
			 * it reads the mirror, its rejected
			 * rows are rolled back, and the first
			 * one past the prompt's rung repacked
			 * every surface -- 690 ms at 1448
			 * tokens, Qwen3-1.7B on the CM5.
			 * attn_npu_catchup fills these
			 * positions from the float cache when
			 * a batched layer next needs them. */
			if (!s->in_verify)
				attn_npu_append(s, l, kh, hd,
						pos, ks, vs);
		}
}

/*
 * CHARSIU_KV_PUT_POOL=1 (default, exact; TaishanPi 4M, Qwen3-0.6B,
 * 127 tokens in a new process 199-200 -> 183-184 ms, Llama-3.2-1B 262 -> 260): rows
 * [r0, r0 + nr) into the cache with the kv heads on the pool. kv_put_row ran
 * on the calling thread alone, inside what the stage table calls attention.
 * For Qwen3-0.6B at 128 rows it writes 44 MB (fp32 and fp16, k and v), and in
 * a new process those are calloc's untouched pages, so the same thread takes
 * every page fault too.
 *
 * A head's rows are its own run of the cache, so a thread takes whole heads
 * and no two write the same positions. The values are kv_put_row's: the same
 * memcpy and the same kv16_put. Returns 0, having written nothing, when the
 * serial loop has to do it: KV_BITS (its channel rounding keeps state), an
 * NPU mirror to append to, one kv head, or too few rows for the pool.
 */
static int kv_put_pool(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_KV_PUT_POOL", 1);
	return v;
}

struct kv_put_job {
	struct llama_state *s;
	const struct llama_model *m;
	uint32_t l, hd, hdmax;
	int r0, nr, pos0;    /* row r sits at position pos0 + r */
};

static void kv_put_heads(void *vj, uint64_t h0, uint64_t nh)
{
	const struct kv_put_job *j = vj;
	struct llama_state *s = j->s;
	uint32_t nkv = j->m->n_head_kv, hd = j->hd;

	for (uint64_t kh = h0; kh < h0 + nh; kh++)
		for (int r = j->r0; r < j->r0 + j->nr; r++) {
			size_t src = ((size_t)r * nkv + kh) * hd;
			size_t off = (((size_t)j->l * nkv + kh) * s->n_ctx
				      + (size_t)(j->pos0 + r)) * j->hdmax;

			memcpy(s->kcache + off, s->bk + src, hd * sizeof(float));
			memcpy(s->vcache + off, s->bv + src, hd * sizeof(float));
			if (s->kc16) {
				kv16_put(s->kc16 + off, s->bk + src, hd);
				kv16_put(s->vc16 + off, s->bv + src, hd);
			}
		}
}

static int kv_put_rows(struct llama_state *s, const struct llama_model *m,
		       const struct llama_layer *L, uint32_t l, uint32_t hd,
		       uint32_t hdmax, int r0, int nr, int pos0)
{
	struct kv_put_job j = { s, m, l, hd, hdmax, r0, nr, pos0 };

	if (!kv_put_pool() || !L->wk || kv_bits() || m->n_head_kv < 2
	    || !row_pool_for(nr) || (!s->in_verify && attn_npu_get(s)))
		return 0;
	charsiu_parallel_for(kv_put_heads, &j, m->n_head_kv);
	return 1;
}

/*
 * THE PROMPT PIPELINE (CHARSIU_PREFILL_PIPE=1, the RK3588 backend only).
 *
 * The batched layer loop runs every stage of a chunk in sequence, so the CPU
 * sleeps in the NPU's wait and the NPU idles through the CPU's attention: on a
 * TaishanPi 4M, Qwen3-0.6B, a 164-token prompt is about a quarter attention
 * on the CPU and two thirds projections, and of the projections about 80 ms
 * of 296 is the device itself (r449 pp-1: 153 ms on the device for the
 * prompt, one decode token and two heads), the rest the host's quantise, pack,
 * sums and dequant.
 *
 * A chunk of two NPU jobs' rows is split in two halves, A = rows [0, h) and
 * B = rows [h, n), and their stages are interleaved: the device runs one
 * half's projection while the CPU runs the other half's attention or
 * elementwise stage. Per layer each half is four device rounds (q k v; o;
 * gate up; down) and four CPU stages after them (rope, cache and attention;
 * residual and ffn norm; silu * up; residual and the next layer's attention
 * norm). The rounds alternate A, B, A, B on the device, B LAG rounds behind,
 * and the CPU stage that follows one half's round runs while the other half's
 * next round is on the device (npu3588_group_begin, the stage, then
 * npu3588_group_end). LAG 1 puts B's attention against A's gate+up and A's
 * against B's down, the two largest rounds; LAG 2 swaps the pairs.
 *
 * ON BY DEFAULT on the RK3588 (only s->r88 asks). r463 and r465, TaishanPi
 * 4M, no taskset, LAG 1, text identical in every arm and charsiu_ppl fnv64
 * 03c746f55ef4530c either way: 164-token prompts 292 -> 262 ms (Qwen3-0.6B),
 * 412 -> 354 (Llama-3.2-1B), 595 -> 515 (Qwen3-1.7B); 325 tokens -6..-8%;
 * a 120-token prompt (one job) and decode unchanged. LAG 2 and 0 were slower
 * than 1. CHARSIU_PREFILL_PIPE=0 is the control.
 *
 * NOTHING HERE CHANGES A NUMBER. Each round is the round the unsplit loop
 * makes for those rows (one job: the halves are no wider than a job), every
 * row is quantised alone, and the int32 sums are exact; the CPU stages are the
 * same per row functions over the same rows. The order is legal because B's
 * attention at layer l reads A's cache at layer l, written in A's attention
 * stage, which runs before B's at every LAG; and A never reads B (causal).
 * The two halves are the two chunks the caller would have run one after the
 * other, at the same widths, so the pass count over the weights is the same.
 */
static int prefill_pipe(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_PREFILL_PIPE", 1);   /* r463, r465 */
	return v;
}

static int prefill_pipe_lag(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_PREFILL_PIPE_LAG");

		v = e && *e ? atoi(e) : 1;
		if (v < 0)
			v = 0;
		if (v > 3)
			v = 3;
	}
	return v;
}

/*
 * CHARSIU_PREFILL_PIPE_ONE=n (default 0, off): a chunk of ONE job's rows, at
 * least n of them, is split in two even halves too. Each half is then a job of
 * its own, so the chunk makes two passes over the weights where it made one;
 * what it buys is the CPU's attention and elementwise stages of one half
 * behind the device's round of the other. Whether that nets a gain at 100 to
 * 128 rows is the board's question (a 120-token prompt was one job in r463,
 * and the pipeline did not touch it). The numbers are the same either way:
 * the halves are what pipe_split gives a two-job chunk, every row quantised
 * alone and its int32 sums exact at any row count.
 *
 * ON BY DEFAULT AT 96 ROWS (r476, TaishanPi 4M, with CHARSIU_NPU3588_SIZED,
 * text and charsiu_ppl fnv64 identical in every arm): Qwen3-0.6B 119 tokens
 * 208-212 -> 186-194 ms, 127 tokens 215-219 -> 201-204, Llama-3.2-1B 128
 * tokens 306-317 -> 277-286, Qwen3-1.7B 127 tokens 433-442 -> 397-402; a
 * 164-token prompt (two jobs already) 260-263 -> 256-259.
 */
static int prefill_pipe_one(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_PREFILL_PIPE_ONE");

		/* r476: 96 by default; 0 turns it off */
		v = e && *e ? atoi(e) : 96;
		if (v < 0)
			v = 0;
	}
	return v;
}

/*
 * CHARSIU_PREFILL_PIPE_SPLIT=p (default 0, the even split): where a chunk the
 * pipeline splits on its own is cut, as the percent of its rows that go to the
 * first half, rounded to a multiple of 4 rows. Causal attention makes the
 * second half's attention the larger one (rows 64..126 read about three times
 * the positions rows 0..63 do), and LAG 1 puts that stage against the first
 * half's gate+up round, where it is the one left exposed. Moving the cut
 * later shrinks it and grows the first half's, which runs against the
 * second's down round. tools/kit-p128/split_model.py is the desk model of the
 * trade; the board decides (r482: attention 50 ms of a 209 ms unsplit chunk).
 *
 * NOTHING HERE CHANGES A NUMBER, for pipe_split's reason: every row is
 * quantised alone and its int32 sums are exact at any row count, and the CPU
 * stages are per row. A caller's own split (llama_prefill_pipe_at) wins.
 */
static int prefill_pipe_split_pct(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_PREFILL_PIPE_SPLIT");

		v = e && *e ? atoi(e) : 0;
		if (v < 0 || v >= 100)
			v = 0;
	}
	return v;
}

int llama_prefill_pipe_on(const struct llama_state *s)
{
	return s && s->r88 && prefill_pipe();
}

void llama_prefill_pipe_at(struct llama_state *s, int h)
{
	if (s)
		s->pipe_h = h;
}

/*
 * Where this chunk splits, or 0 to run it the ordinary way. The caller's split
 * (llama_prefill_pipe_at) when it gave one, else an even one when the chunk is
 * wider than one job and no wider than two (or, under CHARSIU_PREFILL_PIPE_ONE,
 * one job's rows and at least that many); either way both halves must fit in
 * one job, or a half's round would be two.
 */
static int pipe_split(struct llama_state *s, const struct llama_model *m, int n)
{
	static int said;
	int h = s->pipe_h, mj;

	s->pipe_h = 0;
	if (!prefill_pipe() || !s->r88 || s->in_verify || dbg_layers() ||
	    attn_block_rows() <= 0 || m->n_embd_pl)
		return 0;
	if (stage_on > 0) {
		/* its stages overlap, so a stage table of it would be fiction */
		if (!said++)
			fprintf(stderr, "charsiu: the prompt pipeline is off under "
				"CHARSIU_STAGES (its stages overlap)\n");
		return 0;
	}
	for (uint32_t l = 0; l < m->n_layer; l++)
		if (!m->layers[l].wk || m->layers[l].pl_inp_gate)
			return 0;
	mj = (int)npu3588_rows_a_job(s->r88);
	if (h <= 0) {
		if (n > 2 * mj)
			return 0;
		if (n <= mj && (!prefill_pipe_one() || n < prefill_pipe_one() || n < 8))
			return 0;
		h = ((n / 2) + 3) & ~3;
		if (prefill_pipe_split_pct()) {
			static int told;

			h = ((n * prefill_pipe_split_pct() + 50) / 100 + 2) & ~3;
			/* a two-job chunk: both halves must still fit a job */
			if (h > mj)
				h = mj & ~3;
			if (n - h > mj)
				h = (n - mj + 3) & ~3;
			if (!told++)
				fprintf(stderr, "charsiu: the prompt pipeline "
					"cuts %d rows at %d "
					"(CHARSIU_PREFILL_PIPE_SPLIT=%d)\n", n,
					h, prefill_pipe_split_pct());
		}
	}
	if (h < 2 || n - h < 2 || h > mj || n - h > mj)
		return 0;
	return h;
}

struct pipe_ctx {
	struct llama_state *s;
	const struct llama_model *m;
	int n, pos0;
	int r0[2], nr[2];
	uint32_t hdmax, gqa;
	float scale;
	const float *freqf;
	/* the round in flight: whose, and which members it took */
	int on, c, op;
	uint32_t l, k;
	unsigned nw, taken;
	const struct gguf_tensor *ws[3];
	float *ys[3];
	const float *X;
	int joined[2];       /* half c's gate and up already joined (npu3588_join_next) */
};

/* round op (0 q k v, 1 o, 2 gate up, 3 down) of layer l for half c */
static void pipe_round(struct pipe_ctx *p, int c, uint32_t l, int op)
{
	struct llama_state *s = p->s;
	const struct llama_model *m = p->m;
	const struct llama_layer *L = &m->layers[l];
	uint32_t hd = L->head_dim ? L->head_dim : p->hdmax;
	uint32_t nff = L->n_ff ? L->n_ff : m->n_ff;
	size_t r0 = (size_t)p->r0[c];
	unsigned nw = 0;

	p->c = c;
	p->l = l;
	p->op = op;
	switch (op) {
	case 0:
		p->X = s->bxb + r0 * m->n_embd;
		p->k = m->n_embd;
		p->ws[nw] = L->wq; p->ys[nw++] = s->bq + r0 * m->n_head * hd;
		p->ws[nw] = L->wk; p->ys[nw++] = s->bk + r0 * m->n_head_kv * hd;
		if (L->wv) {
			p->ws[nw] = L->wv;
			p->ys[nw++] = s->bv + r0 * m->n_head_kv * hd;
		}
		break;
	case 1:
		p->X = s->bao + r0 * m->n_head * hd;
		p->k = m->n_head * hd;
		p->ws[nw] = L->wo; p->ys[nw++] = s->bxo + r0 * m->n_embd;
		break;
	case 2:
		p->X = s->bxb + r0 * m->n_embd;
		p->k = m->n_embd;
		p->ws[nw] = L->gate; p->ys[nw++] = s->bhb + r0 * nff;
		p->ws[nw] = L->up; p->ys[nw++] = s->bhb2 + r0 * nff;
		break;
	default:
		p->X = s->bhb + r0 * nff;
		p->k = nff;
		p->ws[nw] = L->down; p->ys[nw++] = s->bxo + r0 * m->n_embd;
	}
	p->nw = nw;
}

/*
 * Submit the round; whatever the backend does not take is computed here and
 * now (on the CPU when a round is in flight, since every other entry of the
 * backend refuses then -- the same bits either way).
 */
static void pipe_begin(struct pipe_ctx *p, int c, uint32_t l, int op)
{
	struct llama_state *s = p->s;
	const struct npu_tensor *gt[3];
	float *gy[3];
	unsigned gi[3], ng = 0, got = 0;

	pipe_round(p, c, l, op);
	p->taken = 0;
	if (npu_mode() && s->act.q1)
		for (unsigned i = 0; i < p->nw; i++) {
			const struct gguf_tensor *w = p->ws[i];
			const struct npu_tensor *t;

			if (w->type == GGML_F32 || w->type == GGML_F16)
				continue;
			t = npu_get(s, w);
			if (!t || t->k != w->ne[0] || t->n != w->ne[1] ||
			    t->k != p->k)
				continue;
			gt[ng] = t;
			gy[ng] = p->ys[i];
			gi[ng++] = i;
		}
	p->joined[c] = 0;
	if (ng == 2 && op == 2 && gi[0] == 0 && gi[1] == 1 && r88_join_on(s, p->m))
		npu3588_join_next(s->r88, silu_mul);
	if (ng)
		got = npu3588_group_begin(s->r88, gt, ng, p->X,
					  (unsigned)p->nr[c], gy);
	if (!got)
		npu3588_join_next(s->r88, NULL);
	for (unsigned j = 0; j < ng; j++)
		if (got & (1u << j))
			p->taken |= 1u << gi[j];
	p->on = got != 0;
	for (unsigned i = 0; i < p->nw; i++)
		if (!(p->taken & (1u << i)))
			matmul_rows(s, p->ws[i], p->X, p->nr[c], p->ys[i], p->k,
				    (uint32_t)p->ws[i]->ne[1]);
}

static void pipe_end(struct pipe_ctx *p)
{
	struct llama_state *s = p->s;
	const struct llama_model *m = p->m;
	const struct llama_layer *L = &m->layers[p->l];

	if (p->on) {
		p->on = 0;
		/* a failed round turned the backend off: every member again,
		 * now on the CPU */
		if (npu3588_group_end(s->r88)) {
			for (unsigned i = 0; i < p->nw; i++)
				if (p->taken & (1u << i))
					matmul_rows(s, p->ws[i], p->X,
						    p->nr[p->c], p->ys[i], p->k,
						    (uint32_t)p->ws[i]->ne[1]);
			npu3588_join_took(s->r88);
		} else if (npu3588_join_took(s->r88) && p->taken == 3u) {
			p->joined[p->c] = 1;
		}
	}
	if (p->op == 0 && !L->wv) {
		uint32_t hd = L->head_dim ? L->head_dim : p->hdmax;
		size_t w = (size_t)m->n_head_kv * hd;

		memcpy(s->bv + (size_t)p->r0[p->c] * w,
		       s->bk + (size_t)p->r0[p->c] * w,
		       (size_t)p->nr[p->c] * w * sizeof(float));
	}
}

struct pipe_rows_job {
	void (*fn)(void *, uint64_t, uint64_t);
	void *ctx;
	uint64_t r0;
};

static void pipe_rows_off(void *v, uint64_t i0, uint64_t n)
{
	struct pipe_rows_job *j = v;

	j->fn(j->ctx, j->r0 + i0, n);
}

/* rows [r0, r0 + nr) of a per row stage, pooled as the layer loop pools it */
static void pipe_rows(void (*fn)(void *, uint64_t, uint64_t), void *ctx,
		      int r0, int nr, int pool)
{
	struct pipe_rows_job j = { fn, ctx, (uint64_t)r0 };

	if (pool && row_pool_for(nr))
		charsiu_parallel_for(pipe_rows_off, &j, (uint64_t)nr);
	else
		fn(ctx, (uint64_t)r0, (uint64_t)nr);
}

/* the CPU stage after round op of layer l, over half c's rows */
static int pipe_stage(struct pipe_ctx *p, int c, uint32_t l, int op)
{
	struct llama_state *s = p->s;
	const struct llama_model *m = p->m;
	const struct llama_layer *L = &m->layers[l];
	uint32_t hd = L->head_dim ? L->head_dim : p->hdmax;
	uint32_t nff = L->n_ff ? L->n_ff : m->n_ff;
	int r0 = p->r0[c], nr = p->nr[c];
	struct norm_rows_job nj = { s, m, L };

	switch (op) {
	case 0: {
		const float *qg = NULL, *kg = NULL;
		struct rope_rows_job rj;
		struct attn_block_job bj = {
			s, L->kv_from >= 0 ? (uint32_t)L->kv_from : l,
			p->pos0 + r0, nr, L->swa, (int)m->n_swa,
			hd, p->hdmax, m->n_head_kv * p->hdmax, p->gqa,
			m->n_head_kv, m->n_head, p->scale,
			s->bq + (size_t)r0 * m->n_head * hd,
			s->bao + (size_t)r0 * m->n_head * hd, 0, 0, 0, 0
		};

		if (L->q_norm && s->qkgain) {
			gguf_row_f32(L->q_norm, 0, s->qkgain);
			qg = s->qkgain;
			if (L->k_norm && s->qkgain2) {
				gguf_row_f32(L->k_norm, 0, s->qkgain2);
				kg = s->qkgain2;
			}
		}
		rj = (struct rope_rows_job){ s, m, L, hd, p->hdmax, p->pos0,
					     L->swa, p->n, p->freqf, qg, kg };
		pipe_rows(rope_rows, &rj, r0, nr, rope_pool());
		if (!kv_put_rows(s, m, L, l, hd, p->hdmax, r0, nr, p->pos0))
			for (int r = r0; r < r0 + nr; r++)
				kv_put_row(s, m, L, l, hd, p->hdmax, r,
					   p->pos0 + r);
		return attn_block(&bj) ? -1 : 0;
	}
	case 1:
		pipe_rows(res1_rows, &nj, r0, nr, 1);
		return 0;
	case 2: {
		struct silu_rows_job sj = { s, m->ffn_gelu, nff };

		if (p->joined[c]) {
			p->joined[c] = 0;
			return 0;
		}
		pipe_rows(silu_rows, &sj, r0, nr, 1);
		return 0;
	}
	default:
		pipe_rows(res2_rows, &nj, r0, nr, 1);
		if (L->out_scale) {
			float sc = 1.0f;

			gguf_row_f32(L->out_scale, 0, &sc);
			for (int r = r0; r < r0 + nr; r++) {
				float *xr = s->bx + (size_t)r * m->n_embd;

				for (uint32_t i = 0; i < m->n_embd; i++)
					xr[i] *= sc;
			}
		}
		if (l + 1 < m->n_layer) {
			struct norm_rows_job nn = { s, m, &m->layers[l + 1] };

			pipe_rows(norm1_rows, &nn, r0, nr, 1);
		}
		return 0;
	}
}

/*
 * The schedule. Step st puts half c's round i on the device -- c = st % 2,
 * i = st / 2 for A and (st - 1) / 2 - LAG for B, i counting 4 a layer -- and,
 * while it runs, the CPU stage of the round the previous step put there. A
 * step whose round does not exist (B before it starts, A after it is done)
 * only runs that stage. Each half's round i + 1 starts two steps after its
 * round i, so its stage i has run in between.
 */
static int pipe_layers(struct pipe_ctx *p)
{
	const struct llama_model *m = p->m;
	int lag = prefill_pipe_lag(), tot = 4 * (int)m->n_layer;
	int last = 2 * (tot - 1 + lag) + 2, pc = -1, pi = 0, rc = 0;
	struct norm_rows_job nj = { p->s, m, &m->layers[0] };

	pipe_rows(norm1_rows, &nj, 0, p->n, 1);
	for (int st = 0; st <= last; st++) {
		int c = st & 1, i = c ? (st - 1) / 2 - lag : st / 2;
		int dev = i >= 0 && i < tot;

		if (dev)
			pipe_begin(p, c, (uint32_t)(i / 4), i % 4);
		if (pc >= 0 && !rc)
			rc = pipe_stage(p, pc, (uint32_t)(pi / 4), pi % 4);
		if (dev)
			pipe_end(p);
		pc = dev ? c : -1;
		pi = i;
	}
	return rc;
}

/* the KV cache a position writes for the first time (cpukern_room) */
static size_t kv_row_bytes(const struct llama_state *s)
{
	const struct llama_model *m = s->m;

	return (size_t)m->n_layer * m->n_head_kv * m->head_dim * (s->kc16 ? 12 : 8);
}

/*
 * THE LAYERS, AND ONLY THE LAYERS. Everything from the embedding lookup to
 * the last residual add, over n rows at pos0, with the KV cache written for
 * every row. What it leaves behind is s->bx: n rows of the final residual
 * stream, unnormed. Two callers finish it two ways -- llama_prefill_batch runs
 * the output head on the LAST row, which is all a prompt needs, and
 * llama_verify_batch runs it on EVERY row, which is what a speculative pass
 * needs to score its drafts. Neither owns a copy of the layer loop, so the two
 * cannot drift.
 *
 * s->pos is NOT advanced here; the callers do that, because the verify pass
 * advances it by how many drafts were accepted rather than by n.
 */
static int batch_layers(struct llama_state *s, const struct llama_model *m,
			const int32_t *toks, int n, int pos0)
{
	/*
	 * hdmax IS THE CACHE'S STRIDE AND L->head_dim IS THE LAYER'S HEAD,
	 * and they are two different numbers. gemma4's window layers have a 256
	 * long head and its full ones 512 while the KV cache is one allocation
	 * with one stride, so indexing the cache by the live head makes layer 4
	 * read where layer 0 wrote.
	 *
	 * This loop used ONE hd for both, which is right for every architecture
	 * it currently accepts -- per layer heads only come with a sliding
	 * window and that is still refused -- and would be wrong the day the
	 * window is written. It is the same shape as the buffer stride that
	 * just cost a round on qwen3: correct by a coincidence of the models
	 * being run rather than by construction.
	 */
	uint32_t hdmax = m->head_dim ? m->head_dim : m->n_embd / m->n_head;
	uint32_t kvdim = m->n_head_kv * hdmax;
	int joined = 0;      /* this layer's gate and up joined by the backend */
	/*
	 * THE WIDEST LAYER'S FEED FORWARD, NOT LAYER ZERO'S. gemma4 states a
	 * width PER LAYER and E2B uses two of them, so a buffer sized from
	 * layers[0] and then written L->n_ff floats deep is a heap overflow on
	 * the first layer that disagrees with the first.
	 *
	 * m->n_ff is already the largest of them -- llama_load takes the max
	 * over the array for exactly this reason and says so -- so the
	 * allocation asks for that and the loop below uses the layer's own.
	 */
	uint32_t nffmax = m->n_ff;
	uint32_t gqa = m->n_head / m->n_head_kv;
	const float *freqf = NULL;
	float scale = m->attn_scale != 0.0f ? m->attn_scale
					    : 1.0f / sqrtf((float)hdmax);

	if (n < 2 || !batch_ok(m))
		return -1;
	cpukern_settle();
	cpukern_room((size_t)n * kv_row_bytes(s));
	if (s->bx_n < (unsigned)n) {
		free(s->bx); free(s->bxb); free(s->bhb);
		free(s->bhb2); free(s->bxo); free(s->bcs); free(s->bcstab); free(s->bcstab_have); free(s->qkgain); free(s->qkgain2);
		s->bx = malloc((size_t)n * m->n_embd * sizeof(float));
		s->bxb = malloc((size_t)n * m->n_embd * sizeof(float));
		s->bxo = malloc((size_t)n * m->n_embd * sizeof(float));
		s->bhb = malloc((size_t)n * nffmax * sizeof(float));
		s->bhb2 = malloc((size_t)n * nffmax * sizeof(float));
		s->bcs = malloc((size_t)hdmax * sizeof(float));
		/*
		 * THE ROPE TABLE ONLY DEPENDS ON THE POSITION, AND IT WAS
		 * BEING REBUILT ONCE PER ROW PER LAYER.
		 *
		 * rope_table is head_dim/2 iterations of powf, cosf and sinf.
		 * The loop below is `for layer { for row { ... } }`, and the
		 * table's arguments are the position and the rope base -- so a
		 * 110 token prompt on a 28 layer model built 3080 of them where
		 * 110 would do, and every one of the other 2970 recomputed the
		 * same transcendentals to the same bits.
		 *
		 * Two variants, not one: a window layer rotates at its own base
		 * and its own head, so `swatab` picks a second table. Both are
		 * cached, lazily, and `have` is cleared once a chunk.
		 *
		 * n * hdmax * 2 floats is 327 kB at the widest chunk this
		 * runtime emits, against the 448 kB of activation it already
		 * carries a row.
		 */
		s->bcstab = malloc((size_t)n * hdmax * 2 * sizeof(float));
		s->bcstab_have = malloc((size_t)n * 2);
		/* already freed with the rest above: a second free here was a
		 * double free on the second growth, which a conversation reaches
		 * when a later turn is a wider prompt than any before it */
		s->qkgain = malloc((size_t)hdmax * sizeof(float));
		s->qkgain2 = malloc((size_t)hdmax * sizeof(float));
		/*
		 * q IS n_head * head_dim WIDE AND THAT IS NOT n_embd. Qwen3
		 * 0.6B is 16 heads of 128 against an embedding of 1024, so a
		 * buffer sized by n_embd is half of what the projection
		 * writes -- the same trap qwen3's attn_output buffer fell into
		 * when the architecture first landed.
		 */
		free(s->bq); free(s->bk); free(s->bv); free(s->bao);
		s->bq = malloc((size_t)n * m->n_head * hdmax * sizeof(float));
		s->bk = malloc((size_t)n * kvdim * sizeof(float));
		s->bv = malloc((size_t)n * kvdim * sizeof(float));
		/*
		 * AND THE ATTENTION'S OUTPUT IS n_head * head_dim WIDE TOO,
		 * WHICH IS THE SAME TRAP A SECOND TIME. Qwen3 0.6B is 16 heads
		 * of 128 against an embedding of 1024, so attention produces
		 * 2048 floats and hands them to wo, which contracts over 2048.
		 * Keeping them in a buffer whose rows are n_embd apart
		 * truncates every row and overlaps the next -- and the model
		 * still answered, in fluent English, about the wrong thing.
		 *
		 * The first time this was qwen3's own attn_output buffer when
		 * the architecture landed. It is written down in this file and
		 * I did it again in the batched copy of the same loop.
		 */
		s->bao = malloc((size_t)n * m->n_head * hdmax * sizeof(float));
		/*
		 * gemma4's PER LAYER EMBEDDINGS ARE PER ROW. s->pl is one
		 * token's -- looked up by that token's id and projected from
		 * that token's own embedding -- so a chunk needs n of them.
		 * Sharing one would give every row of the prompt the last
		 * row's, which is a model that runs and answers.
		 */
		free(s->bpl); free(s->bplg);
		s->bpl = s->bplg = NULL;
		if (m->n_embd_pl) {
			s->bpl = malloc((size_t)n * m->n_embd_pl * m->n_layer
					* sizeof(float));
			s->bplg = malloc((size_t)n * m->n_embd_pl
					 * sizeof(float));
		}

		if (!s->bx || !s->bxb || !s->bxo || !s->bhb || !s->bhb2 ||
		    !s->bcs || !s->bcstab || !s->bcstab_have ||
		    !s->bq || !s->bk || !s->bv || !s->bao ||
		    (m->n_embd_pl && (!s->bpl || !s->bplg))) {
			s->bx_n = 0;
			return -1;
		}
		s->bx_n = n;
	}
	/* ONCE A CHUNK, not once an allocation: the buffers survive between
	 * chunks and the positions do not. A stale `have` would hand layer 0 of
	 * the next chunk the previous chunk's rotation, which is a wrong answer
	 * that no allocation path would ever reach. */
	memset(s->bcstab_have, 0, (size_t)n * 2);

	/*
	 * THE ROPE FREQUENCY FACTORS, WHICH THIS LOOP HAS NEVER READ. The
	 * token loop pulls m->rope_freqs into a buffer and hands it to
	 * rope_table; the batched copy passed NULL from the day it was written.
	 * Every model that carries that tensor -- Phi-3.5-mini's longrope is
	 * the one that showed it -- has been prefilled with a rotation that is
	 * not the one its decode uses.
	 *
	 * It went unnoticed because none of the models the batched path was
	 * checked against has the tensor: llama 3.2, qwen2, qwen3, SmolVLM. The
	 * control was right and the models were not varied enough.
	 */
	if (m->rope_freqs) {
		if (!s->bfreq)
			s->bfreq = calloc(hdmax, sizeof(float));
		if (s->bfreq) {
			gguf_row_f32(m->rope_freqs, 0, s->bfreq);
			freqf = s->bfreq;
		}
	}

	for (int r = 0; r < n; r++) {
		float *xr = s->bx + (size_t)r * m->n_embd;

		gguf_row_f32(m->tok_embd, (uint64_t)toks[r], xr);
		if (m->embd_scale != 1.0f)
			for (uint32_t i = 0; i < m->n_embd; i++)
				xr[i] *= m->embd_scale;
	}

	/*
	 * gemma4's PER LAYER EMBEDDINGS, built once for the whole chunk:
	 *
	 *   pl[r][l][j] = ( proj[r][l][j] + tok[r][l][j] * sqrt(n_embd_pl) )
	 *                 / sqrt(2)
	 *
	 * where proj is per_layer_model_proj applied to the SCALED embedding
	 * and divided by sqrt(n_embd), then RMS normalised a layer at a time
	 * against per_layer_proj_norm, and tok is a row of a second embedding
	 * table looked up by the same token. Every line of it is the token
	 * loop's, in the token loop's order, with one index added.
	 *
	 * THE NORM IS PER LAYER SLICE, not over the whole vector: the gain
	 * is n_embd_pl long and llama.cpp reshapes to [n_embd_pl][n_layer]
	 * before normalising. Over the concatenation every layer would be
	 * divided by every other layer's magnitude.
	 *
	 * THE PROJECTION IS THE ONLY PART THAT BATCHES. The rest reads one
	 * row's table entry and normalises one row's slices, which is n times
	 * the same scalar code and not a matmul.
	 */
	if (m->n_embd_pl) {
		uint32_t np = m->n_embd_pl, nl = m->n_layer, l, j;
		float ts = sqrtf((float)np);
		float ps = 1.0f / sqrtf((float)m->n_embd);
		float half = 1.0f / sqrtf(2.0f);

		/*
		 * READ ONCE. The token loop reads this gain inside its layer
		 * loop, which is the same vector every time; here that would be
		 * n_layer reads a row. Same values, so it cannot move a token.
		 */
		gguf_row_f32(m->pl_proj_norm, 0, s->plc);
		matmul_rows(s, m->pl_model_proj, s->bx, n, s->bpl, m->n_embd,
			    np * nl);
		for (int r = 0; r < n; r++) {
			gguf_row_f32(m->pl_tok_embd, (uint64_t)toks[r], s->plb);
			for (l = 0; l < nl; l++) {
				float *row = s->bpl
					   + ((size_t)r * nl + l) * np;
				float ss = 0.0f, sc;

				for (j = 0; j < np; j++) {
					row[j] *= ps;
					ss += row[j] * row[j];
				}
				sc = 1.0f / sqrtf(ss / (float)np + m->rms_eps);
				for (j = 0; j < np; j++)
					row[j] = (row[j] * sc * s->plc[j]
						  + s->plb[(size_t)l * np + j]
						    * ts) * half;
			}
		}
	}

	/*
	 * The stage clock for the batched path: the same fourteen names as
	 * the token loop, accumulated per row of the chunk. CHARSIU_STAGES
	 * turns it on; a prompt-only run reaches here before any token, so
	 * it is read here too rather than only in llama_forward.
	 */
	if (stage_on < 0)
		stage_on = charsiu_env_flag("CHARSIU_STAGES", 0);
	/*
	 * STAGING IS NOT A STAGE. The first chunk's projections upload every
	 * tensor to the hardware on first use, inside npu_id_for, and the first
	 * cut of this clock charged that to whichever projection touched the
	 * tensor: on the board Qwen3's four matmul rows summed to 12.5 ms a row
	 * against 6.25 inside the NPU entry, the table summed to 18.8 s on a
	 * 13.5 s prompt, and a "6.4 ms a row with no name" got a memory entry
	 * of its own. The runner's prompt time subtracts the staging clock;
	 * this does the same, per mark, so the rows sum to the prompt.
	 */
	double bt0 = stage_on > 0 ? now_ms() : 0.0, bt1;
	double bs0 = stage_on > 0 ? llama_stage_ms() : 0.0, bs1;
#define BSTAGE(i) do { if (stage_on > 0) { bt1 = now_ms(); bs1 = llama_stage_ms(); \
			bstage_ms[i] += (bt1 - bt0) - (bs1 - bs0);            \
			bstage_staged_ms += bs1 - bs0; bt0 = bt1; bs0 = bs1; } } while (0)
	if (stage_on > 0) {
		bstage_rows += (unsigned)n;
		bstage_chunks++;
	}

	{
		int h = pipe_split(s, m, n);

		/*
		 * A chunk the long-prompt attention takes runs unsplit: its
		 * attention is an NPU round of its own and cannot run while a
		 * half's projections are in flight (pend_busy refuses it).
		 */
		if (h && npu3588_lattn_wants(s->r88, (unsigned)(pos0 + n)))
			h = 0;
		if (h) {
			struct pipe_ctx pc = {
				s, m, n, pos0, { 0, h }, { h, n - h },
				hdmax, gqa, scale, freqf, 0, 0, 0, 0, 0, 0, 0,
				{ NULL }, { NULL }, NULL, { 0, 0 }
			};

			if (pipe_layers(&pc))
				return -1;
			npu3588_count_tokens(s->r88, (unsigned long)n);
			return 0;
		}
	}

	for (uint32_t l = 0; l < m->n_layer; l++) {
		const struct llama_layer *L = &m->layers[l];
		uint32_t hd = L->head_dim ? L->head_dim : hdmax;
		/* THIS LAYER'S WIDTH; m->n_ff is only the fallback */
		uint32_t nff = L->n_ff ? L->n_ff : m->n_ff;
		int swa = L->swa;

		if (l == 0)
			BSTAGE(ST_EMBD);

		/*
		 * THE PROJECTIONS BATCH, THE ATTENTION DOES NOT. Only
		 * gate, up and down were batched here, which is three of the
		 * seven matmuls a layer does -- and the board showed what that
		 * left on the table: Qwen3 0.6B prefilled at 50 ms a token
		 * against a decode of 65, a 23% saving on work that is four
		 * fifths batchable.
		 *
		 * q, k, v and o are ordinary weight matmuls over n rows and
		 * batch exactly like the feed forward. What CANNOT batch is
		 * what sits between them: rope needs the position, the cache
		 * has to be written in order, and a row's attention reads the
		 * cache rows before it. So the loop below is the same as it
		 * was with the projections lifted out of it.
		 */
		{
			struct norm_rows_job nj = { s, m, L };

			if (row_pool_for(n))
				charsiu_parallel_for(norm1_rows, &nj,
						     (uint64_t)n);
			else
				norm1_rows(&nj, 0, (uint64_t)n);
		}
		BSTAGE(ST_NORM1);
		/*
		 * TENSOR MAJOR OR ROW MAJOR, AND THE BOARD SAYS TENSOR.
		 *
		 * Three calls to matmul_rows do all n rows of q, then all n of
		 * k, then all n of v -- the same weight, n submits in a row.
		 * matvec_pair instead does q, k and v for ONE row in one
		 * submit, which is fewer fences and a different weight every
		 * time. Round 321 measured the fence at 94% of the hardware
		 * path, so grouping should win, and on the board it LOST:
		 *
		 *   tensor major   38608 submits   TTFT 5239 ms
		 *   grouped        35528 submits   TTFT 6302 ms
		 *
		 * Eight percent fewer submits and twenty percent slower. The
		 * only reading that fits is that consecutive submits of the
		 * SAME weight do not pay for it twice, and grouping threw that
		 * away to save a fence.
		 *
		 * It is a reading of two runs on a warming board, so it is a
		 * switch rather than a deletion: CHARSIU_PREFILL_GROUPED=1
		 * restores the grouping and the two can be compared in one
		 * session.
		 *
		 * AND THIS IS WHAT THE VENDOR DOES TOO. Their own w4a16
		 * RK3576 model -- the model in the row this is measured
		 * against -- has 9296 four bit weight matmuls and NOT ONE of
		 * them is above M = 1. Every batched op in it is fp16 and is
		 * the attention. Batching an int4 weight matmul is not the
		 * mechanism behind their 469 ms.
		 */
		/*
		 * ASKED, NOT TRIED. A first version wrote this as
		 * `!grouped() || matmul_rows(wq)`, and the short circuit meant
		 * that in the tensor major case matmul_rows was never called
		 * for wq at all -- q was simply not computed, and all three
		 * models came back DIFFERENT. The control caught it in one run.
		 */
		/*
		 * A SHARED KV LAYER PROJECTS ONLY Q, and there is nothing to
		 * group. gemma4's last layers carry no attn_k and attend
		 * against an earlier layer's cache, so handing matmul_rows
		 * L->wk here would dereference NULL -- the same three cases the
		 * token loop spells out, in the same order, because the two
		 * loops disagreeing about which projections a layer has is the
		 * kind of difference that still produces fluent text.
		 */
		if (!L->wk) {
			matmul_rows(s, L->wq, s->bxb, n, s->bq, m->n_embd,
				    m->n_head * hd);
		} else if (!prefill_grouped() || will_batch(s, L->wq)) {
			/* CHARSIU_NPU_BATCH_GROUP (on by default): q, k
			 * and v -- or q and k where the layer has no attn_v --
			 * in one NPU call. 0 means it did nothing usable and
			 * the three calls below run exactly as without it.
			 * The gate is the group's RETURN, not a flag that skips
			 * a call: see "ASKED, NOT TRIED" above. */
			const struct gguf_tensor *gw[3] = { L->wq, L->wk, L->wv };
			float *gy[3] = { s->bq, s->bk, s->bv };

			if (!matmul_rows_group(s, gw, gy, L->wv ? 3u : 2u,
					       s->bxb, n)) {
			/* nothing writes bxb between these three: the
			 * declaration below is only true because of that --
			 * and it is also what makes the deferral legal. q's
			 * answer is gathered while k's job runs and k's while
			 * v's does; the flush covers a refusal that would
			 * otherwise leave the last one unwritten. */
			matmul_rows_split(s, L->wq, s->bxb, n, s->bq,
					  m->n_embd, m->n_head * hd, 0, 0, 'q');
			matmul_rows_split(s, L->wk, s->bxb, n, s->bk,
					  m->n_embd, m->n_head_kv * hd, 'k', 1,
					  'q');
			if (L->wv)
				matmul_rows_split(s, L->wv, s->bxb, n, s->bv,
						  m->n_embd,
						  m->n_head_kv * hd, 'v', 1,
						  'q');
			}
			charsiu_npu_flush(s->pool.dev);
		} else {
			for (int r = 0; r < n; r++)
				matvec_pair(s, s->bxb + (size_t)r * m->n_embd,
					    L->wq, s->bq + (size_t)r *
						   m->n_head * hd,
					    L->wk, s->bk + (size_t)r *
						   m->n_head_kv * hd,
					    L->wv, s->bv + (size_t)r *
						   m->n_head_kv * hd);
		}
		/*
		 * WHERE attn_v IS ABSENT AND attn_k IS NOT, V IS K. That is
		 * llama.cpp's `Vcur = Kcur` and not a projection this file
		 * failed to find, so it is a copy of the rows just computed and
		 * not a third matmul. gemma4 declares attn_v optional in EVERY
		 * layer, so this is not only the shared ones.
		 */
		if (L->wk && !L->wv)
			memcpy(s->bv, s->bk,
			       (size_t)n * m->n_head_kv * hd * sizeof(float));

		/*
		 * ONE POOLED PASS, THEN A SERIAL ONE. The stage markers move
		 * out of the row loop with the work: BSTAGE accumulates a
		 * difference of timestamps, so calling it once a layer rather
		 * than once a row changes the granularity, not the totals.
		 */
		BSTAGE(ST_QKV);   /* the three projections, before any row */
		{
			/* ONCE A LAYER AND OFF THE POOL: gguf_row_f32 is what
			 * qk_norm's static was caching, and it is exactly the
			 * thing two rows must not do at once. */
			const float *qg = NULL, *kg = NULL;
			struct rope_rows_job rj;

			if (L->q_norm && s->qkgain) {
				gguf_row_f32(L->q_norm, 0, s->qkgain);
				qg = s->qkgain;
				if (L->k_norm && s->qkgain2) {
					gguf_row_f32(L->k_norm, 0, s->qkgain2);
					kg = s->qkgain2;
				}
			}
			rj = (struct rope_rows_job){ s, m, L, hd, hdmax, pos0,
						     swa, n, freqf, qg, kg };
			/* ITS OWN KNOB, NOT row_pool(). CHARSIU_ROW_POOL=0
			 * turns off every row stage at once -- silu, the
			 * residuals, the norms -- so an arm using it measures
			 * all of them and calls the answer the rope's. This
			 * one moves only the rope. */
			if (rope_pool() && row_pool_for(n))
				charsiu_parallel_for(rope_rows, &rj,
						     (uint64_t)n);
			else
				rope_rows(&rj, 0, (uint64_t)n);
		}
		BSTAGE(ST_ROPE);
		/* every row's cache first when the attention runs after the row
		 * loop; the row at a time arm writes each row before its own */
		if (attn_block_rows() > 0) {
			double tk = stage_on > 0 ? now_ms() : 0.0;

			if (!kv_put_rows(s, m, L, l, hd, hdmax, 0, n, pos0))
				for (int r = 0; r < n; r++)
					kv_put_row(s, m, L, l, hd, hdmax, r,
						   pos0 + r);
			if (stage_on > 0)
				kv_put_ms += now_ms() - tk;
		}
		for (int r = 0; r < n; r++) {
			int pos = pos0 + r;
			/* the row's three vectors, where the pooled pass left
			 * them; see rope_rows */
			float *qr = s->bq + (size_t)r * m->n_head * hd;
			float *kr = s->bk + (size_t)r * m->n_head_kv * hd;
			float *vr = s->bv + (size_t)r * m->n_head_kv * hd;

			(void)qr; (void)kr; (void)vr;
			if (attn_block_rows() <= 0)
				kv_put_row(s, m, L, l, hd, hdmax, r, pos);
			if (attn_block_rows() > 0) {
				/*
				 * The roped q goes back to its row; the
				 * attention runs after this loop, R rows a pass
				 * over the cache (attn_block). The cache rows
				 * this row will read are all written by then.
				 */
				/* NOTHING TO COPY BACK: the rope wrote the
				 * row where it already lives. */
			} else {
				/*
				 * t0 IS THE OLDEST POSITION THIS LAYER MAY
				 * READ, and the batched loop passed 0 for every
				 * layer -- which is a full attention wearing a
				 * window layer's weights. The token loop's own
				 * comment says this one cost four board rounds
				 * when it was first got wrong.
				 *
				 * A window layer sees the last n_swa positions
				 * INCLUDING this one, so the bound is
				 * pos + 1 - n_swa.
				 */
				int tlo = swa && pos + 1 > (int)m->n_swa
					? pos + 1 - (int)m->n_swa : 0;
				/*
				 * WHOSE CACHE, and it is not always this
				 * layer's. gemma4's shared layers name an
				 * earlier one in L->kv_from; -1 is "its own",
				 * which is every layer of everything else.
				 * The head is still THIS layer's, and that is
				 * sound because kv_from is chosen among layers
				 * of the same window kind, which is the only
				 * thing head_dim depends on.
				 */
				struct attn_job aj = { s,
						       L->kv_from >= 0
						       ? (uint32_t)L->kv_from
						       : l,
						       pos, tlo, hd,
						       hdmax,
						       m->n_head_kv * hdmax,
						       gqa, m->n_head_kv,
						       qr, scale };

				attn_heads(&aj, 0, m->n_head);
				/* the attention's own output, kept for one
				 * batched o projection over every row */
				memcpy(s->bao + (size_t)r * m->n_head * hd, s->xb,
				       (size_t)m->n_head * hd * sizeof(float));
				BSTAGE(ST_ATTN);
			}
		}
		if (attn_block_rows() > 0) {
			struct attn_block_job bj = {
				s, L->kv_from >= 0 ? (uint32_t)L->kv_from : l,
				pos0, n, swa, (int)m->n_swa,
				hd, hdmax, m->n_head_kv * hdmax, gqa,
				m->n_head_kv, m->n_head, scale,
				s->bq, s->bao, 0, 0, 0, 0
			};

			if (attn_block(&bj))
				return -1;
			BSTAGE(ST_ATTN);
		}

		matmul_rows(s, L->wo, s->bao, n, s->bxo, m->n_head * hd,
			    m->n_embd);
		BSTAGE(ST_WO);
		/* the post norm is on the branch, BEFORE the residual add:
		 * after it would normalise the residual stream too */
		{
			struct norm_rows_job nj = { s, m, L };

			if (row_pool_for(n))
				charsiu_parallel_for(res1_rows, &nj,
						     (uint64_t)n);
			else
				res1_rows(&nj, 0, (uint64_t)n);
		}
		BSTAGE(ST_RES1);   /* the residual add and the ffn rmsnorm */

		joined = 0;
		/* gate and up read one norm as well: the same choice */
		if (!prefill_grouped() || will_batch(s, L->gate)) {
			/* gate's answer is gathered while UP's job runs:
			 * they multiply the same norm and neither reads the
			 * other, which is the only condition the deferral has.
			 * The flush below covers the case where up is refused
			 * and never reaches the hardware to do it. */
			/* and the same group switch for gate and up */
			const struct gguf_tensor *gw[2] = { L->gate, L->up };
			float *gy[2] = { s->bhb, s->bhb2 };

			if (r88_join_on(s, m))
				npu3588_join_next(s->r88, silu_mul);
			if (!matmul_rows_group(s, gw, gy, 2, s->bxb, n)) {
				npu3588_join_next(s->r88, NULL);
			matmul_rows_split(s, L->gate, s->bxb, n, s->bhb,
					  m->n_embd, nff, 0, 0, 'f');
			matmul_rows_split(s, L->up, s->bxb, n, s->bhb2,
					  m->n_embd, nff, 'u', 1, 'f');
			}
			charsiu_npu_flush(s->pool.dev);
			if (s->r88) {
				joined = npu3588_join_took(s->r88);
				npu3588_join_next(s->r88, NULL);
			}
		} else {
			for (int r = 0; r < n; r++)
				matvec_pair(s, s->bxb + (size_t)r * m->n_embd,
					    L->gate, s->bhb + (size_t)r * nff,
					    L->up, s->bhb2 + (size_t)r * nff,
					    NULL, NULL);
		}
		BSTAGE(ST_GATEUP);
		if (!joined) {
			struct silu_rows_job sj = { s, m->ffn_gelu, nff };

			if (row_pool_for(n))
				charsiu_parallel_for(silu_rows, &sj,
						     (uint64_t)n);
			else
				silu_rows(&sj, 0, (uint64_t)n);
		}
		BSTAGE(ST_SILU);
		if (rowsplit_min()) {
			matmul_rows_split(s, L->down, s->bhb, n, s->bxo, nff,
					  m->n_embd, 0, 0, 'f');
			charsiu_npu_flush(s->pool.dev);
		} else {
			matmul_rows(s, L->down, s->bhb, n, s->bxo, nff,
				    m->n_embd);
		}
		BSTAGE(ST_DOWN);
		{
			struct norm_rows_job nj = { s, m, L };

			if (row_pool_for(n))
				charsiu_parallel_for(res2_rows, &nj,
						     (uint64_t)n);
			else
				res2_rows(&nj, 0, (uint64_t)n);
		}

		/*
		 * gemma4's PER LAYER EMBEDDING, A RESIDUAL OF ITS OWN and not
		 * a replacement:
		 *
		 *   g = gelu(per_layer_inp_gate . x)      [n_embd_pl]
		 *   g = g * pl[l]                          elementwise
		 *   x = x + rmsnorm(per_layer_proj . g, per_layer_post_norm)
		 *
		 * This is the whole of what "E2B" means, so a batched prefill
		 * that skipped it would prompt a different model from the one
		 * that then decodes -- fluent, and answering about the wrong
		 * thing. Both matmuls batch; the gelu and the elementwise
		 * multiply are per row because the gate is.
		 */
		if (L->pl_inp_gate) {
			uint32_t np = m->n_embd_pl, i;

			matmul_rows(s, L->pl_inp_gate, s->bx, n, s->bplg,
				    m->n_embd, np);
			for (int r = 0; r < n; r++) {
				float *g = s->bplg + (size_t)r * np;
				const float *plr = s->bpl
						 + ((size_t)r * m->n_layer + l)
						   * np;

				/* the same gate, so the same function:
				 * two open coded copies of this loop were
				 * still calling tanhf an element after
				 * gelu_mul stopped. */
				gelu_mul(g, plr, np);
			}
			/*
			 * bxo IS FREE HERE. The feed forward's down
			 * projection went into it and was added into bx on the
			 * loop above; nothing reads it again this layer, and it
			 * is already n rows of n_embd, which is this
			 * projection's shape exactly.
			 */
			matmul_rows(s, L->pl_proj, s->bplg, n, s->bxo, np,
				    m->n_embd);
			for (int r = 0; r < n; r++) {
				float *xr = s->bx + (size_t)r * m->n_embd;
				float *o = s->bxo + (size_t)r * m->n_embd;

				if (L->pl_post_norm)
					rmsnorm(o, o, L->pl_post_norm,
						m->n_embd, m->rms_eps);
				for (i = 0; i < m->n_embd; i++)
					xr[i] += o[i];
			}
		}
		/*
		 * THE MARK IS HERE, AFTER THE PER LAYER EMBEDDING, AND IT
		 * USED TO BE BEFORE IT -- which charged gemma4's two pl
		 * projections to whatever ran next, and what runs next is the
		 * NEXT LAYER'S attn rmsnorm. The table said so for weeks:
		 *
		 *   attn rmsnorm a row     gemma4    qwen3    work ratio
		 *   board                   1.17     0.07       1.9x
		 *   host                    7.74     0.05       1.9x
		 *
		 * 155x on the host for 1.9x the elements. A rmsnorm at 21.8 ns
		 * an element against qwen3's 2.4 was never the reading; the
		 * row was two batched matmuls wearing the norm's name.
		 *
		 * The decode path has always marked it here -- STAGE(ST_RES2)
		 * sits after the same block -- so the two paths disagreed
		 * about which stage pays for gemma4's whole architecture.
		 *
		 * This moves no arithmetic. It is the instrument, and the
		 * instrument was pointing at the wrong stage: an afternoon of
		 * this round went into asking why gemma4's rmsnorm is slow.
		 */
		BSTAGE(ST_RES2);
		/*
		 * ONE SCALAR THE WHOLE LAYER OUTPUT IS MULTIPLIED BY, and
		 * this loop never had it. It is not in llama_batch_why_not
		 * either, so a model carrying blk.N.layer_output_scale and
		 * none of the listed refusals would have been prefilled
		 * without it and decoded with it -- silently, since the two
		 * differ by a constant per layer and nothing here reads a
		 * magnitude. gemma4 is the only architecture that has it, and
		 * gemma4 was refused for other reasons until now.
		 *
		 * Read through gguf_row_f32 rather than cast, the way every
		 * other gain in this file is read.
		 */
		if (L->out_scale) {
			float sc = 1.0f;

			gguf_row_f32(L->out_scale, 0, &sc);
			for (int r = 0; r < n; r++) {
				float *xr = s->bx + (size_t)r * m->n_embd;

				for (uint32_t i = 0; i < m->n_embd; i++)
					xr[i] *= sc;
			}
		}
		/*
		 * THE LAST ROW, BECAUSE THAT IS THE ONE THE TOKEN LOOP CAN BE
		 * HELD AGAINST. CHARSIU_DBG_LAYERS makes llama_forward print
		 * this line for every layer of every token; run a prompt of
		 * exactly one chunk and its final n_layer lines are the same
		 * token as these, so a batched path that has gone wrong says
		 * WHICH LAYER it went wrong at instead of only that the text
		 * changed. Both loops fall back to the same matvec on a machine
		 * with no NPU, so the two columns are expected to agree to
		 * every printed digit and not approximately.
		 */
		if (dbg_layers()) {
			const float *xr = s->bx + (size_t)(n - 1) * m->n_embd;
			double n2 = 0.0;
			uint32_t i;

			for (i = 0; i < m->n_embd; i++)
				n2 += (double)xr[i] * xr[i];
			fprintf(stderr, "  layer %2u  swa=%d hd=%3u ff=%5u "
				"kv=%2d  |x| = %.4f\n", l, L->swa, hd, nff,
				L->kv_from, sqrt(n2 / m->n_embd));
		}
	}

	npu3588_count_tokens(s->r88, (unsigned long)n);
	return 0;
}

/*
 * THE WIDEST CHUNK THAT DOES NOT SEND THE WHOLE PROMPT TO THE CPU.
 *
 * npudev refuses a dispatch whose input surface (k_slice / 32) * m exceeds
 * 5120 -- measured, and the vendor's own file never exceeds it either. A
 * refused projection is not an error: every row of it falls back to the token
 * loop, silently, and the prompt gets slower by a lot. SmolLM2-135M at a chunk
 * of 160, board, 916 tokens:
 *
 *   chunk  80   4.67 ms a row   0 rows fell back
 *   chunk 106   4.63            0
 *   chunk 160   7.11        27480 fell back, `down` 0.31 -> 2.65 ms a row
 *
 * Its n_ff is 1536 and auto_kmax widens it to 2048, so its widest K SLICE is
 * 1536 and the ceiling puts the chunk at 163840 / 1536 = 106. Qwen3-0.6B is
 * not widened -- 1024 is a multiple of 1024 -- so its widest slice is 1024,
 * its cap is 160, and it runs 160 with zero fallbacks and 7% faster than 80.
 *
 * So the cap is per model and it is 163840 / min(widest K, KMAX). This is a
 * CLAMP and not a default: 80 stays what a caller gets, and CHARSIU_PREFILL_
 * CHUNK is now safe to raise on any model because it cannot cross the cliff.
 */
/*
 * THE WIDEST SLICE A K BECOMES, AND UNDER KFIT THAT IS WIDER THAN KMAX.
 *
 * charsiu_slice_kw gives the last slice whatever is left, and its own comment
 * says clamping it would drop the tail of the tensor without a word. So KFIT
 * makes the widest slice `k - (ks-1)*kmax`, not `kmax`, and the ceiling below
 * is a function of the slice and not of KMAX.
 *
 * Round 421 is what this is for. gemma-3-1b's `down` has K = 6912 at KMAX
 * 2048, which KFIT takes from four slices to three -- and the last of those
 * is 6912 - 2*2048 = 2816 wide. npudev.c already records `slice 2816 WRONG,
 * surf 88` from a different model entirely. At 93 prompt rows the surface is
 * 88 * 93 = 8184 against a ceiling of 5120, so EVERY projection was refused
 * and every row of the prompt took the token loop -- silently:
 *
 *   gemma3   slices 292 -> 266   submits 5020 -> 9128   prompt 719 -> 1398 ms
 *
 * Fewer slices, 82% more submits, and the prompt nearly doubled. The text
 * stayed correct, which is exactly why nothing said anything.
 */
static uint64_t widest_k_slice(uint64_t k, uint64_t kmax, int kfit)
{
	uint64_t ks;

	if (!kmax || !k)
		return k;
	ks = (k + kmax - 1) / kmax;
	if (kfit && ks > 1 && (k % kmax))
		ks--;
	if (ks <= 1)
		return k;
	/* the tail slice is the wide one; the others are kmax */
	k -= (ks - 1) * kmax;
	return k > kmax ? k : kmax;
}

int llama_prefill_chunk_cap(const struct llama_model *m)
{
	const char *e = getenv("CHARSIU_NPU_KMAX");
	uint64_t kmax = e ? strtoull(e, NULL, 0) : 1024;
	int kfit = charsiu_env_flag("CHARSIU_NPU_KFIT", 0);
	uint64_t widest, w, cap;
	uint32_t l;

	widest = widest_k_slice(m->n_embd, kmax, kfit);
	w = widest_k_slice(m->n_ff, kmax, kfit);
	if (w > widest)
		widest = w;
	if (m->layers)
		for (l = 0; l < m->n_layer; l++) {
			w = widest_k_slice(m->layers[l].n_ff, kmax, kfit);
			if (w > widest)
				widest = w;
		}
	if (!widest)
		return 80;
	cap = 163840u / widest;
	/* a floor of 2, because a chunk of one is the token loop wearing
	 * the batched path's name, and the caller has its own minimum */
	return cap < 2 ? 2 : (int)cap;
}

/*
 * r456, TaishanPi 4M, Qwen3-0.6B / Llama-3.2-1B / Qwen3-1.7B, text the same
 * in every arm: chunks of 128 against 80 take 164 tokens from 80+80+4 to
 * 128+36, -3.5%, -5.6%, -6%; 325 tokens -4% and -7%; 160 loses at every
 * length (2 jobs for its 160 rows, and a 4 or 8 row tail). The rows of a job
 * are npu3588_rows_a_job, NPU3588_MMAX or fewer for a wide K slice.
 */
/*
 * AND ON THE RK3576, 160 CUT EVEN FOR A MODEL OF n_embd 1024 OR MORE. r471,
 * TaishanPi 3M, text identical in every arm: against 80 greedy, prompts of
 * ~164 / 256 / 323 tokens took Qwen3-0.6B 730-757 / 1946 / 2297-2318 ms to
 * 674-700 / 1641-1648 / 2010-2012, Llama-3.2-1B 1043-1057 / 1837-1892 /
 * 2308-2342 to 975-979 / 1695-1738 / 2056-2206, Qwen3-1.7B 1595-1605 /
 * 3162-3261 / 3735-3744 to 1469-1499 / 2921-2993 / 3479-3579; 128 tokens
 * (one chunk either way) the same. Even at 80 alone was slower. The width
 * law and the ceiling still clamp it (prefill_width, the cap). Below 1024
 * the old 80 stays: SmolLM2-135M (576) lost badly at 160 (the note in
 * src/prompt.c) and nothing since has measured a small model.
 */
#define R356_CHUNK 512   /* about 35 MB of rows on Qwen3-0.6B, 70 on Llama-3.2-1B */

int llama_prefill_chunk_max(const struct llama_state *s, const struct llama_model *m)
{
	/* the ceiling below is the RK3576's surface; this backend tiles rows */
	return s && npu356x_wide(s->r356) ? R356_CHUNK : llama_prefill_chunk_cap(m);
}

int llama_prefill_chunk_default(const struct llama_state *s,
				const struct llama_model *m, int *even)
{
	if (s && s->r88) {
		if (even)
			*even = charsiu_env_flag("CHARSIU_PREFILL_EVEN", 1);
		return (int)npu3588_rows_a_job(s->r88);
	}
	if (s && s->pool.dev && m && m->n_embd >= 1024) {
		if (even)
			*even = charsiu_env_flag("CHARSIU_PREFILL_EVEN", 1);
		return 160;
	}
	/*
	 * THE RK356x PACKS EVERY WEIGHT ONCE A CHUNK, so a chunk is as long as
	 * its buffers may be. 564 tokens in chunks of 80 packed Qwen3-0.6B
	 * eight times, 1.1 s each, and int8 only drew level with the CPU.
	 */
	if (s && npu356x_wide(s->r356)) {
		if (even)
			*even = charsiu_env_flag("CHARSIU_PREFILL_EVEN", 0);
		return R356_CHUNK;
	}
	if (even)
		*even = charsiu_env_flag("CHARSIU_PREFILL_EVEN", 0);
	return 80;
}

void llama_prefill_hint(struct llama_state *s, int total)
{
	if (!s)
		return;
	s->prompt_total = total;
	s->prompt_pos = s->pos;
}

int llama_prefill_batch(struct llama_state *s, const struct llama_model *m,
			const int32_t *toks, int n, int pos0)
{
	return llama_prefill_batch_keep(s, m, toks, n, pos0, n);
}

/*
 * A CHUNK OF n ROWS OF WHICH ONLY THE FIRST keep ARE THE PROMPT.
 *
 * The rows past keep are padding, there so the chunk is a width the hardware
 * batches well rather than an odd one it cannot express at all. Attention is
 * causal, so no real row reads a pad row; the pad rows write the cache at
 * pos0 + keep .. pos0 + n - 1 like any row does, and that is the only trace
 * they leave. The head runs on row keep - 1, the last REAL row, and the cache
 * is then truncated to pos0 + keep, which is where the next token goes and
 * what every "how far is this valid" mark must say.
 */
int llama_prefill_batch_keep(struct llama_state *s,
			     const struct llama_model *m, const int32_t *toks,
			     int n, int pos0, int keep)
{
	int rc;

	if (keep < 1 || keep > n)
		return -1;
	llama_prefill_scope(n);
	rk3576_stage_all(s);
	rc = batch_layers(s, m, toks, n, pos0);
	/* a split asked for and not taken (a refusal) is not the next chunk's */
	s->pipe_h = 0;
	llama_prefill_scope(0);
	if (rc)
		return -1;
	rmsnorm(s->xb, s->bx + (size_t)(keep - 1) * m->n_embd, m->out_norm,
		m->n_embd, m->rms_eps);
	matvec(s, m->output, s->xb, s->logits);
	softcap_logits(s->logits, m->n_vocab, m->final_softcap);
	s->pos = pos0 + n;
	if (keep < n)
		llama_cache_truncate(s, pos0 + keep);
	return 0;
}

/*
 * THE CACHE ENDS AT pos, AND EVERY MARK OF HOW FAR IT IS VALID SAYS SO.
 *
 * The float caches and kc16/vc16 need nothing: nothing reads a position at or
 * above s->pos, and the next write to one overwrites it. The fp16 attention
 * mirror is different, because it keeps its own mark -- packed[l], the
 * positions already mirrored -- and attn_npu_catchup trusts it. A pass that
 * wrote rows the cache then gives back (a padded chunk, a verify pass, a kept
 * prefix) would leave the mark above pos, and the next prompt would read
 * whatever those rows held instead of re-packing what decode put there. That
 * is the second-turn garbage of 4dce18c by another road.
 */
void llama_cache_truncate(struct llama_state *s, int pos)
{
	struct attn_npu *a;
	unsigned l;

	if (!s)
		return;
	if (pos < 0)
		pos = 0;
	if (pos < s->pos)
		s->pos = pos;
	/* not attn_npu_get: an "off" mirror can still hold marks, and one
	 * that failed half way through being built has no array yet */
	npu3588_lattn_truncate(s->r88, pos);
	a = s->anpu;
	if (!a || !a->packed)
		return;
	for (l = 0; l < a->n_layer; l++)
		if (a->packed[l] > (unsigned)pos)
			a->packed[l] = (unsigned)pos;
}

/*
 * THE SAME FORWARD, WITH THE HEAD ON EVERY ROW.
 *
 * A speculative pass feeds the last committed token as row 0 and k drafted
 * tokens as rows 1..k. Whether draft i was right is decided by the logits of
 * row i -- the model's own next token given everything up to and including
 * draft i-1 -- so every row needs its logits, not the last one. The head is
 * one more batched matmul over n rows, and on the hardware it is the same
 * batched call a prompt makes; on a machine with no NPU matmul_rows runs it a
 * row at a time, which is correct and only slower.
 *
 * On return s->pos is pos0 + n and the cache holds all n rows. The CALLER
 * rolls s->pos back to pos0 + 1 + accepted: the rows past that are stale
 * entries that the next pass overwrites, and nothing reads a position above
 * s->pos, so rolling back is one assignment.
 */
int llama_verify_batch(struct llama_state *s, const struct llama_model *m,
		       const int32_t *toks, int n, int pos0, float *logits_all)
{
	if (batch_layers(s, m, toks, n, pos0))
		return -1;
	for (int r = 0; r < n; r++)
		rmsnorm(s->bxb + (size_t)r * m->n_embd,
			s->bx + (size_t)r * m->n_embd, m->out_norm,
			m->n_embd, m->rms_eps);
	matmul_rows(s, m->output, s->bxb, n, logits_all, m->n_embd,
		    m->n_vocab);
	softcap_logits(logits_all, (size_t)n * m->n_vocab,
		       m->final_softcap);
	s->pos = pos0 + n;
	return 0;
}

/*
 * THE SAME PASS FOR A VERIFIER THAT ONLY ASKS WHICH TOKEN. Everything up to
 * the head is llama_verify_batch's; the head returns each row's argmax and
 * never stores a scaled logit (matmul_rows_argmax). CHARSIU_SPEC_ARGMAX=1
 * routes llama_spec_step here; anything that needs the logits themselves --
 * charsiu_ppl --batch, a sampler -- keeps llama_verify_batch.
 */
int llama_verify_batch_argmax(struct llama_state *s,
			      const struct llama_model *m, const int32_t *toks,
			      int n, int pos0, float *scratch, int32_t *best)
{
	if (batch_layers(s, m, toks, n, pos0))
		return -1;
	for (int r = 0; r < n; r++)
		rmsnorm(s->bxb + (size_t)r * m->n_embd,
			s->bx + (size_t)r * m->n_embd, m->out_norm,
			m->n_embd, m->rms_eps);
	matmul_rows_argmax(s, m->output, s->bxb, n, scratch, m->n_embd,
			   m->n_vocab, m->final_softcap, best);
	s->pos = pos0 + n;
	return 0;
}

/*
 * ONE CALL, THEN IT CLEARS ITSELF. A left-over embd_in would silently turn
 * the next real token into the previous picture, which is a fluent answer about
 * nothing that was asked.
 */
/*
 * ---- THE OUTPUT PROJECTION STARTS WHILE ATTENTION IS STILL RUNNING ----
 *
 * CHARSIU_NPU_WO_PARTS. charsiu_npu_kparts in npudev.c is the hardware half;
 * this is where the heads are split to match it. o proj's first K slice reads
 * the first heads' outputs and nothing else, so once those heads are done
 * their core can stream its half of the weights while the CPU finishes the
 * rest. Per head the attention is the same kernel on the same range of
 * positions, and per output element the gather is the same, so the tokens
 * and the logits do not move; only the order in which independent work
 * starts does.
 *
 * Off, and measured as no gain: see charsiu_npu_kparts.
 */
static int wo_parts_on(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_WO_PARTS", 0);
	return v;
}

/* the npu id of wo when the call can go in two parts, and the first head of
 * part 1; -1 when it cannot. Expects s->act already set from s->xb. */
static int wo_parts_id(struct llama_state *s, const struct llama_layer *L,
		       uint32_t nhead, uint32_t hd, uint32_t gqa,
		       uint32_t *hsplit)
{
	const struct gguf_tensor *w = L->wo;
	unsigned kcol = 0;
	int id;

	if (!wo_parts_on() || !w || !s->pool.dev || !s->act.npu_ok ||
	    (uint64_t)nhead * hd != w->ne[0])
		return -1;
	if (!npu_call_worth((uint64_t)w->ne[0] * (uint64_t)w->ne[1], w->name))
		return -1;
	id = npu_id_for(s, w);
	if (id < 0 || charsiu_npu_needs_q1_id(s->pool.dev, id) ||
	    !charsiu_npu_kparts(s->pool.dev, id, &kcol))
		return -1;
	if (!kcol || kcol % hd || (kcol / hd) % gqa || kcol / hd >= nhead)
		return -1;
	*hsplit = kcol / hd;
	return id;
}

struct attn_off {
	void (*fn)(void *, uint64_t, uint64_t);
	void *aj;
	uint64_t base;
};

static void attn_off_fn(void *c, uint64_t h0, uint64_t nh)
{
	const struct attn_off *o = c;

	o->fn(o->aj, o->base + h0, nh);
}

/* heads [h0, h1) through fn, on the pool when the position says so */
static void attn_range(void (*fn)(void *, uint64_t, uint64_t), void *aj,
		       uint64_t h0, uint64_t h1, int pos, unsigned grain)
{
	if (attn_pool_for(pos)) {
		struct attn_off o = { fn, aj, h0 };

		pool_run(attn_off_fn, &o, h1 - h0, grain);
	} else {
		fn(aj, h0, h1 - h0);
	}
}

const float *llama_forward_embd(struct llama_state *s, const float *embd,
				int pos)
{
	s->embd_in = embd;
	return llama_forward(s, 0, pos);
}

const float *llama_forward(struct llama_state *s, int32_t token, int pos)
{
	const struct llama_model *m = s->m;

	npu3588_count_tokens(s->r88, 1);
	uint32_t hdmax = m->head_dim;
	uint32_t gqa = m->n_head / m->n_head_kv;
	float scale = m->attn_scale;
	static float *freqbuf;
	static float *ropecs, *ropecs_swa;
	const float *freqf = NULL;

	double t0, t1;
	unsigned long cur_layer = 0;

	if (pos >= s->n_ctx)
		return NULL;
	cpukern_settle();
	cpukern_room(kv_row_bytes(s));

	if (stage_on < 0)
		stage_on = charsiu_env_flag("CHARSIU_STAGES", 0);
	/*
	 * THE STAGE IS ALSO THE BREADCRUMB. A crash anywhere in the forward
	 * pass used to arrive as "Segmentation fault" with nothing else, and
	 * once charsiu_note started clearing itself on the way out of the NPU
	 * code, everything that was NOT the NPU became "something outside the
	 * NPU code (0, 0)" -- true, and one bit of information.
	 *
	 * One store a stage, sixteen stages a layer, is nothing next to a
	 * projection, and it turns the same crash into a layer number and the
	 * name of the step. The note points at a string in stage_name[], which
	 * is static and outlives any crash.
	 */
#define STAGE(i) do { charsiu_note(stage_name[i], cur_layer, (unsigned long)pos); \
		      if (stage_on) { t1 = now_ms(); stage_ms[i] += t1 - t0; \
			      t0 = t1; } } while (0)
	t0 = t1 = stage_on ? now_ms() : 0.0;

	if (m->rope_freqs) {
		if (!freqbuf)
			freqbuf = calloc(hdmax, sizeof(float));
		gguf_row_f32(m->rope_freqs, 0, freqbuf);
		freqf = freqbuf;
	}

	if (!ropecs)
		ropecs = calloc(hdmax, sizeof(float));
	rope_table(ropecs, hdmax, pos, m->rope_base, freqf);
	/*
	 * The second table exists only when the two bases differ, which is
	 * gemma3 and nothing else. Both are still one table a TOKEN, not one a
	 * layer: theta depends on the base, the pair and the position.
	 */
	/*
	 * THE WINDOW TABLE IS ITS OWN LENGTH AND HAS NO FACTORS. gemma4
	 * rotates 256 of a window layer's head against 512 of a full one, and
	 * llama.cpp gives rope_freqs to the FULL layers only -- a window layer
	 * gets the plain rotation. Handing it the full layers' factors would
	 * scale a frequency table it was never built for.
	 */
	if ((m->swa_pattern || m->swa_arr) &&
	    (m->rope_base_swa != m->rope_base ||
	     m->head_dim_swa != m->head_dim)) {
		if (!ropecs_swa)
			ropecs_swa = calloc(hdmax, sizeof(float));
		rope_table(ropecs_swa, m->head_dim_swa, pos, m->rope_base_swa,
			   NULL);
	}

	/* see llama_forward_embd: a picture enters here, past the lookup */
	if (s->embd_in) {
		memcpy(s->x, s->embd_in, m->n_embd * sizeof(float));
		s->embd_in = NULL;
	} else {
		gguf_row_f32(m->tok_embd, (uint64_t)token, s->x);
		if (m->embd_scale != 1.0f)
			for (uint32_t i = 0; i < m->n_embd; i++)
				s->x[i] *= m->embd_scale;
	}

	/*
	 * gemma4's PER LAYER EMBEDDINGS, built once for the whole token.
	 *
	 *   pl[l][j] = ( proj[l][j] + tok[l][j] * sqrt(n_embd_pl) ) / sqrt(2)
	 *
	 * where proj is per_layer_model_proj applied to the SCALED embedding
	 * and divided by sqrt(n_embd), then RMS normalised a layer at a time
	 * against per_layer_proj_norm. tok is a row of a second embedding
	 * table, n_embd_pl * n_layer wide, looked up by the same token.
	 *
	 * THE NORM IS PER LAYER SLICE, not over the whole vector: the gain
	 * is n_embd_pl long and llama.cpp reshapes to [n_embd_pl][n_layer]
	 * before normalising. Doing it over the concatenation would divide
	 * every layer by every other layer's magnitude.
	 */
	if (m->n_embd_pl) {
		uint32_t np = m->n_embd_pl, nl = m->n_layer, l, j;
		float ts = sqrtf((float)np);
		float ps = 1.0f / sqrtf((float)m->n_embd);
		float half = 1.0f / sqrtf(2.0f);

		gguf_row_f32(m->pl_tok_embd, (uint64_t)token, s->plb);
		charsiu_act_set(&s->act, s->x, (int)m->n_embd);
		matvec_again(s, m->pl_model_proj, s->pl);
		for (l = 0; l < nl; l++) {
			float *row = s->pl + (size_t)l * np;
			float ss = 0.0f, sc;

			for (j = 0; j < np; j++) {
				row[j] *= ps;
				ss += row[j] * row[j];
			}
			sc = 1.0f / sqrtf(ss / (float)np + m->rms_eps);
			gguf_row_f32(m->pl_proj_norm, 0, s->plc);
			for (j = 0; j < np; j++)
				row[j] = (row[j] * sc * s->plc[j]
					  + s->plb[(size_t)l * np + j] * ts)
					 * half;
		}
	}
	STAGE(ST_EMBD);

	for (uint32_t l = 0; l < m->n_layer; l++) {
		const struct llama_layer *L = &m->layers[l];

		cur_layer = l;
		/*
		 * `il % n < n - 1` IS THE PATTERN, taken from llama.cpp's
		 * set_swa_pattern: with the gemma default of 6 that is five
		 * window layers and then a full one, not one window in six.
		 */
		/*
		 * RESOLVED AT LOAD, not here. gemma3 states a period and
		 * gemma4 states one flag a layer, and the forward pass should
		 * not have to know which form the file used.
		 */
		int swa = L->swa;
		/*
		 * THIS LAYER'S HEAD, not the model's. gemma4 is the first
		 * architecture here whose layers disagree about it.
		 */
		uint32_t hd = L->head_dim;
		uint32_t kvdim = m->n_head_kv * hd;
		const float *cs = swa && ropecs_swa ? ropecs_swa : ropecs;
		/*
		 * A window layer may look at the last n_swa positions
		 * INCLUDING this one: llama.cpp masks when pos - t >= n_swa.
		 */
		/*
		 * NOT t0, AND THIS ONE COST FOUR BOARD ROUNDS.
		 *
		 * llama_forward's timing variable is a double called t0 and the
		 * STAGE macro assigns to it. An int t0 declared inside the
		 * layer loop shadows it, so every stage handed the sliding
		 * window's start a millisecond timestamp converted to int --
		 * and attention then calls
		 *
		 *     softmax(s->att + (g0 + q) * n_ctx + t0, pos + 1 - t0)
		 *
		 * on a pointer megabytes past the buffer. That is a SIGSEGV in
		 * the attention block of layer 0, which is exactly where the
		 * breadcrumbs put it.
		 *
		 * It needs CHARSIU_STAGES to trigger, and the board has it on,
		 * so "off by default" was never the protection it looked like.
		 * It arrived with sliding window attention in the gemma3
		 * commit and every NPU run since then died on it.
		 */
		int tlo = swa && pos + 1 > (int)m->n_swa ?
			  pos + 1 - (int)m->n_swa : 0;
		int wo_id = -1;
		uint32_t wo_split = 0;

		rmsnorm(s->xb, s->x, L->attn_norm, m->n_embd, m->rms_eps);
		STAGE(ST_NORM1);

		/*
		 * A SHARED KV LAYER PROJECTS ONLY Q. gemma4's last layers
		 * carry no attn_k and attend against an earlier layer's cache,
		 * so asking matvec_pair for k and v would dereference NULL.
		 * And where attn_v is absent but attn_k is not, V IS K -- that
		 * is llama.cpp's `Vcur = Kcur`, not a missing projection.
		 */
		if (!L->wk) {
			matvec(s, L->wq, s->xb, s->q);
		} else if (!L->wv) {
			matvec_pair(s, s->xb, L->wq, s->q, L->wk, s->k,
				    NULL, NULL);
			memcpy(s->v, s->k,
			       (size_t)m->n_head_kv * hd * sizeof(float));
		} else {
			matvec_pair(s, s->xb, L->wq, s->q, L->wk, s->k,
				    L->wv, s->v);
		}
		/*
		 * BEFORE ROPE, NOT AFTER. The bias is part of the projection;
		 * rotating a biased vector is not the same as biasing a rotated
		 * one, and the wrong order is the kind of mistake that still
		 * produces fluent-looking text.
		 */
		if (L->bq) {
			add_bias(s->q, L->bq, m->n_head * hd);
			add_bias(s->k, L->bk, m->n_head_kv * hd);
			add_bias(s->v, L->bv, m->n_head_kv * hd);
		}
		/*
		 * AFTER THE BIAS AND BEFORE ROPE, which is the one order
		 * that is not interchangeable: rope mixes element 2i with
		 * 2i+1, so normalising afterwards divides a rotated pair by a
		 * sum of squares that rotation already changed. V is NOT
		 * normed -- only q and k are, because only they meet in a dot
		 * product.
		 */
		if (L->q_norm) {
			qk_norm(s->q, m->n_head, hd, L->q_norm, m->rms_eps);
			if (L->wk)
				qk_norm(s->k, m->n_head_kv, hd, L->k_norm,
					m->rms_eps);
		}
		/*
		 * gemma4 NORMS V TOO, AND WITH NO GAIN. llama.cpp writes it
		 * as a bare ggml_rms_norm rather than a build_norm, so there is
		 * no weight to look for and nothing in the tensor list to
		 * notice it by -- the only place it exists is the graph.
		 */
		if (m->v_norm && L->wk)
			qk_norm(s->v, m->n_head_kv, hd, NULL, m->rms_eps);
		STAGE(ST_QKV);

		charsiu_note("rope on q", cur_layer, (unsigned long)m->n_head);
		int heads = L->wk && !kv_posmajor() && !kv_bits() && dec_rope_pool();

		if (heads) {
			struct rope_heads_job j = { s, m, cs, l, hd, hdmax, pos };

			charsiu_parallel_for(rope_heads, &j,
					     (uint64_t)m->n_head + m->n_head_kv);
		} else {
			rope(s->q, m->n_head, hd, cs, m->rope_neox);
		}
		charsiu_note("rope on k", cur_layer,
			     (unsigned long)m->n_head_kv);
		if (L->wk && !heads)
			rope(s->k, m->n_head_kv, hd, cs, m->rope_neox);
		charsiu_note("the kv cache copy", cur_layer,
			     (unsigned long)kvdim);

		/*
		 * HEAD MAJOR: [layer][kv head][position][head dim].
		 *
		 * The cache used to be [layer][position][kv dim], which puts
		 * one kv head's consecutive positions 2048 bytes apart -- and
		 * attention walks exactly that way, one head over every
		 * position. Round 373 measured the walk at 2.65 GB/s where
		 * this CPU reads sequentially at 7.13, with 4.9 ms a token in
		 * it at 384 tokens.
		 *
		 * Head major makes the walk contiguous. The cost is that the
		 * write is now one memcpy a kv head rather than one a layer:
		 * eight copies of 256 bytes instead of one of 2048, 128 a
		 * token, which is nothing against 12.9 MB of reading.
		 *
		 * The VALUES are untouched, so this cannot move a token.
		 */
		if (!L->wk || heads) {
			/* nothing of its own to store: it reads L->kv_from's;
			 * or rope_heads has stored it */
		} else if (kv_posmajor()) {
			size_t off = ((size_t)l * s->n_ctx + pos) * kvdim;

			memcpy(s->kcache + off, s->k, kvdim * sizeof(float));
			memcpy(s->vcache + off, s->v, kvdim * sizeof(float));
			if (s->kc16)
				for (uint32_t kh = 0; kh < m->n_head_kv; kh++) {
					size_t o16 = ((size_t)(l * m->n_head_kv
						      + kh) * s->n_ctx + pos)
						     * hdmax;

					kv16_put(s->kc16 + o16, s->k + kh * hd,
						 hd);
					kv16_put(s->vc16 + o16, s->v + kh * hd,
						 hd);
				}
		} else {
			for (uint32_t kh = 0; kh < m->n_head_kv; kh++) {
				size_t off = ((size_t)(l * m->n_head_kv + kh)
					      * s->n_ctx + pos) * hdmax;

				if (kv_bits()) {
					/* THE TOKEN LOOP TOO. The first
					 * version patched only the batched
					 * path, and charsiu_ppl without
					 * --batch runs THIS one -- so the
					 * per-channel arm returned its control
					 * to the last digit, which is what an
					 * arm that never ran looks like. */
					kv_round(s->kcache + off,
						 s->k + kh * hd, hd, kv_bits());
					if (kv_v_chan())
						kv_round_chan(s, m, l, kh, hd,
							      hdmax, pos,
							      s->v + kh * hd,
							      kv_bits());
					else
						kv_round(s->vcache + off,
							 s->v + kh * hd, hd,
							 kv_bits());
				} else {
				memcpy(s->kcache + off, s->k + kh * hd,
				       hd * sizeof(float));
				memcpy(s->vcache + off, s->v + kh * hd,
				       hd * sizeof(float));
				}
				/* FROM THE FLOAT CACHE JUST WRITTEN, so a
				 * KV_BITS rounding reaches the halves too */
				if (s->kc16) {
					kv16_put(s->kc16 + off,
						 s->kcache + off, hd);
					kv16_put(s->vc16 + off,
						 s->vcache + off, hd);
				}
				/*
				 * THE DECODE PATH NO LONGER WRITES THE
				 * MIRROR. It used to, so that a prompt
				 * continued after a generation would not read a
				 * cache with a hole in it -- and the board
				 * priced that at 24.63 to 20.84 tok/s on Qwen3
				 * and 8.70 to 7.57 on Gemma4, a generation
				 * filling a surface only the batched path
				 * reads. attn_npu_catchup fills the hole on the
				 * next batched layer instead, out of the float
				 * cache this loop has just written.
				 */
			}
		}
		STAGE(ST_ROPE);

		{
			struct attn_job aj = { s,
					       L->kv_from >= 0
					       ? (uint32_t)L->kv_from : l,
					       pos, tlo, hd, hdmax, kvdim,
					       gqa, m->n_head_kv, s->q, scale };

			charsiu_note("attention: entering", cur_layer,
				     (unsigned long)m->n_head);

			/*
			 * SERIAL, AND ROUND 368 IS WHY.
			 *
			 * Splitting these heads over the pool was measured at
			 * 22.70 ms a token against 7.75 serial when the
			 * process was left where the scheduler put it, and at
			 * 7.42 against 7.75 when it was pinned to the four
			 * A72s. So it costs 15 ms in the ordinary case and
			 * buys 0.33 ms in the best one: the work per layer is
			 * two milliseconds and a fan out and fan in around it
			 * is not free.
			 *
			 * The path stays, because attention grows with the
			 * context and 38 positions is not where this question
			 * gets settled. CHARSIU_ATTN_POOL turns it on.
			 */
			/*
			 * THE GROUPED KERNEL takes the same job and the same
			 * pool rule; the grain keeps a dynamic chunk to whole
			 * groups. The 64 position threshold was measured for
			 * attn_heads, and a kernel that does the same work
			 * faster has a later break even -- unmeasured, which is
			 * why CHARSIU_ATTN_POOL_MIN is the knob a board round
			 * sweeps for it.
			 */
			void (*fn)(void *, uint64_t, uint64_t) =
				attn_gqa_on() && hd <= GQA_HDMAX
				? attn_gqa_heads : attn_heads;

			unsigned grain = fn == attn_heads ? 1 : gqa;

			act_set_timed(&s->act, s->xb, (int)L->wo->ne[0]);
			wo_id = -1;
			if (!attn_decode3588(fn, &aj, m->n_head, grain)) {
				charsiu_note("attention: on the NPU",
					     cur_layer, (unsigned long)pos);
			} else if ((wo_id = wo_parts_id(s, L, m->n_head, hd,
						       gqa, &wo_split)) >= 0) {
				charsiu_note("attention: the heads o proj's first"
					     " part reads", cur_layer,
					     (unsigned long)wo_split);
				attn_range(fn, &aj, 0, wo_split, pos, grain);
				if (!charsiu_npu_part_go(s->pool.dev, wo_id,
							 &s->act, 0)) {
					attn_range(fn, &aj, wo_split, m->n_head,
						   pos, grain);
					charsiu_npu_part_go(s->pool.dev, wo_id,
							    &s->act, 1);
				} else {
					attn_range(fn, &aj, wo_split, m->n_head,
						   pos, grain);
				}
			} else if (attn_pool_for(pos)) {
				charsiu_note("attention over the pool",
					     cur_layer, (unsigned long)g_pool.n);
				pool_run(fn, &aj, m->n_head, grain);
			} else {
				fn(&aj, 0, m->n_head);
			}
			charsiu_note("attention: done", cur_layer,
				     (unsigned long)pos);
		}

		STAGE(ST_ATTN);

		/* a failed part leaves the ordinary call to do the work */
		if (wo_id < 0 ||
		    charsiu_npu_part_end(s->pool.dev, wo_id, s->xb2))
			matvec(s, L->wo, s->xb, s->xb2);
		STAGE(ST_WO);
		/*
		 * ON THE BRANCH, BEFORE THE RESIDUAL ADD. Normalising after
		 * the add would normalise the residual stream as well, which
		 * is a different model.
		 */
		if (L->attn_post_norm)
			rmsnorm(s->xb2, s->xb2, L->attn_post_norm, m->n_embd,
				m->rms_eps);
		for (uint32_t i = 0; i < m->n_embd; i++)
			s->x[i] += s->xb2[i];
		STAGE(ST_RES1);

		rmsnorm(s->xb, s->x, L->ffn_norm, m->n_embd, m->rms_eps);
		STAGE(ST_NORM2);
		matvec_pair(s, s->xb, L->gate, s->hb, L->up, s->hb2, NULL, NULL);
		STAGE(ST_GATEUP);
		act_mul(s->hb, s->hb2, L->n_ff, m->ffn_gelu);
		STAGE(ST_SILU);
		matvec(s, L->down, s->hb, s->xb2);
		STAGE(ST_DOWN);
		if (L->ffn_post_norm)
			rmsnorm(s->xb2, s->xb2, L->ffn_post_norm, m->n_embd,
				m->rms_eps);
		for (uint32_t i = 0; i < m->n_embd; i++)
			s->x[i] += s->xb2[i];

		/*
		 * gemma4's PER LAYER EMBEDDING, and it is a RESIDUAL of its
		 * own rather than a replacement:
		 *
		 *   g = gelu(per_layer_inp_gate . x)      [n_embd_pl]
		 *   g = g * pl[l]                          elementwise
		 *   x = x + rmsnorm(per_layer_proj . g, per_layer_post_norm)
		 *
		 * This is the whole of what "E2B" means -- the model carries
		 * far more parameters than it activates and this is the path
		 * that chooses, per layer and per token, which of them matter.
		 * Leaving it out gives a model that loads, runs and answers,
		 * with every layer missing the half of itself that the name is
		 * about.
		 */
		if (L->pl_inp_gate) {
			uint32_t np = m->n_embd_pl, i;
			const float *plr = s->pl + (size_t)l * np;

			matvec(s, L->pl_inp_gate, s->x, s->plc);
			gelu_mul(s->plc, plr, np);
			matvec(s, L->pl_proj, s->plc, s->xb2);
			if (L->pl_post_norm)
				rmsnorm(s->xb2, s->xb2, L->pl_post_norm,
					m->n_embd, m->rms_eps);
			for (i = 0; i < m->n_embd; i++)
				s->x[i] += s->xb2[i];
		}
		/*
		 * One scalar the whole layer output is multiplied by. f32 and
		 * one element; read it through gguf_row_f32 rather than
		 * assuming the type, the way every other gain here is read.
		 */
		if (L->out_scale) {
			float sc = 1.0f;

			gguf_row_f32(L->out_scale, 0, &sc);
			for (uint32_t i = 0; i < m->n_embd; i++)
				s->x[i] *= sc;
		}
		if (dbg_layers()) {
			double n2 = 0.0;
			uint32_t i;

			for (i = 0; i < m->n_embd; i++)
				n2 += (double)s->x[i] * s->x[i];
			fprintf(stderr, "  layer %2u  swa=%d hd=%3u ff=%5u "
				"kv=%2d  |x| = %.4f\n", l, L->swa, hd, L->n_ff,
				L->kv_from, sqrt(n2 / m->n_embd));
		}
		STAGE(ST_RES2);
	}

	rmsnorm(s->xb, s->x, m->out_norm, m->n_embd, m->rms_eps);
	STAGE(ST_NORMF);
	matvec(s, m->output, s->xb, s->logits);
	/*
	 * Squash the logits into (-c, c) with a tanh. gemma2 does this to the
	 * attention scores as well; gemma3 caps only the output, and the files
	 * measured leave even that off, so this is here for the ones that
	 * declare it rather than as something every gemma needs.
	 */
	softcap_logits(s->logits, m->n_vocab, m->final_softcap);
	STAGE(ST_HEAD);
	if (stage_on)
		stage_tok++;
#undef STAGE

	s->pos = pos + 1;
	return s->logits;
}

/* ---- sampling ------------------------------------------------------------ */

/*
 * The first index of the largest logit, NaN never winning past index 0. The
 * loop this was compiled to a load-latency chain about half a millisecond
 * long on Qwen3's vocabulary; src/argmaxrow.h has why, and
 * tests/argmax_fused.c holds the vector form to the old loop.
 * CHARSIU_ARGMAX_CHAIN=1 runs the old loop, as the control of an A/B: the
 * index is the same either way, only the time moves.
 */
int32_t llama_argmax(const float *logits, uint32_t n)
{
	static int chain = -1;

	if (chain < 0)
		chain = charsiu_env_flag("CHARSIU_ARGMAX_CHAIN", 0);
	if (chain) {
		int32_t best = 0;

		for (uint32_t i = 1; i < n; i++)
			if (logits[i] > logits[best])
				best = (int32_t)i;
		return best;
	}
	return charsiu_argmax_f32(logits, n);
}

/*
 * Temperature and nucleus sampling. The default (top_p in (0, 1)) sorts only
 * the pairs it can reach instead of the whole vocabulary; src/samplerow.h has
 * why and what makes the draw the old one, and tests/sample_fast.c holds the
 * two against each other. CHARSIU_SAMPLE_SORT=1 runs the old full sort, as
 * the control of an A/B: the token is the same either way, only the time
 * moves.
 */
int32_t llama_sample(const float *logits, uint32_t n, float temp, float top_p,
		     uint64_t *rng)
{
	static int sorted = -1;
	int32_t out;

	if (temp <= 0.0f)
		return llama_argmax(logits, n);
	if (sorted < 0)
		sorted = charsiu_env_flag("CHARSIU_SAMPLE_SORT", 0);
	out = sorted ? charsiu_sample_sorted(logits, n, temp, top_p, rng)
		     : charsiu_sample_nucleus(logits, n, temp, top_p, rng);
	return out < 0 ? llama_argmax(logits, n) : out;
}

/*
 * SPECULATIVE DECODING, AND WHY IT IS THE ONE ALGORITHM THAT CAN GO PAST
 * THE VENDOR RATHER THAN TO IT.
 *
 * At m = 1 every token reads every weight, and that is the whole cost of a
 * decode step on this hardware: Qwen3-0.6B is 298 MB of int4 and the board
 * reads it at 16 GB/s across the two cores, which is the 52 ms the token
 * takes. Rockchip reads the same bytes at 40 ms. Nothing inside a matmul
 * changes the bytes, and the NPU has no int2 or int3, so the only way to more
 * tokens a second is more tokens a READ -- which is what a batch does. The
 * batched path reads the weights ONCE for m rows, and the board has it exact at
 * m = 2, 4 and 6.
 *
 * So: guess k tokens by some cheap means, feed the last committed token and
 * the k guesses as one batch of 1 + k rows, and read off every row's logits.
 * Row i's argmax is what greedy decoding would have produced after guess i-1.
 * Accept guesses while they match; the first row that disagrees supplies the
 * token greedy would have produced there instead. Every committed token is
 * therefore exactly the token the plain loop would have committed -- the
 * drafts only decide how many of them one weight read yields. THE TEXT IS
 * BIT-IDENTICAL TO GREEDY BY CONSTRUCTION, and tests/spec_identity.sh holds it
 * to that with a control whose drafts are junk.
 *
 * The drafter here is prompt lookup: the last few tokens are searched for in
 * everything the model has seen or said, and what followed them last time is
 * proposed. It costs nothing, needs no second model, and is strong wherever the
 * output repeats its input -- quoting, summarising, code, structured answers --
 * and weak on open prose, where it mostly proposes nothing and the pass
 * degrades to a plain forward. It is the drafter to start with because it is
 * the one with no model to get wrong; the pass itself does not care where the
 * drafts come from.
 *
 * SAMPLING AT A TEMPERATURE speculates too, under CHARSIU_SPEC_SAMPLE
 * (llama_spec_sampling): a draft is accepted with its probability under the
 * plain sampler's distribution and a rejection draws from the rest, which is
 * lossless; src/samplerow.h (charsiu_spec_commit) has the rule and the two
 * forms of it, and tests/spec_sample.c the distributions. Without it a
 * sampled run does not speculate, as before. And the argument that a pass costs
 * about one decode step was an argument about bytes, and the board says
 * otherwise: the fence and the read back both grow with m, and a pass costs
 * between two and three plain steps (the cost policy below has the numbers).
 * The acceptance statistics this prints are a property of the model and the
 * prompt and are measured on any machine; the pass cost is the one number
 * that needs the hardware -- which is why the policy measures it in the run
 * rather than carrying it as a constant.
 */

static void spec_push(struct llama_spec *sp, int32_t tok)
{
	if (sp->n_hist < sp->cap_hist)
		sp->hist[sp->n_hist++] = tok;
}

/*
 * THE COST POLICY: SPECULATE ONLY WHERE THIS RUN HAS MEASURED IT PAYS.
 *
 * The board priced the pass on 2026-11-24 (CM5, Qwen3-0.6B int4, grouped
 * submit): about 120 ms for a pass against 41-50 ms for a plain token, so a
 * pass has to commit about 2.5 tokens to break even, and with the chat
 * template prompt lookup managed 1.86, 1.34 and 1.15 tokens a pass on three
 * prompts -- +12%, -4% and -22% against plain. A fixed k is a bet on the
 * prompt. This makes the bet a pass at a time, from three measured things:
 *
 *   t_plain     a plain step, timed here (running mean, 1/8 weight)
 *   t_ver[w]    a pass at width 2, 4 or 6, timed here the same way
 *   alpha_i     how often draft i is right given drafts 0..i-1 were, as
 *               counts decayed by 0.9 an observation (a window of about ten)
 *
 * and the rule: send d' of the d drafts, choosing d' to maximise
 * E(d') / t_ver[width(d')], where E(d') = 1 + a0 + a0 a1 + ... is the tokens
 * a pass is expected to commit; and only if E * t_plain > t_ver, i.e. only
 * if that rate beats one token per t_plain. Otherwise the step is plain.
 *
 * THE ACCEPTANCE IS MEASURED ON PLAIN STEPS TOO, AT NO COST. A plain step
 * still asks the drafter, keeps what it proposed, and checks it against the
 * tokens greedy then actually produces -- which is exactly the test a pass
 * would have applied, because greedy is deterministic. So a run that stopped
 * speculating keeps measuring, and starts again the moment a copy-heavy
 * stretch makes the drafts right, without paying a pass to find out.
 *
 * A WIDTH NOT YET MEASURED IS ESTIMATED OPTIMISTICALLY, so that it gets
 * tried: between two measured widths it is interpolated; above the widest
 * measured one it costs what that one does (a wider pass costs at least as
 * much, and a batched pass is mostly fixed cost -- a line through a narrow
 * pass and the plain step, which is a different code path, put width 6 at
 * twice what the board measures); below the narrowest it is on the line from
 * (1, t_plain); and with nothing measured it is t_plain * (1 + SPEC_SLOPE0
 * a row after the first), 0.35 being about the board's (120 - 45) / 5 / 45.
 * The guess only decides whether a width is TRIED. The first sample at every
 * width, and of the plain step, is discarded as cold, so a width is tried
 * at most twice on a guess before its own number replaces it -- six passes
 * in a run at most, each of them still behind the gate and the ledger.
 *
 * THE BACK-OFF IS FOR WHEN THE ESTIMATE IS WRONG. Every pass is priced after
 * the fact against what plain would have cost for the tokens it committed
 * (nc * t_plain - its own time) and the result added to a ledger, capped at
 * one plain step of credit. A pass that loses and leaves the ledger negative
 * stops speculation for `backoff` plain tokens, which doubles each time this
 * happens (8, 16, ... 256) and returns to 8 once the ledger has earned its
 * cap again. So a stretch of speculation loses at most one pass's excess
 * over plain plus one step of credit before it is stopped, and the stops are
 * spaced exponentially: if the estimate were wrong every time, the loss would
 * still tend to about (t_ver - t_plain + t_plain) / (256 t_plain), under 1.5%
 * at the board's numbers, plus the ramp. On top of that the gate only opens
 * where the measured numbers say the expected gain is positive.
 *
 * WHAT IT DOES NOT CHANGE: which tokens. Every committed token is still the
 * plain loop's token; the policy only decides how many drafts a pass carries
 * and whether there is a pass. Forced k (k > 0 to llama_spec_init) runs none
 * of this and sends every draft, as before; only the timing is recorded, for
 * the report.
 */
#define SPEC_DECAY        0.9
#define SPEC_PRIOR_N      1.0   /* pseudo-observations, at mean 0.5 */
#define SPEC_EWMA         0.125
#define SPEC_SLOPE0       0.35  /* rows after the first, in plain steps */
#define SPEC_BACKOFF0     8
#define SPEC_BACKOFF_MAX  256
#define SPEC_LEDGER_CAP   1.0   /* in plain steps */

/* the width a pass of d drafts runs at, as 0, 1, 2 for 2, 4, 6 rows */
static int spec_wi(int d)
{
	int n = 1 + d;

	n += n & 1;
	return n / 2 - 1;
}

/* THE FIRST SAMPLE IS COLD and is not kept: see "A WIDTH NOT YET MEASURED" */
static void spec_mean(double *v, int *n, double x)
{
	if (*n == 1)
		*v = x;
	else if (*n > 1)
		*v += SPEC_EWMA * (x - *v);
	(*n)++;
}

static double spec_alpha(const struct llama_spec *sp, int i)
{
	return (sp->hit[i] + 0.5 * SPEC_PRIOR_N) / (sp->reach[i] + SPEC_PRIOR_N);
}

static void spec_obs(struct llama_spec *sp, int i, int ok)
{
	sp->reach[i] = SPEC_DECAY * sp->reach[i] + 1.0;
	sp->hit[i] = SPEC_DECAY * sp->hit[i] + (ok ? 1.0 : 0.0);
}

/* one committed token, against the drafts a plain step did not send */
static void spec_feed(struct llama_spec *sp, int32_t x)
{
	if (!sp->sh_n)
		return;
	if (sp->sh[sp->sh_i] == x) {
		spec_obs(sp, sp->sh_i, 1);
		if (++sp->sh_i == sp->sh_n)
			sp->sh_n = 0;
	} else {
		spec_obs(sp, sp->sh_i, 0);
		sp->sh_n = 0;
	}
}

static double spec_tver(const struct llama_spec *sp, int wi)
{
	int lo = -1, hi = -1;

	if (sp->n_tver[wi] >= 2)
		return sp->t_ver[wi];
	for (int j = wi - 1; j >= 0 && lo < 0; j--)
		if (sp->n_tver[j] >= 2)
			lo = j;
	for (int j = wi + 1; j < 3 && hi < 0; j++)
		if (sp->n_tver[j] >= 2)
			hi = j;
	if (lo >= 0 && hi >= 0) {
		double x0 = 2.0 * (lo + 1), x1 = 2.0 * (hi + 1);

		return sp->t_ver[lo] + (sp->t_ver[hi] - sp->t_ver[lo])
		       * (2.0 * (wi + 1) - x0) / (x1 - x0);
	}
	if (lo >= 0)
		return sp->t_ver[lo];   /* a wider pass costs at least this */
	if (hi >= 0)                    /* the plain step is width 1 */
		return sp->t_plain + (sp->t_ver[hi] - sp->t_plain)
		       * (2.0 * (wi + 1) - 1.0) / (2.0 * (hi + 1) - 1.0);
	return sp->t_plain * (1.0 + SPEC_SLOPE0 * (2.0 * (wi + 1) - 1.0));
}

/* how many of the d drafts to send, or 0 for a plain step */
static int spec_policy(struct llama_spec *sp, int d)
{
	double best = 0.0, e = 1.0, p = 1.0;
	int bd = 0;

	int wmax = 0;

	if (sp->n_tplain < 2)
		return 0;               /* nothing to compare a pass with yet */
	/*
	 * PROBE NARROWEST FIRST. A width is a candidate only once every
	 * narrower one has been measured: an unmeasured width is priced from
	 * a prior, and on a model that accepts little the prior sent the
	 * first probes at six rows, two plain steps each. A model that
	 * accepts reaches six rows a few passes later.
	 *
	 * IT DID NOT REMOVE THE LONG PROMPT LOSS, and the probes were not its
	 * cause: the first verify pass of a run repacked the fp16 attention
	 * mirror (see the append in batch_layers).
	 */
	while (wmax < 2 && sp->n_tver[wmax] >= 2)
		wmax++;
	for (int dd = 1; dd <= d; dd++) {
		double t, r;

		if (spec_wi(dd) > wmax)
			break;
		p *= spec_alpha(sp, dd - 1);
		e += p;
		t = spec_tver(sp, spec_wi(dd));
		r = e / (t > 1e-6 ? t : 1e-6);
		if (r > best) {
			best = r;
			bd = dd;
		}
	}
	if (best * sp->t_plain <= 1.0)
		return 0;
	if (sp->n_tver[spec_wi(bd)] < 2)
		sp->n_probe++;
	return bd;
}

int llama_spec_init(struct llama_spec *sp, const struct llama_model *m, int k,
		    int n_ctx)
{
	const char *e = getenv("CHARSIU_SPEC_VERIFY_SCALE");

	memset(sp, 0, sizeof(*sp));
	if (k < 0) {
		sp->autok = 1;
		k = -k;
	}
	if (k < 1)
		k = 1;
	/*
	 * AT MOST 5, BECAUSE THE ROWS ARE 1 + k AND THE BOARD REFUSES 8 AND
	 * 10. npudev's dense sweep has 2, 4 and 6 exact on both cores and 8
	 * and 10 missing row 0 of the wide projections, so a pass is 2, 4 or 6
	 * rows and nothing between 6 and 12 is asked for.
	 */
	if (k > 5)
		k = 5;
	sp->k = k;
	sp->ngram = 3;
	sp->n_vocab = m->n_vocab;
	sp->cap_hist = n_ctx;
	sp->hist = malloc((size_t)n_ctx * sizeof(*sp->hist));
	/* k drafts, row 0, and one row of padding to keep the width even */
	sp->logits_all = malloc((size_t)(k + 2) * m->n_vocab * sizeof(float));
	sp->junk = charsiu_env_flag("CHARSIU_SPEC_JUNK", 0);
	/*
	 * A DESK KNOB, NOT A BOARD ONE. On a machine with no NPU a pass runs
	 * its rows one at a time and costs w plain steps, so the policy rightly
	 * never speculates there and the paths that resume and choose a width
	 * are never run. Scaling the pass's measured time (0.3 makes a desk
	 * pass look like a board one) exercises them; the text must not move.
	 */
	sp->vscale = e && *e ? atof(e) : 1.0;
	if (!(sp->vscale > 0.0))
		sp->vscale = 1.0;
	sp->backoff = SPEC_BACKOFF0;
	/*
	 * CHARSIU_SPEC_TOLERATE=t (default 0, the rule as it was): a losing
	 * pass stops speculation only once the ledger is more than t plain
	 * steps in debt, not as soon as it is below zero. Where a pass costs
	 * little over a plain step (the RK3588: a six-row pass about 1.5
	 * steps, r447) one all-rejected pass is an expected event at 55%
	 * acceptance, and stopping for 8, 16, 32 tokens on it is what made
	 * auto lose to a fixed k=5 on a copy prompt (r447 board: auto 41.5
	 * tok/s, k=5 55.2, plain 27.5). The gate still prices every pass
	 * from this run's own measured acceptance and costs; t only widens
	 * the bound on a misestimate by t plain steps a stop.
	 *
	 * Desk replay (tools/spec_replay.py, greedy histories from
	 * charsiu_run_r88sim that print the board's text hash and the board's
	 * k=5 counts to the pass), at the board's r447 costs (step 36.2, pass
	 * w2/w4/w6 41/45/53 ms), x plain: copy auto 1.52, t=1 1.91, k=5 2.05,
	 * best possible 2.28; explain auto 2.50, t=1 2.41, k=5 2.65, best
	 * 2.81. With 30..100% of the drafts spoiled (same texts, three cost
	 * sets), t=1 is 1.13..1.33x t=0 on copy at 30% and 50% spoiled, and
	 * under it on explain: 4% unspoiled, 5..8% at 30% spoiled, 2% or less
	 * elsewhere. A mixed result, hence a knob, for the board to price.
	 */
	{
		const char *te = getenv("CHARSIU_SPEC_TOLERATE");

		sp->tolerate = te && *te ? atof(te) : 0.0;
		if (!(sp->tolerate >= 0.0 && sp->tolerate <= 64.0))
			sp->tolerate = 0.0;
	}
	if (!sp->hist || !sp->logits_all) {
		llama_spec_free(sp);
		return -1;
	}
	return 0;
}

void llama_spec_free(struct llama_spec *sp)
{
	/*
	 * CHARSIU_SPEC_DUMP=FILE, a desk knob: the history (prompt, then every
	 * committed token) as "n_prompt N" and one id a line. Greedy decides
	 * every token and the lookup reads only this, so a policy can be
	 * replayed offline against it under any cost model
	 * (tools/spec_replay.py) without running the model again.
	 */
	const char *dp = getenv("CHARSIU_SPEC_DUMP");

	if (dp && *dp && sp->hist) {
		FILE *f = fopen(dp, "w");

		if (f) {
			fprintf(f, "n_prompt %d\n", sp->n_prompt);
			for (int i = 0; i < sp->n_hist; i++)
				fprintf(f, "%d\n", (int)sp->hist[i]);
			fclose(f);
		}
	}
	free(sp->hist);
	free(sp->logits_all);
	memset(sp, 0, sizeof(*sp));
}

void llama_spec_push(struct llama_spec *sp, int32_t tok)
{
	spec_push(sp, tok);
}

void llama_spec_reset(struct llama_spec *sp)
{
	sp->n_hist = 0;
}

/*
 * Prompt lookup: the longest n-gram ending at the present that has occurred
 * before, and up to k of what followed it. Newest occurrence first, because a
 * repeated structure is more likely to continue the way it most recently did.
 */
static int spec_draft(const struct llama_spec *sp, int32_t *out, int k)
{
	int n = sp->n_hist;

	/*
	 * THE CONTROL. Junk drafts must be rejected every time and the text
	 * must not move; a run where they are accepted, or where the text
	 * changes, is a verifier that is not verifying. Deterministic in the
	 * history length so a run reproduces.
	 */
	if (sp->junk) {
		for (int i = 0; i < k; i++)
			out[i] = (int32_t)(((unsigned)n * 104729u + (unsigned)i
					    * 7919u + 17u) % (unsigned)sp->n_vocab);
		return k;
	}
	for (int ng = sp->ngram; ng >= 1; ng--) {
		const int32_t *pat;

		if (n < ng + 1)
			continue;
		pat = sp->hist + n - ng;
		for (int i = n - ng - 1; i >= 0; i--) {
			int avail, d;

			if (memcmp(sp->hist + i, pat, (size_t)ng * sizeof(*pat)))
				continue;
			avail = n - (i + ng);
			d = avail < k ? avail : k;
			memcpy(out, sp->hist + i + ng, (size_t)d * sizeof(*out));
			return d;
		}
	}
	return 0;
}

/* CHARSIU_SPEC_TRACE=1: one stderr line a speculative pass, its width,
 * acceptance and time, to see where a run's pass time goes */
static int spec_trace(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_SPEC_TRACE", 0);
	return v;
}

static int spec_argmax(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_SPEC_ARGMAX", 0);
	return v;
}

int llama_spec_step(struct llama_spec *sp, struct llama_state *s,
		    const struct llama_model *m, int32_t tok, int32_t *out,
		    int max_out)
{
	int32_t rows[8], drafts[8];
	int d, nd, n, a, nc, wi, cold, pos0 = s->pos;
	double t0, dt;

	if (!sp->passes)
		sp->n_prompt = sp->n_hist;
	spec_push(sp, tok);
	d = sp->off ? 0 : spec_draft(sp, drafts, sp->k);
	/* every row must fit the cache, or the pass would write past it */
	if (d && pos0 + 1 + d + 1 > s->n_ctx)
		d = 0;
	nd = d;
	/*
	 * THE FOUR WAYS A STEP IS PLAIN under the policy, counted apart so the
	 * report can say which one a run spent its plain tokens on.
	 */
	if (sp->autok) {
		if (sp->backoff_left > 0) {
			sp->backoff_left--;
			sp->n_hold++;
			d = 0;
		} else if (!d) {
			sp->n_nodraft++;
		} else if (!(d = spec_policy(sp, d))) {
			sp->n_gate++;
		}
	}
	if (d == 0) {
		const float *lg;

		t0 = now_ms();
		lg = llama_forward(s, tok, s->pos);
		if (!lg)
			return -1;
		out[0] = sp->sample
			 ? llama_sample(lg, m->n_vocab, sp->temp, sp->top_p,
					sp->rng)
			 : llama_argmax(lg, m->n_vocab);
		dt = now_ms() - t0;
		spec_mean(&sp->t_plain, &sp->n_tplain, dt);
		sp->ms_plain += dt;
		if (sp->autok) {
			/* the drafts it did not send, checked for free */
			if (!sp->sh_n && nd) {
				memcpy(sp->sh, drafts,
				       (size_t)nd * sizeof(*drafts));
				sp->sh_n = nd;
				sp->sh_i = 0;
			}
			spec_feed(sp, out[0]);
		}
		sp->passes++;
		sp->plain++;
		return 1;
	}
	rows[0] = tok;
	for (int i = 0; i < d; i++)
		rows[1 + i] = drafts[i];
	n = 1 + d;
	/*
	 * AN ODD WIDTH HAS NO EXPRESSION ON THE SURFACE, so pad to even with
	 * a row that is never read: it sits after the last draft, nothing
	 * before it can see it, and the roll back below discards it.
	 */
	if (n & 1)
		rows[n++] = drafts[d - 1];
	/*
	 * ONLY THE INDEX OF EACH ROW IS READ BELOW, so under
	 * CHARSIU_SPEC_ARGMAX=1 the head hands back just that: best[i] is
	 * llama_argmax of the row llama_verify_batch would have stored, and
	 * logits_all becomes scratch. Off by default until the board has run
	 * both arms; the desk holds the kernel against the three passes it
	 * replaces (tests/argmax_fused.c).
	 */
	int32_t best[8];
	int vrc;

	t0 = now_ms();
	s->in_verify = 1;
	/* a sampler reads the logits themselves, so never the fused head */
	vrc = spec_argmax() && !sp->sample
		  ? llama_verify_batch_argmax(s, m, rows, n, pos0,
					      sp->logits_all, best)
		  : llama_verify_batch(s, m, rows, n, pos0, sp->logits_all);
	s->in_verify = 0;

	if (vrc) {
		/*
		 * REFUSED, AND SAID ONCE. batch_layers refuses before it
		 * touches the cache, so nothing needs undoing; the rest of the
		 * run is the plain loop and the report line says so, because
		 * a speculative run that quietly ran plain would read as
		 * "speculation gained nothing" and that is not what happened.
		 */
		if (!sp->off)
			fprintf(stderr, "charsiu: speculation is off -- the "
				"batched forward refused this model (%s)\n",
				llama_batch_why_not(m));
		sp->off = 1;
		llama_cache_truncate(s, pos0);
		return llama_spec_step(sp, s, m, tok, out, max_out);
	}
	/* the default arm still scans only the rows it reaches, as it did */
#define ROW_BEST(i) (spec_argmax() ? best[i]                                 \
		     : llama_argmax(sp->logits_all + (size_t)(i) * m->n_vocab, \
				    m->n_vocab))
	/*
	 * SAMPLING COMMITS BY THE LOSSLESS RULE, src/samplerow.h has it and
	 * why: each committed token is distributed as the plain loop's, and
	 * under match (mode 1) it IS the plain loop's for the same seed.
	 */
	if (sp->sample) {
		int32_t got[8];

		nc = charsiu_spec_commit(sp->logits_all, m->n_vocab, drafts, d,
					 sp->sample, sp->temp, sp->top_p,
					 sp->rng, llama_sample, got, &a);
		if (nc > max_out)       /* never, at d <= 5: as greedy cuts */
			nc = max_out;
		memcpy(out, got, (size_t)nc * sizeof(*out));
		goto committed;
	}
	a = 0;
	for (int i = 0; i < d; i++) {
		int32_t x = ROW_BEST(i);

		if (x != drafts[i])
			break;
		a++;
	}
	/*
	 * The committed tokens: the a drafts that matched, and then the
	 * model's own token from row a -- the correction where a draft was
	 * wrong, or the free extra token where all of them were right. Their
	 * count is at most d + 1, which is at most 6, and max_out is 16.
	 */
	nc = 0;
	for (int i = 0; i < a && nc < max_out; i++)
		out[nc++] = drafts[i];
	if (nc < max_out)
		out[nc++] = ROW_BEST(a);
#undef ROW_BEST
committed:
	dt = now_ms() - t0;
	sp->ms_spec += dt;
	wi = spec_wi(d);
	cold = sp->n_tver[wi] == 0;
	if (spec_trace())
		fprintf(stderr, "charsiu: spec pass at %d, %d rows, %d of %d "
			"accepted, %.1f ms, attention %.1f ms%s\n", pos0, n,
			a, d, dt, verify_attn_ms, cold ? " (cold)" : "");
	verify_attn_ms = 0.0;
	spec_mean(&sp->t_ver[wi], &sp->n_tver[wi], dt * sp->vscale);
	if (sp->autok) {
		double cap = SPEC_LEDGER_CAP * sp->t_plain;
		double gain = nc * sp->t_plain - dt * sp->vscale;

		for (int i = 0; i < a; i++)
			spec_obs(sp, i, 1);
		if (a < d)
			spec_obs(sp, a, 0);
		for (int i = 0; i < nc; i++)
			spec_feed(sp, out[i]);
		/*
		 * A COLD PASS IS THE PRICE OF MEASURING, not evidence that the
		 * estimate was wrong: its time was thrown away above and it is
		 * kept out of the ledger for the same reason.
		 */
		if (!cold) {
			sp->ledger += gain;
			if (sp->ledger > cap)
				sp->ledger = cap;
			if (gain < 0.0 &&
			    sp->ledger < -sp->tolerate * sp->t_plain) {
				sp->backoff_left = sp->backoff;
				sp->n_stops++;
				sp->backoff *= 2;
				if (sp->backoff > SPEC_BACKOFF_MAX)
					sp->backoff = SPEC_BACKOFF_MAX;
				sp->ledger = 0.0;
			} else if (sp->ledger >= cap) {
				sp->backoff = SPEC_BACKOFF0;
			}
		}
	}
	/*
	 * Rows 1..a hold accepted tokens and their cache entries are right.
	 * The correction is not in the cache yet: it is the next pass's row 0.
	 */
	llama_cache_truncate(s, pos0 + 1 + a);
	/*
	 * EVERY TOKEN ENTERS THE HISTORY EXACTLY ONCE. The caller feeds the
	 * LAST committed token back as the next pass's `tok`, which pushes it
	 * then; everything before it is pushed here.
	 */
	for (int i = 0; i + 1 < nc; i++)
		spec_push(sp, out[i]);
	sp->passes++;
	sp->drafted += (unsigned long)d;
	sp->accepted += (unsigned long)a;
	sp->committed += (unsigned long)nc;
	return nc;
}

void llama_spec_sampling(struct llama_spec *sp, int mode, float temp,
			 float top_p, uint64_t *rng)
{
	sp->sample = mode == 1 || mode == 2 ? mode : 0;
	if (!(temp > 0.0f) || !rng)
		sp->sample = 0;
	sp->temp = temp;
	sp->top_p = top_p;
	sp->rng = rng;
}

void llama_spec_report(const struct llama_spec *sp, FILE *out)
{
	unsigned long spec_passes = sp->passes - sp->plain;
	char kk[16], w[3][16];

	if (sp->autok)
		snprintf(kk, sizeof(kk), "auto<=%d", sp->k);
	else
		snprintf(kk, sizeof(kk), "%d", sp->k);
	fprintf(out, "[spec k=%s: %lu passes, %lu plain, %lu speculative; "
		"drafted %lu, accepted %lu (%.0f%%), committed %lu; "
		"%.2f tok/pass%s%s",
		kk, sp->passes, sp->plain, spec_passes,
		sp->drafted, sp->accepted,
		sp->drafted ? 100.0 * sp->accepted / sp->drafted : 0.0,
		sp->committed + sp->plain,
		sp->passes ? (double)(sp->committed + sp->plain) / sp->passes
			   : 0.0,
		sp->off ? ", REFUSED by the batched forward" : "",
		sp->junk ? ", JUNK drafts (control)" : "");
	if (sp->sample)
		fprintf(out, "; sampled (%s) at temp %g top_p %g",
			sp->sample == 1 ? "match" : "residual", sp->temp,
			sp->top_p);
	/*
	 * THE FORCED LINE IS THE OLD LINE, closed where it always closed:
	 * board_verify.sh and spec_identity.sh read it, and its costs go on a
	 * line of their own, which does not start "[spec " because board_verify
	 * greps that and takes every line it finds. Auto is ONE line: the old fields and then the
	 * policy's, so the same readers find their numbers in it.
	 *
	 * THE TIMES ARE THE ONES THE POLICY USED: running means with the cold
	 * first sample dropped, scaled by CHARSIU_SPEC_VERIFY_SCALE when that
	 * is set. The plain and pass means are of every step, unscaled.
	 */
	for (int i = 0; i < 3; i++) {
		if (sp->n_tver[i] >= 2)
			snprintf(w[i], sizeof(w[i]), "%.1f", sp->t_ver[i]);
		else
			snprintf(w[i], sizeof(w[i]), "-");
	}
	if (sp->autok)
		fprintf(out, "; policy: %lu tok speculative, %lu tok plain "
			"(%lu no draft, %lu cost gate, %lu backing off), "
			"%lu back-offs, next %d, %lu probes",
			sp->committed, sp->plain, sp->n_nodraft, sp->n_gate,
			sp->n_hold, sp->n_stops, sp->backoff, sp->n_probe);
	else
		fprintf(out, "]\n[pass costs: %lu tok speculative, %lu tok "
			"plain", sp->committed, sp->plain);
	fprintf(out, "; step %.1f ms, pass w2 %s w4 %s w6 %s ms; mean plain "
		"%.1f, mean pass %.1f ms",
		sp->n_tplain >= 2 ? sp->t_plain : 0.0, w[0], w[1], w[2],
		sp->plain ? sp->ms_plain / sp->plain : 0.0,
		spec_passes ? sp->ms_spec / spec_passes : 0.0);
	if (sp->autok)
		fprintf(out, "; accept %.2f %.2f %.2f %.2f %.2f",
			spec_alpha(sp, 0), spec_alpha(sp, 1), spec_alpha(sp, 2),
			spec_alpha(sp, 3), spec_alpha(sp, 4));
	if (sp->autok && sp->tolerate != 0.0)
		fprintf(out, "; tolerate %g", sp->tolerate);
	if (sp->vscale != 1.0)
		fprintf(out, "; passes scaled x%.2f", sp->vscale);
	fprintf(out, "]\n");
}
