/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
#ifndef CHARSIU_LLM_H
#define CHARSIU_LLM_H

/* the commit this binary was built from; see the note in charsiu.h. Repeated
 * here because the tools that include only this header need it too, and the
 * #ifndef makes the two copies idempotent. */
#ifndef CHARSIU_BUILD
#define CHARSIU_BUILD "unknown"
#endif

#include <stddef.h>
#include <stdint.h>
#include <math.h>

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
/*
 * e^x four at a time, the cephes range reduction: n = round(x/ln2), then a
 * degree six polynomial on the remainder and a shift of the exponent field.
 * About 1e-7 relative, which is under a float's own last bit for these
 * magnitudes.
 *
 * It exists for SiLU. The feed forward is 8192 wide and there are 16 of them,
 * so a token asks for 131072 exponentials, and round 367 measured that at 3.08
 * ms on the board -- 23 ns an element, more than the rmsnorms and the residuals
 * and the rope put together.
 */
static inline float32x4_t charsiu_vexpq(float32x4_t x)
{
	const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
	const float32x4_t ln2hi = vdupq_n_f32(0.693359375f);
	const float32x4_t ln2lo = vdupq_n_f32(-2.12194440e-4f);
	float32x4_t n, r, rr, y;
	int32x4_t k;

	x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0f)), vdupq_n_f32(88.0f));
	n = vrndaq_f32(vmulq_f32(x, log2e));
	r = vmlsq_f32(vmlsq_f32(x, n, ln2hi), n, ln2lo);
	rr = vmulq_f32(r, r);

	y = vdupq_n_f32(1.9875691500e-4f);
	y = vmlaq_f32(vdupq_n_f32(1.3981999507e-3f), y, r);
	y = vmlaq_f32(vdupq_n_f32(8.3334519073e-3f), y, r);
	y = vmlaq_f32(vdupq_n_f32(4.1665795894e-2f), y, r);
	y = vmlaq_f32(vdupq_n_f32(1.6666665459e-1f), y, r);
	y = vmlaq_f32(vdupq_n_f32(5.0000001201e-1f), y, r);
	y = vaddq_f32(vmlaq_f32(r, y, rr), vdupq_n_f32(1.0f));

	k = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
	return vmulq_f32(y, vreinterpretq_f32_s32(vshlq_n_s32(k, 23)));
}
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The CPU decode loop.
 *
 * This half of charsiu has NO NPU in it, on purpose. It exists to be the
 * oracle: a run of it is a known-correct sequence of tokens and a known
 * sequence of intermediate tensors, and every later version that moves a
 * matmul onto the NPU is diffed against it rather than against a guess.
 *
 * The project's own record is the argument for building it first. Every board
 * round that had an oracle was readable; every round that guessed at a form
 * got refuted by the next one.
 */

/* ---- GGUF ---------------------------------------------------------------- */

enum gguf_vtype {
	GGUF_V_U8 = 0, GGUF_V_I8, GGUF_V_U16, GGUF_V_I16, GGUF_V_U32,
	GGUF_V_I32, GGUF_V_F32, GGUF_V_BOOL, GGUF_V_STRING, GGUF_V_ARRAY,
	GGUF_V_U64, GGUF_V_I64, GGUF_V_F64,
};

/* ggml tensor types, only the ones this reads. */
enum ggml_type {
	GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3,
	GGML_Q5_0 = 6, GGML_Q5_1 = 7, GGML_Q8_0 = 8, GGML_Q2_K = 10,
	GGML_Q3_K = 11, GGML_Q4_K = 12, GGML_Q5_K = 13, GGML_Q6_K = 14,
	GGML_BF16 = 30,
};

struct gguf_kv {
	char *key;
	uint32_t type;
	union { uint64_t u; int64_t i; double f; } val;   /* scalars */
	const char *str;                                  /* GGUF_V_STRING */
	uint64_t str_len;
	uint32_t arr_type;                                /* GGUF_V_ARRAY */
	uint64_t arr_len;
	const uint8_t *arr;                               /* into the mapping */
};

struct gguf_tensor {
	char name[80];
	unsigned n_dims;
	uint64_t ne[4];
	uint32_t type;
	uint64_t offset;
	const void *data;      /* into the mapping */
	uint64_t nbytes;
};

struct gguf {
	int fd;
	const uint8_t *map;
	size_t map_size;
	uint32_t version;
	struct gguf_kv *kv;
	uint64_t n_kv;
	struct gguf_tensor *t;
	uint64_t n_tensors;
	const uint8_t *data;
	uint64_t alignment;
};

int  gguf_open(struct gguf *g, const char *path);
void gguf_close(struct gguf *g);

const struct gguf_kv *gguf_find(const struct gguf *g, const char *key);
int gguf_get_u32(const struct gguf *g, const char *key, uint32_t *out);
int gguf_get_f32(const struct gguf *g, const char *key, float *out);
int gguf_get_str(const struct gguf *g, const char *key, char *out, size_t max);
const struct gguf_tensor *gguf_tensor(const struct gguf *g, const char *name);
const char *ggml_type_name(uint32_t type);

/*
 * The activation vector, in both the forms a weight type might want it.
 *
 * `f` is always the f32 original. `q`/`d` are the same vector quantised to
 * signed int8 in blocks of 32 with a scale each, which is what lets a
 * quantised weight be multiplied WITHOUT converting every weight to a float
 * first: the whole dot product becomes integer, and one multiply at the end of
 * a block puts it back on scale.
 *
 * The quantisation happens ONCE per matvec and is shared by every row and
 * every thread, so its cost is amortised over N rows.
 *
 * This is also the shape the NPU wants -- charsiu_job carries an
 * input_scale and an input_zero_point for exactly this -- so the CPU path and
 * the NPU path can take the same operand.
 */
#define CHARSIU_ACT_OMAX 8

struct charsiu_act {
	const float *f;      /* the f32 original, always valid */
	int n;
	int nb;              /* blocks of 32, n rounded up */
	int8_t *q;           /* nb * 32 */
	float *d;            /* nb scales */
	float *bs;           /* nb block sums of f, for the types with an offset */
	int quantised;
	/*
	 * Set by the owner when no tensor of the model has an offset (q4_1):
	 * bs is then not filled. 32 dependent adds a block, kept in the
	 * scalar order for q4_1's bits, are the dearest part of the block on
	 * an A55. 0, the default, fills it.
	 */
	int nosum;

	/*
	 * The SAME vector under ONE scale, which is the shape the NPU takes:
	 * charsiu_job carries a single input_scale and input_zero_point, not a
	 * scale per 32 weights. Filled only in NPU quantisation mode, because
	 * it is a coarser quantisation and there is no reason to pay for it on
	 * the CPU path.
	 */
	int8_t *q1;
	float d1;
	int q1_valid;
	/*
	 * Whether the NPU could take this activation at all -- NPU quantisation
	 * mode is on, the buffer exists, and nothing switched it off. It used
	 * to be q1_valid that answered that, which stopped working when q1
	 * became lazy: "the hardware may have it" and "it has been computed"
	 * are different questions and only one of them gates routing.
	 */
	int npu_ok;
	/*
	 * OUTLIER CHANNELS, TAKEN OUT OF THE ONE SCALE (osplit, set by the
	 * owner; 0 leaves q1 exactly as it always was). A few channels many
	 * times the vector's RMS -- the "massive activations" most LLMs grow
	 * at their attention sink tokens -- set d1 alone and every other
	 * channel rounds to zero. With osplit on, charsiu_act_q1 takes up to
	 * CHARSIU_ACT_OMAX such channels out: their codes are 0, d1 is set by
	 * what is left, and their float values are in ov at channels oi[0..no).
	 * Whoever multiplies q1 then adds W[:, oi] * ov in float
	 * (npu_outlier_add), so the outliers lose nothing and the rest keep
	 * their bits. See charsiu_act_q1 for the rule.
	 */
	int osplit;
	int no;
	int oi[CHARSIU_ACT_OMAX];
	float ov[CHARSIU_ACT_OMAX];
};

/* `max_n` is the widest vector this will ever hold: one allocation serves
 * every matvec in a model. */
int  charsiu_act_alloc(struct charsiu_act *a, int max_n);
void charsiu_act_free(struct charsiu_act *a);
/*
 * Record x[0..n). NOTHING is quantised here: the two forms below are filled on
 * demand, because a fully routed int4 run reads neither and round 376 measured
 * that at 8.09 ms a token. CHARSIU_ACT_EAGER fills both up front, which is the
 * control; CHARSIU_NO_QACT still switches the blocks off entirely.
 */
void charsiu_act_set(struct charsiu_act *a, const float *x, int n);
/*
 * CALL THESE ON THE CALLING THREAD, BEFORE ANY FAN OUT. They fill a buffer
 * shared by every worker, so realising one from inside gguf_matvec or
 * npu_matvec -- both of which run on the pool -- is a race.
 */
void charsiu_act_blocks(struct charsiu_act *a);
void charsiu_act_q1(struct charsiu_act *a);
/*
 * charsiu_act_q1's scale for a->f[0..n) and, with a->osplit, the channels it
 * takes out (a->no, oi, ov), without the codes: for a caller that packs its
 * own. Reads f, n and osplit only.
 */
float charsiu_act_d1(struct charsiu_act *a);
/* the outlier split's threshold, and how often it fired (process totals) */
float charsiu_act_split_t(void);
void charsiu_act_split_stats(unsigned long *acts, unsigned long *asked,
			     unsigned long *split, unsigned long *chans);

/* ---- the NPU's number format, on the CPU ---------------------------------- */

/*
 * A weight tensor as the NPU would take it: signed int8 with ONE scale per
 * OUTPUT CHANNEL, which is what the coefficient buffer applies, against an
 * activation with one scale for the whole vector. Both zero points are 128 in
 * the hardware's unsigned bytes, so the arithmetic the DPU does is exactly
 *
 *     acc[n] = sum_k a_q[k] * w_q[n][k]
 *     y[n]   = acc[n] * a_scale * w_scale[n]
 *
 * This exists to answer, on the host and before any NPU plumbing, whether that
 * number format costs the model anything. If it does, no amount of correct
 * register streams will fix it.
 */
struct npu_tensor {
	/*
	 * TWO LAYOUTS, AND npu_q_packed() IN src/npuquant.c DECIDES WHICH.
	 * [n][k] one signed byte a code for int8, or [n][(k+1)/2] with two int4
	 * codes a byte -- low nibble the even column, each ROW byte aligned so
	 * a reader strides by npu_q_stride() and the column alone picks the
	 * half. Row alignment is not free (one padding nibble per row at odd k,
	 * and zero for every real model, whose k is a multiple of 32) and it is
	 * what keeps quant_rows' per-row thread split from having two workers
	 * read-modify-write one shared byte.
	 */
	int8_t *q;
	int q_mapped;      /* q points into the code cache's mapping (npuquant.c
			    * wcache_read): not ours to free, read lazily */
	int packed;        /* two codes a byte -- a property of THIS tensor's
			    * width, not of the process. It used to be
			    * npu_q_packed(), one global bool, which is why
			    * mixing widths meant nothing packed at all. */
	float *scale;      /* n * ngroup, per output channel per k group */
	uint64_t kgroup;   /* k per scale; 0 or k means one scale a row */
	float *kscale;     /* k, a factor shared by every channel; NULL when off */
	unsigned rot;      /* CHARSIU_NPU_ROT: K rotated in blocks of rot by an
			    * orthonormal Hadamard, weights at build and the
			    * activation per call; 0 when off (desk only) */
	uint64_t kshash;   /* a hash of kscale, so a group can compare factors
			    * in one integer instead of memcmp-ing 32 KB a
			    * tensor a call; 0 when kscale is NULL */
	double *astat;     /* k, the running sum of |x| over a calibration run */
	uint64_t acalls;
	double *asq;       /* k, the running sums of x*x and of x over the same
			    * run: what CHARSIU_NPU_W4_ACLIP weighs the int4
			    * rounding error by. 2k doubles, sq then sum. */
	double *acov;      /* k*k, upper triangle, one named tensor only */
	float *xcal;       /* nxcal * k input vectors, for offline GPTQ */
	unsigned nxcal;
	int32_t *wsum;     /* n, sum of q over k: the coefficient buffer wants it */
	uint64_t n, k;
	double rms_rel;    /* what the quantisation cost this tensor */
	float out_scale;   /* CHARSIU_NPU_OUT8>=2: calibrated, then frozen */
	float out_ascale;  /* mode 4: the a_scale that calibration saw, so the
			    * frozen part can be rescaled by the current one */
	double out_clip;   /* how much of the output the frozen scale clipped */
	uint64_t out_calls;
	float amax_lo, amax_hi;   /* the spread of |y| across calls: the outliers */
	/*
	 * The columns of q that split activations have asked for
	 * (npu_outlier_prepare), one byte a code, n a column: a strided walk
	 * down k-byte rows is a cache miss a row, and the same few channels
	 * come back every token. Grown 8 columns at a time as channels turn
	 * up, NPU_OCOLS at most; a channel past that is read in place.
	 */
	const struct gguf_tensor *src;   /* what it was built from (the
					  * outlier codes of a released q) */
	int8_t *ocol;
	int ochan[64];
	unsigned nocol, ocap;
	char name[80];
};
#define NPU_OCOLS 64

/*
 * Run fn over [0, n) split across the decode's thread pool, and wait. The
 * pool lives in llama.c because that is what starts it; quantisation wants it
 * too, and starting a second one would fight the first for the same cores.
 * With one thread, or before the pool exists, fn simply runs inline.
 */
void charsiu_parallel_for(void (*fn)(void *ctx, uint64_t r0, uint64_t n),
			  void *ctx, uint64_t n);
/*
 * The same, for a callback that consumes rows in blocks: every range starts on
 * a multiple of `grain` and is a multiple of it long, bar the final remainder.
 * Without this the block form of a callback applies or not depending on how
 * n / (4 * threads) happens to divide, which is not something a measurement
 * should rest on.
 */
void charsiu_parallel_for_grain(void (*fn)(void *ctx, uint64_t r0, uint64_t n),
				void *ctx, uint64_t n, unsigned grain);

/*
 * Start the worker pool. llama_state_new does this; a graph that is not the
 * language model has to do it itself or every parallel_for runs on one core --
 * quietly, because the single thread path is an ordinary call.
 * 0 asks CHARSIU_THREADS, then the machine.
 */
void charsiu_threads_start(int nthreads);
int charsiu_threads(void);

int  npu_tensor_build(struct npu_tensor *t, const struct gguf_tensor *w);
void npu_tensor_free(struct npu_tensor *t);
/* give back t->q (only the memory budget does: src/membudget.c) */
void npu_tensor_release_q(struct npu_tensor *t);
/* eight bits for every tensor built while it is on, whatever the environment
 * asks for the language model's: a pool opened int8 (the towers) sets it */
void npu_quant_int8(int on);
/* the width npu_tensor_build gives a tensor of this name, 4 or 8 */
unsigned npu_weight_bits(const char *name);
/* CHARSIU_NPU_INT8_LAYERS as the runtime reads it: NULL for no eight-bit
 * layers, which is unset, empty or "none". Windows PowerShell cannot pass an
 * empty value on. Whether the caller chose at all is still getenv's answer. */
const char *npu_int8_layers(void);
/* bytes of host codes (npu_tensor q) held, live and at the most */
extern size_t charsiu_hostq_bytes_live, charsiu_hostq_bytes_peak;
void charsiu_hostq_count(long long delta);

/*
 * ---- the memory budget at load (src/membudget.c) ----
 *
 * A unit is one layer's projections or the output head. Staged, it costs its
 * device bytes, the host bytes that stay (scales, sums) and, unless released,
 * the host copy of its codes; left on the CPU it costs the gguf bytes the CPU
 * reads. units[0] is the head; a plan stages units [0, units).
 */
struct charsiu_mem_unit {
	uint64_t dev, host, keep, gguf;
};

struct charsiu_mem_in {
	uint64_t avail, margin;
	uint64_t fixed;       /* every plan: KV at n_ctx, scratch, embeddings */
	uint64_t npu_fixed;   /* any NPU plan: per-core buffers, attention mirror */
	uint64_t transient;   /* the largest host copy, alive during its staging */
	int can_release;
	unsigned nunit;
	const struct charsiu_mem_unit *unit;
	/* for the context that would fit (charsiu_mem_ctx_fit), 0 for none */
	unsigned n_ctx;       /* the context `fixed` was priced at */
	uint64_t per_ctx;     /* bytes of `fixed` one token of context adds */
};

enum { CHARSIU_MEM_FULL, CHARSIU_MEM_RELEASE, CHARSIU_MEM_LAYERS, CHARSIU_MEM_CPU };

struct charsiu_mem_plan {
	int mode;
	unsigned units;       /* staged units, the head first */
	int release;
	uint64_t need, need_full, need_cpu, room;
};

int charsiu_mem_budget_on(void);
uint64_t charsiu_mem_available(void);
uint64_t charsiu_mem_margin(uint64_t avail);
uint64_t charsiu_mem_need(const struct charsiu_mem_in *in, unsigned units, int release);
void charsiu_mem_plan(const struct charsiu_mem_in *in, struct charsiu_mem_plan *p);
int charsiu_mem_tight(const struct charsiu_mem_in *in, struct charsiu_mem_plan *p);
uint64_t charsiu_mem_floor(const struct charsiu_mem_in *in,
			   const struct charsiu_mem_plan *p);
int charsiu_mem_shared(const struct charsiu_mem_in *in, struct charsiu_mem_plan *p,
		       uint64_t total, unsigned share);
uint64_t charsiu_mem_total(void);
const char *charsiu_mem_mode_name(int mode);
void charsiu_mem_say(const struct charsiu_mem_in *in, const struct charsiu_mem_plan *p,
		     unsigned n_layer, const char *what);
void charsiu_mem_report(const char *when);
/* who sees the technical lines, and the plain sentences everyone else sees */
int charsiu_mem_technical(void);
void charsiu_mem_tell(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void charsiu_mem_sizes(uint64_t need, uint64_t room, char *out, size_t max);
unsigned charsiu_mem_ctx_fit(const struct charsiu_mem_in *in, uint64_t extra,
			     uint64_t extra_per);
unsigned charsiu_mem_ctx_npu(const struct charsiu_mem_in *in, unsigned floor,
			     struct charsiu_mem_in *out);
/* the smallest context the budget lowers an unchosen one to */
#define CHARSIU_MEM_CTX_FLOOR 1024u
/* the context that is long enough to keep eight-bit k and v for */
#define CHARSIU_MEM_KV8_CTX 2048u
int charsiu_mem_kv8(const struct charsiu_mem_in *kv8, const struct charsiu_mem_in *w4,
		    int ctx_auto, struct charsiu_mem_in *out);
void charsiu_mem_plain_kv8(int kept, unsigned ctx, unsigned was, int chat,
			   char *out, size_t max);
int charsiu_mem_ctx_tight(const struct charsiu_mem_in *in, unsigned floor,
			  struct charsiu_mem_in *out);
unsigned charsiu_mem_plain(const struct charsiu_mem_plan *p, unsigned n_layer,
			   int mirror_off, unsigned ctx_fit, int chat,
			   char *l1, char *l2, size_t max);
void charsiu_mem_plain_floor(uint64_t avail, int chat, char *out, size_t max);
/* tensors CHARSIU_W4_FILE supplied, and (in *missed) the ones it did not */
unsigned npu_w4file_count(unsigned *missed);
/* tensors this process read back from the weight cache instead of building */
unsigned npu_wcache_hits(void);
/* 1 reading, 2 writing, 0 off; and the identity of its codes */
int npu_wcache_state(void);
const void *npu_wcache_ident(size_t *len);
void npu_wcache_advise_random(void);
void npu_wcache_done(void);
/*
 * y[r] += W[r][oi[j]] * ov[j] over the j < no outliers charsiu_act_q1 took out
 * of an activation, for rows row0 .. row0 + nrows of t, with W as t holds it
 * (its codes times their scales). The float half of a split activation.
 */
void npu_outlier_add(const struct npu_tensor *t, unsigned no, const int *oi,
		     const float *ov, float *y, uint64_t row0, uint64_t nrows);
/*
 * Copy out t's columns oi[0..no) for npu_outlier_add, if not yet. Call on the
 * calling thread, before any fan out over t's rows (it writes t).
 */
void npu_outlier_prepare(struct npu_tensor *t, unsigned no, const int *oi);
/* whether those codes survive npu_tensor_release_q (recomputed from src) */
int npu_outlier_recomputable(const struct npu_tensor *t);
/*
 * Whether an activation multiplied in the NPU's int8 format splits its
 * outliers out (charsiu_act's osplit). CHARSIU_NPU_ASPLIT=0/1; unset, on.
 */
int npu_osplit_on(void);
/*
 * Turn the split off for the rest of the process, saying why once. For a
 * plan that frees the host codes (npu_tensor_release_q), which the float
 * half reads. Before the first forward pass.
 */
void npu_osplit_off(const char *why);
void npu_matvec(const struct npu_tensor *t, const struct charsiu_act *a,
		float *y, uint64_t row0, uint64_t nrows);

/*
 * What the hardware does to the RESULT.
 *
 * charsiu's int8 path requantises through the coefficient buffer and writes a
 * BYTE, so a projection would leave the NPU as int8 with a scale that is baked
 * into the coefficients and cannot depend on the token. Whether a model
 * survives that is the question that decides whether the wide output the w4a16
 * path uses is needed at all, and it is answerable here rather than on a board.
 *
 *   mode 1  a per call optimal scale. The BEST case int8 output can ever be;
 *           if the text breaks here, a fixed scale cannot save it.
 *   mode 2  a scale calibrated on the first call and then frozen, which is what
 *           a coefficient buffer actually holds. Records what it clips.
 */
/*
 * mode 4 takes the activation's own scale. See the long note in npuquant.c:
 * a frozen coefficient cannot look at the vector it quantises, but it does not
 * have to -- the output is proportional to a_scale, which is known at pack
 * time, so the per-channel part freezes and the per-token magnitude rides in.
 */
void npu_quantise_output(struct npu_tensor *t, float *y, uint64_t n, int mode,
			 float a_scale);

/* ---- and the same thing on the hardware ---------------------------------- */

struct charsiu_npu;

/*
 * want_w4: -1 asks CHARSIU_NPU_W4V, 0 forces int8, 1 forces int4.
 *
 * A CALLER THAT BATCHES MUST FORCE int8. w4a16 makes exactly one row whatever
 * it is asked for, so a device opened in int4 turns a 1024 row tower into 1024
 * dispatches -- correct, and slower than the CPU it was moved off.
 */
/* Whether this device takes a batch at all: int8 does, w4a16 makes one row. */
int charsiu_npu_batches(const struct charsiu_npu *g);

struct charsiu_npu *charsiu_npu_open_mode(unsigned max_k, unsigned max_n,
					  unsigned max_tensors, int want_w4);

struct charsiu_npu *charsiu_npu_open(unsigned max_k, unsigned max_n,
				     unsigned max_tensors);
void charsiu_npu_close(struct charsiu_npu *g);
/*
 * The PM QoS hold that keeps the CPUs out of deep idle while the NPU is open
 * is taken at open and dropped at close, which is the shape of a one-shot
 * run. A server holds the device for days: charsiu_npu_idle(g, 1) drops the
 * hold between requests and charsiu_npu_idle(g, 0) takes it back before the
 * next one. NULL and a device with no hold are no-ops.
 */
void charsiu_npu_idle(struct charsiu_npu *g, int idle);
int  charsiu_npu_add(struct charsiu_npu *g, const struct npu_tensor *t);
/* allocate and fault in what a batched call of m rows on tensor id will ask
 * for, so its first call does not (CHARSIU_NPU_PREWARM) */
int  charsiu_npu_prewarm(struct charsiu_npu *g, int id, unsigned m);
/* the rows of the batched chunk being run while tensors stage, 0 outside one */
extern unsigned charsiu_pool_prewarm_m;
/* int4 takes the float activation; int8 needs q1 realised first */
int  charsiu_npu_needs_q1(const struct charsiu_npu *g);
int  charsiu_npu_needs_q1_id(const struct charsiu_npu *g, int id);
/* whether its int8 device adds a split activation's float half (osplit) */
int  charsiu_npu_splits(const struct charsiu_npu *g);
int  charsiu_npu_matvec(struct charsiu_npu *g, int id,
			const struct charsiu_act *a, float *y);
/*
 * One projection in two parts, one core each, split where the deal already
 * split its K slices (see npudev.c). kparts says whether tensor id can be,
 * and the activation column where part 1 starts; part_go packs and submits
 * part 0 or 1 from a->f (only the columns that part reads need be written
 * yet); part_end waits and gathers into y exactly as charsiu_npu_matvec does.
 * part_end must follow a successful part_go 0, even if part 1 failed.
 */
int  charsiu_npu_kparts(const struct charsiu_npu *g, int id, unsigned *kcol);
int  charsiu_npu_part_go(struct charsiu_npu *g, int id,
			 const struct charsiu_act *a, unsigned part);
int  charsiu_npu_part_end(struct charsiu_npu *g, int id, float *y);
/*
 * M rows through one set of weights, which is the whole of prefill. X is m by
 * the tensor's K and Y is m by its N, both row major. Decode does not use this
 * and charsiu_npu_matvec is unchanged.
 */
int  charsiu_npu_matmul(struct charsiu_npu *g, int id, const float *X,
			unsigned m, float *Y);
/*
 * The same, for an output head whose rows only need their argmax: best[r] is
 * llama_argmax of row r after the tail scale and a softcap of `cap` (<= 0 for
 * none), bit identical to that, and Y is left as UNSCALED scratch. See
 * src/argmaxrow.h.
 */
int  charsiu_npu_matmul_argmax(struct charsiu_npu *g, int id, const float *X,
			       unsigned m, float *Y, float cap, int32_t *best);
/*
 * The same call, with the INPUT DECLARED UNCHANGED since the previous batched
 * call: same X contents, same m. q, k and v multiply one RMSNorm output, and so
 * do gate and up, and the pack of that input -- gather, quantise, permute, and
 * the cache clean that makes it visible to the hardware, on both cores -- is
 * 26% of a batched matmul. This skips it when X, m and K match what the input
 * BO already holds and packs as usual when they do not. The caller vouches for
 * the CONTENTS: a buffer rewritten between two calls at the same address is
 * exactly the misuse this cannot see.
 */
/*
 * THE SAME MATMUL, BUT THE ANSWER STAYS IN THE DEVICE BUFFER.
 *
 * Y is NOT written when these return. It is written by the next
 * charsiu_npu_matmul* call on this pool -- from just after that call's SUBMIT,
 * so the gather runs while the next job is on the hardware -- or by
 * charsiu_npu_flush, whichever comes first.
 *
 * r407 is why: the gather is 1.93 ms a row against 1.82 of fence, the largest
 * line in the prefill and larger than both of attention's fences together, and
 * the fence is a sleeping ioctl with every core idle. CHARSIU_NPU_NO_READ=1
 * measured the ceiling for moving it at 5450 ms against 6931.
 *
 * A MISSED FLUSH IS FLUENT WRONG TEXT, NOT A CRASH. Use these only where
 * the very next thing is another matmul that does not read Y -- gate before
 * up, q before k -- and call charsiu_npu_flush before anything reads Y,
 * including the fallback path where the next matmul never reaches the NPU.
 *
 * CHARSIU_NPU_DEFER_READ=0 turns the deferral off and is the control.
 */
int  charsiu_npu_matmul_defer(struct charsiu_npu *g, int id, const float *X,
			      unsigned m, float *Y);
int  charsiu_npu_matmul_same_defer(struct charsiu_npu *g, int id,
				   const float *X, unsigned m, float *Y);
int  charsiu_npu_flush(struct charsiu_npu *g);

/* the next _same call's input is not what any earlier call packed: for a
 * leading tensor the caller computes without the device */
void charsiu_npu_new_input(struct charsiu_npu *g);
int  charsiu_npu_matmul_same(struct charsiu_npu *g, int id, const float *X,
			     unsigned m, float *Y);
/*
 * SEVERAL TENSORS THAT MULTIPLY THE SAME m ROWS OF X, IN ONE CALL: q/k/v, or
 * gate/up. X is packed once per device, every slot of every member goes into
 * one submit per device, both devices are submitted before either is waited
 * on (unless the cores must be serialised), and member i's answer is written
 * to Ys[i] before this returns -- nothing is deferred, so there is no flush
 * owed for this call, and any deferred gather from an EARLIER call has been
 * flushed by it.
 *
 * ALL OR NONE. If any member would be refused by charsiu_npu_matmul at this
 * m, or the members do not share K, its slicing and its zero point, or any
 * carries an AWQ factor, this returns -1 having flushed, packed and submitted
 * nothing, and the caller runs its per-tensor calls exactly as before. A fault
 * past that point (an allocation, an empty register stream, a failed submit)
 * also returns -1; the per-tensor calls then rewrite every Ys[i] in full.
 * n is 2 to 4, and the Ys must not overlap.
 */
int  charsiu_npu_matmul_group(struct charsiu_npu *g, const int *ids,
			      unsigned n, const float *X, unsigned m,
			      float *const *Ys);
/* how often the declaration was honoured, and how often it had to pack anyway */
void charsiu_npu_reuse_stats(const struct charsiu_npu *g, unsigned long *hits,
			     unsigned long *misses, unsigned long why[5]);
/* input reuse is on unless CHARSIU_NPU_REUSE=0: matmul_same packs like matmul without it */
int  charsiu_npu_reuse_on(void);
/* whether batched calls overlap the two cores, and why (the rail and clock against the vendor's OPP) */
const char *charsiu_npu_overlap_note(void);
/* the same decision from the rail and clock readings alone, for tests: 1 = may overlap.
 * CHARSIU_NPU_RAIL_UV / CHARSIU_NPU_CLK_HZ replace the readings. */
int charsiu_npu_overlap_ok(char *why, size_t n);

/*
 * fp16 matmul with a CALLER OWNED weight, which is what attention needs: its
 * second operand is the KV cache, a different buffer per layer and per head
 * that grows by a row a token. src/npufp16.c says why it is not in npudev.
 *
 * charsiu_fp16_woffset() is the layout the hardware wants (measured, see
 * include/charsiu.h), so the cache can be written straight into it as tokens
 * are appended and no pack is ever paid.
 */
struct charsiu_fp16;
struct charsiu_device;
struct charsiu_fp16 *charsiu_fp16_open(void);
/*
 * The same unit on a device the caller already holds, which it does not close.
 * A second open of one accel device is a second scheduler entity and a second
 * IOMMU domain, and the board measured decode losing 12 to 14% to one that
 * never submitted anything. Anything with a device of its own should lend it.
 */
struct charsiu_fp16 *charsiu_fp16_open_on(struct charsiu_device *dev);
/* the device a handle runs on, for opening a second handle beside it */
struct charsiu_device *charsiu_fp16_device(struct charsiu_fp16 *f);
/* a name for this handle's stage table, when a caller runs more than one */
void charsiu_fp16_name(struct charsiu_fp16 *f, const char *name);
struct charsiu_device *charsiu_npu_device(struct charsiu_npu *g);
void charsiu_fp16_close(struct charsiu_fp16 *f);
size_t charsiu_fp16_wbytes(unsigned k, unsigned n);
size_t charsiu_fp16_woffset(unsigned k, unsigned n, unsigned ni, unsigned ki);
int charsiu_fp16_matmul(struct charsiu_fp16 *f, const float *X, unsigned m,
			unsigned k, unsigned n, const void *W, float *Y);
void charsiu_fp16_stats(const struct charsiu_fp16 *f, unsigned long *calls,
			unsigned long *refused);

/*
 * SEVERAL MATMULS IN ONE SUBMIT, because a single one is 98% fence.
 *
 * A layer's attention is H independent scores matmuls, then a CPU softmax,
 * then H independent values matmuls. One at a time that is 2H waits on the
 * hardware; as two groups it is 2. The arithmetic is identical either way and
 * npu_fp16_test --group requires the results to be identical too.
 *
 * X is m by k row major, W holds charsiu_fp16_wbytes(k, n) bytes in the
 * charsiu_fp16_woffset layout, Y is m by n row major. Shapes may differ
 * between ops. At most 32 ops, and it refuses the whole group if any op is
 * shaped in a way the single call would refuse.
 */
/*
 * A WEIGHT BUFFER THE HARDWARE READS WHERE IT LIES.
 *
 * The group copies every op's W into a device buffer, and the first board
 * round put that at 0.39 to 2.21 ms of a round -- the largest cost left once
 * the fence was amortised. A KV cache does not need copying. It is appended to
 * a row at a time and charsiu_fp16_woffset says exactly where a row goes, so a
 * caller can allocate one of these per layer and head, write each token's row
 * into it once, and hand the group a handle instead of 128 kB of memcpy.
 *
 *   w = charsiu_fp16_w_alloc(f, k, n);
 *   charsiu_fp16_w_begin(w);            -- before the CPU writes
 *   ... write halves at charsiu_fp16_woffset(k, n, ni, ki) into w's map ...
 *   charsiu_fp16_w_end(w);              -- before the hardware reads
 *   op.Wbuf = w;  op.W = NULL;
 *
 * What that means for attention, so the next reader does not rederive it:
 * the scores matmul's n is the number of POSITIONS, so it runs at the cache's
 * width rounded up to 16 and the columns past the last token read zero weights
 * -- harmless, because a softmax over [tlo, pos] never looks at them. The
 * values matmul's k is the number of positions, so its buffer is allocated at
 * the context length and run there every time, with the probabilities past the
 * last token zeroed BY THE PACK -- see xtri0 below; the caller used to zero
 * them in its own scratch and stopped, so this is now what makes them zero
 * rather than a saving on top of it. One wastes a little of the output, the
 * other a little of the reduction, and neither needs a repack.
 *
 * THE LAYOUT IS ONLY STABLE WHERE EVERY GROUP IS FULL. charsiu_fp16_woffset
 * is (n/16)*16*ke + (k/32)*32*ngsz + (n%16)*kgsz + k%32, and ngsz is 16 for
 * every group except a partial last one, ke is the padded k. So an offset does
 * not depend on n at all when n is a multiple of 16 -- append along n freely --
 * and it DOES depend on k through ke, so a buffer that will grow along k must
 * be allocated at its final k and run at that k with the unused part zero.
 *
 * OR ALLOCATED AT THE FINAL k AND RUN AT A SMALLER ONE, which is the third
 * option and the one a KV ladder wants. charsiu_fp16_w_alloc_room takes the
 * room to reserve separately from the k the buffer is currently laid out at;
 * charsiu_fp16_w_set_k moves that k up once the caller has re-laid the bytes
 * out, which charsiu_fp16_regrow_vcols does IN PLACE. The reason this exists:
 * the ladder used to allocate a second surface at every rung and free the
 * first, and that is n_layer * n_kv buffer objects a rung -- 128 on
 * Llama-3.2-1B and 1024 on a 32 layer model with no GQA.
 *
 * set_k does NOT move any bytes and does not check that anybody did. It is
 * the caller saying "the layout is now this", and the caller has to have made
 * that true.
 */
struct charsiu_fp16_w;
struct charsiu_fp16_w *charsiu_fp16_w_alloc(struct charsiu_fp16 *f,
					    unsigned k, unsigned n);
struct charsiu_fp16_w *charsiu_fp16_w_alloc_room(struct charsiu_fp16 *f,
						 unsigned k, unsigned n,
						 unsigned kroom);
int charsiu_fp16_w_set_k(struct charsiu_fp16_w *w, unsigned k);
unsigned charsiu_fp16_w_room(const struct charsiu_fp16_w *w);
void charsiu_fp16_w_free(struct charsiu_fp16 *f, struct charsiu_fp16_w *w);
void *charsiu_fp16_w_map(struct charsiu_fp16_w *w);
size_t charsiu_fp16_w_bytes(const struct charsiu_fp16_w *w);
void charsiu_fp16_w_begin(struct charsiu_fp16 *f, struct charsiu_fp16_w *w);
void charsiu_fp16_w_end(struct charsiu_fp16 *f, struct charsiu_fp16_w *w);

struct charsiu_fp16_op {
	const float *X;
	const void *W;                 /* NULL when Wbuf carries the weight */
	struct charsiu_fp16_w *Wbuf;   /* NULL when W does */
	float *Y;                      /* NULL to read it where it lies */
	unsigned m, k, n;
	/*
	 * ROW STRIDES, because attention's rows live inside wider arrays and
	 * a gather is a copy of exactly the data the pack is about to read
	 * anyway. 0 means tight: k for X, n for Y.
	 *
	 *   q for head h is  q + r*(n_head*hd) + h*hd,  so xstride = n_head*hd
	 *   the values result goes to out + r*(n_head*hd) + h*hd, ystride the
	 *   same, and the probabilities are read back out of a scratch whose
	 *   rows are the context length apart because that is the k the values
	 *   matmul must run at.
	 */
	unsigned xstride, ystride;
	/*
	 * A CAUSAL TRIANGLE, so the pack does not convert the zeros.
	 *
	 * Attention's values matmul contracts over k = THE CONTEXT LENGTH
	 * whatever the prompt has reached, because the V surface is packed at
	 * that k and a buffer written at one k and run at another is a
	 * different permutation of the same weights. So row r of X is a row of
	 * probabilities with (xtri0 + r) leading entries that can be nonzero
	 * and zeros from there to k -- the softmax wrote those zeros itself,
	 * and past the scores matmul's n they are the scratch's calloc.
	 *
	 * On an 852 token prompt at k = 1024 that is 58% of every element the
	 * pack touches. With xtri0 set the tail is a memset instead.
	 *
	 * AND IT IS NOT AN OPTIMISATION ANY MORE. The caller used to zero
	 * that tail itself and this only saved converting a zero into a zero;
	 * since the caller stopped (it was 58% of a row, in the one stage of
	 * that path with no pool behind it), what lies past xtri0 + r is the
	 * RAW scores, and the memset here is what makes those positions
	 * contribute nothing. So there is no arm that turns it off.
	 *
	 * The promise was verified on hardware BEFORE the caller's zeroing was
	 * removed, which is the only order in which that verification means
	 * anything: r400 read back all 98,114,560 elements the pack was told
	 * to skip at 852 tokens and every one was zero.
	 *
	 * 0 means no promise and everything is converted.
	 *
	 * memset is the right filler and that is not obvious: charsiu_f2h
	 * maps +0.0 to 0x0000 but -0.0 to 0x8000, so this is only equivalent
	 * because every zero in that tail is a written +0.0 or an untouched
	 * calloc, never a negative zero.
	 */
	unsigned xtri0;
	/*
	 * THE CALLER PRODUCES THE HALVES ITSELF, instead of handing over
	 * floats for this to convert.
	 *
	 * Attention's values matmul takes the softmax's output, and the
	 * softmax has just walked every one of those numbers. Writing them as
	 * floats so that this can read them back and write them as halves is a
	 * whole extra round trip over the largest array in the prompt: at 852
	 * tokens the values group's pack alone is 152 ms.
	 *
	 * With `fill` set, X is not read. For each row r this memsets the
	 * causal tail exactly as it would have -- so xtri0 still means what it
	 * means -- and calls fill for the live part:
	 *
	 *     fill(ctx, dst, op, r, n)   write n halves at dst
	 *
	 * `op` is the index into the group, so one context can serve all of
	 * them. The call happens on the pool, one op a worker, so the callback
	 * must not touch anything the other ops touch.
	 *
	 * n IS THE LIVE LENGTH AND THE TAIL IS ALREADY ZERO. A callback that
	 * writes fewer than n halves leaves whatever the last group left
	 * there, which is a plausible wrong answer; one that writes more runs
	 * into the next row.
	 */
	void (*fill)(void *ctx, uint16_t *dst, unsigned op, unsigned r,
		     unsigned n);
	void *fill_ctx;
};

/*
 * The answer of op i where the hardware left it, m by n floats row major, when
 * that op was given a NULL Y. Valid until the next call or the release. A
 * caller that is about to reduce over these numbers -- a softmax, say -- reads
 * them once either way, and the copy is a write and a second read on top.
 */
const float *charsiu_fp16_out(const struct charsiu_fp16 *f, unsigned i);
/* the same address, writable, for a caller that reduces over the answer where
 * it lies instead of copying it out first */
float *charsiu_fp16_out_w(struct charsiu_fp16 *f, unsigned i);
void charsiu_fp16_release(struct charsiu_fp16 *f);
/*
 * Release, but leave the NEXT call's sentinels in the buffer first, so the
 * next group skips a prep and a fini of the whole thing. Call it once the
 * held answers have been read; it only pays while the shapes repeat, and
 * charsiu_fp16_matmul_group checks that they did.
 */
void charsiu_fp16_poison_and_release(struct charsiu_fp16 *f);

/* size the shared buffers for the widest group this unit will run, so the
 * growth does not land in the middle of a prompt. 0, or -1 for a shape the
 * unit cannot plan. */
int charsiu_fp16_reserve(struct charsiu_fp16 *f,
			 const struct charsiu_fp16_op *ops, unsigned nops);
/*
 * THE SAME GROUP IN TWO HALVES, so a caller can do CPU work while the
 * hardware runs. submit() returns as soon as the job is queued; wait() takes
 * the fence and reads the answers back. One group in flight per unit: a
 * second submit before the wait is a caller bug, and a wait with nothing in
 * flight returns -1.
 *
 * THE OPS ARE COPIED, THE BUFFERS THEY NAME ARE NOT. X, Y, W and the fill
 * context must all still be alive and unchanged at the wait.
 */
int charsiu_fp16_matmul_group_submit(struct charsiu_fp16 *f,
				     const struct charsiu_fp16_op *ops,
				     unsigned nops);
int charsiu_fp16_matmul_group_wait(struct charsiu_fp16 *f);
/* wait out a submitted group without reading it back, for a caller that gave
 * up between the two halves */
void charsiu_fp16_drain(struct charsiu_fp16 *f);
int charsiu_fp16_matmul_group(struct charsiu_fp16 *f,
			      const struct charsiu_fp16_op *ops, unsigned nops);

/* waits on the hardware so far: calls / submits is the grouping factor */
unsigned long charsiu_fp16_submits(const struct charsiu_fp16 *f);

/* milliseconds spent in each stage of the groups run so far. wcopy is the
 * memcpy of the caller's weights into the device buffer, which is the whole
 * of what writing a KV cache through charsiu_fp16_woffset would remove. */
struct charsiu_fp16_times {
	double wcopy, pack, coefs, emit, submit, fence, read;
	/* the two cache maintenance ioctls around the pack. They are NOT
	 * proportional to what the pack writes: PREP_BO and FINI_BO
	 * dma_sync the WHOLE buffer object, and `want` grows it and never
	 * shrinks it, so a group that packs 32 kB can pay for 384. */
	double psync;
	/* plan is release + make_plan + want, and `other` is whatever the
	 * call took that none of the rest names. It exists because the layer
	 * timer said 2929 ms in the two group calls while these fields
	 * accounted for 2128, and an 800 ms hole is not something to reason
	 * about by subtraction somewhere else. */
	double plan, poison, other;
};
void charsiu_fp16_get_times(const struct charsiu_fp16 *f,
			    struct charsiu_fp16_times *t);
unsigned charsiu_npu_kmax(const struct charsiu_npu *g);
/* slot i of tensor id after a call: its device, K slice, and channels [n0, n1);
 * -1 past the last slot. The batch probe names the core behind a wrong row with it. */
int charsiu_npu_slot_deal(const struct charsiu_npu *g, int id, unsigned i,
			  unsigned *di, unsigned *ki, unsigned *n0, unsigned *n1);
/* the word slot i wrote for (r, c) in the last batched call: raw bits, what the
 * gather added for it, and the per channel scale applied after the sum. fresh = 1
 * invalidates the CPU's cache of the buffer first. -1 when (r, c) is not in slot i
 * or the last call was another tensor. */
int charsiu_npu_slot_word(struct charsiu_npu *g, int id, unsigned i, unsigned r,
			  unsigned c, int fresh, uint32_t *raw, float *contrib,
			  float *final);

/* what the batched calls spent, in ms: packing, submitting, the fence, reading */
unsigned charsiu_npu_batch_fence_widths(struct charsiu_npu *g, unsigned *wide,
					double *ms, double *gmac,
					unsigned *calls, unsigned max,
					int reset);
void charsiu_npu_batch_fence_split(struct charsiu_npu *g, double *inval,
				   double *gib, unsigned *calls, int reset);
void charsiu_npu_batch_split(struct charsiu_npu *g, double *pack, double *sub,
			     double *fence, double *read, int reset);
/* the fifth segment: buffers and the output zero, before any packing */
/* inside the pack: the gather out of X, and the packer call itself */
void charsiu_npu_batch_gather_split(struct charsiu_npu *g, double *gather,
				    double *packcall, int reset);
/* the int8 device of a layer mix, whose shares the calls above include; or NULL */
struct charsiu_npu *charsiu_npu_batch_alt(const struct charsiu_npu *g);
double charsiu_npu_batch_prep(struct charsiu_npu *g, int reset);
double charsiu_npu_batch_scale(struct charsiu_npu *g, int reset);
double charsiu_npu_batch_wall(struct charsiu_npu *g, int reset);
/* the parts of "pack" that are not packing: the register streams emitted a
 * slot, and the FINI ioctls a device */
void charsiu_npu_batch_pack_split(struct charsiu_npu *g, double *emit,
				  double *fini, int reset);
/* how much of prep is the output buffer allocation, and how often */
double charsiu_npu_batch_alloc(struct charsiu_npu *g, unsigned *n, int reset);
double charsiu_npu_batch_prewarmed(const struct charsiu_npu *g, unsigned *n);
/* several independent projections of the same activation, one submit, one fence */
int  charsiu_npu_matvec_group(struct charsiu_npu *g, const int *ids, unsigned n,
			      const struct charsiu_act *a, float **ys);
unsigned long charsiu_npu_submits(const struct charsiu_npu *g);
void charsiu_npu_report(const struct charsiu_npu *g);
/* the staging split inside charsiu_npu_add, one line (see g->st_alloc) */
void charsiu_npu_stage_report(const struct charsiu_npu *g, FILE *out);
void npu_report(const struct npu_tensor *t, unsigned count);
int  npu_out8_mode(void);

/*
 * The one primitive the whole model is built out of: y[row] = dot(W[row], x).
 * W is [ne[1] rows][ne[0] columns] and x has ne[0] elements.
 *
 * This is EXACTLY the operation step 2 replaces with charsiu_emit_job(), so
 * keeping every model matmul behind this one call is deliberate.
 */
/* the widest batch a prefill chunk will use; sizes a small on-stack array */
#define CHARSIU_BATCH_MAX 16

/* M activations against one weight, reading the weight once. y is [m][nrows]
 * with stride ystride between tokens. */
void gguf_matmul(const struct gguf_tensor *w, const struct charsiu_act *a,
		 unsigned m, float *y, uint64_t ystride,
		 uint64_t row0, uint64_t nrows);
void gguf_matvec(const struct gguf_tensor *w, const struct charsiu_act *a,
		 float *y, uint64_t row0, uint64_t nrows);

/*
 * The two kernels an attention is made of, which is not a matmul against a
 * weight and so has none of the machinery above. NEON where there is NEON.
 * The summation order is not the scalar loop's.
 */
float charsiu_dot_f32(const float *a, const float *b, uint64_t n);
void charsiu_axpy_f32(float *y, const float *x, float a, uint64_t n);

/*
 * x[i] <- e^(x[i] - m), in place, returning the sum -- the middle pass of every
 * softmax in this tree, done in one read of the row instead of two.
 *
 * THE EXPONENTIAL IS THE ARITHMETIC NOBODY COUNTED. A ViT softmax is n^2 of
 * them a head, and the vision tower is 1024 against 1024 over twelve heads and
 * twelve layers: 151 million for one picture, against a feed forward's 131072 a
 * token. glibc's expf measured 23 ns an element on the board.
 *
 * CHARSIU_EXACT_SOFTMAX forces glibc's correctly rounded expf back, which is
 * the control the polynomial has to be diffed against.
 */
float charsiu_expsum_f32(float *x, uint64_t n, float m);

/*
 * acc[u][0..hd) += sum over j < nk of s[u][j] * v[j][0..hd), for a block of
 * nq queries at once. Every operand takes its own row stride: the values arrive
 * as [n][n_embd] and the scores as [nq][key_tile], and the accumulator is
 * either a contiguous block or a slice of the output rows.
 *
 * THE POINT IS THE ACCUMULATOR STAYING IN REGISTERS. One axpy per (query,
 * key) pays two vector loads and a store for every FMA; holding four
 * accumulators across the tile pays half a memory operation per FMA. Bit
 * identical: the sum over j for any one output element is in the same order.
 */
void charsiu_pv_f32(float *acc, uint64_t astride, const float *v,
		    uint64_t vstride, const float *s, uint64_t sstride,
		    unsigned nq, unsigned nk, unsigned hd);

/*
 * s[u][j] = (q[u] . k[j]) * scale, for a block of queries against a block of
 * keys. Same reason as charsiu_pv_f32 and the same shape of answer: a dot
 * product per pair reloads both operands for every FMA, and four queries
 * against two keys reuses each.
 *
 * BIT IDENTICAL, INCLUDING THE LANES. dot_f32 sums in two vectors and
 * reduces at the end; this keeps two accumulators per pair so it reproduces
 * that exactly, which is what caps the block at 4 x 2 rather than 4 x 4.
 */
void charsiu_qk_f32(float *s, uint64_t sstride, const float *q,
		    uint64_t qstride, const float *k, uint64_t kstride,
		    unsigned nq, unsigned nk, unsigned hd, float scale);

/* CHARSIU_PLAIN_ATTN: one pair at a time, the control for both of the above */
void charsiu_attn_plain_set(int on);
void charsiu_softmax_exact_set(int on);

/* Dequantise one whole row into f32. Used for the token embedding lookup. */
void gguf_row_f32(const struct gguf_tensor *w, uint64_t row, float *dst);
/* element (row, col) exactly as gguf_row_f32 gives it, dequantising only
 * its block; NAN for a type gguf_row_f32 does not read */
float gguf_elem_f32(const struct gguf_tensor *w, uint64_t row, uint64_t col);

/* ---- tokenizer ----------------------------------------------------------- */

struct tokenizer;

struct tokenizer *tokenizer_from_gguf(const struct gguf *g);
void tokenizer_free(struct tokenizer *tk);

/*
 * Byte level BPE. `text` may contain literal <|...|> control tokens; when the
 * exact spelling is a control token in the vocabulary it is emitted as that one
 * id rather than being split, which is how a chat prompt is built without a
 * template engine.
 *
 * Returns the token count, or -1. `out` must hold `max` ids.
 */
int tokenizer_encode(const struct tokenizer *tk, const char *text,
		     int add_bos, int32_t *out, int max);

/* The token's bytes. Not NUL terminated in general; `len` is the truth. */
const char *tokenizer_decode(const struct tokenizer *tk, int32_t id, int *len);

/*
 * THE CHAT TEMPLATE IS NOT THE SAME FOR EVERY MODEL, and both tools wrote
 * the Llama 3 one for all of them. SmolLM2, which is what the setup wizard
 * downloads by default, uses ChatML, saw the Llama headers as ordinary text
 * and answered with them. The gguf carries a Jinja template in
 * tokenizer.chat_template, which is far more than this can run, but the
 * markers themselves are tokens, so ask the vocabulary which family it is.
 */
enum chat_fmt {
	CHAT_LLAMA3 = 0, CHAT_CHATML = 1, CHAT_PHI3 = 2, CHAT_GEMMA = 3,
	/*
	 * gemma4 IS NOT gemma3's FORMAT. It opens a turn with <|turn> and
	 * closes it with <turn|> -- the same four characters mirrored -- where
	 * gemma3 used <start_of_turn> and <end_of_turn>, and neither of those
	 * is in gemma4's vocabulary at all. A file whose markers are not found
	 * falls through to Llama 3's headers, which is what E2B was being
	 * handed: 75 tokens of <|start_header_id|> that the model has never
	 * seen, and it still answered correctly, which is exactly how this
	 * kind of mistake survives.
	 */
	CHAT_GEMMA4 = 4,
};
enum chat_fmt chat_format_of(const struct tokenizer *tk);
/* one complete turn */
size_t chat_turn(char *out, size_t max, enum chat_fmt f,
		 const char *role, const char *text);
/* the opening of a turn with no content, for the model to continue */
size_t chat_open(char *out, size_t max, enum chat_fmt f, const char *role);
/* close the turn the model just generated, before starting the next one */
size_t chat_close(char *out, size_t max, enum chat_fmt f);

/* the id of an exact spelling, or -1 */
int32_t tokenizer_find(const struct tokenizer *tk, const char *spelling);
/* type 3, CONTROL: the model steers with it and it must not be printed */
int  tokenizer_is_control(const struct tokenizer *tk, int32_t id);
int32_t tokenizer_bos(const struct tokenizer *tk);
int32_t tokenizer_eos(const struct tokenizer *tk);
int tokenizer_is_eog(const struct tokenizer *tk, int32_t id);
uint32_t tokenizer_n_vocab(const struct tokenizer *tk);

/* ---- the model ----------------------------------------------------------- */

/* what llama_state_new() uses when the caller does not say */
#define CHARSIU_DEFAULT_CTX 4096

struct llama_layer {
	const struct gguf_tensor *attn_norm;
	const struct gguf_tensor *wq, *wk, *wv, *wo;
	/*
	 * qwen2 IS A LLAMA WITH THREE MORE TENSORS. Measured against
	 * Qwen2.5-1.5B-Instruct-Q4_0: identical nine weights a layer, plus a
	 * bias on each of Q, K and V, f32 and one dimensional, sized exactly
	 * like the projections they follow. NULL on llama, which has none.
	 */
	const struct gguf_tensor *bq, *bk, *bv;
	/*
	 * qwen3 DROPPED THE BIASES AND ADDED THESE. One gain of head_dim
	 * each, shared by every head, applied to q and k AFTER the projection
	 * and BEFORE rope -- the same order the bias has to keep, and for the
	 * same reason: normalising a rotated vector is not normalising it.
	 *
	 * NULL on llama, qwen2 and phi3, which have neither.
	 */
	const struct gguf_tensor *q_norm, *k_norm;
	/*
	 * gemma NORMALISES THE BRANCH, NOT JUST THE INPUT TO IT. These sit
	 * between the projection and the residual add -- after attn_output and
	 * after ffn_down -- which is a second norm a layer that no llama has.
	 * NULL everywhere else.
	 */
	const struct gguf_tensor *attn_post_norm, *ffn_post_norm;
	/*
	 * gemma4's PER LAYER EMBEDDING, which is where its "E2B" name comes
	 * from: the model carries more parameters than it activates, and this
	 * is the path that decides which. After the feed forward's residual a
	 * layer gates itself against a slice of a second embedding table, and
	 * the result is added back.
	 *
	 * NULL on every other architecture, including gemma3.
	 */
	const struct gguf_tensor *pl_inp_gate, *pl_proj, *pl_post_norm;
	/* one scalar the whole layer output is multiplied by, gemma4 only */
	const struct gguf_tensor *out_scale;
	/*
	 * PER LAYER ROPE FACTORS, and only the FULL attention layers have
	 * them. gemma4 gives its window layers a plain rotation and its global
	 * ones a scaled one, which is a second axis on top of the two bases
	 * gemma3 already needed.
	 */
	const struct gguf_tensor *rope_freqs;
	/*
	 * gemma4 GIVES EVERY LAYER ITS OWN SHAPE. feed_forward_length is an
	 * ARRAY -- 6144 for its first fifteen layers and 12288 after -- and a
	 * window layer's head is 256 where a full layer's is 512. Nothing
	 * before this had either, so n_ff and head_dim were model wide and are
	 * still the fallback: a layer that says nothing takes the model's.
	 */
	uint32_t n_ff, head_dim;
	/*
	 * WHICH LAYER'S KV THIS ONE READS. gemma4 shares the cache: the
	 * layers past attention.shared_kv_layers have no wk or wv at all and
	 * attend against an earlier layer's. -1 means its own.
	 */
	int kv_from;
	/* 1 when this layer's attention only sees the last n_swa positions */
	int swa;
	const struct gguf_tensor *ffn_norm;
	const struct gguf_tensor *gate, *up, *down;
	/*
	 * phi3 STACKS ITS PROJECTIONS: one attn_qkv holding q, k and v, and
	 * one ffn_up holding gate and up. A row range of a row-major tensor is
	 * contiguous, so the halves are the same bytes at an offset -- these
	 * are the descriptors the pointers above are aimed at, not copies.
	 */
	struct gguf_tensor split[5];
};

struct llama_model {
	struct gguf gguf;
	struct tokenizer *tk;

	uint32_t n_embd, n_layer, n_head, n_head_kv, n_ff, n_vocab;
	uint32_t head_dim, n_ctx_train;
	/*
	 * n_head * head_dim, WHICH IS NOT ALWAYS n_embd. It is on llama,
	 * qwen2 and phi3, and assuming so is what sized every buffer here for
	 * three architectures. Qwen3-0.6B is 16 heads of 128 against an
	 * embedding of 1024, so attention produces 2048 floats and feeds them
	 * to attn_output -- twice what an n_embd buffer holds.
	 */
	uint32_t n_embd_attn;
	/* which of the two RoPE pairings this file's weights were saved for */
	int rope_neox;

	/*
	 * Sliding window attention, gemma3's shape of it: most layers see only
	 * the last n_swa positions and every swa_pattern'th one sees all of
	 * them. n_swa 0 means every layer is a full one, which is every
	 * architecture before this.
	 *
	 * The two kinds of layer also ROTATE DIFFERENTLY. A window layer
	 * uses rope_base_swa (10000 in the files measured) and a full one
	 * rope_base (1000000), so a token needs two angle tables, not one.
	 */
	uint32_t n_swa, swa_pattern;
	/*
	 * gemma4 writes sliding_window_pattern as an ARRAY, one flag a
	 * layer, where gemma3 writes a scalar period. When this is set it wins:
	 * gemma4's pattern is not periodic and a period cannot express it.
	 */
	const struct gguf_kv *swa_arr;
	/* and feed_forward_length, which gemma4 also writes one a layer */
	const struct gguf_kv *ff_arr;
	float rope_base_swa;

	/* logits -> tanh(logits / c) * c. 0 turns it off. */
	float final_softcap;
	/* the embedding is multiplied by this on the way in. 1 turns it off. */
	float embd_scale;
	/* gemma's feed forward is GELU where llama's is SiLU */
	int ffn_gelu;
	/* gemma4 RMS normalises V as well, with no gain */
	int v_norm;

	/*
	 * THE ATTENTION SCALE IS NOT ALWAYS 1/sqrt(head_dim). gemma4 sets it
	 * to 1.0 -- its python calls that self.scaling = 1.0 -- and folds the
	 * scaling into the QK norms instead. Getting this wrong does not crash
	 * and does not look wrong; it flattens or sharpens every softmax in
	 * the model by a constant.
	 */
	float attn_scale;

	/* ---- gemma4's per layer embeddings, or 0 and NULL everywhere else --- */
	uint32_t n_embd_pl;                    /* per layer embedding width */
	const struct gguf_tensor *pl_tok_embd; /* [n_embd_pl * n_layer][vocab] */
	const struct gguf_tensor *pl_model_proj;
	const struct gguf_tensor *pl_proj_norm;
	/*
	 * A SWA LAYER MAY HAVE A DIFFERENT HEAD LENGTH from a full one.
	 * gemma4 declares attention.key_length_swa separately, and the KV cache
	 * has to be sized for the larger of the two.
	 */
	uint32_t head_dim_swa;
	/* layers from this index up read an earlier layer's KV cache */
	uint32_t n_layer_kv;
	float rms_eps, rope_base;

	const struct gguf_tensor *tok_embd;
	const struct gguf_tensor *out_norm;
	const struct gguf_tensor *output;      /* may alias tok_embd (tied) */
	const struct gguf_tensor *rope_freqs;  /* llama 3.1 style scaling, or NULL */
	struct llama_layer *layers;
	/*
	 * The gguf whose int4 self-calibration is owed (no step table beside
	 * it), or empty. llama_load records it and llama_state_new runs it
	 * after the memory budget, so a model the NPU path cannot hold is not
	 * calibrated for it first.
	 */
	char selfcal[1024];
};

/*
 * Everything that changes as tokens are produced. Split from the model so the
 * weights stay read only and a second state is just another allocation.
 */
/*
 * WHAT IS ON THE HARDWARE, and how a weight gets there.
 *
 * THIS USED TO BE FIVE FIELDS INSIDE struct llama_state, which meant the only
 * graph that could reach the NPU was the language model. The vision tower, CLIP
 * and whisper are not llama and were therefore all on the CPU -- measured on the
 * board at 0.6 G-mac/s, three times, by three graphs that never touched the
 * hardware they were running on.
 *
 * ONE STAGING PATH, NOT TWO. Everything a tensor needs to reach the NPU --
 * the requantised copy, the width refusals, CHARSIU_NPU_ONLY, the maxn gate that
 * kept an output head on the CPU for a fortnight while saying nothing -- lives
 * here once. A second copy for the towers is how the two drift.
 */
struct charsiu_npu_pool {
	struct npu_tensor *t;
	const struct gguf_tensor **key;
	/*
	 * THE WEIGHTS THAT WERE STAGED, because the key is an address and a
	 * caller building a temporary tensor on the stack reuses one address
	 * for several different weights. See charsiu_pool_get.
	 */
	const void **src;
	int *id;                  /* >= 0 when the tensor is on the hardware */

	/*
	 * WHAT ACTUALLY WENT TO THE HARDWARE, counted rather than assumed.
	 * A board round subtracted a staging figure from a wall clock and
	 * announced 17x; the next round dropped that staging by 19 seconds and
	 * the wall clock did not move. Neither number was wrong -- the
	 * SUBTRACTION was, because nothing was counting how much of the work
	 * reached the NPU at all.
	 */
	unsigned long calls, hw, fell_back;
	unsigned long rows_hw;
	double hw_ms;
	unsigned n, cap;
	struct charsiu_npu *dev;  /* CHARSIU_NPU=1 */
	/*
	 * THE MEMORY BUDGET'S LIMITS (src/membudget.c), all off at zero:
	 * lim_on refuses any blk.N tensor with N >= lim_layers (and the rest,
	 * the head, when lim_head is 0); release gives back the host codes of
	 * a tensor once the device holds all of it.
	 */
	int lim_on, lim_head, release;
	unsigned lim_layers;
	unsigned long released, refused_mem;
	/* the backstop: no new tensor is staged once MemAvailable is under
	 * this (0 = off), whatever the plan predicted */
	uint64_t mem_floor;
	unsigned mem_wait_ms;   /* how long to wait above it for the system to page out */
	int mem_stopped;
	int int8;               /* an int8 device: its weights are int8 too */
};

/*
 * `max_tensors` slots, and a device opened for weights up to max_k by max_n.
 * A pool with no device still quantises, which is the CPU path's own fast form.
 */
/*
 * Claim the weight cache for the staging that follows, or NULL to hand it back
 * to CHARSIU_NPU_CACHE. See the note in npuquant.c: it is one sequential file
 * and two graphs cannot share it.
 */
void charsiu_wcache_use(const char *path, const char *stamp);

/*
 * Stage every one of `n` tensors now, into `cache` if it is given.
 *
 * EAGERLY, BECAUSE THE CACHE IS ORDERED. Lazy staging interleaves with
 * whatever else is running and the records come back in a different order than
 * they went in; and a board round measured 75 s of the vision tower's 82 s
 * inside the quantiser, so this is also where the time is.
 */
int charsiu_pool_stage_all(struct charsiu_npu_pool *p,
			   const struct gguf_tensor *const *w, unsigned n,
			   const char *cache, const char *stamp);

/* One line: how much of the work actually reached the hardware. */
void charsiu_pool_report(const struct charsiu_npu_pool *p, FILE *out);

/*
 * The five-way split of a batched matmul plus the share with no name.
 * Called by charsiu_pool_report; separate so a caller can ask for the
 * breakdown without the pool line.
 */
void charsiu_pool_report_batch(const struct charsiu_npu_pool *p, FILE *out);

/* $XDG_CACHE_HOME/charsiu/<name>.wq, made if it is not there. NULL on failure. */
const char *charsiu_cache_path(const char *model, char *buf, size_t max);
/* the cache directory's ceiling and free-space check (npupool.c) */
long long charsiu_cache_prune(const char *keep, unsigned long long cap);
int charsiu_cache_room(const char *keep, unsigned long long need,
		       unsigned long long floor);
void charsiu_cache_touch(const char *keep);
/* the language model's weight cache, before and after its load (npupool.c) */
const char *charsiu_model_cache(const char *model, const char *cache);
void charsiu_model_cache_prune(const char *cache);
/* every tensor is staged: a cache being written is whole, keep it now */
void charsiu_model_cache_done(void);

extern double charsiu_pool_stage_ms;
extern double charsiu_pool_quant_ms, charsiu_pool_add_ms, charsiu_pool_prewarm_ms;

int charsiu_pool_init(struct charsiu_npu_pool *p, unsigned max_tensors,
		      unsigned max_k, unsigned max_n, int want_w4);
void charsiu_pool_fini(struct charsiu_npu_pool *p);

/* The staged form of `w`, staging it on first sight. NULL if it will not go. */
const struct npu_tensor *charsiu_pool_get(struct charsiu_npu_pool *p,
					  const struct gguf_tensor *w);

/*
 * Y[m][n] = X[m][k] * w, on the hardware. Returns 0, or -1 when this tensor is
 * not on the NPU or the batch will not go -- in which case the caller does what
 * it did before, one row at a time, which is correct and slower.
 */
int charsiu_pool_rows(struct charsiu_npu_pool *p, const struct gguf_tensor *w,
		      const float *X, unsigned m, float *Y);
/*
 * Three projections of ONE input, chunked together: q, k and v. Each chunk is
 * packed once and the other two reuse it. Returns 0 with all three Y filled,
 * or -1 having filled none of them, so the caller falls back for all three.
 */
/* the general form: up to 8 projections of one input, packed once a chunk */
int charsiu_pool_rowsn(struct charsiu_npu_pool *p,
		       const struct gguf_tensor *const *ws, unsigned nw,
		       const float *X, unsigned m, float *const *Ys);
int charsiu_pool_rows3(struct charsiu_npu_pool *p,
		       const struct gguf_tensor *w0, const struct gguf_tensor *w1,
		       const struct gguf_tensor *w2, const float *X, unsigned m,
		       float *Y0, float *Y1, float *Y2);


struct llama_state {
	const struct llama_model *m;
	int n_ctx;
	int ctx_auto;          /* n_ctx was not the caller's: the budget may lower it */
	int pos;               /* how many tokens are in the cache */
	/*
	 * HOW LONG THE PROMPT IS, WHICH NOTHING INSIDE THIS FILE CAN SEE.
	 *
	 * A prompt arrives one chunk at a time through llama_prefill_batch, so
	 * every function below knows the running position and none of them
	 * knows the total. CHARSIU_ATTN_NPU=auto needs the total: the fp16
	 * attention arm loses on short prompts and wins on long ones, and
	 * choosing per chunk was measured (r401) and buys nothing -- at 852
	 * tokens no threshold beat simply being on, and at 202 every threshold
	 * cost 107 ms because the mirror is built and fed whether or not a
	 * layer ever uses it.
	 *
	 * 0 means the caller did not say, and `auto` then stays off. See
	 * llama_prefill_hint.
	 */
	int prompt_total;
	/*
	 * THE FP16 MIRROR OUTLIVES THE PROMPT THAT BUILT IT. 0: every later
	 * prompt uses it, whatever its length, as charsiu_run's next turn
	 * does. 1: `auto` decides again for each (charsiu_serve, whose state
	 * serves one conversation after another). See attn_npu_get.
	 */
	int mirror_again;
	int prompt_pos;		/* where the prompt of prompt_total starts */
	/*
	 * SET WHILE A VERIFY PASS RUNS, AND IT KEEPS ATTENTION ON THE CPU. A
	 * speculative pass must compute the token loop's bits, or which rows
	 * a run happened to verify -- a timing decision under the auto policy
	 * -- changes the text. The fp16 attention arm agrees with the CPU to
	 * fp16 and no further, so a verify pass never takes it; a prompt still
	 * does. llama_spec_step sets it around its pass, and charsiu_ppl
	 * --verify sets it to score that arithmetic.
	 */
	int in_verify;

	float *kcache;         /* [n_layer][n_ctx][n_head_kv * head_dim] */
	float *vcache;
	/*
	 * CHARSIU_KV16: the same cache again in fp16, head major
	 * [layer][kv head][position][head_dim] whatever CHARSIU_KV_POSMAJOR
	 * says, written beside the float one at both write sites and read
	 * only by the decode and verify attention. NULL when the switch is
	 * off. Raw IEEE half bits; see kv16_put in src/llama.c.
	 */
	uint16_t *kc16, *vc16;

	float *x, *xb, *xb2;   /* n_embd */
	/*
	 * AN EMBEDDING THAT DID NOT COME FROM THE VOCABULARY. A picture
	 * enters the model as rows in this space rather than as token ids, so
	 * llama_forward_embd parks one here and llama_forward uses it INSTEAD
	 * of the table lookup, for exactly one call. Doing it this way rather
	 * than as a second copy of the forward pass means the image path and
	 * the text path cannot drift.
	 */
	const float *embd_in;
	/*
	 * THE BATCHED PREFILL'S OWN ROWS, allocated only if a prompt takes
	 * that path and never touched by a decode, which is one row and uses
	 * the three above.
	 */
	float *bx, *bxb, *bhb, *bhb2, *bxo, *bcs;
	/* the rope table cached per (position, window variant) for the whole
	 * chunk, because it does not depend on the layer; see its allocation */
	float *bcstab;
	/* the q and k norm gains, dequantised once a layer for the pooled
	 * rope stage; qk_norm's own static cannot be shared by two rows */
	float *qkgain, *qkgain2;
	unsigned char *bcstab_have;
	/*
	 * The batched q k v and the attention's output.
	 * bq AND bao ARE n_head * head_dim WIDE, NOT n_embd. Qwen3 0.6B is
	 * 16 heads of 128 against an embedding of 1024 and the two are not the
	 * same number; a buffer sized by n_embd truncates every row.
	 */
	float *bq, *bk, *bv, *bao;
	float *bfreq;          /* m->rope_freqs, read once a prompt */
	/*
	 * gemma4's per layer embeddings, batched: bpl is [n][n_layer][n_embd_pl]
	 * and bplg is the gate, [n][n_embd_pl], reused a layer at a time.
	 *
	 * ONE SET A ROW, NOT ONE A CHUNK. s->pl above is per TOKEN -- it is
	 * looked up from the token id and projected from that token's own
	 * embedding -- so a chunk of 32 rows needs 32 of them, not one.
	 */
	float *bpl, *bplg;
	/*
	 * MEASURED AND ABANDONED: one activation a row, so gguf_matmul could
	 * read each weight row once for all m. It is four times SLOWER than n
	 * calls to llama's own matvec and it changes the text, because matvec
	 * is not gguf_matvec -- see the note in matmul_rows. Kept as fields
	 * that are never allocated would be worse than kept as a comment.
	 */
	unsigned bx_n;
	float *hb, *hb2;       /* n_ff */
	float *q;              /* n_head * head_dim */
	float *k, *v;          /* n_head_kv * head_dim */
	float *att;            /* n_head * n_ctx */
	/* the batched prompt's attention scores, CHARSIU_ATTN_BLOCK rows at a
	 * time: [rows][n_head][n_ctx], built on first use */
	float *batt;
	unsigned batt_rows;
	size_t batt_units;   /* (head, row block) units the scratch holds */
	/*
	 * The fp16 KV cache the NPU reads, when CHARSIU_ATTN_NPU is set: a
	 * mirror of kcache and vcache in the two weight layouts the scores and
	 * values matmuls want, written where llama.c already writes the float
	 * cache. Opaque here; src/llama.c owns it.
	 */
	struct attn_npu *anpu;
	float *logits;         /* n_vocab */
	/* gemma4's per layer embeddings: [n_layer][n_embd_pl], and scratch */
	float *pl, *plb, *plc;

	struct charsiu_act act; /* the activation, quantised once per matvec */

	/* CHARSIU_NPU_QUANT: a second copy of each routed tensor, in the
	 * format the hardware takes. Built on first use. */
	struct charsiu_npu_pool pool;

	/*
	 * THE RK3588 BACKEND (src/npu3588.c), open only when the SoC is an
	 * rk3588 and CHARSIU_NPU=1; pool.dev is then NULL and stays NULL, so
	 * nothing of the RK3576 path runs. NULL everywhere else.
	 */
	struct npu3588 *r88;
	struct npu356x *r356;   /* RK3566/RK3568 prompt backend (src/npu356x.c) */
	/* the RK3576 pool has staged every projection (rk3576_stage_all) */
	int staged_all;
	/* the next batched chunk's split for the prompt pipeline, 0 for none
	 * (llama_prefill_pipe_at); read and cleared by that chunk */
	int pipe_h;
};

/* whether this state's projections go to the RK3588 backend */
int llama_npu_is_rk3588(const struct llama_state *s);

int  llama_load(struct llama_model *m, const char *path);
/*
 * Before llama_load: the caller will open a vision tower that is not
 * mmproj-<model> beside the model. A model that sees pictures keeps every
 * layer at eight bits on the RK3576 (llama.c, r76_sees).
 */
void llama_expect_pictures(void);
void llama_free(struct llama_model *m);

/* n_ctx > 0 is the caller's choice and is kept. 0 is the model's context, at
 * most CHARSIU_DEFAULT_CTX, and -N the same at most N: the memory budget may
 * lower those two, so read s->n_ctx after. */
struct llama_state *llama_state_new(const struct llama_model *m, int n_ctx);
/* is this environ entry ("NAME=value") a default the RK3576's memory plan may
 * change, set by this process and not by its caller? */
int llama_env_ours(const char *entry);
void llama_state_free(struct llama_state *s);

/*
 * Milliseconds spent turning weights into what the hardware takes, which
 * happens lazily inside the FIRST forward pass that touches each tensor.
 *
 * THAT LANDS INSIDE THE PROMPT AND IT IS NOT PREFILL. A gemma3 board round
 * read "prompt 6 tok in 6516 ms, 0.92 tok/s" where the six tokens were 678 ms
 * of it and the rest was staging 182 tensors. Prefill is the number this
 * project has left to move, so it has to be reported without staging in it.
 */
double llama_stage_ms(void);

/*
 * What batching buys on this board: m calls to matvec against one call to
 * matmul, over the model's own staged tensors, checked for agreement first.
 */
int llama_batch_probe(struct llama_state *s, const struct llama_model *m,
		      unsigned mrows);

/*
 * A prompt in chunks of n, batching the feed forward across the rows. Returns
 * 0 having advanced s->pos and left the LAST row's logits in s->logits, or -1
 * if it will not take this model -- in which case the caller loops
 * llama_forward, which is correct for every architecture and merely slower.
 */
/*
 * The widest chunk this model can take before npudev's input surface ceiling
 * refuses a projection and every row of it falls back to the token loop --
 * 163840 / min(widest K, KMAX). A clamp, not a default.
 */
int llama_prefill_chunk_cap(const struct llama_model *m);
/* the same for the backend this state opened: more than the cap on the RK356x */
int llama_prefill_chunk_max(const struct llama_state *s, const struct llama_model *m);

/*
 * The prompt chunk a caller gets when CHARSIU_PREFILL_CHUNK is unset, and
 * whether the chunks are cut even (CHARSIU_PREFILL_EVEN): on the RK3588
 * backend the rows of one NPU job (128) and even, since every chunk is
 * another pass over every weight and a small last chunk is a whole pass for
 * a few rows; on the RK3576 160 cut even for n_embd >= 1024 (r471), 80
 * and greedy below that and on the CPU.
 */
int llama_prefill_chunk_default(const struct llama_state *s,
				const struct llama_model *m, int *even);

/*
 * THE PROMPT PIPELINE (CHARSIU_PREFILL_PIPE=1, RK3588 backend only): a chunk
 * of two NPU jobs' rows runs as two halves, the device projecting one while
 * the CPU does the other's attention and elementwise stages. Every row's
 * arithmetic is the one it has without it. llama_prefill_pipe_on says whether
 * it is on for this state; llama_prefill_pipe_at(s, h) asks the next batched
 * chunk to split at row h (a caller pairing two of its even chunks). Without
 * that, a chunk wider than one job and no wider than two splits even.
 */
int llama_prefill_pipe_on(const struct llama_state *s);
void llama_prefill_pipe_at(struct llama_state *s, int h);

/* `=0` and `=` are OFF, unset is `dflt`; see the note in gguf.c */
/*
 * The pooling threshold, derived rather than tuned. `units_per_us` is the
 * caller's own single-thread rate in whatever unit it counts work in; the
 * threshold is barrier * rate / (1 - 1/threads). Returns -1 (never pool) below
 * two threads. See the long note in gguf.c for why four tuned constants were
 * one rule.
 */
uint64_t charsiu_pool_min(double units_per_us, int threads);
double charsiu_pool_barrier_us(void);

int charsiu_env_flag(const char *name, int dflt);

/*
 * A step table for a model with none published (src/aclipcal.c): the cache
 * path of this model's own table, whether a table is sealed to a gguf of this
 * md5 and size (0 when it is), and the hook llama_load runs on an int4 load
 * with no table beside the model. charsiu_model_md5 is llama.c's remembered
 * md5 of a file (0 on success).
 */
int charsiu_model_md5(const char *path, char out[33]);
int charsiu_aclip_cache_path(const char *model, const char *md5, char *out,
			     size_t max);
int charsiu_aclip_sealed_for(const char *table, const char *md5,
			     unsigned long long size);
int charsiu_aclip_selfcal(const char *model);

/*
 * RK3588 int4 weights (W4A8) by default, only for a model W4A8 was validated
 * on and only with its step table beside it (llama.c, model_defaults).
 * `table` says what <model>.gguf.aclip is, `md5` is the gguf's md5 when the
 * table validates for it (else NULL). Reads the environment, sets nothing.
 */
enum {
	CHARSIU_ACLIP_TABLE_NONE,       /* no <model>.gguf.aclip */
	CHARSIU_ACLIP_TABLE_BAD,        /* not a charsiu step table */
	CHARSIU_ACLIP_TABLE_OTHER,      /* recorded on another gguf (size/md5) */
	CHARSIU_ACLIP_TABLE_MATCH,      /* recorded on this gguf */
};
struct charsiu_r88_w4 {
	int w4;                 /* 1 int4 (W4A8), 0 int8 (w8a8), -1 not decided */
	int forced;             /* CHARSIU_NPU3588_W4 set non-zero */
	int table;              /* use the table beside the model */
	const char *model;      /* validated model the md5 names, or NULL */
	const char *int8_layers;/* CHARSIU_NPU_INT8_LAYERS to set, or NULL */
	int selfcal;            /* int4 on this model's own step table (src/aclipcal.c) */
	char why[160];
};
/* src4: the gguf's projections are 4-bit already (q4_0 / q4_1) */
void charsiu_r88_w4_pick(int table, const char *md5, int src4,
			 struct charsiu_r88_w4 *p);
/*
 * The RK3576's CHARSIU_NPU_INT8_LAYERS default: a validated model's own mix
 * (llama.c, model_defaults; NULL when it was validated all int4), k and v in
 * every layer for another gguf (or a NULL md5) of an architecture that was
 * measured (*ours 1: a rule, which the memory plan may drop), else NULL. NULL
 * when the caller set the variable. arch is the gguf's general.architecture.
 * A model that sees pictures gets every layer instead (llama.c, r76_sees).
 */
const char *charsiu_r76_int8_default(const char *md5, const char *arch,
				     int *ours);
/*
 * The eight-bit layers of int4 without a step table on the RK3576, or NULL to
 * use a table: the one beside the model (`table` is a CHARSIU_ACLIP_TABLE_*),
 * except on qwen2, or the model's own with CHARSIU_ACLIP_SELFCAL=1.
 */
const char *charsiu_r76_notable(int table, const char *arch);
/*
 * 0 when the same table's entry for this gguf runs its int8 mix without the
 * activation outlier split (CHARSIU_NPU_ASPLIT=0). 1 leaves it alone: another
 * model, whose split is on, or a caller who set the variable, whose value
 * stands.
 */
int charsiu_r76_asplit_default(const char *md5);
/* 1 when the q4_0, q8_0 and q6_K matvecs take the SDOT kernels: the core has
 * dotprod (HWCAP) and CHARSIU_CPU_SDOT is not 0. Same bits either way. */
int charsiu_cpu_sdot(void);
/* 1 when every CPU is a Cortex-A53 or A55, which issue in order */
int charsiu_cpu_inorder(void);

/*
 * How many prompt tokens the caller is about to feed in, before the first
 * chunk of them. Only CHARSIU_ATTN_NPU=auto reads it, and a caller that never
 * calls this gets the behaviour it had. Call it again, or with 0, when the
 * prompt is done; it is a hint about the NEXT prefill and nothing else.
 */
void llama_prefill_hint(struct llama_state *s, int total);
/* n > 0 while a batched prompt chunk of n rows runs: the pool takes the
 * process's whole mask (CHARSIU_PREFILL_WIDE, CHARSIU_PREFILL_POOL_CPUS) and
 * a tensor staged meanwhile pre-warms its buffers at n; 0 ends it */
void llama_prefill_scope(int n);

int llama_prefill_batch(struct llama_state *s, const struct llama_model *m,
			const int32_t *toks, int n, int pos0);

/*
 * The same chunk with only its first `keep` rows real: the head runs on row
 * keep - 1 and the cache ends at pos0 + keep (llama_cache_truncate), so the
 * n - keep rows after it are padding that widens the chunk to a width the
 * hardware batches well and is never read. keep == n is llama_prefill_batch.
 */
int llama_prefill_batch_keep(struct llama_state *s,
			     const struct llama_model *m, const int32_t *toks,
			     int n, int pos0, int keep);

/*
 * A WHOLE PROMPT, FROM WHEREVER THE CACHE ENDS (src/prompt.c): the chunk
 * widths charsiu_run and charsiu_serve share. llama_prompt_plan picks the
 * widest chunk for n_ids tokens; llama_prompt_read runs them at st->pos in
 * chunks no wider than that, what no chunk takes a token at a time, and
 * returns the last token's logits. The caller has checked that n_ids fit in
 * the context.
 *
 * `stop`, when not NULL, is asked before every chunk and every 32 tokens of
 * the token loop; when it says yes the read returns NULL with pr->stopped set
 * and the cache holding what was read, st->pos tokens of it.
 *
 * CHARSIU_NO_BATCH_PREFILL (any value) is the token loop, the reference.
 */
struct llama_prompt {
	int chunk, even;	/* the plan */
	int done;		/* tokens the batched chunks took */
	int npad;		/* pad rows they carried */
	int stopped;
	int w[6], n[6];		/* the widths that ran, and how often */
	int used;
	int over;		/* more distinct widths than the table holds */
};
void llama_prompt_plan(const struct llama_state *st, const struct llama_model *m,
		       int n_ids, struct llama_prompt *pr);
const float *llama_prompt_read(struct llama_state *st,
			       const struct llama_model *m,
			       const int32_t *ids, int n_ids,
			       int (*stop)(void *), void *arg,
			       struct llama_prompt *pr);

/*
 * Move the end of the cache back to `pos` (never forward): s->pos, and every
 * mark that records how far a mirror of the cache is valid. Use it, and not
 * a bare assignment to s->pos, wherever the cache gives positions back.
 */
void llama_cache_truncate(struct llama_state *s, int pos);

/*
 * Why llama_prefill_batch will refuse this model, as a short phrase, or NULL
 * if it will take it. A caller that falls back should SAY which of the two
 * happened: two runs at the same rate mean nothing without it.
 */
const char *llama_batch_why_not(const struct llama_model *m);

/* One token in, a full logit vector out. `pos` is where it goes in the cache. */
void llama_stages_reset(void);
void llama_stages_report(void);
const float *llama_forward(struct llama_state *s, int32_t token, int pos);

/*
 * One embedding in, a full logit vector out. The same forward pass, entered
 * past the vocabulary lookup: `embd` is n_embd floats, which is what a vision
 * projector produces.
 *
 * NOT SCALED BY embd_scale. That factor belongs to the token embedding table
 * -- gemma multiplies its lookup by sqrt(n_embd) -- and a projector's output is
 * already in the model's own space. UNVERIFIED against a gemma vision model,
 * because the only mmproj this has been run against is llama shaped and has
 * embd_scale 1, where the two readings are indistinguishable.
 */
const float *llama_forward_embd(struct llama_state *s, const float *embd,
				int pos);

/*
 * The batched forward with the output head on EVERY row, for a speculative
 * pass: logits_all is n * n_vocab floats. Advances s->pos by n; the caller
 * rolls it back to what it accepted. -1 if the model is refused, in which case
 * nothing was touched.
 */
int llama_verify_batch(struct llama_state *s, const struct llama_model *m,
		       const int32_t *toks, int n, int pos0, float *logits_all);
/*
 * The same pass for a greedy verifier: best[r] is llama_argmax of what
 * llama_verify_batch would have left in row r, and scratch (n * n_vocab
 * floats) holds nothing a caller may read.
 */
int llama_verify_batch_argmax(struct llama_state *s,
			      const struct llama_model *m, const int32_t *toks,
			      int n, int pos0, float *scratch, int32_t *best);

/*
 * Speculative decoding: k drafted tokens verified in one batched pass. Greedy
 * only, and bit-identical to the plain greedy loop by construction -- the
 * drafts decide how many tokens one weight read yields, never which tokens.
 * The long note over llama_spec_step in llama.c has the argument.
 */
struct llama_spec {
	int k;                  /* drafts a pass, 1..5 (rows are 1 + k, even) */
	int ngram;              /* longest n-gram the lookup tries first */
	int off;                /* the batched forward refused: plain from here */
	int junk;               /* CHARSIU_SPEC_JUNK: drafts are noise (control) */
	uint32_t n_vocab;
	int32_t *hist;          /* everything seen or said, for the lookup */
	int n_hist, cap_hist;
	float *logits_all;      /* (k + 2) rows of n_vocab */
	unsigned long passes, plain, drafted, accepted, committed;
	/*
	 * THE COST POLICY (auto = 1). Whether to speculate, and how many of
	 * the drafts to send, is decided a pass at a time from what this run
	 * has MEASURED: the cost of a plain step, the cost of a pass at each
	 * width, and how often a draft at each position is right. The note
	 * over spec_policy in llama.c has the rule and why it cannot make
	 * decode slower than plain by more than a bounded amount.
	 */
	int autok;              /* 1: the policy decides; 0: always k (forced) */
	double vscale;          /* CHARSIU_SPEC_VERIFY_SCALE, a desk test knob */
	double t_plain;         /* ms, running mean of a plain step */
	int n_tplain;           /* samples seen, the first (cold) discarded */
	double t_ver[3];        /* ms, a pass at width 2, 4, 6 */
	int n_tver[3];
	double reach[5], hit[5];/* decayed counts: draft i tested, and right */
	int32_t sh[5];          /* drafts not sent, checked against greedy */
	int sh_n, sh_i;
	int backoff, backoff_left;
	double ledger;          /* ms saved by speculating since the last stop */
	double tolerate;        /* CHARSIU_SPEC_TOLERATE, plain steps of debt */
	unsigned long n_nodraft, n_gate, n_hold, n_stops, n_probe;
	double ms_spec, ms_plain;
	int n_prompt;            /* history length at the first step */
	/*
	 * SAMPLING (llama_spec_sampling). 0 is greedy, as it always was;
	 * 1 and 2 are the two forms of the lossless rule in src/samplerow.h
	 * (match, residual), drawing from the caller's rng at temp / top_p.
	 */
	int sample;
	float temp, top_p;
	uint64_t *rng;
};
/* k < 0 is the policy with up to -k drafts; k > 0 is forced k */
int  llama_spec_init(struct llama_spec *sp, const struct llama_model *m, int k,
		     int n_ctx);
void llama_spec_free(struct llama_spec *sp);
void llama_spec_push(struct llama_spec *sp, int32_t tok);   /* the prompt */
void llama_spec_reset(struct llama_spec *sp);
/*
 * One pass. `tok` is the last committed token, not yet in the cache. Fills
 * out[] with the tokens greedy decoding would produce next and returns how
 * many (at least 1), or -1 at the end of the context. The caller prints them,
 * then calls again with the LAST of them.
 */
int  llama_spec_step(struct llama_spec *sp, struct llama_state *s,
		     const struct llama_model *m, int32_t tok, int32_t *out,
		     int max_out);
void llama_spec_report(const struct llama_spec *sp, FILE *out);
/*
 * Sample instead of greedy: mode 1 (match) or 2 (residual), at temp / top_p,
 * from *rng -- the plain loop's own seed, so the two share one stream.
 * mode 0 or temp <= 0 is greedy.
 */
void llama_spec_sampling(struct llama_spec *sp, int mode, float temp,
			 float top_p, uint64_t *rng);

/* argmax, which is the only sampler an oracle is allowed. */
/*
 * The clock of the first pinned CPU, in MHz, or 0 where sysfs has none. Read it
 * AFTER the work: at startup ondemand has not seen any and reports idle.
 */
long charsiu_cpu_mhz(void);

int32_t llama_argmax(const float *logits, uint32_t n);

/* Temperature plus top-p, for when a human is reading the output. */
int32_t llama_sample(const float *logits, uint32_t n, float temp, float top_p,
		     uint64_t *rng);

#ifdef __cplusplus
}
#endif

#endif /* CHARSIU_LLM_H */
