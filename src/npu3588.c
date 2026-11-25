// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The RK3588 w8a8 backend. include/charsiu_npu3588.h says what it computes
 * and what it refuses; this file is how.
 *
 * NOTHING HERE IS SHARED WITH THE RK3576 PATH. npudev.c is not called and not
 * changed: the RK3576 stream, its coefficient buffers, its int4 and its two
 * cores stay where they are. What this shares is the arithmetic around the
 * dot product -- npu_tensor_build's weights, charsiu_act_q1's activation and
 * npu_matvec's dequant -- because that is what makes the CPU reference an
 * oracle for it.
 *
 * ONE CORE, ONE FD. Every task of a call is in one job, so rocket runs them in
 * order on whichever core takes the job, and one wait on the output covers
 * them all.
 *
 * THE THREE-CORE SWITCH, LATER. RK3588 has three cores with an IOMMU each and
 * rocket gives every fd its own domain. The step after a board pass is
 * NPU3588_CORES = 3: open three fds, pack each tensor's weights into a buffer
 * on each fd (an IOVA is per fd), split the task list of a call by tile into
 * three jobs, one per fd, submit all three, then wait on all three outputs.
 * The tile list is already independent per tile (disjoint output ranges, the
 * same input), so nothing in the arithmetic moves. Everything that would be
 * per core is in struct r88_core for that reason. Until one core is exact on
 * the board, the count stays 1.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_rk3588.h"
#include "charsiu_npu3588.h"

#define NPU3588_CORES 1

#define ALIGN_UP(v, a) (((v) + (a) - 1) / (a) * (a))

/* one task's stream: 126 words today, room for 128 */
#define TASK_WORDS 128
#define TASK_BYTES (TASK_WORDS * 8)

/* rocket-userspace allocates a bank of margin past an int32 cube */
#define OUT_MARGIN 32768
#define IN_MARGIN  4096

/* two seconds, then the backend is off for the rest of the process */
#define WAIT_NS 2000000000LL

struct r88_ent {
	const struct npu_tensor *t;
	int state;               /* 1 packed, -1 refused */
	unsigned n, np, k, ks;   /* np: n to 32; ks: K slices */
	struct charsiu_bo w;     /* every slice, slice s at woff(s) */
};

#ifdef CHARSIU_RK3588_SIM
struct simbo {
	uint32_t handle;
	uint64_t iova;
	size_t size;
	void *map;
};
#endif

struct r88_core {
	struct charsiu_device *dev;          /* NULL in the simulator */
	struct charsiu_bo in, out, reg;      /* scratch, grown, never shrunk */
};

struct npu3588 {
	int sim, dead;
	struct r88_core core[NPU3588_CORES];
	struct r88_ent *e;
	unsigned ne, cape, last;
	struct charsiu_task *tasks;
	unsigned taskcap;
	uint8_t *abuf;                       /* NPU3588_MMAX x KSLICE, biased */
	int8_t *q1;                          /* matmul: rows of q1 */
	size_t q1cap;
	float *d1;
	int32_t *acc;                        /* MMAX x np */
	size_t acccap;
	unsigned long calls, rows, ntasks, refused, packed;
	double dev_ms;
#ifdef CHARSIU_RK3588_SIM
	struct simbo *sb;
	unsigned nsb, capsb;
	uint64_t next_iova;
	uint32_t next_handle;
#endif
};

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* ---- the device, or the simulator ---------------------------------------- */

#ifdef CHARSIU_RK3588_SIM
static struct simbo *sim_find(struct npu3588 *r, uint64_t iova, size_t len)
{
	for (unsigned i = 0; i < r->nsb; i++)
		if (iova >= r->sb[i].iova && iova + len <= r->sb[i].iova + r->sb[i].size)
			return &r->sb[i];
	return NULL;
}

struct sim_job {
	struct npu3588 *r;
	const struct charsiu_joblist *job;
};

static int in_list(const uint32_t *h, unsigned n, uint32_t want)
{
	for (unsigned i = 0; i < n; i++)
		if (h[i] == want)
			return 1;
	return 0;
}

/* a range the job may touch: inside one buffer, and that buffer listed */
static void *sim_resolve(void *ctx, uint32_t iova, size_t len, int write)
{
	struct sim_job *sj = ctx;
	struct simbo *b = sim_find(sj->r, iova, len);

	if (!b)
		return NULL;
	if (write ? !in_list(sj->job->out_handles, sj->job->out_count, b->handle)
		  : !in_list(sj->job->in_handles, sj->job->in_count, b->handle) &&
		    !in_list(sj->job->out_handles, sj->job->out_count, b->handle))
		return NULL;
	return (uint8_t *)b->map + (iova - b->iova);
}
#endif

static int hw_alloc(struct npu3588 *r, struct r88_core *c, size_t size,
		    struct charsiu_bo *bo)
{
	memset(bo, 0, sizeof(*bo));
#ifdef CHARSIU_RK3588_SIM
	if (r->sim) {
		/* 64 KiB apart, so a read past one buffer is not inside the next */
		size_t span = ALIGN_UP(size, 65536) + 65536;
		struct simbo *sb;

		(void)c;
		if (r->next_iova + span > (1ull << 32))
			return -1;
		if (r->nsb == r->capsb) {
			unsigned cap = r->capsb ? r->capsb * 2 : 64;
			struct simbo *nb = realloc(r->sb, cap * sizeof(*nb));

			if (!nb)
				return -1;
			r->sb = nb;
			r->capsb = cap;
		}
		sb = &r->sb[r->nsb];
		sb->map = calloc(1, ALIGN_UP(size, 4096));
		if (!sb->map)
			return -1;
		sb->handle = ++r->next_handle;
		sb->iova = r->next_iova;
		sb->size = size;
		r->next_iova += span;
		r->nsb++;
		bo->handle = sb->handle;
		bo->dma_address = sb->iova;
		bo->size = size;
		bo->map = sb->map;
		return 0;
	}
#endif
	(void)r;
	if (charsiu_bo_alloc(c->dev, size, bo))
		return -1;
	/* every address in the stream is 32 bits */
	if (bo->dma_address + size > (1ull << 32)) {
		charsiu_bo_free(c->dev, bo);
		memset(bo, 0, sizeof(*bo));
		return -1;
	}
	return 0;
}

static void hw_free(struct npu3588 *r, struct r88_core *c, struct charsiu_bo *bo)
{
	if (!bo->handle)
		return;
#ifdef CHARSIU_RK3588_SIM
	if (r->sim) {
		for (unsigned i = 0; i < r->nsb; i++)
			if (r->sb[i].handle == bo->handle) {
				free(r->sb[i].map);
				r->sb[i] = r->sb[--r->nsb];
				break;
			}
		memset(bo, 0, sizeof(*bo));
		return;
	}
#endif
	(void)r;
	charsiu_bo_free(c->dev, bo);
	memset(bo, 0, sizeof(*bo));
}

/* CPU ownership, and for the output the wait for the job */
static int hw_prep(struct npu3588 *r, struct r88_core *c, struct charsiu_bo *bo,
		   int64_t timeout)
{
	if (r->sim)
		return 0;
	return charsiu_bo_prep(c->dev, bo, timeout);
}

static void hw_fini(struct npu3588 *r, struct r88_core *c, struct charsiu_bo *bo)
{
	if (!r->sim)
		charsiu_bo_fini(c->dev, bo);
}

static int hw_submit(struct npu3588 *r, struct r88_core *c,
		     const struct charsiu_joblist *job, const char **why)
{
#ifdef CHARSIU_RK3588_SIM
	if (r->sim) {
		struct sim_job sj = { r, job };

		(void)c;
		for (unsigned i = 0; i < job->task_count; i++) {
			const struct charsiu_task *t = &job->tasks[i];
			struct simbo *b = sim_find(r, t->regcmd, (size_t)t->regcmd_count * 8);

			if (!b) {
				*why = "a task's register stream is outside every buffer";
				return -1;
			}
			if (rk3588_sim_task((const uint64_t *)((uint8_t *)b->map +
							       (t->regcmd - b->iova)),
					    t->regcmd_count, sim_resolve, &sj, why))
				return -1;
		}
		return 0;
	}
#endif
	(void)r;
	*why = "the submit failed";
	return charsiu_submit_jobs(c->dev, job, 1);
}

/* ---- open, close --------------------------------------------------------- */

static int env_on(const char *name)
{
	const char *e = getenv(name);

	return e && *e && *e != '0';
}

/* the reason the whole backend stays shut, or NULL */
static const char *env_refuses(void)
{
	if (env_on("CHARSIU_NPU_W4") || env_on("CHARSIU_NPU_W4V"))
		return "int4 (CHARSIU_NPU_W4/W4V) is not on this backend; "
		       "CHARSIU_NPU_W4V=0 runs w8a8";
	if (!env_on("CHARSIU_NPU_QUANT"))
		return "CHARSIU_NPU_QUANT is not set, so no tensor is quantised for it";
	if (env_on("CHARSIU_NO_QACT"))
		return "CHARSIU_NO_QACT leaves the activation unquantised";
	if (charsiu_env_flag("CHARSIU_NPU_A16", 0))
		return "CHARSIU_NPU_A16 is a float activation";
	if (charsiu_env_flag("CHARSIU_NPU_W4_MIDRISE", 0))
		return "CHARSIU_NPU_W4_MIDRISE adds a half step the NPU does not";
	if (getenv("CHARSIU_CALIB"))
		return "CHARSIU_CALIB has to see every activation on the CPU";
	return NULL;
}

struct npu3588 *npu3588_open(void)
{
	const char *why = env_refuses();
	struct npu3588 *r;

	if (why) {
		fprintf(stderr, "charsiu: rk3588 NPU not used -- %s; staying on the CPU\n", why);
		return NULL;
	}
	r = calloc(1, sizeof(*r));
	if (!r)
		return NULL;
	r->abuf = malloc((size_t)NPU3588_MMAX * NPU3588_KSLICE);
	if (!r->abuf) {
		free(r);
		return NULL;
	}
#ifdef CHARSIU_RK3588_SIM
	r->sim = 1;
	r->next_iova = 0x00100000;
	fprintf(stderr, "charsiu: rk3588 NPU SIMULATED on the host (a CHARSIU_RK3588_SIM "
		"build): w8a8, int32 out, K sliced at %u on the host, one job a call; "
		"int4, the fp16 attention mirror and speculation stay on the CPU\n",
		NPU3588_KSLICE);
#else
	for (unsigned i = 0; i < NPU3588_CORES; i++) {
		r->core[i].dev = charsiu_open_rk3588(NULL);
		if (!r->core[i].dev) {
			fprintf(stderr, "charsiu: rk3588 NPU could not be opened; "
				"staying on the CPU\n");
			npu3588_close(r);
			return NULL;
		}
	}
	fprintf(stderr, "charsiu: rk3588 NPU open: w8a8, int32 out, K sliced at %u "
		"on the host, one job a call on %u core; int4, the fp16 attention "
		"mirror and speculation stay on the CPU\n", NPU3588_KSLICE, NPU3588_CORES);
#endif
	return r;
}

void npu3588_close(struct npu3588 *r)
{
	if (!r)
		return;
	for (unsigned i = 0; i < r->ne; i++)
		hw_free(r, &r->core[0], &r->e[i].w);
	for (unsigned c = 0; c < NPU3588_CORES; c++) {
		hw_free(r, &r->core[c], &r->core[c].in);
		hw_free(r, &r->core[c], &r->core[c].out);
		hw_free(r, &r->core[c], &r->core[c].reg);
		if (r->core[c].dev)
			charsiu_close(r->core[c].dev);
	}
#ifdef CHARSIU_RK3588_SIM
	for (unsigned i = 0; i < r->nsb; i++)
		free(r->sb[i].map);
	free(r->sb);
#endif
	free(r->e);
	free(r->tasks);
	free(r->abuf);
	free(r->q1);
	free(r->d1);
	free(r->acc);
	free(r);
}

void npu3588_report(const struct npu3588 *r)
{
	if (!r)
		return;
	fprintf(stderr, "charsiu: rk3588 NPU%s: %lu calls, %lu rows, %lu tasks, "
		"%lu tensors packed, %lu refused to the CPU, %.1f ms on the device%s\n",
		r->sim ? " (simulated)" : "", r->calls, r->rows, r->ntasks,
		r->packed, r->refused, r->dev_ms, r->dead ? ", OFF after a failure" : "");
}

/* ---- the weights --------------------------------------------------------- */

const char *npu3588_refuses(const struct npu_tensor *t)
{
	if (!t || !t->q || !t->scale || !t->n || !t->k)
		return "an empty tensor";
	if (t->packed)
		return "int4 codes";
	if (t->kscale)
		return "a k factor (AWQ)";
	if (t->kgroup && t->kgroup != t->k)
		return "more than one scale a row";
	if (t->n > 0x7fffffffu || t->k > 0xffffu)
		return "a shape the stream cannot express";
	return NULL;
}

static unsigned slice_k0(unsigned s) { return s * NPU3588_KSLICE; }

static unsigned slice_kw(const struct r88_ent *e, unsigned s)
{
	unsigned k0 = slice_k0(s);

	return e->k - k0 < NPU3588_KSLICE ? e->k - k0 : NPU3588_KSLICE;
}

static unsigned slice_kp(const struct r88_ent *e, unsigned s)
{
	return ALIGN_UP(slice_kw(e, s), RK3588_I32_KALIGN);
}

static size_t slice_woff(const struct r88_ent *e, unsigned s)
{
	size_t off = 0;

	for (unsigned i = 0; i < s; i++)
		off += (size_t)e->np * slice_kp(e, i);
	return off;
}

/*
 * Pack once. Slice s holds columns k0 .. k0 + kw of every row, zero padded to
 * kp and N padded to np with zero rows, in rocket-userspace's tile layout. A
 * group of 32 output channels is 32 * kp contiguous bytes there, so a tile of
 * any multiple of 32 channels at n0 is the range starting n0 * kp: which tile
 * width a call picks does not move a byte. rk3588_pack_weights is the packer
 * the layout test holds to rocket-userspace's positions, run a group of 32 at
 * a time so the staging copy is 32 rows and not the tensor.
 */
static int ent_pack(struct npu3588 *r, struct r88_ent *e)
{
	const struct npu_tensor *t = e->t;
	size_t total = 0;
	uint8_t *B;

	e->n = (unsigned)t->n;
	e->k = (unsigned)t->k;
	e->np = ALIGN_UP(e->n, 32u);
	e->ks = (e->k + NPU3588_KSLICE - 1) / NPU3588_KSLICE;
	for (unsigned s = 0; s < e->ks; s++)
		total += (size_t)e->np * slice_kp(e, s);
	B = malloc((size_t)32 * NPU3588_KSLICE);
	if (!B || hw_alloc(r, &r->core[0], total + IN_MARGIN, &e->w)) {
		free(B);
		return -1;
	}
	if (hw_prep(r, &r->core[0], &e->w, WAIT_NS)) {
		free(B);
		hw_free(r, &r->core[0], &e->w);
		return -1;
	}
	memset(e->w.map, 0, e->w.size);
	for (unsigned s = 0; s < e->ks; s++) {
		unsigned k0 = slice_k0(s), kw = slice_kw(e, s), kp = slice_kp(e, s);
		uint8_t *dst = (uint8_t *)e->w.map + slice_woff(e, s);
		struct rk3588_mm mm = { .w = 1, .h = 4, .k = kp, .n = 32, .out_i32 = 1 };

		for (unsigned g = 0; g < e->np; g += 32) {
			for (unsigned o = 0; o < 32; o++) {
				uint8_t *b = B + (size_t)o * kp;
				unsigned row = g + o;

				if (row < e->n) {
					const int8_t *q = t->q + (size_t)row * e->k + k0;

					for (unsigned c = 0; c < kw; c++)
						b[c] = (uint8_t)(q[c] + 0x80);
					memset(b + kw, 0x80, kp - kw);
				} else {
					memset(b, 0x80, kp);
				}
			}
			rk3588_pack_weights(&mm, B, dst + (size_t)g * kp);
		}
	}
	hw_fini(r, &r->core[0], &e->w);
	free(B);
	r->packed++;
	return 0;
}

static struct r88_ent *ent_get(struct npu3588 *r, const struct npu_tensor *t)
{
	struct r88_ent *e;
	const char *why;

	if (r->last < r->ne && r->e[r->last].t == t)
		e = &r->e[r->last];
	else {
		e = NULL;
		for (unsigned i = 0; i < r->ne; i++)
			if (r->e[i].t == t) {
				e = &r->e[i];
				r->last = i;
				break;
			}
	}
	if (!e) {
		if (r->ne == r->cape) {
			unsigned cap = r->cape ? r->cape * 2 : 256;
			struct r88_ent *ne = realloc(r->e, cap * sizeof(*ne));

			if (!ne)
				return NULL;
			r->e = ne;
			r->cape = cap;
		}
		e = &r->e[r->ne];
		memset(e, 0, sizeof(*e));
		e->t = t;
		r->last = r->ne++;
		why = npu3588_refuses(t);
		if (!why && ent_pack(r, e))
			why = "its weights would not fit a buffer";
		e->state = why ? -1 : 1;
		if (why) {
			static int said;

			if (!said++)
				fprintf(stderr, "charsiu: %s stays on the CPU on the rk3588 -- "
					"%s (said once)\n", t->name, why);
		}
	}
	return e->state > 0 ? e : NULL;
}

/* ---- one job ------------------------------------------------------------- */

static int grow(struct npu3588 *r, struct r88_core *c, struct charsiu_bo *bo, size_t need)
{
	if (bo->handle && bo->size >= need)
		return 0;
	hw_free(r, c, bo);
	return hw_alloc(r, c, need + need / 4, bo);
}

/* the slice-s problem of an mp row call, addresses not yet set */
static struct rk3588_mm slice_mm(const struct r88_ent *e, unsigned s, unsigned mp)
{
	struct rk3588_mm mm = {
		.w = 1, .h = mp, .k = slice_kp(e, s), .n = e->np,
		.out_i32 = 1, .in_slack = 1,
	};

	return mm;
}

/*
 * m rows of q1 (stride bytes apart, m <= NPU3588_MMAX) through one tensor: one
 * job, every slice and every tile a task, the int32 sum of the slices in
 * r->acc as m x np. 0 on success.
 */
static int run_job(struct npu3588 *r, struct r88_ent *e, const int8_t *q1,
		   size_t stride, unsigned m)
{
	struct r88_core *c = &r->core[0];
	unsigned mp = ALIGN_UP(m, 4u), ntask = 0;
	size_t in_need = 0, out_slice = (size_t)mp * e->np * 4, inoff[64];
	uint32_t ins[2], outs[1];
	struct charsiu_joblist job;
	const char *why = NULL;
	double t0;

	if (e->ks > 64)
		return -1;
	for (unsigned s = 0; s < e->ks; s++) {
		struct rk3588_mm mm = slice_mm(e, s, mp);
		unsigned nt = rk3588_max_tile_n(&mm);

		if (!nt)
			return -1;
		inoff[s] = in_need;
		in_need += ALIGN_UP(rk3588_input_bytes(&mm), 256);
		ntask += (e->np + nt - 1) / nt;
	}
	if (ntask > r->taskcap) {
		struct charsiu_task *nt = realloc(r->tasks, ntask * sizeof(*nt));

		if (!nt)
			return -1;
		r->tasks = nt;
		r->taskcap = ntask;
	}
	if (grow(r, c, &c->in, in_need + IN_MARGIN) ||
	    grow(r, c, &c->out, out_slice * e->ks + OUT_MARGIN) ||
	    grow(r, c, &c->reg, (size_t)ntask * TASK_BYTES))
		return -1;

	/* the input: each slice's columns, biased, M padded with zero rows */
	if (hw_prep(r, c, &c->in, WAIT_NS) || hw_prep(r, c, &c->reg, WAIT_NS))
		return -1;
	ntask = 0;
	for (unsigned s = 0; s < e->ks; s++) {
		struct rk3588_mm mm = slice_mm(e, s, mp);
		unsigned k0 = slice_k0(s), kw = slice_kw(e, s), kp = mm.k;
		unsigned nt = rk3588_max_tile_n(&mm);

		for (unsigned y = 0; y < mp; y++) {
			uint8_t *a = r->abuf + (size_t)y * kp;

			if (y < m) {
				const int8_t *q = q1 + (size_t)y * stride + k0;

				for (unsigned i = 0; i < kw; i++)
					a[i] = (uint8_t)(q[i] + 0x80);
				memset(a + kw, 0x80, kp - kw);
			} else {
				memset(a, 0x80, kp);
			}
		}
		mm.input_addr = (uint32_t)(c->in.dma_address + inoff[s]);
		mm.weight_addr = (uint32_t)(e->w.dma_address + slice_woff(e, s));
		mm.output_addr = (uint32_t)(c->out.dma_address + out_slice * s);
		rk3588_pack_input(&mm, r->abuf, (uint8_t *)c->in.map + inoff[s]);

		for (unsigned n0 = 0; n0 < e->np; n0 += nt) {
			struct rk3588_tile tile = {
				.n0 = n0, .n = e->np - n0 < nt ? e->np - n0 : nt,
				.woff = (size_t)n0 * kp,
			};
			struct rk3588_mm sub;
			size_t nw;

			rk3588_tile_mm(&mm, &tile, &sub);
			nw = rk3588_emit_matmul(&sub, (uint64_t *)((uint8_t *)c->reg.map +
								  (size_t)ntask * TASK_BYTES),
						TASK_WORDS);
			if (!nw) {
				hw_fini(r, c, &c->reg);
				hw_fini(r, c, &c->in);
				return -1;
			}
			r->tasks[ntask].regcmd = (uint32_t)(c->reg.dma_address +
							    (size_t)ntask * TASK_BYTES);
			r->tasks[ntask].regcmd_count = (uint32_t)nw;
			ntask++;
		}
	}
	hw_fini(r, c, &c->reg);
	hw_fini(r, c, &c->in);

	ins[0] = c->in.handle;
	ins[1] = e->w.handle;
	outs[0] = c->out.handle;
	job.tasks = r->tasks;
	job.task_count = ntask;
	job.in_handles = ins;
	job.in_count = 2;
	job.out_handles = outs;
	job.out_count = 1;

	t0 = now_ms();
	if (hw_submit(r, c, &job, &why) || hw_prep(r, c, &c->out, WAIT_NS)) {
		/*
		 * A WAIT THAT TIMES OUT DOES NOT FALL THROUGH, and it does not
		 * retry either: the backend is off from here and every
		 * projection takes the CPU. On the RK3576 a resubmit loop after
		 * a timeout wedged the board until it was power cycled.
		 */
		r->dead = 1;
		fprintf(stderr, "charsiu: rk3588 NPU job of %u tasks on %s failed (%s); "
			"the NPU is off for the rest of this run, everything is on the CPU\n",
			ntask, e->t->name, why ? why : "the wait for the output timed out");
		return -1;
	}
	r->dev_ms += now_ms() - t0;
	r->ntasks += ntask;

	/* the slices summed in slice order; an int32 sum is exact in any order */
	{
		const int32_t *raw = c->out.map;
		size_t need = (size_t)m * e->np;

		if (need > r->acccap) {
			int32_t *na = realloc(r->acc, need * sizeof(*na));

			if (!na) {
				hw_fini(r, c, &c->out);
				return -1;
			}
			r->acc = na;
			r->acccap = need;
		}
		for (unsigned y = 0; y < m; y++)
			for (unsigned o = 0; o < e->n; o++) {
				size_t at = ((size_t)(o / 4) * mp + y) * 4 + o % 4;
				int64_t sum = 0;

				for (unsigned s = 0; s < e->ks; s++)
					sum += raw[out_slice / 4 * s + at];
				r->acc[(size_t)y * e->np + o] = (int32_t)sum;
			}
	}
	hw_fini(r, c, &c->out);
	return 0;
}

/*
 * npu_matvec's dequant for int8 with one scale a row, expression for
 * expression: acc starts at 0.0 and takes part * scale, y is acc * ad in
 * double, then float.
 */
static void dequant_row(const struct r88_ent *e, const int32_t *dot, float ad, float *y)
{
	const struct npu_tensor *t = e->t;

	for (unsigned o = 0; o < e->n; o++) {
		double acc = 0.0;
		double part = (double)dot[o];

		acc += part * t->scale[o];
		y[o] = (float)(acc * ad);
	}
}

int npu3588_matvec(struct npu3588 *r, const struct npu_tensor *t,
		   const struct charsiu_act *a, float *y)
{
	struct r88_ent *e;

	if (!r || r->dead || !a || !a->q1_valid)
		return -1;
	e = ent_get(r, t);
	if (!e || a->n != (int)e->k) {
		r->refused++;
		return -1;
	}
	if (run_job(r, e, a->q1, 0, 1)) {
		r->refused++;
		return -1;
	}
	dequant_row(e, r->acc, a->d1, y);
	r->calls++;
	r->rows++;
	return 0;
}

int npu3588_matmul(struct npu3588 *r, const struct npu_tensor *t,
		   const float *X, unsigned m, float *Y)
{
	struct r88_ent *e;
	size_t stride;

	if (!r || r->dead || !m)
		return -1;
	e = ent_get(r, t);
	if (!e) {
		r->refused++;
		return -1;
	}
	/* charsiu_act_q1 writes nb * 32 codes a row */
	stride = ALIGN_UP((size_t)e->k, 32);
	if ((size_t)NPU3588_MMAX * stride > r->q1cap) {
		int8_t *nq = realloc(r->q1, (size_t)NPU3588_MMAX * stride);
		float *nd = realloc(r->d1, NPU3588_MMAX * sizeof(*nd));

		if (nq) r->q1 = nq;
		if (nd) r->d1 = nd;
		if (!nq || !nd) {
			r->refused++;
			return -1;
		}
		r->q1cap = (size_t)NPU3588_MMAX * stride;
	}
	/*
	 * All of it or none of it: a chunk that fails leaves Y to the caller,
	 * whose fallback recomputes every row, so a half-written Y is never
	 * read as an answer.
	 */
	for (unsigned r0 = 0; r0 < m; r0 += NPU3588_MMAX) {
		unsigned mc = m - r0 < NPU3588_MMAX ? m - r0 : NPU3588_MMAX;

		for (unsigned y = 0; y < mc; y++) {
			/* the row alone, exactly as llama.c's matvec would quantise it */
			struct charsiu_act a;

			memset(&a, 0, sizeof(a));
			a.f = X + (size_t)(r0 + y) * e->k;
			a.n = (int)e->k;
			a.nb = (int)((e->k + 31) / 32);
			a.q1 = r->q1 + (size_t)y * stride;
			a.npu_ok = 1;
			charsiu_act_q1(&a);
			r->d1[y] = a.d1;
		}
		if (run_job(r, e, r->q1, stride, mc)) {
			r->refused++;
			return -1;
		}
		for (unsigned y = 0; y < mc; y++) {
			float *yr = Y + (size_t)(r0 + y) * e->n;

			dequant_row(e, r->acc + (size_t)y * e->np, r->d1[y], yr);
			npu_quantise_output((struct npu_tensor *)t, yr, e->n,
					    npu_out8_mode(), r->d1[y]);
		}
		r->rows += mc;
	}
	r->calls++;
	return 0;
}
