// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * THE EIGHT BIT DEVICE'S BATCHED CALLS, ON A DEVICE THAT IS A LOOP.
 *
 * src/npudev.c is included whole and the six calls it makes into the kernel
 * are replaced: a buffer object is calloc, a register stream is the job's own
 * struct, and a submit computes the int32 accumulators from the packed input
 * and weight bytes and writes them where charsiu_acc_index says the DPU does.
 * So it checks the host half only -- which row scale packs and dequantises
 * which row, the offsets, the banks, the first writes -- and says nothing
 * about the silicon.
 *
 * What it is for (r528, r533): a row tiled group on the exact8 device packed
 * and dequantised with the row scales the previous call had left, and
 * Qwen3-0.6B with its int8 mix read ppl 1766.78 for 36.44. Every y here is
 * compared by its bits with the row loop's arithmetic, for groups and single
 * tensors, with rows whose scales are far apart, at widths that tile and
 * widths that do not, in an order that leaves another call's scales behind.
 *
 * And the outlier split (CHARSIU_NPU_ASPLIT): every fifth row has one or two
 * channels a hundred times the rest, as SmolLM2-1.7B's first token does. The
 * reference is npu_matvec, which adds the float half, so a path that forgets
 * it differs; and those rows are held to the unquantised product as well,
 * which only the split passes. With CHARSIU_NPU_ASPLIT=0 that second check
 * must fail, or it checks nothing.
 *
 * AND THE DEVICE HAS ITS OWN VIEW OF MEMORY. Every buffer object has a second
 * copy, poisoned at birth, that changes only where the host cleaned: the whole
 * object in a FINI, whole lines in dc_clean. A task reads its stream, its
 * input and its weights from that copy, so a byte that was packed and not
 * cleaned is a wrong y (CHARSIU_NPU_BIN_CLEAN), and a submit before the
 * barrier is an error. It holds the device to the addresses in its job; what
 * the silicon fetches around them it cannot say.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define charsiu_open        fake_open
#define charsiu_close       fake_close
#define charsiu_bo_alloc    fake_bo_alloc
#define charsiu_bo_free     fake_bo_free
#define charsiu_bo_prep     fake_bo_prep
#define charsiu_bo_poll     fake_bo_poll
#define charsiu_bo_fini     fake_bo_fini
#define charsiu_submit_jobs fake_submit_jobs
#define charsiu_emit_job    fake_emit_job
#define CHARSIU_DC_HOOK
static void dc_clean(const void *p, size_t n) __attribute__((unused));
static void dc_done(void) __attribute__((unused));
#include "../src/npudev.c"

#define NBO 4096
static struct { uint64_t dma; size_t size; uint8_t *map, *dev; } bos[NBO];
static unsigned long dc_open;           /* lines cleaned since the barrier */
static double mb_fini, mb_line;
static unsigned nbo;
static uint64_t next_dma = 0x100000;
static unsigned long jobs_run;

struct charsiu_device *fake_open(const char *path)
{
	(void)path;
	return calloc(1, 64);
}

void fake_close(struct charsiu_device *dev) { free(dev); }

int fake_bo_alloc(struct charsiu_device *dev, size_t size, struct charsiu_bo *bo)
{
	(void)dev;
	if (nbo == NBO)
		return -1;
	size = (size + 4095) & ~(size_t)4095;
	bo->map = aligned_alloc(4096, size);
	memset(bo->map, 0, size);
	bo->size = size;
	bo->handle = nbo + 1;
	bo->dma_address = next_dma;
	next_dma += size + 4096;
	bos[nbo].dma = bo->dma_address;
	bos[nbo].size = size;
	bos[nbo].map = bo->map;
	bos[nbo].dev = malloc(size);
	memset(bos[nbo].dev, 0x5a, size);
	nbo++;
	return 0;
}

void fake_bo_free(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	(void)dev;
	if (!bo || !bo->map)
		return;
	bos[bo->handle - 1].size = 0;
	free(bos[bo->handle - 1].dev);
	free(bo->map);
	bo->map = NULL;
}

int fake_bo_prep(struct charsiu_device *dev, struct charsiu_bo *bo, int64_t t)
{
	(void)dev; (void)bo; (void)t;
	return 0;
}

int fake_bo_poll(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	(void)dev; (void)bo;
	return 0;
}

int fake_bo_fini(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	(void)dev;
	if (bo && bo->map) {
		memcpy(bos[bo->handle - 1].dev, bo->map, bo->size);
		mb_fini += (double)bo->size / 1e6;
	}
	return 0;
}

static void dc_clean(const void *p, size_t n)
{
	uintptr_t a = (uintptr_t)p & ~(uintptr_t)63, end = (uintptr_t)p + n;

	for (unsigned i = 0; i < nbo; i++) {
		uintptr_t b = (uintptr_t)bos[i].map;
		size_t len;

		if (!bos[i].size || a < b || a >= b + bos[i].size)
			continue;
		len = (size_t)((end - a + 63) & ~(uintptr_t)63);
		if (a + len > b + bos[i].size)
			break;
		memcpy(bos[i].dev + (a - b), bos[i].map + (a - b), len);
		mb_line += (double)len / 1e6;
		dc_open++;
		return;
	}
	fprintf(stderr, "exact8_tiles: a clean outside every buffer\n");
	exit(1);
}

static void dc_done(void) { dc_open = 0; }

/* the job, then its own number in every word to a real stream's length, so a
 * stream cleaned short is seen wherever it was cut */
#define NREG 130
size_t fake_emit_job(const struct charsiu_job *job, uint64_t *out, size_t max)
{
	static uint64_t serial;

	if (max < NREG || sizeof(*job) > NREG * 4)
		return 0;
	serial++;
	memcpy(out, job, sizeof(*job));
	for (size_t i = (sizeof(*job) + 7) / 8; i < NREG; i++)
		out[i] = serial;
	return NREG;
}

/* `dev`: as the device sees it, which is what it reads; the host's copy is
 * where its output goes, as if every prep had invalidated */
static uint8_t *at(uint64_t dma, size_t len, int dev)
{
	for (unsigned i = 0; i < nbo; i++)
		if (bos[i].size && dma >= bos[i].dma &&
		    dma + len <= bos[i].dma + bos[i].size)
			return (dev ? bos[i].dev : bos[i].map)
			     + (dma - bos[i].dma);
	fprintf(stderr, "exact8_tiles: a task addresses %llx + %zu, outside "
		"every buffer\n", (unsigned long long)dma, len);
	exit(1);
}

/* where the packer puts weight (n, k): asked of the packer, a digit at a time */
static const uint32_t *weight_map(const struct charsiu_matmul *mm)
{
	static struct { unsigned k, n; uint32_t *ix; } c[16];
	static unsigned nc;
	size_t nw = (size_t)mm->k * mm->n, wb = charsiu_weight_bytes(mm);
	uint8_t *src, *dst;
	uint32_t *id, *ix;

	for (unsigned i = 0; i < nc; i++)
		if (c[i].k == mm->k && c[i].n == mm->n)
			return c[i].ix;
	src = malloc(nw);
	dst = malloc(wb);
	id = calloc(wb, sizeof(*id));
	ix = malloc(nw * sizeof(*ix));
	for (unsigned dig = 0; dig < 4; dig++) {
		for (size_t i = 0; i < nw; i++)
			src[i] = (uint8_t)((((i + 1) >> (8 * dig)) & 0xff) + 0x80);
		memset(dst, 0, wb);
		charsiu_pack_weights_rows(mm, src, dst, 0, mm->n);
		for (size_t b = 0; b < wb; b++)
			id[b] |= (uint32_t)dst[b] << (8 * dig);
	}
	for (size_t b = 0; b < wb; b++)
		if (id[b])
			ix[id[b] - 1] = (uint32_t)b;
	free(src); free(dst); free(id);
	if (nc == 16)
		exit(1);
	c[nc].k = mm->k; c[nc].n = mm->n; c[nc].ix = ix;
	return c[nc++].ix;
}

int fake_submit_jobs(struct charsiu_device *dev, const struct charsiu_joblist *jl,
		     unsigned n)
{
	(void)dev;
	if (dc_open) {
		fprintf(stderr, "exact8_tiles: a submit before the barrier\n");
		exit(1);
	}
	/* the Makefile builds this with every unset local a pattern, not 0 */
	for (unsigned l = 0; l < n; l++)
		if (jl[l].chained) {
			fprintf(stderr, "exact8_tiles: a submit asks for "
				"linked tasks, which no RK3576 driver takes\n");
			exit(1);
		}
	for (unsigned l = 0; l < n; l++)
		for (unsigned i = 0; i < jl[l].task_count; i++) {
			struct charsiu_job j;
			unsigned m, k, nn;
			const int8_t *in, *w;
			const uint32_t *ix;
			const uint64_t *rc;
			int32_t *out;
			size_t atom;

			rc = (const uint64_t *)at(jl[l].tasks[i].regcmd,
						  NREG * 8, 1);
			for (size_t q = (sizeof(j) + 7) / 8; q < NREG; q++)
				if (rc[q] != rc[NREG - 1] ||
				    jl[l].tasks[i].regcmd_count != NREG) {
					fprintf(stderr, "exact8_tiles: a stream "
						"the device sees part of\n");
					exit(1);
				}
			memcpy(&j, rc, sizeof(j));
			m = j.mm.m; k = j.mm.k; nn = j.mm.n;
			if (j.mm.wdtype == CHARSIU_INT4) {
				/* not the arithmetic, a digest: any change of
				 * the packed input changes every output */
				const uint8_t *b = at(j.input_addr,
						      (size_t)m * k * 2, 1);
				float *fo = (float *)at(j.output_addr,
							(size_t)m * nn * 4, 0);
				uint32_t h = 2166136261u;

				for (size_t q = 0; q < (size_t)m * k * 2; q++)
					h = (h ^ b[q]) * 16777619u;
				for (size_t q = 0; q < (size_t)m * nn; q++)
					fo[q] = (float)(h >> 12);
				jobs_run++;
				continue;
			}
			atom = charsiu_feature_atom(CHARSIU_INT8);
			in = (const int8_t *)at(j.input_addr,
					(size_t)m * ((k + atom - 1) / atom) * atom, 1);
			w = (const int8_t *)at(j.weight_addr,
					       charsiu_weight_bytes(&j.mm), 1);
			out = (int32_t *)at(j.output_addr, (size_t)m * nn * 4, 0);
			ix = weight_map(&j.mm);
			for (unsigned r = 0; r < m; r++)
				for (unsigned c = 0; c < nn; c++) {
					int32_t a = 0;

					for (unsigned q = 0; q < k; q++)
						a += (int32_t)in[(q / atom) * m * atom
								 + r * atom + q % atom]
						   * w[ix[(size_t)c * k + q]];
					out[charsiu_acc_index(r, c, m, 0)] = a;
				}
			jobs_run++;
		}
	return 0;
}

static uint32_t rng = 1;
static uint32_t rnd(void) { return rng = rng * 1664525u + 1013904223u; }

static void make_tensor(struct npu_tensor *t, unsigned k, unsigned n,
			const char *name)
{
	memset(t, 0, sizeof(*t));
	t->k = k;
	t->n = n;
	t->q = malloc((size_t)k * n);
	t->scale = malloc(n * sizeof(*t->scale));
	t->wsum = calloc(n, sizeof(*t->wsum));
	snprintf(t->name, sizeof(t->name), "%s", name);
	for (unsigned r = 0; r < n; r++) {
		t->scale[r] = 0.001f * (float)(1 + (rnd() >> 20) % 97);
		for (unsigned c = 0; c < k; c++) {
			t->q[(size_t)r * k + c] = (int8_t)((int)((rnd() >> 16) % 255) - 127);
			t->wsum[r] += t->q[(size_t)r * k + c];
		}
	}
}

/* rows whose scales differ by up to three orders: a borrowed scale shows */
static void make_x(float *X, unsigned m, unsigned k)
{
	for (unsigned r = 0; r < m; r++) {
		float s = 0.01f * (float)(1 + (rnd() >> 12) % 1000);
		float *x = X + (size_t)r * k;

		for (unsigned c = 0; c < k; c++)
			x[c] = s * ((float)(rnd() >> 8) / 8388608.0f - 1.0f);
		if (r % 5 == 1)
			x[(r * 37 + 11) % k] = 100.0f * s;
		if (r % 10 == 6)
			x[k - 1 - r % 7] = -140.0f * s;
	}
}

static unsigned long nsplit, nrough;

/* row x as llama.c's matvec would quantise it */
static void act_of(struct charsiu_act *a, const struct npu_tensor *t,
		   const float *x)
{
	a->f = x;
	a->n = (int)t->k;
	a->nb = (int)((t->k + 31) / 32);
	a->npu_ok = 1;
	a->osplit = npu_osplit_on();
	a->q1_valid = 0;
	charsiu_act_q1(a);
}

/* one row against npu_matvec by its bits; a split row against the float
 * product too */
static unsigned check_row(const struct npu_tensor *t, struct charsiu_act *a,
			  const float *x, int outlier, const float *y)
{
	float *ref = malloc(t->n * sizeof(*ref));
	unsigned bad = 0;
	double se = 0.0, sy = 0.0;

	act_of(a, t, x);
	npu_matvec(t, a, ref, 0, t->n);
	for (unsigned o = 0; o < t->n; o++)
		bad += memcmp(ref + o, y + o, sizeof(*y)) != 0;
	nsplit += a->no > 0;
	for (unsigned o = 0; outlier && o < t->n; o++) {
		double v = 0.0;

		for (unsigned c = 0; c < t->k; c++)
			v += (double)x[c] * t->q[(size_t)o * t->k + c];
		v *= t->scale[o];
		se += (y[o] - v) * (y[o] - v);
		sy += v * v;
	}
	/* one channel is at most sqrt(K) times the RMS it is part of, so at K
	 * 1024 the threshold of 32 never takes one out */
	nrough += outlier && t->k > 1024 && se > 0.02 * 0.02 * sy;
	free(ref);
	return bad;
}

static unsigned check(const struct npu_tensor *t, struct charsiu_act *a,
		      const float *X, unsigned m, const float *Y)
{
	unsigned bad = 0;

	for (unsigned r = 0; r < m; r++)
		bad += check_row(t, a, X + (size_t)r * t->k,
				 r % 5 == 1 || r % 10 == 6,
				 Y + (size_t)r * t->n);
	return bad;
}

static void make_w4(struct npu_tensor *t, unsigned k, unsigned n,
		    const char *name)
{
	make_tensor(t, k, n, name);
	t->packed = 1;          /* two codes a byte: the first half of q */
}

/*
 * A FOLLOWER AFTER A LEADER ON THE OTHER DEVICE. One X buffer, as llama.c
 * keeps one for a layer's normed input: an int4 tensor packs its first
 * contents, the contents change, the int8 tensor leads, and the int4 ones
 * follow with "same input". They must answer as they do on their own.
 */
static unsigned across_widths(unsigned k, unsigned m)
{
	struct npu_tensor t[4];
	struct charsiu_npu *g;
	float *X = malloc((size_t)m * k * sizeof(*X));
	float *Y[4], *ref = malloc((size_t)m * 256 * sizeof(*ref));
	int id[4];
	unsigned bad = 0;

	setenv("CHARSIU_NPU_INT8_LAYERS", "0:attn_q", 1);
	g = charsiu_npu_open_mode(k, 16384, 8, 1);
	if (!g || !g->alt) {
		printf("across the widths: no int8 device\n");
		return 1;
	}
	make_w4(&t[0], k, 256, "blk.0.ffn_up.weight");
	make_tensor(&t[1], k, 256, "blk.0.attn_q.weight");
	make_w4(&t[2], k, 128, "blk.0.attn_k.weight");
	make_w4(&t[3], k, 128, "blk.0.attn_v.weight");
	for (unsigned i = 0; i < 4; i++) {
		id[i] = charsiu_npu_add(g, &t[i]);
		Y[i] = malloc((size_t)m * 256 * sizeof(float));
		if (id[i] < 0) {
			printf("across the widths: %s not staged\n", t[i].name);
			return 1;
		}
	}
	for (unsigned way = 0; way < 3; way++) {
		make_x(X, m, k);
		bad += charsiu_npu_matmul(g, id[0], X, m, Y[0]) != 0;
		make_x(X, m, k);
		if (way == 0)           /* q leads on the int8 device */
			bad += charsiu_npu_matmul_defer(g, id[1], X, m, Y[1]) != 0;
		else if (way == 1)
			bad += charsiu_npu_matmul(g, id[1], X, m, Y[1]) != 0;
		else                    /* q leads on the CPU */
			charsiu_npu_new_input(g);
		bad += charsiu_npu_matmul_same_defer(g, id[2], X, m, Y[2]) != 0;
		bad += charsiu_npu_matmul_same(g, id[3], X, m, Y[3]) != 0;
		bad += charsiu_npu_flush(g) != 0;
		for (unsigned i = 2; i < 4; i++) {
			bad += charsiu_npu_matmul(g, id[i], X, m, ref) != 0;
			bad += memcmp(ref, Y[i], (size_t)m * t[i].n * 4) != 0;
		}
	}
	if (bad)
		printf("across the widths, k %u m %u: %u wrong\n", k, m, bad);
	charsiu_npu_close(g);
	unsetenv("CHARSIU_NPU_INT8_LAYERS");
	return bad != 0;
}

int main(void)
{
	/* 160 is a prompt chunk and tiles in three, 148 r533's last chunk, 76
	 * the narrowest that tiles, 74 does not (and goes first, so there are
	 * scales to borrow), 6 is a verify pass's bank */
	static const unsigned MS[] = { 74, 160, 148, 6, 160, 74, 76, 80, 160 };
	/* 1000 and 2600 end inside a feature atom */
	static const unsigned KS[] = { 1024, 4096, 1000, 2600 };
	unsigned fail = 0, cells = 0;

	setenv("CHARSIU_NPU_KMAX", "1024", 0);
	/* tiles run only where both cores may compute at once, which npudev.c
	 * reads off the NPU's rail and clock; a machine without them
	 * serialises the cores and would test no tile */
	setenv("CHARSIU_NPU_BATCH_PARALLEL", "1", 0);
	for (unsigned ik = 0; ik < sizeof(KS) / sizeof(*KS); ik++) {
		unsigned k = KS[ik];
		struct npu_tensor t[3];
		struct charsiu_npu *g = charsiu_npu_open_mode(k, 16384, 8, 0);
		float *X = malloc((size_t)160 * k * sizeof(*X)), *Y[3];
		int id[3];
		struct charsiu_act a;

		if (!g) {
			fprintf(stderr, "exact8_tiles: no device\n");
			return 1;
		}
		memset(&a, 0, sizeof(a));
		if (charsiu_act_alloc(&a, (int)k))
			return 1;
		g->exact8 = 1;          /* what the int4 device's open does */
		g->readfuse = 0;
		make_tensor(&t[0], k, 256, "q");
		make_tensor(&t[1], k, 128, "k");
		make_tensor(&t[2], k, 128, "v");
		for (unsigned i = 0; i < 3; i++) {
			id[i] = charsiu_npu_add(g, &t[i]);
			Y[i] = malloc((size_t)160 * t[i].n * sizeof(float));
			if (id[i] < 0) {
				fprintf(stderr, "exact8_tiles: not staged\n");
				return 1;
			}
		}
		for (unsigned im = 0; im < sizeof(MS) / sizeof(*MS); im++) {
			unsigned m = MS[im], bad;

			make_x(X, m, k);
			for (unsigned i = 0; i < 3; i++)
				memset(Y[i], 0x7f, (size_t)m * t[i].n * 4);
			if (charsiu_npu_matmul_group(g, id, 3, X, m, Y)) {
				printf("k %u m %u: the group was refused\n", k, m);
				fail++;
				continue;
			}
			bad = check(&t[0], &a, X, m, Y[0]) + check(&t[1], &a, X, m, Y[1])
			    + check(&t[2], &a, X, m, Y[2]);
			if (bad)
				printf("k %u m %u group: %u of %u wrong\n", k, m,
				       bad, m * 512);
			fail += bad != 0;
			cells++;
			make_x(X, m, k);
			memset(Y[0], 0x7f, (size_t)m * t[0].n * 4);
			if (charsiu_npu_matmul(g, id[0], X, m, Y[0]) ||
			    (bad = check(&t[0], &a, X, m, Y[0]))) {
				printf("k %u m %u single: wrong or refused\n", k, m);
				fail++;
			}
			cells++;
			/* the token loop, the group and one tensor alone */
			for (unsigned r = 0; r < 7 && r < m; r++) {
				const float *x = X + (size_t)r * k;
				int out = r % 5 == 1 || r % 10 == 6;
				float *ys[3] = { Y[0], Y[1], Y[2] };

				act_of(&a, &t[0], x);
				bad = charsiu_npu_matvec_group(g, id, 3, &a, ys) != 0;
				for (unsigned i = 0; i < 3 && !bad; i++)
					bad += check_row(&t[i], &a, x, out, Y[i]);
				act_of(&a, &t[1], x);
				memset(Y[1], 0x7f, t[1].n * 4);
				bad += charsiu_npu_matvec(g, id[1], &a, Y[1]) != 0;
				bad += check_row(&t[1], &a, x, out, Y[1]);
				if (bad)
					printf("k %u row %u of the token loop: "
					       "%u wrong\n", k, r, bad);
				fail += bad != 0;
				cells += 2;
			}
		}
		if (mtile_n() > 1 && !g->btile_calls) {
			printf("k %u: nothing was tiled, so the tiles were not "
			       "tested\n", k);
			fail++;
		}
		charsiu_npu_close(g);
	}
	fail += across_widths(1152, 64);        /* gemma-3-1b's K */
	fail += across_widths(1024, 74);
	cells += 2;
	if (npu_osplit_on() ? !nsplit || nrough : nsplit || !nrough) {
		printf("exact8_tiles: outlier split %s, %lu rows split and "
		       "%lu far from the float product\n",
		       npu_osplit_on() ? "on" : "off", nsplit, nrough);
		fail++;
	}
	printf("exact8_tiles: %.1f MB cleaned by object, %.1f by line\n",
	       mb_fini, mb_line);
	printf("exact8_tiles: %u calls, %lu tasks, %u wrong\n", cells, jobs_run,
	       fail);
	return fail != 0;
}
