// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * How long does one RK3588 int32 matmul job take, by layout?
 *
 *   rk3588_gemm_bench [--k K] [--n N] [--m M] [--layout L] [--cores C]
 *                     [--reps R] [--slack S] [--kslice KS] [--stream NT]
 *
 *   L   h      M on the height, w = 1 (what the backend runs today)
 *       w      M on the width, h = 1
 *       wh     h = 4, the rest of M on the width; whN: h = N
 *       WxH    exactly w = W, h = H (W * H >= M); 1x1 is decode's
 *              CHARSIU_NPU3588_DECODE_H=1 cube at M = 1
 *
 *   KS  the K slice (default 1024, a multiple of 32), CHARSIU_NPU3588_KSLICE
 *   NT  stream the weights through the CBUF, tasks up to NT channels wide
 *       (rk3588_mm.stream, CHARSIU_NPU3588_STREAM / _STREAM_NT); 0 is off
 *   --kdiag   the K diagonal (CHARSIU_NPU3588_KDIAG): M = 1, --stream on,
 *       K a multiple of the slice; ONE task a core over every slice, the
 *       input ks pixels (pixel s = slice s), the diagonal summed. The pack is
 *       the same per-slice pack as without it.
 *   --mblock MB  M in row blocks of MB (the last one the rest), every block
 *       its own input and output in ONE job a core, as a prompt longer than
 *       NPU3588_MMAX would be; each block's in slack raised so all of them
 *       get the first one's bank split (rk3588_mm.weight_reuse)
 *   --order O  the task order of a blocked job: block (every tile of block
 *       0, then block 1, ...), tile (each tile over every block), snake
 *       (tile, the blocks back and forth so each task shares one operand
 *       with the one before)
 *   --reuse R  none, d (DATA_REUSE), w (WEIGHT_REUSE) or dw: the bit is
 *       set on a task whose operand is the one its predecessor left;
 *       wrong sets WEIGHT_REUSE on every task after the first, which the
 *       simulator must refuse (tests/rk3588_gemm_bench_sim.sh)
 *   --queue Q every timed run submits the same job Q times on every core
 *       before it waits (the last one's output): one job's cost when the
 *       next is already queued, against submit+wait's one at a time. A tiny
 *       shape (--k 32 --n 32 --m 1 --layout 1x1) is the per-round floor.
 *
 * The job is the backend's (src/npu3588.c), built from the same pieces: N
 * padded to 32 and cut into C shares in groups of 32 channels, each share on
 * its own fd (one fd a core, as CHARSIU_NPU3588_CORES); K cut into slices of
 * 1024, each padded to 32; every slice of a share tiled at rk3588_max_tile_n
 * and every tile one task of ONE job a core; the input packed by
 * rk3588_pack_input, the weights by rk3588_pack_weights a group of 32 at a
 * time, the streams by rk3588_tile_mm and rk3588_emit_matmul. M is padded to
 * a multiple of 4 (and of the height), as the backend pads it.
 *
 * WHAT IS TIMED. Everything is packed once. Then, R times, the SAME jobs:
 *   submit+wait  every core's job submitted, then every core's output waited
 *                on (the output's PREP_BO, which is the wait and its sync)
 *   fini out     the output's FINI_BO on every core
 *   prep in/reg  PREP_BO on every core's in and reg, as the backend does
 *                before it writes them; fini in/reg the FINI_BO after
 * The median and the minimum of each, in microseconds. GMAC/s is M * N * K
 * (the logical shape, not the padding) over the median submit+wait.
 *
 * AND A FAST WRONG LAYOUT CANNOT PASS. The first run's int32 output is read
 * back (rk3588_unpack_output_i32 for each slice and share, the slices summed)
 * and must EQUAL the CPU's int32 sum of A x B over the whole K, every cell;
 * it must also carry at least 32 distinct values (half the cells if fewer),
 * and the same output scored against B with its rows rotated by one must
 * come out mostly wrong. A shape that does not pass prints FAIL and no time.
 *
 * In a CHARSIU_RK3588_SIM build (build/rk3588_gemm_bench_sim) the NPU is
 * src/npu3588_sim.c: the exactness check runs, the times mean nothing.
 *
 * One line of results, starting "bench", so a sweep can grep it.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "charsiu.h"
#include "charsiu_rk3588.h"
#include "charsiu_npu3588.h"

#define CORES_MAX   3
#define SLICES_MAX  64u
#define BLOCKS_MAX  8u
#define TASK_WORDS  128
#define TASK_BYTES  (TASK_WORDS * 8)
#define IN_MARGIN   4096
#define OUT_MARGIN  32768
#define WAIT_NS     2000000000LL
#define ALIGN_UP(v, a) (((v) + (a) - 1) / (a) * (a))

/* ---- the device, or the simulator ---------------------------------------- */

#ifdef CHARSIU_RK3588_SIM
struct simbo {
	uint32_t handle;
	uint64_t iova;
	size_t size;
	void *map;
};
#define SIMBO_MAX 8
#endif

struct core {
	struct charsiu_device *dev;
	struct charsiu_bo in, wt, out, reg;
	struct charsiu_task *tasks;
	unsigned ntask;
	uint32_t ins[2], outs[1];
	struct charsiu_joblist job;
	unsigned c0, cn;                      /* this core's output channels */
#ifdef CHARSIU_RK3588_SIM
	struct simbo sb[SIMBO_MAX];
	unsigned nsb;
	uint64_t next_iova;
	const struct charsiu_joblist *pending;
#endif
};

#ifdef CHARSIU_RK3588_SIM
struct sim_job {
	struct core *c;
	const struct charsiu_joblist *job;
};

static int listed(const uint32_t *h, unsigned n, uint32_t want)
{
	for (unsigned i = 0; i < n; i++)
		if (h[i] == want)
			return 1;
	return 0;
}

static struct simbo *sim_find(struct core *c, uint64_t iova, size_t len)
{
	for (unsigned i = 0; i < c->nsb; i++)
		if (iova >= c->sb[i].iova && iova + len <= c->sb[i].iova + c->sb[i].size)
			return &c->sb[i];
	return NULL;
}

static void *sim_resolve(void *ctx, uint32_t iova, size_t len, int write)
{
	struct sim_job *sj = ctx;
	struct simbo *b = sim_find(sj->c, iova, len);

	if (!b)
		return NULL;
	if (write ? !listed(sj->job->out_handles, sj->job->out_count, b->handle)
		  : !listed(sj->job->in_handles, sj->job->in_count, b->handle) &&
		    !listed(sj->job->out_handles, sj->job->out_count, b->handle))
		return NULL;
	return (uint8_t *)b->map + (iova - b->iova);
}
#endif

static int dev_open(struct core *c)
{
#ifdef CHARSIU_RK3588_SIM
	c->next_iova = 0x00100000;
	return 0;
#else
	c->dev = charsiu_open_rk3588(NULL);
	return c->dev ? 0 : -1;
#endif
}

static int dev_alloc(struct core *c, size_t size, struct charsiu_bo *bo)
{
	memset(bo, 0, sizeof(*bo));
#ifdef CHARSIU_RK3588_SIM
	{
		size_t span = ALIGN_UP(size, 65536) + 65536;
		struct simbo *sb;

		if (c->nsb == SIMBO_MAX || c->next_iova + span > (1ull << 32))
			return -1;
		sb = &c->sb[c->nsb];
		sb->map = calloc(1, ALIGN_UP(size, 4096));
		if (!sb->map)
			return -1;
		sb->handle = c->nsb + 1;
		sb->iova = c->next_iova;
		sb->size = size;
		c->next_iova += span;
		c->nsb++;
		bo->handle = sb->handle;
		bo->dma_address = sb->iova;
		bo->size = size;
		bo->map = sb->map;
		return 0;
	}
#else
	if (charsiu_bo_alloc(c->dev, size, bo))
		return -1;
	if (bo->dma_address + size > (1ull << 32))
		return -1;
	return 0;
#endif
}

static int dev_prep(struct core *c, struct charsiu_bo *bo)
{
#ifdef CHARSIU_RK3588_SIM
	(void)c; (void)bo;
	return 0;
#else
	return charsiu_bo_prep(c->dev, bo, WAIT_NS);
#endif
}

static void dev_fini(struct core *c, struct charsiu_bo *bo)
{
#ifdef CHARSIU_RK3588_SIM
	(void)c; (void)bo;
#else
	charsiu_bo_fini(c->dev, bo);
#endif
}

static int dev_submit(struct core *c)
{
#ifdef CHARSIU_RK3588_SIM
	c->pending = &c->job;
	return 0;
#else
	return charsiu_submit_jobs(c->dev, &c->job, 1);
#endif
}

/* the wait, and CPU ownership of the output */
static int dev_wait(struct core *c, const char **why)
{
#ifdef CHARSIU_RK3588_SIM
	const struct charsiu_joblist *job = c->pending;
	struct sim_job sj = { c, job };

	c->pending = NULL;
	if (!job) {
		*why = "no job";
		return -1;
	}
	struct rk3588_sim_cbuf cb = { 0 };

	for (unsigned i = 0; i < job->task_count; i++) {
		const struct charsiu_task *t = &job->tasks[i];
		struct simbo *b = sim_find(c, t->regcmd, (size_t)t->regcmd_count * 8);

		if (!b) {
			*why = "a register stream outside every buffer";
			return -1;
		}
		if (rk3588_sim_reuse((const uint64_t *)((uint8_t *)b->map + (t->regcmd - b->iova)),
				     t->regcmd_count, &cb, why))
			return -1;
		if (rk3588_sim_task((const uint64_t *)((uint8_t *)b->map + (t->regcmd - b->iova)),
				    t->regcmd_count, sim_resolve, &sj, why))
			return -1;
	}
	return 0;
#else
	*why = "the wait for the output timed out";
	return charsiu_bo_prep(c->dev, &c->out, WAIT_NS);
#endif
}

/* ---- the problem --------------------------------------------------------- */

static uint32_t xs = 0x3c6ef372u;

static int8_t rnd8(void)
{
	xs ^= xs << 13;
	xs ^= xs >> 17;
	xs ^= xs << 5;
	return (int8_t)(int)(xs % 256u - 128);
}

static double now_us(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static int cmp_d(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

static int cmp_i(const void *a, const void *b)
{
	int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;

	return x < y ? -1 : x > y;
}

struct stat2 {
	double med, min;
};

static struct stat2 stats(double *t, unsigned n)
{
	struct stat2 s;

	qsort(t, n, sizeof(*t), cmp_d);
	s.med = t[n / 2];
	s.min = t[0];
	return s;
}

static unsigned kslice_g = 1024;

static unsigned slice_kw(unsigned k, unsigned s)
{
	return k - s * kslice_g < kslice_g ? k - s * kslice_g : kslice_g;
}

/* the backend's tile_n: the widest task, a streamed one no wider than nt_cap */
static unsigned tile_width(const struct rk3588_mm *mm, unsigned nt_cap)
{
	unsigned nt = rk3588_max_tile_n(mm);

	if (mm->stream && nt > nt_cap) {
		struct rk3588_mm whole = *mm;
		unsigned nw;

		whole.stream = 0;
		nw = rk3588_max_tile_n(&whole);
		nt = nt_cap > nw ? nt_cap : nw;
	}
	return nt;
}

/* the layout: 0 on success, w and h set, w * h >= m */
static int parse_layout(const char *l, unsigned m, unsigned *w, unsigned *h)
{
	unsigned mp = ALIGN_UP(m, 4u), a, b;
	char x;

	if (!strcmp(l, "h")) {
		*w = 1; *h = mp;
	} else if (!strcmp(l, "w")) {
		*w = mp; *h = 1;
	} else if (!strncmp(l, "wh", 2)) {
		unsigned hh = l[2] ? (unsigned)atoi(l + 2) : 4;

		if (!hh)
			return -1;
		mp = ALIGN_UP(mp, hh);
		*w = mp / hh; *h = hh;
	} else if (sscanf(l, "%u%c%u", &a, &x, &b) == 3 && x == 'x' && a && b &&
		   (size_t)a * b >= m) {
		*w = a; *h = b;
	} else {
		return -1;
	}
	return 0;
}

static void usage(void)
{
	fprintf(stderr, "usage: rk3588_gemm_bench [--k K] [--n N] [--m M] [--layout h|w|wh|whN|WxH]\n"
		"                         [--cores 1-3] [--reps R] [--slack S] [--kslice KS]\n"
		"                         [--stream NT] [--kdiag 0|1] [--queue Q]\n"
		"                         [--mblock MB] [--order block|tile|snake]\n"
		"                         [--reuse none|d|w|dw|wrong]\n");
}

int main(int argc, char **argv)
{
	unsigned k = 1024, n = 1024, m = 64, ncores = 1, reps = 50, slack = 1, snt = 0;
	unsigned kdiag = 0, queue = 1, mblock = 0, nb, bw[BLOCKS_MAX], bh[BLOCKS_MAX];
	unsigned bslack[BLOCKS_MAX][SLICES_MAX], reused = 0, emitted = 0;
	const char *lay = "h", *order = "block", *reuse = "none";
	unsigned w, h, mp, np, ks, kp[SLICES_MAX];
	struct core cores[CORES_MAX];
	size_t inoff[BLOCKS_MAX][SLICES_MAX], in_need = 0, bmp[BLOCKS_MAX];
	int8_t *A, *B;
	int32_t *C, *R;
	double *t_sw, *t_fo, *t_pi, *t_fi;
	unsigned long tasks_all = 0;
	char tl[64] = "";
	int rc = 1;

	for (int i = 1; i < argc; i++) {
		const char *v = i + 1 < argc ? argv[i + 1] : NULL;

		if (!strcmp(argv[i], "--version")) {
			printf("%s\n", CHARSIU_BUILD);
			return 0;
		}
		if (!v) {
			usage();
			return 2;
		}
		if (!strcmp(argv[i], "--k")) k = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--n")) n = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--m")) m = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--cores")) ncores = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--reps")) reps = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--slack")) slack = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--layout")) lay = v;
		else if (!strcmp(argv[i], "--kslice")) kslice_g = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--stream")) snt = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--kdiag")) kdiag = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--queue")) queue = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--mblock")) mblock = (unsigned)atoi(v);
		else if (!strcmp(argv[i], "--order")) order = v;
		else if (!strcmp(argv[i], "--reuse")) reuse = v;
		else {
			usage();
			return 2;
		}
		i++;
	}
	if (!k || !n || !m || ncores < 1 || ncores > CORES_MAX || !reps || !kslice_g ||
	    kslice_g % 32 || kslice_g > 16384 || snt % 32 || snt > RK3588_STREAM_NMAX ||
	    !queue || queue > 64 ||
	    parse_layout(lay, m, &w, &h)) {
		usage();
		return 2;
	}
	if (!mblock || mblock >= m)
		mblock = m;
	nb = (m + mblock - 1) / mblock;
	if (nb > BLOCKS_MAX || (nb > 1 && kdiag) ||
	    (strcmp(order, "block") && strcmp(order, "tile") && strcmp(order, "snake")) ||
	    (strcmp(reuse, "none") && strcmp(reuse, "d") && strcmp(reuse, "w") &&
	     strcmp(reuse, "dw") && strcmp(reuse, "wrong"))) {
		usage();
		return 2;
	}
	for (unsigned b = 0; b < nb; b++) {
		unsigned rows = m - b * mblock < mblock ? m - b * mblock : mblock;

		if (parse_layout(lay, rows, &bw[b], &bh[b])) {
			usage();
			return 2;
		}
		bmp[b] = (size_t)bw[b] * bh[b];
	}
	/* block 0's layout is the one printed; it is the largest */
	w = bw[0];
	h = bh[0];
	mp = w * h;
	np = ALIGN_UP(n, 32u);
	ks = (k + kslice_g - 1) / kslice_g;
	if (kdiag && (m != 1 || !snt || k % kslice_g || ks < 2)) {
		fprintf(stderr, "--kdiag needs --m 1, --stream, and K a multiple of the slice "
			"of at least two slices\n");
		return 2;
	}
	if (ks > SLICES_MAX) {
		fprintf(stderr, "K %u is more than %u slices\n", k, SLICES_MAX);
		return 2;
	}
	for (unsigned s = 0; s < ks; s++)
		kp[s] = ALIGN_UP(slice_kw(k, s), 32u);
	for (unsigned b = 0; b < nb; b++)
		for (unsigned s = 0; s < ks; s++) {
			struct rk3588_mm mm = { .w = bw[b], .h = bh[b], .k = kp[s], .n = np,
						.out_i32 = 1, .in_slack = slack };
			size_t b0 = ((size_t)w * h * kp[s] + 32767) / 32768;
			size_t bb = ((size_t)bw[b] * bh[b] * kp[s] + 32767) / 32768;

			/* the same data banks as block 0, so the weight banks are the same */
			bslack[b][s] = slack + (unsigned)(b0 - bb);
			inoff[b][s] = in_need;
			in_need += ALIGN_UP(rk3588_input_bytes(&mm), 256);
		}

	A = malloc((size_t)m * k);
	B = malloc((size_t)n * k);
	C = calloc((size_t)m * n, sizeof(*C));
	R = malloc((size_t)m * n * sizeof(*R));
	t_sw = malloc(reps * sizeof(double));
	t_fo = malloc(reps * sizeof(double));
	t_pi = malloc(reps * sizeof(double));
	t_fi = malloc(reps * sizeof(double));
	if (!A || !B || !C || !R || !t_sw || !t_fo || !t_pi || !t_fi) {
		fprintf(stderr, "out of memory\n");
		return 1;
	}
	for (size_t i = 0; i < (size_t)m * k; i++) A[i] = rnd8();
	for (size_t i = 0; i < (size_t)n * k; i++) B[i] = rnd8();

	printf("K=%u N=%u M=%u layout %s: w=%u h=%u (M padded to %u), %u core%s, %u slice%s "
	       "of %u, in slack %u, stream %u\n", k, n, m, lay, w, h, mp, ncores,
	       ncores > 1 ? "s" : "", ks, ks > 1 ? "s" : "", kslice_g, slack, snt);

	/* ---- each core: its share, its buffers, its packed weights, its job ---- */
	memset(cores, 0, sizeof(cores));
	for (unsigned c = 0; c < ncores; c++) {
		struct core *co = &cores[c];
		unsigned g = np / 32, a = g * c / ncores, b = g * (c + 1) / ncores;
		size_t wbytes = 0, out_need;
		unsigned nk = 0;

		co->c0 = a * 32;
		co->cn = (b - a) * 32;
		if (dev_open(co)) {
			fprintf(stderr, "no RK3588 NPU: fd %u of %u would not open\n", c + 1, ncores);
			return 1;
		}
		if (!co->cn)
			continue;
		for (unsigned s = 0; s < ks; s++) {
			struct rk3588_mm mm = { .w = w, .h = h, .k = kp[s], .n = co->cn,
						.out_i32 = 1, .in_slack = slack,
						.stream = snt != 0 };
			unsigned nt;

			if (kdiag) {
				mm.w = 1;
				mm.h = ks;
				mm.n = ks * co->cn;
			}
			nt = tile_width(&mm, snt);
			if (kdiag) {
				if (!s)
					nk += (mm.n + nt - 1) / nt;
				wbytes += (size_t)co->cn * kp[s];
				continue;
			}
			if (!nt) {
				printf("bench K=%u N=%u M=%u layout=%s w=%u h=%u cores=%u REFUSED: "
				       "no tile fits the CBUF\n", k, n, m, lay, w, h, ncores);
				return 1;
			}
			nk += (co->cn + nt - 1) / nt * nb;
			wbytes += (size_t)co->cn * kp[s];
		}
		out_need = 0;
		for (unsigned b = 0; b < nb; b++)
			out_need += bmp[b] * co->cn * 4 * ks;
		if (kdiag)
			out_need = (size_t)ks * ks * co->cn * 4;
		if (kdiag && in_need < (size_t)2 * ks * kslice_g)
			in_need = (size_t)2 * ks * kslice_g;
		co->tasks = calloc(nk, sizeof(*co->tasks));
		if (!co->tasks ||
		    dev_alloc(co, in_need + IN_MARGIN, &co->in) ||
		    dev_alloc(co, wbytes + IN_MARGIN, &co->wt) ||
		    dev_alloc(co, out_need + OUT_MARGIN, &co->out) ||
		    dev_alloc(co, (size_t)nk * TASK_BYTES, &co->reg)) {
			fprintf(stderr, "core %u: a buffer would not allocate\n", c);
			return 1;
		}

		/* the weights, a group of 32 channels at a time, as ent_pack */
		{
			uint8_t *G = malloc((size_t)32 * kslice_g);
			size_t woff = 0;

			if (!G || dev_prep(co, &co->wt))
				return 1;
			memset(co->wt.map, 0, co->wt.size);
			for (unsigned s = 0; s < ks; s++) {
				unsigned kw = slice_kw(k, s);
				struct rk3588_mm wm = { .w = 1, .h = 4, .k = kp[s], .n = 32, .out_i32 = 1 };

				for (unsigned gg = 0; gg < co->cn; gg += 32) {
					for (unsigned o = 0; o < 32; o++) {
						uint8_t *bb = G + (size_t)o * kp[s];
						unsigned row = co->c0 + gg + o;

						if (row < n) {
							const int8_t *q = B + (size_t)row * k + s * kslice_g;

							for (unsigned i = 0; i < kw; i++)
								bb[i] = (uint8_t)(q[i] + 0x80);
							memset(bb + kw, 0x80, kp[s] - kw);
						} else {
							memset(bb, 0x80, kp[s]);
						}
					}
					rk3588_pack_weights(&wm, G, (uint8_t *)co->wt.map + woff +
							    (size_t)gg * kp[s]);
				}
				woff += (size_t)co->cn * kp[s];
			}
			dev_fini(co, &co->wt);
			free(G);
		}

		/* the input, every slice, M padded with zero rows */
		{
			uint8_t *Ab = malloc((size_t)mp * kslice_g);

			if (!Ab || dev_prep(co, &co->in))
				return 1;
			memset(co->in.map, 0, co->in.size);
			if (kdiag) {
				/* pixel s of the diagonal cube is slice s of the one row */
				uint8_t *D = malloc((size_t)ks * kslice_g);
				struct rk3588_mm im = { .w = 1, .h = ks, .k = kslice_g, .n = np,
							.out_i32 = 1, .in_slack = slack };

				if (!D)
					return 1;
				for (size_t i = 0; i < (size_t)ks * kslice_g; i++)
					D[i] = (uint8_t)(A[i] + 0x80);
				rk3588_pack_input(&im, D, co->in.map);
				free(D);
			}
			for (unsigned bs = 0; bs < nb * ks && !kdiag; bs++) {
				unsigned b = bs / ks, s = bs % ks;
				unsigned kw = slice_kw(k, s), y0 = b * mblock;
				unsigned rows = m - y0 < mblock ? m - y0 : mblock;
				struct rk3588_mm im = { .w = bw[b], .h = bh[b], .k = kp[s], .n = np,
							.out_i32 = 1, .in_slack = slack };

				for (unsigned y = 0; y < bmp[b]; y++) {
					uint8_t *a8 = Ab + (size_t)y * kp[s];

					if (y < rows) {
						const int8_t *q = A + (size_t)(y0 + y) * k + s * kslice_g;

						for (unsigned i = 0; i < kw; i++)
							a8[i] = (uint8_t)(q[i] + 0x80);
						memset(a8 + kw, 0x80, kp[s] - kw);
					} else {
						memset(a8, 0x80, kp[s]);
					}
				}
				rk3588_pack_input(&im, Ab, (uint8_t *)co->in.map + inoff[b][s]);
			}
			dev_fini(co, &co->in);
			free(Ab);
		}

		/* the streams: slice by slice, tile by tile, one job */
		if (dev_prep(co, &co->reg))
			return 1;
		memset(co->reg.map, 0, co->reg.size);
		{
			size_t woff = 0, boff[BLOCKS_MAX], o = 0;
			int dr = strchr(reuse, 'd') != NULL, wr = strchr(reuse, 'w') != NULL;
			int wrong = !strcmp(reuse, "wrong");
			struct rk3588_mm last = { 0 };
			int have_last = 0;

			for (unsigned b = 0; b < nb; b++) {
				boff[b] = o;
				o += bmp[b] * co->cn * 4 * ks;
			}
			/*
			 * One pass over (block, slice, tile) in the asked order:
			 * block-major is two jobs' tasks back to back; tile and
			 * snake put a tile's blocks next to each other.
			 */
			for (unsigned pass = 0; pass < (order[0] == 'b' ? nb : 1); pass++, woff = 0)
			for (unsigned s = 0; s < (kdiag ? 1 : ks); s++) {
				struct rk3588_mm mm = { .w = w, .h = h, .k = kp[s], .n = co->cn,
							.out_i32 = 1, .in_slack = slack,
							.stream = snt != 0 };
				unsigned nt, ti = 0;

				if (kdiag) {
					mm.w = 1;
					mm.h = ks;
					mm.n = ks * co->cn;
				}
				nt = tile_width(&mm, snt);
				for (unsigned n0 = 0; n0 < mm.n; n0 += nt, ti++)
				for (unsigned bi = 0; bi < (order[0] == 'b' ? 1 : nb); bi++) {
					unsigned b = order[0] == 'b' ? pass :
						     order[0] == 's' && (ti & 1) ? nb - 1 - bi : bi;
					struct rk3588_mm bm = mm;
					struct rk3588_tile tile = {
						.n0 = n0,
						.n = mm.n - n0 < nt ? mm.n - n0 : nt,
						.woff = (size_t)n0 * kp[s],
					};
					struct rk3588_mm sub;
					size_t nw;

					if (!kdiag) {
						bm.w = bw[b];
						bm.h = bh[b];
						bm.in_slack = bslack[b][s];
					}
					bm.input_addr = (uint32_t)(co->in.dma_address +
								   (kdiag ? 0 : inoff[b][s]));
					bm.weight_addr = (uint32_t)(co->wt.dma_address + woff);
					bm.output_addr = (uint32_t)(co->out.dma_address + boff[b] +
								    bmp[b] * co->cn * 4 * s);
					rk3588_tile_mm(&bm, &tile, &sub);
					sub.data_reuse = dr && have_last &&
						sub.input_addr == last.input_addr && sub.k == last.k &&
						sub.w == last.w && sub.h == last.h &&
						sub.in_slack == last.in_slack && sub.stream == last.stream;
					sub.weight_reuse = wr && have_last && !sub.stream &&
						sub.weight_addr == last.weight_addr && sub.k == last.k &&
						sub.n == last.n && !last.stream &&
						(((size_t)sub.w * sub.h * sub.k + 32767) / 32768 + sub.in_slack ==
						 ((size_t)last.w * last.h * last.k + 32767) / 32768 + last.in_slack);
					if (wrong) {
						sub.data_reuse = 0;
						sub.weight_reuse = have_last;
					}
					last = sub;
					have_last = 1;
					reused += sub.data_reuse + sub.weight_reuse;
					emitted++;
					nw = rk3588_emit_matmul(&sub, (uint64_t *)((uint8_t *)co->reg.map +
							       (size_t)co->ntask * TASK_BYTES), TASK_WORDS);
					if (!nw) {
						printf("bench K=%u N=%u M=%u layout=%s w=%u h=%u cores=%u "
						       "REFUSED: the emitter refuses this tile (a field "
						       "would overflow)\n", k, n, m, lay, w, h, ncores);
						return 1;
					}
					co->tasks[co->ntask].regcmd = (uint32_t)(co->reg.dma_address +
							(size_t)co->ntask * TASK_BYTES);
					co->tasks[co->ntask].regcmd_count = (uint32_t)nw;
					co->ntask++;
				}
				woff += (size_t)co->cn * kp[s];
			}
		}
		dev_fini(co, &co->reg);

		/* a pattern, so "the NPU wrote nothing" cannot read as an answer */
		if (dev_prep(co, &co->out))
			return 1;
		memset(co->out.map, 0x5a, co->out.size);
		dev_fini(co, &co->out);

		co->ins[0] = co->in.handle;
		co->ins[1] = co->wt.handle;
		co->outs[0] = co->out.handle;
		co->job.tasks = co->tasks;
		co->job.task_count = co->ntask;
		co->job.in_handles = co->ins;
		co->job.in_count = 2;
		co->job.out_handles = co->outs;
		co->job.out_count = 1;
		tasks_all += co->ntask;
		snprintf(tl + strlen(tl), sizeof(tl) - strlen(tl), "%s%u", c ? "," : "", co->ntask);
	}

	/* ---- the first run, scored --------------------------------------------- */
	for (unsigned c = 0; c < ncores; c++)
		if (cores[c].cn && dev_submit(&cores[c])) {
			printf("bench K=%u N=%u M=%u layout=%s cores=%u FAIL: the submit failed\n",
			       k, n, m, lay, ncores);
			return 1;
		}
	for (unsigned c = 0; c < ncores; c++) {
		struct core *co = &cores[c];
		const char *why = NULL;
		int32_t *T;
		size_t bo = 0;

		if (!co->cn)
			continue;
		if (dev_wait(co, &why)) {
			printf("bench K=%u N=%u M=%u layout=%s cores=%u FAIL: core %u: %s\n",
			       k, n, m, lay, ncores, c, why ? why : "?");
			return 1;
		}
		T = malloc((size_t)(kdiag ? ks * ks : mp) * co->cn * sizeof(*T));
		if (!T)
			return 1;
		if (kdiag) {
			/* the diagonal: pixel s against slice s's kernels */
			struct rk3588_mm um = { .w = 1, .h = ks, .k = kslice_g, .n = ks * co->cn,
						.out_i32 = 1 };

			rk3588_unpack_output_i32(&um, (const int32_t *)co->out.map, T);
			for (unsigned s = 0; s < ks; s++)
				for (unsigned o = 0; o < co->cn && co->c0 + o < n; o++)
					C[co->c0 + o] += T[(size_t)s * ks * co->cn + (size_t)s * co->cn + o];
		}
		for (unsigned bs = 0; bs < nb * ks && !kdiag; bs++) {
			unsigned b = bs / ks, s = bs % ks, y0 = b * mblock;
			unsigned rows = m - y0 < mblock ? m - y0 : mblock;
			struct rk3588_mm um = { .w = bw[b], .h = bh[b], .k = kp[s], .n = co->cn,
						.out_i32 = 1 };

			rk3588_unpack_output_i32(&um, (const int32_t *)((const uint8_t *)co->out.map +
						 bo + bmp[b] * co->cn * 4 * s), T);
			for (unsigned y = 0; y < rows; y++)
				for (unsigned o = 0; o < co->cn && co->c0 + o < n; o++)
					C[(size_t)(y0 + y) * n + co->c0 + o] += T[(size_t)y * co->cn + o];
			if (s == ks - 1)
				bo += bmp[b] * co->cn * 4 * ks;
		}
		free(T);
		dev_fini(co, &co->out);
	}
	{
		size_t cells = (size_t)m * n, wrong = 0, rwrong = 0, distinct = 0;
		size_t floor = cells / 2 < 32 ? cells / 2 : 32;
		int32_t *S = malloc(cells * sizeof(*S));

		for (unsigned rot = 0; rot < 2; rot++) {
			for (unsigned y = 0; y < m; y++)
				for (unsigned o = 0; o < n; o++) {
					const int8_t *a = A + (size_t)y * k;
					const int8_t *b = B + (size_t)((o + rot) % n) * k;
					int32_t acc = 0;

					for (unsigned i = 0; i < k; i++)
						acc += (int32_t)a[i] * (int32_t)b[i];
					R[(size_t)y * n + o] = acc;
				}
			for (size_t i = 0; i < cells; i++)
				*(rot ? &rwrong : &wrong) += C[i] != R[i];
		}
		if (S) {
			memcpy(S, C, cells * sizeof(*S));
			qsort(S, cells, sizeof(*S), cmp_i);
			for (size_t i = 0; i < cells; i++)
				distinct += !i || S[i] != S[i - 1];
			free(S);
		}
		printf("exact: %zu of %zu int32 cells wrong, %zu distinct, rotated reference %zu wrong\n",
		       wrong, cells, distinct, rwrong);
		if (wrong || distinct < floor || rwrong * 2 <= cells) {
			printf("bench K=%u N=%u M=%u layout=%s w=%u h=%u cores=%u tasks=%s FAIL: %s\n",
			       k, n, m, lay, w, h, ncores, tl,
			       wrong ? "the output is not the CPU's" :
			       distinct < floor ? "too few distinct values to tell" :
			       "the rotated reference does not fail, the check is void");
			return 1;
		}
	}

	/* ---- the timed runs: the same jobs, again ------------------------------ */
	for (unsigned r = 0; r < reps; r++) {
		double t0, t1, t2;

		/* the backend's per-call syncs of in and reg, with nothing written */
		t0 = now_us();
		for (unsigned c = 0; c < ncores; c++)
			if (cores[c].cn && (dev_prep(&cores[c], &cores[c].in) ||
					    dev_prep(&cores[c], &cores[c].reg)))
				return 1;
		t1 = now_us();
		for (unsigned c = 0; c < ncores; c++)
			if (cores[c].cn) {
				dev_fini(&cores[c], &cores[c].reg);
				dev_fini(&cores[c], &cores[c].in);
			}
		t2 = now_us();
		t_pi[r] = t1 - t0;
		t_fi[r] = t2 - t1;

		t0 = now_us();
		for (unsigned qq = 0; qq < queue; qq++)
			for (unsigned c = 0; c < ncores; c++)
				if (cores[c].cn && dev_submit(&cores[c])) {
					printf("bench FAIL: a timed submit failed\n");
					return 1;
				}
		for (unsigned c = 0; c < ncores; c++) {
			const char *why = NULL;

			if (cores[c].cn && dev_wait(&cores[c], &why)) {
				printf("bench FAIL: a timed wait failed on core %u: %s\n", c,
				       why ? why : "?");
				return 1;
			}
		}
		t1 = now_us();
		for (unsigned c = 0; c < ncores; c++)
			if (cores[c].cn)
				dev_fini(&cores[c], &cores[c].out);
		t2 = now_us();
		t_sw[r] = t1 - t0;
		t_fo[r] = t2 - t1;
	}
	{
		struct stat2 sw = stats(t_sw, reps), fo = stats(t_fo, reps);
		struct stat2 pi = stats(t_pi, reps), fi = stats(t_fi, reps);
		double gmac = (double)m * n * k / sw.med / 1e3;
		/* the packed weight bytes every run reads, over the median */
		double gbs = (double)ALIGN_UP(n, 32u) * ALIGN_UP(k, 32u) / sw.med / 1e3;

		if (queue > 1) {
			/* Q jobs a core a run: a job's share of the run */
			gmac *= queue;
			gbs *= queue;
		}
		printf("bench K=%u N=%u M=%u layout=%s w=%u h=%u cores=%u kslice=%u stream=%u "
		       "kdiag=%u queue=%u mblock=%u order=%s reuse=%s reused=%u/%u "
		       "tasks=%s PASS submit+wait med %.0f min %.0f us "
		       "(%.1f us a job), %.1f GMAC/s, weights "
		       "%.2f GB/s, %.1f us a task; "
		       "fini out %.0f; prep in+reg %.0f; fini in+reg %.0f us (med of %u)%s\n",
		       k, n, m, lay, w, h, ncores, kslice_g, snt, kdiag, queue, mblock, order, reuse,
		       reused, emitted, tl, sw.med, sw.min,
		       sw.med / queue, gmac, gbs,
		       sw.med * ncores / (double)tasks_all / queue, fo.med, pi.med, fi.med, reps,
#ifdef CHARSIU_RK3588_SIM
		       " SIMULATED, times mean nothing"
#else
		       ""
#endif
		       );
		rc = 0;
	}
	free(A); free(B); free(C); free(R);
	free(t_sw); free(t_fo); free(t_pi); free(t_fi);
	for (unsigned c = 0; c < ncores; c++) {
		free(cores[c].tasks);
#ifdef CHARSIU_RK3588_SIM
		for (unsigned i = 0; i < cores[c].nsb; i++)
			free(cores[c].sb[i].map);
#else
		if (cores[c].dev)
			charsiu_close(cores[c].dev);
#endif
	}
	return rc;
}
