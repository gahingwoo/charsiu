// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * A desk stand-in for the RK3566/RK3568 NPU under src/npu356x.c: every address,
 * size and bank split is taken FROM THE REGISTER STREAM of a task, and the
 * task is computed out of the bytes at those addresses.
 *
 * JOBS RUN LATE. A submitted job is only queued; it runs when somebody waits
 * for a buffer it names (or frees it). So a caller that reads an output before
 * waiting, or packs into a buffer a queued job still has to read, gets the
 * wrong answer here instead of a race on the board.
 *
 * THE CBUF IS MODELLED as far as WEIGHT_REUSE needs it: a task without the bit
 * loads its weights into a copy kept with its bank split; a task with the bit
 * computes from that copy, and is refused when it is the first of its job, or
 * names other weights, another size or another split. DATA_REUSE is refused.
 *
 * WHAT IT DOES NOT SAY: anything about the silicon. The layouts are those the
 * board tests confirmed for a task of up to 32 rows (r536, r544); that a taller
 * task or WEIGHT_REUSE behaves this way on the chip is the board's question.
 * The int8 accumulator is exact; the fp16 one is an fp32 sum in lanes, not the
 * MAC's rounding. The shift before the fp16 output rounds half to even, as all
 * 512 cells of two dumps of the control do on a TaishanPi 1M (shifts 4 and 6,
 * rk3588_gemm_test --rk356x --i8f16 with CHARSIU_GEMM_RAWDUMP).
 */
#define SIM356X_IMPL
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu_llm.h"
#include "charsiu_npu356x_sim.h"

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
#endif

struct sim356x_stats sim356x_stats;

struct sbo {
	uint32_t handle;
	uint64_t iova;
	size_t size;
	uint8_t *map;
};

struct sjob {
	struct charsiu_task *tasks;
	unsigned ntask;
	uint32_t h[16];
	unsigned nin, nh;
	struct sjob *next;
};

static struct {
	struct sbo *bo;
	unsigned nbo, cap;
	uint64_t next_iova;
	uint32_t next_handle;
	struct sjob *head, **tail;
	unsigned queued;
	int failed;
} S;

struct charsiu_device *sim356x_open(const char *path)
{
	(void)path;
	memset(&S, 0, sizeof(S));
	S.next_iova = 0x100000;
	S.next_handle = 1;
	S.tail = &S.head;
	fprintf(stderr, "charsiu: rk356x NPU SIMULATED on the host (a CHARSIU_RK356X_SIM build)\n");
	return (struct charsiu_device *)&S;
}

static struct sbo *find(uint32_t handle)
{
	for (unsigned i = 0; i < S.nbo; i++)
		if (S.bo[i].handle == handle)
			return &S.bo[i];
	return NULL;
}

/* a range inside one buffer the job names; out: an output buffer */
static uint8_t *res(const struct sjob *j, uint64_t iova, size_t len, int out)
{
	for (unsigned i = out ? j->nin : 0; i < (out ? j->nh : j->nin); i++) {
		struct sbo *b = find(j->h[i]);

		if (b && iova >= b->iova && iova + len <= b->iova + b->size)
			return b->map + (iova - b->iova);
	}
	return NULL;
}

struct cbuf {
	int valid;
	uint32_t addr, con0;
	size_t bytes;
	uint8_t *w;
};

struct mac_job {
	unsigned k, m, spx, f16, shift;
	const int8_t *xi, *wi;
	const float *xf;
	const uint16_t *wf;
	uint8_t *out;
};

static uint16_t to_half(float f)
{
	__fp16 h = (__fp16)f;
	uint16_t u;

	memcpy(&u, &h, 2);
	return u;
}

static float from_half(uint16_t u)
{
	__fp16 h;

	memcpy(&h, &u, 2);
	return h;
}

/* v / 2^sh, a half to the even neighbour */
static int32_t round_shift(int32_t v, unsigned sh)
{
	int32_t q = v >> sh, r = v - q * (1 << sh), half = sh ? 1 << (sh - 1) : 0;

	return q + (sh && (r > half || (r == half && (q & 1))));
}

/* output channels o0 .. o0 + n */
static void mac_rows(void *ctx, uint64_t o0, uint64_t n)
{
	struct mac_job *j = ctx;
	float *rf = malloc(j->k * sizeof(float));
	int8_t *ri = malloc(j->k);

	if (!rf || !ri)
		abort();
	for (uint64_t o = o0; o < o0 + n; o++) {
		if (j->f16)
			for (unsigned c = 0; c < j->k; c++)
				rf[c] = from_half(j->wf[(o / 8) * 8 * j->k + (c / 16) * 128 +
							(o % 8) * 16 + c % 16]);
		else
			for (unsigned c = 0; c < j->k; c += 32)
				memcpy(ri + c, j->wi + (o / 16) * 16 * j->k + (size_t)c * 16 +
				       (o % 16) * 32, 32);
		for (unsigned p = 0; p < j->m; p++) {
			uint16_t h;
			unsigned c = 0;

			if (j->f16) {
				const float *x = j->xf + (size_t)p * j->k;
				float s = 0;
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
				float32x4_t a = vdupq_n_f32(0), b = a;

				for (; c + 8 <= j->k; c += 8) {
					a = vfmaq_f32(a, vld1q_f32(x + c), vld1q_f32(rf + c));
					b = vfmaq_f32(b, vld1q_f32(x + c + 4), vld1q_f32(rf + c + 4));
				}
				s = vaddvq_f32(vaddq_f32(a, b));
#endif
				for (; c < j->k; c++)
					s += x[c] * rf[c];
				h = to_half(s);
			} else {
				const int8_t *x = j->xi + (size_t)p * j->k;
				int32_t s = 0;
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
				int32x4_t a = vdupq_n_s32(0);

				for (; c + 16 <= j->k; c += 16) {
					int8x16_t u = vld1q_s8(x + c), v = vld1q_s8(ri + c);

					a = vpadalq_s16(a, vmull_s8(vget_low_s8(u), vget_low_s8(v)));
					a = vpadalq_s16(a, vmull_high_s8(u, v));
				}
				s = vaddvq_s32(a);
#endif
				for (; c < j->k; c++)
					s += (int32_t)x[c] * ri[c];
				h = to_half((float)round_shift(s, j->shift));
			}
			memcpy(j->out + ((o / 4) * j->spx + p) * 8 + (o % 4) * 2, &h, 2);
		}
	}
	free(rf);
	free(ri);
}

static const char *run_task(const struct sjob *j, const struct charsiu_task *t, struct cbuf *cb)
{
	const uint64_t *w = (const uint64_t *)res(j, t->regcmd, (size_t)t->regcmd_count * 8, 0);
	uint32_t v[0x6000 / 4];
	static const unsigned need[] = { 0x1020, 0x1024, 0x1030, 0x1034, 0x1038, 0x1040, 0x1070,
		0x107c, 0x1080, 0x1110, 0x3010, 0x3014, 0x4010, 0x4020, 0x4024, 0x4040, 0x403c,
		0x4084, 0x4088, 0x40c0, 0x501c, 0x5020 };
	uint8_t seen[0x6000 / 4] = { 0 };
	unsigned op = 0, W, H, k, ic, n, oc, m, spx, f16, db, wb, es;
	size_t ib, wbytes, ob;
	const uint8_t *in, *wt;
	uint8_t *out;
	void *x;
	struct mac_job mj;

	if (!w)
		return "the stream is outside the job's buffers";
	if (t->regcmd % 16)
		return "the stream is not 16-byte aligned";
	for (unsigned i = 0; i < t->regcmd_count; i++) {
		unsigned r = w[i] & 0xffff, tg = (unsigned)(w[i] >> 48);

		if (tg == 0x81 && r == 8)
			op = (unsigned)(w[i] >> 16) & 0xff;
		else if (tg && r < 0x6000) {
			v[r / 4] = (uint32_t)(w[i] >> 16);
			seen[r / 4] = 1;
		}
	}
	for (unsigned i = 0; i < sizeof(need) / sizeof(*need); i++)
		if (!seen[need[i] / 4])
			return "a register the program needs is not written";
#define R(a) v[(a) / 4]
	f16 = R(0x4010) == 0x48000002;
	if (!f16 && R(0x4010) != 0x40000000)
		return "neither the fp16 nor the int8-in fp16-out program";
	if (op != (f16 ? 0x1f : 0x0f))
		return "the wrong units are enabled";
	if (!f16 && (R(0x4040) != 0x53 || R(0x501c) || R(0x4084) != 1))
		return "a live BS stage, bias fetch or scale in the int8 program";
	es = f16 ? 2 : 1;
	W = R(0x1020) >> 16; H = R(0x1020) & 0xffff; m = W * H; spx = (m + 3) & ~3u;
	k = (R(0x1024) >> 16) + 1; ic = R(0x1024) & 0xffff;
	n = (R(0x403c) >> 16) + 1; oc = (R(0x403c) & 0xffff) + 1;
	if (k != ic || k % (f16 ? 16 : 32) || n % 16 || oc != n || !m)
		return "a K or N this model does not take";
	if (R(0x3010) != (((H - 1) << 16) | (W - 1)) || R(0x3014) != oc - 1 ||
	    (R(0x1038) & 0x3fff) != n)
		return "the CORE or kernel count disagrees with the shape";
	if (R(0x107c) != W || R(0x1080) != spx || R(0x4024) >> 4 != spx / 2 ||
	    R(0x40c0) >> 4 != (f16 ? spx : 2 * spx))
		return "a stride is not the packed cube's";
	ib = (size_t)spx * k * es;
	wbytes = (size_t)n * k * es;
	ob = (size_t)spx * n * 2;
	if (R(0x1030) != wbytes || R(0x1034) != k * es)
		return "CNA_WEIGHT_SIZE is not K * N";
	db = R(0x1040) & 0xf;
	wb = (R(0x1040) >> 4) & 0xf;
	if (db + wb != 8 || ib > db * 32768ul || wbytes > wb * 32768ul)
		return "the input or the weights do not fit their banks";
	if (R(0x1040) & (1u << 12))
		return "DATA_REUSE is not modelled";
	in = res(j, R(0x1070), ib, 0);
	out = res(j, R(0x4020), ob, 1);
	wt = res(j, R(0x1110), wbytes, 0);
	if (!in || !out || !wt)
		return !in ? "the input is outside the job's buffers"
		     : !wt ? "the weights are outside the job's buffers"
		     : "the output is outside the job's output buffers";
	if (f16) {
		const uint8_t *b = res(j, R(0x5020), n * 4, 0);

		if (!b)
			return "the bias is outside the job's buffers";
		for (unsigned i = 0; i < n * 4; i++)
			if (b[i])
				return "the bias is not zero";
	}
	if (R(0x1040) & (1u << 13)) {
		if (!cb->valid || cb->addr != R(0x1110) || cb->bytes != wbytes ||
		    ((cb->con0 ^ R(0x1040)) & 0xff))
			return "WEIGHT_REUSE of weights the CBUF does not hold";
		sim356x_stats.reused++;
	} else {
		free(cb->w);
		cb->w = malloc(wbytes);
		if (!cb->w)
			abort();
		memcpy(cb->w, wt, wbytes);
		cb->valid = 1;
		cb->addr = R(0x1110);
		cb->con0 = R(0x1040);
		cb->bytes = wbytes;
		sim356x_stats.weight_bytes += wbytes;
	}
	sim356x_stats.input_bytes += ib;
	sim356x_stats.output_bytes += ob;
	if (H > sim356x_stats.max_h)
		sim356x_stats.max_h = H;
	if (n > sim356x_stats.max_n)
		sim356x_stats.max_n = n;
	x = malloc((size_t)m * k * (f16 ? 4 : 1));
	if (!x)
		abort();
	for (unsigned p = 0; p < m; p++)
		for (unsigned c = 0; c < k; c++)
			if (f16)
				((float *)x)[(size_t)p * k + c] =
					from_half(((const uint16_t *)in)[((size_t)(c / 4) * spx + p) * 4 + c % 4]);
			else
				((int8_t *)x)[(size_t)p * k + c] =
					(int8_t)in[((size_t)(c / 8) * spx + p) * 8 + c % 8];
	mj = (struct mac_job){ .k = k, .m = m, .spx = spx, .f16 = f16, .shift = R(0x4088),
			       .xi = x, .xf = x, .wi = (int8_t *)cb->w,
			       .wf = (uint16_t *)cb->w, .out = out };
	charsiu_parallel_for(mac_rows, &mj, n);
	free(x);
	return NULL;
#undef R
}

static void run_head(void)
{
	struct sjob *j = S.head;
	struct cbuf cb = { 0 };

	for (unsigned i = 0; i < j->ntask && !S.failed; i++) {
		const char *why = run_task(j, &j->tasks[i], &cb);

		sim356x_stats.tasks++;
		if (why) {
			fprintf(stderr, "sim356x: task %u of %u: %s\n", i, j->ntask, why);
			sim356x_stats.refused++;
			S.failed = 1;    /* the core hangs, and so does what follows */
		}
	}
	free(cb.w);
	S.head = j->next;
	if (!S.head)
		S.tail = &S.head;
	S.queued--;
	free(j->tasks);
	free(j);
}

/* run the queue, in order, up to the last job that names the buffer */
static void fence(uint32_t handle)
{
	unsigned upto = 0, at = 0;

	for (struct sjob *j = S.head; j; j = j->next) {
		at++;
		for (unsigned i = 0; i < j->nh; i++)
			if (j->h[i] == handle)
				upto = at;
	}
	while (upto--)
		run_head();
}

int sim356x_submit(struct charsiu_device *dev, const struct charsiu_joblist *jobs, unsigned n)
{
	(void)dev;
	for (unsigned i = 0; i < n; i++) {
		struct sjob *j = calloc(1, sizeof(*j));

		if (!j || jobs[i].in_count + jobs[i].out_count > 16 || !jobs[i].task_count)
			abort();
		j->tasks = malloc(jobs[i].task_count * sizeof(*j->tasks));
		if (!j->tasks)
			abort();
		memcpy(j->tasks, jobs[i].tasks, jobs[i].task_count * sizeof(*j->tasks));
		j->ntask = jobs[i].task_count;
		j->nin = jobs[i].in_count;
		j->nh = j->nin + jobs[i].out_count;
		memcpy(j->h, jobs[i].in_handles, j->nin * 4);
		memcpy(j->h + j->nin, jobs[i].out_handles, jobs[i].out_count * 4);
		*S.tail = j;
		S.tail = &j->next;
		sim356x_stats.jobs++;
		if (++S.queued > sim356x_stats.max_queued)
			sim356x_stats.max_queued = S.queued;
	}
	return 0;
}

int sim356x_alloc(struct charsiu_device *dev, size_t size, struct charsiu_bo *bo)
{
	size_t span = ((size + 65535) & ~(size_t)65535) + 65536;
	struct sbo *b;

	(void)dev;
	if (S.nbo == S.cap) {
		S.cap = S.cap ? S.cap * 2 : 64;
		S.bo = realloc(S.bo, S.cap * sizeof(*S.bo));
		if (!S.bo)
			abort();
	}
	if (S.next_iova + span > (1ull << 32))
		return -1;
	b = &S.bo[S.nbo++];
	*b = (struct sbo){ S.next_handle++, S.next_iova, size, malloc(size) };
	if (!b->map)
		abort();
	memset(b->map, 0xa5, size);      /* what was never written is not zero */
	S.next_iova += span;
	bo->handle = b->handle;
	bo->dma_address = b->iova;
	bo->size = size;
	bo->map = b->map;
	return 0;
}

void sim356x_free(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	(void)dev;
	fence(bo->handle);
	for (unsigned i = 0; i < S.nbo; i++)
		if (S.bo[i].handle == bo->handle) {
			free(S.bo[i].map);
			S.bo[i] = S.bo[--S.nbo];
			break;
		}
	memset(bo, 0, sizeof(*bo));
}

int sim356x_prep(struct charsiu_device *dev, struct charsiu_bo *bo, int64_t ns)
{
	(void)dev; (void)ns;
	fence(bo->handle);
	return S.failed ? -16 : 0;
}

int sim356x_fini(struct charsiu_device *dev, struct charsiu_bo *bo)
{
	(void)dev; (void)bo;
	return 0;
}

void sim356x_close(struct charsiu_device *dev)
{
	(void)dev;
	while (S.head)
		run_head();
	for (unsigned i = 0; i < S.nbo; i++)
		free(S.bo[i].map);
	free(S.bo);
	memset(&S, 0, sizeof(S));
	S.tail = &S.head;
}
