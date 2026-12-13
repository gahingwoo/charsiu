// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The long-prompt attention's two CPU stages alone, r503's functions against
 * r504's, in one process, interleaved, on synthetic scores laid out as the
 * NPU lays them: the softmax (la_soft_items / la_soft2_items) over one half's
 * kv heads, then the sum over blocks (la_sum_items / la_sum2_items). Every
 * rep checks that the two give the same probability and output bytes, and
 * the best time of each is printed.
 *
 *   lattn_soft_bench [threads [T [m [heads [kv heads [reps]]]]]]
 *   default 4 3800 256 32 8 7: the last chunk of a 3800-token Qwen3-4B prompt.
 *
 * It includes src/npu3588.c to reach its static functions; the environment
 * knobs (CHARSIU_NPU3588_LATTN_SQ, _PF, _FEXP) apply to the r504 side. Under
 * FEXP=1 (not exact) the two are not compared for equality: the largest
 * probability difference, in fp16 steps of the larger, is printed instead.
 */
#include "../src/npu3588.c"

static uint64_t brng = 88172645463325252ull;

static float burand(void)
{
	brng ^= brng << 13;
	brng ^= brng >> 7;
	brng ^= brng << 17;
	return (float)((brng >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

static double tnow(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
	unsigned th = argc > 1 ? (unsigned)atoi(argv[1]) : 4;
	unsigned T = argc > 2 ? (unsigned)atoi(argv[2]) : 3800;
	unsigned m = argc > 3 ? (unsigned)atoi(argv[3]) : 256;
	unsigned nh = argc > 4 ? (unsigned)atoi(argv[4]) : 32;
	unsigned nkv = argc > 5 ? (unsigned)atoi(argv[5]) : 8;
	unsigned reps = argc > 6 ? (unsigned)atoi(argv[6]) : 7;
	unsigned hd = 128, g1 = nkv / 2 ? nkv / 2 : 1;   /* one half */
	struct la la = { 0 };
	struct npu3588_attn_job a = { 0 };
	struct la_ctx x = { 0 };
	int failed = 0;
	size_t ngr, cells, sbytes = 0, pbytes = 0;
	float *S, *O, *out[2];
	uint16_t *P[2];
	double best[4] = { 1e30, 1e30, 1e30, 1e30 };

	if (!th || T < m || !m || !nkv || nh % nkv)
		return 2;
	charsiu_threads_start((int)th);
	la.nkv = nkv;
	la.hd = hd;
	la.mt = LA_MT;
	la.ns = LA_KB;
	la.sq = env_uint("CHARSIU_NPU3588_LATTN_SQ", 2, 1, LA_SQ_MAX, 1);
	la.fexp = (unsigned)charsiu_env_flag("CHARSIU_NPU3588_LATTN_FEXP", 0);
	la.pf = env_uint("CHARSIU_NPU3588_LATTN_PF", 8, 0, 64, 1);
	a.m = m;
	a.pos0 = (int)(T - m);
	a.n_head = nh;
	a.nkv = nkv;
	a.hd = hd;
	a.scale = 1.0f / sqrtf((float)hd);
	a.ostride = (size_t)nh * hd;
	x.la = &la;
	x.a = &a;
	x.T = T;
	x.nb = (T + LA_KB - 1) / LA_KB;
	x.gqa = nh / nkv;
	x.Mp = ALIGN_UP(m, 4u);
	x.Mq = x.gqa * x.Mp;
	x.R = (x.Mq + la.mt - 1) / la.mt;
	x.nsub = 1;
	x.failed = &failed;
	ngr = (size_t)nkv * x.R;
	x.sp = calloc(ngr * x.nb, sizeof(*x.sp));
	x.pp = calloc(ngr * x.nb, sizeof(*x.pp));
	x.op = calloc(ngr * x.nb, sizeof(*x.op));
	for (unsigned gr = 0; gr < g1 * x.R; gr++) {
		sbytes += (size_t)la_rows(&x, gr % x.R) * x.nb * LA_KB * 4;
		pbytes += (size_t)la_rows(&x, gr % x.R) * x.nb * LA_KB * 2;
	}
	S = aligned_alloc(4096, ALIGN_UP(sbytes, 4096));
	O = aligned_alloc(4096, (size_t)g1 * x.R * x.nb * la.mt * hd * 4);
	P[0] = aligned_alloc(4096, ALIGN_UP(pbytes, 4096));
	P[1] = aligned_alloc(4096, ALIGN_UP(pbytes, 4096));
	cells = (size_t)m * nh * hd;
	out[0] = calloc(cells, 4);
	out[1] = calloc(cells, 4);
	if (!S || !O || !P[0] || !P[1] || !out[0] || !out[1] || !x.sp)
		return 2;
	{
		size_t so = 0, oo = 0;

		for (unsigned gr = 0; gr < g1 * x.R; gr++) {
			unsigned Mt = la_rows(&x, gr % x.R);

			for (unsigned b = 0; b < x.nb; b++) {
				x.sp[(size_t)gr * x.nb + b] = S + so;
				so += (size_t)Mt * LA_KB;
				x.op[(size_t)gr * x.nb + b] = O + oo;
				oo += (size_t)la.mt * hd;
			}
		}
		for (size_t i = 0; i < so; i++)
			S[i] = burand() * 40.0f;
		for (size_t i = 0; i < oo; i++)
			O[i] = burand();
	}
	printf("lattn_soft_bench: threads %u T %u m %u heads %u/%u, one half (%u kv heads, "
	       "%u slabs, %u blocks), SQ %u PF %u: scores %.0f MB, probabilities %.0f MB\n",
	       th, T, m, nh, nkv, g1, x.R, x.nb, la.sq, la.pf, sbytes / 1048576.0,
	       pbytes / 1048576.0);
	for (unsigned rep = 0; rep < reps; rep++) {
		for (unsigned vi = 0; vi < 2; vi++) {
			unsigned v = (vi + rep) % 2;   /* alternate which goes first */
			size_t po = 0;
			double t0, t1, t2;

			for (unsigned gr = 0; gr < g1 * x.R; gr++)
				for (unsigned b = 0; b < x.nb; b++) {
					x.pp[(size_t)gr * x.nb + b] = P[v] + po;
					po += (size_t)la_rows(&x, gr % x.R) * LA_KB;
				}
			memset(P[v], 0xff, pbytes);
			a.out = out[v];
			x.gr0 = 0;
			t0 = tnow();
			if (v)
				charsiu_parallel_for(la_soft2_items, &x, (uint64_t)g1 * x.R *
						     ((la.mt + LA_Q * la.sq - 1) / (LA_Q * la.sq)));
			else
				charsiu_parallel_for(la_soft_items, &x,
						     (uint64_t)g1 * x.R * (la.mt / LA_Q));
			t1 = tnow();
			if (v)
				charsiu_parallel_for(la_sum2_items, &x,
						     (uint64_t)g1 * x.R * (hd / (4 * LA_SD)));
			else
				charsiu_parallel_for(la_sum_items, &x,
						     (uint64_t)g1 * x.R * (la.mt / LA_Q));
			t2 = tnow();
			if (t1 - t0 < best[v * 2])
				best[v * 2] = t1 - t0;
			if (t2 - t1 < best[v * 2 + 1])
				best[v * 2 + 1] = t2 - t1;
		}
		if (la.fexp && !failed) {
			unsigned worst = 0;
			size_t nz = 0;

			for (size_t i = 0; i < pbytes / 2; i++) {
				unsigned d = P[0][i] > P[1][i] ? P[0][i] - P[1][i] : P[1][i] - P[0][i];

				nz += d != 0;
				if (d > worst)
					worst = d;
			}
			if (rep == reps - 1)
				printf("lattn_soft_bench: FEXP: %zu of %zu probabilities differ, by at most "
				       "%u fp16 steps\n", nz, pbytes / 2, worst);
			continue;
		}
		if (failed || memcmp(P[0], P[1], pbytes) || memcmp(out[0], out[1], cells * 4)) {
			printf("lattn_soft_bench: rep %u: r503 and r504 DIFFER%s\n", rep,
			       failed ? " (scratch failed)" : "");
			return 1;
		}
	}
	printf("lattn_soft_bench: best of %u, ms: softmax r503 %.2f r504 %.2f (%.2fx), "
	       "sum r503 %.2f r504 %.2f (%.2fx)%s\n",
	       reps, best[0], best[2], best[0] / best[2], best[1], best[3], best[1] / best[3],
	       la.fexp ? "" : "; probabilities and outputs identical");
	return 0;
}
