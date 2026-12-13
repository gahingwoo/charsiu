// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * src/sched.h on the desk: the topology read from fake sysfs trees of the
 * boards this tree runs on, the chunk rule against the fixed split on a
 * simulated big.LITTLE pool, the per CPU speed estimate, and the RK3588 CPU
 * share controller against synthetic cores, including the two cases where
 * the right answer is no share at all (the DDR wall, a CPU too slow).
 *
 * Every check prints what it compared, so a pass is a set of numbers and
 * not a word.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/sched.h"

static int g_fail;

#define CHECK(cond, ...) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
		fprintf(stderr, __VA_ARGS__); \
		fprintf(stderr, "\n"); \
		g_fail++; \
	} \
} while (0)

/* ---- fake sysfs --------------------------------------------------------- */

static void put(const char *root, int cpu, const char *file, long v)
{
	char path[512], dir[512];
	FILE *f;

	snprintf(dir, sizeof(dir), "%s/cpu%d", root, cpu);
	mkdir(dir, 0755);
	snprintf(dir, sizeof(dir), "%s/cpu%d/cpufreq", root, cpu);
	mkdir(dir, 0755);
	if (!file)
		return;
	snprintf(path, sizeof(path), "%s/cpu%d/%s", root, cpu, file);
	f = fopen(path, "w");
	if (!f) {
		perror(path);
		exit(1);
	}
	fprintf(f, "%ld\n", v);
	fclose(f);
}

static void mkroot(char *root, size_t len, const char *name)
{
	const char *base = getenv("TMPDIR");

	snprintf(root, len, "%s/sched_unit.%d.%s", base && *base ? base : "/tmp",
		 (int)getpid(), name);
	mkdir(root, 0755);
}

static void rmroot(const char *root)
{
	char cmd[600];

	snprintf(cmd, sizeof(cmd), "rm -rf '%s'", root);
	if (system(cmd))
		fprintf(stderr, "could not remove %s\n", root);
}

/* the fixed arm's rule (llama.c cpus_fastest_cluster): khz == the maximum */
static int fixed_rule(const struct sched_topo *t, uint64_t *mask)
{
	long best = 0;
	int n = 0;

	*mask = 0;
	for (int c = 0; c < t->ncpu; c++)
		if (t->present[c] && t->khz[c] > best)
			best = t->khz[c];
	for (int c = 0; c < t->ncpu; c++)
		if (t->present[c] && best && t->khz[c] == best) {
			*mask |= 1ull << c;
			n++;
		}
	return n == t->npresent ? 0 : n;
}

static void test_topology(void)
{
	char root[256], desc[512];
	struct sched_topo t;
	uint64_t fm;
	int n, fn;

	/* RK3588, the A76 pairs binned apart: 4-5 at 2256 MHz, 6-7 at 2400 */
	mkroot(root, sizeof(root), "rk3588b");
	for (int c = 0; c < 8; c++) {
		long khz = c < 4 ? 1800000 : c < 6 ? 2256000 : 2400000;
		long cap = c < 4 ? 414 : c < 6 ? 963 : 1024;

		put(root, c, "cpu_capacity", cap);
		put(root, c, "cpufreq/cpuinfo_max_freq", khz);
		if (c)
			put(root, c, "online", 1);
	}
	n = sched_topo_read(&t, root, ~0ull);
	fn = fixed_rule(&t, &fm);
	sched_topo_describe(&t, desc, sizeof(desc));
	printf("sched_unit: rk3588 binned: %s; fast %d CPUs mask %#llx, the fixed "
	       "rule %d CPUs mask %#llx\n", desc, n, (unsigned long long)t.big, fn,
	       (unsigned long long)fm);
	CHECK(n == 4 && t.big == 0xf0, "rk3588 binned: fast cluster %d %#llx", n,
	      (unsigned long long)t.big);
	CHECK(fn == 2 && fm == 0xc0, "the fixed rule was expected to keep one pair");
	CHECK(t.by_cap, "rk3588: speed should come from cpu_capacity");
	CHECK(fabs(t.speed[0] - 414.0 / 1024) < 1e-9, "A55 speed %g", t.speed[0]);

	/* the same board with CPU 6 offline and a mask that excludes CPU 7 */
	put(root, 6, "online", 0);
	n = sched_topo_read(&t, root, 0x7f);
	printf("sched_unit: rk3588 cpu6 offline, cpu7 not allowed: fast %d mask %#llx, "
	       "%d present\n", n, (unsigned long long)t.big, t.npresent);
	CHECK(n == 2 && t.big == 0x30 && t.npresent == 6, "offline/allowed handling");
	rmroot(root);

	/* RK3576: four A53 at 0-3, four A72 at 4-7 */
	mkroot(root, sizeof(root), "rk3576");
	for (int c = 0; c < 8; c++) {
		put(root, c, "cpu_capacity", c < 4 ? 485 : 1024);
		put(root, c, "cpufreq/cpuinfo_max_freq", c < 4 ? 2016000 : 2208000);
	}
	n = sched_topo_read(&t, root, ~0ull);
	fn = fixed_rule(&t, &fm);
	sched_topo_describe(&t, desc, sizeof(desc));
	printf("sched_unit: rk3576: %s; fast %d mask %#llx, fixed rule %d mask %#llx\n",
	       desc, n, (unsigned long long)t.big, fn, (unsigned long long)fm);
	CHECK(n == 4 && t.big == 0xf0 && fm == 0xf0, "rk3576 fast cluster");
	rmroot(root);

	/* no cpu_capacity anywhere: the clock alone decides */
	mkroot(root, sizeof(root), "khzonly");
	for (int c = 0; c < 6; c++)
		put(root, c, "cpufreq/cpuinfo_max_freq", c < 2 ? 1800000 : 1416000);
	n = sched_topo_read(&t, root, ~0ull);
	printf("sched_unit: clock only (2 at 1800, 4 at 1416): fast %d mask %#llx\n", n,
	       (unsigned long long)t.big);
	CHECK(n == 2 && t.big == 0x3 && !t.by_cap, "khz-only topology");
	rmroot(root);

	/* homogeneous, and nothing at all: both say do nothing */
	mkroot(root, sizeof(root), "homo");
	for (int c = 0; c < 4; c++)
		put(root, c, "cpu_capacity", 1024);
	n = sched_topo_read(&t, root, ~0ull);
	CHECK(n == 0 && t.npresent == 4, "homogeneous should be 0, got %d", n);
	rmroot(root);
	mkroot(root, sizeof(root), "bare");
	for (int c = 0; c < 4; c++)
		put(root, c, NULL, 0);
	n = sched_topo_read(&t, root, ~0ull);
	printf("sched_unit: homogeneous and unrated trees: fast %d and %d (0 = leave "
	       "it alone)\n", 0, n);
	CHECK(n == 0 && t.npresent == 4, "unrated should be 0, got %d", n);
	rmroot(root);
}

/* ---- chunks on a simulated pool ----------------------------------------- */

/*
 * An event simulation of one job: threads of the given speeds (items a unit
 * time) take chunks as they come free, by the fixed rule (n / (4 threads),
 * the dynamic split today) or by sched_chunk with each thread's true speed.
 * Returns the makespan; every item must be taken once, at a grain boundary.
 */
static double simulate(uint64_t n, unsigned nt, const double *rate, int adaptive,
		       unsigned grain, double take_cost, unsigned *takes)
{
	double tfree[16];
	unsigned char *seen = calloc(n, 1);
	uint64_t next = 0, fixed = n / (4u * nt) ? n / (4u * nt) : 1;
	double rmax = 0, span = 0;

	fixed = (fixed + grain - 1) / grain * grain;
	for (unsigned i = 0; i < nt; i++) {
		tfree[i] = 0;
		if (rate[i] > rmax)
			rmax = rate[i];
	}
	*takes = 0;
	while (next < n) {
		unsigned w = 0;
		uint64_t c;

		for (unsigned i = 1; i < nt; i++)
			if (tfree[i] < tfree[w])
				w = i;
		c = adaptive ? sched_chunk(n - next, n, nt, rate[w] / rmax, grain) : fixed;
		if (c > n - next)
			c = n - next;
		CHECK(next % grain == 0, "chunk start %llu off the grain %u",
		      (unsigned long long)next, grain);
		for (uint64_t i = next; i < next + c; i++) {
			CHECK(!seen[i], "item %llu taken twice", (unsigned long long)i);
			seen[i] = 1;
		}
		tfree[w] += take_cost + (double)c / rate[w];
		next += c;
		(*takes)++;
	}
	for (uint64_t i = 0; i < n; i++)
		CHECK(seen[i], "item %llu never taken", (unsigned long long)i);
	for (unsigned i = 0; i < nt; i++)
		if (tfree[i] > span)
			span = tfree[i];
	free(seen);
	return span;
}

static void test_chunks(void)
{
	static const struct {
		const char *name;
		unsigned nt;
		double rate[8];
	} mix[] = {
		{ "8 equal", 8, { 1, 1, 1, 1, 1, 1, 1, 1 } },
		{ "4 big + 4 little at 1/3 (prompt pool on an RK3588)", 8,
		  { 3, 3, 3, 3, 1, 1, 1, 1 } },
		{ "4 big, one busy at 1/2", 4, { 1, 1, 1, 0.5 } },
		{ "2 big + 4 little at 1/2.4 (RK3399-like)", 6, { 2.4, 2.4, 1, 1, 1, 1 } },
	};
	static const uint64_t sizes[] = { 64, 1000, 2048, 151936 / 4 };

	for (unsigned m = 0; m < sizeof(mix) / sizeof(mix[0]); m++) {
		double worst_fixed = 0, worst_ad = 0;

		for (unsigned z = 0; z < sizeof(sizes) / sizeof(sizes[0]); z++) {
			uint64_t n = sizes[z];
			double sum = 0, ideal, tf, ta;
			unsigned kf, ka;
			/* a take costs what a cache line bounce and a tick read do */
			double tc = 0.02;

			for (unsigned i = 0; i < mix[m].nt; i++)
				sum += mix[m].rate[i];
			ideal = (double)n / sum;
			tf = simulate(n, mix[m].nt, mix[m].rate, 0, 2, tc, &kf);
			ta = simulate(n, mix[m].nt, mix[m].rate, 1, 2, tc, &ka);
			if (tf / ideal > worst_fixed)
				worst_fixed = tf / ideal;
			if (ta / ideal > worst_ad)
				worst_ad = ta / ideal;
			/* never worse than the fixed rule by more than a take or two */
			CHECK(ta <= tf * 1.02 + 3 * tc, "%s n %llu: adaptive %.2f vs fixed %.2f",
			      mix[m].name, (unsigned long long)n, ta, tf);
			if (n >= 1000)
				CHECK(ta <= ideal * 1.12 + 4 * tc, "%s n %llu: adaptive %.2f, "
				      "ideal %.2f", mix[m].name, (unsigned long long)n, ta, ideal);
			(void)ka;
			(void)kf;
		}
		printf("sched_unit: chunks, %s: worst makespan over ideal, fixed "
		       "n/(4t) %.3f, guided by speed %.3f\n", mix[m].name, worst_fixed,
		       worst_ad);
	}
	/* the grain: every chunk a multiple, and the one-item edge */
	CHECK(sched_chunk(7, 7, 8, 1.0, 4) == 4, "grain rounding %llu",
	      (unsigned long long)sched_chunk(7, 7, 8, 1.0, 4));
	CHECK(sched_chunk(3, 7, 8, 1.0, 4) == 3, "the last chunk is what is left");
	CHECK(sched_chunk(1, 1, 8, 0.01, 1) == 1, "never zero");
}

static void test_speed(void)
{
	unsigned speed[SCHED_CPUS];
	struct sched_slot s[3];
	int n = 0;

	for (int c = 0; c < SCHED_CPUS; c++)
		speed[c] = 1024;
	memset(s, 0, sizeof(s));
	for (int j = 0; j < 60; j++) {
		/* cpu 4 an item in 100 ticks, cpu 1 in 300, cpu 2 too short to count */
		s[0] = (struct sched_slot){ .cpu = 4, .ticks = 100 * 40, .items = 40 };
		s[1] = (struct sched_slot){ .cpu = 1, .ticks = 300 * 13, .items = 13 };
		s[2] = (struct sched_slot){ .cpu = 2, .ticks = 50, .items = 10 };
		n += sched_speed_update(speed, s, 3, 1000);
	}
	printf("sched_unit: speeds after 60 jobs: cpu4 %u, cpu1 %u (expect ~1024, ~341), "
	       "cpu2 %u (never long enough to count), %d updates\n", speed[4], speed[1],
	       speed[2], n);
	CHECK(speed[4] == 1024 && abs((int)speed[1] - 341) <= 6 && speed[2] == 1024 &&
	      n == 120, "speed estimate");
	{
		unsigned f[SCHED_CPUS];
		int k = sched_slow_parse("0-2:3,5:2.5", f);

		CHECK(k == 4 && f[0] == 48 && f[2] == 48 && f[3] == 16 && f[5] == 40,
		      "CHARSIU_SCHED_SLOW parse: %d %u %u %u %u", k, f[0], f[2], f[3], f[5]);
	}
}

/* ---- the CPU share controller against synthetic cores -------------------- */

struct model {
	unsigned ncores, groups;    /* groups of 32 channels a core */
	double cpu_fixed, cpu_group;        /* us: pool dispatch, and a group */
	double npu_fixed, npu_group;        /* us: submit to start, and a group */
	double slow[SCHED_CORES];           /* a core's factor on npu_group */
	double ddr;                 /* the cores' slowdown at a full CPU share */
	double noise;               /* +- this fraction, uniform */
	double post;                /* the waits' tail and the sums */
};

static unsigned g_rng = 12345;

static double rnd(void)
{
	g_rng = g_rng * 1103515245u + 12345u;
	return (double)((g_rng >> 8) & 0xffff) / 65535.0;
}

static double jitter(const struct model *m)
{
	return 1.0 + m->noise * (2.0 * rnd() - 1.0);
}

/* one call at step[]: the wall time, and which cores outlasted the CPU */
static double call(const struct model *m, const unsigned *step, unsigned char *busy,
		   int noise)
{
	unsigned gc[SCHED_CORES], tot = 0;
	double tcpu, wall, share;

	for (unsigned c = 0; c < m->ncores; c++) {
		gc[c] = (unsigned)(m->groups * sched_step_frac(step[c]) + 0.5);
		tot += gc[c];
	}
	share = (double)tot / (m->groups * m->ncores);
	tcpu = tot ? (m->cpu_fixed + m->cpu_group * tot) * (noise ? jitter(m) : 1) : 0;
	wall = tcpu;
	for (unsigned c = 0; c < m->ncores; c++) {
		double tn = gc[c] < m->groups
			? (m->npu_fixed + m->npu_group * m->slow[c] * (m->groups - gc[c]) *
			   (1.0 + m->ddr * share)) * (noise ? jitter(m) : 1)
			: 0;

		busy[c] = tn > tcpu;
		if (tn > wall)
			wall = tn;
	}
	return wall + m->post;
}

/* the best wall over every split on the step grid, all cores alike or not */
static double best_wall(const struct model *m, unsigned *arg)
{
	unsigned step[SCHED_CORES] = { 0 };
	unsigned char busy[SCHED_CORES];
	double best = 1e30;

	/* exhaustive over (SCHED_STEPS + 1)^ncores, ncores <= 3 here */
	for (unsigned a = 0; a <= SCHED_STEPS; a++)
		for (unsigned b = 0; b <= (m->ncores > 1 ? SCHED_STEPS : 0); b++)
			for (unsigned c = 0; c <= (m->ncores > 2 ? SCHED_STEPS : 0); c++) {
				double w;

				step[0] = a;
				step[1] = b;
				step[2] = c;
				w = call(m, step, busy, 0);
				if (w < best) {
					best = w;
					memcpy(arg, step, sizeof(step));
				}
			}
	return best;
}

/* run the controller over a 28-layer decode until it freezes */
static double drive(const struct model *m, struct sched_split *s, unsigned *calls)
{
	unsigned step[SCHED_CORES];
	unsigned char busy[SCHED_CORES];
	static int layer_key[28];

	sched_split_init(s, &layer_key[0], m->ncores);
	*calls = 0;
	while (s->phase != SCHED_FROZEN && *calls < 100000) {
		unsigned layer = *calls % 28;
		int arm = sched_split_steps(s, step);
		double w = call(m, step, busy, 1);

		sched_split_record(s, &layer_key[layer], arm, busy, w, 0, 0, 0);
		(*calls)++;
	}
	sched_split_steps(s, step);
	return call(m, step, busy, 0);
}

static void test_split(void)
{
	/* roughly Qwen3-0.6B's gate+up on a TaishanPi 4M: 3 cores, 32 groups each */
	struct model base = {
		.ncores = 3, .groups = 32, .cpu_fixed = 12, .cpu_group = 4.0,
		.npu_fixed = 60, .npu_group = 3.5, .slow = { 1, 1, 1 }, .ddr = 0,
		.noise = 0.05, .post = 15,
	};
	static const struct {
		const char *name;
		double cpu_group, ddr, slow2;
		int expect_zero;
	} cases[] = {
		{ "balanced cores, no contention", 4.0, 0.0, 1.0, 0 },
		{ "core 2 at 0.7 of the others' rate", 4.0, 0.0, 1.0 / 0.7, 0 },
		{ "a faster CPU (the share pays more)", 1.5, 0.0, 1.0, 0 },
		{ "the DDR wall: a full share slows the cores 3x", 4.0, 2.0, 1.0, 1 },
		{ "a CPU 16x slower a row (RK3576 round 371)", 56.0, 0.0, 1.0, 1 },
	};

	for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
		struct model m = base;
		struct sched_split s;
		unsigned arg[SCHED_CORES] = { 0 }, calls, zero[SCHED_CORES] = { 0 };
		unsigned char busy[SCHED_CORES];
		double w, best, w0;

		m.cpu_group = cases[i].cpu_group;
		m.ddr = cases[i].ddr;
		m.slow[2] = cases[i].slow2;
		w = drive(&m, &s, &calls);
		best = best_wall(&m, arg);
		w0 = call(&m, zero, busy, 0);
		printf("sched_unit: split, %s: froze after %u calls (%u rounds) at "
		       "%u/%u/%u sixteenths, wall %.1f us; best on the grid %.1f at "
		       "%u/%u/%u; no share %.1f; check medians settled %.1f vs none %.1f\n",
		       cases[i].name, calls, s.rounds, s.fin[0], s.fin[1], s.fin[2], w,
		       best, arg[0], arg[1], arg[2], w0, s.med[0], s.med[2]);
		CHECK(calls < 28 * 6, "%s: took %u calls to freeze", cases[i].name, calls);
		if (cases[i].expect_zero) {
			CHECK(s.fin[0] == 0 && s.fin[1] == 0 && s.fin[2] == 0,
			      "%s: a share was kept", cases[i].name);
		} else {
			/* within 4% of the grid's best, and clearly better than none */
			CHECK(w <= best * 1.04, "%s: wall %.1f vs best %.1f", cases[i].name, w,
			      best);
			CHECK(w < w0 * 0.97, "%s: wall %.1f vs no share %.1f", cases[i].name, w,
			      w0);
		}
		if (cases[i].slow2 > 1.0)
			CHECK(s.fin[2] > s.fin[0] && s.fin[2] > s.fin[1],
			      "%s: the slow core should give the CPU more", cases[i].name);
	}

	/* one call a token (the head): a round is a call, and it still freezes */
	{
		struct model m = base;
		struct sched_split s;
		unsigned step[SCHED_CORES], calls = 0;
		unsigned char busy[SCHED_CORES];
		static int head;

		m.groups = 1582;
		m.cpu_group = 4.0;
		m.npu_group = 3.5;
		sched_split_init(&s, &head, 3);
		while (s.phase != SCHED_FROZEN && calls < 1000) {
			int arm = sched_split_steps(&s, step);
			double w = call(&m, step, busy, 1);

			sched_split_record(&s, &head, arm, busy, w, 0, 0, 0);
			calls++;
		}
		printf("sched_unit: split, one call a token: froze after %u calls at "
		       "%u/%u/%u\n", calls, s.fin[0], s.fin[1], s.fin[2]);
		CHECK(s.phase == SCHED_FROZEN && calls <= 2 * SCHED_ROUNDS_MAX + SCHED_ARMS * SCHED_VERIFY + 2,
		      "head controller: %u calls", calls);
	}
}

int main(void)
{
	test_topology();
	test_chunks();
	test_speed();
	test_split();
	if (g_fail) {
		fprintf(stderr, "sched_unit: %d FAILED\n", g_fail);
		return 1;
	}
	printf("sched_unit: all passed\n");
	return 0;
}
