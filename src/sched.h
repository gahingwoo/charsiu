// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#ifndef CHARSIU_SCHED_H
#define CHARSIU_SCHED_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * CHARSIU_SCHED=1: THE SPLITS SIZED BY WHAT EACH UNIT IS MEASURED TO DO, NOT
 * BY A TABLE. Off by default until a board round prices it
 * (tools/sched_ab.sh); every number to date was taken with the fixed splits.
 *
 * Three pieces, all exact in their output bits; after r516 CHARSIU_SCHED=1
 * means the chunks, the topology is on for everyone, the share is opt in:
 *
 *   TOPOLOGY (ON BY DEFAULT since r516, with or without CHARSIU_SCHED,
 *   because the pool's thread count is capped at the fast cluster's size;
 *   CHARSIU_SCHED_TOPO=0 is the old rule): the fast cluster is every
 *   CPU whose speed is within SCHED_BIG_TOL of the fastest, speed being
 *   cpu_capacity when every CPU has one and cpuinfo_max_freq otherwise. The
 *   fixed arm takes the CPUs whose cpuinfo_max_freq EQUALS the maximum, so an
 *   RK3588 whose two A76 pairs are binned to different clocks (each pair has
 *   its own regulator and OPP table) pins decode to one pair, and the pool,
 *   kept narrow there, puts four threads on two cores.
 *
 *   CHUNKS (CHARSIU_SCHED_CHUNK=0 is the control): a pool job's items are
 *   taken in chunks that shrink as the job drains (guided: what is left over
 *   twice the thread count) and scale with the speed measured for the CPU
 *   taking them, so a core three times slower takes a third of the rows and
 *   the job's tail is one small chunk on it, not a quarter-thread's share.
 *   Each item still writes its own outputs from its own inputs, as under the
 *   dynamic split already, so which thread takes which rows moves and no bit
 *   does. The speed of a CPU is its time an item against the fastest
 *   participant's in the same job, an EWMA over jobs long enough to time.
 *   The dynamic split already took most of this: on the desk with three of
 *   six CPUs emulated three times slower, a 2048-item job of equal items ran
 *   at the ideal under both. What is left is the tail of small jobs and a
 *   core something else is busy on (tests/sched_unit.c: one of four cores at
 *   half speed, makespan over ideal 1.32 fixed, 1.10 guided).
 *
 *   NOT THE RK3576's CPU SHARE: it is cut at the pack (npudev.c cpu_frac),
 *   so it cannot move at run time, and r371 and r507 found it dead (sixteen
 *   times slower a row on one A72; at the DDR wall on the pool).
 *
 *   THE RK3588 CPU SHARE (OPT IN: CHARSIU_SCHED_SPLIT=1 with CHARSIU_SCHED=1,
 *   and an explicit CHARSIU_NPU3588_CPU_FRAC wins over both; r516 on the 4M
 *   measured it 4.5% slower on Qwen3-1.7B decode, neutral on 0.6B, though
 *   every share it kept beat no share in its own per call check -- the
 *   call's wall time misses what the share costs the rest of the token).
 *   The CPU's channels of
 *   a decode call are searched per call shape and per NPU core during the
 *   first decode tokens on one question -- when the CPU has finished its rows,
 *   is that core still running? -- then checked in rotating calls against one
 *   step more and against no share at all, and frozen. The share is the int8 x int8 -> int32 sum
 *   of the same codes and dequant_row's expression (npu3588.c cpu_rows), so
 *   the bits are the NPU's at every split and the text cannot depend on
 *   where the search was when a token was computed. Freezing is for the
 *   register cache and for a run that can be read back from its one line.
 *
 * Everything here is arithmetic on numbers the caller measured, so
 * tests/sched_unit.c drives it with synthetic units on the desk.
 */

#define SCHED_CPUS 64
#define SCHED_BIG_TOL 0.85      /* a CPU this close to the fastest is "big" */

/* ---- topology ----------------------------------------------------------- */

struct sched_topo {
	int ncpu;                   /* cpus 0 .. ncpu - 1 were looked at */
	unsigned char present[SCHED_CPUS];
	long cap[SCHED_CPUS];       /* cpu_capacity, 0 when absent */
	long khz[SCHED_CPUS];       /* cpuinfo_max_freq, 0 when absent */
	double speed[SCHED_CPUS];   /* relative to the fastest, 0 .. 1 */
	uint64_t big;               /* the fast cluster, as a bit mask */
	int nbig, npresent;
	int by_cap;                 /* speed came from cpu_capacity */
};

static inline long sched_read_long(const char *path)
{
	FILE *f = fopen(path, "r");
	long v = 0;

	if (!f)
		return 0;
	if (fscanf(f, "%ld", &v) != 1)
		v = 0;
	fclose(f);
	return v;
}

/*
 * Speeds and the fast cluster from cap[] and khz[]. A CPU with neither is
 * present but unrated: speed 1, so it is never the one held back. Returns
 * the size of the fast cluster, or 0 when the machine is homogeneous (or
 * unrated), on which nothing should act.
 */
static inline int sched_topo_classify(struct sched_topo *t)
{
	double best = 0;
	int allcap = 1, any = 0;

	t->big = 0;
	t->nbig = t->npresent = 0;
	for (int c = 0; c < t->ncpu; c++) {
		if (!t->present[c])
			continue;
		t->npresent++;
		if (t->cap[c] <= 0)
			allcap = 0;
		if (t->cap[c] > 0 || t->khz[c] > 0)
			any = 1;
	}
	t->by_cap = allcap && any;
	for (int c = 0; c < t->ncpu; c++) {
		double r = t->by_cap ? (double)t->cap[c] : (double)t->khz[c];

		t->speed[c] = r;
		if (t->present[c] && r > best)
			best = r;
	}
	for (int c = 0; c < t->ncpu; c++) {
		if (!t->present[c])
			continue;
		t->speed[c] = best > 0 && t->speed[c] > 0 ? t->speed[c] / best : 1.0;
		if (t->speed[c] >= SCHED_BIG_TOL) {
			t->big |= 1ull << c;
			t->nbig++;
		}
	}
	if (!any || t->nbig == t->npresent)
		return 0;
	return t->nbig;
}

/*
 * Read root/cpuN/cpu_capacity and root/cpuN/cpufreq/cpuinfo_max_freq for the
 * CPUs in `allowed` (a mask; ~0 for all). root is normally
 * /sys/devices/system/cpu; CHARSIU_SYSFS_CPU replaces it so the test can
 * walk a fake RK3588 on a desk that has no cpufreq at all.
 */
static inline int sched_topo_read(struct sched_topo *t, const char *root, uint64_t allowed)
{
	char path[384];

	memset(t, 0, sizeof(*t));
	for (int c = 0; c < SCHED_CPUS; c++) {
		snprintf(path, sizeof(path), "%s/cpu%d", root, c);
		if (access(path, F_OK))
			continue;
		/* cpu0 usually has no online file: absent reads as online */
		snprintf(path, sizeof(path), "%s/cpu%d/online", root, c);
		if (!access(path, F_OK) && !sched_read_long(path))
			continue;
		if (!(allowed >> c & 1))
			continue;
		snprintf(path, sizeof(path), "%s/cpu%d/cpu_capacity", root, c);
		t->cap[c] = sched_read_long(path);
		snprintf(path, sizeof(path), "%s/cpu%d/cpufreq/cpuinfo_max_freq", root, c);
		t->khz[c] = sched_read_long(path);
		t->present[c] = 1;
		t->ncpu = c + 1;
	}
	return sched_topo_classify(t);
}

/* "0-3 cap 414 1800 MHz, 4-7 cap 1024 2352 MHz": the classes, for the one line */
static inline void sched_topo_describe(const struct sched_topo *t, char *buf, size_t len)
{
	size_t o = 0;
	unsigned char done[SCHED_CPUS] = { 0 };

	buf[0] = 0;
	for (int c = 0; c < t->ncpu && o + 48 < len; c++) {
		int a = -1, b = -1, list = 0;

		if (!t->present[c] || done[c])
			continue;
		for (int d = c; d < t->ncpu; d++) {
			if (!t->present[d] || t->cap[d] != t->cap[c] || t->khz[d] != t->khz[c])
				continue;
			done[d] = 1;
			if (a < 0) {
				a = b = d;
			} else if (d == b + 1) {
				b = d;
			} else {
				list = 1;
				b = d;
			}
		}
		o += (size_t)snprintf(buf + o, len - o, "%s%d%s%d%s", o ? ", " : "", a,
				      list ? ".." : "-", b, list ? "(gaps)" : "");
		if (t->cap[c])
			o += (size_t)snprintf(buf + o, len - o, " cap %ld", t->cap[c]);
		if (t->khz[c])
			o += (size_t)snprintf(buf + o, len - o, " %ld MHz", t->khz[c] / 1000);
		if (o < len && t->big >> c & 1)
			o += (size_t)snprintf(buf + o, len - o, " (fast)");
	}
}

/* ---- chunks ------------------------------------------------------------- */

/*
 * The next chunk for a CPU of relative speed `speed` (0 .. 1) when `left`
 * items remain of a job of `n` on `threads` threads: left / (2 threads),
 * scaled by speed, never below a floor of n / (16 threads) scaled the same
 * way (so a long job is not cut into thousands of takes), never below one
 * grain, a multiple of the grain, at most `left`. The fastest CPU's first
 * chunk is twice the fixed split's n / (4 threads); its last ones are an
 * eighth of it.
 */
static inline uint64_t sched_chunk(uint64_t left, uint64_t n, unsigned threads, double speed,
				   unsigned grain)
{
	uint64_t c, floor_;
	double s = speed < 0.05 ? 0.05 : speed > 1.0 ? 1.0 : speed;

	if (!threads)
		threads = 1;
	if (!grain)
		grain = 1;
	c = (uint64_t)((double)left * s / (2.0 * threads));
	floor_ = (uint64_t)((double)n * s / (16.0 * threads));
	if (c < floor_)
		c = floor_;
	if (c < 1)
		c = 1;
	c = (c + grain - 1) / grain * grain;
	if (c > left)
		c = left;
	return c;
}

/*
 * One job's per thread record: the CPU it ran on last, and the ticks and
 * items it spent. sched_speed_update folds a job into the per CPU speeds.
 */
struct sched_slot {
	int cpu;
	uint64_t ticks, items;
	char pad[64 - sizeof(int) - 2 * sizeof(uint64_t)];
};

/*
 * speed[cpu] in 1/1024ths. A thread that spent at least min_ticks gives its
 * CPU a sample: the fastest such thread's ticks an item over its own, folded
 * in with weight 1/8. The fastest thread's CPU moves towards 1024. Returns
 * how many CPUs were updated.
 */
static inline int sched_speed_update(unsigned *speed, const struct sched_slot *s, unsigned nslot,
				     uint64_t min_ticks)
{
	double best = 0;
	int nup = 0;

	for (unsigned i = 0; i < nslot; i++) {
		double tpi;

		if (s[i].ticks < min_ticks || !s[i].items || s[i].cpu < 0 ||
		    s[i].cpu >= SCHED_CPUS)
			continue;
		tpi = (double)s[i].ticks / (double)s[i].items;
		if (best == 0 || tpi < best)
			best = tpi;
	}
	if (best == 0)
		return 0;
	for (unsigned i = 0; i < nslot; i++) {
		double r;
		unsigned v, old;

		if (s[i].ticks < min_ticks || !s[i].items || s[i].cpu < 0 ||
		    s[i].cpu >= SCHED_CPUS)
			continue;
		r = best / ((double)s[i].ticks / (double)s[i].items);
		v = (unsigned)(r * 1024.0 + 0.5);
		if (v < 51)
			v = 51;
		old = __atomic_load_n(&speed[s[i].cpu], __ATOMIC_RELAXED);
		__atomic_store_n(&speed[s[i].cpu], (old * 7 + v + 4) / 8, __ATOMIC_RELAXED);
		nup++;
	}
	return nup;
}

/*
 * CHARSIU_SCHED_SLOW="0-2:3,5:2": an item on CPUs 0..2 takes three times as
 * long, on CPU 5 twice. The desk is homogeneous, so this is how a big.LITTLE
 * part, or a core something else is busy on, is put in front of the pool:
 * after a chunk the taker spins (factor - 1) times what the chunk took.
 * factor[] is in 1/16ths, 16 = no change. Returns how many CPUs it slowed.
 */
static inline int sched_slow_parse(const char *spec, unsigned *factor16)
{
	int n = 0;
	const char *p = spec;

	for (int c = 0; c < SCHED_CPUS; c++)
		factor16[c] = 16;
	while (p && *p) {
		char *end;
		long a = strtol(p, &end, 10), b;
		double f;

		if (end == p)
			break;
		p = end;
		b = a;
		if (*p == '-') {
			b = strtol(p + 1, &end, 10);
			p = end;
		}
		if (*p != ':')
			break;
		f = strtod(p + 1, &end);
		p = end;
		for (long c = a; c <= b; c++)
			if (c >= 0 && c < SCHED_CPUS && f >= 1.0) {
				factor16[c] = (unsigned)(f * 16.0 + 0.5);
				n++;
			}
		while (*p == ',' || *p == ' ')
			p++;
	}
	return n;
}

/* ---- the RK3588 CPU share ----------------------------------------------- */

#define SCHED_STEPS 16          /* the share in sixteenths of a core's channels */
#define SCHED_CORES 4
#define SCHED_ROUND_MAX 8       /* votes a round, at most */
#define SCHED_ROUNDS_MAX 14     /* a core that has not settled by then stops */
#define SCHED_VERIFY 16         /* calls an arm in the check */
#define SCHED_ARMS 3

enum { SCHED_SEARCH, SCHED_VERIFY_PHASE, SCHED_FROZEN };

/*
 * One call shape's controller.
 *
 * THE SEARCH. A round is up to SCHED_ROUND_MAX calls of the shape, or one
 * token's worth (the calls between two sightings of the shape's first
 * tensor), every core at step cur[c]: the CPU takes cur / SCHED_STEPS of that
 * core's channels. At the end of a round each core moves on the majority of
 * its votes: "still running when the CPU finished" (+) means the CPU can take
 * more, anything else that it took too much. The move is delta steps, delta
 * starting at 4 and halving at every change of direction, down to 1; a core
 * is settled at its second change of direction at delta 1, at the last step
 * where it still outlasted the CPU.
 *
 * NOT A BISECTION, AND THE DESK SAID WHY. Every core is searched at once and
 * the CPU's time is the sum of what all of them gave it, so the question one
 * core is asked moves while it is being asked; a bisection never revisits a
 * half it threw away, and on a synthetic three core call with one core at
 * 0.7 of the others' rate it froze 10% off the best split. Steps that halve
 * on a change of direction follow the moving answer.
 *
 * THE CHECK. Calls rotate over three arms, SCHED_VERIFY each: the settled
 * steps, one step more on every core that has one more, and no share; the
 * wall time is the call from its submits to the end of its waits. The best
 * median wins, and a share stays only if that median is below SCHED_KEEP of
 * no share's. That is where the DDR wall is caught: when the CPU's rows take
 * bandwidth the cores needed, the crossing still exists and the call is still
 * slower at it, which no balancing finds. The middle arm is there because
 * "the last step the cores outlast the CPU" and "the first step they do not"
 * straddle the crossing and either can be the faster.
 */
#define SCHED_KEEP 0.99

struct sched_split {
	const void *key;            /* the shape's first tensor, its token marker */
	unsigned ncores;
	int phase;
	unsigned cur[SCHED_CORES], delta[SCHED_CORES], flips[SCHED_CORES];
	int last[SCHED_CORES];      /* the previous round's direction, +1 / -1 / 0 */
	unsigned char done[SCHED_CORES];
	unsigned pos[SCHED_CORES], nvote, rounds;
	unsigned since, ptok;       /* calls since the key, calls a token */
	int seen_key;
	unsigned fin[SCHED_CORES];
	/* the check: arm 0 settled, 1 one step more, 2 no share */
	unsigned arm_step[SCHED_ARMS][SCHED_CORES];
	float wall[SCHED_ARMS][SCHED_VERIFY];
	unsigned nwall[SCHED_ARMS], arm;
	double med[SCHED_ARMS];
	int chose;                  /* the arm that won, -1 before the check */
	/*
	 * The cores' time and weight bytes in the calls where they finished
	 * last, alone [0] and beside the CPU's rows [1]: raw readings for the
	 * one line. A per byte rate from them would carry the call's fixed
	 * cost over fewer bytes in [1] and rise with no memory wall at all,
	 * so the decision is the check's wall times, not these.
	 */
	double npu_us[2], npu_bytes[2];
	unsigned long npu_n[2];
	unsigned long calls;
};

static inline void sched_split_init(struct sched_split *s, const void *key, unsigned ncores)
{
	memset(s, 0, sizeof(*s));
	s->key = key;
	s->chose = -1;
	s->ncores = ncores > SCHED_CORES ? SCHED_CORES : ncores;
	for (unsigned c = 0; c < s->ncores; c++) {
		s->cur[c] = SCHED_STEPS / 4;
		s->delta[c] = 4;
	}
}

/*
 * The steps the next call of this shape runs at, into step[]. Returns the
 * check arm during the check, -1 otherwise.
 */
static inline int sched_split_steps(struct sched_split *s, unsigned *step)
{
	if (s->phase == SCHED_SEARCH) {
		for (unsigned c = 0; c < s->ncores; c++)
			step[c] = s->cur[c];
		return -1;
	}
	if (s->phase == SCHED_VERIFY_PHASE) {
		for (unsigned c = 0; c < s->ncores; c++)
			step[c] = s->arm_step[s->arm][c];
		return (int)s->arm;
	}
	for (unsigned c = 0; c < s->ncores; c++)
		step[c] = s->fin[c];
	return -1;
}

static inline int sched_float_cmp(const void *a, const void *b)
{
	float x = *(const float *)a, y = *(const float *)b;

	return x < y ? -1 : x > y;
}

static inline double sched_median(float *v, unsigned n)
{
	if (!n)
		return 0;
	qsort(v, n, sizeof(*v), sched_float_cmp);
	return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* the end of a search round; 1 when the shape froze */
static inline int sched_split_close(struct sched_split *s)
{
	int all = 1, any = 0;

	s->rounds++;
	for (unsigned c = 0; c < s->ncores; c++) {
		int v = 2 * s->pos[c] > s->nvote ? 1 : -1;
		unsigned p = s->cur[c];

		s->pos[c] = 0;
		if (s->done[c])
			continue;
		if (s->last[c] && v != s->last[c]) {
			if (s->delta[c] == 1)
				s->flips[c]++;
			else
				s->delta[c] /= 2;
		}
		s->last[c] = v;
		/*
		 * A core at either end that keeps asking to go past it is
		 * settled. The search never stands at 0: with no share there
		 * is nothing to ask, so the lowest step asked is 1, and a core
		 * that says "too much" there settles at 0.
		 */
		if (s->flips[c] >= 2 || s->rounds >= SCHED_ROUNDS_MAX ||
		    (v > 0 && p == SCHED_STEPS) || (v < 0 && p == 1)) {
			s->done[c] = 1;
			s->fin[c] = v > 0 ? p : p - 1;
			continue;
		}
		if (v > 0)
			s->cur[c] = p + s->delta[c] > SCHED_STEPS ? SCHED_STEPS : p + s->delta[c];
		else
			s->cur[c] = p <= s->delta[c] ? 1 : p - s->delta[c];
		all = 0;
	}
	s->nvote = 0;
	if (!all)
		return 0;
	for (unsigned c = 0; c < s->ncores; c++) {
		s->arm_step[0][c] = s->fin[c];
		s->arm_step[1][c] = s->fin[c] < SCHED_STEPS ? s->fin[c] + 1 : s->fin[c];
		s->arm_step[2][c] = 0;
		any |= s->arm_step[1][c] > 0;
	}
	/* nothing to check: no core would give the CPU anything */
	s->phase = any ? SCHED_VERIFY_PHASE : SCHED_FROZEN;
	if (!any)
		s->chose = 2;
	return s->phase == SCHED_FROZEN;
}

/*
 * One call's outcome. key is the call's first tensor; busy[c] whether core
 * c was still running when the CPU's rows were done (the search), wall_us
 * the call from its submits to the end of its waits (the check), and npu_us
 * / npu_bytes the cores' time and weight bytes when they finished last (0
 * when unknown), `shared` whether the CPU had rows in it. `arm` is what
 * sched_split_steps returned for the call. Returns 1 when the shape froze.
 */
static inline int sched_split_record(struct sched_split *s, const void *key, int arm,
				     const unsigned char *busy, double wall_us, double npu_us,
				     double npu_bytes, int shared)
{
	s->calls++;
	if (npu_us > 0 && npu_bytes > 0) {
		s->npu_us[shared ? 1 : 0] += npu_us;
		s->npu_bytes[shared ? 1 : 0] += npu_bytes;
		s->npu_n[shared ? 1 : 0]++;
	}
	if (s->phase == SCHED_SEARCH) {
		unsigned target;

		if (key == s->key) {
			if (s->seen_key && !s->ptok)
				s->ptok = s->since;
			s->seen_key = 1;
			s->since = 0;
		}
		s->since++;
		for (unsigned c = 0; c < s->ncores; c++)
			s->pos[c] += busy[c] ? 1 : 0;
		s->nvote++;
		target = s->ptok && s->ptok < SCHED_ROUND_MAX ? s->ptok : SCHED_ROUND_MAX;
		if (s->nvote < target)
			return 0;
		return sched_split_close(s);
	}
	if (s->phase == SCHED_VERIFY_PHASE) {
		int best = 2;

		if (arm >= 0 && arm < SCHED_ARMS) {
			if (s->nwall[arm] < SCHED_VERIFY)
				s->wall[arm][s->nwall[arm]++] = (float)wall_us;
			s->arm = (s->arm + 1) % SCHED_ARMS;
		}
		for (int a = 0; a < SCHED_ARMS; a++)
			if (s->nwall[a] < SCHED_VERIFY)
				return 0;
		for (int a = 0; a < SCHED_ARMS; a++)
			s->med[a] = sched_median(s->wall[a], s->nwall[a]);
		for (int a = 0; a < 2; a++)
			if (s->med[a] < SCHED_KEEP * s->med[2] && s->med[a] < s->med[best])
				best = a;
		s->chose = best;
		for (unsigned c = 0; c < s->ncores; c++)
			s->fin[c] = s->arm_step[best][c];
		s->phase = SCHED_FROZEN;
		return 1;
	}
	return 0;
}

/* the fraction a step is, for the one line */
static inline double sched_step_frac(unsigned step)
{
	return (double)step / SCHED_STEPS;
}

#endif
