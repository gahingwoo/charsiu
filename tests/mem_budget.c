// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The memory budget's arithmetic (src/membudget.c), with no model and no
 * board: the need of a plan, the order of the ladder (full, release, layers,
 * cpu), that the layer step takes the most layers that fit, and the three
 * environment knobs (CHARSIU_MEM_AVAIL_MB, CHARSIU_MEM_MARGIN_MB and the
 * CHARSIU_MEM_BUDGET=0 opt-out). And what a person is shown instead of the
 * technical line: the sizes and their units, the context that would fit the
 * whole model, the plain sentences, and the technical line kept for /details
 * and printed only to whoever asked for it.
 *
 * The model is Phi-3.5-mini as the planner sees it on an RK3588 in w8a8 at
 * -c 2048, with the figures charsiu_run printed for it on the desk
 * (CHARSIU_MEM_VERBOSE=1): 32 layers of 111 MB device, 111 MB host codes,
 * 0.6 MB scales, 63 MB gguf; a head of 98 / 98 / 0.5 / 53 MB; KV and scratch
 * 2369 MB; 64 MB of NPU buffers; a 96 MB transient.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"

#define MiB (1024ull * 1024ull)

static int fails;

#define CHECK(cond, ...) do {                                   \
		if (!(cond)) {                                  \
			fprintf(stderr, "mem_budget: FAIL %s:%d: ", __FILE__, __LINE__); \
			fprintf(stderr, __VA_ARGS__);           \
			fputc('\n', stderr);                    \
			fails++;                                \
		}                                               \
	} while (0)

static struct charsiu_mem_unit unit[33];

static void phi(struct charsiu_mem_in *in, uint64_t avail_mb)
{
	memset(in, 0, sizeof(*in));
	unit[0] = (struct charsiu_mem_unit){ 98 * MiB, 98 * MiB, MiB / 2, 53 * MiB };
	for (unsigned i = 1; i < 33; i++)
		unit[i] = (struct charsiu_mem_unit){ 111 * MiB, 111 * MiB, 3 * MiB / 5,
						     63 * MiB };
	in->unit = unit;
	in->nunit = 33;
	in->fixed = 2369 * MiB;
	in->npu_fixed = 64 * MiB;
	in->transient = 96 * MiB;
	in->can_release = 1;
	in->avail = avail_mb * MiB;
	in->margin = charsiu_mem_margin(in->avail);
}

static void test_need(void)
{
	struct charsiu_mem_in in;
	uint64_t full, rel, cpu, two;

	phi(&in, 8000);
	full = charsiu_mem_need(&in, 33, 0);
	rel = charsiu_mem_need(&in, 33, 1);
	cpu = charsiu_mem_need(&in, 0, 0);
	two = charsiu_mem_need(&in, 3, 1);
	/* fixed + npu + every unit's dev + keep + host */
	CHECK(full == 2369 * MiB + 64 * MiB + (98 + 98) * MiB + MiB / 2
		      + 32 * ((111 + 111) * MiB + 3 * MiB / 5),
	      "full need %llu", (unsigned long long)full);
	/* released: no host codes, one transient */
	CHECK(rel == full - 98 * MiB - 32 * 111 * MiB + 96 * MiB,
	      "release need %llu", (unsigned long long)rel);
	/* the CPU alone: fixed and every unit's gguf, no NPU buffers */
	CHECK(cpu == 2369 * MiB + 53 * MiB + 32 * 63 * MiB,
	      "cpu need %llu", (unsigned long long)cpu);
	/* the head and two layers staged and released, 30 layers on the CPU */
	CHECK(two == 2369 * MiB + 64 * MiB + 96 * MiB + 98 * MiB + MiB / 2
		     + 2 * (111 * MiB + 3 * MiB / 5) + 30 * 63 * MiB,
	      "three units need %llu", (unsigned long long)two);
	/* more units than there are is all of them */
	CHECK(charsiu_mem_need(&in, 99, 0) == full, "units clamp");
}

static void test_ladder(void)
{
	struct charsiu_mem_in in;
	struct charsiu_mem_plan p;

	/* a 16 GB machine: nothing changes */
	phi(&in, 16000);
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_FULL && p.units == 33 && !p.release,
	      "16 GB: mode %s units %u", charsiu_mem_mode_name(p.mode), p.units);
	CHECK(p.need == p.need_full, "full need is need");

	/* the TSPI 4M, 7300 MB available: the host copies go, all stays on */
	phi(&in, 7300);
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_RELEASE && p.units == 33 && p.release,
	      "7300 MB: mode %s units %u", charsiu_mem_mode_name(p.mode), p.units);
	CHECK(p.need <= p.room && p.need_full > p.room, "release fits, full does not");

	/* tighter: some layers to the CPU, and the most that fit */
	phi(&in, 5600);
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_LAYERS && p.release, "5600 MB: mode %s",
	      charsiu_mem_mode_name(p.mode));
	CHECK(p.units > 1 && p.units < 33, "5600 MB: units %u", p.units);
	CHECK(charsiu_mem_need(&in, p.units, 1) <= p.room, "the chosen units fit");
	CHECK(charsiu_mem_need(&in, p.units + 1, 1) > p.room, "one more does not");

	/* without the release step, layers go sooner */
	phi(&in, 7300);
	in.can_release = 0;
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_LAYERS && !p.release, "no release: mode %s",
	      charsiu_mem_mode_name(p.mode));

	/* the TSPI 3M: not one layer fits beside the KV cache: the CPU */
	phi(&in, 3400);
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_CPU && p.units == 0, "3400 MB: mode %s units %u",
	      charsiu_mem_mode_name(p.mode), p.units);
	CHECK(p.need == p.need_cpu, "cpu need is need");

	/* nothing available at all: the CPU, and need > room is reported */
	phi(&in, 0);
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_CPU && p.room == 0, "0 MB: mode %s",
	      charsiu_mem_mode_name(p.mode));

	/* a unit that is cheaper staged than read from the gguf (int4 against
	 * q8_0): every layer that fits is staged, never fewer */
	phi(&in, 4000);
	for (unsigned i = 0; i < 33; i++)
		unit[i] = (struct charsiu_mem_unit){ 30 * MiB, 0, 0, 60 * MiB };
	in.fixed = 1000 * MiB;
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_FULL, "cheap units: mode %s",
	      charsiu_mem_mode_name(p.mode));
}

static void test_env(void)
{
	unsetenv("CHARSIU_MEM_MARGIN_MB");
	setenv("CHARSIU_MEM_AVAIL_MB", "1234", 1);
	CHECK(charsiu_mem_available() == 1234 * MiB, "CHARSIU_MEM_AVAIL_MB: %llu",
	      (unsigned long long)charsiu_mem_available());
	/* the margin: 256 MB, or a sixteenth when that is more */
	CHECK(charsiu_mem_margin(1234 * MiB) == 256 * MiB, "small margin");
	CHECK(charsiu_mem_margin(8192 * MiB) == 512 * MiB, "large margin");
	setenv("CHARSIU_MEM_MARGIN_MB", "100", 1);
	CHECK(charsiu_mem_margin(8192 * MiB) == 100 * MiB, "CHARSIU_MEM_MARGIN_MB");
	unsetenv("CHARSIU_MEM_MARGIN_MB");
	unsetenv("CHARSIU_MEM_AVAIL_MB");
	/* the real reading on a Linux desk is something */
	CHECK(charsiu_mem_available() > 0, "MemAvailable from /proc/meminfo");

	unsetenv("CHARSIU_MEM_BUDGET");
	CHECK(charsiu_mem_budget_on(), "on by default");
	setenv("CHARSIU_MEM_BUDGET", "0", 1);
	CHECK(!charsiu_mem_budget_on(), "CHARSIU_MEM_BUDGET=0 opts out");
	unsetenv("CHARSIU_MEM_BUDGET");
}


static void sizes_is(uint64_t need, uint64_t room, const char *want)
{
	char got[96];

	charsiu_mem_sizes(need, room, got, sizeof(got));
	CHECK(!strcmp(got, want), "sizes %llu/%llu: \"%s\", want \"%s\"",
	      (unsigned long long)need, (unsigned long long)room, got, want);
}

/* GB with one decimal from a gigabyte, MB below; need up, room down */
static void test_sizes(void)
{
	/* the two lines the request quoted: 9554 of 6755, 4545 of 3256 */
	sizes_is(9554 * MiB, 6755 * MiB, "needs 9.4 GB, 6.5 GB free");
	sizes_is(4545 * MiB, 3256 * MiB, "needs 4.5 GB, 3.1 GB free");
	/* one each side of a gigabyte: no "0.8 GB" */
	sizes_is(2200 * MiB, 900 * MiB, "needs 2.2 GB, 900 MB free");
	sizes_is(800 * MiB, 500 * MiB, "needs 800 MB, 500 MB free");
	sizes_is(4545 * MiB, 0, "needs 4.5 GB, 0 MB free");
	/* a need a hair over the room never prints as the same figure */
	sizes_is(6800 * MiB + 1, 6800 * MiB - 1, "needs 6.7 GB, 6.6 GB free");
	sizes_is(900 * MiB + 1, 900 * MiB - 1, "needs 901 MB, 899 MB free");
	/* exactly a gigabyte is a gigabyte */
	sizes_is(1024 * MiB, 1023 * MiB, "needs 1.0 GB, 1023 MB free");
}

/* phi3: 32 layers of 3072 KV floats, K and V, and 32 heads of scratch */
#define PHI_PER_CTX (32ull * 3072 * 2 * 4 + 32 * 4)

static uint64_t need_full_at(const struct charsiu_mem_in *in, unsigned c)
{
	struct charsiu_mem_in t = *in;

	t.fixed = in->fixed - in->per_ctx * (in->n_ctx - c);
	return charsiu_mem_need(&t, t.nunit, 0);
}

static void test_ctx_fit(void)
{
	struct charsiu_mem_in in;
	uint64_t room;
	unsigned c;

	/* no per-token figure: no suggestion */
	phi(&in, 9300);
	CHECK(charsiu_mem_ctx_fit(&in, 0, 0) == 0, "per_ctx 0: no context");

	/* 9300 MB: the weights leave room for 512 tokens and not 768 */
	phi(&in, 9300);
	in.n_ctx = 2048;
	in.per_ctx = PHI_PER_CTX;
	room = in.avail - in.margin;
	c = charsiu_mem_ctx_fit(&in, 0, 0);
	CHECK(c == 512, "9300 MB: context %u, want 512", c);
	CHECK(need_full_at(&in, c) <= room, "512 fits");
	CHECK(need_full_at(&in, c + 256) > room, "768 does not");

	/* 10000 MB, the same check by arithmetic, a multiple of 256 */
	phi(&in, 10000);
	in.n_ctx = 2048;
	in.per_ctx = PHI_PER_CTX;
	room = in.avail - in.margin;
	c = charsiu_mem_ctx_fit(&in, 0, 0);
	CHECK(c && c % 256 == 0 && c < 2048, "10000 MB: context %u", c);
	CHECK(need_full_at(&in, c) <= room, "%u fits", c);
	CHECK(need_full_at(&in, c + 256) > room, "%u does not", c + 256);

	/* the TSPI 4M, 7300 MB: the weights alone do not fit at any context */
	phi(&in, 7300);
	in.n_ctx = 2048;
	in.per_ctx = PHI_PER_CTX;
	CHECK(charsiu_mem_ctx_fit(&in, 0, 0) == 0, "7300 MB: no context fits");

	/* 9000 MB: only about 290 tokens fit, too short to suggest */
	phi(&in, 9000);
	in.n_ctx = 2048;
	in.per_ctx = PHI_PER_CTX;
	CHECK(charsiu_mem_ctx_fit(&in, 0, 0) == 0, "9000 MB: under 512, none");

	/* 16 GB: the full plan fits already, nothing smaller to suggest */
	phi(&in, 16000);
	in.n_ctx = 2048;
	in.per_ctx = PHI_PER_CTX;
	CHECK(charsiu_mem_ctx_fit(&in, 0, 0) == 0, "16 GB: fits, none");

	/* an extra that grows with the context counts against it */
	phi(&in, 10000);
	in.n_ctx = 2048;
	in.per_ctx = PHI_PER_CTX;
	c = charsiu_mem_ctx_fit(&in, 0, 0);
	CHECK(charsiu_mem_ctx_fit(&in, 2048ull * 393216, 393216) < c,
	      "a mirror makes the context smaller");
}

/*
 * The context an unchosen one is lowered to (charsiu_mem_ctx_npu). Phi-3.5 on
 * the TaishanPi 4M, 7205 MB available, priced at 4096 tokens as charsiu_run
 * with no -c did in r513: the CPU plan, and at 2816 the release plan.
 */
static void test_ctx_npu(void)
{
	struct charsiu_mem_in in, t;
	struct charsiu_mem_plan p;
	unsigned c;

	phi(&in, 7205);
	in.n_ctx = 4096;
	in.per_ctx = PHI_PER_CTX;
	in.fixed += PHI_PER_CTX * 2048;
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_CPU || p.mode == CHARSIU_MEM_LAYERS,
	      "4096 on 7205 MB: no plan with every weight, got %s",
	      charsiu_mem_mode_name(p.mode));
	c = charsiu_mem_ctx_npu(&in, 1024, &t);
	CHECK(c && c % 256 == 0 && c < 4096 && c >= 2048,
	      "7205 MB: context %u", c);
	CHECK(t.n_ctx == c && t.fixed == in.fixed - PHI_PER_CTX * (4096 - c),
	      "the inputs are priced at %u", c);
	charsiu_mem_plan(&t, &p);
	CHECK(p.mode == CHARSIU_MEM_RELEASE, "%u: release, got %s", c,
	      charsiu_mem_mode_name(p.mode));
	t.fixed += PHI_PER_CTX * 256;
	t.n_ctx += 256;
	charsiu_mem_plan(&t, &p);
	CHECK(p.mode != CHARSIU_MEM_RELEASE && p.mode != CHARSIU_MEM_FULL,
	      "%u: does not fit every weight", c + 256);

	/* a plan that fits already: nothing to lower */
	phi(&in, 7205);
	in.n_ctx = 2048;
	in.per_ctx = PHI_PER_CTX;
	CHECK(charsiu_mem_ctx_npu(&in, 1024, NULL) == 0, "2048 fits: none");

	/* the floor: 4 GB has no NPU plan down to 1024 */
	phi(&in, 4000);
	in.n_ctx = 4096;
	in.per_ctx = PHI_PER_CTX;
	in.fixed += PHI_PER_CTX * 2048;
	CHECK(charsiu_mem_ctx_npu(&in, 1024, NULL) == 0, "4000 MB: none");

	/* no per-token figure: none */
	phi(&in, 7205);
	in.fixed += PHI_PER_CTX * 2048;
	CHECK(charsiu_mem_ctx_npu(&in, 1024, NULL) == 0, "per_ctx 0: none");
}

/*
 * Qwen3-0.6B Q8_0 at -c 2048 on a 4 GB RK3576 under Windows, in the figures it
 * printed: 1306 MB on the NPU, 1341 on the CPU, 1310 available.
 */
static void qwen(struct charsiu_mem_in *in, uint64_t avail_mb)
{
	memset(in, 0, sizeof(*in));
	for (unsigned i = 0; i < 29; i++)
		unit[i] = (struct charsiu_mem_unit){ 15 * MiB, 0, 0, 20 * MiB };
	in->unit = unit;
	in->nunit = 29;
	in->fixed = 761 * MiB;
	in->npu_fixed = 110 * MiB;
	in->n_ctx = 2048;
	in->per_ctx = 28ull * 1024 * 12 + 16 * 4;
	in->avail = avail_mb * MiB;
	in->margin = charsiu_mem_margin(in->avail);
}

static void test_tight(void)
{
	struct charsiu_mem_in in, t;
	struct charsiu_mem_plan p;
	unsigned c;

	/* a chosen context: neither fits, the NPU needs less and is available */
	qwen(&in, 1310);
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_CPU && p.need_cpu > p.room && p.need_full == 1306 * MiB,
	      "1310 MB: mode %s", charsiu_mem_mode_name(p.mode));
	CHECK(charsiu_mem_tight(&in, &p) == 1 && p.mode == CHARSIU_MEM_FULL &&
	      p.units == 29 && p.need == p.need_full, "1310 MB: the NPU");
	/* one nobody chose gives way first, and then there is nothing to do */
	c = charsiu_mem_ctx_npu(&in, 1024, &t);
	CHECK(c >= 1024 && c < 2048, "1310 MB: context %u", c);
	charsiu_mem_plan(&t, &p);
	CHECK(p.mode == CHARSIU_MEM_FULL && !charsiu_mem_tight(&t, &p),
	      "%u fits as it is", c);
	/* 1200 MB: 944 after the margin, 970 needed at the floor. No context
	 * fits, and the floor on the NPU is still better than the CPU */
	qwen(&in, 1200);
	CHECK(charsiu_mem_ctx_npu(&in, 1024, NULL) == 0, "1200 MB: none fits");
	CHECK(charsiu_mem_ctx_tight(&in, 1024, &t) == 1 && t.n_ctx == 1024 &&
	      t.fixed == in.fixed - in.per_ctx * 1024, "1200 MB: the floor");
	charsiu_mem_plan(&t, &p);
	CHECK(charsiu_mem_tight(&t, &p) == 1 && p.mode == CHARSIU_MEM_FULL &&
	      p.need <= t.avail, "1200 MB: the NPU at 1024");
	/* 900 MB: not even that is there */
	qwen(&in, 900);
	CHECK(charsiu_mem_ctx_tight(&in, 1024, &t) == 0, "900 MB: the CPU");
	/* a context at the floor already has nothing to give */
	qwen(&in, 1200);
	in.n_ctx = 1024;
	CHECK(charsiu_mem_ctx_tight(&in, 1024, &t) == 0, "at the floor: none");
	/* more than there is: still the CPU */
	qwen(&in, 1300);
	charsiu_mem_plan(&in, &p);
	CHECK(!charsiu_mem_tight(&in, &p) && p.mode == CHARSIU_MEM_CPU,
	      "1300 MB: the CPU");
	/* the NPU needs more than the CPU: the CPU, though both are over */
	qwen(&in, 1310);
	in.npu_fixed += 60 * MiB;
	in.fixed -= 60 * MiB;
	charsiu_mem_plan(&in, &p);
	CHECK(!charsiu_mem_tight(&in, &p) && p.mode == CHARSIU_MEM_CPU,
	      "the CPU needs less: the CPU");
	/* a CPU plan that fits is kept */
	phi(&in, 4950);
	in.can_release = 0;
	for (unsigned i = 0; i < 33; i++)
		unit[i].dev = 400 * MiB;
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_CPU && p.need_cpu <= p.room &&
	      !charsiu_mem_tight(&in, &p), "a CPU plan that fits stays: %s",
	      charsiu_mem_mode_name(p.mode));
}

static int has(const char *s, const char *what)
{
	return strstr(s, what) != NULL;
}

static int ascii(const char *s)
{
	for (; *s; s++)
		if ((unsigned char)*s > 126 || (unsigned char)*s < 32)
			return 0;
	return 1;
}

static void test_plain(void)
{
	struct charsiu_mem_plan p;
	char l1[512], l2[512];
	unsigned n;

	memset(&p, 0, sizeof(p));
	p.need_full = 9554 * MiB;
	p.need_cpu = 3000 * MiB;
	p.room = 6755 * MiB;

	/* the full plan, the mirror fitting: nothing to say */
	p.mode = CHARSIU_MEM_FULL;
	CHECK(charsiu_mem_plain(&p, 32, 0, 0, 0, l1, l2, sizeof(l1)) == 0 && !l1[0],
	      "full: no line");
	/* the mirror alone */
	n = charsiu_mem_plain(&p, 32, 1, 0, 0, l1, l2, sizeof(l1));
	CHECK(n == 1 && has(l1, "long prompts are slower") && !has(l1, "GB"),
	      "full, mirror off: \"%s\"", l1);

	/* release, one-shot, no context: one line ending with --details */
	p.mode = CHARSIU_MEM_RELEASE;
	p.release = 1;
	n = charsiu_mem_plain(&p, 32, 0, 0, 0, l1, l2, sizeof(l1));
	CHECK(n == 1 && !l2[0], "release: %u lines", n);
	CHECK(!strcmp(l1, "charsiu: this model needs more memory than is free "
		      "(needs 9.4 GB, 6.5 GB free), so it keeps one copy of its "
		      "weights instead of two and runs a little slower. Run with "
		      "--details to see why."), "release: \"%s\"", l1);
	/* ... and in a conversation it points at /details */
	charsiu_mem_plain(&p, 32, 0, 0, 1, l1, l2, sizeof(l1));
	CHECK(has(l1, "/details shows why.") && !has(l1, "--details"),
	      "release, chat: \"%s\"", l1);
	/* the mirror too: still one line */
	n = charsiu_mem_plain(&p, 32, 1, 0, 0, l1, l2, sizeof(l1));
	CHECK(n == 1 && has(l1, "Long prompts are slower too."),
	      "release + mirror: \"%s\"", l1);

	/* layers, with a context that fits: two lines */
	p.mode = CHARSIU_MEM_LAYERS;
	p.units = 13;
	n = charsiu_mem_plain(&p, 32, 0, 1024, 0, l1, l2, sizeof(l1));
	CHECK(n == 2, "layers + context: %u lines", n);
	CHECK(!strcmp(l1, "charsiu: this model is too big for the NPU here "
		      "(needs 9.4 GB, 6.5 GB free): 12 of its 32 layers run on "
		      "the NPU and the rest on the CPU, which is slower."),
	      "layers: \"%s\"", l1);
	CHECK(!strcmp(l2, "charsiu: With -c 1024 it would all fit on the NPU. "
		      "Run with --details to see why."), "layers ctx: \"%s\"", l2);
	charsiu_mem_plain(&p, 32, 0, 1024, 1, l1, l2, sizeof(l1));
	CHECK(!strcmp(l2, "charsiu: With /set context 1024 it would all fit on "
		      "the NPU. /details shows why."), "layers ctx, chat: \"%s\"", l2);
	/* the head alone */
	p.units = 1;
	charsiu_mem_plain(&p, 32, 0, 0, 0, l1, l2, sizeof(l1));
	CHECK(has(l1, "only its output layer runs on the NPU") &&
	      has(l1, "much slower"), "head alone: \"%s\"", l1);

	/* the CPU: the second request line, in the plain form */
	p.mode = CHARSIU_MEM_CPU;
	p.units = 0;
	p.need_full = 4545 * MiB;
	p.room = 3256 * MiB;
	p.need_cpu = 4396 * MiB;
	n = charsiu_mem_plain(&p, 28, 0, 0, 0, l1, l2, sizeof(l1));
	CHECK(n == 1 && !strcmp(l1, "charsiu: this model is too big for the NPU "
		      "here (needs 4.5 GB, 3.1 GB free), so it runs on the CPU, "
		      "which is much slower, and it may run out of memory even "
		      "there. Run with --details to see why."), "cpu: \"%s\"", l1);
	p.need_cpu = 2000 * MiB;
	charsiu_mem_plain(&p, 28, 0, 0, 0, l1, l2, sizeof(l1));
	CHECK(!has(l1, "run out of memory"), "cpu that fits: \"%s\"", l1);
	CHECK(ascii(l1) && ascii(l2), "plain lines are ASCII");

	charsiu_mem_plain_floor(300 * MiB, 0, l1, sizeof(l1));
	CHECK(!strcmp(l1, "charsiu: memory ran low while loading (300 MB free), "
		      "so the rest of the model stays on the CPU, which is "
		      "slower. Run with --details to see why."), "floor: \"%s\"", l1);
	charsiu_mem_plain_floor(300 * MiB, 1, l1, sizeof(l1));
	CHECK(has(l1, "/details shows why."), "floor, chat: \"%s\"", l1);
}

/* what charsiu_mem_say wrote to stderr, with the switches as they are */
static void say_captured(const struct charsiu_mem_in *in,
			 const struct charsiu_mem_plan *p, char *out, size_t max)
{
	char path[] = "/tmp/mem_budget.XXXXXX";
	int fd = mkstemp(path), keep = dup(2);
	ssize_t n;

	fflush(stderr);
	dup2(fd, 2);
	charsiu_mem_say(in, p, 32, "int8 w8a8 at -c 2048 (rk3588)");
	fflush(stderr);
	dup2(keep, 2);
	close(keep);
	lseek(fd, 0, SEEK_SET);
	n = read(fd, out, max - 1);
	out[n > 0 ? n : 0] = 0;
	close(fd);
	unlink(path);
}

/*
 * THE TECHNICAL LINE IS KEPT, word for word, and printed only to whoever asked:
 * the running commentary is off here (CHARSIU_DIAG=0, what a conversation and
 * a front-door question have), so nothing prints until --details.
 */
static void test_details(void)
{
	struct charsiu_mem_in in;
	struct charsiu_mem_plan p;
	char got[1024];
	const char *line;
	unsigned n0;
	/* the request's first example, at this model's figures */
	const char *want = "charsiu: memory: int8 w8a8 at -c 2048 (rk3588) needs "
		"9753 MB with a host copy of every weight and 7300 MB is "
		"available (6844 after the margin): the host copies are dropped "
		"after staging (6199 MB)";

	unsetenv("CHARSIU_DETAILS");
	unsetenv("CHARSIU_MEM_VERBOSE");
	CHECK(!charsiu_diag(), "CHARSIU_DIAG=0 is in force");
	CHECK(!charsiu_mem_technical(), "nobody asked for the technical line");
	charsiu_details_clear();

	phi(&in, 7300);
	charsiu_mem_plan(&in, &p);
	say_captured(&in, &p, got, sizeof(got));
	CHECK(!got[0], "quiet: the technical line is not printed (\"%s\")", got);
	CHECK(charsiu_details_count() == 1, "it is recorded: %u",
	      charsiu_details_count());
	line = charsiu_details_line(0);
	CHECK(line && !strncmp(line, want, strlen(want)) &&
	      has(line, "CHARSIU_MEM_BUDGET=0 to keep them") && !has(line, "\n"),
	      "recorded: \"%s\"", line ? line : "(none)");

	/* the same line again is not a second line */
	say_captured(&in, &p, got, sizeof(got));
	CHECK(charsiu_details_count() == 1, "recorded once: %u",
	      charsiu_details_count());

	/* --details: printed as well, the same text plus its newline */
	setenv("CHARSIU_DETAILS", "1", 1);
	CHECK(charsiu_mem_technical(), "CHARSIU_DETAILS=1 asks for it");
	say_captured(&in, &p, got, sizeof(got));
	CHECK(line && !strncmp(got, line, strlen(line)) &&
	      !strcmp(got + strlen(line), "\n"), "--details prints: \"%s\"", got);
	unsetenv("CHARSIU_DETAILS");

	/* the full plan records its line and prints nothing */
	phi(&in, 16000);
	charsiu_mem_plan(&in, &p);
	n0 = charsiu_details_count();
	say_captured(&in, &p, got, sizeof(got));
	CHECK(!got[0], "full: nothing printed");
	CHECK(charsiu_details_count() == n0 + 1 &&
	      has(charsiu_details_line(n0), "all on the NPU"), "full: recorded");
	/* still nothing printed with --details off and the commentary off,
	 * and with --details on the full plan stays quiet too */
	setenv("CHARSIU_DETAILS", "1", 1);
	say_captured(&in, &p, got, sizeof(got));
	CHECK(!got[0], "full, --details: nothing printed (\"%s\")", got);
	unsetenv("CHARSIU_DETAILS");

	/* charsiu_details_say records and prints; add only records */
	charsiu_details_clear();
	charsiu_details_add("charsiu: one %d\n", 1);
	charsiu_details_add("charsiu: one 1");
	CHECK(charsiu_details_count() == 1 &&
	      !strcmp(charsiu_details_line(0), "charsiu: one 1"),
	      "add: trailing newline dropped, once");
	CHECK(charsiu_details_line(1) == NULL, "past the end is NULL");
	charsiu_details_clear();
}

int main(void)
{
	/* the commentary off, as a conversation has it, before anything reads it */
	setenv("CHARSIU_DIAG", "0", 1);
	test_need();
	test_ladder();
	test_env();
	test_sizes();
	test_ctx_fit();
	test_ctx_npu();
	test_tight();
	test_plain();
	test_details();
	if (fails) {
		fprintf(stderr, "mem_budget: %d failed\n", fails);
		return 1;
	}
	printf("mem_budget: need, ladder, knobs, plain lines and details as specified\n");
	return 0;
}
