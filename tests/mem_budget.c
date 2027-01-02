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
 * and printed only to whoever asked for it. And which goes first on an RK3576
 * short of memory, eight-bit k and v or the context: the rule on figures, then
 * llama_state_new itself on files with a real model's shapes and no weights.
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

/* the tight plan's last tensors are staged: what is left before each one is
 * never under the floor where staging stops */
static void test_floor(void)
{
	struct charsiu_mem_unit u[2] = {
		{ .dev = 300 * MiB, .gguf = 320 * MiB },
		{ .dev = 300 * MiB, .gguf = 320 * MiB },
	};
	struct charsiu_mem_in in = {
		.unit = u, .nunit = 2, .fixed = 70 * MiB, .npu_fixed = 10 * MiB,
		.avail = 690 * MiB, .margin = 256 * MiB, .n_ctx = 128,
	};
	struct charsiu_mem_plan p;

	charsiu_mem_plan(&in, &p);
	CHECK(charsiu_mem_floor(&in, &p) == 128 * MiB, "the CPU: half the margin");
	CHECK(charsiu_mem_tight(&in, &p) == 1 && p.units == 2, "690 MB: the NPU");
	CHECK(charsiu_mem_floor(&in, &p) <= in.avail - 610 * MiB,
	      "690 MB: 80 left with the weights in, the floor is %llu",
	      (unsigned long long)(charsiu_mem_floor(&in, &p) >> 20));
	/* 30 MB left is under any floor: not all on the NPU, so not said */
	in.fixed = 20 * MiB;
	in.avail = 640 * MiB;
	charsiu_mem_plan(&in, &p);
	CHECK(!charsiu_mem_tight(&in, &p), "640 MB: 30 left, the CPU");
	/* plenty: as before */
	in.avail = 2000 * MiB;
	charsiu_mem_plan(&in, &p);
	CHECK(p.mode == CHARSIU_MEM_FULL && charsiu_mem_floor(&in, &p) == 128 * MiB,
	      "2000 MB: half the margin");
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
	/* a system that pages out: whole on the NPU up to a share of the board */
	qwen(&in, 100);
	charsiu_mem_plan(&in, &p);
	CHECK(!charsiu_mem_shared(&in, &p, 4000 * MiB, 0) && p.mode == CHARSIU_MEM_CPU,
	      "no share: the CPU");
	CHECK(!charsiu_mem_shared(&in, &p, 4000 * MiB, 32) && p.mode == CHARSIU_MEM_CPU,
	      "1280 MB of 4000: the CPU");
	CHECK(charsiu_mem_shared(&in, &p, 4000 * MiB, 33) == 1 && p.mode == CHARSIU_MEM_FULL &&
	      p.units == 29 && p.need == 1306 * MiB, "1320 MB of 4000: the NPU");
	CHECK(!charsiu_mem_shared(&in, &p, 4000 * MiB, 33), "a whole plan is left alone");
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

/*
 * SmolLM2-1.7B on a TaishanPi 3M (4 GB) as the plan prices it at 4096 tokens:
 * all int4, and with k and v at eight bits (another 4 MB a layer). One token
 * is 24 layers * 2048 * 12 bytes and 32 heads of scratch.
 */
#define SMOL_PER_CTX (24ull * 2048 * 12 + 32 * 4)

static void smol(struct charsiu_mem_in *in, struct charsiu_mem_unit *u, int kv8,
		 uint64_t avail_mb, unsigned n_ctx)
{
	memset(in, 0, sizeof(*in));
	u[0] = (struct charsiu_mem_unit){ 51 * MiB, 0, MiB / 2, 53 * MiB };
	for (unsigned i = 1; i < 25; i++)
		u[i] = (struct charsiu_mem_unit){ (kv8 ? 42 : 38) * MiB, 0,
						  MiB / 3, 37 * MiB };
	in->unit = u;
	in->nunit = 25;
	in->per_ctx = SMOL_PER_CTX;
	in->n_ctx = n_ctx;
	in->fixed = 65 * MiB + SMOL_PER_CTX * n_ctx;
	in->npu_fixed = 112 * MiB;
	in->avail = avail_mb * MiB;
	in->margin = charsiu_mem_margin(in->avail);
}

static void test_kv8(void)
{
	static struct charsiu_mem_unit u8[25], u4[25];
	struct charsiu_mem_in k, w, out;
	struct charsiu_mem_plan p;
	unsigned c8, c4;

	/* the board's case: 3584 all int4, 3328 with k and v at eight bits.
	 * The order before this gave the eight bits up here */
	smol(&k, u8, 1, 3511, 4096);
	smol(&w, u4, 0, 3511, 4096);
	charsiu_mem_plan(&k, &p);
	CHECK(p.mode == CHARSIU_MEM_LAYERS || p.mode == CHARSIU_MEM_CPU,
	      "smol at 4096: %s", charsiu_mem_mode_name(p.mode));
	CHECK(charsiu_mem_ctx_npu(&w, 1024, NULL) == 3584, "smol int4: %u",
	      charsiu_mem_ctx_npu(&w, 1024, NULL));
	CHECK(charsiu_mem_kv8(&k, &w, 1, &out) == 1 && out.n_ctx == 3328 &&
	      out.unit == u8 && out.fixed == k.fixed - SMOL_PER_CTX * (4096 - 3328),
	      "smol, no -c: eight bits at %u", out.n_ctx);
	charsiu_mem_plan(&out, &p);
	CHECK(p.mode == CHARSIU_MEM_FULL && p.units == 25, "smol at 3328: %s",
	      charsiu_mem_mode_name(p.mode));
	/* -c 4096 is the caller's: the context stays and the eight bits go */
	CHECK(charsiu_mem_kv8(&k, &w, 0, &out) == 0, "smol -c 4096: all int4");
	/* what fits is kept as it is, chosen or not */
	smol(&k, u8, 1, 3511, 2048);
	smol(&w, u4, 0, 3511, 2048);
	CHECK(charsiu_mem_kv8(&k, &w, 0, &out) == 1 && out.n_ctx == 2048,
	      "smol -c 2048: eight bits");
	CHECK(charsiu_mem_kv8(&k, &w, 1, &out) == 1 && out.n_ctx == 2048,
	      "smol trained at 2048: eight bits");

	/* from nothing fitting to all of it: the limit, and nothing but
	 * a context that fits comes out */
	for (unsigned mb = 1000; mb <= 5000; mb += 17) {
		int keep, fits4;

		smol(&k, u8, 1, mb, 4096);
		smol(&w, u4, 0, mb, 4096);
		keep = charsiu_mem_kv8(&k, &w, 1, &out);
		charsiu_mem_plan(&w, &p);
		fits4 = p.mode == CHARSIU_MEM_FULL;
		c4 = fits4 ? 4096 : charsiu_mem_ctx_npu(&w, 1024, NULL);
		charsiu_mem_plan(&k, &p);
		c8 = p.mode == CHARSIU_MEM_FULL ? 4096
						: charsiu_mem_ctx_npu(&k, 1024, NULL);
		CHECK(keep == (c8 && (c8 >= 2048 || 4 * c8 >= 3 * c4)),
		      "%u MB: keep %d, %u against %u", mb, keep, c8, c4);
		CHECK(c8 + 512 >= c4 || !c8, "%u MB: costs %u tokens", mb, c4 - c8);
		if (!keep)
			continue;
		charsiu_mem_plan(&out, &p);
		CHECK(out.n_ctx == c8 && p.mode == CHARSIU_MEM_FULL,
		      "%u MB: %u does not fit", mb, out.n_ctx);
	}

	/* under 2048 a third of the context is too much: 1024 against 1536 */
	for (unsigned i = 1; i < 25; i++)
		u8[i].dev = 46 * MiB;
	smol(&w, u4, 0, 2300, 4096);
	k = w;
	k.unit = u8;
	c4 = charsiu_mem_ctx_npu(&w, 1024, NULL);
	c8 = charsiu_mem_ctx_npu(&k, 1024, NULL);
	CHECK(c4 == 1536 && c8 == 1024, "2300 MB: %u and %u", c4, c8);
	CHECK(charsiu_mem_kv8(&k, &w, 1, &out) == 0, "1024 for 1536: all int4");
}

/*
 * A gguf with a model's shapes and none of its weights: the header, and a hole
 * where the tensors are. The plan reads the shapes and nothing multiplies.
 */
struct shape {
	const char *name, *arch;
	unsigned layers, embd, heads, kv, hd, ff, vocab, train, tied, type;
};

static void w32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wstr(FILE *f, const char *s)
{
	w64(f, strlen(s));
	fwrite(s, 1, strlen(s), f);
}

static uint64_t tensor(FILE *f, const char *name, unsigned type, uint64_t k,
		       uint64_t n, uint64_t off)
{
	uint64_t b = k * n;

	b = type == GGML_F32 ? b * 4 : type == GGML_Q8_0 ? b / 32 * 34 :
	    type == GGML_Q4_1 ? b / 32 * 20 : b / 32 * 18;
	wstr(f, name);
	w32(f, 2);
	w64(f, k);
	w64(f, n);
	w32(f, type);
	w64(f, off);
	return (off + b + 31) & ~31ull;
}

static int hollow_gguf(const char *path, const struct shape *m)
{
	const char *key[] = { "embedding_length", "block_count",
		"attention.head_count", "attention.head_count_kv",
		"attention.key_length", "feed_forward_length", "context_length",
		"rope.dimension_count" };
	uint32_t val[] = { m->embd, m->layers, m->heads, m->kv, m->hd, m->ff,
			   m->train, m->hd };
	uint64_t off = 0, q = (uint64_t)m->heads * m->hd, kv = (uint64_t)m->kv * m->hd;
	int gem = !strcmp(m->arch, "gemma3"), phi3 = !strcmp(m->arch, "phi3");
	char nm[96];
	FILE *f = fopen(path, "wb");

	if (!f)
		return -1;
	fwrite("GGUF", 1, 4, f);
	w32(f, 3);
	w64(f, 2 + !m->tied + (uint64_t)m->layers * (gem ? 13 : phi3 ? 6 : 9));
	w64(f, 8 + 4 + gem);
	wstr(f, "general.architecture"); w32(f, 8); wstr(f, m->arch);
	wstr(f, "tokenizer.ggml.model"); w32(f, 8); wstr(f, "llama");
	wstr(f, "tokenizer.ggml.tokens"); w32(f, 9); w32(f, 8); w64(f, m->vocab);
	for (unsigned i = 0; i < m->vocab; i++) {
		snprintf(nm, sizeof(nm), "t%u", i);
		wstr(f, nm);
	}
	wstr(f, "tokenizer.ggml.scores"); w32(f, 9); w32(f, 6); w64(f, m->vocab);
	for (unsigned i = 0; i < m->vocab; i++)
		w32(f, 0);
	for (unsigned i = 0; i < 8; i++) {
		snprintf(nm, sizeof(nm), "%s.%s", m->arch, key[i]);
		wstr(f, nm); w32(f, 4); w32(f, val[i]);
	}
	if (gem) {
		wstr(f, "gemma3.attention.sliding_window"); w32(f, 4); w32(f, 512);
	}
	off = tensor(f, "token_embd.weight", m->type, m->embd, m->vocab, off);
	if (!m->tied)
		off = tensor(f, "output.weight", m->type, m->embd, m->vocab, off);
	off = tensor(f, "output_norm.weight", GGML_F32, m->embd, 1, off);
	for (unsigned l = 0; l < m->layers; l++) {
#define T(name, type, k, n) do { snprintf(nm, sizeof(nm), "blk.%u." name ".weight", l); \
		off = tensor(f, nm, type, k, n, off); } while (0)
		T("attn_norm", GGML_F32, m->embd, 1);
		T("ffn_norm", GGML_F32, m->embd, 1);
		T("attn_output", m->type, q, m->embd);
		T("ffn_down", m->type, m->ff, m->embd);
		if (phi3) {
			T("attn_qkv", m->type, m->embd, q + 2 * kv);
			T("ffn_up", m->type, m->embd, 2ull * m->ff);
			continue;
		}
		T("attn_q", m->type, m->embd, q);
		T("attn_k", m->type, m->embd, kv);
		T("attn_v", m->type, m->embd, kv);
		T("ffn_gate", m->type, m->embd, m->ff);
		T("ffn_up", m->type, m->embd, m->ff);
		if (gem) {
			T("attn_q_norm", GGML_F32, m->hd, 1);
			T("attn_k_norm", GGML_F32, m->hd, 1);
			T("post_attention_norm", GGML_F32, m->embd, 1);
			T("post_ffw_norm", GGML_F32, m->embd, 1);
		}
#undef T
	}
	fflush(f);
	off += (uint64_t)((ftell(f) + 31) & ~31l);
	if (ftruncate(fileno(f), (off_t)off)) {
		fclose(f);
		return -1;
	}
	return fclose(f);
}

static int recorded(const char *what)
{
	for (unsigned i = 0; i < charsiu_details_count(); i++)
		if (has(charsiu_details_line(i), what))
			return 1;
	return 0;
}

#define KV8 "0-999:attn_k+attn_v"
#define KVD KV8 "+ffn_down"

/* the last decide(): the RK3576 frees the host codes it has staged */
static int freed;

/*
 * What llama_state_new decides for one model: the context, or 0 when a layer
 * went to the CPU, and in *kv8 whether k and v are at eight bits, 2 when
 * ffn_down is too (int4 without a step table). `mix` is the
 * caller's own CHARSIU_NPU_INT8_LAYERS. said gets what it wrote to stderr.
 */
static unsigned decide(const struct shape *sh, unsigned avail_mb, int ctx,
		       const char *mix, int *kv8, char *said, size_t max)
{
	char path[] = "/tmp/mem_budget_gguf.XXXXXX", err[] = "/tmp/mem_budget.XXXXXX";
	char mb[16];
	struct llama_model m;
	struct llama_state *s = NULL;
	const char *e;
	unsigned got = 0;
	int fd = mkstemp(path), efd = mkstemp(err), keep, ours8 = 0, oursfit = 0;
	ssize_t n;

	*kv8 = 0;
	said[0] = 0;
	close(fd);
	if (hollow_gguf(path, sh)) {
		CHECK(0, "%s: cannot write %s", sh->name, path);
		unlink(path);
		return 0;
	}
	unsetenv("CHARSIU_ATTN_NPU_MB");
	unsetenv("CHARSIU_NPU_ASPLIT");
	unsetenv("CHARSIU_NPU_W4_GROUP_FIT");
	setenv("CHARSIU_NPU_KMAX", "1024", 1);
	setenv("CHARSIU_NPU_W4_GROUP", "1024", 1);
	if (mix)
		setenv("CHARSIU_NPU_INT8_LAYERS", mix, 1);
	else
		unsetenv("CHARSIU_NPU_INT8_LAYERS");
	snprintf(mb, sizeof(mb), "%u", avail_mb);
	setenv("CHARSIU_MEM_AVAIL_MB", mb, 1);
	charsiu_details_clear();
	memset(&m, 0, sizeof(m));
	fflush(stderr);
	keep = dup(2);
	dup2(efd, 2);
	if (!llama_load(&m, path)) {
		/* no calibration, nor the md5 of a file that is a hole */
		m.selfcal[0] = '\0';
		s = llama_state_new(&m, ctx);
		e = getenv("CHARSIU_NPU_INT8_LAYERS");
		*kv8 = !e ? 0 : !strcmp(e, KV8) ? 1 : !strcmp(e, KVD) ? 2 : 0;
		if (s && !recorded("on the CPU"))
			got = (unsigned)s->n_ctx;
		freed = s && s->pool.release;
		ours8 = llama_env_ours("CHARSIU_NPU_INT8_LAYERS=" KV8);
		oursfit = llama_env_ours("CHARSIU_NPU_W4_GROUP_FIT=1");
	}
	fflush(stderr);
	dup2(keep, 2);
	close(keep);
	lseek(efd, 0, SEEK_SET);
	n = read(efd, said, max - 1);
	said[n > 0 ? n : 0] = 0;
	close(efd);
	CHECK(s != NULL, "%s: did not load: %s", sh->name, said);
	/* a restarted conversation decides for itself again */
	CHECK(!*kv8 || ours8 == !mix, "%s: whose INT8_LAYERS", sh->name);
	CHECK(oursfit == !charsiu_env_flag("CHARSIU_ACLIP_SELFCAL", 0),
	      "%s: whose GROUP_FIT", sh->name);
	if (s) {
		llama_state_free(s);
		llama_free(&m);
	}
	unlink(path);
	unlink(err);
	return got;
}

/*
 * The zoo's llama and gemma3 files, whose k and v are the default's, and
 * Phi-3.5, which has one matrix for q, k and v and no eight bits to give up.
 * ctx and kv8 with no -c at 3511 MB available (a 4 GB board) and 7300 (8 GB);
 * 0 is a layer or more on the CPU.
 */
static const struct zoo {
	struct shape m;
	unsigned ctx[2];
	int kv8[2];
} zoo[] = {
	{ { "smollm2-135m", "llama", 30, 576, 9, 3, 64, 1536, 49152, 8192, 1, GGML_Q4_0 },
	  { 4096, 4096 }, { 1, 1 } },
	{ { "smollm2-360m", "llama", 32, 960, 15, 5, 64, 2560, 49152, 8192, 1, GGML_Q4_0 },
	  { 4096, 4096 }, { 1, 1 } },
	{ { "smollm2-1.7b", "llama", 24, 2048, 32, 32, 64, 8192, 49152, 8192, 1, GGML_Q4_0 },
	  { 3328, 4096 }, { 1, 1 } },
	{ { "tinyllama-1.1b", "llama", 22, 2048, 32, 4, 64, 5632, 32000, 2048, 0, GGML_Q4_0 },
	  { 2048, 2048 }, { 1, 1 } },
	{ { "llama3.2-1b-q4", "llama", 16, 2048, 32, 8, 64, 8192, 128256, 131072, 1, GGML_Q4_0 },
	  { 4096, 4096 }, { 1, 1 } },
	{ { "llama3.2-1b-q8", "llama", 16, 2048, 32, 8, 64, 8192, 128256, 131072, 1, GGML_Q8_0 },
	  { 4096, 4096 }, { 1, 1 } },
	{ { "llama3.2-3b", "llama", 28, 3072, 24, 8, 128, 8192, 128256, 131072, 1, GGML_Q4_0 },
	  { 3072, 4096 }, { 1, 1 } },
	{ { "gemma3-270m", "gemma3", 18, 640, 4, 1, 256, 2048, 262144, 32768, 1, GGML_Q8_0 },
	  { 4096, 4096 }, { 1, 1 } },
	{ { "gemma3-1b", "gemma3", 26, 1152, 4, 1, 256, 6912, 262144, 32768, 1, GGML_Q4_0 },
	  { 4096, 4096 }, { 1, 1 } },
	{ { "gemma3-4b", "gemma3", 34, 2560, 8, 4, 256, 10240, 262208, 131072, 1, GGML_Q4_0 },
	  { 1024, 4096 }, { 1, 1 } },
	{ { "phi3.5-mini", "phi3", 32, 3072, 32, 32, 96, 8192, 32064, 131072, 0, GGML_Q4_0 },
	  { 0, 3840 }, { 0, 0 } },
};

/* no table: -c 2048 at 3511 MB, as charsiu's config has it, and no -c at 7300 */
static const struct zoo notable[] = {
	{ { "qwen2.5-1.5b", "qwen2", 28, 1536, 12, 2, 128, 8960, 151936, 32768, 1, GGML_Q4_0 },
	  { 2048, 4096 }, { 2, 2 } },
	{ { "smollm2-1.7b", "llama", 24, 2048, 32, 32, 64, 8192, 49152, 8192, 1, GGML_Q4_0 },
	  { 2048, 4096 }, { 2, 2 } },
	{ { "llama3.2-3b", "llama", 28, 3072, 24, 8, 128, 8192, 128256, 131072, 1, GGML_Q4_0 },
	  { 2048, 4096 }, { 2, 2 } },
	{ { "phi3.5-mini", "phi3", 32, 3072, 32, 32, 96, 8192, 32064, 131072, 0, GGML_Q4_0 },
	  { 0, 3584 }, { 0, 2 } },
};

static void test_state(int show)
{
	static const char *const env[] = { "CHARSIU_NPU", "CHARSIU_NPU_QUANT",
					   "CHARSIU_NPU_W4V" };
	const struct shape *smollm = &zoo[2].m;
	char said[4096];
	int kv8;
	unsigned c;

	setenv("CHARSIU_SOC", "rk3576", 1);
	for (unsigned i = 0; i < 3; i++)
		setenv(env[i], "1", 1);

	/* without a step table, k, v and ffn_down: ffn_down goes first */
	for (unsigned i = 0; i < sizeof(notable) / sizeof(notable[0]); i++)
		for (unsigned b = 0; b < 2; b++) {
			const struct zoo *z = &notable[i];

			c = decide(&z->m, b ? 7300 : 3511, b ? 0 : 2048, NULL,
				   &kv8, said, sizeof(said));
			if (show)
				printf("%-16s %u MB, no table: context %4u, "
				       "eight bits %s\n", z->m.name,
				       b ? 7300 : 3511, c, kv8 == 2 ?
				       "k, v, ffn_down" : kv8 ? "k, v" : "none");
			CHECK(c == z->ctx[b] && kv8 == z->kv8[b],
			      "%s, %u MB, no table: context %u kv8 %d, want %u %d",
			      z->m.name, b ? 7300 : 3511, c, kv8, z->ctx[b],
			      z->kv8[b]);
		}
	c = decide(smollm, 3511, 0, KV8, &kv8, said, sizeof(said));
	CHECK(kv8 == 1, "no table, INT8_LAYERS named: kv8 %d", kv8);

	/* the rest is the rule beside a table: k and v alone */
	setenv("CHARSIU_ACLIP_SELFCAL", "1", 1);

	for (unsigned i = 0; i < sizeof(zoo) / sizeof(zoo[0]); i++) {
		const struct zoo *z = &zoo[i];

		for (unsigned b = 0; b < 2; b++) {
			c = decide(&z->m, b ? 7300 : 3511, 0, NULL, &kv8, said,
				   sizeof(said));
			if (show) {
				int w4;
				unsigned c4 = decide(&z->m, b ? 7300 : 3511, 0, "",
						     &w4, said, sizeof(said));

				printf("%-16s %u MB: context %4u, k and v %s; "
				       "all int4 %u\n", z->m.name, b ? 7300 : 3511,
				       c, kv8 ? "int8" : "int4", c4);
			}
			CHECK(c == z->ctx[b] && kv8 == z->kv8[b],
			      "%s, %u MB: context %u kv8 %d, want %u %d", z->m.name,
			      b ? 7300 : 3511, c, kv8, z->ctx[b], z->kv8[b]);
		}
	}

	/* a board whose system pages out: whole, with its context, k and v */
	setenv("CHARSIU_MEM_TOTAL_MB", "3782", 1);
	c = decide(smollm, 117, 512, NULL, &kv8, said, sizeof(said));
	CHECK(c == 0 && !kv8, "smol, 117 MB: %u, kv8 %d", c, kv8);
	setenv("CHARSIU_MEM_SHARE", "60", 1);
	c = decide(smollm, 117, 512, NULL, &kv8, said, sizeof(said));
	CHECK(c == 512 && kv8 && recorded("pages other programs out") &&
	      !has(said, "memory"), "smol, 117 MB, 60%%: %u, kv8 %d, said %s", c, kv8, said);
	c = decide(&zoo[10].m, 117, 512, NULL, &kv8, said, sizeof(said));
	CHECK(c == 0, "phi, 117 MB, 60%%: %u", c);
	unsetenv("CHARSIU_MEM_SHARE");
	unsetenv("CHARSIU_MEM_TOTAL_MB");

	/* the board's model again, and what a person is told */
	c = decide(smollm, 3511, 0, NULL, &kv8, said, sizeof(said));
	CHECK(c == 3328 && kv8, "smol, no -c: %u, kv8 %d", c, kv8);
	CHECK(has(said, "can hold 3328 tokens instead of 4096") &&
	      !has(said, "memory: "), "smol, no -c, said: %s", said);
	CHECK(recorded("context 3328 instead of 4096") &&
	      !recorded("every layer is int4"), "smol, no -c: details");
	c = decide(smollm, 3511, 4096, NULL, &kv8, said, sizeof(said));
	CHECK(!kv8 && recorded("every layer is int4") &&
	      !recorded("instead of 4096"), "smol -c 4096: %u, kv8 %d", c, kv8);
	c = decide(smollm, 3760, 4096, NULL, &kv8, said, sizeof(said));
	CHECK(c == 4096 && !kv8 && has(said, "answers may be worse; -c 3840 avoids"),
	      "smol -c 4096, 3760 MB: %u, kv8 %d, %s", c, kv8, said);
	c = decide(smollm, 3511, 2048, NULL, &kv8, said, sizeof(said));
	CHECK(c == 2048 && kv8 && !has(said, "tokens"), "smol -c 2048: %u, kv8 %d",
	      c, kv8);
	/* no number to plan with (Windows has no /proc/meminfo): nothing is
	 * decided, and the codes are still not held twice */
	c = decide(smollm, 0, 4096, NULL, &kv8, said, sizeof(said));
	CHECK(c == 4096 && freed, "smol, free memory unknown: %u, freed %d", c, freed);
	/* the caller's own: never taken back, the context gives way or a layer */
	c = decide(smollm, 3511, 0, KV8, &kv8, said, sizeof(said));
	CHECK(c == 3328 && kv8, "smol, INT8_LAYERS named: %u, kv8 %d", c, kv8);
	c = decide(smollm, 3511, 4096, KV8, &kv8, said, sizeof(said));
	CHECK(c == 0 && kv8, "smol, INT8_LAYERS and -c: %u, kv8 %d", c, kv8);
	c = decide(smollm, 3511, 0, "", &kv8, said, sizeof(said));
	CHECK(c == 3584 && !kv8, "smol, INT8_LAYERS= : %u, kv8 %d", c, kv8);

	unsetenv("CHARSIU_SOC");
	unsetenv("CHARSIU_ACLIP_SELFCAL");
	unsetenv("CHARSIU_NPU_W4_GROUP_FIT");
	unsetenv("CHARSIU_MEM_AVAIL_MB");
	unsetenv("CHARSIU_NPU_INT8_LAYERS");
	unsetenv("CHARSIU_NPU_KMAX");
	unsetenv("CHARSIU_NPU_W4_GROUP");
	unsetenv("CHARSIU_ATTN_NPU_MB");
	for (unsigned i = 0; i < 3; i++)
		unsetenv(env[i]);
	charsiu_details_clear();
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

int main(int argc, char **argv)
{
	/* the commentary off, as a conversation has it, before anything reads it */
	setenv("CHARSIU_DIAG", "0", 1);
	test_need();
	test_ladder();
	test_env();
	test_sizes();
	test_ctx_fit();
	test_ctx_npu();
	test_kv8();
	test_tight();
	test_floor();
	test_plain();
	test_details();
	test_state(argc > 1 && !strcmp(argv[1], "--show"));
	if (fails) {
		fprintf(stderr, "mem_budget: %d failed\n", fails);
		return 1;
	}
	printf("mem_budget: need, ladder, knobs, plain lines and details as specified\n");
	return 0;
}
