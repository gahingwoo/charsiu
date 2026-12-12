// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The memory budget's arithmetic (src/membudget.c), with no model and no
 * board: the need of a plan, the order of the ladder (full, release, layers,
 * cpu), that the layer step takes the most layers that fit, and the three
 * environment knobs (CHARSIU_MEM_AVAIL_MB, CHARSIU_MEM_MARGIN_MB and the
 * CHARSIU_MEM_BUDGET=0 opt-out).
 *
 * The model is Phi-3.5-mini as the planner sees it on an RK3588 in w8a8 at
 * -c 2048, with the figures charsiu_run printed for it on the desk
 * (CHARSIU_MEM_VERBOSE=1): 32 layers of 111 MB device, 111 MB host codes,
 * 0.6 MB scales, 63 MB gguf; a head of 98 / 98 / 0.5 / 53 MB; KV and scratch
 * 2369 MB; 64 MB of NPU buffers; a 96 MB transient.
 */
#define _GNU_SOURCE
#include <stdio.h>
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

int main(void)
{
	test_need();
	test_ladder();
	test_env();
	if (fails) {
		fprintf(stderr, "mem_budget: %d failed\n", fails);
		return 1;
	}
	printf("mem_budget: need, ladder and knobs as specified\n");
	return 0;
}
