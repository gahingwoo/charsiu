// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * CHARSIU_MODE (src/mode.c): the words, what each sets on each chip, that a
 * knob already in the environment is left alone, and what is said when the
 * mode asked for is not the one that ran. The front door's order (option,
 * environment, config.ini) is tests/mode_front.sh.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"

static int fails;

#define T(c) do { if (!(c)) { printf("mode_unit:%d: %s  FAIL\n", __LINE__, #c); fails++; } } while (0)

static const char *const knobs[] = {
	"CHARSIU_NPU", "CHARSIU_NPU_QUANT", "CHARSIU_NPU_W4V", "CHARSIU_NPU_CPU_FRAC",
	"CHARSIU_NPU3588_CORES", "CHARSIU_NPU3588_CPU_FRAC", "CHARSIU_NPU3588_CPU_FRAC_HEAD",
	"CHARSIU_NPU3588_SUM_POOL", "CHARSIU_POOL_SPIN_DECODE_US", "CHARSIU_NPU3588_W4_EO",
	"CHARSIU_NPU3588_CPU_EARLY",
};

static int is(const char *k, const char *want)
{
	const char *v = getenv(k);

	return want ? v && !strcmp(v, want) : !v;
}

/* mode applied on a chip with knob=val already exported (NULL: none) */
static void run(const char *mode, const char *soc, const char *dev, const char *knob,
		const char *val)
{
	for (unsigned i = 0; i < sizeof(knobs) / sizeof(knobs[0]); i++)
		unsetenv(knobs[i]);
	setenv("CHARSIU_SOC", soc, 1);
	setenv("CHARSIU_ACCEL_DEV", dev, 1);
	if (knob)
		setenv(knob, val, 1);
	if (mode)
		setenv("CHARSIU_MODE", mode, 1);
	else
		unsetenv("CHARSIU_MODE");
	charsiu_mode_apply();
	T(is("CHARSIU_MODE", NULL));
}

static int nset(void)
{
	int n = 0;

	for (unsigned i = 0; i < sizeof(knobs) / sizeof(knobs[0]); i++)
		n += getenv(knobs[i]) != NULL;
	return n;
}

int main(void)
{
	const char *yes = "/dev/null", *no = "/nonexistent/accel0";
	char b[320];

	T(charsiu_mode_parse(NULL) == CHARSIU_MODE_AUTO);
	T(charsiu_mode_parse("") == CHARSIU_MODE_AUTO);
	T(charsiu_mode_parse("auto") == CHARSIU_MODE_AUTO);
	T(charsiu_mode_parse("npu") == CHARSIU_MODE_NPU);
	T(charsiu_mode_parse("both") == CHARSIU_MODE_BOTH);
	T(charsiu_mode_parse("cpu") == CHARSIU_MODE_CPU);
	T(charsiu_mode_parse("NPU") < 0 && charsiu_mode_parse("npu ") < 0 &&
	  charsiu_mode_parse("hybrid") < 0);

	/* auto, unset and a word nobody knows set nothing: today's behaviour */
	run(NULL, "rk3588", yes, NULL, NULL);
	T(nset() == 0);
	run("auto", "rk3588", yes, NULL, NULL);
	T(nset() == 0);
	run("fast", "rk3588", yes, NULL, NULL);
	T(nset() == 0);

	run("npu", "rk3588", yes, NULL, NULL);
	T(is("CHARSIU_NPU", "1") && is("CHARSIU_NPU3588_CORES", "3"));
	T(is("CHARSIU_NPU3588_CPU_FRAC", "0") && is("CHARSIU_NPU3588_W4_EO", NULL));
	run("both", "rk3588", yes, NULL, NULL);
	T(is("CHARSIU_NPU", "1") && is("CHARSIU_NPU3588_CPU_FRAC", NULL));
	T(is("CHARSIU_NPU3588_W4_EO", "1") && is("CHARSIU_NPU3588_CPU_EARLY", "1"));
	run("cpu", "rk3588", yes, NULL, NULL);
	T(is("CHARSIU_NPU", "0") && nset() == 1);
	run("both", "rk3576", yes, NULL, NULL);
	T(is("CHARSIU_NPU", "1") && is("CHARSIU_NPU_W4V", "1") && is("CHARSIU_NPU_CPU_FRAC", "0"));
	T(is("CHARSIU_NPU3588_CORES", NULL));
	run("npu", "rk356x", yes, NULL, NULL);
	T(is("CHARSIU_NPU", "1") && nset() == 1);      /* r536: this and nothing else */

	/* no device, or a chip with no backend: the CPU, not an emulated NPU */
	run("npu", "rk3588", no, NULL, NULL);
	T(is("CHARSIU_NPU", "0") && nset() == 1);
	run("both", "other", yes, NULL, NULL);
	T(is("CHARSIU_NPU", "0") && nset() == 1);

	/* an exported knob wins for what it controls, the rest of the mode stands */
	run("npu", "rk3588", yes, "CHARSIU_NPU3588_CPU_FRAC", "0.25");
	T(is("CHARSIU_NPU3588_CPU_FRAC", "0.25") && is("CHARSIU_NPU3588_SUM_POOL", "0"));
	run("npu", "rk3588", yes, "CHARSIU_NPU", "0");
	T(is("CHARSIU_NPU", "0"));
	run("cpu", "rk3588", yes, "CHARSIU_NPU", "1");
	T(is("CHARSIU_NPU", "1"));

	T(charsiu_mode_ran(CHARSIU_SOC_RK3588, 0, 0.15) == CHARSIU_MODE_CPU);
	T(charsiu_mode_ran(CHARSIU_SOC_RK3588, 1, 0.15) == CHARSIU_MODE_BOTH);
	T(charsiu_mode_ran(CHARSIU_SOC_RK3588, 1, 0) == CHARSIU_MODE_NPU);
	T(charsiu_mode_ran(CHARSIU_SOC_RK3576, 1, 0) == CHARSIU_MODE_NPU);
	T(charsiu_mode_ran(CHARSIU_SOC_RK356X, 1, 0) == CHARSIU_MODE_BOTH);

	/* a fallback is said, and names both modes; npu never claims the CPU is idle */
	T(charsiu_mode_line(b, sizeof(b), CHARSIU_MODE_NPU, CHARSIU_MODE_BOTH, CHARSIU_SOC_RK356X));
	T(strstr(b, "npu asked for") && strstr(b, "both is what runs") && strstr(b, "prompt only"));
	unsetenv("CHARSIU_NPU");
	T(charsiu_mode_line(b, sizeof(b), CHARSIU_MODE_NPU, CHARSIU_MODE_CPU, CHARSIU_SOC_RK356X));
	T(strstr(b, "Q8_0") != NULL);
	T(charsiu_mode_line(b, sizeof(b), CHARSIU_MODE_BOTH, CHARSIU_MODE_NPU, CHARSIU_SOC_RK3576));
	T(strstr(b, "slower on the RK3576") != NULL);
	T(charsiu_mode_line(b, sizeof(b), CHARSIU_MODE_NPU, CHARSIU_MODE_CPU, CHARSIU_SOC_RK3588));
	T(!charsiu_mode_line(b, sizeof(b), CHARSIU_MODE_NPU, CHARSIU_MODE_NPU, CHARSIU_SOC_RK3588));
	T(strstr(b, "attention") && strstr(b, "sampling") && strstr(b, "CPU's"));
	T(!charsiu_mode_line(b, sizeof(b), CHARSIU_MODE_AUTO, CHARSIU_MODE_CPU, CHARSIU_SOC_RK3588));

	printf("mode_unit: %s\n", fails ? "FAILED" : "ok");
	return fails != 0;
}
