// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * WHO DOES THE WORK: CHARSIU_MODE = auto | npu | both | cpu.
 *
 * One word over the knobs that already decide it. The front door writes it from
 * `charsiu --mode X`, an exported CHARSIU_MODE or [npu] mode in config.ini
 * (scripts/charsiu-lib.sh, run_mode, has that order); here it becomes defaults
 * for the knobs, each set only where nobody has set it. So a CHARSIU_NPU,
 * CHARSIU_NPU3588_CPU_FRAC and the like in the environment WINS over the mode
 * for the thing it controls, and charsiu_mode_report says what really ran.
 *
 *   auto  nothing is set: what charsiu did before there was a mode. When a
 *         board has measured the modes for a chip and a model, this is where
 *         the fastest one goes (charsiu_mode_plan's first case).
 *   npu   what the NPU can do runs there and the CPU takes no share of its
 *         matrices. NOT AN IDLE CPU: attention (below the lengths where it goes
 *         to the NPU), norms, activations, sampling, quantising the input and
 *         adding up the NPU's partial sums are the CPU's, and a thread waits
 *         on every job.
 *   both  CPU and NPU share the matrices, for speed.
 *   cpu   no NPU: the gguf's own weights, by the repacked kernels (cpukern.c).
 *         Not the NPU's codes on the CPU: those are what `both` shares by rows,
 *         and a matrix made of the two would be neither's text.
 *
 * What a chip cannot do falls back, and the report prints it:
 *   RK3576   both runs as npu: a CPU share of decode lost at every size
 *            tried (r507, 0.03 to 0.10).
 *   RK356x   npu and both are one thing, the prompt on the NPU and decode on
 *            the CPU, because its backend has no decode path. It is called both.
 *            Only a Q8_0 file's prompt goes there; any other file runs as cpu.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"

static const char *const names[] = { "auto", "npu", "both", "cpu" };

/* the mode this process was asked for (charsiu_mode_apply) */
static enum charsiu_mode asked = CHARSIU_MODE_AUTO;

const char *charsiu_mode_name(enum charsiu_mode m)
{
	return names[m];
}

int charsiu_mode_parse(const char *s)
{
	if (!s || !*s)
		return CHARSIU_MODE_AUTO;
	for (int i = 0; i < 4; i++)
		if (!strcmp(s, names[i]))
			return i;
	return -1;
}

/* the knobs a mode stands for on a chip, NULL-ended; have_npu: /dev/accel is there */
const struct charsiu_mode_knob *charsiu_mode_plan(enum charsiu_mode m, enum charsiu_soc soc,
						  int have_npu)
{
	static const struct charsiu_mode_knob none[] = { { NULL, NULL } };
	static const struct charsiu_mode_knob cpu[] = { { "CHARSIU_NPU", "0" }, { NULL, NULL } };
	static const struct charsiu_mode_knob r356[] = { { "CHARSIU_NPU", "1" }, { NULL, NULL } };
	static const struct charsiu_mode_knob r76[] = {
		{ "CHARSIU_NPU", "1" }, { "CHARSIU_NPU_QUANT", "1" }, { "CHARSIU_NPU_W4V", "1" },
		{ "CHARSIU_NPU_CPU_FRAC", "0" },
		{ NULL, NULL }
	};
	/*
	 * SUM_POOL=0 adds the partial sums on the calling thread and
	 * SPIN_DECODE_US=0 lets the workers sleep between jobs: both give the
	 * big cores back and both cost speed (the pooled sums are worth 7% of
	 * Qwen3-4B's decode, r581).
	 */
	static const struct charsiu_mode_knob r88_npu[] = {
		{ "CHARSIU_NPU", "1" }, { "CHARSIU_NPU_QUANT", "1" }, { "CHARSIU_NPU3588_CORES", "3" },
		{ "CHARSIU_NPU3588_CPU_FRAC", "0" }, { "CHARSIU_NPU3588_CPU_FRAC_HEAD", "0" },
		{ "CHARSIU_NPU3588_SUM_POOL", "0" }, { "CHARSIU_POOL_SPIN_DECODE_US", "0" },
		{ NULL, NULL }
	};
	/* the share itself stays the backend's measured constant (0.35, 0.15 at int4) */
	static const struct charsiu_mode_knob r88_both[] = {
		{ "CHARSIU_NPU", "1" }, { "CHARSIU_NPU_QUANT", "1" }, { "CHARSIU_NPU3588_CORES", "3" },
		{ "CHARSIU_NPU3588_W4_EO", "1" }, { "CHARSIU_NPU3588_CPU_EARLY", "1" },
		{ NULL, NULL }
	};

	if (m == CHARSIU_MODE_AUTO)
		return none;
	if (m == CHARSIU_MODE_CPU)
		return cpu;
	/* no device: the NPU's settings would only emulate it on the CPU, slowly */
	if (!have_npu)
		return cpu;
	switch (soc) {
	case CHARSIU_SOC_RK3588: return m == CHARSIU_MODE_NPU ? r88_npu : r88_both;
	case CHARSIU_SOC_RK3576: return r76;
	case CHARSIU_SOC_RK356X: return r356;
	default:                 return cpu;
	}
}

/* CHARSIU_MODE into the knobs' defaults. Once: the variable is taken out of the
 * environment, so a child (the calibration) gets the knobs and not the word. */
void charsiu_mode_apply(void)
{
	const char *e = getenv("CHARSIU_MODE"), *dev = getenv("CHARSIU_ACCEL_DEV");
	int m = charsiu_mode_parse(e);

	if (!e)
		return;
	if (m < 0) {
		fprintf(stderr, "charsiu: CHARSIU_MODE=%s is not auto, npu, both or cpu; "
			"using auto\n", e);
		m = CHARSIU_MODE_AUTO;
	}
	asked = (enum charsiu_mode)m;
	for (const struct charsiu_mode_knob *k =
		     charsiu_mode_plan(asked, charsiu_soc(NULL, 0),
				       !access(dev && *dev ? dev : "/dev/accel", F_OK));
	     k->name; k++)
		setenv(k->name, k->value, 0);
	unsetenv("CHARSIU_MODE");
}

/* which mode a run is, from what it opened: share is the CPU's part of decode's matrices */
enum charsiu_mode charsiu_mode_ran(enum charsiu_soc soc, int npu_open, double share)
{
	if (!npu_open)
		return CHARSIU_MODE_CPU;
	if (soc == CHARSIU_SOC_RK356X || share > 0.0)
		return CHARSIU_MODE_BOTH;
	return CHARSIU_MODE_NPU;
}

/* one line in buf; 1 when the mode asked for is not the one that ran */
int charsiu_mode_line(char *buf, size_t n, enum charsiu_mode want, enum charsiu_mode ran,
		      enum charsiu_soc soc)
{
	const char *npu = getenv("CHARSIU_NPU"), *why = "a CHARSIU_* setting wins over the mode";

	if (want == CHARSIU_MODE_AUTO || want == ran) {
		snprintf(buf, n, "charsiu: mode %s%s%s\n",
			 want == CHARSIU_MODE_AUTO ? "auto, running as " : "", names[ran],
			 ran == CHARSIU_MODE_NPU ? ": the matrices are the NPU's; attention, norms, "
			 "sampling and the sums after each NPU job are still the CPU's" : "");
		return 0;
	}
	if (ran == CHARSIU_MODE_CPU)
		why = npu && !charsiu_env_flag("CHARSIU_NPU", 0)
			? "no NPU here, or CHARSIU_NPU=0 is set"
			: soc == CHARSIU_SOC_RK356X
			? "this NPU takes the prompts of Q8_0 files, and this is another"
			: "the NPU did not open, or the model does not fit beside it";
	else if (soc == CHARSIU_SOC_RK356X)
		why = "this NPU runs the prompt only, decode is the CPU's";
	else if (soc == CHARSIU_SOC_RK3576 && want == CHARSIU_MODE_BOTH)
		why = "a CPU share of decode is slower on the RK3576";
	else if (want == CHARSIU_MODE_BOTH)
		why = "the CPU's share is 0: CHARSIU_NPU3588_CPU_FRAC, or memory too short to "
		      "keep the weights for the CPU as well";
	snprintf(buf, n, "charsiu: mode %s asked for, %s is what runs: %s\n", names[want],
		 names[ran], why);
	return 1;
}

/* after the backends have opened: said out loud when it is not what was asked */
void charsiu_mode_report(int npu_open, double share)
{
	enum charsiu_soc soc = charsiu_soc(NULL, 0);
	char buf[320];

	if (charsiu_mode_line(buf, sizeof(buf), asked, charsiu_mode_ran(soc, npu_open, share), soc)) {
		charsiu_details_add("%s", buf);
		fputs(buf, stderr);
	} else {
		charsiu_mem_tell("%s", buf);
	}
}
