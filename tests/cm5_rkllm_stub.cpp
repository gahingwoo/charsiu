/* SPDX-License-Identifier: GPL-2.0-or-later
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * A stand-in librkllmrt.so for tests/cm5_rkllm_dry.sh: the same interface, no
 * model. It answers chat_quality.txt's questions from FAKE_ANSWERS and says
 * something fixed, a token every FAKE_RK_US, to anything else.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <unistd.h>
#include "rkllm.h"

static RKLLMParam P;
static RKLLMCallback C;
static bool templated = true;

static double ms()
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static long num(const char *name, long dflt)
{
	const char *s = getenv(name);

	return s ? atol(s) : dflt;
}

extern "C" {
RKLLMParam rkllm_createDefaultParam() { RKLLMParam p; memset(&p, 0, sizeof(p)); return p; }
int rkllm_init(LLMHandle *h, RKLLMParam *p, RKLLMCallback *c)
{
	printf("I rkllm: a log line on stdout\n");
	fflush(stdout);
	P = *p, C = *c, *h = (LLMHandle)&P;
	return P.extend_param.enabled_cpus_mask != 0xf0 || access(P.model_path, R_OK);
}
int rkllm_destroy(LLMHandle) { return 0; }
int rkllm_clear_kv_cache(LLMHandle, int, int *, int *) { return 0; }
int rkllm_set_chat_template(LLMHandle, const char *, const char *, const char *) { templated = false; return 0; }
int rkllm_run(LLMHandle, RKLLMInput *in, RKLLMInferParam *, void *)
{
	std::string say;
	RKLLMResult r;
	FILE *f = fopen(getenv("FAKE_ANSWERS"), "r");
	char line[4096];
	long us = num("FAKE_RK_US", 6000);
	double t0 = ms(), t1;
	int n = 0;

	memset(&r, 0, sizeof(r));
	while (templated && f && fgets(line, sizeof(line), f)) {
		char *a = strchr(line, '\t');

		if (!a)
			continue;
		*a++ = 0;
		if (!strcmp(line, in->prompt_input))
			say = std::string(a, strcspn(a, "\n"));
	}
	if (f)
		fclose(f);
	if (templated && getenv("FAKE_RK_LOOPS"))
		say = "cooperative cooperative cooperative cooperative cooperative cooperative "
		      "cooperative cooperative cooperative cooperative cooperative cooperative cooperative";
	r.perf.prefill_tokens = (int)(strlen(in->prompt_input) / 4 + num("FAKE_RK_MORE", 0));
	usleep(60000);
	t1 = ms();
	r.perf.prefill_time_ms = (float)(t1 - t0);
	if (templated) {
		r.text = say.c_str();
		C.result_callback(&r, NULL, RKLLM_RUN_NORMAL);
		n = 1;
	} else {
		for (; n < P.max_new_tokens; n++) {
			if (n)
				usleep((useconds_t)us);
			r.text = " word";
			C.result_callback(&r, NULL, RKLLM_RUN_NORMAL);
		}
	}
	r.text = NULL;
	r.perf.generate_tokens = n - 1;
	r.perf.generate_time_ms = (float)(ms() - t1);
	C.result_callback(&r, NULL, RKLLM_RUN_FINISH);
	return 0;
}
}
