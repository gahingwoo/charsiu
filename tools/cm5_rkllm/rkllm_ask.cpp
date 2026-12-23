/* SPDX-License-Identifier: GPL-2.0-or-later
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * Rockchip's rkllm runtime behind charsiu_run's output format, for kit.py.
 *
 *   rkllm_ask LIB MODEL time PROMPT_FILE N REPEATS CTX
 *       the file's text with no chat template, greedy, past end-of-text
 *   rkllm_ask LIB MODEL chat QUESTIONS OUT_DIR N CTX greedy|sampled
 *       tests/chat_quality.txt with the model's own template and thinking on,
 *       one PASS.ID.out a question, which tests/chat_quality.py reads
 *   rkllm_ask LIB symbols
 *       can this library be used at all; loads no model
 *
 * Built against rkllm.h of rknn-llm release-v1.3.1 (ci_kit.sh fetches it); 2.0.0
 * has other structures. The library is loaded by path, so nothing of Rockchip's
 * is needed to link.
 *
 * What the two runtimes must share is set here: cpu4-7, no repeat penalty,
 * and no history between questions. embed_flash = 1 is what Rockchip's own
 * demo sets. The sampled pass has charsiu's temperature and top-p; rkllm has
 * no seed to set, so its replies differ from run to run.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <sys/resource.h>
#include <unistd.h>
#include "rkllm.h"

static struct {
	decltype(&rkllm_createDefaultParam) defaults;
	decltype(&rkllm_init) init;
	decltype(&rkllm_run) run;
	decltype(&rkllm_destroy) destroy;
	decltype(&rkllm_clear_kv_cache) clear;
	decltype(&rkllm_set_chat_template) set_template;
} rk;

/* the runtime logs on stdout; the text must not be mixed with that */
static int out_fd = -1;
static RKLLMPerfStat perf;
static int n_calls, failed;

static void put(const char *s, size_t n)
{
	while (n) {
		ssize_t w = write(out_fd, s, n);

		if (w <= 0)
			exit(3);
		s += w;
		n -= (size_t)w;
	}
}

static int on_token(RKLLMResult *r, void *, LLMCallState st)
{
	if (st == RKLLM_RUN_ERROR)
		failed = 1;
	else if (st == RKLLM_RUN_FINISH)
		perf = r->perf;
	else {
		n_calls++;
		if (st == RKLLM_RUN_NORMAL && r->text)
			put(r->text, strlen(r->text));
	}
	return 0;
}

static double now_ms(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* one answer to out_fd, and charsiu_run's summary line behind it */
static int ask(LLMHandle h, const char *text, bool think, double load_ms)
{
	RKLLMInput in;
	RKLLMInferParam ip;
	struct rusage ru;
	char line[256];
	int rc, gen;

	memset(&in, 0, sizeof(in));
	memset(&ip, 0, sizeof(ip));
	memset(&perf, 0, sizeof(perf));
	n_calls = failed = 0;
	in.role = "user";
	in.enable_thinking = think;
	in.input_type = RKLLM_INPUT_PROMPT;
	in.prompt_input = text;
	ip.mode = RKLLM_INFER_GENERATE;
	ip.keep_history = 0;
	rc = rk.run(h, &in, &ip, NULL);
	if (rc || failed) {
		fprintf(stderr, "rkllm_ask: rkllm_run failed (%d)\n", rc);
		return 1;
	}
	getrusage(RUSAGE_SELF, &ru);
	/* the runtime leaves the prompt's own token out of generate_tokens */
	gen = perf.generate_tokens > 0 ? perf.generate_tokens + 1 : n_calls;
	snprintf(line, sizeof(line),
		 "\n\n[load %.0f ms | prompt %d tok in %.0f ms, %.2f tok/s"
		 " | gen %d tok in %.0f ms, %.2f tok/s | peak %ld MB]\n",
		 load_ms, perf.prefill_tokens, perf.prefill_time_ms,
		 perf.prefill_tokens * 1e3 / (perf.prefill_time_ms > 0 ? perf.prefill_time_ms : 1),
		 gen, perf.generate_time_ms,
		 perf.generate_tokens * 1e3 / (perf.generate_time_ms > 0 ? perf.generate_time_ms : 1),
		 ru.ru_maxrss / 1024);
	put(line, strlen(line));
	return 0;
}

static LLMHandle open_model(const char *path, int n, int ctx, bool time_it, bool sampled)
{
	RKLLMParam p = rk.defaults();
	RKLLMCallback cb;
	LLMHandle h = NULL;

	memset(&cb, 0, sizeof(cb));
	cb.result_callback = on_token;
	p.model_path = path;
	p.max_new_tokens = n;
	p.max_context_len = ctx;
	p.top_k = sampled ? 40 : 1;
	p.top_p = sampled ? 0.9f : 1.0f;
	p.temperature = sampled ? 0.7f : 1.0f;
	p.repeat_penalty = 1.0f;
	p.frequency_penalty = p.presence_penalty = 0.0f;
	p.skip_special_token = true;
	p.ignore_eos_token = time_it;
	p.is_async = false;
	p.extend_param.base_domain_id = 0;
	p.extend_param.embed_flash = 1;
	p.extend_param.enabled_cpus_num = 4;
	p.extend_param.enabled_cpus_mask = CPU4 | CPU5 | CPU6 | CPU7;
	if (rk.init(&h, &p, &cb)) {
		fprintf(stderr, "rkllm_ask: rkllm_init failed\n");
		return NULL;
	}
	return h;
}

static int time_mode(const char *model, char **a)
{
	static char text[65536];
	int n = atoi(a[1]), reps = atoi(a[2]), ctx = atoi(a[3]);
	FILE *f = fopen(a[0], "r");
	size_t len;
	double t0 = now_ms(), load;
	LLMHandle h;

	if (!f)
		return perror(a[0]), 2;
	len = fread(text, 1, sizeof(text) - 1, f);
	text[len] = 0;
	fclose(f);
	h = open_model(model, n, ctx, true, false);
	if (!h)
		return 1;
	load = now_ms() - t0;
	if (rk.set_template(h, "", "", "")) {
		fprintf(stderr, "rkllm_ask: cannot turn the template off\n");
		return 1;
	}
	for (int i = 1; i <= reps; i++) {
		char mark[48];

		/* the same prompt again must be read again, not found cached */
		rk.clear(h, 0, NULL, NULL);
		snprintf(mark, sizeof(mark), "\n--- repeat %d ---\n", i);
		put(mark, strlen(mark));
		if (ask(h, text, false, load))
			return 1;
	}
	return rk.destroy(h) ? 1 : 0;
}

static int chat_mode(const char *model, char **a)
{
	const char *dir = a[1], *pass = a[4], *gate = getenv("KIT_GATE");
	bool sampled = !strcmp(pass, "sampled");
	FILE *f = fopen(a[0], "r");
	double t0 = now_ms(), load;
	char line[4096], path[4096];
	LLMHandle h;

	if (!f)
		return perror(a[0]), 2;
	h = open_model(model, atoi(a[2]), atoi(a[3]), false, sampled);
	if (!h)
		return 1;
	load = now_ms() - t0;
	while (fgets(line, sizeof(line), f)) {
		char *id = line, *expect, *q;
		FILE *o;

		line[strcspn(line, "\r\n")] = 0;
		expect = strchr(line, '\t');
		if (*line == '#' || !expect)
			continue;
		*expect++ = 0;
		q = strchr(expect, '\t');
		if (!q)
			continue;
		*q++ = 0;
		if (gate && *gate && system(gate)) {
			fprintf(stderr, "rkllm_ask: stopped before %s\n", id);
			return 75;
		}
		snprintf(path, sizeof(path), "%s/%s.%s.out", dir, pass, id);
		o = fopen(path, "w");
		if (!o)
			return perror(path), 2;
		out_fd = fileno(o);
		rk.clear(h, 0, NULL, NULL);
		if (ask(h, q, true, load))
			return 1;
		fclose(o);
	}
	fclose(f);
	return rk.destroy(h) ? 1 : 0;
}

int main(int argc, char **argv)
{
	void *lib;

	if (argc < 3)
		return fprintf(stderr, "usage: see the top of rkllm_ask.cpp\n"), 2;
	fflush(stdout);
	out_fd = dup(1);
	dup2(2, 1);
	lib = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
	if (!lib)
		return fprintf(stderr, "rkllm_ask: %s\n", dlerror()), 2;
#define GET(field, name) \
	if (!(rk.field = (decltype(rk.field))dlsym(lib, #name))) \
		return fprintf(stderr, "rkllm_ask: no %s\n", #name), 2
	GET(defaults, rkllm_createDefaultParam);
	GET(init, rkllm_init);
	GET(run, rkllm_run);
	GET(destroy, rkllm_destroy);
	GET(clear, rkllm_clear_kv_cache);
	GET(set_template, rkllm_set_chat_template);
	if (!strcmp(argv[2], "symbols"))
		return put("ok\n", 3), 0;
	if (argc == 8 && !strcmp(argv[3], "time"))
		return time_mode(argv[2], argv + 4);
	if (argc == 9 && !strcmp(argv[3], "chat"))
		return chat_mode(argv[2], argv + 4);
	return fprintf(stderr, "usage: see the top of rkllm_ask.cpp\n"), 2;
}
