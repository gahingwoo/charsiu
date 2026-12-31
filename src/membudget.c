// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * THE MEMORY BUDGET AT LOAD: decide what fits BEFORE staging, not after the
 * OOM killer has.
 *
 * r497/r498: Phi-3.5-mini Q4_0 (3.8 G weights) was killed in the NPU path on
 * both boards, the 8 GB RK3588 during staging and the 4 GB RK3576 after an
 * 18-minute calibration. The CPU path runs it in 2.4 / 3.3 GB. What the NPU
 * path holds, counted on the desk (charsiu_run_r88sim, CHARSIU_MEM_VERBOSE=1):
 *
 *   - the device copy of every staged projection: int8 n*k on the RK3588
 *     (w8a8), n*k/2 under int4, plus per slice coefficient buffers on the
 *     RK3576. A rocket GEM buffer is mapped VM_PFNMAP, so VmRSS, VmHWM and
 *     the OOM report's anon-rss never show it: "peak MB" in every zoo table
 *     is missing the largest allocation the run makes.
 *   - a SECOND, host copy of the same codes (struct npu_tensor q), kept for
 *     the life of the run. On the RK3576 only a CPU fallback ever reads it;
 *     on the RK3588 the CPU's share of a decode call (CPU_FRAC, 35%) does.
 *     Phi-3.5 w8a8: 3.7 GB device + 3.7 GB host before a KV cache.
 *   - the KV cache, float, n_layer * n_ctx * kv_dim * 8 bytes: phi3 has no
 *     GQA, so 1.6 GB at -c 2048. calloc'd, so it is paid as the context
 *     fills, and a long chat fills it.
 *   - the gguf mapping. Clean file pages: the kernel takes them back under
 *     pressure, and MemAvailable already counts them as available, so they
 *     are charged only for the tensors the CPU keeps reading.
 *
 * The plan, in order, stops at the first that fits in MemAvailable less a
 * margin:
 *
 *   full      as before, every byte above
 *   release   the host copy of each staged tensor is given back right after
 *             its pack (and on the RK3588 the CPU share is off, since that is
 *             what reads it); a CPU fallback for such a tensor multiplies the
 *             gguf weights instead
 *   layers    the output head and the first layers on the NPU, the rest on
 *             the CPU, which reads them from the gguf
 *   cpu       no NPU at all
 *
 * W4 is never one of the steps: int4 weights on the RK3588 belong to models
 * with a validated table (r88_weights_auto), not to models that are short of
 * memory.
 *
 * CHARSIU_MEM_BUDGET=0 turns the whole thing off. CHARSIU_MEM_AVAIL_MB stands
 * in for MemAvailable and CHARSIU_MEM_MARGIN_MB for the margin (tests, and a
 * board that wants a different reserve). CHARSIU_MEM_VERBOSE=1 prints the
 * breakdown and the live counters.
 *
 * A person who did not ask for the technical line gets one plain sentence
 * (charsiu_mem_plain) and, when a smaller context would fit the whole model,
 * that context; the technical line is recorded for /details and --details.
 */
#define _GNU_SOURCE
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "charsiu.h"
#include "charsiu_llm.h"

#define MB (1024.0 * 1024.0)

int charsiu_mem_budget_on(void)
{
	return charsiu_env_flag("CHARSIU_MEM_BUDGET", 1);
}

static uint64_t meminfo_kb(const char *key)
{
	char line[256];
	size_t kl = strlen(key);
	uint64_t v = 0;
	FILE *f = fopen("/proc/meminfo", "r");

	if (!f)
		return 0;
	while (fgets(line, sizeof(line), f))
		if (!strncmp(line, key, kl) && line[kl] == ':') {
			v = strtoull(line + kl + 1, NULL, 10);
			break;
		}
	fclose(f);
	return v;
}

uint64_t charsiu_mem_available(void)
{
	const char *e = getenv("CHARSIU_MEM_AVAIL_MB");

	if (e && *e)
		return strtoull(e, NULL, 10) * 1024ull * 1024ull;
	return meminfo_kb("MemAvailable") * 1024ull;
}

/*
 * 256 MB or a sixteenth of what is available, whichever is more: the system
 * and the runtime's own small allocations live in it.
 */
uint64_t charsiu_mem_margin(uint64_t avail)
{
	const char *e = getenv("CHARSIU_MEM_MARGIN_MB");
	uint64_t m = 256ull << 20;

	if (e && *e)
		return strtoull(e, NULL, 10) * 1024ull * 1024ull;
	if (avail / 16 > m)
		m = avail / 16;
	return m;
}

uint64_t charsiu_mem_need(const struct charsiu_mem_in *in, unsigned units,
			  int release)
{
	uint64_t need = in->fixed;

	if (units > in->nunit)
		units = in->nunit;
	if (units) {
		need += in->npu_fixed;
		if (release)
			need += in->transient;
	}
	for (unsigned i = 0; i < in->nunit; i++) {
		const struct charsiu_mem_unit *u = &in->unit[i];

		if (i < units)
			need += u->dev + u->keep + (release ? 0 : u->host);
		else
			need += u->gguf;
	}
	return need;
}

void charsiu_mem_plan(const struct charsiu_mem_in *in, struct charsiu_mem_plan *p)
{
	uint64_t room = in->avail > in->margin ? in->avail - in->margin : 0;
	int rel = in->can_release;

	memset(p, 0, sizeof(*p));
	p->room = room;
	p->need_full = charsiu_mem_need(in, in->nunit, 0);
	p->need_cpu = charsiu_mem_need(in, 0, 0);
	p->units = in->nunit;
	if (p->need_full <= room) {
		p->mode = CHARSIU_MEM_FULL;
		p->need = p->need_full;
		return;
	}
	if (rel) {
		p->need = charsiu_mem_need(in, in->nunit, 1);
		if (p->need <= room) {
			p->mode = CHARSIU_MEM_RELEASE;
			p->release = 1;
			return;
		}
	}
	/* the most units that fit; need() only grows with units when a staged
	 * unit costs more than its gguf bytes, so walk down rather than bisect */
	for (unsigned u = in->nunit; u-- > 1;) {
		uint64_t need = charsiu_mem_need(in, u, rel);

		if (need <= room) {
			p->mode = CHARSIU_MEM_LAYERS;
			p->units = u;
			p->release = rel;
			p->need = need;
			return;
		}
	}
	p->mode = CHARSIU_MEM_CPU;
	p->units = 0;
	p->need = p->need_cpu;
}

/*
 * THE CPU PLAN IS THE LAST RESORT, NOT A FIT. When it does not fit either, and
 * the whole model on the NPU needs no more than it and still fits in what is
 * available (the margin is what it eats into), the NPU is the better of the
 * two. Qwen3-0.6B Q8_0 at -c 2048 on a 4 GB board: 1306 MB on the NPU, 1341 on
 * the CPU, 1310 available, 1054 after the margin; it ran on the CPU at under
 * half the speed. Called after a context nobody chose had its chance to give
 * way. Returns 1 when it changed the plan.
 */
int charsiu_mem_tight(const struct charsiu_mem_in *in, struct charsiu_mem_plan *p)
{
	uint64_t need = charsiu_mem_need(in, in->nunit, in->can_release);

	if (p->mode != CHARSIU_MEM_CPU || p->need_cpu <= p->room ||
	    need > p->need_cpu || need > in->avail)
		return 0;
	p->mode = in->can_release ? CHARSIU_MEM_RELEASE : CHARSIU_MEM_FULL;
	p->release = in->can_release;
	p->units = in->nunit;
	p->need = need;
	return 1;
}

/*
 * WHERE THE SYSTEM PAGES OTHER PROGRAMS OUT FOR A MODEL (Windows), what is
 * available now says little. With six browser windows open a TaishanPi 3M had
 * 115 MB, and SmolLM2-1.7B, which needs 1444, ran whole on the NPU all the
 * same: Windows wrote the browser to the page file. NPU buffers cannot be
 * paged, so asking for them blindly is no answer either: beside 1.9 GB that
 * somebody had locked, the board stopped answering.
 *
 * So this asks for ordinary memory first: up to `want` bytes, written to, and
 * given back at once. What the system could page out for it is available
 * afterwards, and what it could not is not. One round leaves some behind, as
 * the asked for pages are paged out too, so rounds go on while one brings 64 MB
 * more. At most max_ms in all. Returns what is available then. Only when
 * CHARSIU_MEM_MAKE_ROOM is set: without a page file this would call the OOM
 * killer.
 */
static long ms_since(const struct timespec *t0)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (t.tv_sec - t0->tv_sec) * 1000 + (t.tv_nsec - t0->tv_nsec) / 1000000;
}

static void ask_once(uint64_t want, const struct timespec *t0, long max_ms)
{
	const size_t step = 16u << 20;
	unsigned n = (unsigned)(want / step + 1), used = 0;
	void **part = calloc(n, sizeof(*part));
	uint64_t x = 88172645463325252ull;

	while (part && used < n && ms_since(t0) < max_ms) {
		uint64_t *p = mmap(NULL, step, PROT_READ | PROT_WRITE,
				   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

		if (p == MAP_FAILED)
			break;
		part[used++] = p;
		/* nothing Windows' memory compression could make small */
		for (size_t i = 0; i < step / sizeof(*p); i++) {
			x ^= x << 13;
			x ^= x >> 7;
			x ^= x << 17;
			p[i] = x;
		}
	}
	while (used)
		munmap(part[--used], step);
	free(part);
}

uint64_t charsiu_mem_make_room(uint64_t want, unsigned max_ms)
{
	uint64_t avail = charsiu_mem_available(), was;
	struct timespec t0;

	if (!avail)
		return 0;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	while (avail < want && ms_since(&t0) < (long)max_ms) {
		was = avail;
		ask_once(want, &t0, (long)max_ms);
		avail = charsiu_mem_available();
		if (avail < was + (64ull << 20))
			break;
	}
	return avail;
}

/*
 * AND IT GOES ON MAKING ROOM WHILE THE MODEL LOADS. After it was asked, a model
 * that is at most `more` bytes short runs whole on the NPU. On that board 660
 * MB short worked, at half the speed and more; about 1 GB short it stopped
 * answering. Returns 1 when it changed the plan.
 */
int charsiu_mem_paged(const struct charsiu_mem_in *in, struct charsiu_mem_plan *p,
		      uint64_t more)
{
	uint64_t need = charsiu_mem_need(in, in->nunit, in->can_release);

	if ((p->mode != CHARSIU_MEM_LAYERS && p->mode != CHARSIU_MEM_CPU) ||
	    need > in->avail + more)
		return 0;
	p->mode = in->can_release ? CHARSIU_MEM_RELEASE : CHARSIU_MEM_FULL;
	p->release = in->can_release;
	p->units = in->nunit;
	p->need = need;
	return 1;
}

const char *charsiu_mem_mode_name(int mode)
{
	switch (mode) {
	case CHARSIU_MEM_FULL:    return "full";
	case CHARSIU_MEM_RELEASE: return "release";
	case CHARSIU_MEM_LAYERS:  return "layers";
	case CHARSIU_MEM_CPU:     return "cpu";
	}
	return "?";
}

/*
 * WHO SEES WHICH LINE. The technical line below is for a board log and for
 * whoever asked: the running commentary (charsiu_diag(), on for a one-shot
 * charsiu_run, which is what every board script runs), --details
 * (CHARSIU_DETAILS=1) or CHARSIU_MEM_VERBOSE=1. Anyone else -- a
 * conversation, a question through the front door -- gets one plain sentence
 * from charsiu_mem_plain, and the technical line is recorded for /details.
 */
int charsiu_mem_technical(void)
{
	return charsiu_diag() || charsiu_details_on() ||
	       charsiu_env_flag("CHARSIU_MEM_VERBOSE", 0);
}

/* record a technical line, and print it to whoever sees those */
void charsiu_mem_tell(const char *fmt, ...)
{
	char buf[640];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	charsiu_details_add("%s", buf);
	if (charsiu_mem_technical())
		fputs(buf, stderr);
}

/*
 * THE ONE LINE. Nothing printed for a plan that changes nothing, unless asked;
 * every other plan says what it chose, the bytes it needs against the bytes
 * there are, and the knob that turns it off. Recorded either way.
 */
void charsiu_mem_say(const struct charsiu_mem_in *in, const struct charsiu_mem_plan *p,
		     unsigned n_layer, const char *what)
{
	double full = p->need_full / MB, room = p->room / MB, need = p->need / MB;
	double avail = in->avail / MB;
	char buf[640];

	switch (p->mode) {
	case CHARSIU_MEM_FULL:
		snprintf(buf, sizeof(buf), "charsiu: memory: %s needs %.0f MB, "
			 "%.0f MB available (%.0f after the margin): all on the "
			 "NPU\n", what, full, avail, room);
		charsiu_details_add("%s", buf);
		if (charsiu_env_flag("CHARSIU_MEM_VERBOSE", 0))
			fputs(buf, stderr);
		return;
	case CHARSIU_MEM_RELEASE:
		charsiu_mem_tell("charsiu: memory: %s needs %.0f MB with a host copy "
			"of every weight and %.0f MB is available (%.0f after the "
			"margin): the host copies are dropped after staging (%.0f MB)%s; "
			"CHARSIU_MEM_BUDGET=0 to keep them\n",
			what, full, avail, room, need,
			charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3588
				? ", and the CPU's share of decode is off" : "");
		return;
	case CHARSIU_MEM_LAYERS: {
		unsigned layers = p->units ? p->units - 1 : 0;
		char which[48];

		if (layers)
			snprintf(which, sizeof(which), "and layers 0-%u", layers - 1);
		else
			snprintf(which, sizeof(which), "alone");
		charsiu_mem_tell("charsiu: memory: %s needs %.0f MB on the NPU and "
			"%.0f MB is available (%.0f after the margin): the output head "
			"%s of %u on the NPU, the other %u layers on the CPU "
			"(%.0f MB)%s; CHARSIU_MEM_BUDGET=0 to stage it all\n",
			what, full, avail, room, which, n_layer, n_layer - layers, need,
			p->release ? ", host copies dropped" : "");
		return;
	}
	case CHARSIU_MEM_CPU:
		charsiu_mem_tell("charsiu: memory: %s needs %.0f MB on the NPU and "
			"%.0f MB is available (%.0f after the margin); not even one "
			"layer fits beside the rest, so it runs on the CPU (%.0f MB%s); "
			"CHARSIU_MEM_BUDGET=0 to try the NPU anyway\n",
			what, full, avail, room, need,
			p->need_cpu > p->room ? ", which does not fit either" : "");
		return;
	}
}

/*
 * TWO SIZES A PERSON CAN READ: "needs 9.4 GB, 6.5 GB free". Each in GB with
 * one decimal from a gigabyte up and in MB below one ("needs 2.2 GB, 740 MB
 * free", never "0.7 GB"). The need is rounded UP and the room DOWN, so a need
 * larger than the room never prints as "needs 6.6 GB, 6.6 GB free", which
 * reads as if it fits. "free" is what the plan may use: MemAvailable less the
 * margin kept for the system.
 */
static void one_size(uint64_t b, int up, char *out, size_t max)
{
	int gb = b >= (1ull << 30);
	uint64_t unit = gb ? 1ull << 30 : 1ull << 20;
	uint64_t x = gb ? b * 10 : b;   /* tenths of a GB, or MB */
	uint64_t q = up ? (x + unit - 1) / unit : x / unit;

	if (gb)
		snprintf(out, max, "%llu.%llu GB", (unsigned long long)(q / 10),
			 (unsigned long long)(q % 10));
	else
		snprintf(out, max, "%llu MB", (unsigned long long)q);
}

void charsiu_mem_sizes(uint64_t need, uint64_t room, char *out, size_t max)
{
	char a[32], b[32];

	one_size(need, 1, a, sizeof(a));
	one_size(room, 0, b, sizeof(b));
	snprintf(out, max, "needs %s, %s free", a, b);
}

/*
 * THE CONTEXT AT WHICH THE WHOLE MODEL WOULD FIT ON THE NPU (the full plan),
 * with `extra` more bytes at this context that grow by `extra_per` a token
 * (the attention mirror, for the line that refuses it). in->per_ctx is what
 * one token of context adds to in->fixed: the KV cache and the scratch. The
 * answer is rounded down to a multiple of 256, and 0 means no suggestion:
 * nothing smaller fits, or only a context under 512, too short for a chat to
 * be worth suggesting.
 */
unsigned charsiu_mem_ctx_fit(const struct charsiu_mem_in *in, uint64_t extra,
			     uint64_t extra_per)
{
	uint64_t room = in->avail > in->margin ? in->avail - in->margin : 0;
	uint64_t full = charsiu_mem_need(in, in->nunit, 0) + extra;
	uint64_t per = in->per_ctx + extra_per;
	uint64_t ctx_part, base, c;

	if (!per || !in->n_ctx)
		return 0;
	ctx_part = per * in->n_ctx;
	if (ctx_part > full)
		return 0;
	base = full - ctx_part;
	if (base >= room)
		return 0;
	c = (room - base) / per;
	c &= ~255ull;
	if (c < 512 || c >= in->n_ctx)
		return 0;
	return (unsigned)c;
}

/*
 * THE CONTEXT AT WHICH EVERY WEIGHT STAYS ON THE NPU (the full plan or the
 * release plan), for a context nobody chose. r513: charsiu_run with no -c
 * prices Phi-3.5-mini's float KV at 4096 tokens (3.2 GB), the 8 GB RK3588
 * then has no NPU plan at all, and the whole model runs on the CPU (a
 * 558-token prompt 90 s) where at 2816 it runs w8a8 on the NPU. Returns the
 * largest multiple of 256 in [floor, n_ctx) whose plan stages every unit, 0
 * when n_ctx already does or nothing down to floor does. *out gets that
 * context's inputs (fixed priced at it).
 */
unsigned charsiu_mem_ctx_npu(const struct charsiu_mem_in *in, unsigned floor,
			     struct charsiu_mem_in *out)
{
	struct charsiu_mem_plan p;
	unsigned c;

	if (!in->per_ctx || !in->n_ctx || !in->nunit)
		return 0;
	charsiu_mem_plan(in, &p);
	if (p.mode == CHARSIU_MEM_FULL || p.mode == CHARSIU_MEM_RELEASE)
		return 0;
	if (floor < 256)
		floor = 256;
	for (c = (in->n_ctx - 1) & ~255u; c >= floor; c -= 256) {
		struct charsiu_mem_in t = *in;
		uint64_t less = in->per_ctx * (uint64_t)(in->n_ctx - c);

		if (less > t.fixed)
			break;
		t.fixed -= less;
		t.n_ctx = c;
		charsiu_mem_plan(&t, &p);
		if (p.mode == CHARSIU_MEM_FULL || p.mode == CHARSIU_MEM_RELEASE) {
			if (out)
				*out = t;
			return c;
		}
		if (c < 256 + floor)
			break;
	}
	return 0;
}

static int all_on_npu(const struct charsiu_mem_in *in)
{
	struct charsiu_mem_plan p;

	charsiu_mem_plan(in, &p);
	return p.mode == CHARSIU_MEM_FULL || p.mode == CHARSIU_MEM_RELEASE;
}

/*
 * DO THE EIGHT-BIT K AND V STAY (the RK3576's default for llama and gemma3)?
 * kv8 and w4 are the same model at the same context, with them and all int4.
 * Returns 1 to keep them, with *out the inputs at the context to run (kv8's
 * own when it fits), 0 to run all int4.
 *
 * A context the caller chose is kept, and then the eight bits go first, as
 * they always did. One nobody chose gives way before they do: SmolLM2-1.7B on
 * a 4 GB board used to run all int4 at 3584 and fail the chat check (26 of
 * 30), and passes it with them at 3328 (28 of 30).
 *
 * The price is small whatever the model. They add n_layer * n_embd * kv_dim
 * bytes and a token of context is n_layer * kv_dim * 12 (float KV and its fp16
 * copy), so they cost n_embd / 12 tokens: 171 on SmolLM2, 256 at n_embd 3072,
 * and one step of 256 more at most from the rounding. So they stay at
 *
 *   - CHARSIU_MEM_KV8_CTX (2048) or more: what config.ini and charsiu_serve
 *     run by default, so it is never less than the front door gives;
 *   - under that, three quarters or more of what all int4 would get. There a
 *     step of 256 is a real part of the conversation, and losing more than a
 *     quarter of it is not worth the better answers.
 *
 * Never under CHARSIU_MEM_CTX_FLOOR.
 */
int charsiu_mem_kv8(const struct charsiu_mem_in *kv8, const struct charsiu_mem_in *w4,
		    int ctx_auto, struct charsiu_mem_in *out)
{
	unsigned c8, c4;

	*out = *kv8;
	if (all_on_npu(kv8))
		return 1;
	if (!ctx_auto)
		return 0;
	c8 = charsiu_mem_ctx_npu(kv8, CHARSIU_MEM_CTX_FLOOR, out);
	if (!c8)
		return 0;
	if (c8 >= CHARSIU_MEM_KV8_CTX)
		return 1;
	c4 = all_on_npu(w4) ? w4->n_ctx
			    : charsiu_mem_ctx_npu(w4, CHARSIU_MEM_CTX_FLOOR, NULL);
	return 4 * c8 >= 3 * c4;
}

/*
 * WHEN NOT EVEN THE FLOOR FITS, for a context nobody chose: 1 when the whole
 * model on the NPU at `floor` tokens is the tight plan (charsiu_mem_tight),
 * with *out priced there. The same Qwen3-0.6B with 1200 MB available: 944
 * after the margin, 970 needed at 1024 tokens, and 1005 on the CPU. The floor
 * and not the most that fits, since it leaves the most of the margin.
 */
int charsiu_mem_ctx_tight(const struct charsiu_mem_in *in, unsigned floor,
			  struct charsiu_mem_in *out)
{
	struct charsiu_mem_plan p;
	uint64_t less;

	if (!in->per_ctx || !in->nunit || in->n_ctx <= floor)
		return 0;
	less = in->per_ctx * (uint64_t)(in->n_ctx - floor);
	if (less > in->fixed)
		return 0;
	*out = *in;
	out->fixed -= less;
	out->n_ctx = floor;
	charsiu_mem_plan(out, &p);
	return charsiu_mem_tight(out, &p);
}

static const char *details_hint(int chat)
{
	return chat ? "/details shows why." : "Run with --details to see why.";
}

/*
 * THE PLAIN SENTENCE, for whoever does not see the technical line: what
 * happened, in sizes a person reads, and what it costs them. At most two
 * lines: the event, and a context that would fit when one would. The last
 * line says how to see the technical one. Returns the number of lines, 0 for
 * a plan that changes nothing (the full plan, the mirror fitting).
 */
unsigned charsiu_mem_plain(const struct charsiu_mem_plan *p, unsigned n_layer,
			   int mirror_off, unsigned ctx_fit, int chat,
			   char *l1, char *l2, size_t max)
{
	char sz[64], ev[400], fit[160];
	const char *also = "";

	l1[0] = l2[0] = 0;
	charsiu_mem_sizes(p->need_full, p->room, sz, sizeof(sz));
	if (mirror_off && p->mode != CHARSIU_MEM_FULL)
		also = " Long prompts are slower too.";
	switch (p->mode) {
	case CHARSIU_MEM_FULL:
		if (!mirror_off)
			return 0;
		snprintf(ev, sizeof(ev), "charsiu: there is not enough free "
			 "memory for the long-prompt attention buffer, so long "
			 "prompts are slower.");
		break;
	case CHARSIU_MEM_RELEASE:
		snprintf(ev, sizeof(ev), "charsiu: this model needs more memory "
			 "than is free (%s), so it keeps one copy of its weights "
			 "instead of two and runs a little slower.%s", sz, also);
		break;
	case CHARSIU_MEM_LAYERS: {
		unsigned layers = p->units ? p->units - 1 : 0;

		if (layers)
			snprintf(ev, sizeof(ev), "charsiu: this model is too big "
				 "for the NPU here (%s): %u of its %u layers run "
				 "on the NPU and the rest on the CPU, which is "
				 "slower.%s", sz, layers, n_layer, also);
		else
			snprintf(ev, sizeof(ev), "charsiu: this model is too big "
				 "for the NPU here (%s): only its output layer "
				 "runs on the NPU and the rest on the CPU, which "
				 "is much slower.%s", sz, also);
		break;
	}
	case CHARSIU_MEM_CPU:
	default:
		snprintf(ev, sizeof(ev), "charsiu: this model is too big for the "
			 "NPU here (%s), so it runs on the CPU, which is much "
			 "slower%s.", sz, p->need_cpu > p->room
			 ? ", and it may run out of memory even there" : "");
		break;
	}
	if (!ctx_fit) {
		snprintf(l1, max, "%s %s", ev, details_hint(chat));
		return 1;
	}
	snprintf(fit, sizeof(fit), chat ? "With /set context %u it would all "
		 "fit on the NPU." : "With -c %u it would all fit on the NPU.",
		 ctx_fit);
	snprintf(l1, max, "%s", ev);
	snprintf(l2, max, "charsiu: %s %s", fit, details_hint(chat));
	return 2;
}

/*
 * What became of the eight-bit k and v, when the plan is otherwise the whole
 * model on the NPU: kept, at a context of `ctx` instead of `was`; or given up,
 * with `ctx` the context that would keep them (0 for none).
 */
void charsiu_mem_plain_kv8(int kept, unsigned ctx, unsigned was, int chat,
			   char *out, size_t max)
{
	char fit[80] = "";

	if (kept) {
		snprintf(out, max, "charsiu: a conversation can hold %u tokens "
			 "instead of %u, which is what fits in memory beside this "
			 "model at its better quality. %s", ctx, was,
			 details_hint(chat));
		return;
	}
	if (ctx)
		snprintf(fit, sizeof(fit), chat ? "; /set context %u avoids that"
						: "; -c %u avoids that", ctx);
	snprintf(out, max, "charsiu: there is not enough free memory for this "
		 "model at its better quality, so its answers may be worse%s. %s",
		 fit, details_hint(chat));
}

/* the backstop's sentence: staging stopped under the floor */
void charsiu_mem_plain_floor(uint64_t avail, int chat, char *out, size_t max)
{
	snprintf(out, max, "charsiu: memory ran low while loading (%.0f MB "
		 "free), so the rest of the model stays on the CPU, which is "
		 "slower. %s", avail / MB, details_hint(chat));
}

static void status_line(const char *key, char *out, size_t max)
{
	char line[256];
	size_t kl = strlen(key);
	FILE *f = fopen("/proc/self/status", "r");

	snprintf(out, max, "?");
	if (!f)
		return;
	while (fgets(line, sizeof(line), f))
		if (!strncmp(line, key, kl) && line[kl] == ':') {
			snprintf(out, max, "%" PRIu64 " MB",
				 (uint64_t)strtoull(line + kl + 1, NULL, 10) / 1024);
			break;
		}
	fclose(f);
}

/* CHARSIU_MEM_VERBOSE=1: what is held now, by kind */
void charsiu_mem_report(const char *when)
{
	char anon[32], file[32], shm[32], hwm[32];

	if (!charsiu_env_flag("CHARSIU_MEM_VERBOSE", 0))
		return;
	status_line("RssAnon", anon, sizeof(anon));
	status_line("RssFile", file, sizeof(file));
	status_line("RssShmem", shm, sizeof(shm));
	status_line("VmHWM", hwm, sizeof(hwm));
	fprintf(stderr, "charsiu: memory %s: device buffers %.0f MB (peak %.0f), "
		"host codes %.0f MB (peak %.0f); RssAnon %s, RssFile %s, RssShmem %s, "
		"VmHWM %s; MemAvailable %.0f MB\n", when,
		charsiu_bo_bytes_live / MB, charsiu_bo_bytes_peak / MB,
		charsiu_hostq_bytes_live / MB, charsiu_hostq_bytes_peak / MB,
		anon, file, shm, hwm, meminfo_kb("MemAvailable") / 1024.0);
}
