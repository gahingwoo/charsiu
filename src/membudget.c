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
 */
#define _GNU_SOURCE
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
 * THE ONE LINE. Nothing for a plan that changes nothing, unless asked; every
 * other plan says what it chose, the bytes it needs against the bytes there
 * are, and the knob that turns it off.
 */
void charsiu_mem_say(const struct charsiu_mem_in *in, const struct charsiu_mem_plan *p,
		     unsigned n_layer, const char *what)
{
	double full = p->need_full / MB, room = p->room / MB, need = p->need / MB;
	double avail = in->avail / MB;

	switch (p->mode) {
	case CHARSIU_MEM_FULL:
		if (charsiu_env_flag("CHARSIU_MEM_VERBOSE", 0))
			fprintf(stderr, "charsiu: memory: %s needs %.0f MB, %.0f MB "
				"available (%.0f after the margin): all on the NPU\n",
				what, full, avail, room);
		return;
	case CHARSIU_MEM_RELEASE:
		fprintf(stderr, "charsiu: memory: %s needs %.0f MB with a host copy "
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
		fprintf(stderr, "charsiu: memory: %s needs %.0f MB on the NPU and "
			"%.0f MB is available (%.0f after the margin): the output head "
			"%s of %u on the NPU, the other %u layers on the CPU "
			"(%.0f MB)%s; CHARSIU_MEM_BUDGET=0 to stage it all\n",
			what, full, avail, room, which, n_layer, n_layer - layers, need,
			p->release ? ", host copies dropped" : "");
		return;
	}
	case CHARSIU_MEM_CPU:
		fprintf(stderr, "charsiu: memory: %s needs %.0f MB on the NPU and "
			"%.0f MB is available (%.0f after the margin); not even one "
			"layer fits beside the rest, so it runs on the CPU (%.0f MB%s); "
			"CHARSIU_MEM_BUDGET=0 to try the NPU anyway\n",
			what, full, avail, room, need,
			p->need_cpu > p->room ? ", which does not fit either" : "");
		return;
	}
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
