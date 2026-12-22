// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * WHICH LAYERS STAY AT EIGHT BITS ON THE RK3576, FOR ANY GGUF.
 *
 * Decode there is mostly weight bytes, so eight bits have to be spent where
 * they buy the most. The calibration that makes a model's step table already
 * holds what the answer needs: every projection's input statistics and the
 * int4 codes. charsiu_calibrate writes, beside the table, <table>.mix:
 *
 *   charsiu-int8mix 1 md5=<gguf md5> size=<gguf bytes>
 *   <tensor> <n> <k> <err4> <err8> <act8> <act8s> <out>
 *
 * the expected squared output error of the int4 codes, of int8 codes, of the
 * int8 activation an RK3576 int8 tensor takes as well (its int4 takes fp16),
 * that last one with the outlier split, and the expected squared output.
 *
 * The file holds measurements and not a decision. The decision is made here
 * at every load, in microseconds, so it follows the device's arithmetic (the
 * activation error with or without the split) and the budget without
 * calibrating again.
 *
 * THE RULE. Matrices are taken a call at a time -- q+k+v, o, gate+up, down --
 * because half a call at another width is one more call. A call's worth is
 * the relative output error eight bits remove, (err4 - err8 - act) / out,
 * weighted by how much of a class's error reached the logits when it was
 * measured (class_w below), over the bytes it adds. The best go in until the
 * budget (percent of the int4 weight bytes a decode token reads, the head
 * included) is spent. A call that eight bits would make worse never goes in.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"

#define MIX_MAGIC "charsiu-int8mix 1 "
enum { U_QKV, U_O, U_GU, U_DOWN, U_N };
static const char *const unit_names[U_N] = {
	"attn_q+attn_k+attn_v", "attn_output", "ffn_gate+ffn_up", "ffn_down",
};

/* a class's unit and weight; the order matters only for "attn_qkv" */
static const struct {
	const char *name;
	int unit;
	double w;
} class_w[] = {
	{ "attn_qkv", U_QKV, 0.15 },
	{ "attn_q", U_QKV, 0.15 },
	{ "attn_k", U_QKV, 0.15 },
	{ "attn_v", U_QKV, 0.20 },
	{ "attn_output", U_O, 0.70 },
	{ "ffn_gate", U_GU, 0.40 },
	{ "ffn_up", U_GU, 0.40 },
	{ "ffn_down", U_DOWN, 0.70 },
};

#define MIX_MAXL 256

struct mix_unit {
	double gain, bytes;     /* summed over the call's matrices */
	int bad;                /* a line that is not finite, or no output */
};

/* "blk.<L>.<class>.weight": the layer, *cls the class_w index; -1 if not one */
static int mix_name(const char *name, int *cls)
{
	char *end;
	long l;

	if (strncmp(name, "blk.", 4))
		return -1;
	l = strtol(name + 4, &end, 10);
	if (end == name + 4 || *end != '.' || l < 0 || l >= MIX_MAXL)
		return -1;
	end++;
	for (size_t i = 0; i < sizeof(class_w) / sizeof(class_w[0]); i++) {
		size_t n = strlen(class_w[i].name);

		if (!strncmp(end, class_w[i].name, n) &&
		    !strcmp(end + n, ".weight")) {
			*cls = (int)i;
			return (int)l;
		}
	}
	return -1;
}

/* "a-b:unit," for every run of layers with the unit chosen; 0 if it fits */
static int mix_spec(char on[MIX_MAXL][U_N], int nl, char *out, size_t max)
{
	size_t len = 0;

	out[0] = '\0';
	for (int u = 0; u < U_N; u++)
		for (int a = 0; a < nl; a++) {
			int b = a, w;

			if (!on[a][u])
				continue;
			while (b + 1 < nl && on[b + 1][u])
				b++;
			if (a == b)
				w = snprintf(out + len, max - len, "%s%d:%s",
					     len ? "," : "", a, unit_names[u]);
			else
				w = snprintf(out + len, max - len, "%s%d-%d:%s",
					     len ? "," : "", a, b, unit_names[u]);
			if (w < 0 || (size_t)w >= max - len) {
				out[0] = '\0';
				return -1;
			}
			len += (size_t)w;
			a = b;
		}
	return 0;
}

int charsiu_int8mix_pick(FILE *f, const char *md5, unsigned long long size,
			 double budget_pct, int split, char *spec, size_t max,
			 double *used_pct)
{
	struct mix_unit (*u)[U_N];
	char (*on)[U_N];
	char line[512], name[128], hdr[256];
	double total = 0.0, spent = 0.0, room;
	int nl = 0, rows = 0, picked = 0;

	spec[0] = '\0';
	if (used_pct)
		*used_pct = 0.0;
	snprintf(hdr, sizeof(hdr), MIX_MAGIC "md5=%s size=%llu\n", md5, size);
	if (!f || !fgets(line, sizeof(line), f) || strcmp(line, hdr))
		return -1;
	u = calloc(MIX_MAXL, sizeof(*u));
	on = calloc(MIX_MAXL, sizeof(*on));
	if (!u || !on) {
		free(u);
		free(on);
		return -1;
	}
	while (fgets(line, sizeof(line), f)) {
		unsigned long long n, k;
		double e4, e8, a8, as, o, g;
		int cls, l;

		/* a line cut short is a file cut short: no decision from it */
		if (!strchr(line, '\n') ||
		    sscanf(line, "%127s %llu %llu %lf %lf %lf %lf %lf", name,
			   &n, &k, &e4, &e8, &a8, &as, &o) != 8) {
			free(u);
			free(on);
			return -1;
		}
		rows++;
		total += (double)n * (double)k / 2.0;
		l = mix_name(name, &cls);
		if (l < 0)
			continue;
		if (l >= nl)
			nl = l + 1;
		g = (e4 - e8 - (split ? as : a8)) / o;
		if (!(o > 0.0) || !(g > -1e30 && g < 1e30))
			u[l][class_w[cls].unit].bad = 1;
		else
			u[l][class_w[cls].unit].gain += class_w[cls].w * g;
		u[l][class_w[cls].unit].bytes += (double)n * (double)k / 2.0;
	}
	if (!rows) {
		free(u);
		free(on);
		return -1;
	}
	room = total * budget_pct / 100.0;
	for (;;) {
		double best = 0.0;
		int bl = -1, bu = 0;

		for (int l = 0; l < nl; l++)
			for (int c = 0; c < U_N; c++) {
				const struct mix_unit *x = &u[l][c];
				double r;

				if (on[l][c] || x->bad || x->bytes <= 0.0 ||
				    x->gain <= 0.0 || spent + x->bytes > room)
					continue;
				r = x->gain / x->bytes;
				if (r > best) {
					best = r;
					bl = l;
					bu = c;
				}
			}
		if (bl < 0)
			break;
		on[bl][bu] = 1;
		spent += u[bl][bu].bytes;
		picked++;
	}
	if (mix_spec(on, nl, spec, max))
		picked = -1;
	else if (used_pct)
		*used_pct = 100.0 * spent / total;
	free(u);
	free(on);
	return picked;
}
