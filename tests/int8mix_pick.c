// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * The RK3576's int8 layers chosen from a calibration record (src/int8mix.c),
 * on small records written here: what is taken, what is never taken, and
 * which files are refused.
 */
#include <stdio.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"

#define MD5 "0123456789abcdef0123456789abcdef"
static int fails;

/* pick from a record of `body` under a header for (md5, size 7) */
static int pick(const char *body, const char *md5, double pct, int split,
		char *spec, double *used)
{
	FILE *f = tmpfile();
	int n;

	if (!f)
		return -2;
	fprintf(f, "charsiu-int8mix 1 md5=%s size=7\n%s", md5, body);
	rewind(f);
	n = charsiu_int8mix_pick(f, MD5, 7, pct, split, spec, 4096, used);
	fclose(f);
	return n;
}

static void want(const char *what, const char *body, double pct, int split,
		 int n, const char *spec)
{
	char got[4096];
	double used;
	int g = pick(body, MD5, pct, split, got, &used);

	if (g != n || strcmp(got, spec) || used > pct + 1e-9) {
		printf("  FAIL %s: %d \"%s\" (%.2f%%), want %d \"%s\"\n", what,
		       g, got, used, n, spec);
		fails++;
	}
}

/* n k err4 err8 act8 act8s out. o is 1000 weights, the head 94000:
 * 100000 in all, so one o call is 1% */
#define HEAD "output.weight 1000 94 9 0 0 0 100\n"
#define O(l, e4, e8, a8, as) \
	"blk." l ".attn_output.weight 10 100 " e4 " " e8 " " a8 " " as " 100\n"
#define SIX O("0", "9", "0", "0", "0") O("1", "8", "0", "0", "0") \
	    O("2", "1", "0", "0", "0") O("3", "7", "0", "0", "0") \
	    O("4", "2", "1", "9", "0") O("5", "0", "0", "0", "0")

int main(void)
{
	char s[4096];
	double u;

	want("best two, a run", HEAD SIX, 2.0, 0, 2, "0-1:attn_output");
	want("best three, a gap", HEAD SIX, 3.0, 0, 3,
	     "0-1:attn_output,3:attn_output");
	want("nothing that loses or gains nothing", HEAD SIX, 50.0, 0, 4,
	     "0-3:attn_output");
	want("the split's activation error", HEAD SIX, 50.0, 1, 5,
	     "0-4:attn_output");
	want("under one call of budget", HEAD SIX, 0.9, 0, 0, "");

	/* a call goes whole, or not at all: k's loss outweighs q and v */
	want("q, k and v together",
	     "blk.0.attn_q.weight 10 100 9 0 0 0 100\n"
	     "blk.0.attn_k.weight 10 100 9 0 0 0 100\n"
	     "blk.0.attn_v.weight 10 100 9 0 0 0 100\n" HEAD, 5.0, 0, 1,
	     "0:attn_q+attn_k+attn_v");
	want("k loses more than q and v gain",
	     "blk.0.attn_q.weight 10 100 1 0 0 0 100\n"
	     "blk.0.attn_k.weight 10 100 1 0 90 0 100\n"
	     "blk.0.attn_v.weight 10 100 1 0 0 0 100\n" HEAD, 5.0, 0, 0, "");
	/* one line with no output spoils its call and nothing else */
	want("out 0", "blk.0.ffn_gate.weight 10 100 9 0 0 0 0\n"
	     "blk.0.ffn_up.weight 10 100 9 0 0 0 100\n"
	     "blk.0.ffn_down.weight 10 100 9 0 0 0 100\n" HEAD, 9.0, 0, 1,
	     "0:ffn_down");
	want("nan", "blk.0.ffn_down.weight 10 100 nan 0 0 0 100\n" HEAD, 9.0,
	     0, 0, "");
	want("not a projection", "blk.0.attn_q_norm.weight 10 100 9 0 0 0 1\n"
	     "v.blk.0.attn_q.weight 10 100 9 0 0 0 1\n" HEAD, 90.0, 0, 0, "");

	/* another gguf's, cut short, empty, none */
	if (pick(HEAD SIX, "ffffffffffffffffffffffffffffffff", 5.0, 0, s, &u) != -1 ||
	    pick(HEAD "blk.0.attn_output.weight 10 100 9 0", MD5, 5.0, 0, s, &u) != -1 ||
	    pick(HEAD "blk.0.attn_output.weight 10 100 9 0\n", MD5, 5.0, 0, s, &u) != -1 ||
	    pick("", MD5, 5.0, 0, s, &u) != -1 ||
	    charsiu_int8mix_pick(NULL, MD5, 7, 5.0, 0, s, sizeof(s), &u) != -1) {
		printf("  FAIL a record that is not this model's was read\n");
		fails++;
	}
	/* a spec that does not fit chooses nothing rather than part of it */
	{
		FILE *f = tmpfile();

		fprintf(f, "charsiu-int8mix 1 md5=" MD5 " size=7\n%s", HEAD SIX);
		rewind(f);
		if (charsiu_int8mix_pick(f, MD5, 7, 3.0, 0, s, 20, &u) != -1 || s[0]) {
			printf("  FAIL a spec cut short: \"%s\"\n", s);
			fails++;
		}
		fclose(f);
	}
	if (fails)
		return 1;
	printf("int8mix_pick: the choice, the budget and the refusals OK\n");
	return 0;
}
