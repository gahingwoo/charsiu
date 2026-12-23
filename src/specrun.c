// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * WHETHER A REPLY SPECULATES, AND WHERE THE CACHE ENDS AFTER ONE THAT DID.
 *
 * charsiu_run had both to itself. They are here so charsiu_serve answers the
 * same way: one default, one set of switches, one list of refusals. How a pass
 * works, and the policy that decides about each, is llama_spec_step's
 * (src/llama.c).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"

/*
 * CHARSIU_NPU3588_SPEC=0 keeps speculation off the rk3588 NPU backend; on by
 * default since r472 (TaishanPi 4M, 3 reps, text identical in every arm):
 * Qwen3-0.6B decode with CHARSIU_SPEC=auto against off, 36.1 -> 85-88 tok/s
 * on an explain prompt, 36.0 -> 59 on a copy list, 36.1 -> 82-84 on a
 * story, 36.0 -> 56.5 on code; Llama-3.2-1B 21.5-21.9 -> 27-31; Qwen3-1.7B
 * 15.1-15.2 -> 14.9-15.0 (the policy backs off where drafts are rejected). The verify pass there is the
 * batched forward that charsiu_ppl --batch scores, and that is the token
 * loop's logits to the bit at every chunk width from 2 up (the sim and the
 * board give the same fnv64 as the token loop), so it can change speed and
 * not text. Whether a pass of 2 to 6 rows costs little enough over a plain
 * token to gain is what the board has to say: the batched path does not
 * take the decode-only knobs (STREAM, DECODE_H, KDIAG, FUSE), and the auto
 * policy measures both and stops when a pass does not pay.
 */
static int r88_spec_ok(void)
{
	return charsiu_env_flag("CHARSIU_NPU3588_SPEC", 1);
}

/*
 * CHARSIU_SPEC / --spec: "auto" is the policy, a number is that many drafts
 * a pass (0 off), and an empty value is off, as charsiu_env_flag reads one.
 * ANYTHING ELSE IS SAID AND MEANS OFF: atoi("on") is 0, and a switch whose
 * misspelling silently meant "off" would be read as speculation gaining
 * nothing.
 */
int llama_spec_parse(const char *v)
{
	char *end;
	long k;

	if (!v || !*v)
		return 0;
	if (!strcmp(v, "auto"))
		return LLAMA_SPEC_AUTO;
	k = strtol(v, &end, 10);
	if (*end || k < 0) {
		fprintf(stderr, "charsiu: speculation \"%s\" is not auto, 0 or"
			" a draft count; not speculating\n", v);
		return 0;
	}
	return (int)k;
}

/*
 * AUTO BY DEFAULT, BECAUSE THE TEXT CANNOT MOVE. Auto runs the cost
 * policy in llama.c (the note over spec_policy): it speculates only
 * where this run's own timings and acceptance say it pays, and backs
 * off when a pass loses. 0 is off -- the plain loop, untouched; K > 0
 * is K drafts every pass, no policy.
 *
 * It was off for a day because on the NPU it changed the text of one
 * prompt of 21 (Qwen3-0.6B, a short story, from token 39). The cause
 * was the batched gather adding K-slice partials in device order while
 * the one-row path adds them in slot order; npudev.c now adds them in
 * the one-row order whatever the deal. Since then charsiu_ppl prints a
 * hash of every logit, and on the CM5 the token loop and --batch at
 * widths 2, 4, 6 and 80 print the same hash on Qwen3-0.6B, Llama-3.2-1B
 * and Qwen3-1.7B (the old order prints another, on all three). Against
 * CHARSIU_SPEC=0, auto kept the text of all 21 prompts and was slower
 * on none: 1.06-1.08x on short chat, 1.2-2.4x on copy-heavy prompts.
 *
 * The board scripts pin 0 anyway (tests/board_clk.sh) and spell the
 * policy CHARSIU_SPEC=auto when they want it.
 */
int llama_spec_default(void)
{
	const char *e = getenv("CHARSIU_SPEC");

	return e ? llama_spec_parse(e) : LLAMA_SPEC_AUTO;
}

int llama_spec_open(struct llama_spec *sp, const struct llama_state *st,
		    const struct llama_model *m, int k, int plain_only,
		    int say, const int32_t *ids, int n_ids)
{
	const char *why = llama_batch_why_not(m);
	int i;

	/*
	 * SAY WHY IT IS OFF, EVERY WAY IT CAN BE. A run asked to speculate
	 * that ran plain looks like speculation gaining nothing, and that is
	 * a different fact.
	 *
	 * AUTO SAYS LESS THAN FORCED. Nobody asked auto to speculate, so a
	 * sampled run stays quiet -- sampling is plain, as it always was --
	 * and a refused model is said once, because "speculation gained
	 * nothing" and "speculation never ran" still read the same in a log.
	 *
	 * AND ONCE A PROCESS, UNDER charsiu_diag(). This runs every turn, so a
	 * conversation with a model the batched forward refuses printed the
	 * same refusal under every question; auto not speculating is not
	 * something the person asking has to act on.
	 */
	if (k == LLAMA_SPEC_AUTO) {
		static int said;

		say = say && charsiu_diag() && !said;
		if (plain_only)
			return 0;
		if (llama_npu_is_rk3588(st) && !r88_spec_ok()) {
			if (say && ++said)
				fprintf(stderr, "charsiu: speculation (auto) "
					"off on the rk3588 NPU backend "
					"(CHARSIU_NPU3588_SPEC=0)\n");
			return 0;
		}
		if (why) {
			if (say && ++said)
				fprintf(stderr, "charsiu: speculation (auto) "
					"off, the batched forward refuses "
					"this model (%s)\n", why);
			return 0;
		}
		if (llama_spec_init(sp, m, k, st->n_ctx)) {
			fprintf(stderr, "charsiu: speculation off, no "
				"memory\n");
			return 0;
		}
	} else if (k > 0) {
		if (plain_only) {
			fprintf(stderr, "charsiu: --spec under --temp needs "
				"CHARSIU_SPEC_SAMPLE=1; not speculating\n");
			return 0;
		}
		if (llama_npu_is_rk3588(st) && !r88_spec_ok()) {
			fprintf(stderr, "charsiu: --spec off on the "
				"rk3588 NPU backend "
				"(CHARSIU_NPU3588_SPEC=0 turned it off)\n");
			return 0;
		}
		if (why) {
			fprintf(stderr, "charsiu: --spec off, the batched "
				"forward refuses this model (%s)\n", why);
			return 0;
		}
		if (llama_spec_init(sp, m, k, st->n_ctx)) {
			fprintf(stderr, "charsiu: --spec off, no memory\n");
			return 0;
		}
	} else {
		return 0;
	}
	for (i = 0; i < n_ids; i++)
		llama_spec_push(sp, ids[i]);
	return 1;
}

/*
 * THE CACHE ENDS WHERE THE PLAIN LOOP'S WOULD. That loop forwards
 * every token it produces. A speculative run can stop past it -- drafts
 * accepted but not yet printed when the count ran out or the model ended
 * its turn -- or one short, the last correction being the next pass's row 0
 * and not in the cache. A single shot run never reads the cache again, but
 * the next turn of a conversation does: on the CM5, Qwen3-0.6B's second turn
 * started two unprinted tokens late and its text left the plain
 * loop's.
 */
void llama_spec_settle(struct llama_state *st, int want, int32_t last)
{
	if (st->pos > want)
		llama_cache_truncate(st, want);
	else if (st->pos + 1 == want && last >= 0 && st->pos < st->n_ctx)
		llama_forward(st, last, st->pos);
}
