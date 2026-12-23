// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * A PROMPT, CUT INTO CHUNKS THE HARDWARE BATCHES WELL.
 *
 * charsiu_run had all of this to itself and charsiu_serve read a prompt a
 * token at a time. It is here so the two read one the same way, from any
 * position the cache is at: a new conversation starts at 0, a follow-up where
 * the last reply ended.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "charsiu.h"
#include "charsiu_llm.h"

/*
 * A BATCHED PREFILL CHUNK IS EVEN, AND NEVER EIGHT.
 *
 * A batched int4 matmul carries the batch size m on the WIDTH axis, and the
 * accumulator read order -- charsiu_acc_index, in src/job.c -- can only
 * express an EVEN width. That is not read off the board's answers: the real
 * function was linked into a standalone exhaustive checker and swept over
 * m = 2..96 crossed with n = 512, 2048 and 8192, asking of every (m, n) that
 * every index be in range, that no two collide, that none be left unwritten
 * and that the four consecutive slots the gather relies on stay consecutive.
 * Every even width is a clean bijection; every odd width COLLIDES, at every n,
 * with no exceptions over 95 widths. Nor can it be patched: the map covers
 * 64 * P slots per group where the group needs 32 * m, which meets only at
 * P = m/2, and no integer P exists for an odd m. The surface is organised in
 * pairs of rows, and an odd width is not a thing it can name.
 *
 * That is why two models produced wrong text. Phi-3.5's 87 token prompt at a
 * chunk of 32 was 32, 32 and TWENTY THREE; Gemma-4-E2B's 88 was 32, 32 and 24
 * and it was the odd sibling that broke. Llama-3.2-1B's 65 tokens were 32, 32
 * and a tail of 1, which is below the batching minimum and went to the token
 * loop, and its text has always been right.
 *
 * EIGHT WAS READ AS A DIFFERENT FAULT AND IT IS THE SAME ONE. m = 8 is even
 * and its read order is a bijection, and the board missed 33 rows of 904 at
 * it -- unless CHARSIU_NPU_ONEDEV put both K slices on one core. That looked
 * like the core pair. It was the NPU rail: every one of those runs was at 750
 * mV, and at the 800 mV the vendor's OPP asks the same script returns 904 of
 * 904 (2026-09-06, and 1130 of 1130 at m = 10). Both halves of the law below
 * now ask charsiu_npu_overlap_ok() instead of asking the width.
 *
 * AND THIS IS THE SPEED HALF, NOT THE SAFETY HALF. The safety half is
 * w4_batch_why_not() in src/npudev.c, which refuses an odd width -- and 8 and
 * 10 only below the OPP envelope -- and sends that chunk to a correct row at a
 * time path. This is what stops the
 * runtime ever asking for one. The two encode the same law and CANNOT SEE EACH
 * OTHER -- there is no header they can share without exporting a predicate
 * that only these two callers want -- so they must be kept in step by hand. If
 * they fall out of step the result is a refused chunk run a row at a time:
 * slower, and the same text. That asymmetry is the whole design; being too
 * conservative here costs rate, being too generous costs correctness, and only
 * npudev.c stands between the two.
 *
 * IT IS APPLIED WHATEVER THE WEIGHTS ARE. This loop cannot see whether the
 * device opened int4, int8, or never opened at all, and int8 has no known bad
 * width. A CPU only or int8 prefill therefore pays an even chunk it does not
 * need -- one token of a long prompt moved into the token loop, identical
 * output. That is the cheap direction.
 */
static int prefill_width(int rem, int cap)
{
	int w = rem < cap ? rem : cap;

	/*
	 * DOWN TO A WIDTH THE SURFACE CAN NAME. This was `w &= ~1`, which is
	 * the same answer for today's law and a second copy of it; the law is
	 * charsiu_acc_width_ok, beside the map, and tools/acc_index_check
	 * sweeps that one against charsiu_acc_index.
	 */
	while (w >= 2 && !charsiu_acc_width_ok((unsigned)w))
		w--;
	/*
	 * 4 + 4 RATHER THAN 6 + 2, and the two cost the same: two batched
	 * calls over the same eight tokens either way. 4 is a width the board
	 * has measured EXACT on 225 to 277 real tensors; 6 is even, so the
	 * layout proof covers it, but it has never been run on this hardware --
	 * and m = 8 is the standing proof that an even width can still be
	 * wrong for a reason the layout knows nothing about. When a split is
	 * forced anyway, take the arm with the board evidence.
	 */
	/*
	 * 10 AS WELL AS 8, and the dense sweep is why. Both come back
	 * missing ROW 0 of the n = 8192 tensors -- 62 of 64 at m = 8, 79 of 80
	 * at m = 10 -- so the second fault is not one width, and the version
	 * of this function that shipped an hour earlier would have handed the
	 * hardware a 10 and been wrong on one row of every wide projection.
	 *
	 * 8 -> 4 + 4 and 10 -> 6 + 4: the same two calls either way, over
	 * widths the board has measured EXACT (2, 4, 6, 12, 14, 16 ...) rather
	 * than merely even. An even width the board has never run is trusted
	 * on the layout proof, and m = 10 is the standing evidence that the
	 * layout proof alone is not enough.
	 */
	/*
	 * 2026-09-06: AND THE SPLIT IS NOW CONDITIONAL, because the fault it
	 * avoids is the NPU RAIL and not the width.
	 *
	 * Both maps quoted above were drawn at 750 mV, which overlap.h has
	 * since shown gives 11 to 25 wrong words a pass at 786 MHz where 800 mV
	 * gives none. Re-measured on the board with vdd_npu_s0 at 800000 uV,
	 * llama's 113 staged tensors, two passes a width, no override set so
	 * the widths had to pass npudev's gate to run at all:
	 *
	 *    8    904 of 904     904 of 904
	 *   10   1130 of 1130   1130 of 1130      <- never measured at 800 mV
	 *   22   2486 of 2486   2486 of 2486         before this
	 *   24   2712 of 2712   2712 of 2712
	 *
	 * THE SPLIT STAYS FOR AN OFF-ENVELOPE BOARD, and not out of caution:
	 * there it is the FASTER of the two correct paths. npudev.c refuses 8
	 * and 10 below the envelope, and a refused chunk runs a row at a time,
	 * which is far worse than two batched calls of 4. So the same reading
	 * of the same envelope picks between two working answers rather than
	 * guarding a broken one.
	 */
	if ((w == 8 || w == 10) && !charsiu_npu_overlap_ok(NULL, 0))
		w = w == 8 ? 4 : 6;
	return w >= 2 ? w : 0;
}

/* CHARSIU_PREFILL_ONECHUNK=0 turns off running a prompt that already fits
 * under the ceiling as a single chunk. See the note at the use. */
static int onechunk_on(void)
{
	static int v = -1;

	if (v < 0) {
		const char *e = getenv("CHARSIU_PREFILL_ONECHUNK");

		v = e ? atoi(e) != 0 : 1;
	}
	return v;
}

/*
 * PAD THE LAST CHUNK RATHER THAN SPLIT IT. A remainder of rem tokens that is
 * not a multiple of four either cannot be batched at all (odd: the last token
 * goes through the token loop, a whole decode step for one row) or batches at
 * a width that costs about 7% a token (2 mod 4). Rounding it UP to the next
 * multiple of four and filling the extra rows with a copy of the last real
 * token costs at most three rows the causal mask keeps every real row from
 * reading; llama_prefill_batch_keep takes the head from the last real row and
 * gives the pad positions back.
 *
 * Returns the padded width, or 0 to run rem the old way: below 3 (2 is a
 * width of its own and 1 has no pad worth a batched call), already a multiple
 * of four, wider than `lim`, or a width prefill_width would not run as it is
 * -- 8 below the envelope, say -- because a padded chunk must never be a width
 * the unpadded path would have refused.
 *
 * CHARSIU_PREFILL_PAD=0 is the control: the split, as before.
 */
static int prefill_pad_width(int rem, int lim)
{
	static int on = -1;
	int w;

	if (on < 0)
		on = charsiu_env_flag("CHARSIU_PREFILL_PAD", 1);
	if (!on || rem < 3 || !(rem & 3))
		return 0;
	w = (rem + 3) & ~3;
	if (w > lim || prefill_width(w, w) != w)
		return 0;
	return w;
}

/*
 * ONE CHUNK OF THE PROMPT FROM ids, rem tokens left, no wider than chunk:
 * padded when that is the last chunk and prefill_pad_width names a width,
 * split as before otherwise. Returns how many PROMPT tokens it consumed, 0 if
 * nothing ran (no width left, or the batch refused), with the width that ran
 * in *ran and the pad rows it carried added to *pad.
 */
static int prefill_chunk(struct llama_state *st, const struct llama_model *m,
			 const int32_t *ids, int rem, int chunk, int even,
			 int *ran, int *pad)
{
	int w = rem <= chunk ? prefill_pad_width(rem, chunk) : 0;
	int c;

	/*
	 * EVEN: the same number of chunks, ceil(rem / chunk), cut alike and
	 * rounded up to a multiple of four, so the last one is not a whole
	 * pass over the weights for a handful of rows (164 at 128 runs
	 * 84 + 80, not 128 + 36; 520 runs 5 x 104, not 4 x 128 + 8).
	 */
	if (even && rem > chunk) {
		int k = (rem + chunk - 1) / chunk;
		int t = (((rem + k - 1) / k) + 3) & ~3;

		if (t < chunk)
			chunk = t;
	}

	/*
	 * TWO EVEN CHUNKS AS ONE CALL, under the prompt pipeline
	 * (CHARSIU_PREFILL_PIPE=1, RK3588): this chunk and the next, at the
	 * widths they would have run at alone -- the second padded as the last
	 * chunk would be -- and the library told where the first ends, so the
	 * device projects one while the CPU attends the other. A third chunk,
	 * if there is one, is the next call's first.
	 */
	if (even && rem > chunk && llama_prefill_pipe_on(st)) {
		int c1 = prefill_width(rem, chunk);
		int r2 = rem - c1 < chunk ? rem - c1 : chunk;
		int w2 = r2 == rem - c1 ? prefill_pad_width(r2, chunk) : 0;
		int keep = c1 + r2;

		if (!w2) {
			w2 = prefill_width(r2, chunk);
			keep = c1 + w2;
		}
		if (c1 >= 2 && w2 >= 2 && st->pos + c1 + w2 <= st->n_ctx) {
			int32_t *buf = malloc((size_t)(c1 + w2) * sizeof(*buf));
			int i, rc;

			if (buf) {
				memcpy(buf, ids, (size_t)keep * sizeof(*buf));
				for (i = keep; i < c1 + w2; i++)
					buf[i] = ids[keep - 1];
				llama_prefill_pipe_at(st, c1);
				rc = llama_prefill_batch_keep(st, m, buf, c1 + w2,
							      st->pos, keep);
				free(buf);
				if (rc)
					return 0;
				*ran = c1 + w2;
				*pad += c1 + w2 - keep;
				return keep;
			}
		}
	}

	/* the pad rows are written to the cache, so they must fit in it */
	if (w && st->pos + w <= st->n_ctx) {
		int32_t *buf = malloc((size_t)w * sizeof(*buf));
		int i, rc;

		if (buf) {
			memcpy(buf, ids, (size_t)rem * sizeof(*buf));
			/* a real token, so every row is an ordinary row; it is
			 * never read, the head and the cache stop at rem */
			for (i = rem; i < w; i++)
				buf[i] = ids[rem - 1];
			rc = llama_prefill_batch_keep(st, m, buf, w, st->pos,
						      rem);
			free(buf);
			if (rc)
				return 0;
			*ran = w;
			*pad += w - rem;
			return rem;
		}
	}
	c = prefill_width(rem, chunk);
	if (c < 2 || llama_prefill_batch(st, m, ids, c, st->pos))
		return 0;
	*ran = c;
	return c;
}

static void prefill_note_width(struct llama_prompt *pw, int w)
{
	int i;

	for (i = 0; i < pw->used; i++)
		if (pw->w[i] == w) {
			pw->n[i]++;
			return;
		}
	if (pw->used == (int)(sizeof(pw->w) / sizeof(pw->w[0]))) {
		pw->over = 1;
		return;
	}
	pw->w[pw->used] = w;
	pw->n[pw->used] = 1;
	pw->used++;
}

/* how wide this prompt's chunks are: see include/charsiu_llm.h */
void llama_prompt_plan(const struct llama_state *st, const struct llama_model *m,
		       int n_ids, struct llama_prompt *pr)
{
	/*
	 * IN CHUNKS, BECAUSE THE BUFFERS SCALE WITH THE CHUNK. A
	 * whole prompt as one batch means n rows of every intermediate
	 * and n rows of the batched output buffer, which at a 512 token
	 * prompt is tens of megabytes for nothing: the probe's own
	 * sweep flattens after m = 16, so a longer batch buys almost no
	 * rate and costs memory linearly.
	 *
	 * AND THE FALLBACK IS DECIDED ONCE. If the first chunk is
	 * refused the whole prompt goes through the token loop, rather
	 * than half of it taking one path and half the other.
	 */
	/*
	 * 80, AND IT IS THE VENDOR'S NUMBER. Their int4 M ladder,
	 * read off a .rkllm, is 1, 16, 24, 32, 40, 48, 64 and 80, and
	 * 80 is both the widest and the most common -- 768 of 3328.
	 * The board swept 32, 64, 80 and 96 over eight models: the text
	 * is identical at every width, which it must be because a chunk
	 * changes no arithmetic, and 80 was fastest on five of the
	 * eight and never the worst.
	 *
	 * 96 ALSO CAME BACK IDENTICAL, so 80 is where the VENDOR
	 * stops and not where the hardware does. It was in the sweep
	 * for exactly that reason: a sweep that stops where they stop
	 * cannot tell a ceiling from a choice.
	 */
	/*
	 * 80 WAS THE VENDOR'S NUMBER, NOT THE HARDWARE'S, AND THE
	 * NOTE BELOW SAID SO BEFORE ANY SWEEP WENT LOOKING.
	 *
	 * "96 ALSO CAME BACK IDENTICAL, so 80 is where the VENDOR
	 * stops and not where the hardware does" -- and then
	 * board_chunk_sweep.sh walked 32 31 30 29 24 16 4 2, every one
	 * of them BELOW the default. The suspicion was written down
	 * and the sweep never went up.
	 *
	 * What decides it is the surface ceiling npudev enforces,
	 * (k_slice / 32) * m <= 5120, so the widest chunk a model can
	 * take without forcing EXTRA K slices is 163840 / k. For a
	 * model whose projections read n_embd that is:
	 *
	 *   n_embd 1024 (Qwen3-0.6B)   ->  160
	 *   n_embd 2048 (Llama-3.2-1B) ->   80
	 *
	 * and the board agrees at every length measured, 2026-09-06,
	 * two runs an arm:
	 *
	 *   Qwen3    156 tok   80: 1032   112: 1062   160:  962
	 *            404 tok       3473        3348        3272
	 *            916 tok      12016       11482       11366
	 *   Llama    111 tok   80:  872   112:  802   160:  794
	 *            257 tok       1878        1860        1933  <-- 160 LOSES
	 *
	 * Llama at 257 is the case that makes this a rule rather than
	 * "wider is better": at 160 its 2048 wide projections need two
	 * K slices where 80 needed one, and the extra read costs more
	 * than the chunk saves. Qwen3's 1024 sits exactly at 5120 and
	 * pays nothing.
	 *
	 * AND 224 IS A CLIFF, NOT A SLOPE. Qwen3's 404 token prompt
	 * takes 3272 ms at 160 and 13507 at 224, Llama's 257 goes 1862
	 * to 8595: the batched path REFUSES and every token goes
	 * through the token loop. Anything derived here must stay
	 * under it.
	 *
	 * AND THE FORMULA IS NOT THE RULE. IT SHIPPED FOR TWENTY
	 * MINUTES AND SmolLM2-135M CAME BACK 77% SLOWER.
	 *
	 * n_embd 576 puts it at 284, capped to 160, and the surface
	 * ceiling is nowhere near binding there -- (576/32)*160 = 2880
	 * against 5120. It still lost, twice, at both prompt lengths:
	 *
	 *   SmolLM2-135M  156 tok   80: 419, 417 ms   160: 744, 744
	 *                 916 tok   80: 4296, 4326    160: 6550, 6548
	 *   Qwen3-0.6B    156 tok   80: 1038, 1026    160: 982, 975
	 *                 916 tok   80: 12307, 12196  160: 10939, 11335
	 *   Llama-3.2-1B  111 tok   80: 884, 870      80 either way
	 *
	 * So the three models go 576 catastrophic, 1024 a clear win,
	 * 2048 neutral -- not monotonic in anything this formula knows,
	 * which means the surface ceiling was never the whole
	 * mechanism. Whatever hurts a small model at a wide chunk has
	 * not been found, and a rule that helps one model and cripples
	 * another is not a rule.
	 *
	 * SUPERSEDED for n_embd >= 1024 on the NPU backends: see
	 * llama_prefill_chunk_default (r456 on the RK3588, r471 on the
	 * RK3576, cut even, text identical). What follows is the
	 * history, and still the rule below 1024.
	 *
	 * 80 stays the default. CHARSIU_PREFILL_CHUNK=160 is worth
	 * about 9% on Qwen3 at every length measured and is a
	 * deployment's call until the SmolLM2 case is explained.
	 *
	 * AND IT MOVES THE TEXT, which this note did not say.
	 * r411, Llama-3.2-1B at 852 tokens, 24 generated, same boot
	 * and same binary: chunk 80 gives 8b02145bf030 and chunk 160
	 * gives d80c57a8bf86. It is also 6.8% SLOWER there -- 6787 ms
	 * against 6355 -- so on this model it loses twice.
	 *
	 * A different chunk is a different set of matmul shapes and so
	 * a different summation order, and that alone can move a
	 * token; what it is NOT is a knob a deployment can turn
	 * without re-checking its output. The Qwen3 9% was measured
	 * against the clock and nobody diffed the text.
	 */
	const char *ec = getenv("CHARSIU_PREFILL_CHUNK");
	int even = 0;
	int cdef = llama_prefill_chunk_default(st, m, &even);
	int chunk = ec ? atoi(ec) : cdef;
	int cap = llama_prefill_chunk_max(st, m);

	/* the cliff, not a preference: above this the projection is
	 * refused and every row of the prompt takes the token loop */
	if (chunk > cap) {
		if (charsiu_diag())
			fprintf(stderr, "charsiu: a chunk of %d would "
				"cross this model's surface ceiling; "
				"capped to %d\n", chunk, cap);
		chunk = cap;
	}
	/*
	 * ONE CHUNK WHEN THE WHOLE PROMPT FITS IN ONE, and this is
	 * NOT the derived default that shipped for twenty minutes.
	 *
	 * That one asked "how wide may a chunk be" and answered it from
	 * a formula, and SmolLM2 came back 77% slower. This asks a
	 * different question: given that 128 tokens are legal in a
	 * single chunk on this model, is there any reason to run them
	 * as 80 and then 48? A boundary costs a fence, a pack and a
	 * read on every tensor of every layer, and the last chunk pays
	 * all of it for 48 rows.
	 *
	 * It cannot cross the ceiling -- it is clamped to the same cap
	 * -- and it never NARROWS a chunk, so no configuration that
	 * works today can be made slower by a smaller width. The
	 * vendor's own protocol is a 128 token prompt, which is exactly
	 * the case it changes.
	 *
	 * ON. TTFT fell on all four vendor-protocol models -- 5.1%
	 * and 5.7% on Phi-3.5 and TinyLLAMA, the two whose baseline
	 * repeats, and further on the two whose baseline swings 16 to
	 * 27% between identical runs -- with the DECODE column
	 * unchanged in both arms, which is the control: a chunking
	 * change cannot touch decode, and if it had moved, the arm
	 * would have been measuring the board.
	 *
	 * AND IT IS VERIFIED WHERE IT ENGAGES, WHICH TOOK THREE
	 * TRIES. board_text_all.sh cleared eight architectures at 86 to
	 * 88 tokens; the ninth runs a 64 token prompt, below the chunk,
	 * so the knob did nothing and its matching hash said nothing. A
	 * round with a 100 number prompt then matched on all three arms
	 * because that tokenises to about 200, over the 160 ceiling --
	 * and the widths line printed beside the hash said `2x80+1x40`.
	 * At 91 tokens Llama runs `1x90`, TinyLLAMA and gemma-4 run
	 * `1x128`, and all three hash identically to the token loop.
	 *
	 * CHARSIU_PREFILL_ONECHUNK=0 is the control.
	 */
	/*
	 * NOT WHEN THE WIDENED WIDTH LANDS ON THE WRONG RESIDUE.
	 *
	 * r397 swept the width itself, on prompts built to an exact
	 * token count. Every width that is a multiple of FOUR is
	 * cheaper a token than both its neighbours two away -- eleven
	 * of eleven on Llama-3.2-1B at about 11%, six of six on
	 * Qwen3-0.6B at 6.3%, and five of six on gemma-3-1b where only
	 * the tail can vary and the effect is diluted to 2%.
	 *
	 * That is the whole of what looked like a per-model split. At
	 * 113 tokens Qwen3 widens to 1x112, which is a multiple of 4,
	 * and WINS 5.6%. At 114 Llama and tinyllama widen to 1x114,
	 * which is not, and LOSE 6.9 and 7.4%. One rule, two residues.
	 *
	 * THE REPAIR IS TO DECLINE, NOT TO ROUND. Rounding 114 down
	 * to 112 sends two tokens through the token loop: about 940 ms
	 * against 957 for 1x114, a 1.8% win. Declining gives
	 * 1x80+1x34, measured at 892 -- better than both, because the
	 * per-token rate is not the whole cost. So this only ever
	 * refuses to widen; it never picks a different width.
	 *
	 * prefill_width() rounds down to even, so the width this would
	 * produce is n_ids & ~1, and what it must avoid is that being
	 * 2 mod 4.
	 *
	 * CHARSIU_PREFILL_ONECHUNK=0 still turns the whole thing off.
	 */
	/*
	 * AND NOW A WRONG RESIDUE IS PADDED RATHER THAN DECLINED,
	 * when CHARSIU_PREFILL_PAD allows: 131 tokens run as one chunk
	 * of 132 with a pad row, where they ran 80 + 50 and a token
	 * through the token loop -- 835 ms on the board against 650
	 * for 124 in one chunk. See prefill_pad_width.
	 */
	int onepad = (onechunk_on() && n_ids > chunk && n_ids <= cap)
		   ? prefill_pad_width(n_ids, cap) : 0;

	if (onepad) {
		if (charsiu_diag())
			fprintf(stderr, "charsiu: the whole prompt (%d) "
				"fits under this model's ceiling (%d), "
				"so it goes in one chunk padded to %d\n",
				n_ids, cap, onepad);
		chunk = onepad;
	} else if (onechunk_on() && n_ids > chunk && n_ids <= cap &&
	    ((n_ids & ~1) & 3) == 0) {
		if (charsiu_diag())
			fprintf(stderr, "charsiu: the whole prompt (%d) "
				"fits under this model's ceiling (%d), "
				"so it goes in one chunk\n", n_ids, cap);
		chunk = n_ids;
	} else if (onechunk_on() && n_ids > chunk && n_ids <= cap) {
		if (charsiu_diag())
			fprintf(stderr, "charsiu: the whole prompt (%d) "
				"would widen to %d, which is 2 mod 4 and "
				"costs about 7%% a token here; keeping "
				"the %d chunk\n", n_ids, n_ids & ~1,
				chunk);
	}
	if (chunk < 2)
		chunk = 2;
	/*
	 * THE CHUNK IS A MAXIMUM, AND IT IS ROUNDED DOWN TO A WIDTH
	 * THE HARDWARE CAN EXPRESS. CHARSIU_PREFILL_CHUNK is how every
	 * sweep of this has been steered -- board_chunk_sweep.sh walks
	 * 32 31 30 29 24 16 4 2 -- so it still has to be honoured, and
	 * 31 and 29 are exactly the values that produced wrong text. It
	 * caps the width instead of being used as one.
	 *
	 * AND IT SAYS SO, ONCE. A sweep that asked for 31, silently
	 * got 30 and printed "chunks of 31" would be a table indexed by
	 * a number that never ran, which is the failure that sweep
	 * exists to avoid.
	 *
	 * UNDER charsiu_diag(), WHICH A CONVERSATION TURNS OFF. The
	 * user who set the variable by hand is owed the answer that it
	 * did not take -- and every probe and sweep runs one shot, with
	 * diag on, so they all get it. Somebody talking to the model
	 * with a stale variable in their environment is not owed a line
	 * of machinery in the middle of the conversation.
	 */
	{
		int want = chunk;

		chunk = prefill_width(chunk, chunk);
		if (chunk < 2)
			chunk = 2;
		if (chunk != want && charsiu_diag()) {
			static int said;

			if (!said++)
				fprintf(stderr, "charsiu: "
					"CHARSIU_PREFILL_CHUNK=%d is "
					"not a width this hardware can "
					"batch; using %d\n",
					want, chunk);
		}
	}
	memset(pr, 0, sizeof(*pr));
	pr->chunk = chunk;
	pr->even = even;
}

const float *llama_prompt_read(struct llama_state *st,
			       const struct llama_model *m,
			       const int32_t *ids, int n_ids,
			       int (*stop)(void *), void *arg,
			       struct llama_prompt *pr)
{
	const float *logits = NULL;
	int i;

	if (!getenv("CHARSIU_NO_BATCH_PREFILL") && n_ids >= 2) {
		/*
		 * EVERY CHUNK IS AN EVEN WIDTH, so AT MOST ONE token
		 * ever falls through to the token loop below -- 87
		 * tokens at a cap of 32 is 32 + 32 + 22 and a single
		 * token, where the old form ran a 23 the hardware
		 * cannot express.
		 *
		 * THE FALLBACK IS STILL DECIDED ONCE, and the two
		 * ways out of this loop are not the same thing. A
		 * REFUSAL by llama_prefill_batch on the first chunk
		 * leaves done at 0 and sends the whole prompt through
		 * the token loop, which is what the comment above is
		 * about. RUNNING OUT of width is not a refusal: it
		 * happens with at most one token left, and that token
		 * was always going to the token loop.
		 *
		 * AND WITH CHARSIU_PREFILL_PAD THAT ONE TOKEN IS
		 * GONE TOO: the last chunk is padded up to a multiple
		 * of four (prefill_chunk), so a prompt that ends on an
		 * odd remainder no longer pays a decode step for it.
		 */
		/* the only thing in the library that needs to know
		 * how long the whole prompt is, rather than how long
		 * this chunk is: CHARSIU_ATTN_NPU=auto. Said before
		 * the first chunk, because the decision it feeds is
		 * made when the fp16 mirror is first built and a
		 * mirror built for a prompt that will not use it
		 * costs 107 ms of upkeep it never earns back. n_ids is the
		 * NEW part of the prompt, as charsiu_run has always said it for
		 * the second turn of a conversation. */
		llama_prefill_hint(st, n_ids);
		while (pr->done < n_ids) {
			int ran = 0, c;

			if (stop && stop(arg)) {
				pr->stopped = 1;
				break;
			}
			c = prefill_chunk(st, m, ids + pr->done,
					  n_ids - pr->done, pr->chunk,
					  pr->even, &ran, &pr->npad);
			if (c <= 0) {
				/* a refused chunk may have marked rows of the
				 * attention mirror it never finished */
				llama_cache_truncate(st, st->pos);
				break;
			}
			pr->done += c;
			prefill_note_width(pr, ran);
		}
		if (pr->done > 0)
			logits = st->logits;
	}
	/* the hint was about this prompt and it is over */
	llama_prefill_hint(st, 0);
	/* whatever is left, and everything if nothing was batched */
	for (i = pr->done; i < n_ids && !pr->stopped; i++) {
		if (stop && !((i - pr->done) & 31) && stop(arg)) {
			pr->stopped = 1;
			break;
		}
		logits = llama_forward(st, ids[i], st->pos);
	}
	return pr->stopped ? NULL : logits;
}
