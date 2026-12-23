// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * charsiu_run - the CPU decode loop, which is the oracle.
 *
 * Its job is to be checkable, not fast:
 *
 *   --tokens   prints the tokenization and stops, so the tokenizer can be
 *              diffed against a reference without running the model;
 *   --logits N prints the top N logits after the prompt, which is the surface
 *              a version with the NPU under the projections is compared on;
 *   greedy by default, because a sampler that reaches for a random number is
 *              not something two runs can be diffed against.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"
#include "charsiu_vision.h"
#include "chatcmd.h"

/*
 * CTRL-C IN A CONVERSATION STOPS THE REPLY, NOT THE PROGRAM. Killing the
 * process threw away the staged NPU tensors along with an answer nobody
 * wanted to finish reading, and the next question paid the staging again.
 * The first ^C asks the generation loop to stop at the next token; a second
 * one before it has, or one at the prompt, leaves.
 */
static volatile sig_atomic_t stop_reply;

static void on_sigint(int sig)
{
	(void)sig;
	if (stop_reply)
		_exit(130);
	stop_reply = 1;
}

static const char *slash_base(const char *p)
{
	const char *s = strrchr(p, '/');

	return s ? s + 1 : p;
}

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* user and system time of every thread of this process, in ms */
static double cpu_ms(void)
{
	struct rusage u;

	if (getrusage(RUSAGE_SELF, &u))
		return 0;
	return (double)(u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1e3 +
	       (double)(u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e3;
}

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

/*
 * WHICH WIDTHS ACTUALLY RAN, on the line a round pastes out.
 *
 * "chunks of 32" is not a width: on 87 tokens it is 32, 32 and 23, and the 23
 * was the whole question -- board_chunk_sweep.sh had to reconstruct it from
 * the token count because nothing printed it. The chunks are not uniform any
 * more, so they are counted by width and printed, and the line cannot be read
 * as one number.
 */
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

struct prefill_widths {
	int w[6];
	int n[6];
	int used;
	int over;		/* more distinct widths than the table holds */
};

static void prefill_note_width(struct prefill_widths *pw, int w)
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

static void prefill_say_widths(const struct prefill_widths *pw)
{
	int i;

	for (i = 0; i < pw->used; i++)
		fprintf(stderr, "%s%dx%d", i ? "+" : " (widths ",
			pw->n[i], pw->w[i]);
	if (pw->used)
		fprintf(stderr, "%s)", pw->over ? "+.." : "");
}

/*
 * CHARSIU_SPEC / --spec: "auto" is the policy, a number is that many drafts
 * a pass (0 off), and an empty value is off, as charsiu_env_flag reads one.
 * ANYTHING ELSE IS SAID AND MEANS OFF: atoi("on") is 0, and a switch whose
 * misspelling silently meant "off" would be read as speculation gaining
 * nothing.
 */
#define SPEC_AUTO (-5)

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

static int spec_parse(const char *v)
{
	char *end;
	long k;

	if (!v || !*v)
		return 0;
	if (!strcmp(v, "auto"))
		return SPEC_AUTO;
	k = strtol(v, &end, 10);
	if (*end || k < 0) {
		fprintf(stderr, "charsiu: speculation \"%s\" is not auto, 0 or"
			" a draft count; not speculating\n", v);
		return 0;
	}
	return (int)k;
}

/*
 * CHARSIU_SPEC_SAMPLE: speculate under --temp too. 0 (the default) leaves a
 * sampled run plain, as before; 1 is the match rule, 2 the residual rule
 * (src/samplerow.h, over charsiu_spec_commit, has both and why they are the
 * same distribution). Anything else is said and means 0.
 */
static int spec_sample_mode(void)
{
	const char *v = getenv("CHARSIU_SPEC_SAMPLE");

	if (!v || !*v || !strcmp(v, "0"))
		return 0;
	if (!strcmp(v, "1") || !strcmp(v, "2"))
		return v[0] - '0';
	fprintf(stderr, "charsiu: CHARSIU_SPEC_SAMPLE=\"%s\" is not 0, 1 or 2;"
		" a sampled run will not speculate\n", v);
	return 0;
}

static void usage(void)
{
	fprintf(stderr,
"usage: charsiu_run MODEL.gguf [options]\n"
"  -p TEXT       the prompt (default: a short one)\n"
"  -f FILE       read the prompt from a file\n"
"  --chat        wrap the prompt in the chat template the file asks for\n"
"  --sys TEXT    the system message, with --chat\n"
"  -n N          how many tokens to generate (default 64; in a\n"
"                 conversation, until the reply ends or the context does)\n"
"  -c N          context, in tokens (default: the model's training context)\n"
"  -t N          threads (default: one per CPU of the fast cluster on a\n"
"                 big.LITTLE board, one per CPU elsewhere; more than the\n"
"                 fast CPUs only with CHARSIU_POOL_LITTLE=1)\n"
"  --temp T      sample at temperature T instead of greedy\n"
"  --top-p P     nucleus cutoff, with --temp\n"
"  --seed S      the sampler seed\n"
"  --tokens      print the tokenization and stop\n"
"  --logits N    print the top N logits after the prompt and stop\n"
"  --info        print what the file says about the model and stop\n"
"  --no-bos      do not prepend the begin-of-text token\n"
"  --bos         prepend it even if the file says not to\n"
"  --show-special  print control tokens instead of hiding them\n"
"  --ignore-eos  keep going past end-of-generation, for a longer diff\n"
"  --spec K      speculate: auto by default, which decides a pass at a\n"
"                 time from measured costs; 0 is off; 1..5 is that many\n"
"                 drafts every pass. With --temp it runs plain unless\n"
"                 CHARSIU_SPEC_SAMPLE=1, which samples losslessly.\n"
"                 The text is the plain loop's: a verify row computes the\n"
"                 same bits as a single step.\n"
"  --repeat N     run the same prompt N times in ONE process, so a rate\n"
"                 question does not pay for N model loads. The cache is\n"
"                 reset between them and each is separated by a marker\n"
"                 line on stdout.\n"
"  -i, --interactive  a conversation: the model and the NPU tensors stay\n"
"                 staged, so a turn after the first does not stage again.\n"
"                 / opens the commands (/help lists them), Ctrl-C stops a\n"
"                 reply; CHARSIU_PLAIN=1 reads plain lines on a terminal.\n"
"                 It also turns the running commentary off (CHARSIU_DIAG=1\n"
"                 keeps it; CHARSIU_DIAG=0 turns it off in a one-shot run)\n"
"  --hold-secs N  after generating, stay alive N seconds with the model\n"
"                 still mapped and the NPU still open, so an idle session\n"
"                 can be measured from outside\n"
"  --details     print the technical lines behind a short sentence (the\n"
"                 memory plan when the model does not fit, the weight\n"
"                 width, the int4 steps) as they happen; CHARSIU_DETAILS=1\n"
"                 is the same. In a conversation /details shows them later\n"
"  -q            do not echo the prompt\n");
}

/*
 * THE BOARD'S TEMPERATURE, AND THE RATE IN TWO HALVES.
 *
 * An earlier run of the same model at the same weight width reached 17.1 tok/s
 * and was not kept; the likeliest reason is that the board had just been
 * switched on. Four fifths of a token is the NPU sitting on the DRAM roof and
 * will not move with a clock, but the twelve milliseconds of CPU around it
 * will, and so will the DDR.
 *
 * "Maybe it was cold" is not a measurement and cannot be argued with. A
 * temperature at each end of the run, and the generation rate split in half,
 * turn it into one: a run that starts at 45 and ends at 78 with the second half
 * slower than the first has throttled, and the log says so without needing a
 * second run to compare against.
 *
 * Reads the hottest thermal zone. Says nothing if sysfs has none, which is what
 * happens on the build host.
 */
static double board_temp_c(void)
{
	double hottest = 0.0;

	for (int z = 0; z < 16; z++) {
		char path[80];
		FILE *f;
		long milli = 0;

		snprintf(path, sizeof(path),
			 "/sys/class/thermal/thermal_zone%d/temp", z);
		f = fopen(path, "r");
		if (!f)
			continue;
		if (fscanf(f, "%ld", &milli) == 1 && milli / 1000.0 > hottest)
			hottest = milli / 1000.0;
		fclose(f);
	}
	return hottest;
}

/*
 * THERE ARE THREE EXITS AND THE FIRST ONE IN THE FILE IS THE PROBE'S. The
 * vision tower's close landed there -- a branch an ordinary run never takes --
 * so the tower was never closed, its pool never freed, and the one line saying
 * how much of the picture reached the hardware never printed. Three board
 * rounds went by looking for that line.
 */
static void vision_done(struct charsiu_vision *v, int have, float *embd)
{
	if (!have)
		return;
	charsiu_vision_close(v);
	free(embd);
}

int main(int argc, char **argv)
{
	const char *path = NULL, *prompt = NULL, *promptfile = NULL;
	/*
	 * MEASURED: Phi-3.5-mini answers NOTHING AT ALL when given a system
	 * turn -- six generated tokens, every one a newline -- and answers
	 * properly without one. The template and the token count are identical
	 * either way, checked against a hand-written prompt, so this is the
	 * model and not the rendering. --sys is still honoured if asked for.
	 */
	const char *sys = NULL;
	int n_gen = 64, n_ctx = 0, nthreads = 0, chat = 0, quiet = 0;
	int n_gen_set = 0;
	const char *image = NULL, *mmproj = NULL;
	struct charsiu_vision vis;
	float *img_embd = NULL;
	unsigned img_tok = 0;
	int have_vision = 0, n_img_at = -1;
	int show_tokens = 0, show_logits = 0, show_info = 0;
	/*
	 * -1 MEANS ASK THE FILE. tokenizer_encode has always taken that and
	 * gguf's tokenizer.ggml.add_bos_token has always been read into the
	 * tokenizer, but this tool passed a hard 1, so a model whose file says
	 * not to prepend one got one anyway. Llama 3 says true, which is why it
	 * never showed.
	 */
	int add_bos = -1, show_special = 0;
	int ignore_eos = 0;
	/*
	 * --spec K, or CHARSIU_SPEC=K: prompt-lookup drafts verified in one
	 * batched pass.
	 *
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
	int spec_k = getenv("CHARSIU_SPEC") ? spec_parse(getenv("CHARSIU_SPEC"))
					  : SPEC_AUTO;
	struct llama_spec spec;
	int spec_on = 0;
	unsigned batch_probe = 0;
	float temp = 0.0f, top_p = 0.9f;
	uint64_t seed = 1234;
	struct llama_model m;
	struct llama_state *st;
	int32_t *ids;
	int n_ids, max_ids;
	char *text = NULL;
	/*
	 * --cache writes the quantised weights beside the model the first time
	 * and reads them back after, which is the difference between 20 seconds
	 * of startup and about five. It is OPT IN because it puts 620 MB next
	 * to somebody's model file and doing that unasked is rude.
	 */
	const char *cache = NULL;
	int hold_secs = 0;
	int interactive = 0, turn;
	/*
	 * --repeat EXISTS BECAUSE THE PROBES WERE PAYING FOR A MODEL LOAD
	 * PER SAMPLE.
	 *
	 * board_intermittent asks a rate question -- how often does the batched
	 * prompt come back wrong -- and answered it by starting this program
	 * once per sample: 16 runs an arm, three arms, plus controls, is 51
	 * loads of a 2.2 GB model. Phi-3.5 stages in about eight seconds, so
	 * the great majority of that round was spent re-uploading weights that
	 * had not changed, to measure something that happens after they are
	 * uploaded.
	 *
	 * This runs the same prompt N times in ONE process, resetting the cache
	 * position between them, which is what -i already does for a
	 * conversation. The model and the staged NPU tensors stay put.
	 */
	int repeat = 1;
	char cachepath[1024];
	int wcache_cap = 0;
	double t_load, t0, t_prompt, stage0 = 0.0;
	double temp_start = 0.0, t_half = 0.0;
	int i;

	for (i = 1; i < argc; i++) {
		const char *a = argv[i];

#define NEXT() (i + 1 < argc ? argv[++i] : (usage(), exit(2), ""))
		if (a[0] != '-' && !path) path = a;
		else if (!strcmp(a, "-p")) prompt = NEXT();
		else if (!strcmp(a, "-f")) promptfile = NEXT();
		else if (!strcmp(a, "--sys")) sys = NEXT();
		else if (!strcmp(a, "--chat")) chat = 1;
		else if (!strcmp(a, "-n")) { n_gen = atoi(NEXT()); n_gen_set = 1; }
		else if (!strcmp(a, "-c")) n_ctx = atoi(NEXT());
		else if (!strcmp(a, "-t")) nthreads = atoi(NEXT());
		else if (!strcmp(a, "--temp")) temp = (float)atof(NEXT());
		else if (!strcmp(a, "--top-p")) top_p = (float)atof(NEXT());
		else if (!strcmp(a, "--seed")) seed = strtoull(NEXT(), NULL, 0);
		else if (!strcmp(a, "--tokens")) show_tokens = 1;
		else if (!strcmp(a, "--logits")) show_logits = atoi(NEXT());
		else if (!strcmp(a, "--info")) show_info = 1;
		else if (!strcmp(a, "--no-bos")) add_bos = 0;
		else if (!strcmp(a, "--bos")) add_bos = 1;
		else if (!strcmp(a, "--show-special")) show_special = 1;
		else if (!strcmp(a, "--ignore-eos")) ignore_eos = 1;
		else if (!strcmp(a, "--spec")) spec_k = spec_parse(NEXT());
		/*
		 * AFTER STAGING AND INSTEAD OF GENERATING. The question is
		 * what batching buys on this board's own weights, and a token
		 * loop would only add noise to it.
		 */
		else if (!strcmp(a, "--batch-probe") && i + 1 < argc)
			batch_probe = (unsigned)atoi(argv[++i]);
		else if (!strcmp(a, "--hold-secs")) hold_secs = atoi(NEXT());
		else if (!strcmp(a, "-i") || !strcmp(a, "--interactive"))
			interactive = 1;
		else if (!strcmp(a, "--repeat") && i + 1 < argc)
			repeat = atoi(argv[++i]);
		else if (!strcmp(a, "--cache")) cache = "";
		else if (!strcmp(a, "--cache-at")) cache = NEXT();
		else if (!strcmp(a, "-q")) quiet = 1;
		/* the technical lines the short sentences stand for */
		else if (!strcmp(a, "--details")) setenv("CHARSIU_DETAILS", "1", 1);
		else if (!strcmp(a, "--image")) image = NEXT();
		else if (!strcmp(a, "--mmproj")) mmproj = NEXT();
		/*
		 * WHICH COMMIT IS THIS BINARY. /opt/charsiu is not a git
		 * checkout and neither is /root/charsiu_run_<name>, which is
		 * how every board binary actually arrives. So every round has
		 * recorded the machine, the clock and the wall time, and tied
		 * its numbers to a version by somebody remembering which file
		 * they copied. The commit is compiled in; this prints it and
		 * exits, so a script can ask a binary what it is rather than
		 * asking its mtime.
		 */
		else if (!strcmp(a, "--version")) {
			printf("%s\n", CHARSIU_BUILD);
			return 0;
		}
		else { usage(); return 2; }
#undef NEXT
	}
	if (!path) {
		usage();
		return 2;
	}
	/* --mmproj as given: the tower /image opens later, if one was named */
	const char *mmproj_given = mmproj;
	if (nthreads > 0) {
		char buf[32];

		/* the pool reads this on first use */
		snprintf(buf, sizeof(buf), "%d", nthreads);
		setenv("CHARSIU_THREADS", buf, 1);
	}

	/*
	 * A CONVERSATION SHOWS THE CONVERSATION. Everything this tree prints
	 * to explain itself -- the CPU pin, the governor, which tensors did not
	 * reach the hardware and why, which path the prompt took -- is written
	 * for a board log, and in a chat it lands in front of somebody who
	 * typed a question and is waiting. A stable install is somebody's way
	 * to run a model, not a probe.
	 *
	 * BEFORE THE LOAD, because the thread pool pins and reports on its
	 * way up and that happens inside it.
	 */
	if (interactive) {
		charsiu_diag_quiet(1);
		/* a short sentence points at /details, not at --details */
		charsiu_details_chat(1);
	}

	t0 = now_ms();
	/*
	 * CHARSIU_WCACHE=1: the same cache with no flag, under XDG_CACHE_HOME
	 * (charsiu_cache_path) rather than beside the model, so a runner can
	 * turn it on from the environment. Opt in for the same reason as
	 * --cache: it writes 0.36 GB (Qwen3-0.6B) to 0.9 GB (1.7B) unasked.
	 */
	if (!cache && path && charsiu_env_flag("CHARSIU_WCACHE", 0)) {
		const char *cp = charsiu_cache_path(path, cachepath,
						    sizeof(cachepath));
		struct stat cs, ms;

		if (cp && !stat(cp, &cs)) {
			charsiu_cache_touch(cp);
			cache = cp;
		} else if (cp && !stat(path, &ms)) {
			/*
			 * A FIRST START WRITES IT, AND SAYS SO ONCE. The codes
			 * and the packed slices together come to about 1.1 to
			 * 1.2 times the gguf; a filesystem that would keep less
			 * than 1 GB free after that does not get one.
			 */
			unsigned long long need =
				(unsigned long long)ms.st_size / 5 * 6;

			if (charsiu_cache_room(cp, need, 1ull << 30)) {
				fprintf(stderr, "charsiu: keeping this model's "
					"prepared weights in %s (about %llu MB, "
					"once; later starts skip the preparation; "
					"CHARSIU_WCACHE=0 turns this off)\n", cp,
					need >> 20);
				cache = cp;
			} else {
				fprintf(stderr, "charsiu: not caching the "
					"prepared weights: under 1 GB would be "
					"left free\n");
			}
		}
		wcache_cap = 1;
	}
	if (cache) {
		struct stat sb;
		char stamp[64];

		if (!*cache) {
			snprintf(cachepath, sizeof(cachepath), "%s.wcache",
				 path ? path : "model");
			cache = cachepath;
		}
		/*
		 * The stamp is the model's size and mtime. A cache whose header
		 * does not match it is rebuilt rather than trusted: the failure
		 * mode of a stale cache is a slightly wrong sentence, which is
		 * far worse than a slow start.
		 */
		if (path && !stat(path, &sb))
			snprintf(stamp, sizeof(stamp), "%llu:%llu",
				 (unsigned long long)sb.st_size,
				 (unsigned long long)sb.st_mtime);
		else
			snprintf(stamp, sizeof(stamp), "nostat");
		setenv("CHARSIU_NPU_CACHE", cache, 1);
		setenv("CHARSIU_NPU_CACHE_STAMP", stamp, 1);
	}

	enum chat_fmt fmt = CHAT_LLAMA3;

	if (llama_load(&m, path) < 0)
		return 1;
	t_load = now_ms() - t0;
	/* CHARSIU_WCACHE_MAX_MB (default 4096): the directory's ceiling */
	if (wcache_cap && cache) {
		const char *mx = getenv("CHARSIU_WCACHE_MAX_MB");
		unsigned long long cap = (mx && *mx ? strtoull(mx, NULL, 10)
					  : 4096ull) << 20;

		charsiu_cache_prune(cache, cap);
	}
	fmt = chat_format_of(m.tk);

	/*
	 * AN mmproj IS A SEPARATE FILE FROM THE MODEL, and it is the most
	 * likely thing a person does not have. Guess the conventional name
	 * beside the model before asking for it, and if that fails say the two
	 * paths tried rather than "no such file".
	 */
	if (image) {
		char guess[1024];

		if (!mmproj && path) {
			const char *slash = strrchr(path, '/');
			int dirlen = slash ? (int)(slash - path) + 1 : 0;

			snprintf(guess, sizeof(guess), "%.*smmproj-%s", dirlen,
				 path, slash ? slash + 1 : path);
			mmproj = guess;
		}
		/*
		 * A TEXT MODEL IS THE COMMON CASE, NOT A BROKEN FILE. Asked
		 * about a picture, Qwen3 answered "mmproj-Qwen3...gguf will
		 * not open as a gguf" and a vision-tower table of zeros.
		 */
		if (mmproj == guess && access(guess, R_OK)) {
			fprintf(stderr, "charsiu: %s does not see pictures: "
				"there is no %s beside it.\n"
				"  charsiu pull marks the models that do as SEES "
				"PICTURES; --mmproj FILE names a tower by hand\n",
				slash_base(path), slash_base(guess));
			return 1;
		}
		if (charsiu_vision_open(&vis, mmproj)) {
			fprintf(stderr, "charsiu_run: %s\n",
				charsiu_vision_why_not(&vis));
			charsiu_vision_describe(&vis, stderr);
			return 1;
		}
		have_vision = 1;
		/*
		 * THE PROJECTOR HAS TO LAND IN THIS MODEL'S SPACE. An mmproj
		 * from a different model opens, reads and computes, and then
		 * hands over rows of the wrong width -- which as a memcpy is a
		 * fluent answer about nothing.
		 */
		if (charsiu_vision_width(&vis) != m.n_embd) {
			fprintf(stderr, "charsiu_run: this tower makes %u wide "
				"embeddings and the model takes %u -- the "
				"mmproj belongs to a different model\n",
				charsiu_vision_width(&vis), m.n_embd);
			return 1;
		}
		{
			char err[256] = "";
			float *px = charsiu_image_load(image, vis.image_size,
						       err, sizeof(err));

			if (!px) {
				fprintf(stderr, "charsiu_run: %s\n", err);
				return 1;
			}
			charsiu_vision_normalise(&vis, px);
			img_tok = charsiu_vision_tokens(&vis);
			img_embd = malloc((size_t)img_tok * m.n_embd *
					  sizeof(float));
			if (!img_embd || charsiu_vision_encode(&vis, px,
							       img_embd)) {
				fprintf(stderr, "charsiu_run: the tower would "
					"not run\n");
				free(px);
				return 1;
			}
			free(px);
			if (charsiu_diag())
				fprintf(stderr, "charsiu: %s is %u tokens "
					"through the vision tower\n",
					image, img_tok);
		}
	}
	/*
	 * The default, once the format is known. phi3 gets none for the reason
	 * above; the others are unchanged, and an explicit --sys wins over both.
	 */
	if (!sys)
		sys = (fmt == CHAT_PHI3 || fmt == CHAT_GEMMA ||
		       fmt == CHAT_GEMMA4) ?
		      "" : "You are a helpful assistant.";

	if (show_info) {
		printf("file        %s\n", path);
		printf("gguf        v%u, %llu tensors, %llu keys\n", m.gguf.version,
		       (unsigned long long)m.gguf.n_tensors,
		       (unsigned long long)m.gguf.n_kv);
		printf("n_embd      %u\n", m.n_embd);
		printf("n_layer     %u\n", m.n_layer);
		printf("n_head      %u  (kv %u, head_dim %u)\n", m.n_head, m.n_head_kv, m.head_dim);
		printf("n_ff        %u\n", m.n_ff);
		printf("n_vocab     %u\n", m.n_vocab);
		printf("n_ctx_train %u\n", m.n_ctx_train);
		printf("rms_eps     %g\n", (double)m.rms_eps);
		printf("rope_base   %g%s\n", (double)m.rope_base,
		       m.rope_freqs ? "  (with a rope_freqs table)" : "");
		printf("tok_embd    %s\n", ggml_type_name(m.tok_embd->type));
		printf("attn_q[0]   %s\n", ggml_type_name(m.layers[0].wq->type));
		printf("output      %s%s\n", ggml_type_name(m.output->type),
		       m.output == m.tok_embd ? "  (tied to the embedding)" : "");
		printf("load        %.0f ms\n", t_load);
		llama_free(&m);
		return 0;
	}

	if (promptfile) {
		FILE *fp = fopen(promptfile, "rb");
		long n;

		if (!fp) {
			perror(promptfile);
			return 1;
		}
		fseek(fp, 0, SEEK_END);
		n = ftell(fp);
		fseek(fp, 0, SEEK_SET);
		text = malloc((size_t)n + 1);
		if (fread(text, 1, (size_t)n, fp) != (size_t)n) {
			perror(promptfile);
			return 1;
		}
		text[n] = 0;
		fclose(fp);
		prompt = text;
	}
	/* whether -p was actually given decides if turn 0 asks for a line */
	int prompt_given = prompt != NULL;

	if (!prompt)
		prompt = "The capital of France is";

	/*
	 * INTERACTIVE IMPLIES THE CHAT TEMPLATE. A conversation fed as raw
	 * completion text has no turn structure for the model to close, which
	 * is exactly how rounds 372-377 ended up with a model that opens a
	 * header and never shuts it.
	 */
	if (interactive)
		chat = 1;

	if (chat && !interactive) {
		size_t n = strlen(prompt) + strlen(sys) + 256;
		char *c = malloc(n);

		size_t k = chat_turn(c, n, fmt, "system", sys);

		k += chat_turn(c + k, n - k, fmt, "user", prompt);
		chat_open(c + k, n - k, fmt, "assistant");
		prompt = c;
	}

	/*
	 * THE STATE IS BUILT ONCE AND EVERY TURN SHARES IT. That is the whole
	 * point of -i: staging the NPU tensors takes about twenty seconds, so a
	 * conversation that reloaded per turn would be unusable. The kv cache
	 * carries the history, which is also why the second turn feeds its
	 * tokens at st->pos rather than at zero.
	 */
	st = llama_state_new(&m, n_ctx);
	if (!st) {
		fprintf(stderr, "charsiu_run: no room for a %d token context\n",
			n_ctx ? n_ctx : (int)m.n_ctx_train);
		return 1;
	}

	max_ids = 8192;
	ids = malloc((size_t)max_ids * sizeof(*ids));
	if (!ids)
		return 1;

	char *turnbuf = NULL;
	size_t turnbuf_n = 0;
	/*
	 * TURNS IN THIS CONVERSATION, which is not the loop counter: an empty
	 * line, /new and a context that filled up all go round the loop
	 * without adding a turn, and the template decides between opening with
	 * the system message and closing the last reply on this.
	 */
	int conv = 0, rebuild = 0, n_gen_turn = n_gen;
	/*
	 * THE PIPE READS 4096 A LINE, AS IT ALWAYS HAS: a longer line arrives
	 * as several turns there, and the board harness's text depends on
	 * nothing else changing. The editor takes a longer paste whole.
	 */
	enum { LINE_PLAIN = 4096 };
	static char line[32768];
	/*
	 * THE SLASH COMMANDS AND THE LINE EDITOR. The editor only when both
	 * ends are a terminal that takes escapes (lineedit.c); anything else
	 * reads with fgets exactly as before. The commands work either way.
	 */
	struct chat cc;
	int fancy = interactive && le_usable();
	/*
	 * A PIPE IS DEV'S CONVERSATION, BYTE FOR BYTE. Board harnesses feed
	 * -i through a pipe and diff its stdout, so with stdin not a terminal
	 * every turn runs exactly as before the editor came: 64 tokens unless
	 * -n says otherwise, the template and BOS keyed on the loop counter,
	 * /quit and /exit the only words it reads, and a full context ends
	 * the run. Slash commands, replies until done and starting over are
	 * for a person at a terminal.
	 */
	int piped = interactive && !isatty(0);

	memset(&cc, 0, sizeof(cc));
	if (interactive) {
		cc.st = st;
		cc.m = &m;
		cc.conv = &conv;
		cc.sys = &sys;
		cc.temp = &temp;
		cc.top_p = &top_p;
		cc.path = path;
		cc.argc = argc;
		cc.argv = argv;
		cc.vis = &vis;
		cc.have_vision = &have_vision;
		cc.img_embd = &img_embd;
		cc.img_tok = &img_tok;
		cc.img_pending = img_embd != NULL;
		chat_setup(&cc, mmproj_given);
	}

	if (interactive) {
		struct sigaction sa;

		memset(&sa, 0, sizeof(sa));
		sa.sa_handler = on_sigint;
		sigemptyset(&sa.sa_mask);
		sigaction(SIGINT, &sa, NULL);   /* no SA_RESTART: ^C ends fgets */
		/* stdout, the stream the prompt is on: stderr goes through
		 * the runner's progress filter and landed after the "> " */
		if (isatty(0))
			fputs(fancy ?
			      "Type a message, or / for the commands. Ctrl-C "
			      "stops a reply, Ctrl-D leaves.\n" :
			      "Type a message; /help lists the commands. Ctrl-C "
			      "stops a reply, Ctrl-D leaves.\n", stdout);
	}

	for (turn = 0; ; turn++) {
	const char *feed = prompt;

	if (interactive) {
		if (rebuild) {
			rebuild = 0;
		} else if (turn > 0 || !prompt_given) {
			stop_reply = 0;
			if (fancy) {
				fputs("\n", stdout);
				/* Ctrl-C or Ctrl-D on an empty line: leave */
				if (le_readline("> ", line, sizeof(line),
						chat_complete, &cc) < 0)
					break;
				le_history_add(line);
			} else {
				fputs("\n> ", stdout);
				fflush(stdout);
				if (!fgets(line, LINE_PLAIN, stdin)) {
					fputs("\n", stdout);
					break;
				}
				line[strcspn(line, "\n")] = 0;
			}
			if (!*line)
				continue;
			if (piped) {
				if (!strcmp(line, "/quit") ||
				    !strcmp(line, "/exit"))
					break;
			} else if (line[0] == '/') {
				int r = chat_command(&cc, line, sizeof(line));

				fflush(stdout);
				if (r == CHAT_QUIT)
					break;
				if (r == CHAT_DONE)
					continue;
			}
		} else {
			snprintf(line, LINE_PLAIN, "%s", prompt);
		}

		/*
		 * Turn 0 opens with the system message; later turns must
		 * first CLOSE the assistant turn the model just finished. The
		 * generation loop breaks ON the end-of-turn token without
		 * feeding it, so <|eot_id|> is not in the cache yet and the
		 * next turn has to supply it.
		 */
		size_t need = strlen(line) + strlen(sys) + 512 +
			      (cc.replay ? chat_history_need(&cc) : 0);
		if (need > turnbuf_n) {
			free(turnbuf);
			turnbuf = malloc(need);
			if (!turnbuf)
				break;
			turnbuf_n = need;
		}
		size_t k = 0;

		/* turn two onwards has to close the reply the model just gave:
		 * generation stops AT the end marker without emitting it. */
		if ((piped ? turn : conv) > 0) {
			k = chat_close(turnbuf, turnbuf_n, fmt);
		} else {
			k = chat_turn(turnbuf, turnbuf_n, fmt, "system", sys);
			/* /load: the saved turns go in ahead of this one */
			if (cc.replay)
				k += chat_history_render(&cc, turnbuf + k,
							 turnbuf_n - k, fmt);
		}
		/*
		 * A PICTURE FROM /image GOES IN THE USER'S OWN TURN, where the
		 * templates that take one put it. --image on the first turn
		 * keeps its rule below: the marker if the prompt has one, the
		 * front of the prompt if not.
		 */
		if (!piped && cc.img_pending && (conv > 0 || cc.img_slash)) {
			size_t un = strlen(line) + 16;
			char *u = malloc(un);

			if (!u)
				break;
			snprintf(u, un, "<image>\n%s", line);
			k += chat_turn(turnbuf + k, turnbuf_n - k, fmt, "user", u);
			free(u);
		} else {
			k += chat_turn(turnbuf + k, turnbuf_n - k, fmt, "user",
				       line);
		}
		chat_open(turnbuf + k, turnbuf_n - k, fmt, "assistant");
		feed = turnbuf;
		/* where this turn starts, for /retry once it runs */
		cc.next_pos0 = st->pos;
		cc.next_conv0 = conv;
	}

	/* add_bos only once: a second one mid-conversation is a new document */
	/*
	 * WHERE THE PICTURE GOES IS PART OF THE PROMPT. Every family spells
	 * its placeholder differently and puts it somewhere different in its
	 * template, so this does not guess: `<image>` in the prompt text is
	 * split on, the two halves are tokenized separately, and the tower's
	 * embeddings go in the gap. A prompt without the marker puts the
	 * picture first, after the BOS, which is where every template this has
	 * seen puts it -- and it says so rather than doing it quietly.
	 */
	n_img_at = -1;
	if (img_embd && (interactive && !piped ? cc.img_pending : turn == 0)) {
		/* a BOS only at the start of a conversation */
		int bos = interactive && !piped && conv > 0 ? 0 : add_bos;

		const char *mk = strstr(feed, "<image>");

		if (mk) {
			char *head = malloc((size_t)(mk - feed) + 1);

			if (!head)
				return 1;
			memcpy(head, feed, (size_t)(mk - feed));
			head[mk - feed] = 0;
			n_img_at = tokenizer_encode(m.tk, head, bos, ids,
						    max_ids);
			free(head);
			if (n_img_at < 0)
				n_img_at = -1;
			else
				n_ids = n_img_at +
					tokenizer_encode(m.tk, mk + 7, 0,
							 ids + n_img_at,
							 max_ids - n_img_at);
		}
		if (n_img_at < 0) {
			n_ids = tokenizer_encode(m.tk, feed, bos, ids,
						 max_ids);
			n_img_at = bos && n_ids > 0 ? 1 : 0;
			if (charsiu_diag())
				fprintf(stderr, "charsiu: no <image> in the "
					"prompt, so the picture goes first\n");
		}
	} else {
		n_ids = tokenizer_encode(m.tk, feed,
					 (interactive && !piped ? conv : turn) == 0
					 ? add_bos : 0, ids, max_ids);
	}
	/* a loaded conversation too long to tokenize: drop it, keep going */
	if (n_ids < 0 && interactive && cc.replay) {
		printf("[the loaded conversation is too long; this message "
		       "starts a new one]\n");
		chat_log_clear(&cc);
		rebuild = 1;
		turn--;
		continue;
	}
	if (n_ids < 0) {
		fprintf(stderr, "charsiu_run: the prompt did not tokenize\n");
		return 1;
	}

	if (show_tokens) {
		printf("%d tokens\n", n_ids);
		for (i = 0; i < n_ids; i++) {
			int len;
			const char *s = tokenizer_decode(m.tk, ids[i], &len);

			printf("%5d  %6d  '", i, ids[i]);
			fwrite(s, 1, (size_t)len, stdout);
			printf("'\n");
		}
		llama_free(&m);
		return 0;
	}

	if (!n_ids) {
		fprintf(stderr, "charsiu_run: the prompt is empty\n");
		return 1;
	}

	/*
	 * WHAT IS LEFT, not what the context is: turn five starts at st->pos.
	 *
	 * A CONVERSATION REPLIES UNTIL IT IS DONE. With the one-shot default
	 * of 64 every answer stopped mid-word, so without -n a turn may use
	 * whatever context is left, and it needs room for at least a short
	 * reply to be worth starting.
	 *
	 * AND A FULL CONTEXT STARTS OVER RATHER THAN ENDING THE PROGRAM. It
	 * used to print "/quit and start again" and quit, which threw away the
	 * staged tensors as well as the history. The history has to go -- there
	 * is no room for it -- but the model stays.
	 */
	{
		int used = st->pos + n_ids +
			   (int)(n_img_at >= 0 ? img_tok : 0);
		int want = interactive && !piped && !n_gen_set ? 16 : n_gen;

		n_gen_turn = interactive && !piped && !n_gen_set
			   ? st->n_ctx - used - 1 : n_gen;
		if (used + want >= st->n_ctx) {
			if (piped) {
				printf("\n[the %d token context is full -- /quit and start again]\n",
				       st->n_ctx);
				break;
			}
			if (interactive && conv > 0) {
				printf("[the %d token context is full; starting "
				       "a new conversation, the model stays "
				       "loaded]\n", st->n_ctx);
				llama_cache_truncate(st, 0);
				conv = 0;
				chat_log_clear(&cc);
				rebuild = 1;
				turn--;
				continue;
			}
			if (interactive && cc.replay) {
				printf("[the loaded conversation does not fit "
				       "in the %d token context; this message "
				       "starts a new one]\n", st->n_ctx);
				chat_log_clear(&cc);
				rebuild = 1;
				turn--;
				continue;
			}
			if (interactive) {
				printf("[that is longer than the %d token "
				       "context; charsiu -c N or [run] context "
				       "in config.ini makes room]\n", st->n_ctx);
				continue;
			}
			fprintf(stderr, "charsiu_run: the prompt is longer than the context\n");
			return 1;
		}
	}

	/*
	 * THE TURN RUNS FROM HERE, so this is where it enters the record:
	 * the user's words as typed (no template, no picture marker), where it
	 * started for /retry, and whether a picture went with it.
	 */
	if (interactive) {
		cc.pos0 = cc.next_pos0;
		cc.conv0 = cc.next_conv0;
		cc.last_img = n_img_at >= 0;
		cc.last_img_slash = cc.img_slash;
		cc.img_pending = 0;
		cc.img_slash = 0;
		cc.replay = 0;
		cc.last_ok = 0;
		chat_log_push(&cc, "user", line);
		free(cc.last_user);
		cc.last_user = strdup(line);
		cc.nreply = 0;
		if (cc.reply)
			cc.reply[0] = 0;
	}

	/*
	 * Echo the prompt in one-shot mode so a log reads as one piece of text.
	 * In a conversation the user just typed it, and echoing it back with the
	 * template markers around it would be noise.
	 */
	if (!quiet && !interactive) {
		for (i = 0; i < n_ids; i++) {
			int len;
			const char *s = tokenizer_decode(m.tk, ids[i], &len);

			fwrite(s, 1, (size_t)len, stdout);
		}
		fflush(stdout);
	}

	t0 = now_ms();
	/* the staging the prompt itself pays; the RK3588 backend stages at load */
	stage0 = llama_stage_ms();
	const float *logits = NULL;

	/*
	 * THE PROMPT IN ONE GO WHERE THE MODEL ALLOWS IT, and a token at a
	 * time where it does not. llama_prefill_batch refuses any architecture
	 * it does not implement rather than computing something else, so the
	 * fallback below is not an error path, it is the other half of the
	 * same decision.
	 *
	 * CHARSIU_NO_BATCH_PREFILL forces the token loop, which is the control
	 * every round of this needs: the generated text has to be identical.
	 */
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
		int cdef = llama_prefill_chunk_default(st, &m, &even);
		int chunk = ec ? atoi(ec) : cdef;
		int cap = llama_prefill_chunk_max(st, &m);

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
		int done = 0;
		int npad = 0;           /* pad rows the batched chunks carried */
		/* which widths ran, for the line at the bottom of this block */
		struct prefill_widths pw = { { 0 }, { 0 }, 0, 0 };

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
		/*
		 * A PROMPT WITH A PICTURE IN IT TAKES THE TOKEN LOOP. The
		 * batched path builds its rows from the embedding table by
		 * token id, and half of these rows did not come from there.
		 * Sending them through it would batch the text and drop the
		 * picture, which is a fluent answer about nothing.
		 */
		if (n_img_at >= 0) {
			unsigned u;

			for (i = 0; i < n_img_at; i++)
				logits = llama_forward(st, ids[i], st->pos);
			for (u = 0; u < img_tok; u++)
				logits = llama_forward_embd(st,
					img_embd + (size_t)u * m.n_embd,
					st->pos);
			done = n_img_at;
		} else if (!getenv("CHARSIU_NO_BATCH_PREFILL") && n_ids >= 2) {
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
			 * costs 107 ms of upkeep it never earns back. */
			llama_prefill_hint(st, n_ids);
			{
				int ran = 0;
				int c = prefill_chunk(st, &m, ids, n_ids, chunk,
						      even, &ran, &npad);

				if (c > 0) {
					done = c;
					prefill_note_width(&pw, ran);
					while (done < n_ids) {
						c = prefill_chunk(st, &m,
							ids + done,
							n_ids - done, chunk,
							even, &ran, &npad);
						if (c <= 0)
							break;
						done += c;
						prefill_note_width(&pw, ran);
					}
					logits = st->logits;
				}
			}
		}
		/* the hint was about this prompt and it is over */
		llama_prefill_hint(st, 0);
		/* whatever is left, and everything if nothing was batched */
		for (i = done; i < n_ids; i++)
			logits = llama_forward(st, ids[i], st->pos);

		/*
		 * AND SAY WHICH PATH IT TOOK. A run could not tell you this,
		 * so a batched run and a control run at the same rate could
		 * mean the flag did nothing OR the architecture was never
		 * batchable, and a board round went on Phi-3.5 producing three
		 * numbers that agreed and said nothing. One line, always, and
		 * the reason when there is one.
		 */
		if (!quiet && charsiu_diag()) {
			const char *why = llama_batch_why_not(&m);
			/*
			 * AND SAY SO ON THE BATCHED LINE, not only in the
			 * one time warning far above it. This line is what
			 * gets pasted out of a round, and "prompt batched" on
			 * a model this tree refuses reads as good news.
			 */
			const char *forced = (why && getenv("CHARSIU_BATCH_FORCE"))
					   ? " -- FORCED, this model is REFUSED"
					   : "";

			/*
			 * THE CHUNKS ARE NO LONGER UNIFORM, so "chunks of
			 * %d" is the CAP and the widths that ran follow it.
			 * The line still opens "charsiu: prompt batched" and
			 * still carries the token count, because that prefix
			 * and that number are what board_chunk_sweep.sh,
			 * board_text_all.sh and board_vendor.sh read.
			 */
			if (n_img_at >= 0) {
				fprintf(stderr, "charsiu: prompt a token at a "
					"time, with %u picture embeddings after "
					"token %d\n", img_tok, n_img_at);
			} else if (done >= n_ids) {
				fprintf(stderr, "charsiu: prompt batched, %d "
					"tokens in chunks of %d",
					n_ids, chunk);
				prefill_say_widths(&pw);
				if (npad)
					fprintf(stderr, " (%d pad row%s)", npad,
						npad == 1 ? "" : "s");
				fprintf(stderr, "%s\n", forced);
			} else if (done > 0) {
				fprintf(stderr, "charsiu: prompt batched for "
					"%d of %d tokens, the rest a token at "
					"a time", done, n_ids);
				prefill_say_widths(&pw);
				if (npad)
					fprintf(stderr, " (%d pad row%s)", npad,
						npad == 1 ? "" : "s");
				fprintf(stderr, "%s\n", forced);
			} else if (charsiu_env_flag("CHARSIU_NO_BATCH_PREFILL", 0)) {
				fprintf(stderr, "charsiu: prompt a token at a "
					"time (CHARSIU_NO_BATCH_PREFILL)\n");
			} else if (n_ids < 2) {
				fprintf(stderr, "charsiu: prompt a token at a "
					"time (it is one token)\n");
			} else {
				fprintf(stderr, "charsiu: prompt a token at a "
					"time -- this model is not batched: "
					"%s\n", why ? why : "the batch was "
					"refused at run time");
			}
		}
	}
	t_prompt = now_ms() - t0;

	/*
	 * AFTER THE PROMPT, because the NPU tensors are staged lazily on the
	 * first forward pass that touches each one. Probing before it would
	 * find nothing routed and say so.
	 */
	if (batch_probe) {
		llama_batch_probe(st, &m, batch_probe);
		vision_done(&vis, have_vision, img_embd);
		llama_state_free(st);
		llama_free(&m);
		return 0;
	}

	/*
	 * THE STAGE TIMERS START HERE, NOT AT THE FIRST TOKEN. Round 327
	 * read its own stage table as a decode split and it was 86% the
	 * PROMPT: six tokens that fault 1.3 GB of weights in off the card
	 * and build the NPU tensors take 31 seconds, and dividing by 38
	 * spreads that over every stage. The host check I built it against
	 * had the same defect and I quoted it anyway.
	 */
	llama_stages_reset();

	/*
	 * CHARSIU_LOGIT_DUMP writes the WHOLE logit vector, because the top few
	 * are not a metric: in this model ranks two to five sit within one
	 * point of each other, so their ORDER moves under any perturbation and
	 * says nothing about how large the perturbation is. A quantisation is
	 * compared against the f32 run over the whole vector or not at all.
	 */
	{
		const char *dp = getenv("CHARSIU_LOGIT_DUMP");

		if (dp) {
			FILE *f = fopen(dp, "wb");

			if (f) {
				fwrite(logits, sizeof(float), m.n_vocab, f);
				fclose(f);
				fprintf(stderr, "logits: wrote %u floats to %s\n",
					m.n_vocab, dp);
			}
		}
	}
	if (show_logits) {
		int n = show_logits;

		if (n > (int)m.n_vocab)
			n = (int)m.n_vocab;
		printf("\n--- top %d after %d prompt tokens ---\n", n, n_ids);
		{
			int *idx = malloc((size_t)m.n_vocab * sizeof(int));
			float *lc = malloc((size_t)m.n_vocab * sizeof(float));

			memcpy(lc, logits, (size_t)m.n_vocab * sizeof(float));
			for (uint32_t j = 0; j < m.n_vocab; j++)
				idx[j] = (int)j;
			for (int r = 0; r < n; r++) {
				int b = r;

				for (uint32_t j = (uint32_t)r + 1; j < m.n_vocab; j++)
					if (lc[idx[j]] > lc[idx[b]])
						b = (int)j;
				{ int t = idx[r]; idx[r] = idx[b]; idx[b] = t; }
				{
					int len;
					const char *s = tokenizer_decode(m.tk, idx[r], &len);

					printf("%2d  %6d  %12.6f  '", r, idx[r],
					       (double)lc[idx[r]]);
					fwrite(s, 1, (size_t)len, stdout);
					printf("'\n");
				}
			}
			free(idx);
			free(lc);
		}
		llama_state_free(st);
		llama_free(&m);
		return 0;
	}

	/*
	 * SAY WHY IT IS OFF, EVERY WAY IT CAN BE. A run asked to speculate
	 * that ran plain looks like speculation gaining nothing, and that is
	 * a different fact.
	 */
	spec_on = 0;
	/*
	 * A SAMPLED RUN SPECULATES ONLY WHEN ASKED (CHARSIU_SPEC_SAMPLE), and
	 * then by the lossless rule, so "greedy only" below is the answer
	 * only when it was not asked.
	 */
	int samp = temp > 0.0f ? spec_sample_mode() : 0;
	/*
	 * AUTO SAYS LESS THAN FORCED. Nobody asked auto to speculate, so a
	 * sampled run stays quiet -- sampling is plain, as it always was --
	 * and a refused model is said once, because "speculation gained
	 * nothing" and "speculation never ran" still read the same in a log.
	 */
	/*
	 * AND ONCE A PROCESS, UNDER charsiu_diag(). This runs every turn, so a
	 * conversation with a model the batched forward refuses printed the
	 * same refusal under every question; auto not speculating is not
	 * something the person asking has to act on.
	 */
	if (spec_k == SPEC_AUTO) {
		const char *why = llama_batch_why_not(&m);
		static int said;
		int say = !quiet && charsiu_diag() && !said;

		if (temp > 0.0f && !samp)
			;
		else if (llama_npu_is_rk3588(st) && !r88_spec_ok()) {
			if (say && ++said)
				fprintf(stderr, "charsiu: speculation (auto) "
					"off on the rk3588 NPU backend "
					"(CHARSIU_NPU3588_SPEC=0)\n");
		} else if (why) {
			if (say && ++said)
				fprintf(stderr, "charsiu: speculation (auto) "
					"off, the batched forward refuses "
					"this model (%s)\n", why);
		} else if (llama_spec_init(&spec, &m, spec_k, st->n_ctx))
			fprintf(stderr, "charsiu: speculation off, no "
				"memory\n");
		else {
			for (i = 0; i < n_ids; i++)
				llama_spec_push(&spec, ids[i]);
			spec_on = 1;
		}
	} else if (spec_k > 0) {
		const char *why = llama_batch_why_not(&m);

		if (temp > 0.0f && !samp)
			fprintf(stderr, "charsiu: --spec under --temp needs "
				"CHARSIU_SPEC_SAMPLE=1; not speculating\n");
		else if (llama_npu_is_rk3588(st) && !r88_spec_ok())
			fprintf(stderr, "charsiu: --spec off on the "
				"rk3588 NPU backend "
				"(CHARSIU_NPU3588_SPEC=0 turned it off)\n");
		else if (why)
			fprintf(stderr, "charsiu: --spec off, the batched "
				"forward refuses this model (%s)\n", why);
		else if (llama_spec_init(&spec, &m, spec_k, st->n_ctx))
			fprintf(stderr, "charsiu: --spec off, no memory\n");
		else {
			for (i = 0; i < n_ids; i++)
				llama_spec_push(&spec, ids[i]);
			spec_on = 1;
		}
	}
	/* the plain loop's own seed: one stream, drawn in token order */
	if (spec_on && samp)
		llama_spec_sampling(&spec, samp, temp, top_p, &seed);
	temp_start = board_temp_c();
	double cpu0 = cpu_ms();
	t0 = now_ms();
	int produced = 0;
	/*
	 * A ROLE MARKER IS THREE TOKENS AND ONLY TWO OF THEM ARE CONTROL.
	 *
	 * Llama 3 writes a turn header as <|start_header_id|>assistant
	 * <|end_header_id|>, and the middle one is an ORDINARY TEXT token.
	 * Round 374 hid the two markers by type and left the word, so from
	 * round 374 to 377 the long generation arms printed a bare "assistant"
	 * glued to the previous sentence -- which reads as if the model had
	 * said it, and is worse than showing the tags was.
	 *
	 * The whole header is suppressed now, markers and content.
	 *
	 * AND IT BUFFERS RATHER THAN DROPS, because the first two attempts at
	 * this both lost text. Pushed past its own end with --ignore-eos on a
	 * prompt that was never in chat format, this model opens a header and
	 * NEVER CLOSES IT: the stream reads
	 * <|eot_id|><|start_header_id|>assistant | and then plain text, with
	 * <|end_header_id|> appearing ZERO times in 384 tokens.
	 *
	 * Suppressing until the close latched and ate everything after. Giving
	 * up after a budget ate the budget. So the tokens after the marker are
	 * HELD: if the close arrives they are dropped, and if it does not they
	 * are printed. A state machine reading model output must assume the
	 * closing token may never come, and must not lose anything when it
	 * does not.
	 */
	int32_t hdr0 = tokenizer_find(m.tk, "<|start_header_id|>");
	int32_t hdr1 = tokenizer_find(m.tk, "<|end_header_id|>");
	int in_header = 0, eog_at = -1, nheld = 0, heldn = 0;
	const int HDR_MAX = 8;
	/*
	 * THE BYTES, NOT THE POINTER. tokenizer_decode hands back a pointer
	 * into a single reused per-thread buffer for anything that is not a
	 * control token, so holding the pointer and printing it later prints
	 * whatever the LATEST call left there. The second attempt at this did
	 * exactly that and emitted "el\0\0\0ribeel\0\0el" where the text
	 * should have been.
	 */
	char held[1024];

	/*
	 * The speculative pass commits several tokens at once; they wait here
	 * and are printed one an iteration, so every line of the printing
	 * state machine below sees exactly what it saw before.
	 */
	int32_t pend[16];
	int npend = 0, ipend = 0;
	int gen_pos0 = st->pos;
	int32_t last_tok = -1;

	for (i = 0; i < n_gen_turn; i++) {
		if (stop_reply)
			break;
		int32_t tok = ipend < npend ? pend[ipend++]
			    : temp > 0.0f
			    ? llama_sample(logits, m.n_vocab, temp, top_p, &seed)
			    : llama_argmax(logits, m.n_vocab);
		int len;
		const char *s;

		if (tokenizer_is_eog(m.tk, tok)) {
			if (!ignore_eos)
				break;
			/*
			 * WHERE THE MODEL WANTED TO STOP. Past this point
			 * the text is a continuation of a finished turn, and
			 * greedy decoding on an unchanged context regenerates
			 * near-identical paragraphs -- which is what every 384
			 * token arm since round 372 has shown and what
			 * --ignore-eos means. Reporting it stops the log from
			 * reading as though the model had lost the thread.
			 */
			if (eog_at < 0)
				eog_at = i;
		}
		s = tokenizer_decode(m.tk, tok, &len);
		if (tok == hdr0 && !show_special) {
			in_header = 1;
			nheld = heldn = 0;
			produced++;
			goto next;
		}
		if (in_header) {
			if (tok == hdr1) {          /* a whole header: drop it */
				in_header = 0;
				nheld = heldn = 0;
				produced++;
				goto next;
			}
			if (nheld < HDR_MAX &&
			    heldn + len <= (int)sizeof(held)) {
				memcpy(held + heldn, s, (size_t)len);
				heldn += len;
				nheld++;
				produced++;
				goto next;
			}
			/* it never closed -- print what was held and carry on */
			in_header = 0;
			fwrite(held, 1, (size_t)heldn, stdout);
			if (interactive)
				chat_reply_add(&cc, held, heldn);
			nheld = heldn = 0;
		}
		/*
		 * A CONTROL TOKEN IS NOT TEXT. decode hands back its literal
		 * spelling, and this loop used to write whatever came back, so
		 * a sampled <|eot_id|> or <|start_header_id|> was printed as
		 * those characters. It STILL COUNTS and it still goes back into
		 * the model: it cost a forward pass and it is real context.
		 * Only the printing is suppressed. --show-special prints it
		 * anyway, which is how this was diagnosed.
		 */
		if (show_special || !tokenizer_is_control(m.tk, tok)) {
			fwrite(s, 1, (size_t)len, stdout);
			fflush(stdout);
			/* the reply as text, for /save and /retry */
			if (interactive)
				chat_reply_add(&cc, s, len);
		}
		produced++;
		/* counted in PRODUCED tokens, not iterations: a control
		 * token that is not printed still costs a forward pass. */
		if (!t_half && produced * 2 >= n_gen_turn) {
			t_half = now_ms();
			/*
			 * AND THE STAGE TABLE FOR THIS HALF, while it still
			 * describes only this half.
			 *
			 * Round 390 measured 17.31 tok/s over the first 32
			 * tokens and 14.85 over the next 32, on a board that
			 * COOLED from 53 C to 50 and whose governor was
			 * already at 2208 MHz. So it is neither heat nor a
			 * clock -- something in the token grows with the
			 * context. Attention does, and the averaged table
			 * accounts for about two of the nine and a half
			 * milliseconds. One table per half says which stage
			 * has the other seven, and a table averaged over the
			 * whole run can never say it.
			 */
			/*
			 * ON THE SAME STREAM AS THE TABLE, which is stdout.
			 * A label on stderr sorts ahead of every table in a
			 * pipe, because stdout is block buffered there and
			 * stderr is not -- both labels came out before both
			 * tables, which is worse than no label at all.
			 *
			 * THE TABLES ARE ON STDERR NOW and the labels follow
			 * them, for that same reason: one stream, one
			 * buffering. The `[load ...]` summary stays on stdout
			 * -- board_vendor.sh redirects stderr to a file and
			 * greps stdout for `^[load`, and it is one character
			 * to filter, which the stage tables were not.
			 */
			if (!quiet && getenv("CHARSIU_STAGES")) {
				fprintf(stderr, "\n--- the first %d tokens"
					" ---\n", produced);
				llama_stages_report();
				llama_stages_reset();
				fprintf(stderr, "--- and the last %d, whose"
					" table is at the end ---\n",
					n_gen_turn - produced);
			}
		}
next:
		last_tok = tok;

		if (st->pos >= st->n_ctx)
			break;
		if (spec_on) {
			if (ipend < npend)
				continue;      /* committed tokens still to print */
			npend = llama_spec_step(&spec, st, &m, tok, pend, 16);
			ipend = 0;
			if (npend <= 0)
				break;
			continue;
		}
		logits = llama_forward(st, tok, st->pos);
		if (!logits)
			break;
	}
	/*
	 * THE CACHE ENDS WHERE THE PLAIN LOOP'S WOULD. That loop forwards
	 * every token it produces, so it stops at gen_pos0 + produced. A
	 * speculative run can stop past it -- drafts accepted but not yet
	 * printed when -n ran out or the model ended its turn -- or one short,
	 * the last correction being the next pass's row 0 and not in the
	 * cache. A single shot run never reads the cache again, but the next
	 * turn of a conversation does: on the CM5, Qwen3-0.6B's second turn
	 * started two unprinted tokens late and its text left the plain
	 * loop's.
	 */
	if (spec_on) {
		int want = gen_pos0 + produced;

		if (st->pos > want)
			llama_cache_truncate(st, want);
		else if (st->pos + 1 == want && last_tok >= 0 &&
			 st->pos < st->n_ctx)
			llama_forward(st, last_tok, st->pos);
	}

	{
		double t_gen = now_ms() - t0;
		double t_cpu = cpu_ms() - cpu0;
		double temp_end = board_temp_c();
		long hwm = 0;
		/* NOT `st`: that is the llama state, and shadowing it here
		 * made the interactive report read st->pos off a FILE. */
		FILE *pf = fopen("/proc/self/status", "r");

		if (pf) {
			char line[256];

			while (fgets(line, sizeof(line), pf))
				if (!strncmp(line, "VmHWM:", 6)) {
					hwm = strtol(line + 6, NULL, 10);
					break;
				}
			fclose(pf);
		}

		if (interactive) {
			if (stop_reply)
				printf("\n[stopped]");
			else if (!piped && !n_gen_set &&
				 produced >= n_gen_turn)
				printf("\n[the context is full; the next message "
				       "starts a new conversation]");
			printf("\n[%d tok, %.1f tok/s, %d/%d context]\n",
			       produced, produced * 1000.0 / (t_gen ? t_gen : 1),
			       st->pos, st->n_ctx);
			/* /stats, and the reply into the record */
			cc.s_ok = 1;
			cc.s_gen_tok = produced;
			cc.s_gen_ms = t_gen;
			cc.s_prompt_tok = n_ids +
				(int)(n_img_at >= 0 ? img_tok : 0);
			cc.s_prompt_ms = t_prompt;
			cc.s_stopped = stop_reply != 0;
			chat_log_push(&cc, "assistant",
				      cc.reply ? cc.reply : "");
			cc.last_ok = 1;
			stop_reply = 0;
		}
		else {
		/*
		 * STAGING IS NOT PREFILL, AND IT LANDS INSIDE IT. The NPU
		 * copies are built lazily, on the first forward pass that
		 * touches each tensor, so all of it is charged to the prompt: a
		 * gemma3 round read "prompt 6 tok in 6516 ms, 0.92 tok/s" for
		 * six tokens that took 678 ms. Prefill is the number this
		 * project has left to move and it cannot be read off a line
		 * that has twenty seconds of quantising in it.
		 */
		/*
		 * ONLY THE STAGING INSIDE THE PROMPT comes off it. The RK3588
		 * backend stages at load, before t0, and subtracting that from
		 * a prompt that never paid it under-reports the prompt. The
		 * column still prints the whole of it.
		 */
		double t_stage = llama_stage_ms();
		double t_in = t_stage - stage0;
		double t_pre = t_prompt > t_in ? t_prompt - t_in : t_prompt;

		printf("\n\n[load %.0f ms | ", t_load);
		if (t_stage > 1.0)
			printf("staging %.0f ms | ", t_stage);
		/*
		 * THE PICTURE'S EMBEDDINGS ARE PROMPT TOKENS. They are 64 of
		 * the 78 forward passes a SmolVLM caption makes, and counting
		 * only the 14 that came from the vocabulary reported 15.90
		 * tok/s for work that ran at 88. A denominator that leaves out
		 * five sixths of the work is not a slower number, it is a
		 * different quantity wearing the same unit.
		 */
		{
			int np = n_ids + (int)(n_img_at >= 0 ? img_tok : 0);

			printf("prompt %d tok in %.0f ms, %.2f tok/s"
			       " | gen %d tok in %.0f ms, %.2f tok/s"
			       " | peak %ld MB]\n",
			       np, t_pre, np * 1000.0 / (t_pre ? t_pre : 1),
			       produced, t_gen,
			       produced * 1000.0 / (t_gen ? t_gen : 1),
			       hwm / 1024);
			/* the CPU decode kept from everything else: threads that
			 * poll for the NPU or for work count, because they are busy */
			if (charsiu_diag() && produced && t_gen > 0)
				fprintf(stderr, "charsiu: CPU during decode: %.2f cores "
					"busy, %.1f ms of CPU a token\n", t_cpu / t_gen,
					t_cpu / produced);
		}
		}
		/*
		 * THE HALVES, NOT A ROLLING AVERAGE. Attention grows with the
		 * context too, so the second half is expected to be a little
		 * slower on its own; what a throttle looks like is a gap wider
		 * than that alongside a temperature that climbed.
		 */
		if (!interactive && produced >= 8 && t_half > 0.0 &&
		    charsiu_diag()) {
			int h = produced / 2;
			double first = t_half - t0;
			double second = t_gen - first;

			printf("[first %d tok %.2f tok/s, last %d tok %.2f"
			       " tok/s", h, h * 1000.0 / (first ? first : 1),
			       produced - h,
			       (produced - h) * 1000.0 / (second ? second : 1));
			if (temp_start > 0.0)
				printf(", board %.0f -> %.0f C",
				       temp_start, temp_end);
			{
				long mhz = charsiu_cpu_mhz();

				if (mhz)
					printf(", cpu %ld MHz under load", mhz);
			}
			printf("]\n");
		}
		if (spec_on) {
			/* the pass accounting is a board log's; a turn in a
			 * conversation ended on its tok/s line above */
			if (charsiu_diag() || piped)
				llama_spec_report(&spec, stdout);
			llama_spec_free(&spec);
			spec_on = 0;
		}
		if (!interactive && eog_at >= 0)
			printf("[the model reached its own end at token %d; "
			       "the other %d are --ignore-eos continuing a "
			       "finished turn]\n", eog_at + 1,
			       produced - eog_at - 1);
	}

	if (!interactive) {
		if (turn + 1 >= repeat)
			break;
		/*
		 * THE CACHE POSITION, AND NOTHING ELSE. Everything the next
		 * repeat reads at a position it is about to write is
		 * overwritten from zero, so the cache contents do not need
		 * clearing -- but pos does, or repeat two starts where repeat
		 * one stopped and prefills a different length.
		 *
		 * AND A MARKER ON STDOUT, because the caller has to be able
		 * to split N answers out of one stream. Without it a comparison
		 * would see one long string and call every repeat identical.
		 */
		llama_cache_truncate(st, 0);
		printf("\n--- charsiu repeat %d ---\n", turn + 2);
		fflush(stdout);
		continue;
	}
	conv++;
	}   /* the turn loop */
	free(turnbuf);

	/*
	 * A battery device spends most of its life here: the model is loaded,
	 * the NPU file descriptors are open, the worker pool exists, and nobody
	 * is talking. Whether the rails drop in this state is the whole question
	 * for an idle session, and it cannot be asked from outside a process
	 * that has already exited. Hold before freeing anything.
	 */
	if (hold_secs > 0) {
		printf("[holding %d s with the model resident]\n", hold_secs);
		fflush(stdout);
		sleep((unsigned int)hold_secs);
		printf("[hold done]\n");
		fflush(stdout);
	}

	vision_done(&vis, have_vision, img_embd);
	llama_state_free(st);
	llama_free(&m);
	free(text);
	return 0;
}
