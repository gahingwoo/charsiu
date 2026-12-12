/*
 * charsiu_ppl -- perplexity, so a quantiser change stops being a matter of
 * reading one paragraph and deciding it looks fine.
 *
 * THAT IS TRUE ONLY OF THE PLAIN DEFAULT, AND THIS PARAGRAPH USED TO SAY
 * OTHERWISE. It read "IT HAS TO RUN ON THE BOARD. The host has no NPU, so
 * npu_get returns NULL and every matvec falls back to the gguf weights --
 * which measures llama.cpp's q4_0 and not charsiu's int4 at all." The last
 * clause is wrong, and the disproof is one measurement: if the host were
 * scoring llama.cpp's q4_0, setting CHARSIU_NPU_W4_GROUP could not move the
 * number, and it moves it 18.6%.
 *
 * With CHARSIU_NPU_QUANT=1 the host builds charsiu's own quantised copy
 * through charsiu_pool_get with dev == NULL and matvec_again uses it, so the
 * weights in the loop ARE charsiu's int4. What the host does not reproduce is
 * the ACTIVATION: the board's int4 decode packs the real activation as fp16
 * (npudev.c, charsiu_pack_input_f16) and accumulates slices in float, while
 * npu_matvec here takes the int8 activation unless CHARSIU_NPU_A16=1. The
 * board is w4a16; this defaults to w4a8.
 *
 * SO THE HOST REPRODUCES THE BOARD, AND NOT MERELY TO A FEW PERCENT.
 * Measured on r413 with the model and the corpus checked by md5 to be the same
 * FILES on both sides (c82c0340d974 and 4237c8fc3163, long.txt, -n 300):
 *
 *     host  CPU, group 1024, w4a8   33.8071    <- the default arm
 *     BOARD real NPU, int4          32.8025
 *     host  CPU, group 1024, w4a16  32.8008    <- 0.005% from the board
 *
 * Set CHARSIU_NPU_W4_GROUP=1024 and CHARSIU_NPU_A16=1 and the desk answers the
 * board to five significant figures. Quality work does not need the card at
 * all; what it needs is both of those set, because the board is w4a16 and this
 * defaults to w4a8.
 *
 * THE FIRST VERSION OF THIS PARAGRAPH SAID "BRACKETS ... TO ABOUT 1 TO 4%",
 * comparing against a board figure of 33.4149 taken from a different round
 * under conditions nobody had matched. The bracket is real but it is an
 * artefact of the DEFAULT activation width, not the limit of what the desk can
 * do. A number belongs to its input file, and that is also true of the number
 * you are comparing against.
 *
 * AND THE GROUP IS THE WHOLE OF IT, NOT KMAX. The quantiser's group is
 * CHARSIU_NPU_W4_GROUP (npuquant.c); CHARSIU_NPU_KMAX is not read in that file
 * at all and moving it changes nothing here. They are set together on the
 * BOARD because tensor_grouped() requires kgroup == kmax there, and that is a
 * fact about the device path, not about this instrument.
 *
 * CHARSIU_NPU=1 on a machine with no /dev/accel reaches llama_auto_kmax,
 * fails to open, says so, and gives the board's group for free -- bit
 * identical to setting it by hand. It is a good diagnostic and a BAD recipe:
 * on a machine that does have the device it silently becomes a hardware run.
 *
 * The number is exp of the mean negative log likelihood of each token given
 * everything before it, over the token loop, one position at a time. No
 * batching: the batched path is a different arithmetic and this is meant to
 * price the WEIGHTS.
 *
 * The first token has no prediction to score and is skipped. A run reports
 * how many positions it actually scored, because a comparison between two
 * arms is only a comparison if both scored the same ones.
 *
 * --batch SCORES THE OTHER ARITHMETIC, WHICH IS THE ONE THAT SHIPS.
 *
 * The loop above is one position at a time on purpose: it prices the WEIGHTS.
 * But a prompt does not run that way -- llama_prefill_batch takes it in chunks
 * with m > 1, which is a different matmul on different hardware registers, and
 * the old PLAN.md's whole int4-against-int8 recommendation is about that path. Its
 * quality had never been measured.
 *
 * --batch runs the same corpus through llama_verify_batch, the all-rows form
 * of the batched prefill that speculative decoding already uses, in chunks of
 * llama_prefill_chunk_cap(). Row r of a chunk starting at a is the model's
 * logits at position a + r, so it predicts token a + r + 1 -- exactly the
 * positions the token loop scores, in exactly the same order. The two numbers
 * are therefore comparable, and any gap between them belongs to the batched
 * path and to nothing else.
 *
 * Boundaries checked rather than reasoned about, host, qwen3, chunk cap 160 --
 * n at cap-1, cap, cap+1, cap+2, two chunks, and a corpus that runs out mid
 * chunk. Both modes score the same count and the same ppl at every one:
 *
 *   n = 159  158 positions  45.0441      n = 162  161 positions  44.3203
 *   n = 160  159 positions  45.3804      n = 320  235 positions  45.0442
 *   n = 161  160 positions  44.9461      n = 321  235 positions  45.0442
 *
 * And the refusal fires: CHARSIU_KV_POSMAJOR=1 makes llama_batch_why_not
 * return "a position major KV cache", and --batch then exits 1 with that
 * phrase instead of falling back and printing the token loop's number under
 * this label. The same run without --batch is unaffected.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "charsiu_llm.h"


/*
 * THE BITS, NOT THE FOUR DECIMALS. "ppl 81.4696" in both modes says the two
 * paths agree to about 1e-6, and a speculative pass needs more than that: one
 * last bit of one logit can flip a near tie. So both modes also hash every
 * scored row's logits, in position order, and print the hash and the nll sum
 * in %a. The token loop and --batch at any chunk width either print the same
 * two values or they computed different bits somewhere.
 */
static uint64_t logits_fnv(uint64_t h, const float *lg, uint32_t n)
{
	const unsigned char *b = (const unsigned char *)lg;
	size_t i;

	for (i = 0; i < (size_t)n * sizeof(*lg); i++) {
		h ^= b[i];
		h *= 0x100000001b3ULL;
	}
	return h;
}
#define FNV_INIT 0xcbf29ce484222325ULL

int main(int argc, char **argv)
{
	/*
	 * BEFORE ANY POSITIONAL ARGUMENT IS READ. Several of these tools take
	 * argv[1] straight through atoi, so an unrecognised --version becomes a
	 * dimension of ZERO submitted to the hardware. It also has to exist at
	 * all: tests/board_clk.sh's charsiu_build prints "binary predates the
	 * stamp" for a tool that cannot answer, which is FALSE for these -- they
	 * carry the define and merely had no flag.
	 */
	if (argc > 1 && !strcmp(argv[1], "--version")) {
		printf("%s\n", CHARSIU_BUILD);
		return 0;
	}
	struct llama_model m;
	struct llama_state *st;
	struct tokenizer *tk;
	int32_t *ids = NULL;
	char *text = NULL;
	size_t tlen = 0, cap = 0;
	int n_ctx = 512, want = 0, n = 0, i, scored = 0, batch = 0, top1 = 0, verify = 0;
	int prefix = 0, windows = 0, n_all = 0, w;
	int32_t *all;
	double nll = 0.0;
	uint64_t fnv = FNV_INIT;
	const char *path = NULL, *tfile = NULL;
	FILE *f;

	for (i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "-c") && i + 1 < argc)
			n_ctx = atoi(argv[++i]);
		else if (!strcmp(argv[i], "-n") && i + 1 < argc)
			want = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--batch"))
			batch = 1;
		/* --batch with the arithmetic of a speculative pass, which
		 * keeps attention on the CPU (llama_state.in_verify) */
		else if (!strcmp(argv[i], "--verify"))
			batch = verify = 1;
		/* THE ARGMAX IS ALREADY BEING COMPUTED HERE. The log softmax
		 * needs the largest logit, so the position it came from is one
		 * extra assignment, and printing it turns this into a top-1
		 * oracle for any runtime that can only be asked for a token.
		 * The vendor's cannot be asked for logits at all
		 * (RKLLM_INFER_GET_LOGITS is refused by their export), so
		 * top-1 agreement against a common origin is the only shape of
		 * accuracy comparison their runtime admits. */
		else if (!strcmp(argv[i], "--top1"))
			top1 = 1;
		/* --prefix P: the first P tokens as ONE prompt (the runner's
		 * llama_prefill_batch, so the prompt path's arithmetic), then
		 * the token loop for the rest. Scores the P-1..n-2 predictions
		 * only: what a decode after a prompt computes, which is the
		 * question CHARSIU_NPU3588_DECODE_CPU changes the answer to. */
		else if (!strcmp(argv[i], "--prefix") && i + 1 < argc)
			prefix = atoi(argv[++i]);
		/* --windows W: the first W independent windows of -c tokens
		 * each, a fresh state per window, no BOS. With --prefix P
		 * the scored targets are positions P..c-1 of every window:
		 * -c 512 --prefix 257 --windows 32 is the 32 x 255 = 8160
		 * target WikiText-2 protocol open_rknpu2_lm_infer publishes
		 * (README_REBENCH_20261025: first 32 windows of 512, target
		 * positions 257-511, reset per window, no BOS/EOS). */
		else if (!strcmp(argv[i], "--windows") && i + 1 < argc)
			windows = atoi(argv[++i]);
		else if (!path)
			path = argv[i];
		else
			tfile = argv[i];
	}
	if (!path || !tfile) {
		fprintf(stderr, "usage: charsiu_ppl MODEL.gguf TEXT [-c ctx]"
			" [-n tokens] [--batch | --verify | --prefix P] [--top1]"
			" [--windows W]\n"
			"  --top1  print \"prefix_len argmax_id actual_id\" a line,"
			" so a runtime that\n"
			"          cannot be asked for logits can be scored against"
			" the same origin\n");
		return 2;
	}
	f = fopen(tfile, "rb");
	if (!f) { perror(tfile); return 1; }
	while (1) {
		if (tlen + 65536 + 1 > cap) {
			cap = cap ? cap * 2 : 262144;
			text = realloc(text, cap);
			if (!text) { fprintf(stderr, "oom\n"); return 1; }
		}
		size_t got = fread(text + tlen, 1, 65536, f);
		tlen += got;
		if (got < 65536) break;
	}
	fclose(f);
	text[tlen] = 0;

	if (llama_load(&m, path) < 0) { fprintf(stderr, "load failed\n"); return 1; }
	tk = tokenizer_from_gguf(&m.gguf);
	if (!tk) { fprintf(stderr, "no tokenizer\n"); return 1; }
	ids = malloc((tlen + 8) * sizeof(*ids));
	n = tokenizer_encode(tk, text, windows ? 0 : 1, ids, (int)(tlen + 8));
	if (n < 2) { fprintf(stderr, "text too short: %d tokens\n", n); return 1; }
	n_all = n;
	all = ids;
	if (windows && (verify || top1 || want)) {
		fprintf(stderr, "--windows: no -n/--verify/--top1\n");
		return 2;
	}
	if (windows && (long)windows * n_ctx > n_all) {
		fprintf(stderr, "--windows %d x %d needs %ld tokens, the text has"
			" %d\n", windows, n_ctx, (long)windows * n_ctx, n_all);
		return 1;
	}
	if (want && n > want) n = want;
	if (n > n_ctx) n = n_ctx;

	st = llama_state_new(&m, n_ctx);
	if (!st) { fprintf(stderr, "state failed\n"); return 1; }
	st->in_verify = verify;

	if (batch) {
		/*
		 * REFUSE LOUDLY. A model the batched path declines would
		 * otherwise fall back row by row and produce the token loop's
		 * number under the --batch label, which is the two arms being
		 * one arm.
		 */
		const char *why = llama_batch_why_not(&m);
		int cap = llama_prefill_chunk_cap(&m);
		/*
		 * THE SAME RULE charsiu_run USES, OR THIS MEASURES A WIDTH
		 * NOBODY SHIPS. The runner's default chunk is 80 and
		 * CHARSIU_PREFILL_CHUNK overrides it, capped by the surface
		 * ceiling. This took `cap` -- 160 on qwen3 -- for its first
		 * board round, so the first number ever produced for "the
		 * quality of the batched path" was the quality of a path the
		 * product does not take. Reading the cap is what a probe does
		 * when it forgets the product has a default of its own.
		 *
		 * Honouring the variable also gives the width its own axis, so
		 * a chunk sweep is one env apart from this arm rather than a
		 * rebuild.
		 */
		const char *ec = getenv("CHARSIU_PREFILL_CHUNK");
		int chunk = ec && *ec ? atoi(ec) : 80;
		float *lga;
		int a;

		if (why) {
			fprintf(stderr, "--batch: this model is refused by the "
				"batched path (%s), so there is nothing to "
				"measure. Run without --batch.\n", why);
			return 1;
		}
		if (cap < 2) cap = 2;
		if (chunk > cap) chunk = cap;
		if (chunk < 2) chunk = 2;
		lga = malloc((size_t)chunk * m.n_vocab * sizeof(*lga));
		if (!lga) { fprintf(stderr, "oom on %d x %u logits\n",
				    chunk, m.n_vocab); return 1; }
		/*
		 * --windows with --batch: every window is a fresh state run
		 * through the same all-rows pass, and only the rows whose
		 * target is at --prefix or later are scored and hashed, so
		 * the hash covers the rows the token loop's --prefix run
		 * hashes, in the same order.
		 */
		for (w = 0; w < (windows ? windows : 1); w++) {
		if (windows) {
			ids = all + (size_t)w * n_ctx;
			n = n_ctx;
			if (w) {
				llama_state_free(st);
				st = llama_state_new(&m, n_ctx);
				if (!st) { fprintf(stderr, "state failed\n"); return 1; }
			}
		}
		for (a = 0; a + 1 < n; a += chunk) {
			int w = n - a < chunk ? n - a : chunk;
			int r;


			/* a perplexity pass is a prompt, not a decode step:
			 * the same pool mask llama_prefill_batch_keep runs */
			llama_prefill_scope(w);
			r = llama_verify_batch(st, &m, ids + a, w, a, lga);
			llama_prefill_scope(0);
			if (r) {
				fprintf(stderr, "batched pass failed at %d\n", a);
				return 1;
			}
			for (r = 0; r < w && a + r + 1 < n; r++) {
				const float *lg = lga + (size_t)r * m.n_vocab;
				float mx = lg[0], sum = 0.0f;
				uint32_t j;

				if (windows && a + r + 1 < (prefix > 0 ? prefix : 1))
					continue;

				fnv = logits_fnv(fnv, lg, m.n_vocab);

				for (j = 1; j < m.n_vocab; j++)
					if (lg[j] > mx) mx = lg[j];
				for (j = 0; j < m.n_vocab; j++)
					sum += expf(lg[j] - mx);
				nll -= (double)(lg[ids[a + r + 1]] - mx)
				       - log((double)sum);
				scored++;
			}
			if (scored)
				fprintf(stderr, "\r  %d/%d  ppl %.4f", scored, n - 1,
					exp(nll / scored));
		}
		if (windows)
			fprintf(stderr, "\r  window %d/%d  %d targets  ppl %.4f\n",
				w + 1, windows, scored, exp(nll / scored));
		}
		ids = all;
		free(lga);
		fprintf(stderr, "\r%*s\r", 40, "");
		fprintf(stderr, "charsiu_ppl: logits fnv64 %016llx  nll %a\n",
			(unsigned long long)fnv, nll);
		if (windows)
			printf("ppl %.4f  over %d scored positions in %d windows of %d"
			       " (targets %d-%d, text %d tokens)  (%s, --batch in"
			       " chunks of %d, ceiling %d)\n",
			       exp(nll / scored), scored, windows, n_ctx,
			       prefix > 0 ? prefix : 1, n_ctx - 1, n_all, path,
			       chunk, cap);
		else
		printf("ppl %.4f  over %d scored positions of %d tokens"
		       "  (%s, %s in chunks of %d, ceiling %d)\n",
		       exp(nll / scored), scored, n, path,
		       verify ? "--verify" : "--batch", chunk, cap);
		llama_state_free(st);
		tokenizer_free(tk);
		llama_free(&m);
		free(ids); free(text);
		return 0;
	}

	for (w = 0; w < (windows ? windows : 1); w++) {
	if (windows) {
		ids = all + (size_t)w * n_ctx;
		n = n_ctx;
		if (w) {
			llama_state_free(st);
			st = llama_state_new(&m, n_ctx);
			if (!st) { fprintf(stderr, "state failed\n"); return 1; }
		}
	}
	i = 0;
	if (prefix > 0) {
		if (batch || prefix >= n - 1) {
			fprintf(stderr, "--prefix %d: needs the token loop and "
				"fewer than %d tokens\n", prefix, n - 1);
			return 2;
		}
		if (llama_prefill_batch(st, &m, ids, prefix, 0)) {
			fprintf(stderr, "--prefix: the prompt pass failed\n");
			return 1;
		}
		i = prefix - 1;
	}
	for (; i + 1 < n; i++) {
		const float *lg = prefix > 0 && i == prefix - 1
				? st->logits : llama_forward(st, ids[i], i);
		float mx = lg[0], sum = 0.0f;
		uint32_t j, am = 0;

		if (!lg) { fprintf(stderr, "forward failed at %d\n", i); return 1; }
		fnv = logits_fnv(fnv, lg, m.n_vocab);
		/* log softmax, shifted by the max so the exp cannot overflow */
		for (j = 1; j < m.n_vocab; j++)
			if (lg[j] > mx) { mx = lg[j]; am = j; }
		for (j = 0; j < m.n_vocab; j++)
			sum += expf(lg[j] - mx);
		nll -= (double)(lg[ids[i + 1]] - mx) - log((double)sum);
		/* the prefix length, not i: position i has seen i+1 tokens,
		 * which is what another runtime has to be fed to be asked the
		 * same question */
		if (top1)
			printf("%d %u %u\n", i + 1, am, ids[i + 1]);
		scored++;
		if ((i & 31) == 31)
			fprintf(stderr, "\r  %d/%d  ppl %.4f", scored, n - 1,
				exp(nll / scored));
	}
	if (windows)
		fprintf(stderr, "\r  window %d/%d  %d targets  ppl %.4f\n",
			w + 1, windows, scored, exp(nll / scored));
	}
	ids = all;
	fprintf(stderr, "\r%*s\r", 40, "");
	fprintf(stderr, "charsiu_ppl: logits fnv64 %016llx  nll %a\n",
		(unsigned long long)fnv, nll);
	/* an offline weight file that matched nothing must not read as one
	 * that matched everything: say how many tensors it actually supplied */
	if (getenv("CHARSIU_W4_FILE")) {
		unsigned miss, got = npu_w4file_count(&miss);

		fprintf(stderr, "charsiu_ppl: CHARSIU_W4_FILE supplied %u "
			"tensors, %u fell back to the built-in quantiser\n",
			got, miss);
	}
	if (npu_wcache_hits())
		fprintf(stderr, "charsiu_ppl: %u tensors read from the weight "
			"cache\n", npu_wcache_hits());
	if (windows)
		printf("ppl %.4f  over %d scored positions in %d windows of %d"
		       " (targets %d-%d, text %d tokens)  (%s)\n",
		       exp(nll / scored), scored, windows, n_ctx,
		       prefix > 0 ? prefix : 1, n_ctx - 1, n_all, path);
	else
	printf("ppl %.4f  over %d scored positions of %d tokens  (%s%s)\n",
	       exp(nll / scored), scored, n, path,
	       prefix > 0 ? ", after a batched prompt prefix" : "");
	llama_state_free(st);
	tokenizer_free(tk);
	llama_free(&m);
	free(ids); free(text);
	return 0;
}
