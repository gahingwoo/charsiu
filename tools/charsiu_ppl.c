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

/*
 * AGAINST A REFERENCE, NOT ONLY AGAINST THE TEXT. Perplexity asks how well a
 * run predicts the corpus; it cannot tell a quantiser that moved every
 * distribution a little from one that moved a few a lot, and a long passage
 * averages both away. --ref-out writes the reference run's distribution at
 * every scored position (its argmax and its top REF_K tokens with their log
 * probabilities); --ref-in reads that file in another run on the same model
 * family and corpus and reports, beside the ppl:
 *
 *   top1   the fraction of positions whose argmax is the reference's, which
 *          is the rate a greedy decode follows the reference token by token
 *   kl     KL(ref || run) over the reference's top REF_K plus one bucket for
 *          everything else. Merging the tail can only LOWER a KL (log-sum
 *          inequality), so this is a lower bound on the full-vocabulary KL,
 *          and it is tight when the reference's top REF_K carries nearly all
 *          of its mass; the tail mass is printed so a reader can see that.
 *
 * The file is small (REF_K * 8 bytes a position, 2 MB at 1024 positions)
 * so it is made on the desk and copied to a board next to the corpus.
 *
 * THE FILE CARRIES THE TOKENS IT WAS SCORED ON. A reference from another
 * tokenizer, corpus or length is refused rather than compared: two runs that
 * scored different positions are not two arms.
 */
#define REF_K 256
#define REF_MAGIC "CSREF001"

struct refpos {
	uint32_t next, argmax, id[REF_K];
	float lp[REF_K];
};

struct scorer {
	double nll;
	uint64_t fnv;
	int scored, top1;
	FILE *ref_out;
	struct refpos *ref;	/* --ref-in, one per scored position */
	int ref_n;
	double kl_sum, kl_max, tail_sum;
	int agree;
	double *kls;
	FILE *pos_out;
	int doc;
	uint32_t ord[REF_K];
};

/* one scored row: logits lg at prefix length pos+1, predicting next */
static int score_row(struct scorer *S, const float *lg, uint32_t nv,
		     uint32_t next, int pos)
{
	float mx = lg[0], sum = 0.0f;
	uint32_t j, am = 0;
	double lse, nll0 = S->nll, klp = -1.0;

	S->fnv = logits_fnv(S->fnv, lg, nv);
	/* log softmax, shifted by the max so the exp cannot overflow */
	for (j = 1; j < nv; j++)
		if (lg[j] > mx) { mx = lg[j]; am = j; }
	for (j = 0; j < nv; j++)
		sum += expf(lg[j] - mx);
	/* the same arithmetic as before the reference existed, so the nll
	 * printed in %a is the one every earlier run printed */
	S->nll -= (double)(lg[next] - mx) - log((double)sum);
	lse = (double)mx + log((double)sum);
	/* the prefix length, not the position: position pos has seen pos+1
	 * tokens, which is what another runtime has to be fed to be asked
	 * the same question */
	if (S->top1)
		printf("%d %u %u\n", pos + 1, am, next);

	if (S->ref_out) {
		struct refpos r;
		uint32_t k, w;

		memset(&r, 0, sizeof(r));
		r.next = next;
		r.argmax = am;
		/* insertion into a sorted REF_K: the largest, in order */
		for (k = 0; k < REF_K; k++)
			S->ord[k] = UINT32_MAX;
		for (j = 0; j < nv; j++) {
			if (S->ord[REF_K - 1] != UINT32_MAX &&
			    lg[j] <= lg[S->ord[REF_K - 1]])
				continue;
			w = REF_K - 1;
			while (w > 0 && (S->ord[w - 1] == UINT32_MAX ||
					 lg[S->ord[w - 1]] < lg[j])) {
				S->ord[w] = S->ord[w - 1];
				w--;
			}
			S->ord[w] = j;
		}
		for (k = 0; k < REF_K; k++) {
			r.id[k] = S->ord[k];
			r.lp[k] = (float)((double)lg[S->ord[k]] - lse);
		}
		if (fwrite(&r, sizeof(r), 1, S->ref_out) != 1)
			return -1;
	}
	if (S->ref) {
		const struct refpos *r;
		double kl = 0.0, pin = 0.0, qin = 0.0, ptail, qtail;
		uint32_t k;

		if (S->scored >= S->ref_n) {
			fprintf(stderr, "--ref-in: the reference scored %d "
				"positions and this run scores more\n", S->ref_n);
			return -1;
		}
		r = &S->ref[S->scored];
		if (r->next != next) {
			fprintf(stderr, "--ref-in: position %d predicts token %u"
				" here and %u in the reference: another corpus,"
				" length or tokenizer\n", pos, next, r->next);
			return -1;
		}
		for (k = 0; k < REF_K; k++) {
			double p = exp((double)r->lp[k]);
			double lq = (double)lg[r->id[k]] - lse;

			if (r->id[k] >= nv) {
				fprintf(stderr, "--ref-in: token id %u past this"
					" vocabulary (%u)\n", r->id[k], nv);
				return -1;
			}
			kl += p * ((double)r->lp[k] - lq);
			pin += p;
			qin += exp(lq);
		}
		ptail = 1.0 - pin;
		qtail = 1.0 - qin;
		if (ptail > 1e-12) {
			if (qtail < 1e-12) qtail = 1e-12;
			kl += ptail * log(ptail / qtail);
		} else
			ptail = 0.0;
		if (kl < 0.0) kl = 0.0;	/* rounding at kl ~ 1e-9 */
		S->kls[S->scored] = kl;
		klp = kl;
		S->kl_sum += kl;
		if (kl > S->kl_max) S->kl_max = kl;
		S->tail_sum += ptail;
		S->agree += am == r->argmax;
	}
	S->scored++;
	if (S->pos_out)
		fprintf(S->pos_out, "%d %d %.6f %.6f\n", S->doc, pos + 1,
			S->nll - nll0, klp);
	return 0;
}

static int dbl_cmp(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

static int ref_load(struct scorer *S, const char *file, uint32_t nv, int n_ids,
		    const int32_t *ids)
{
	FILE *f = fopen(file, "rb");
	char magic[8];
	uint32_t hdr[3];
	int i;

	if (!f) { perror(file); return -1; }
	if (fread(magic, 8, 1, f) != 1 || memcmp(magic, REF_MAGIC, 8) ||
	    fread(hdr, sizeof(hdr), 1, f) != 1) {
		fprintf(stderr, "%s: not a charsiu_ppl reference\n", file);
		fclose(f);
		return -1;
	}
	if (hdr[0] != REF_K || hdr[1] != nv) {
		fprintf(stderr, "%s: K %u vocabulary %u, this run K %d "
			"vocabulary %u\n", file, hdr[0], hdr[1], REF_K, nv);
		fclose(f);
		return -1;
	}
	S->ref_n = (int)hdr[2];
	S->ref = malloc((size_t)S->ref_n * sizeof(*S->ref));
	S->kls = calloc((size_t)S->ref_n + 1, sizeof(*S->kls));
	if (!S->ref || !S->kls ||
	    fread(S->ref, sizeof(*S->ref), (size_t)S->ref_n, f) != (size_t)S->ref_n) {
		fprintf(stderr, "%s: short file\n", file);
		fclose(f);
		return -1;
	}
	fclose(f);
	/* the token stream, before any forward pass is spent */
	for (i = 0; i < S->ref_n && i + 1 < n_ids; i++)
		if (S->ref[i].next != (uint32_t)ids[i + 1]) {
			fprintf(stderr, "%s: token %d is %u in the reference "
				"and %d here: another corpus or tokenizer\n",
				file, i + 1, S->ref[i].next, ids[i + 1]);
			return -1;
		}
	return 0;
}

static int ref_report(struct scorer *S)
{
	double p50, p99;
	int q;

	if (!S->ref)
		return 0;
	if (S->scored != S->ref_n) {
		fprintf(stderr, "--ref-in: the reference scored %d positions "
			"and this run %d: not the same question\n",
			S->ref_n, S->scored);
		return -1;
	}
	/* the mean of each quarter, in order: how much of a small difference
	 * between two arms is one stretch of the text */
	printf("ref  kl by quarter");
	for (q = 0; q < 4; q++) {
		int a = S->scored * q / 4, b = S->scored * (q + 1) / 4, j;
		double t = 0.0;

		for (j = a; j < b; j++)
			t += S->kls[j];
		printf(" %.5f", b > a ? t / (b - a) : 0.0);
	}
	printf("\n");
	qsort(S->kls, (size_t)S->scored, sizeof(*S->kls), dbl_cmp);
	p50 = S->kls[S->scored / 2];
	p99 = S->kls[(int)(0.99 * (S->scored - 1))];
	printf("ref  top1 %.4f (%d/%d)  kl mean %.5f  p50 %.5f  p99 %.5f  "
	       "max %.4f  ref tail mass %.5f (K %d)\n",
	       (double)S->agree / S->scored, S->agree, S->scored,
	       S->kl_sum / S->scored, p50, p99, S->kl_max,
	       S->tail_sum / S->scored, REF_K);
	return 0;
}

/*
 * --qa: GREEDY ANSWERS, SCORED WITHOUT DECODING. Each line of TEXT is
 * "prompt<TAB>answer". The answer's tokens are fed teacher-forced after the
 * prompt and each one is checked against the argmax at its position: every
 * one matching is exactly "a greedy decode from the prompt writes the
 * answer", in one forward pass a token and with no stopping rule to argue
 * about. A pass/fail count moves in whole items, so each item also reports
 * the answer's mean log probability, which moves before the item flips.
 *
 * The answer is tokenised JOINTLY with its prompt and split where the
 * prompt's own tokens end; an item whose prompt does not tokenise to a
 * prefix of the joint string is refused rather than scored on a token
 * boundary nobody would feed.
 */
/* \n, \t and \\ in place, so a line can carry a code prompt */
static void unescape(char *s)
{
	char *d = s;

	for (; *s; s++) {
		if (*s == '\\' && s[1]) {
			s++;
			*d++ = *s == 'n' ? '\n' : *s == 't' ? '\t' : *s;
		} else
			*d++ = *s;
	}
	*d = 0;
}

/*
 * --docs: TEXT is documents separated by a form feed. Each is read as its own
 * prompt from an empty cache, with the model's own BOS, and cut at -c tokens;
 * every position but the first is scored, over the batched path. One load for
 * all of them, and --pos-out writes "doc prefix_len nll kl" a position, so two
 * arms can be compared position by position.
 */
static int run_docs(struct llama_model *m, struct tokenizer *tk, char *text,
		    size_t tlen, int n_ctx, struct scorer *S, const char *ref_in,
		    const char *ref_out)
{
	const char *why = llama_batch_why_not(m);
	int cap = llama_prefill_chunk_cap(m), chunk = 80, n = 0, nd = 0, a, r;
	int32_t *ids = malloc((tlen + 64) * sizeof(*ids));
	int *start = malloc((tlen + 2) * sizeof(*start));
	uint32_t hdr[3];
	float *lg;
	char *d = text, *e;

	if (!ids || !start)
		return 1;
	for (; d; d = e) {
		int k;

		e = strchr(d, '\f');
		if (e)
			*e++ = 0;
		if (!*d)
			continue;
		k = tokenizer_encode(tk, d, 1, ids + n, (int)(tlen + 64) - n);
		if (k > n_ctx)
			k = n_ctx;
		if (k < 2)
			continue;
		start[nd++] = n;
		n += k;
	}
	start[nd] = n;
	hdr[0] = REF_K; hdr[1] = m->n_vocab; hdr[2] = (uint32_t)(n - nd);
	if (ref_in) {
		int32_t *one = malloc((size_t)(n + 1) * sizeof(*one));
		int j = 0, q;

		for (q = 0; q < nd; q++)
			for (a = start[q] + 1; a < start[q + 1]; a++)
				one[++j] = ids[a];
		if (ref_load(S, ref_in, m->n_vocab, j + 1, one))
			return 1;
		free(one);
	}
	if (ref_out) {
		S->ref_out = fopen(ref_out, "wb");
		if (!S->ref_out || fwrite(REF_MAGIC, 8, 1, S->ref_out) != 1 ||
		    fwrite(hdr, sizeof(hdr), 1, S->ref_out) != 1)
			return 1;
	}
	if (chunk > cap)
		chunk = cap;
	if (chunk < 2)
		chunk = 2;
	lg = malloc((size_t)chunk * m->n_vocab * sizeof(*lg));
	if (!lg)
		return 1;
	if (why)
		fprintf(stderr, "--docs: token loop (%s)\n", why);
	{
		struct llama_state *st = llama_state_new(m, n_ctx);

		if (!st)
			return 1;
		for (S->doc = 0; S->doc < nd; S->doc++) {
			int32_t *p = ids + start[S->doc];
			int k = start[S->doc + 1] - start[S->doc];

			for (a = 0; a + 1 < k; a += why ? 1 : chunk) {
				int w = why ? 1 : k - a < chunk ? k - a : chunk;
				const float *l = lg;

				if (why) {
					l = llama_forward(st, p[a], a);
					if (!l)
						return 1;
				} else {
					llama_prefill_scope(w);
					r = llama_verify_batch(st, m, p + a, w,
							       a, lg);
					llama_prefill_scope(0);
					if (r)
						return 1;
				}
				for (r = 0; r < w && a + r + 1 < k; r++)
					if (score_row(S, l + (size_t)r * m->n_vocab,
						      m->n_vocab,
						      (uint32_t)p[a + r + 1], a + r))
						return 1;
			}
			fprintf(stderr, "\r  doc %d/%d  ppl %.4f   ", S->doc + 1,
				nd, exp(S->nll / S->scored));
		}
		fprintf(stderr, "\n");
		llama_state_free(st);
	}
	printf("docs %d  positions %d  ppl %.4f  fnv64 %016llx\n", nd, S->scored,
	       exp(S->nll / S->scored), (unsigned long long)S->fnv);
	if (ref_report(S) || (S->ref_out && fclose(S->ref_out)) ||
	    (S->pos_out && fclose(S->pos_out)))
		return 1;
	return 0;
}

static int run_qa(struct llama_model *m, struct tokenizer *tk, char *text,
		  int n_ctx)
{
	char *line = text, *nl, *tab;
	int items = 0, pass = 0, refused = 0, idx = 0;
	double lp_all = 0.0;
	int32_t *a = malloc(8192 * sizeof(*a)), *b = malloc(8192 * sizeof(*b));
	char *joint = malloc(65536);

	if (!a || !b || !joint) return 1;
	for (; line && *line; line = nl) {
		int na, nb, k, ok = 1;
		double lp = 0.0;
		struct llama_state *st;

		nl = strchr(line, '\n');
		if (nl) *nl++ = 0;
		if (!*line || *line == '#') continue;
		tab = strchr(line, '\t');
		if (!tab) { fprintf(stderr, "--qa: no tab in \"%s\"\n", line); return 1; }
		*tab = 0;
		idx++;		/* the item's number among the data lines */
		unescape(line);
		unescape(tab + 1);
		snprintf(joint, 65536, "%s%s", line, tab + 1);
		na = tokenizer_encode(tk, line, 1, a, 8192);
		nb = tokenizer_encode(tk, joint, 1, b, 8192);
		if (na < 1 || nb <= na || nb > n_ctx || memcmp(a, b, na * sizeof(*a))) {
			printf("qa REFUSED  item %d (prompt is not a token prefix"
			       " of prompt+answer)\n", idx);
			refused++;
			continue;
		}
		st = llama_state_new(m, n_ctx);
		if (!st) { fprintf(stderr, "state failed\n"); return 1; }
		for (k = 0; k + 1 < nb; k++) {
			const float *lg = llama_forward(st, b[k], k);
			float mx;
			double sum = 0.0;
			uint32_t j, am = 0;

			if (!lg) { fprintf(stderr, "forward failed\n"); return 1; }
			if (k + 1 < na) continue;
			mx = lg[0];
			for (j = 1; j < m->n_vocab; j++)
				if (lg[j] > mx) { mx = lg[j]; am = j; }
			for (j = 0; j < m->n_vocab; j++)
				sum += exp((double)(lg[j] - mx));
			lp += (double)(lg[b[k + 1]] - mx) - log(sum);
			ok &= am == (uint32_t)b[k + 1];
		}
		llama_state_free(st);
		lp /= nb - na;
		items++;
		pass += ok;
		lp_all += lp;
		printf("qa %s  lp %8.4f  item %d\n", ok ? "PASS" : "FAIL", lp,
		       idx);
	}
	printf("qa %d/%d greedy answers  mean answer logp %.4f  refused %d\n",
	       pass, items, items ? lp_all / items : 0.0, refused);
	free(a); free(b); free(joint);
	return refused ? 1 : 0;
}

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
	int n_ctx = 512, want = 0, n = 0, i, batch = 0, verify = 0, qa = 0;
	int prefix = 0, windows = 0, n_all = 0, w;
	int32_t *all;
	struct scorer S;
	int docs = 0;
	const char *pos_out = NULL;
	const char *path = NULL, *tfile = NULL, *ref_in = NULL, *ref_out = NULL;
	FILE *f;

	memset(&S, 0, sizeof(S));
	S.fnv = FNV_INIT;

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
			S.top1 = 1;
		else if (!strcmp(argv[i], "--ref-out") && i + 1 < argc)
			ref_out = argv[++i];
		else if (!strcmp(argv[i], "--ref-in") && i + 1 < argc)
			ref_in = argv[++i];
		else if (!strcmp(argv[i], "--qa"))
			qa = 1;
		else if (!strcmp(argv[i], "--docs"))
			docs = 1;
		else if (!strcmp(argv[i], "--pos-out") && i + 1 < argc)
			pos_out = argv[++i];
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
			"           [--ref-out FILE | --ref-in FILE] [--qa]\n"
			"  --top1  print \"prefix_len argmax_id actual_id\" a line,"
			" so a runtime that\n"
			"          cannot be asked for logits can be scored against"
			" the same origin\n"
			"  --ref-out FILE  write this run's top-%d distribution at"
			" each position\n"
			"  --ref-in FILE   report top-1 agreement and KL against"
			" such a file\n"
			"  --qa    TEXT is prompt<TAB>answer lines: greedy"
			" answer checks\n"
			"  --docs  TEXT is documents separated by a form feed,"
			" each from an empty cache,\n"
			"          cut at -c tokens\n"
			"  --pos-out FILE  \"doc prefix_len nll kl\" a scored"
			" position, to pair two arms\n", REF_K);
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
	if (qa)
		return run_qa(&m, tk, text, n_ctx);
	if (pos_out && !(S.pos_out = fopen(pos_out, "w"))) { perror(pos_out); return 1; }
	if (docs)
		return run_docs(&m, tk, text, tlen, n_ctx, &S, ref_in, ref_out);
	ids = malloc((tlen + 8) * sizeof(*ids));
	n = tokenizer_encode(tk, text, windows ? 0 : 1, ids, (int)(tlen + 8));
	if (n < 2) { fprintf(stderr, "text too short: %d tokens\n", n); return 1; }
	n_all = n;
	all = ids;
	if (windows && (verify || S.top1 || want || ref_in || ref_out)) {
		fprintf(stderr, "--windows: no -n/--verify/--top1/--ref-*\n");
		return 2;
	}
	if (windows && (long)windows * n_ctx > n_all) {
		fprintf(stderr, "--windows %d x %d needs %ld tokens, the text has"
			" %d\n", windows, n_ctx, (long)windows * n_ctx, n_all);
		return 1;
	}
	if (want && n > want) n = want;
	if (n > n_ctx) n = n_ctx;

	if (ref_in && ref_load(&S, ref_in, m.n_vocab, n, ids))
		return 1;
	if (ref_out) {
		uint32_t hdr[3] = { REF_K, m.n_vocab, (uint32_t)(n - 1) };

		S.ref_out = fopen(ref_out, "wb");
		if (!S.ref_out || fwrite(REF_MAGIC, 8, 1, S.ref_out) != 1 ||
		    fwrite(hdr, sizeof(hdr), 1, S.ref_out) != 1) {
			perror(ref_out);
			return 1;
		}
	}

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
				if (windows && a + r + 1 < (prefix > 0 ? prefix : 1))
					continue;
				if (score_row(&S, lga + (size_t)r * m.n_vocab,
					      m.n_vocab, (uint32_t)ids[a + r + 1],
					      a + r))
					return 1;
			}
			if (S.scored)
				fprintf(stderr, "\r  %d/%d  ppl %.4f", S.scored,
					n - 1, exp(S.nll / S.scored));
		}
		if (windows)
			fprintf(stderr, "\r  window %d/%d  %d targets  ppl %.4f\n",
				w + 1, windows, S.scored, exp(S.nll / S.scored));
		}
		ids = all;
		free(lga);
		fprintf(stderr, "\r%*s\r", 40, "");
		fprintf(stderr, "charsiu_ppl: logits fnv64 %016llx  nll %a\n",
			(unsigned long long)S.fnv, S.nll);
		if (windows)
			printf("ppl %.4f  over %d scored positions in %d windows of %d"
			       " (targets %d-%d, text %d tokens)  (%s, --batch in"
			       " chunks of %d, ceiling %d)\n",
			       exp(S.nll / S.scored), S.scored, windows, n_ctx,
			       prefix > 0 ? prefix : 1, n_ctx - 1, n_all, path,
			       chunk, cap);
		else
		printf("ppl %.4f  over %d scored positions of %d tokens"
		       "  (%s, %s in chunks of %d, ceiling %d)\n",
		       exp(S.nll / S.scored), S.scored, n, path,
		       verify ? "--verify" : "--batch", chunk, cap);
		if (ref_report(&S) || (S.ref_out && fclose(S.ref_out)))
			return 1;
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
		if (batch || prefix >= n - 1 || ref_in || ref_out) {
			fprintf(stderr, "--prefix %d: needs the token loop, "
				"fewer than %d tokens and no reference file\n",
				prefix, n - 1);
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

		if (!lg) { fprintf(stderr, "forward failed at %d\n", i); return 1; }
		if (score_row(&S, lg, m.n_vocab, (uint32_t)ids[i + 1], i))
			return 1;
		if ((i & 31) == 31)
			fprintf(stderr, "\r  %d/%d  ppl %.4f", S.scored, n - 1,
				exp(S.nll / S.scored));
	}
	if (windows)
		fprintf(stderr, "\r  window %d/%d  %d targets  ppl %.4f\n",
			w + 1, windows, S.scored, exp(S.nll / S.scored));
	}
	ids = all;
	fprintf(stderr, "\r%*s\r", 40, "");
	fprintf(stderr, "charsiu_ppl: logits fnv64 %016llx  nll %a\n",
		(unsigned long long)S.fnv, S.nll);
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
		       exp(S.nll / S.scored), S.scored, windows, n_ctx,
		       prefix > 0 ? prefix : 1, n_ctx - 1, n_all, path);
	else
	printf("ppl %.4f  over %d scored positions of %d tokens  (%s%s)\n",
	       exp(S.nll / S.scored), S.scored, n, path,
	       prefix > 0 ? ", after a batched prompt prefix" : "");
	if (ref_report(&S) || (S.ref_out && fclose(S.ref_out)))
		return 1;
	llama_state_free(st);
	tokenizer_free(tk);
	llama_free(&m);
	free(ids); free(text);
	return 0;
}
