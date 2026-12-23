# Two recipes for the int4 step tables, compared

Written before the first result, 2026-12-24. Results are appended below the rule, which is not edited.

**Question.** `charsiu_calibrate` takes its statistics from the CPU reference. From v0.3.0 to v0.4.1 that
reference added an activation's outlier channels twice (recipe `dbl`); the fixed one does not (recipe `m`).
On 300 tokens a text the faulty recipe had the lower perplexity in five of six comparisons. Is that real?

## The rule, fixed first

- **Arms.** Per model, recipe `m` and `dbl`, each on several calibration texts of about 560 bytes: v1 = tests/corpus/calib.txt
  (what ships), v2, v3, v4 = one passage each from cal-b, cal-c, cal-d. A calibration text is an arbitrary choice, so
  the spread over texts inside one recipe is the noise floor. Also `none`, the plain steps.
- **Evaluation.** 24 documents, each from an empty cache with the model's own BOS and cut at 257 tokens: 8 from three
  books, 8 from WikiText-2, 8 of manual, C code and long2.txt; about 5700 scored positions. None chose anything here before. Every other
  setting is the shipped RK3576 default (attn_k and attn_v at eight bits on llama and gemma3).
- **Measures.** Primary: d = mean over positions of nll(dbl) - nll(m), same text, same positions, averaged over
  the calibration texts. Secondary: the same for KL to the gguf's own logits on the CPU.
- **Models.** The two that raised the question (SmolLM2-1.7B Q4_0, gemma-3-1b Q4_0) are reported but do not vote. The
  vote is over others: SmolLM2-135M and 360M Q4_0, gemma-3-270m Q8_0, TinyLlama-1.1B Q4_0, Qwen3-0.6B Q8_0, Llama-3.2-1B
  Q8_0, Qwen2.5-1.5B Q4_0.
- **Decision.** The difference is real only if the 95% t interval of d over the voting models leaves out 0, its mean is at
  least 0.010 (1% of perplexity), and KL has the same sign. If the interval leaves out 0 but the mean is smaller it is
  real and does not matter. Otherwise: no difference, and the correct recipe stays.
- **A new recipe** is worth offering only if it beats `m` by the same rule, and is chosen on calibration text (KL on cal text), not on
  the 24 documents. A default needs tests/chat_quality.sh as well.
- If the board's time runs out, the large models lose calibration texts v2 to v4 first; no model is dropped after its result is seen.

## Second part, also fixed before its results

Seen when this was written: SmolLM2-135M on v1 only (41.08 `m`, 41.61 `dbl`), and that the statistics themselves are of the true
activation in both recipes: the double count changes the model's state, not the weight a channel gets.

Candidates on purpose, all from the `m` statistics of v1 to v4, so no further pass over text:

- `avg4`: the four texts' moments averaged, by tokens. What more calibration text buys.
- `nf4`: the same without position 0, whose massive activations are half of some ffn_down moments.
- `nm4`: the same with every token's input scaled to one norm, so no single token decides.

The best on KL over twelve other passages of cal-b, cal-c, cal-d (not the ones calibrated on), as the mean over models of
log KL against `m` on v1, is then compared with `m` on the 24 documents under the rule above, on every model it was made for.

Changed at 04:25 for time, with the v1 results of six models seen (recipes) and the choosing passages of one (SmolLM2-135M: `avg4` 0.299,
`m` 0.326, `nm4` 0.325, `nf4` 0.379): the three smallest models get v3 and v4 and all three candidates; the larger ones get `avg4`
instead of recipe tables on v2 to v4, if `avg4` is also the choice of the other two small ones.

Choice at 05:54, KL on the choosing passages (log ratio to `m` on v1; 135M, gemma-3-270m, 360M): `avg4` -0.087, -0.119, -0.058;
`nm4` -0.005, -0.179, -0.013; `nf4` +0.151, -0.050, +0.031. So `avg4` goes on, before any of its results on the 24 documents.

# Results (TaishanPi 3M, 2026-12-24)

**No difference between the recipes by the rule, and the lean is against the faulty one.** Over the seven voting models
d = +0.0091 (faulty recipe worse by 0.9%), 95% interval -0.0034 to +0.0215; KL +0.0043, -0.0033 to +0.0118. 6144 positions a run.

The case that goes the other way first: on Qwen2.5-1.5B the faulty recipe is better, 16.45 against 16.60, KL 0.169 against 0.173.

| model | ppl gguf | plain steps | `m` v1 | `dbl` v1 | d, each calibration text (v1 v2 v3 v4) | KL `m` / `dbl` v1 |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 13.98 | 27.08 | 16.60 | 16.45 | -0.009 | 0.173 / 0.169 |
| SmolLM2-360M Q4_0 | 20.71 | 61.33 | 28.63 | 28.52 | -0.004 -0.001 +0.006 -0.014 | 0.354 / 0.352 |
| Llama-3.2-1B Q8_0 | 18.88 | 26.91 | 22.89 | 22.95 | +0.003 | 0.187 / 0.188 |
| TinyLlama-1.1B Q4_0 | 28.61 | 32.75 | 29.86 | 30.20 | +0.011 | 0.081 / 0.083 |
| Qwen3-0.6B Q8_0 | 28.91 | 46.03 | 33.79 | 34.17 | +0.011 | 0.216 / 0.217 |
| SmolLM2-135M Q4_0 | 29.58 | 71.44 | 41.08 | 41.61 | +0.013 +0.038 +0.025 +0.012 | 0.325 / 0.325 |
| gemma-3-270m Q8_0 | 62.61 | 281.03 | 139.61 | 150.81 | +0.077 +0.004 +0.038 -0.005 | 0.807 / 0.854 |
| *gemma-3-1b Q4_0* (no vote) | 44.06 | 94.21 | 55.89 | 55.48 | -0.007 | 0.413 / 0.421 |
| *SmolLM2-1.7B Q4_0* (no vote) | 13.89 | 30.22 | 17.55 | 17.71 | +0.009 | 0.314 / 0.307 |

"Plain steps" is a run with no table; Qwen3-0.6B's also lacks its int8 layers, which come with the table.

**Noise floor.** Another calibration sentence of the same length, same recipe: standard deviation of the log perplexity 0.029 on
SmolLM2-135M, 0.039 on gemma-3-270m, 0.012 on SmolLM2-360M. And one document of 256 tokens: the difference between the recipes has
a standard deviation over documents of 0.024 to 0.080 by model, 0.075 on gemma-3-1b. The 8% that raised the question
(gemma-3-1b, long.txt, 300 tokens) is one such draw.

**Mechanism.** The double count does not weight outlier channels: `npu_calib_note` records the true activation in both
recipes. It changes the model the activations come from. On SmolLM2-135M the second moments of the tensors looked at move by 0.94 to 1.29 from layer 1 on
(layer 0 is identical) and keep the pattern over channels (log correlation 0.90 to 1.00). It moves 21 to 28% of the steps on
the two smallest models, 24 to 62% on five larger ones; another calibration sentence moves 58 to 68%. So the fault is a smaller change than the
choice of the sentence, in no useful direction.

**A recipe on purpose: not found.** `avg4`, the statistics of all four texts, won on the choosing passages (KL -6 to -11%), and does not
carry to the 24 documents: against `m` on v1 -0.043 on SmolLM2-360M, but 0.000 on Qwen3-0.6B, +0.001 on SmolLM2-135M, +0.006 on
TinyLlama and +0.017 on gemma-3-270m; mean -0.004, interval -0.032 to +0.025; KL -0.008, -0.028 to +0.011. On gemma-3-270m the
books gain 0.066 and everything else loses: two of the calibration passages are from the same books. It costs about four times the first pass. Leaving out position 0 (`nf4`)
or scaling every token to one norm (`nm4`, better on gemma-3-270m alone) lost on the choosing passages.

**Not measured.** The larger models on more than one calibration sentence for the recipe question, and `avg4` on Llama,
Qwen2.5, gemma-3-1b and SmolLM2-1.7B (stopped for time and because five models gave no sign of 1%). An effect up to about 2% against the faulty recipe is not
ruled out, nor is one of 0.3% for it. Chat was not run, as no new recipe comes out of this. RK3588 int4 (8 bit activations) not at all. Qwen2.5 has no
vote but v1, so its -0.009 has an unknown floor.

**What follows.**

- The fix stays: it is a correctness fix, and it makes the board, the runner and release aclip-1's first tables one recipe. It is not a quality fix.
- Publish tables of the fixed recipe on v1, which is what a board makes. The fourteen of the faulty recipe are, for the seven measured here, no worse than one can tell; replacing them is for consistency.
- A board that already has a self-made table of the faulty recipe should keep it. Making it again takes 5 to 9 minutes at full load for nothing measurable.
- What matters is that there is a table at all: without one perplexity is 10 to 114% higher.

**How.** `charsiu_ppl --docs --pos-out` writes the nll and KL of every position; tools/step-table-study/ has the texts' and the comparison's scripts and
`calibrator.patch`, which puts the fault back behind `STUDY_DOUBLE` on the fixed tree and adds the other statistics. The `m` tables of gemma-3-1b and
SmolLM2-1.7B are the ones the older release made, byte for byte; the study's `dbl` table of SmolLM2-135M is byte for byte the published one.
