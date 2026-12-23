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
