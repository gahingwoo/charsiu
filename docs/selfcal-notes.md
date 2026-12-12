# Self-made int4 step tables, and int4 on models nobody validated

2026-12-13, branch wf/general (off dev ef4d571), desk only. Nothing here has
run on a board. Runners, logs and raw results:
~/Desktop/charsiu-wf/general-data (drive.sh, arms.sh, rk76.sh, res.txt,
log/, cq/, tables/).

## 1. A table for every model (src/aclipcal.c, tools/charsiu_calibrate.c)

An int4 run on the NPU that finds no `<model>.gguf.aclip` now looks for
`~/.cache/charsiu/aclip/<basename>.<md5>.aclip` and, if it is not there,
runs `charsiu_calibrate` once to make it. `CHARSIU_ACLIP_SELFCAL=0` or
`[npu] aclip_selfcal = no` keeps the plain steps. A desk simulation
(`CHARSIU_NPU` unset or 0) never calibrates, and `CHARSIU_NPU_W4_ACLIP=0`
still turns every table off.

**Exactness.** charsiu_calibrate is the release aclip-1 recipe (statistics
from calib.txt on the CPU reference, A16, group 1024, `-n 400`; then the
search with MEAN=1). On Qwen3-0.6B Q4_0 its steps are **byte-identical** to
the published table for that file (2348552 bytes, md5 97b168dd... both).
The header's free-text note is the only difference. tests/host_selfcal.sh
repeats the comparison on any model and checks the ppl fnv64 too.

A self-made table for a **Q8_0** file is not the published one for that file:
the published Q8_0 tables were searched on statistics recorded on the Q4_0
file of the same model, and a self-made table uses the file's own. On
Llama-3.2-1B Q8_0, long.txt 512, W4A8: self-made 25.08, published 25.28.

**Time and memory, desk, 3 threads:**

| model | weights | pass 1 | pass 2 | total | peak RSS |
|---|---|---|---|---|---|
| Qwen3-0.6B Q4_0 | 0.60 G | 82.3 s | 34.5 s | 116.8 s | 0.7 GB |
| gemma-3-1b-it Q8_0 | 1.00 G | 91.9 s | 44.3 s | 136.2 s | 1.6 GB |
| Llama-3.2-1B Q8_0 | 1.24 G | 113.9 s | 57.5 s | 171.4 s | 1.9 GB |

**Predicted first load on the boards (not measured).** RK3576: the desk
times 2.0, the ratio of r478's search on the TaishanPi 3M (~70 s for
Qwen3-0.6B) to the desk's 34.5 s; pass 1 is assumed to scale the same.
RK3588: 0.55x the RK3576, a guess from A76 against A72.

| model | TaishanPi 3M (RK3576) | TaishanPi 4M (RK3588, only when W4 is forced) |
|---|---|---|
| Qwen3-0.6B | ~4 min | ~2 min |
| gemma-3-1b | ~4.5 min | ~2.5 min |
| Llama-3.2-1B | ~6 min | ~3 min |
| SmolLM2-1.7B / Qwen3-1.7B | ~8 min | ~4.5 min |
| Phi-3.5-mini (3.8 G) | ~17 min | ~9.5 min |

charsiu_calibrate prints what each pass took; the constants at the top of
tools/charsiu_calibrate.c should take the first board numbers. Pass 1 is
the longer half (it runs the CPU reference over 119 tokens, head included).

## 2. RK3588 W4 on models nobody validated

The desk CPU reference for W4A8 (`CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1
CHARSIU_NPU_KMAX=1024`, plus `W4V=1 W4_GROUP=1024` for int4), charsiu_ppl
512 tokens, three corpora, `CHARSIU_NO_WCACHE=1`; tests/chat_quality.sh, 15
prompts greedy and sampled. Tables are the self-made ones. The mix is the
validated Qwen3-0.6B pattern scaled to the layer count (ffn_down at int8 in
the first quarter of the blocks, attention at int8 in the second half):
Llama `0-3:ffn_down,8-15:attn`, gemma `0-5:ffn_down,13-25:attn`.

| model | arm | long | long2 | heldout3 | ppl / w8a8 (geomean) | chat |
|---|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | w8a8 | 20.44 | 31.74 | 18.89 | 1.00 | 30/30 PASS |
| | W4 + table | 25.08 | 39.83 | 24.94 | 1.27 | 30/30 PASS |
| | W4 + table + mix | 22.43 | 34.53 | 21.23 | 1.10 | 29/30 PASS |
| | W4 plain (RTN) | 34.92 | - | - | 1.71 (long) | 28/30 PASS |
| gemma-3-1b-it Q8_0 | w8a8 | 39.72 | 59.34 | 32.08 | 1.00 | 30/30 PASS |
| | W4 + table | 54.10 | 92.92 | 43.64 | 1.43 | 26/30 **FAIL** |
| | W4 + table + mix | 50.54 | 76.45 | 39.77 | 1.27 | 24/30 **FAIL** |
| | W4 plain (RTN) | 108.22 | - | - | 2.72 (long) | 23/30, 1 broken, **FAIL** |

fnv64 (long / long2 / heldout3): Llama w8a8 2d387006f8423511 /
d360a38a2c89bf89 / aa6e54a094a84e77; W4+table df0d8dc889cf1158 /
bca54e792a8befe0 / f8359d99412f713e; +mix 2939ddfbdd85a65d /
7951e13de7f6a17f / bf9c6ca60faa5ddf. gemma w8a8 b8267dec6c40a223 /
42b435d5535b804b / 67cdf7b27c894961; W4+table 965452c01cf4c31e /
82d1f90ba32d6fe4 / a6f96efeee657208; +mix a2796fb7032f347a /
2899200a02600151 / 61309646d7b9bbb2.

gemma's misses under W4 are wrong arithmetic, not loops: "7 times 8" is 42,
"15 minus 6" is 15, every time, greedy and sampled; with the mix it also
lists one primary colour where three were asked. No reply is broken once
there is a table.

**Ppl does not separate the two models.** gemma with the mix (1.27) fails
the chat check; Llama without it (1.27) passes. A threshold on the ppl ratio
would have let gemma through. Nor does the family: two models are not a
family rule.

### The rule this supports

- **W4 by default only for a validated file** (as wf/w4-default does now):
  a board ppl hash and a chat check on that exact file, its table published
  beside it. Everything else stays w8a8. The measured gap that leaves is
  the +29..46% decode W4 gives the validated Qwen3 files.
- **A self-made table never turns W4 on by itself.** The 1B gemma is the
  counter-example: its own table and the mix give a 1.27 ppl ratio and still
  fail on arithmetic that w8a8 gets right.
- **A file can be promoted on desk evidence, then a board run**: its
  self-made table, desk chat_quality PASS at W4 with no more than one miss
  over w8a8, and a ppl ratio under ~1.15 on all three corpora. Llama-3.2-1B
  Q8_0 with its table and the scaled mix (1.10, 29/30 against 30/30) meets
  that and is the next candidate for an r486-style board validation; gemma-3-1b
  does not, with or without the mix.

## 3. The RK3576 side: what the self-made table buys a model with none

The RK3576 runs int4 (A16) for every model, so there is no w8a8 to fall back
to on the NPU. gemma-3-1b-it Q8_0 on the A16 reference:

| arm | long | long2 | heldout3 | chat |
|---|---|---|---|---|
| plain steps (what it ran before) | 100.05 | 142.19 | 78.50 | 25/30, **3 broken** (`533 533 533 ...` for the Chinese prompt, a loop on days of the week), FAIL |
| self-made table | 53.08 | 93.18 | 42.74 | 26/30, **0 broken**, 4 missed (7x8 = 48, 15-6 = 15), FAIL |

The table removes the loops and halves the ppl, which is the cliff this
work was for. It does not make a 1B gemma do arithmetic at four bits; that
is the int4 accuracy of this model, and the zoo sweep's chat column is where
it will show on the board.
