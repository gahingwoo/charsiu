# RK3588 W4A8 accuracy: notes and results

2026-12-12, branch wf/w4a8-acc (off wf/orli-ideas c4db461), plus wf/r76-ship
(ACLIP, merged), wf/r76-int8-layers (8edf694, c7b676d: INT8_LAYERS lists and
per-projection items) and the three chat_quality test files from
wf/chat-quality be7e9c7. Desk only. Nothing here has run on a board.

All ppl numbers come from the desk CPU reference, which computes the W4A8
arithmetic the RK3588 int4 arm would compute: int4 codes per (row, group of
1024 inputs), one fp32 step per group, int8 activation with one scale per
token, K slice = group = 1024:

    CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_KMAX=1024
    CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024      (w8a8: no W4V)

charsiu_ppl, 512 tokens, logits fnv64, CHARSIU_NO_WCACHE=1, three corpora:
tests/corpus/long.txt, tests/corpus/long2.txt and
~/Desktop/charsiu-models-src/r76-gptq-text/heldout3.txt. Model files:
ggml-org Qwen3-0.6B-Q8_0.gguf and unsloth Qwen3-1.7B-Q8_0.gguf. Runner,
logs and raw results: ~/Desktop/charsiu-wf/w4a8-acc-data (arms.sh, log/,
res.txt, bytes.py).

## What the knobs are

- **ACLIP**: `CHARSIU_NPU_W4_ACLIP=<stats>.sq CHARSIU_NPU_W4_ACLIP_MEAN=1`,
  the int4 step chosen per (row, group) by output error under calibration
  activations. Statistics: r76-calib-scales-data/q06.calib.sq and
  q17.calib.sq (calib.txt, 120 tokens, no overlap with any eval text). The
  search does not depend on activation precision, so **the RK3576 step
  tables shipped in release aclip-1 apply unchanged**:
  `CHARSIU_NPU_W4_ACLIP=Qwen3-0.6B-Q8_0.gguf.aclip` gives the search's
  logits to the last bit on W4A8 (e5905c16fb94e07e both ways).
- **ROT**: `CHARSIU_NPU_ROT=1024`, a block Hadamard over K (blocks of 1024,
  inside a group) applied to the weight rows at load and to the activation
  before int8 quantisation.
- **rotR**: ROT=1024 plus ACLIP on statistics recorded UNDER ROT=1024
  (`CHARSIU_CALIB` now records H x for a rotated tensor, commit 800e60b), with
  `CHARSIU_NPU_W4_ACLIP_ROT=1024` to say the file is in the rotated basis.
  Without that flag a statistics file or table under ROT is refused (the
  refused arm equals plain ROT=1024 to the last bit, cfa6accbc4c0dbe8).
  Statistics: w4a8-acc-data/q06r1024.calib.sq, q17r1024.calib.sq. A table
  dumped from a rotR run (w4a8-acc-data/q06-rotR.aclip) reproduces the search
  exactly (a037bdbc33a83ffa).
- **INT8_LAYERS** items: `mixA` = `0-6:ffn_down,14-27:attn` (down in blocks
  0-6, the four attention matrices in 14-27, eight bits), `mixA2` =
  `0-27:ffn_down,14-27:attn`, `qkd` = `0-27:attn_q+attn_k+ffn_down`,
  `attndown` = `0-27:attn+ffn_down`, `h8` = head at int8
  (`CHARSIU_NPU_W4_ONLY=blk.`; the unpacked control `W4_ONLY=.` equals the
  packed arm to the last bit).

Bytes are weight bytes a decode token reads (w4a8-acc-data/bytes.py): int8
tensor n*k + 4n, int4 n*k/2 + 4n*ceil(k/1024), tied head included (int4 under
W4V unless h8; int8 for w8a8). 0.6B: all int8 598 MB, all int4 300 MB.

## Qwen3-0.6B Q8_0

| arm | knobs on top of W4A8 g1024 | long | long2 | heldout3 | fnv64 long / long2 / heldout3 | MB/tok |
|---|---|---|---|---|---|---|
| w8a8 | (no W4V) | 36.69 | 52.97 | 30.83 | cfca74b3e655c8ca / 7e87270baca2d08e / 30eef9016b9a032d | 598 |
| rtn | none | 65.09 | 83.62 | 51.88 | 6987deebb290b8e9 / c9d616f31aab8816 / 068c822b99242b41 | 300 |
| gptq | CHARSIU_W4_FILE=q06-gptq-q8src.w4g | 53.95 | 70.50 | 39.28 | d15833add4237a60 / 43881b63fb9d79ee / 2b1f0723cbe80dff | 300 |
| aclip | ACLIP | 44.76 | 66.55 | 39.74 | e5905c16fb94e07e / 9861deafe04f53f0 / f65cfaca082d0679 | 300 |
| aclip-L01 | ACLIP, INT8_LAYERS=0-1 | 44.79 | 64.52 | 38.93 | 1a93892e77b55d0b / 82907586cf69c11b / 809824199fbe872e | 316 |
| aclip-down | ACLIP, 0-27:ffn_down | 42.09 | 58.46 | 39.02 | 27d492d85de875c7 / 24590b5e8e6230fb / 76b4c18831d7449a | 344 |
| aclip-L01down | ACLIP, 0-1,2-27:ffn_down | 42.01 | 60.69 | 37.49 | 703e2e29673bb44d / 973075ae75b73a23 / 66f97be9374e0992 | 357 |
| **aclip-mixA** | ACLIP, mixA | 40.21 | 57.55 | 36.39 | 353a7285287e4640 / f23afee67055395f / f4aa31273bc7870f | 355 |
| aclip-mixA2 | ACLIP, mixA2 | 39.16 | 57.05 | 36.54 | 4eb73b9aec3b0412 / 95b41edeb7fe8850 / 6a107d97544c017c | 388 |
| aclip-attndown | ACLIP, attndown | 38.01 | 56.03 | 35.09 | e3956b50dfc7bafc / 97dc31b2036ab4bd / 4372967b440174b0 | 432 |
| aclip-h8 | ACLIP, head int8 | 44.05 | 65.97 | 39.29 | f785b27f48acef24 / 917226fdc8d3d56a / e8f91af963a712ab | 378 |
| rotR | ROT + rotated ACLIP | 40.63 | 63.75 | 38.58 | a037bdbc33a83ffa / e89966b36a0877bc / da18468ad017d0ca | 300 |
| rotR-k | rotR, 0-27:attn_k | 39.39 | 61.51 | 38.03 | d501f39af6302139 / db63099d51401e02 / 70facc6ac4dc8ad8 | 315 |
| rotR-qk | rotR, 0-27:attn_q+attn_k | 39.63 | 60.96 | 38.20 | 7d8bfb4d976f773d / 59497654d702269c / ae0a866f651c4353 | 344 |
| rotR-mixA | rotR, mixA | 38.13 | 60.11 | 35.18 | d1994e92d3837ef9 / 6d696e17e67d2e41 / ffc2f9acd0337c56 | 355 |
| rotR-mixAL2 | rotR, mixA + block 2 | 38.48 | 61.13 | - | 66a839ac7067a92c / d6895b78ae59f89f / - | 362 |
| rotR-qkd | rotR, qkd | 37.24 | 59.15 | 36.06 | 5d6e434946208252 / e1a11aba2c8895c0 / e4c141cd9d0de7a3 | 388 |
| rotR-h8 | rotR, head int8 | 40.08 | 62.39 | 37.94 | 21020f4e388b6038 / fd9b9d9c2099358b / 5ddaa8f8eb8daa05 | 378 |

Geometric mean of ppl / w8a8 over the three corpora: rtn 1.68, gptq 1.36,
aclip 1.26, aclip-L01 1.23, aclip-down 1.17, aclip-mixA 1.12, rotR 1.19,
rotR-k 1.15, rotR-qk 1.15, rotR-mixA 1.10, rotR-qkd 1.10, aclip-mixA2 1.10,
aclip-attndown 1.07. As a ppl-vs-bytes curve (unrotated ACLIP): 300 MB
1.26, 344 MB 1.17 (down), 355 MB 1.12 (mixA), 388 MB 1.10 (mixA2), 432 MB
1.07 (attndown), 598 MB 1.00 (w8a8).

Screens on long only (512 tokens, one passage; read differences under about
1 ppl as noise):
- ACLIP search knobs: LS=2 44.20, N=40 STEP=0.0125 45.35 (finer search is
  worse), the weight-space control ACLIP=1 65.40 (= RTN).
- Group: ACLIP g256 43.64, g128 41.44. On the RK3588 a group below the K
  slice means more slices and more tasks, and rotR at g1024 already beats
  ACLIP g128.
- Rotation: ROT=1024 alone 62.67 (-3.7% vs RTN), ROT=1024 + ACLIP=1 52.82,
  rotR 40.63. Control for the statistics source (recorded on the Q8 file
  under W4A8 without ROT, the same way as rotR's): 45.29, so rotR's gain is
  the rotation, not the recording.
- One projection class at int8 in every block (base ACLIP 44.76, +MB): q
  42.63 (+29), k 43.42 (+15), v 44.66 (+15), o 45.08 (+29), gate 43.81 (+44),
  up 43.89 (+44), down 42.09 (+44).
- One block at int8 (base 44.76, +7.9 MB each): L2 42.29 and L7 43.50 are
  the only clear gains; L0 44.68, L1 45.03, every other block 43.9-45.3.
  **The L0/L1 concentration measured on Llama with RTN does not hold here
  under ACLIP**: 0-1 at int8 buys nothing on long (44.79) and 2-3% on the
  other two. The damage that is left is spread, and by projection class it
  sits in down and attention.

## Qwen3-1.7B Q8_0 (best arms)

1.7B bytes: all int8 1723 MB, all int4 867 MB, mixA 998 MB.

| arm | long | long2 | heldout3 | fnv64 long / long2 / heldout3 | MB/tok |
|---|---|---|---|---|---|
| w8a8 | 23.54 | 35.61 | 23.47 | 45b5c6696c8b623b / be3a80da383ed4b8 / 6f51a09da16adb72 | 1723 |
| rtn | 38.99 | 63.78 | 36.73 | 009cb1264e822f75 / a7fed4c696068472 / 256cd14b65767644 | 867 |
| aclip | 24.26 | 40.41 | 26.39 | 0502f4fdf346d51c / 497ea35330186b7f / 1349f4ef411de697 | 867 |
| aclip-mixA | 24.51 | 41.38 | 24.63 | e7e2ee71d15a0664 / 6c9e01ee5d545da5 / 6974354b5a54ceb7 | 998 |
| rotR | 27.16 | 37.78 | **61.21** | bec46071b305410a / f3fc858f038d360c / ac00be640e91e59c | 867 |
| rotR-mixA | 26.29 | - | - | df698054afd6eecb / - / - | 998 |

**Rotation fails on 1.7B.** rotR is worse than unrotated ACLIP on long
(27.16 against 24.26) and breaks heldout3 (61.21 against 26.39, bad from the
first 32 positions on, not one late blow-up), while it helps long2. A lever
that wins on one corpus and more than doubles ppl on another is not usable,
so rotation is out of the recommendation. Unrotated ACLIP on 1.7B is already
within 3-12% of w8a8 at half the bytes.

## Chat quality (tests/chat_quality.sh, 0.6B Q8_0, 15 prompts x greedy + sampled, 128 tokens)

- rotR-mixA: **28/30, 0 broken, 2 missed, PASS** (2349 s). Both misses are
  "7 times 8": the model counts by repeated addition inside the think block
  and runs out of the 128 tokens before it answers; no loop, no wrong fact.
  The test's own note says the healthy 0.6B misses one of the thirty.
- aclip-mixA (with the shipped RK3576 table, bit-identical to the search):
  **29/30, 0 broken, 1 missed, PASS** (540 s). The miss is the sampled
  "thank you in French" reply, which did not say "merci" within 128 tokens.

## Recommended config

RK3588 W4A8 on Qwen3, unrotated:

    CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 (K slice 1024)
    CHARSIU_NPU_W4_ACLIP=<model>.gguf.aclip      (release aclip-1 table)
    CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn

0.6B: 355 MB a token against 598 for w8a8 (0.59x), ppl 1.12x w8a8 over the
three corpora (RTN int4 was 1.68x). The cheapest arm, plain ACLIP, is 300 MB
at 1.26x; it is what to use if the mixed int8/int4 dispatch is not ready
first. On 1.7B plain ACLIP is 867 MB at 1.03/1.13/1.12x, and mixA there
buys only heldout3 (26.39 -> 24.63; long and long2 move +1% and +2%, inside
one passage's noise), so on 1.7B plain ACLIP is the config and mixA is a
0.6B setting. Rotation is a
measured +4..10% on 0.6B but broke 1.7B on heldout3, so it stays off; the
code (ROT, rotated calibration, ACLIP_ROT) is kept for the record and for
a per-model decision.

## What wiring int4 decode into src/npu3588.c needed (done: next section)

1. **Accept int4 tensors.** `npu3588_refuses` refuses `t->packed` and
   `kgroup != k`. Accept packed with `kgroup == r->kslice` (1024) and keep
   refusing every other group; a tensor whose K is not a multiple of the
   slice is fine (the last slice is short and has its own step).
2. **Entry packing at four bits.** `ent_pack`/`wpack_items` pack int8 codes
   per (core, slice, group of 32 channels). An int4 entry needs
   `rk3588_w4_pack_weights` per slice (groups of 64 kernels, value 2i in the
   high nibble, K*N/2 bytes), with `slice_kp` aligned for the w4 arm
   (K a multiple of `RK3588_W4_KALIGN` = 128, N of `RK3588_W4_NALIGN` = 64) and its own `slice_woff`.
   Channel splits across cores must move to multiples of 64.
3. **Two activation rows per token.** `run_job_on` gets q1 as int8 rows. The
   w4 arm needs `rk3588_w4_split` (row 2r = floor(a/16), row 2r+1 =
   (a mod 16) - 8) and `rk3588_w4_pack_input`, so a decode call is M = 2 rows and a
   batch of m is 2m rows (MMAX stays 128 physical rows, so 64 tokens a job).
4. **Recombine and dequantise per slice.** The int8 path sums the slices'
   int32 into one dot and multiplies by one scale a row (`sum_items`,
   `deq_span`, `dequant_row`, `deq4`). int4 needs, per channel n and slice s:
   `dot_s = 16*hi_s + lo_s + 8*wsum_s` (wsum_s = sum of that slice's codes,
   a constant to store per (n, s) at pack time; today `t->wsum` is per row),
   then `y = d1 * sum_s step[n][s] * dot_s`. The fused head path (FUSE_DEQ)
   and the CPU share (`cpu_rows`, `dot_rows_sdot`) need the same formula;
   the CPU share needs an int4 dot (nibble unpack + sdot).
5. **Output width.** Use int16 out (`w4_out32 = 0`) only where
   `rk3588_w4_bound_ok` certifies the slice (0.6B: every kernel at 1024);
   otherwise int32 out if the board probe's phase B says it is exact, or
   refuse the tensor.
6. **Mixed widths.** The recommended config puts some projections at int8.
   npu3588 entries are per tensor, so mixing is a per-entry `w4` flag, but a
   group call (`npu3588_matvec_group`, q/k/v and gate/up share one q1) can
   then mix an int4 member with int8 ones: either split the group by width
   or feed the int8 members the unsplit q1 and the int4 members the split
   rows in the same job.
7. **The weight cache** records one width a file (header `bits`); a mixed
   model turns it off today. Fine for a first board run.
8. **Head.** The desk numbers quantise the tied head to int4 as well
   (aclip-h8 shows int8 head is worth 1.6% for +78 MB on 0.6B).

**If rotation is ever turned on**, the activation side lives on the CPU,
just before `charsiu_act_q1` for the tensors of the int4 entry: rotate a copy
of `a->f` in blocks of 1024 (an in-place fast Walsh-Hadamard, k*log2(1024)
adds, a few tens of microseconds for K=3072 by arithmetic, not measured), then quantise; d1 is the rotated
vector's amax/127. q/k/v and gate/up share one rotated activation per group
call; o and down each rotate their own input. The weights are rotated at
staging (as `quant_rows` does on the desk). It cannot be folded into the
RMSNorm weight (H is not diagonal), and folding it into the previous layer's
output weights would mean rotating the residual stream, which the GGUF does
not have. A shipped table for a rotated model must carry the rotation in its
header; today a table has no such field and ACLIP_ROT is an assertion by the
caller.

## Wired: CHARSIU_NPU3588_W4 (branch wf/w4a8-wire)

2026-12-12, desk only; nothing below has run on a board.

`CHARSIU_NPU3588_W4=1` (default 0) lets the RK3588 backend take int4
tensors (`CHARSIU_NPU_W4V=1`) on the int4 x int4 arm. The int8 ones
(`CHARSIU_NPU_INT8_LAYERS`) stay on the int8 arm. Without the knob, W4V
still keeps the backend shut, as before. Every item of the list above is
done:

1. An int4 tensor is accepted when its scale group is the K slice (1024), or
   when the whole row is one group and one slice. Any other group stays on
   the CPU. Rotation and `CHARSIU_NPU_OUT8` are refused for int4.
2. Packing: groups of 64 kernels per slice, K padded to 128. The bytes are
   charsiu's packed row with the nibbles swapped (hh order, r479).
   `CHARSIU_NPU3588_PACK_REF=1` packs through `rk3588_w4_pack_weights`
   instead. Core shares, tiles and the CPU share are cut in groups of 64.
3. Activation: each token becomes two nibble rows (hi, lo). They go on the
   width, padded to 4, with h = 1. This is the cube the probe ran for decode
   and for 64-token chunks, whatever `LAYOUT`/`DECODE_H` say for int8. Under
   the knob a batched job holds 64 tokens (128 rows), int8 rounds included.
4. Recombine, per channel and slice: `16 hi + lo + 8 wsum4[s][n]`, then
   npu_matvec's double expression in slice order. The NEON form uses
   mul+add (no FMA), so it gives the same bits. This runs straight into Y in
   the decode, batched and prompt-pipeline paths. The CPU share
   (`CPU_FRAC`) has an int4 dot (nibble unpack + SDOT or smull) and the same
   formula, so it stays on under W4.
5. Output is always int16. Every (channel, slice) kernel is certified by
   `rk3588_w4_bound_ok` at pack time. A channel that fails is packed as zero
   codes, so the NPU computes 0 there, inside int16. The CPU then recomputes
   that channel after every round with npu_matvec's expression, in all three
   paths. A tensor with more than one failing channel in 64 stays on the CPU
   whole. With the ACLIP tables: 0.6B Q8_0 has no failing kernel. 1.7B Q8_0
   has exactly one tensor with failures, blk.2.ffn_up.weight: 2 kernels
   fail, both in one channel of 6144. A first version refused that whole tensor, which put
   a 6 MB int4 matvec on the CPU every token. Each case prints one line on
   stderr, and the report counts both kinds.
6. A group that mixes widths runs as two rounds, one per width
   (`npu3588_matvec_group`, `_matmul_group`). The async entry
   (`group_begin`) takes the first member's width; the caller computes the
   others on the CPU. On the recommended config no group is mixed: q/k/v and
   gate/up share a width in every block. The report counts the extra rounds
   (0 on both models).
7. The weight cache is not touched (mixed models already turn it off; the
   kit sets `CHARSIU_NO_WCACHE=1` on both arms).

Prefill is W4 as well, so there is no second copy of the weights. KDIAG and
FUSE are off for int4 rounds; both are opt-in and off by default anyway.

### Exactness (desk)

`tests/npu3588_w4_host.c` is in `make test`, run twice (default; and
PACK_REF + NEON=0 + no SDOT). It covers Qwen3-0.6B shapes, a 20480-wide
slab, ragged N, K below a slice, M up to 130, groups including mixed widths,
the async pair, 1 and 3 cores, and CPU share 0 and 0.35. Every output is
bit-identical to npu_matvec. It also covers tensors where every 97th row is
uncertified (CPU-recomputed channels) in matvec, matmul, a group and the
async pair. Each of these mutations was caught: wsum factor 8 -> 7, no
nibble swap, one lane of the vector recombine, and the CPU recompute
skipped.

charsiu_ppl, long.txt -n 300, logits fnv64. "cpu" is `CHARSIU_NPU=0`
(desk W4A8 reference). "sim" is charsiu_ppl_r88sim, 3 cores,
`CHARSIU_NPU3588_W4=1`. Both use KMAX=1024, W4V=1, W4_GROUP=1024 and the
release aclip-1 table; 0.6B adds INT8_LAYERS=0-6:ffn_down,14-27:attn:

| model | cpu token | cpu --batch | sim token | sim --batch | ppl |
|---|---|---|---|---|---|
| 0.6B Q8_0 | 9e8fca7176bf8426 | 9e8fca7176bf8426 | 9e8fca7176bf8426 | 9e8fca7176bf8426 | 39.9557 |
| 1.7B Q8_0 | 9d799f392c0b7a8a | 9d799f392c0b7a8a | 9d799f392c0b7a8a | 9d799f392c0b7a8a | 22.2311 |

w8a8 at -n 300 (cpu, W4V=0): 0.6B 37.1589 d57b915dce940114 (sim --batch the
same), 1.7B 21.6704 f9e192164e358deb. So W4 costs 1.075x and 1.026x on this
passage.

With the knob off, w8a8 is unchanged. charsiu_ppl_r88sim -n 64 and
charsiu_run_r88sim -n 32 text sha256 are the same before and after:
0.6B 2bc9f5d7e83dbeaf / 4b23a424e48065ed, 1.7B 71fcb9b2e2fc6c8b /
fa1279622afd0ff3, Llama-3.2-1B edecde83b22d39af / 6a55fb63fd6cf5e8.

### Prediction from bytes (not measured)

Model: a token costs F + B / BW, calibrated on today's w8a8. F is about
4.5 ms of fixed per-round cost (112 rounds x ~40 us, r446).

- 0.6B: w8a8 runs 34.7 tok/s = 28.8 ms over 598 MB, so BW is
  598 / 24.3 = 24.6 GB/s. W4 config: 355 MB, 4.5 + 355 / 24.6 = 18.9 ms,
  **about 53 tok/s**. Pricing per call with r479's measured times (int4
  slower per byte on small shapes) gives 14.0 ms of layers + a 3.2 ms head
  + 2.5 ms other = 19.7 ms, **about 51 tok/s**. Expect 45-53 (+30..50%).
- 1.7B: w8a8 runs about 14.5 tok/s = 69 ms over 1723 MB, so BW is about
  26.7 GB/s. W4: 867 MB, 4.5 + 867 / 26.7 = 37 ms, **about 27 tok/s**.
  r479's big 1.7B gate+up was 1.65x, not 2x, which gives about 23. Expect
  22-27 (+50..85%).

Prompt: r479's 64-token chunk ran faster in int4 (128 rows) than in int8,
but the host recombine is per (token, channel, slice). Measure it, do not
assume it.

### Board kit

`make rk3588-w4ab-kit` writes `~/Desktop/charsiu-rk3588-kit-w4ab`. On the
TaishanPi 4M: `./run-w4-ab.sh MODELDIR 3 2>&1 | tee w4ab.txt`, where MODELDIR
holds both Q8_0 ggufs. The script runs one smoke run per model, then 3
interleaved reps of w8/w4 per model (decode tok/s, prompt ms, text sha256,
peak MB). Then ppl fnv64 token and --batch, checked against the desk hashes
above. Then chat_quality.sh on the w4 arm. It stops at the first "failed on
core".

## The default (branch wf/w4-default)

Board r486 (TaishanPi 4M, 3 cores, same boot, 3 interleaved reps, the kit
above): decode 34.7 -> 44.8 tok/s on 0.6B and 14.6 -> 21.3 on 1.7B, the
127-token prompt 208 -> 198 ms and 420 -> 390 ms, peak 1283 -> 1054 MB and
3493 -> 2693 MB; every ppl fnv64 (token and --batch) equal to the desk
hashes above; tests/chat_quality.sh 29/30 (0.6B) and 30/30 (1.7B).

So W4A8 is the RK3588 default, for those two files only. The rule lives in
src/llama.c (`model_defaults`, `charsiu_r88_w4_pick`, `r88_weights_auto`):

- `CHARSIU_NPU3588_W4=0` gives w8a8 on any model; `=1` gives W4 on any
  model (it fills in W4V, group and K slice 1024, and the table when one
  validates; no INT8_LAYERS default is added).
- Unset: W4 only when `<model>.gguf.aclip` validates for this gguf (the md5
  and size check aclip_auto already did) AND the gguf's md5 is one of the two
  validated files (ggml-org Qwen3-0.6B-Q8_0 18cb0a36..., unsloth
  Qwen3-1.7B-Q8_0 92c73a7f...). The 0.6B then gets
  `CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn` unless the caller set
  that variable (even empty). A caller's CHARSIU_NPU_W4V, _W4_ACLIP,
  CHARSIU_W4_FILE, or a group or K slice other than 1024, keeps w8a8 (W4V=1
  alone keeps its old meaning).
- One stderr line either way, e.g. `charsiu: rk3588 int4 weights (W4A8)
  with the step table; CHARSIU_NPU3588_W4=0 for int8` or `charsiu: rk3588
  int8 weights (w8a8): no step table (.aclip) beside the model;
  CHARSIU_NPU3588_W4=1 for int4`.

The runner and charsiu-serve no longer set CHARSIU_NPU_W4V=0 on an RK3588.
Board scripts whose w8a8 arm was "the default" now name
`CHARSIU_NPU3588_W4=0`. Tests: tests/r88_w4_pick.c (make test, every branch
of the rule) and tests/host_w4_default.sh (the simulator end to end, ppl
hashes against the r486 references).

Under W4 the decode CPU share defaults to 0.25 (npu3588.c, after `r->w4`;
w8a8 keeps 0.35; a caller's CHARSIU_NPU3588_CPU_FRAC wins). r491, 0.6B W4:
46.8-46.9 tok/s at 0.25 against 44.7-45.0 at 0.35, same text and ppl fnv64;
0.45 loses 2%. 1.7B at 0.25 is not measured yet.

Not validated on the board: the weight cache with W4 on 1.7B (the board ran
CHARSIU_NO_WCACHE=1; 0.6B's mix turns the cache off anyway).

## Earlier in this branch: the rotation bug

The first CHARSIU_NPU_ROT patch set `t->rot` before the `memset` in
`npu_tensor_build`, so nothing was rotated and the arm matched its control to
the last digit. Fixed in 011eb51; `tests/host_rot.sh MODEL` fails if ROT=1024
leaves the logits hash unchanged.
