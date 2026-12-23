# RK3588 notes

What is true now about charsiu on the RK3588 (mainline kernel, rocket
driver), with the protocol and the board round behind each number. Board
numbers come from a TaishanPi 4M (RK3588, 8 GB, three NPU cores, governor
performance, NPU at 1 GHz). A round number (r486) names a board log. "Desk"
means the CPU reference on the development host, which computes the same
integer arithmetic as the board; it is not a speed measurement. Numbers for
rknn-llm and open_rknpu2_lm_infer are cited from their published tables and
were never run here; every table below says so where they appear.

Sections:

- [W4A8 accuracy and the step tables](#w4a8-accuracy-and-the-step-tables)
- [Self-made step tables](#self-made-step-tables)
- [The prompt gap](#the-prompt-gap)
- [Decode attention and long context](#decode-attention-and-long-context)
- [Where a decode token goes, and who should do it](#where-a-decode-token-goes-and-who-should-do-it)
- [The mode setting](#the-mode-setting)
- [Speed against llama.cpp and rknn-llm](#speed-against-llamacpp-and-rknn-llm)
- [int8 from a Q8_0 file or a Q4_0 file](#int8-from-a-q8_0-file-or-a-q4_0-file)
- [Speculation](#speculation)
- [Clocks and interrupts](#clocks-and-interrupts)
- [Qwen3-4B against open_rknpu2_lm_infer](#qwen3-4b-against-open_rknpu2_lm_infer)
- [Ideas tried and closed](#ideas-tried-and-closed)

## W4A8 accuracy and the step tables

### How int4 runs on the RK3588

The RK3588 int4 mode is int4 x int4 into int16 partials (TRM: precision
code 6 in CNA_CONV_CON1, CORE_MISC_CFG and DPU_DATA_FORMAT; DPU
OUT_PRECISION 1 = int16). charsiu gets W4A8 from it the way
open_rknpu2_lm_infer does: each int8 activation row becomes two int4 rows,
hi = floor(a/16) and lo = (a mod 16) - 8, and the CPU recombines the
partials as `16*hi + lo + 8*wsum` per channel and K slice, which is exact for
any int8 value. Their code (happyme531/open_rknpu2_lm_infer and
rknpu2_matmul_open, AGPL-3.0) was read for ideas and register facts only;
nothing was copied. The register values follow from the TRM; the data
layouts (32 int4 values a 16-byte input atom, weights in groups of 64
kernels, value 2i in the high nibble, int16 out with C2 = 8) came from
reading their code and were confirmed on our stack by r479.

r479 (TaishanPi 4M, `tools/rk3588_w4_probe`): bit-exact against the CPU,
nibble order hh, K 128 and 1024, resident and streamed, no timeout. int16
output is exact; int32 output with int4 operands is not, so every K slice
must keep its partials inside int16. Decode shapes, M = 1, three cores,
median of 50, int8 against int4: 0.6B gate+up (K1024 N6144) 271 us against
132 us (2.05x), 0.6B down (K3072 N1024) 147 against 122 us (1.2x), 1.7B
gate+up (K2048 N12288) 910 against 550 us (1.65x). A 64-token chunk, K1024
N3072: int8 at 64 rows 202 us, int4 at 128 nibble rows 179 us, so int4 is
not slower for prompts.

`CHARSIU_NPU3588_W4=1` turns the int4 path on (the default rule is below).
What it does:

- An int4 tensor is accepted when its scale group equals the K slice
  (1024), when the whole row is one group and one slice, or, with
  `CHARSIU_NPU_W4_GROUP_TAIL=1`, when only the last group is short (needed
  for K that 1024 does not divide: Qwen3-4B's 2560 and 9728, gemma-3-1b's
  1152 and 6912). Rotation and `CHARSIU_NPU_OUT8` are refused for int4.
- Every (channel, slice) kernel is certified against int16 overflow
  (`rk3588_w4_bound_ok`) at pack time. A failing channel is packed as zero
  and recomputed on the CPU after each round; a tensor with more than one
  failing channel in 64 stays on the CPU whole, or is put on the int8 arm
  with `CHARSIU_NPU_INT8_LAYERS`. Qwen3-0.6B Q8_0 has no failing kernel at
  slice 1024 (desk scan; 5.3% fail at 2048), Qwen3-1.7B Q8_0 one channel of
  blk.2.ffn_up, Qwen3-4B Q8_0 455 of 2560 channels of blk.1.ffn_down.
- A group call that mixes widths runs as two rounds, one per width. On the
  shipped configs no group is mixed.
- Prefill is int4 as well (one copy of the weights), 64 tokens (128 nibble
  rows) a job. The CPU share of a decode call has its own int4 dot.
- Exactness: `tests/npu3588_w4_host.c` (in `make test`) checks every output
  bit-identical to npu_matvec over the model shapes, ragged N, K below a
  slice, short last groups, M up to 130, mixed groups, the async pair, 1
  and 3 cores, CPU share 0 and 0.35, and uncertified channels. Mutations
  (wsum factor 8 -> 7, no nibble swap, one vector lane, the CPU recompute
  skipped) are caught.

### Accuracy: the desk reference and the arms

Protocol for every ppl in this section: desk CPU reference of the RK3588
arithmetic (int4 codes per row and 1024 group, one fp32 step a group, int8
activation one scale a token):

    CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_KMAX=1024 CHARSIU_NO_WCACHE=1
    + CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024      (int4; w8a8 without)

charsiu_ppl, 512 tokens, on tests/corpus/long.txt, tests/corpus/long2.txt
and heldout3 (a held-out text from the RK3576 GPTQ work, not in the tree).
"Ratio" is the geometric mean of ppl / w8a8 over the three. MB/tok is the
weight bytes a decode token reads (int8 n*k + 4n, int4 n*k/2 +
4n*ceil(k/1024), tied head int4 unless named).

The knobs:

- **ACLIP**: the int4 step chosen per (row, group) by output error under
  calibration activations (`CHARSIU_NPU_W4_ACLIP=<table>`). The search does
  not depend on activation precision, so the RK3576 step tables of release
  aclip-1 apply unchanged: the table gives the search's logits to the last
  bit on W4A8 (0.6B long e5905c16fb94e07e both ways).
- **mixA**: `CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn` (eight bits for
  ffn_down in blocks 0-6 and the four attention matrices in 14-27).
- **rotR**: `CHARSIU_NPU_ROT=1024` (a block Hadamard over K on weights and
  activation) plus ACLIP on statistics recorded under the rotation
  (`CHARSIU_NPU_W4_ACLIP_ROT=1024`).

Qwen3-0.6B Q8_0 (0.6B: all int8 598 MB a token, all int4 300 MB):

| arm | long | long2 | heldout3 | ratio | MB/tok |
|---|---|---|---|---|---|
| w8a8 | 36.69 | 52.97 | 30.83 | 1.00 | 598 |
| int4 round-to-nearest (RTN) | 65.09 | 83.62 | 51.88 | 1.68 | 300 |
| GPTQ (`CHARSIU_W4_FILE`) | 53.95 | 70.50 | 39.28 | 1.36 | 300 |
| ACLIP | 44.76 | 66.55 | 39.74 | 1.26 | 300 |
| ACLIP, 0-27:ffn_down int8 | 42.09 | 58.46 | 39.02 | 1.17 | 344 |
| **ACLIP + mixA** | 40.21 | 57.55 | 36.39 | 1.12 | 355 |
| ACLIP, 0-27:ffn_down + 14-27:attn | 39.16 | 57.05 | 36.54 | 1.10 | 388 |
| ACLIP, attn + ffn_down everywhere | 38.01 | 56.03 | 35.09 | 1.07 | 432 |
| ACLIP, head int8 | 44.05 | 65.97 | 39.29 | 1.24 | 378 |
| rotR | 40.63 | 63.75 | 38.58 | 1.19 | 300 |
| rotR + mixA | 38.13 | 60.11 | 35.18 | 1.10 | 355 |

Logits fnv64 (long / long2 / heldout3): w8a8 cfca74b3e655c8ca /
7e87270baca2d08e / 30eef9016b9a032d; ACLIP e5905c16fb94e07e /
9861deafe04f53f0 / f65cfaca082d0679; ACLIP + mixA 353a7285287e4640 /
f23afee67055395f / f4aa31273bc7870f.

Screens on long only (one passage; differences under about 1 ppl are
noise): a finer ACLIP search is worse (45.35); smaller groups help (g256
43.64, g128 41.44) but a group below the K slice means more tasks on the
RK3588, and rotR at g1024 already beats ACLIP g128. One projection class at
int8 in every block: q 42.63, k 43.42, v 44.66, o 45.08, gate 43.81, up
43.89, down 42.09 (base 44.76). One block at int8: only L2 (42.29) and L7
(43.50) clearly help. On Qwen3-0.6B under ACLIP, layers 0-1 at int8 buy
nothing on long (44.79) and 2-3% on the other two corpora: the damage that
remains is spread, and by class it sits in ffn_down and attention.

Qwen3-1.7B Q8_0 (all int8 1723 MB, all int4 867 MB):

| arm | long | long2 | heldout3 | MB/tok |
|---|---|---|---|---|
| w8a8 | 23.54 | 35.61 | 23.47 | 1723 |
| RTN | 38.99 | 63.78 | 36.73 | 867 |
| ACLIP | 24.26 | 40.41 | 26.39 | 867 |
| ACLIP + mixA | 24.51 | 41.38 | 24.63 | 998 |
| rotR | 27.16 | 37.78 | **61.21** | 867 |

Rotation fails on 1.7B: rotR breaks heldout3 (61.21 against 26.39, bad from
the first 32 positions) while helping long2. A lever that more than doubles
ppl on one corpus is not usable, so rotation is off; the code (ROT, rotated
calibration, ACLIP_ROT) stays for a per-model decision. On 1.7B plain ACLIP
is within 3-13% of w8a8 at half the bytes, and mixA buys only heldout3, so
plain ACLIP is the 1.7B config and mixA a 0.6B one.

Desk chat (tests/chat_quality.sh, 15 prompts greedy and sampled, 128
tokens): 0.6B ACLIP + mixA 29/30 PASS, rotR + mixA 28/30 PASS (both misses
are "7 times 8" still counting inside the think block at 128 tokens).

### Board results and the default

r486 (TaishanPi 4M, 3 cores, w8 and w4 interleaved, 3 reps, same boot; W4 =
ACLIP table from release aclip-1, plus mixA on 0.6B):

| model | arm | decode 128 tok | prompt 127 tok | peak MB |
|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | w8a8 | 34.4-35.0 tok/s | 208-213 ms | 1283 |
| Qwen3-0.6B Q8_0 | W4A8 | 44.8-44.9 tok/s | 196-200 ms | 1054 |
| Qwen3-1.7B Q8_0 | w8a8 | 14.5-14.7 tok/s | 413-469 ms | 3493 |
| Qwen3-1.7B Q8_0 | W4A8 | 21.3-21.4 tok/s | 387-392 ms | 2693 |

These absolute rates belong to r486's rocket module. r572 (2026-12-14, another boot,
same model file and table) reads 0.6B W4A8 41.0 and w8a8 31.2 with the NPU's
interrupts pinned to cpu7, 34.2 and 27.6 with them roaming, and r486's own
binary 38 there. The difference is the rocket module, not the boot or the code
(r584, r585): r486 ran one that keeps the IOMMU domain attached between jobs,
r572 one with Igor Paunovic's DVFS only. Swapped within one boot, with r572's
binary, W4A8 decodes 40.45-40.82 tok/s on the DVFS-only module and 46.16-46.52
on the armbian/build#11860 build; kernel-preview-1's own module gives
46.34-46.90 (r587). Three boots of one module differ by 1-2%. On Qwen3-4B the
module is worth 2%. llama.cpp Q4_0 on the four A76 decodes 53.9 on r572's boot.

Every board ppl fnv64 (long.txt -n 300, token loop and --batch) equals the
desk: 0.6B w8 37.1589 / W4 39.9557 (9e8fca7176bf8426, +7.5%), 1.7B w8
21.6704 / W4 22.2311 (9d799f392c0b7a8a, +2.6%). chat_quality on W4: 0.6B
29/30, 1.7B 30/30, both PASS.

The decode CPU share under W4 is 0.15 (`CHARSIU_NPU3588_CPU_FRAC`; w8a8
keeps 0.35). r491, 0.6B W4: 0.25 gave 46.8-46.9 tok/s against 44.7-45.0 at
0.35; r508 then moved it to 0.15 on Qwen3-4B (9.45-9.49 tok/s against
8.82-9.04 at 0.25). 0.15 on the 0.6B and 1.7B has not been A/B'd on its own.

The default rule (src/llama.c, `charsiu_r88_w4_pick`; every branch in
tests/r88_w4_pick.c):

- `CHARSIU_NPU3588_W4=0` is w8a8 on any model, `=1` int4 on any model.
- Unset, an 8-bit or 16-bit gguf runs int4 only when it is a validated file
  (a board ppl hash and a chat check on that exact file, `model_defaults`)
  and its `<model>.gguf.aclip` validates: today Qwen3-0.6B Q8_0 (with mixA)
  and Qwen3-1.7B Q8_0 (table alone). Everything else runs w8a8.
- Unset, a 4-bit gguf (q4_0/q4_1) runs int4 on its published table or on its
  own calibration (next section), with layers 0-1 at int8.
- A caller's `CHARSIU_NPU_W4V`, `_W4_ACLIP`, `CHARSIU_W4_FILE`, or a group
  or K slice other than 1024 keeps w8a8. One stderr line says which weights
  run and why.

The weight cache with W4 on 1.7B is not validated on the board (the runs
used `CHARSIU_NO_WCACHE=1`; 0.6B's mix turns the cache off anyway).

## Self-made step tables

An int4 run on the NPU with no `<model>.gguf.aclip` beside the model looks
for `~/.cache/charsiu/aclip/<basename>.<md5>.aclip` and, if it is missing,
runs `charsiu_calibrate` once to make it (src/aclipcal.c).
`CHARSIU_ACLIP_SELFCAL=0` or `[npu] aclip_selfcal = no` keeps the plain
steps (on the RK3588, a 4-bit gguf then stays int8). A desk simulation never
calibrates, and `CHARSIU_NPU_W4_ACLIP=0` turns every table off.

Exactness: charsiu_calibrate is the release aclip-1 recipe (statistics from
tests/corpus/calib.txt on the CPU reference, A16, group 1024, `-n 400`, then
the search with MEAN=1). On Qwen3-0.6B Q4_0 its steps are byte-identical to
the published table (2348552 bytes); only the header note differs.
tests/host_selfcal.sh repeats the comparison and the ppl fnv64 on any model.
A self-made table for a Q8_0 file is not the published one: the published
Q8_0 tables were searched on statistics from the Q4_0 file of the same
model. Llama-3.2-1B Q8_0, long.txt 512, W4A8: self-made 25.08, published
25.28.

Time of the one-off calibration:

| model | desk, 3 threads | TaishanPi 3M (RK3576, r498) | TaishanPi 4M (RK3588, r531) |
|---|---|---|---|
| Qwen3-0.6B Q4_0 | 117 s | not measured | not measured |
| gemma-3-1b | 136 s (Q8_0) | 297 s | not measured |
| Llama-3.2-1B Q8_0 | 171 s | not measured | not measured |
| SmolLM2-1.7B Q4_0 | not measured | 513 s | 259 s |
| Phi-3.5-mini Q4_0 | not measured | 1111 s (then OOM on 4 GB) | 579 s |

The time estimate charsiu_calibrate prints still uses the constants at the
top of tools/charsiu_calibrate.c, which were set before these board runs.

### Which models run int4 on a self-made table

Desk, W4A8 reference, three corpora, chat_quality 15 prompts greedy and
sampled; the mix scales the 0.6B pattern to the layer count (Llama
`0-3:ffn_down,8-15:attn`, gemma `0-5:ffn_down,13-25:attn`):

| model | arm | long | long2 | heldout3 | ratio | chat |
|---|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | w8a8 | 20.44 | 31.74 | 18.89 | 1.00 | 30/30 |
| | W4 + table | 25.08 | 39.83 | 24.94 | 1.27 | 30/30 |
| | W4 + table + mix | 22.43 | 34.53 | 21.23 | 1.10 | 29/30 |
| | W4 RTN | 34.92 | | | 1.71 (long) | 28/30 |
| gemma-3-1b-it Q8_0 | w8a8 | 39.72 | 59.34 | 32.08 | 1.00 | 30/30 |
| | W4 + table | 54.10 | 92.92 | 43.64 | 1.43 | 26/30 FAIL |
| | W4 + table + mix | 50.54 | 76.45 | 39.77 | 1.27 | 24/30 FAIL |
| | W4 RTN | 108.22 | | | 2.72 (long) | 23/30 FAIL |

gemma's misses under W4 are wrong arithmetic ("7 times 8" is 42, "15 minus
6" is 15), not loops. Ppl does not separate the two models: gemma with the
mix and Llama without it both sit at 1.27, and only one passes chat. So an
8-bit file is never moved to int4 by a self-made table; it needs a board
validation of its own. Llama-3.2-1B Q8_0 with its table and the scaled mix
meets the desk bar (ratio under ~1.15, at most one chat miss over w8a8) and
has not had that board run.

A 4-bit gguf is different: its author already chose 4-bit weights, and in
int8 it reads twice the bytes the CPU reads from the q4_0 itself (r524:
gemma-3-1b Q4_0 decoded at 1.00x its CPU rate, SmolLM2-1.7B Q4_0 at 1.10x).
So on the RK3588 a 4-bit gguf runs int4 on its own table with layers 0-1 at
int8. Desk, charsiu_ppl_r88sim, wikitext-2 test, 400 tokens: gemma-3-1b-it
Q4_0 w8a8 39.35, W4A8 on its own table 50.90, with 0-1 at int8 47.53, plain
steps 104.24, the shipped form (short last groups, 0-1 int8) 48.81;
SmolLM2-1.7B Q4_0 w8a8 10.88, W4A8 table 14.63, with 0-1 14.27.

r531 (TaishanPi 4M, ~530-token prompt, greedy, 2 reps, A = int8 before, B =
int4 on its own table plus a context that keeps every weight on the NPU):

| model | prompt ms A -> B | decode tok/s A -> B | CPU decode | chat A / B |
|---|---|---|---|---|
| gemma-3-1b Q4_0 | 1245 -> 1260 | 21.12 -> 28.35 (1.34x) | not measured | 5/5 / 5/5 |
| SmolLM2-1.7B Q4_0 | 2240 -> 2398 | 14.14 -> 20.58 (1.46x) | 13.14 | 5/5 / 5/5 |
| Phi-3.5-mini Q4_0 | 65969 -> 4567 (14.4x) | 6.52 -> 9.83 (1.51x) | 6.57 | 5/5 / 5/5 |
| Qwen3-0.6B Q8_0 (control) | 1078 -> 1078 | 39.55 -> 39.63 | 28.64 | same text |
| Llama-3.2-1B Q8_0 (control) | 1226 -> 1232 | 20.74 -> 20.82 | 15.97 | same text |

Phi's A arm ran on the CPU (the default 4096 context did not fit the NPU);
the context fix alone, int8, gives 5530 ms and 6.44 tok/s.

On the RK3576 (int4 for every model, so no int8 fallback on the NPU), the
self-made table is what removes the loops. Desk, A16 reference, gemma-3-1b-it
Q8_0: plain steps 100.05 / 142.19 / 78.50 and chat 25/30 with 3 broken
replies (`533 533 533 ...`, a loop on days of the week); self-made table
53.08 / 93.18 / 42.74, 26/30 with 0 broken (the four misses are arithmetic).
On the board, the RK3576 zoo sweeps (r511, r522, r524) chat 5/5 greedy on
every NPU model, gemma-3-1b included.

## The prompt gap

### Qwen3-0.6B, 127 tokens

rknn-llm's published benchmark cites 199 ms for a 128-token prompt (not run
here). charsiu: r482 203-205 ms (w8a8, Q4_0 file, pipelined, 4 reps), r486
196-200 ms (W4A8, Q8_0 file).

Where a 127-token w8a8 prompt goes (r482, stage table of the unsplit,
unpipelined 128-row chunk, 209-210 ms, 1.64 ms a row): CPU attention 24.2%
(~50 ms); projections ~63% (q k v 15.3%, o 12.3%, gate+up 20.2%, down
15.5%); silu*up 4.9%, rope 4.2%, norms and residuals ~3%. The output head
already runs on the last row only.

The prompt pipeline (`CHARSIU_PREFILL_PIPE`, A/B halves, LAG 1) is worth
-10..-15 ms (r476, r482: nosplit 218-220, nopipe 218-222). After the
pipeline, B's attention is the exposed stage, so a faster attention kernel
passes through almost whole. The fused values tile
(`CHARSIU_ATTN_PV_FMA=1`, not exact: within 1e-5 of the exact kernel) is
on by default on the RK3588: r485, 127 tokens 196-199 ms against 203-209,
512 tokens -10%, 1023 -13%, 2049 -17%; ppl 41.41 -> 41.62 (+0.5%,
0bb7d85d54880312); chat 30/30 on 0.6B and 1.7B both ways (r488).

### Long prompts

Causal attention dominates as the prompt grows. r483b (0.6B Q8_0, w8a8, CPU
attention): 445 tokens 922 ms, 878 tokens 2529 ms, 1754 tokens 7969 ms,
3407 tokens 26.3 s (129 tok/s against ~625 at 127). r485: at 2049 tokens
attention is 77% of the prompt.

Long-prompt attention on the NPU (`CHARSIU_NPU3588_LATTN`, on from
`CHARSIU_NPU3588_LATTN_MIN` = 1024 positions; not exact, fp16): r493, 0.6B,
2049 tokens 10.6 s -> 6.2 s (1.7x), 3407 tokens 26.2 s -> 12.7 s (2.1x).
ppl at threshold 1024: 2048 positions 32.4912 -> 32.4940 (+0.01%), 3407
positions 28.1085 -> 28.2026 (+0.3%); chat PASS. The threshold itself, three interleaved reps
on the Q4_0 file in int8 (r493; before the fp16 KV cache and the fused attention
values were defaults):

| Prompt | CPU attention | NPU attention | ppl, CPU -> NPU |
|---|---:|---:|---:|
| 512 tokens | 1.11-1.13 s | the same (below 1024) | |
| 1023 tokens | 3.21-3.23 s | 2.83-2.87 s | |
| 2049 tokens | 10.6-10.8 s | **7.0-7.2 s** | 32.4912 -> 32.4940 (+0.01%) |
| 3407 tokens | 26.2-27.4 s | **13.0-13.1 s** | 28.1085 -> 28.2026 (+0.3%) |

The CPU softmax was then the
largest part of the arm; the 8-part pipelined softmax and sum (r506, r510)
took another 10-13% off a 3407-token 0.6B prompt (14.4 s -> 12.5 s in r510's
arms). Below 1024 positions the NPU arm does not help: Qwen3-4B at 512
tokens with the threshold at 512 or 256 is within noise of the CPU (r526).

### Qwen3-4B, 512 tokens

Board, W4A8 (the kit config of the Qwen3-4B section): 4.2-4.7 s (r519
4204-4305 ms, r526 4085-4607 ms, r547 pipelined 4502-4721 ms), 109-122 tok/s,
against open_rknpu2_lm_infer's cited pp512 of 191 tok/s (2.68 s; 222 tok/s
with their dual ubatch; their protocol is random tokens with no head on the
last row, ours real text with the head).

r547 (`tools/rk3588_prompt_split.sh`, 2 reps) splits it. Stage table: gate+up
36-37%, attention 20-22% (CPU, 2.05-2.08 ms a row), down 19%, q k v 11-13%,
o 7%. Inside the 1152 batched NPU rounds of the pipelined run: about 1.5 s
of host slice sums and dequant (1476-1579 ms), 1.1 s of exposed device wait
(1075-1101 ms), quantise 107 ms, pack 183-185 ms, and 1.42-1.45 s of CPU
stages hidden under the rounds. The host-side recombine is the largest
single item, then the wait.

Tried on this prompt (p4b2, after r526; every arm the same text hash
284c9bbe09aedcb4): gate and up joined in the int4 sum items
(`CHARSIU_NPU3588_JOIN`, exact, on by default) and 128-token int4 jobs
(`CHARSIU_NPU3588_W4_TOKENS`, off) are both neutral within +-5%. WikiText-2
on their protocol: 12.6236 on the board.

## Decode attention and long context

Decode slows with context because the attention reads the whole cache.
r483 (0.6B Q8_0, w8a8, CPU attention, fp32 cache): 35.7-36.1 tok/s at 14
tokens, 30.8 at 445, 26.1 at 878, 20.2 at 1754, 14.4 at 3407. The fp16 half
cache (`CHARSIU_KV16`, on by default, lossy) gives back +20% at 1754 and
+29% at 3407 (24.3 and 18.5-18.7 tok/s) for +200 / +380 MB; ppl +0.5..1.1%;
chat 29/30 and 30/30 (r489).

Qwen3-4B W4A8, the CPU kernel: the exact four-query kernel (one cache read
for the four q heads of a kv head) gave +4% at 512 and +15% at 3800 (r508,
5.80 -> 6.67-6.73 tok/s); with pooled decode sums and the 0.15 CPU share,
r519 reached 10.05-10.18 tok/s at 512 and 7.07-7.11 at 3800.

Decode attention on the NPU (`CHARSIU_NPU3588_DATTN`, not exact: q, k and the
probabilities go through fp16) is on by default from
`CHARSIU_NPU3588_DATTN_MIN` = 3072 positions, every kv head on the NPU,
1024-position key blocks (`CHARSIU_NPU3588_LATTN_KB`) and the fp16 mirror
appended by cache line (`CHARSIU_NPU3588_DATTN_DCC`).
`CHARSIU_NPU3588_DATTN=0` is the CPU kernel at every length.

How it got there, Qwen3-4B at 3800 tokens of history:

| arm | NPU attention a layer call | decode tok/s | round |
|---|---|---|---|
| CPU four-query kernel | ~1.31 ms | 7.07-7.17 | r519, r530 |
| all heads on the NPU, 512-position blocks | 1.39-1.46 ms | 6.89-7.06 | r519, r530 |
| half the heads NPU, half CPU (kv3/kv4/kv5) | | 6.29-6.55 | r519, r530 |
| all heads, 1024-position blocks | 1.18-1.22 ms | 7.46-7.52 | r530 |
| all heads, 1024 blocks, cache-line append | 1.08-1.10 ms | 7.53-7.70 | r530 |

The default, confirmed in one boot (r547, `tools/rk3588_dattn_confirm.sh`,
2 reps interleaved, -n 128): at 3800 tokens 7.76 / 7.63 tok/s with the NPU
attention against 7.23 / 7.13 with `CHARSIU_NPU3588_DATTN=0` (+7%); at 1001
tokens, below the threshold, both arms print the same text hash
(123c74be302870a0) at 9.58-9.69 tok/s. Below ~3000 positions the NPU arm
does not pay: r532 at ~1000 tokens 9.17 / 7.47 against 9.64 / 9.62, at ~2000
8.58 against 8.51-8.57.

The ppl gate (r532, r547 gate-4b): token loop past a prompt, WikiText-2 948
targets after a 1100-token prompt / p3800 900 targets after 2900, CPU
against NPU attention:

| model | WikiText-2 | p3800 |
|---|---|---|
| Qwen3-0.6B | 19.9652 -> 19.8454 (-0.6%) | 27.6090 -> 27.8496 (+0.9%) |
| Qwen3-1.7B | 14.9805 -> 15.0947 (+0.8%) | 21.7389 -> 22.1122 (+1.7%) |
| Qwen3-4B | 11.5770 -> 11.6182 (+0.36%) | 16.8830 -> 16.9724 (+0.53%) |

This is a different protocol from the 32 x 512 WikiText-2 number in the
next section, so the two are not comparable.

## Where a decode token goes, and who should do it

llama.cpp's Q4_0 on the four A76 decodes Qwen3-0.6B at 53.9 tok/s (r572).
charsiu's W4A8 does 41.0 on that rocket module and 46.2-46.5 on the one that
keeps the IOMMU attached (r585). This is what the logs say about the gap.
Rates marked "derived" are bytes over the stage's time.

Qwen3-0.6B Q8_0, W4A8 with mixA, 22.7 ms a token (r491: stage clocks on,
IOMMU kept attached, a CPU share of 0.35):

| stage | ms | MB read | GB/s, derived |
|---|---:|---:|---:|
| q k v | 4.65 | 88 | 18.9 |
| o | 2.96 | 44 | 14.9 |
| gate + up | 4.91 | 88 | 17.9 |
| down | 3.50 | 55 | 15.7 |
| the 28 layers' matrices | 16.0 | 275 | 17.2 |
| output head (NPU) | 2.98 | 78 | 26.3 |
| attention (CPU) | 2.71 | KV cache | |
| norms, rope, silu, residuals | 0.95 | | |

Inside the 112 layer rounds (r491 PROF; its averages mix in the prompt's
rounds): 21 us a round of prep, packing, cache maintenance and submits, 13 of
them the submits, before the CPU's rows start; the CPU's rows, 97 us a
round, 10.9 ms a token at 9.4 GB/s (derived); then 4-19 us of wait and ~15 us
of sums. On q k v the NPU had finished before the CPU's third was done.

What the memory gives: four A76 reading alone 26.2 GB/s (r508), the NPU's
three cores on the head 27-29 GB/s (r443, r491). THE TWO TOGETHER WERE NEVER
MEASURED. r462 and r577 say not to add them: a larger share made each CPU row
cheaper and the total no better, and on the 4B every share from 0 to 0.2 ties.
r576 saw both sides slow down when they overlap.

With 6.7 ms a token outside the layers' matrices, 53.9 tok/s needs those 275
MB at 23.2 GB/s against 17.2 now. The options, as ceilings, not results:

| option | what it can give on the 0.6B | |
|---|---|---|
| all of it int4 (300 MB a token) | 3.2 ms at today's rate | a quality change: 1.26 of w8a8's ppl against 1.12; not taken |
| fewer or cheaper submits | 2.4 ms if the whole 21 us went | the rounds are data dependences, q k v and gate + up are already one each; r491's levers gave 1% |
| another core split | nothing seen | the three cores have equal shares already; whole tiles a core were 22% fewer tasks and slower (charsiu 87ff426) |
| the head on the CPU | nothing | 78 MB at 26 GB/s is the NPU's 3 ms |
| speculation | 0-7% in chat (r477) | on already; its passes go to the NPU whatever decodes |
| the CPU's rows by a faster kernel, any share | down to 11 ms for the layers at the CPU's read rate, about 56 tok/s | `CHARSIU_NPU3588_W4_EO`, `_CPU_EARLY` |

The last is the only one that reaches llama.cpp, and it does so with most of
the matrix on the CPU: W4A8 is 355 MB a token where Q4_0 is 423, and both
are read by the same four cores. The CPU computes the NPU's own codes, so the
text and the logits hash are the same at any share, and prompts, speculation's
passes and the head stay on the NPU. Off until a board has timed it:

- `CHARSIU_NPU3588_W4_EO=1`: the int4 rows sixteen bytes at a time, the
  nibbles multiplied in place against the activation's even and odd columns.
  `tests/w4_rows.c` checks every slice length.
- `CHARSIU_NPU3588_CPU_EARLY=1`: the submits are the first item of the CPU's
  rows, so three threads do not wait through them.
- `CHARSIU_NPU3588_CPU_FRAC=1`: nothing is packed or submitted for a layer.

The other way to the CPU changes the text: decode from the gguf's own blocks
by the repacked kernels behind the NPU's prompt
(`CHARSIU_NPU3588_DECODE_CPU=1`), or no NPU at all (`--mode cpu`). r464 has
the first at 41.8 tok/s from a Q4_0 file before those kernels existed, and its
decode perplexity 1.0-2.5% lower than w8a8's from the same file.

`tools/rk3588_modes_kit.sh` (`make rk3588-modes-kit`) decides in one session:
the memory together, every share from 0 to 1, each knob alone, the four modes,
the gguf's own weights by the repacked kernels, prompt times and busy cores,
with its own llama-bench (Q4_0, the commit tools/ci_llama_bench.sh pins)
between them. Qwen3-1.7B
is in it because it stands differently: 21.2-21.4 tok/s (r486, r491) against
llama.cpp's 19.3 on another boot (r445).

Not measured: a stage table at the 0.15 share, or of the 1.7B; the 0.6B's
attention since the four-query kernel; CPU load in any mode; whether the
host codes' 4 KB pages cost the CPU's rows anything.

## The mode setting

One word over the knobs, the same through `charsiu --mode X`, `CHARSIU_MODE=X`
and `mode = X` under `[npu]`, for `charsiu serve` as for the rest
(src/mode.c; tests/mode_unit.c, tests/mode_front.sh, tests/serve_env.sh):

| mode | RK3588 | RK3576 | RK3566 / RK3568 |
|---|---|---|---|
| `auto` | nothing set: what charsiu does without a mode | the same | the same |
| `npu` | a CPU share of 0, the sums on one thread, workers asleep between jobs | as `auto` | runs as `both` with a Q8_0 file, as `cpu` with another |
| `both` | the share `auto` has, with `CHARSIU_NPU3588_W4_EO` and `_CPU_EARLY` | runs as `npu`: a CPU share was slower (r507) | as `npu` |
| `cpu` | the gguf's weights by src/cpukern.c, prompt and decode | the same | the same |

- The option wins over the variable, the variable over config.ini, and there
  `enable = no` over `mode`. A `CHARSIU_*` knob set by hand, or a line under
  `[extra]`, wins over the mode for what it controls.
- When another mode runs than the one asked for, one line on stderr says which
  and why. With no NPU device every mode is `cpu`.
- `npu` still leaves the CPU attention (up to the lengths where it goes to the
  NPU), norms, silu, rope, sampling, quantising the input, and the sums after
  each job; a thread waits on every job.
- `cpu` prints other text than the NPU modes: it multiplies the file's own
  weights. `npu`, `both` and `auto` print the same text as each other.

On the RK3576 (TaishanPi 3M, Qwen3-0.6B Q8_0, 2026-12-23, three interleaved
runs), auto, npu and both decode alike at 24.6-26.8 tok/s with dev's text and
keep 1.7-1.8 cores busy; cpu decodes 8.7-9.8 with 4.0. No RK3588 has run a mode.

WHICH CPU KERNEL. `cpu`, and decode under `CHARSIU_NPU3588_DECODE_CPU=1`, use
the repacked gguf kernels (cpukern). The CPU's share of a matrix the NPU has
the rest of uses `w4_dot_eo` on the NPU's codes, because cpukern's rows carry
the gguf's rounding (blocks of 32) and a matrix made of both would be neither
arm's text.

The two are equally fast, so nothing is lost by it. On one core of a GitHub
arm64 runner (a Neoverse, not a board), 400 MB of rows of 1024: w4_dot_eo 16.7
GB/s or 33.5 billion weights a second, cpukern's q4_0 14.7 GB/s or 26.1 (a q4_0
byte carries scales and is 1.78 weights). A whole Qwen3-0.6B token on four of
its cores takes 10.5-10.7 ms with the codes and 10.3-10.5 ms with the Q4_0 file.
llvm-mca puts the inner loops on a Cortex-A76 at 7.1 cycles for 64 weights and
16.5 for 128, about 10.8 and 9.3 GB/s a core at 2.4 GHz in the cache, where the
memory gives each of the four 6.5 (r508).

## Speed against llama.cpp and rknn-llm

Qwen3-0.6B by weights and kernel is in the [README](../README.md#rk3588-against-the-vendor).

In int8 (w8a8) on every model, forced for the Q4_0 files used here, which run int4 by
default since r531:

| Model (Q4_0 file) | Arm | Decode tok/s | 164-token prompt |
|---|---|---:|---:|
| Qwen3-0.6B | llama.cpp, CPU, Q4_0 | **56.1** | 0.56 s |
| | charsiu, NPU, w8a8 | 34.7 | **0.26 s** |
| Llama-3.2-1B | llama.cpp, CPU, Q4_0 | **30.0** | 1.02 s |
| | charsiu, NPU, w8a8 | 21.5 | **0.35 s** |
| Qwen3-1.7B | llama.cpp, CPU, Q4_0 | **19.3** | 1.69 s |
| | charsiu, NPU, w8a8 | 14.8 | **0.51 s** |

CPU governor `performance`. llama.cpp 648018d, 4 threads on the four A76
(`taskset -c 4-7`), `llama-bench -p 164 -n 64 -t 4 -r 3`, 2026-12-10 (r445).
charsiu (91f9b4c, 2026-12-12, r468): three cores, no taskset, a 164-token prompt
then 64 tokens, `--spec 0`, `-t 4`, medians of three from one boot, on a rocket
with Igor Paunovic's DVFS and the patch that keeps the IOMMU domain attached.
Without that patch int8 decode was about 8% slower on Qwen3-0.6B, 2.4% on
Llama-3.2-1B and 3.4% on Qwen3-1.7B (r447).

The NPU wins the prompt on every model (2.2x at 0.6B, 2.9x at 1B, 3.3x at 1.7B).
llama.cpp's Q4_0 decodes 1.3x to 1.6x faster than int8: int8 weights are twice
Q4_0's bytes.

Against Rockchip's published Qwen3-0.6B w8a8 row (32.9 tok/s, 128 tokens in 199
ms; cited, not run here) charsiu's int8 decode is about 5% ahead with the IOMMU
patch (34.7, r468) and about 5% behind without it (31.2, r572). 127 tokens take
201-204 ms (198-200 in a second check), 99% of the vendor's rate per token (r476,
with the patch), and 225-228 ms without it (r572).

On an RK3588 the NPU gives exactly the logits of charsiu's own CPU w8a8 path on
one, two and three cores (`CHARSIU_NPU3588_CORES`; the front door uses three).
AWQ stays on the CPU.

## int8 from a Q8_0 file or a Q4_0 file

charsiu requantises every gguf, so a Q4_0 file is rounded twice. In int8 on both
sides, perplexity on long.txt / a held-out passage (300 tokens, 200 for 1.7B;
r466):

| Model | Q4_0 file | Q8_0 file |
|---|---|---|
| Qwen3-0.6B | 45.1 / 79.3 | 37.2 / 61.4 |
| Llama-3.2-1B | 20.3 / 38.8 | 18.1 / 34.4 |
| Qwen3-1.7B | 22.6 / 54.9 | 21.2 / 49.1 |

The speed was the same and the Q8_0 file takes 0.3 to 0.75 GB more memory. A Q4_0
file runs int4 by default now, which is faster than int8 (1.34x to 1.51x on three
models, r531) and less accurate ([self-made step tables](#self-made-step-tables)).

## Speculation

On by default for greedy output, and the text is the same as without it
(`CHARSIU_NPU3588_SPEC=0` or `CHARSIU_SPEC=0` turns it off). It pays only when the
text repeats what is already in the context. In a chat turn, where Qwen3 thinks
first, it gives 0-7% on Qwen3-0.6B and nothing on Qwen3-1.7B, sampled or greedy
(r477). As a plain completion it gives 1.5x on the Q8_0 file. The 2.6x measured on
the Q4_0 file (r472) is that file's greedy text looping, which speculation copies.
The front door samples in a chat, so a chat does not speculate.
`CHARSIU_SPEC_SAMPLE=1` speculates under `--temp` too, with the same text as plain
sampling for the same seed (r477).

## Clocks and interrupts

- Mainline holds the RK3588 NPU at 200 MHz. Igor Paunovic's DVFS series (posted,
  not merged; in Armbian edge) adds the rates up to 1 GHz. Its `simple_ondemand`
  governor starts a prompt at 200 MHz, so charsiu raises the NPU's devfreq
  `min_freq` to the maximum while it holds the NPU and puts it back at exit: a
  third off the 0.6B prompt (r447). The file is root's;
  `61-charsiu-npu-devfreq.rules` gives it to group `render`.
- The NPU's three interrupts belong on one A76. Left to roam they cost int4 a
  sixth of decode on Qwen3-0.6B: 34.1-34.4 tok/s against 41.0, and int8 27.5-27.8
  against 31.2 (r572). `63-charsiu-npu-irq.rules` puts them on cpu7 when rocket
  binds. `charsiu doctor` checks where they are.
- `60-charsiu-cpu-dma-latency.rules` keeps the CPUs out of deep idle between NPU
  calls: 2-5% of decode (r574).
- The installer and the `.deb` install all of these.
- Weights are packed at load: about 0.7 s for 0.6B, 1.4 s for 1B, 2.1 s for 1.7B
  in int8 (r468).

## Qwen3-4B against open_rknpu2_lm_infer

open_rknpu2_lm_infer (github.com/happyme531/open_rknpu2_lm_infer) runs on the
vendor rknpu driver; charsiu runs on mainline rocket. Their model is
happyme531/Qwen3-4B-W4A8-Mixed-QQQ-Rot-RK3588, from Qwen/Qwen3-4B (the hybrid
thinking release): an offline Hadamard rotation of the residual stream and
value heads folded into the weights, QQQ per-channel symmetric W4,
per-token A8, seven W8 tensors (lm_head, ffn_down in layers 1, 6, 16, attn_v
in 24, 30, 32), calibrated on 128 x 512 tokens of WikiText-2 train. Their
clocks are pinned (CPU 2.4 GHz, NPU 1 GHz, DDR 2112 MHz), 4 threads.

Our file: unsloth/Qwen3-4B-GGUF Qwen3-4B-Q8_0.gguf (md5 9ddb0775...eb32,
4280405792 bytes), the same base model: qwen3, 36 layers, n_embd 2560, n_ff
9728, 32 heads, 8 KV heads, tied head.

Our W4A8 config (the board kit, `tools/rk3588_q4b.sh`; Qwen3-4B is not a
validated file, so a plain run is w8a8 and these knobs are set by name):

    CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024
    CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP_TAIL=1
    CHARSIU_NPU_W4_ACLIP=Qwen3-4B-Q8_0.gguf.aclip
    CHARSIU_NPU_INT8_LAYERS=1:ffn_down CHARSIU_NPU_ASPLIT=0

The step table is the release aclip-1 recipe on this file (253 tensors,
group 1024 with short last groups). blk.1.ffn_down goes to int8 because
455 of its channels fail int16 certification; every other tensor packs.
2042 MB a token against their 2252 MB (by their tensor list).
`CHARSIU_NPU_ASPLIT=0` matters: the int8 activation's outlier split, on by
default for files outside the validated table, costs this model 13-40% of
its prompt (r526).

### Side by side

| | rknn-llm 1.3.1 W8A8 (their table, cited) | open_rknpu2_lm_infer W4A8 (their table, cited) | charsiu W4A8 (board) |
|---|---|---|---|
| kernel / driver | vendor rknpu | vendor rknpu | mainline rocket |
| weights a token | ~4.0 GB | 2252 MB | 2042 MB |
| WikiText-2 ppl, their protocol | 12.8709 | 12.5913 | 12.6542 (r499), 12.6236 (r526, p4b2) |
| decode128 at 512 | 5.77 tok/s | 10.73 | 10.05-10.18 (r519) |
| decode128 at 3800 | 2.31 | 8.54 | 7.63 / 7.76 (r547) |
| pp512 | 105 tok/s | 191 (222 dual ubatch) | 109-122 (4.2-4.7 s) |

A later boot reads lower: 9.71-9.72 at 512, 7.28-7.29 at 3800, the prompt at
118-119 tok/s (r575, a rocket without the IOMMU patch).

The prompt gap is DRAM traffic. Each K slice of 1024 writes 4 bytes an output, so a
512-token prompt moves about 8.3 GB of partial sums from the NPU to the CPU, the
same order as the weights themselves. Overlapping the sums with the NPU hides the
wait and slows both by about as much (r576). The step table is not in a release,
so a plain `charsiu` on this file runs int8.

Where we stand: decode at 512 is 94-95% of their table, decode at 3800
89-91%, the 512-token prompt about 0.6x (see [the prompt
gap](#qwen3-4b-512-tokens)). Ahead of rknn-llm's table everywhere. ppl is
0.2-0.5% over theirs and 1.7-1.9% under rknn-llm's W8A8, with 10% fewer
weight bytes than theirs and a 120-token calibration text (no WikiText).
The 3800-token prompt itself takes 48-50 s (r547).

Protocols. ppl: wiki.test.raw tokenized whole with no BOS or template, the
first 32 independent 512-token windows, targets at positions 257..511 (8160
in all): `charsiu_ppl MODEL wiki.test.raw -c 512 --prefix 257 --windows 32
--batch`. charsiu's tokenization matches HF's on the first 16384 ids, and
llama-perplexity on the same targets and the same Q8_0 file gives 12.0102
(desk), so the protocol and text match. r499's 12.6542 is the kit's exact
arithmetic (c3b48a4b23a1da7d, equal to the desk); r526 ran the dev defaults
of that day and gave 12.6236 (41c07269a2989b5e); the 0.2% between the two
has not been split by knob. Speed: their pp is N random tokens with no head
on the last row, decode128 is 128 model calls after a 512 or 3800-token
history at context 8192, no sampling. Ours is `charsiu_run -n 128 -c 4096
-t 4 --spec 0 --ignore-eos` after the same lengths of WikiText-2 train text,
greedy, head included.

w8a8 on the 4B: the first kit (r499) was OOM-killed because the NPU path
kept a host copy of every staged weight beside the device copy. Under the
memory budget's release plan it loads (needs 6078 MB without host copies,
7301 MB available) and decodes at 5.97-6.07 tok/s at 512 and 4.23-4.28 at
3800 (r503, the defaults of that day; not re-measured since). W4A8 peaks at
4.2-5.6 GB as printed (r526).

Chat: chat_quality on the W4 arm 29/30, 0 broken (r499).

Desk accuracy by arm (protocol of the first section, plus GROUP_TAIL):

| arm | long | long2 | heldout3 | ratio | MB/tok |
|---|---|---|---|---|---|
| w8a8 | 23.25 | 28.20 | 18.84 | 1.000 | 4027 |
| ACLIP | 26.32 | 32.12 | 22.14 | 1.149 | 2029 |
| ACLIP + blk.1.ffn_down int8 (the board arm) | 25.34 | 32.96 | 22.83 | 1.156 | 2042 |
| ACLIP, head int8 | 26.07 | 31.88 | 22.08 | 1.141 | 2222 |
| ACLIP, 0-35:ffn_down int8 | 24.60 | 32.98 | 24.76 | 1.176 | 2474 |
| ACLIP, their W8 set | 26.46 | 33.78 | 23.31 | 1.190 | 2263 |

More eight-bit projections do not help this model on two of three corpora.
That is not a mixing bug: with every block tensor and the head at int8
inside a W4 run the logits equal the w8a8 arm's to the last bit. RTN to ACLIP
on long: 33.48 -> 26.32 (-21%).

## Ideas tried and closed

Each is closed by the round named; reopen only with a new mechanism.

Accuracy:

- Rotation (`CHARSIU_NPU_ROT`): +4..10% better on 0.6B, breaks 1.7B on
  heldout3 (desk, above). Off. `tests/host_rot.sh MODEL` fails if the
  rotation leaves the logits unchanged (an early version set the flag
  before a memset and rotated nothing).
- GPTQ for W4A8: worse than ACLIP on 0.6B (1.36 against 1.26, desk).
- A finer ACLIP search: worse (desk, long).
- Eight-bit projections on Qwen3-4B: no gain on two of three corpora (desk).
- Layers 0-1 at int8 on Qwen3-0.6B under ACLIP: nothing on long (desk). They
  do help the 4-bit gemma and SmolLM2 files, where they are the default.

int4 hardware:

- int32 output with int4 operands: not exact (r479). Slices stay at 1024 so
  partials fit int16.
- The W4 K-diagonal: -4% at 512 (r519), as the int8 one did (r447).
- int4 jobs of 128 tokens (`CHARSIU_NPU3588_W4_TOKENS`): neutral on the 4B
  prompt (p4b2); off.

Prompt:

- More than 128 rows an int8 job: corrupts on silicon (r448). A different
  input layout (CONV_CON1 GROUP_LINE_OFF, M up to 512 in their code) is a
  possible mechanism, not opened.
- fp16 NPU attention with a CPU softmax for prompts: slower and ppl +7%
  (r450). The long-prompt arm above replaced it from 1024 positions.
- WEIGHT_REUSE: exact, no gain (r453). DATA_REUSE is already on (r452).
- Chunk 160: loses (r456).
- NEON on the small stages: no visible gain (r474).
- Pipeline LAG 0..3: flat (r476).
- An uneven pipeline split (`CHARSIU_PREFILL_PIPE_SPLIT`): ties at 60/66%,
  6-8% slower at 72% (r485).
- Prompt workers kept on the A76s (`CHARSIU_PREFILL_WIDE=0`): ties (r485).
- -t 8 (little cores in the pool): +50-60% slower prompts (r510), decode
  0.36x / 0.50x (r516).
- Long-prompt NPU attention below 1024 positions: no gain at 512 (r526).
- The fast exp in the long-prompt softmax (FEXP): passes ppl and chat, 0-2%
  (r510); not worth a lossy default.
- Dual-ubatch prefill (their +12-16%): charsiu's prompt pipeline is the same
  idea and is on.

Decode:

- The three fixed-cost levers (USER_CLEAN, LEAN_HANDLES, EARLY_DONE): ~1% on
  0.6B W4, -2% on 1.7B W4 (r491).
- The runtime CPU-share controller: -4.5% on 1.7B decode, neutral on 0.6B
  (r516). The share is a constant.
- Decode attention split between NPU and CPU heads: loses to both pure arms
  (r515, r519, r530).
- Decode attention through the long-prompt path: -38% at 3800 (r508); the
  dedicated decode path above replaced it.
- Fused values in decode attention (DATTN_FMA): not exact, inside noise
  (r519).
- Per-shape autotuning with a cache (their tuner): charsiu's per-shape
  knobs tie on the board (layouts r440, WEIGHT_REUSE r453). Not opened;
  expected 0-5%.
