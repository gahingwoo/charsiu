# p128: the 127-token prompt on the RK3588 (Qwen3-0.6B w8a8, TaishanPi 4M)

Status: r482 measured the stage table (below, "r482"); r483 desk work added two
knobs and a board kit (section "r483"). The I lines in the first table are kept as
they were written, for the record of what was guessed; r482 replaces them.
Target: r476 default 201-204 ms for 127 tokens (4 reps, boot f66e9f63) against the
vendor's citation of 199 ms for 128 tokens (not run here).

## Budget of a 127-token prompt (labels: M = measured in a board log, I = inferred)

| line | ms | label and source |
|---|---|---|
| whole prompt, defaults (SIZED=1, PIPE_ONE=96, LAG 1) | 201-204 | M r476 |
| same, one chunk unsplit, buffers not sized (r476 "base") | 215-219 | M r476 |
| the 64+64 split under the pipeline (PIPE_ONE alone) | -10..-14 | M r476 (one 199-209 vs base) |
| SIZED alone | 0..-3 | M r476 (inside spread at 127 tok) |
| CPU attention, unsplit | ~45 | I: r456 says 24% of 315 ms at 164 tok = 76 ms; causal cost ~n^2, x(127/164)^2 = 0.60 -> 45 ms. Older build (pre r457 pool fix); a ceiling, not a reading |
| small CPU stages (rmsnorms, rope, residual, silu*up) | ~15-20 | I: r449 shares 8-9% of the prompt; r474 shows NEON on them gains nothing visible |
| output head, last row only | ~5.5 | I: one decode token's head is 5.5-5.8 ms (M r449 decode table); the prompt already runs the head on the LAST row only (llama.c batch_layers comment), so this lever is closed |
| NPU projections (qkv, o, gate+up, down) | ~140-150 | I = residual of the lines above. Per feedback-residual-is-not-a-measurement this is NOT a measurement; the kit below measures it |
| per-round floor inside that | ~9-15 | I: 28 layers x 4 rounds x 2 halves = 224 rounds + head; 39-69 us a round (M r446 tiny 3-core job, attach module) |
| weight bytes inside that | ~22 a pass, ~44 with the split | I: 28 x 15.7 M int8 = 440 MB a pass at ~20 GB/s (M r441-r444 bandwidth wall ~22 GB/s) |

Arithmetic check of the device line: 127 rows x 440 M MAC = 56 GMAC; at ~3 TMAC/s for
3 cores the ideal is ~19 ms, so ~145 ms would be ~13% of peak. That gap, if real, is
where the time is; if the kit shows the projections much smaller, the CPU side is.

What is NOT known and should be before any lever is coded: there is no stage table of
a ONE-chunk prompt at today's defaults (r449 and r456 are 164 tokens in 80-row
chunks, before NEON dequant, FUSE_DEQ, DATA_REUSE, the pool fix and the pipeline).
The kit's first job is that table.

## Closed roads (do not reopen)
- MMAX > 128 rows a job: corrupts on silicon (r448).
- fp16 NPU attention with CPU softmax: slower and ppl +7% (r450).
- WEIGHT_REUSE bit 13: exact, no gain (r453). DATA_REUSE already on (r452).
- Chunk 160: loses (r456). Even cut 128 is the default.
- NEON small stages: no visible gain (r474).
- Head on every row: already last row only.
- PIPE LAG 0/1/2/3: flat (r476).

## Levers, ranked, with arithmetic

1. Uneven pipeline split (desk change, small). Under PIPE_ONE the halves are
   h = ((n/2)+3)&~3 = 64 / 63 rows. Causal attention cost of rows 0..63 is ~64^2/2
   = 2048 units, rows 64..126 ~ 63x64 + 63^2/2 = 6016 units: half B's attention is
   ~3x half A's, so B's CPU stage is the one left exposed after every round.
   Equal attention needs h = n/sqrt(2) ~ 90; equal device rounds need h = 64; the
   optimum is between. With ~45 ms of attention split 25%/75% the exposed part is
   up to ~34 ms per layer-sum; moving h to ~76-84 rebalances to ~40-60%, a saving
   of order 5-10 ms (I, about 3-5%). Must clear r476's own spread (3-5 ms). Code:
   an env CHARSIU_PREFILL_PIPE_AT_PCT (default off) in pipe_split() in
   src/llama.c (~line 10890), h rounded to a multiple of 4, both halves <= mj.
   Exact by construction (pipe_split's comment: every row quantised alone,
   int32 sums exact at any row count) but still needs the text sha and fnv64.

2. One weight pass, attention overlap kept (desk change, larger). The split buys
   overlap at the price of a second pass: +~22 ms bytes and +112 rounds x
   39-69 us = +4-8 ms (I), and still nets -10..-14 ms (M). Overlapping the CPU
   attention of layer l with the NPU's qkv of layer l is not possible (data
   dependency), but the attention of the q heads can be split: start the o-proj
   job only after all heads, yet run attention for head groups as soon as q/k/v
   land per core (each core packs its own output channels, so q for core 0's
   channels lands without waiting for core 2). Upper bound of the saving: the
   second pass, ~26-30 ms (I), minus whatever overlap is lost. Needs the kit's
   stage table first.

3. Task slices per job (inspect before coding). r443 measured ~5-9 us a task
   slice; r437 ~13 us a task. A 128-row job with K sliced at 1024 on the 0.6B
   has qkv K=1024 (1 slice) and down K=3072 (3 slices). Print the task count of
   one 127-row prompt (the stage arm's "per core" line gives jobs/tasks); at
   e.g. 3000 tasks x 7 us = 21 ms of the ~145, cutting 30% of tasks would be ~6
   ms (I). Remember r435's lesson: the critical path (slowest core), not the
   task total.

## r482 (board, TaishanPi 4M, same boot, 4 reps) -- MEASURED
- end to end: def (pipeline, PIPE_ONE=96) 203-205 ms (rep 1 238, cold); nosplit
  218-220; nopipe 218-222. Text 8c021b6e and fnv64 7686f861a88c25c8 in every arm.
- unsplit, unpipelined 128-row chunk, 209-210 ms, 1.64 ms a row: attention 24.2%
  (~50 ms, CPU), q k v 15.3%, o 12.3%, gate+up 20.2%, down 15.5% (projections
  ~63%, ~133 ms), silu*up 4.9%, rope 4.2%, norms and residuals ~3%.
- the "0.58 ms a row in its wrapper" line is q k v + gate+up only (the two grouped
  calls time the wrapper; r88_rows does not), not a hidden gap.
- NPU 148.2 ms on the device over the whole stages run (127 prompt + 4 decode
  tokens, so not the prompt's alone), 6075 tasks, 565 jobs a core.
- r483b (other agent, Q8_0 file): 445 tok 922 ms, 878 tok 2529 ms, 1754 tok
  7969 ms. Superlinear: the CPU's causal attention is n^2 and dominates there.

## r483 (desk): two knobs, a model, a kit

### Lever 1: CHARSIU_PREFILL_PIPE_SPLIT=p (exact, default 0 = even)
The cut at p% of the chunk's rows, rounded to 4 (127 rows: p 60 -> 76, 66 -> 84,
72 -> 92). Desk charsiu_ppl_r88sim -n 128 CHUNK=128: fnv64 7686f861a88c25c8 for
default, 60, 66 and 72 (= r482's board fnv64).

Desk model, tools/kit-p128/split_model.py (pipe_layers' LAG 1 schedule fed the
r482 stage table). Two unknowns (phi: fixed part of a device round; eta: host
part of a round outside the overlap) against one calibration point (def 204 ms),
so it is run over a grid and only the pairs that reproduce 204 within 1 ms are
kept: 6 pairs, best h 64..92 (median 84), saving against the even split 0.0..2.5
ms. That is at or below r482's own spread (2 ms). The lever is cheap and exact
and the kit carries it, but the model does not predict a visible gain.
Why the notes' 5-10 ms estimate was wrong: making B smaller moves attention
into A's stage, which runs against B's down round, and the halves' rounds do not
shrink in proportion to their rows (the r476 pipeline gain, 15 ms of ~70 ms of
overlappable CPU, already says most of a round is not overlapped).

The same model says what DOES move the default: attention itself. With
attention at 0.85x the default falls ~7 ms (196-199), at 0.75x ~12 ms
(190-195): under LAG 1 B's attention is the exposed stage, so a faster kernel
passes through almost whole. At long prompts there is no overlap to hide it.

### Lever 2: the CPU prompt attention (attn_kv_units, src/llama.c)
Read, not guessed: it is NEON (4x5 fma score tiles, 4-row value tiles), on the
pool (units = kv head x 16-row block, largest first, chunks of one; for a
128-row chunk 64 units, balanced across 4 threads by construction), over the
fp32 cache (kv_bits 0, kc16 NULL unless CHARSIU_KV16=1). On the RK3588 the pool
is -t 4 with the caller pinned to an A76 and, during a prompt, the workers
widened to the whole process mask (pool_prefill), so up to 3 of them may run on
A55s. CHARSIU_PREFILL_WIDE=0 keeps them on the A76s; the kit times it (exact).

Arithmetic at 127 rows: 466 M products a pass for scores and the same for
values. Scores are fma (8 products a cycle on an A76's two 128-bit pipes);
values are a separate multiply and add, because exactness against the token
loop forbids fusing (4 products a cycle). Floor ~174 M cycles / 4 cores /
2.4 GHz = ~18 ms against ~50 measured: ~37% of peak.

CHARSIU_ATTN_PV_FMA=1 (OPT-IN, NOT EXACT): the values tile as fmla. Desk, one
thread, tests/attn_tile.c --bench: values -20% at 128 rows from 0 (0.24-0.26
-> 0.19-0.21 ms a row), -24..-30% at 128 rows from 896 and 1664; the kernel
-10..-22%. The desk core has 4 FP pipes, so the A76 (2) should gain more on
values; unmeasured until the kit runs. Within 1e-5 of the exact kernel on every
attn_tile case (45000 of 51570 cases moved, 0 past tolerance).
Desk ppl, charsiu_ppl_r88sim -n 128 CHUNK=128: 41.4100 -> 41.6190 (+0.5%),
fnv64 0bb7d85d54880312. One 127-position ppl cannot tell an ulp perturbation
amplified by the int8 activation rounding from a real loss; see the CPU -n 512
line below and the kit's chat check before quoting any number from it.
Desk CPU float path (CHARSIU_NPU=0, charsiu_ppl -n 512 CHUNK=128, long.txt, 511
positions): exact 43.3981 (fnv64 4fa18fa026e33ed9), fused 43.2897 (f171d50a93feb292),
-0.25%. Opposite sign to the r88sim line: the movement is perturbation, not a
systematic loss. Desk chat, CPU path, greedy, -n 96, three questions: two answers
byte-identical, the third ("why the sky is blue") diverges after ~60 tokens
inside the <think> block, both fluent and on topic. The arm is live on that path
(the third answer moved), so the identical two are not a null arm.

### Predicted board saving (I, from the desk model and the desk kernel ratio)
- lever 1 alone: 0..2.5 ms at 127 tokens (at or under the spread).
- PREFILL_WIDE=0: unknown sign; if the 3 widened workers sit on A55s during
  attention, up to the A76/A55 gap on those units; if not, nothing.
- PV_FMA at 127 tokens: values are ~55% of the kernel; if the A76 gains 25-50%
  on values (2 FP pipes, the fused form halves the operations), attention falls
  14-27%, and the model passes that almost whole through the pipeline:
  ~7-12 ms, 204 -> ~192-197 ms, against the vendor's cited 199.
- PV_FMA at long prompts: no pipeline to hide attention, and attention is most
  of a 1754-token prompt (r483b 7969 ms); a 14-27% cut of a kernel that is,
  say, 60-75% of the prompt is ~8-20%, i.e. ~0.7-1.6 s at 1754 tokens. The
  kit's 2049-token stage table measures the attention share instead of this
  guess.

## Board kit
r482 kit: tools/kit-p128/p128-stages.sh (done, log r482).
r483 kit: tools/kit-p128/p128-split.sh (+ tools/kit-p128/longcat.txt).
Build: cd ~/Desktop/charsiu-wf/p128 && make build/charsiu_run build/charsiu_ppl
Copy: scp -O build/charsiu_run build/charsiu_ppl tools/kit-p128/p128-split.sh
  tools/kit-p128/longcat.txt to the 4M ~/kit-p128/ (long.txt already there).
Run: sh ~/kit-p128/p128-split.sh > r483.txt 2>&1
Fixed knobs as r482 (W4V=0 CORES=3 SIZED=1 PIPE=1 PIPE_ONE=96 LAG=1, -t 4,
--spec 0, no taskset). Arms at 127 tokens, 4 reps interleaved: def, s60, s66,
s72 (PIPE_SPLIT), narrow (PREFILL_WIDE=0), fma, fma66; each names SPLIT, WIDE and
PV_FMA. Then a stage table of the unsplit chunk exact vs fused (attention ms a
row), ppl fnv64 per arm (exact arms 7686f861a88c25c8), a greedy chat check of
default vs fused (prints both texts where they differ), long prompts of 512 /
1023 / 2049 tokens (-c 2304) for def / narrow / fma, 3 reps, and a stage table
at 2049 tokens exact vs fused.

## Exact next steps
1. Run r483. Read reps 2-4. Exact arms must show text 8c021b6e and fnv64
   7686f861a88c25c8; s60/s66/s72 against def must clear def's own spread.
2. Read the fused stage table: attention ms a row exact vs fused is the A76's
   answer to the desk's -20%. If fused saves >= 10 ms at 127 tokens and the chat
   check reads well, PV_FMA is a candidate default for the RK3588 prompt only
   (it would need the chat-quality suite, not three questions).
3. narrow: if it wins, the widened prompt pool is costing the attention; the
   fix is a per-stage mask, not a global one (decode keeps its own).
4. Long arms: the 2049-token stage table gives the attention share there; that
   decides whether the next attention work (an exact A76-specific tile) is worth
   it.
