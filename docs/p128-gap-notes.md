# p128: the 127-token prompt on the RK3588 (Qwen3-0.6B w8a8, TaishanPi 4M)

Status: desk notes from the board logs only. No new measurement, no code change.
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

## Board kit
tools/kit-p128/p128-stages.sh (in this worktree, branch wf/p128-gap).
Build: cd ~/Desktop/charsiu-wf/p128 && make build/charsiu_run build/charsiu_ppl
Copy: scp -O build/charsiu_run build/charsiu_ppl tools/kit-p128/p128-stages.sh
  to the 4M ~/kit-p128/, and cp ~/kit-even/long.txt ~/kit-p128/.
Run: sh ~/kit-p128/p128-stages.sh
Arms (one boot, interleaved, 4 reps, every knob named): def (PIPE=1 PIPE_ONE=96),
nosplit (PIPE=1 PIPE_ONE=0), nopipe (PIPE=0 PIPE_ONE=0), all with SIZED=1 LAG=1
CORES=3 W4V=0. Prints prompt ms and the text sha per run, then a CHARSIU_STAGES
table of the unsplit chunk (2 reps, read the second: first point is cold), the
device call/round/task counts, and charsiu_ppl -n 128 CHUNK=128 fnv64 per arm
(expected 7686f861a88c25c8, r476).
Nothing in the kit is a new binary arm: it is today's rk3588/llm (5e044c3).

## Exact next steps
1. Run the kit on the 4M. Read the stage table: replace the I lines above
   (attention, small stages, projections) with M.
2. If attention >= ~35 ms of the unsplit chunk: implement lever 1 (env, default
   off), desk-check with charsiu_ppl_r88sim fnv64 at -n 128 CHUNK=128 for h in
   {64, 72, 80, 88}, make test rc=0, then a board kit with arms
   PIPE_AT_PCT=50/56/62/68, 4 reps interleaved, text sha + fnv64.
3. If projections dominate (>130 ms): read the per-core task counts and the
   slowest core's share; lever 3, then lever 2.
