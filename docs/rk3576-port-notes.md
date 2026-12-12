# Which RK3588 performance work carries to the RK3576

2026-12-13, branch wf/port3576 (on wf/general 3778ada). Desk only: nothing
here has run on a board yet.

The RK3576 path is src/npudev.c + src/npuquant.c + src/llama.c (int4 codes,
fp16 activations, 2 cores, 16-bit task field, no simulator); the RK3588 path is
src/npu3588.c (w8a8 / W4A8, 3 cores, src/npu3588_sim.c on the desk).

## The RK3576 numbers the table is priced against

- Decode: Qwen3-0.6B Q8_0 + table + int8 mix 27.5-27.8 tok/s (r496), 30.2 at
  24 tokens (r501); Qwen3-1.7B 14.7 (r496). ATTN_PV_FMA +8% (r500).
- Decode hardware model (r487, 1.7B): a call is 99 us + 16.5 us a task +
  112.3 us a MB on the busier core; 24% of the hardware path is dispatch,
  76% bytes at 18.5 GB/s over both cores. Stage table: gate+up 31%, down 20%,
  qkv 15%, head 12%, attention 10%, o 9%.
- Prompt (r487, 1.7B, 148 rows): 6.96 ms a row; the NPU entry is 5.09 of it:
  read 3.02 (59%), fence 1.20, pack 0.74.
- Staging (r501): 0.6B 5.9 s, Llama-1B 10.5 s, 1.7B about 11.5 s, inside a
  fresh process's time to first token.
- The CPU: four A72 + four A53, ARMv8.0: no SDOT, no fp16 arithmetic.

## Ranked

Gain is an estimate for the RK3576 unless a round is cited. "Exists" means the
RK3576 path already has the mechanism; read the code named.

| # | RK3588 work (round, what it bought) | RK3576 today | Same hardware mechanism? | Expected RK3576 gain | Cost / risk | Verdict |
|---|---|---|---|---|---|---|
| 1 | rocket keeps the IOMMU domain attached (r446: tiny job 70 -> 38 us, 0.6B decode +9%) | not charsiu: rfc-send-attach 0001/0002, written ON the RK3576 (ROCK 4D, +4% decode); the 3M's Armbian edge kernel does not carry it (r470 tiny job 44-49 us) | yes, same rocket job path | decode +3..5% (0.6B more: ~113 calls a token at ~30 us) | a module build for the 3M, mainline-shaped; kernel = user's call | do first, on the board |
| 2 | prompt pipeline, half A on the NPU while half B's CPU stage runs (r463/r465: prompt -10..-15%) | partial: MM_PIPE (read d0 during hw d1), DEFER_READ (q/k/v, gate/up), r408 gather in the fence; no row-half pipeline | yes (async submit, two fds) | 1.7B prompt: the unhidden fence is 1.20 of 6.96 ms a row, so <= 17%, realistically 5-10% | high: async begin/end in npudev, a second output set per geometry (the whole-BO sync lesson), llama.c chunk split; exact by construction (rows do not depend on m, r471) but no RK3576 simulator, board-only | best prompt lever; next round's design work |
| 3 | CPU share of decode (r462: +3..6%; r491: 0.25 under W4) | exists: CHARSIU_NPU_CPU_FRAC (single and group paths), default 0; r371 ran it on one thread: -42% at 0.10 | the split is; the arithmetic is not (int4 x fp16 in fp32 on the CPU is not the NPU's sum, so text moves; the RK3588's int32 is exact) | A72 int4 ~0.5 GB/s a thread (r371: 16x the NPU a row), NPU 18.5 GB/s: balance near f = 0.1 on four threads, ideal +5..8% on the big calls; the RK3588 kept about a quarter of its ideal, so 0..3% | low for the pool (done here); two costs stay: a split tensor refuses the batched path (prompt a row at a time) and loses early done | IMPLEMENTED: pool + price line + probe; decide from the price |
| 4 | staging 5.7x (r467: memcpy group packer on the pool, NEON int8 quantise, NEON row decode) | eager staging exists (rk3576_stage_all), quant_rows is pooled; where the 6-11 s goes is not printed | the RK3588 packer is its own layout; the row decode is shared gguf.c | unknown until split; it is the largest single time a one-shot `charsiu run` pays | instrument first (exact) | IMPLEMENTED: the split line; the packer port waits on it |
| 5 | KDIAG, a K > 1024 decode row as one task (r446: +4% 0.6B) | one task per K slice (nmax 8192 already covers every channel) | the CBUF/surface rules differ (5120-entry fp16 surface, 16-bit task field) | per task is 16.5 us, 7% of the 1.7B hardware path: 2..4% | board register research, no simulator | later, with a probe |
| 6 | DATA_REUSE, CNA_CBUF_CON0 bit 12 (r452: prompt -4..-6%) | not set (job.c) | same CNA block, but the RK3576 deal puts consecutive tasks on different K slices, so few tasks share an input; only same-slice group members would | <= 3% of the prompt | job.c emit + deal ordering; garbage if the bit is not honoured; board only | later |
| 7 | narrower output (RK3588 int16 out: needed for int4 x int4 exactness, not a read saving) | the RK3576 read stays 4 bytes: the WIDE8 bundle has widths 1 and 4 only, one byte ppl 125 (closed 2026-09-08) | no fp16 out width found | if an fp16 out width existed: read bytes -1/3, about 1 ms a 1.7B row | register sweep; overflow bound per tensor (tools/out16_bound.c) | research only |
| 8 | (not an RK3588 feature) K slices summed on the NPU (DPU element-wise add of the previous slice) | the CPU sums 6 slices of down, 2 of gate/up | unknown on rocket RK3576 | the read is 59% of the prompt entry; down alone is 6 surfaces | RTL research | research only |
| 9 | decode on the CPU from the gguf blocks (r464: +29% 0.6B, -12% 1.7B, text changes) | not on the RK3576 | A72 has no SDOT (r464's 2.3x came from SDOT) | likely a loss | run llama-bench Q4_0 on the 3M (performance governor) before any claim | measure only |
| 10 | STREAM decode (r443: +15..25%) | exists in effect: one task covers up to nmax 8192 channels of a K slice; decode at 18.5 GB/s | - | none | - | exists |
| 11 | grouped rounds (several tensors a submit) | exists: charsiu_npu_matvec_group, up to 8 | - | none | - | exists |
| 12 | REGCACHE | exists: one register program per slice, emitted at staging | - | none | - | exists |
| 13 | FLAG_WAIT, early done, the r88-floor levers (r491: ~1%) | exists: CHARSIU_NPU_EARLY_DONE (+EARLY_BIG), LEAN_HANDLES, USER_CLEAN | - | none | - | exists |
| 14 | HOST_POOL, FUSE_DEQ (r451: prompt -4%) | exists: POOL_READ (auto threshold) and the scale applied inside the read (first-write) | - | none | - | exists |
| 15 | LEAN_SYNC, SIZED | exists: user cleans, per-geometry output buffers | - | none | - | exists |
| 16 | LATTN, long-prompt NPU attention (r493: 1.7-2.1x past 2k) | exists: CHARSIU_ATTN_NPU fp16, exact after the r494 surface fix | - | none | - | exists |
| 17 | ATTN_PV_FMA, KV16, CPU hold, chunk 160 | ported (r500 +8%, r487 +5..16%, r471 -7..-16%) | - | none | - | exists |
| 18 | pool workers on the fast cluster (r457) | measured: no effect on the RK3576 (r458 item 7) | - | none | - | refuted |
| 19 | NPU IRQ on a big core (r446) | measured: decode -1% on the RK3576 (r470) | - | none | - | refuted |
| 20 | NEON small stages (r474), SDOT kernels, NEON int8 quantise | no gain on the RK3588 (r474); no SDOT on A72; the A16 path quantises no activation | - | none | - | not applicable |
| 21 | WEIGHT_REUSE (r453) | - | - | saved nothing on the RK3588 | - | skip |
| 22 | fp16 attention on the NPU (r450: slower and +7% ppl on the RK3588) | the RK3576's own path, exact | - | - | - | n/a |

## What this branch implements

### 3. The CPU share on the pool, priced (opt-in; bits as before)

- src/cpurows.h: charsiu_cpu_rows_w4, npudev.c's cpu_rows moved verbatim
  (the inner loop diffs empty against the old body) and given a row range.
- src/npudev.c: cpu_rows_n cuts the share's rows (every member of a group in
  one row space) across the pool in items of 8 rows.
  CHARSIU_NPU_CPU_POOL=0 is the one-thread control. CHARSIU_NPU_CPU_FRAC_HEAD
  (default: CPU_FRAC, i.e. what it did before) sets the head's fraction
  separately, as the RK3588 does. Close prints the price:
  `CPU share (...): R rows in C calls, T ms, X us a row, Y us a call`.
- Default unchanged: CHARSIU_NPU_CPU_FRAC is unset, so no tensor has a share
  and none of this runs.
- Desk: tests/cpu_rows_pool.c (in `make test`): nine shapes (odd k, odd
  groups, ragged groups, the real K of 1024..6144), random range cuts and four
  real threads, memcmp equal to one whole-range call; the whole-range call
  within 1e-5 of a double reference. Watched failing on two mutants (a row
  result depending on r0; a scale off by 1e-4).
- Board: tests/board_cpu_share_3576.sh.

What it cannot fix and the probe will show: with a share, the batched path
refuses those tensors, so the prompt runs a row at a time; only decode counts
in that probe. If the share pays, the next step is staging every row on the
NPU and running decode on a prefix (a second register program per slice), so
the prompt keeps the batched path.

### 4. The staging split (exact, timers only)

npupool.c splits its staging clock three ways (quantise = npu_tensor_build,
pack and upload = charsiu_npu_add, prewarm), and rk3576_stage_all prints under
CHARSIU_DIAG:
`charsiu: rk3576 NPU staged: T ms (quantise Q, pack and upload A, prewarm P,
the rest R)`. The RK3588's 5.7x came from its line saying the pack was the
part worth porting; this line decides whether the RK3576's 6-11 s is the
quantiser (already on the pool) or the packer. It is printed only where a
device was opened, so the desk (no NPU) never reaches it; the desk run of the
host reference path is unchanged (Qwen3-0.6B Q8_0, CHARSIU_NPU=0
CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1, text produced, staging 2373 ms).

## Also found

The wf/q4b merge into wf/general (3778ada) dropped the `test:` line with its
conflict markers, so `make test` on wf/general did nothing and returned 0.
db9d753 puts it back (the dev side's list, a superset).

## Board (TaishanPi 3M)

From the desk, after `make build/charsiu_run.aarch64`:

    scp -O build/charsiu_run.aarch64 gahingwoo@<3M>:charsiu_run.port3576
    scp -O tests/board_cpu_share_3576.sh gahingwoo@<3M>:

On the board:

    sh ~/board_cpu_share_3576.sh ~/charsiu_run.port3576 /home/gahingwoo/zoo 2>&1 | tee ~/cpushare-3576.txt

About 25 runs of 128 tokens behind a 65 C cool gate. Read: decode tok/s per
arm against f0, the "us a row" of p06 against s06 (the pool's speed-up), the
text of p06 equal to s06, and refused-batched > 0 on every share arm. The
staging split (quantise, pack and upload, prewarm) is printed at the end from each model's f0 run.
