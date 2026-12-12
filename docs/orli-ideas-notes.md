# What transfers from open_rknpu2_lm_infer to charsiu's RK3588 backend

2026-12-12, branch wf/orli-ideas (off rk3588/llm 5e044c3). Desk only. Nothing
here has run on a board.

Sources read: happyme531/open_rknpu2_lm_infer at f5b5837 and
happyme531/rknpu2_matmul_open at 9535ae0. Both are AGPL-3.0. They were read
for ideas and hardware facts only. No code, table or constant was copied;
everything in this branch was written from the RK3588 TRM, registers.xml and
arithmetic. Both repos target the vendor rknpu driver.

Fact tags used below:
- **[ours]** confirmed on our side (TRM, registers.xml, or our own desk run).
- **[theirs]** read from their code, not verified by anything we have run.

## Does it really run W4A8 on the NPU? Yes, as W4A4 hardware plus a software split

The RK3588 int4 mode is int4 x int4. The TRM gives precision code 6 = int4
for CNA_CONV_CON1 IN/PROC_PRECISION, CORE_MISC_CFG PROC_PRECISION and
DPU_DATA_FORMAT IN/PROC_PRECISION, and DPU OUT_PRECISION 1 = int16 [ours].
So the hardware is W4A4, and the other agent's reading is right.

Their W4A8 is built on that mode. The README describes it as "Mixed-precision
Split-activation Decomposition". Each int8 activation row is packed as two
int4 rows. The high row is the top nibble, floor(a/16). The low row is the
bottom nibble XOR 8, which is (a mod 16) - 8. See
`rknpu2_matmul_open/src/rk_npu_w4a8_quant.cpp:115-116` (NEON) and `:122`
(scalar). The NPU runs int4 x int4 into int16 partials. The CPU then
recombines them as 16*hi + lo + 8*sum(w).

The identity is exact for any int8 value [ours: arithmetic, and the
simulator test]. So "their repo has no W4A8" is wrong: it exists as a
decomposition, and its cost is twice the activation rows. Decode is
bandwidth-bound, so that costs almost nothing there. In prefill it doubles
the MAC work, unless int4 MACs run at twice the int8 rate.

That rate is not known. Their doc QWEN3_W4A8_UTILIZATION reports 4.9
"effective T" inside the device window. If that counts logical int8 ops, the
physical int4 rate is above the 6 TOPS int8 peak, which would mean int4 is
about 2x int8 [theirs, inference]. ggml-rocket's 0.34x fp16 for resident int4
prefill points the other way. The board probe phase D measures it directly.

## (a) Idea by idea

### 1. W4A8: transfers, but accuracy blocks it on Qwen3-0.6B with plain round-to-nearest

How they feed int4 to the CNA. The register body is in
`rknpu2_matmul_open/src/rk_npu_i4_regs.cpp:26-48`. It is the int32-out
matmul program with these changes:
- CNA_CONV_CON1 = 0x360 (in and proc precision 6). [ours: TRM field table]
- CORE_MISC_CFG = 0x601 (proc 6, QD_EN). Precision field [ours]; QD_EN=1 [theirs].
- DPU_DATA_FORMAT = 0x38000006 (out int16, in/proc int4). [ours: TRM]
- WEIGHT_SIZE0/1 in bytes, so K*N/2 and K/2. [ours: TRM says bytes]
- CBUF_CON1 = rows * ceil(K/128). [ours: the TRM's "entries for one feature
  map row", consistent with the int8 count at K%128==0]

Data layouts:
- Input: 32 int4 values per 16-byte atom, NC1HWC2. [theirs]
- Weights: groups of 64 kernels, (N/64, K/32, 64, 16 bytes). [theirs]
- Value 2i sits in the high nibble. [theirs] A swap applied to both operands
  cancels in the dot product, so only a mixed order can be detected (the
  simulator shows this).
- Output: int16, C2 = 8. [theirs]

Limits:
- N per task <= 8128. Their comment says N=8192 "corrupts subsequent INT8
  jobs" (`rk_npu_i4_regs.cpp:11-13`). [theirs] charsiu streams at most 4096
  channels a task, so it stays clear of this.
- int16 partials. They certify each K tile per weight matrix: the bound
  holds for any int4 input, and a 480-wide K tile is always safe
  (`rk_npu_i4_bounds.cpp`, `rk_npu_i4_bounds.h:6`). [theirs; the bound
  itself is arithmetic, ours]

Transfer to rocket: yes. It is pure register programming, and rocket runs
any regcmd buffer. Implemented here as `rk3588_mm.w4` (see b).

Expected decode gain (inference, Qwen3-0.6B):
- Int8 bytes per token: 28 layers x 15.73M = 440 MB, plus the tied head
  151936 x 1024 = 156 MB, total 596 MB.
- At 34.7 tok/s that is 28.8 ms a token. Take about 4.5 ms of fixed
  per-round cost (112 rounds x ~40 us, r446). The remaining 24.3 ms moves
  596 MB, about 24.5 GB/s.
- W4 layers with an int8 head: 220 + 156 = 376 MB, 15.3 ms + 4.5 ms =
  19.8 ms, about 50 tok/s (+45%).
- Head in int4 as well: about 60 tok/s.
- This assumes int4 weights stream at the same byte rate as int8 (phase D
  measures it), and that the A76 CPU share moves to int4 rows too.

Accuracy, measured on the desk. The CPU reference with
CHARSIU_NPU_W4V=1 and no A16 computes exactly W4A8 arithmetic: int4 codes
per (row, group), int8 per-token activation, which is what the RK3588 would
compute with K slice = group. Results: long.txt, 512 tokens, ppl:

| model file | CPU (llama.cpp numerics) | w8a8 (today) | w4a8 g1024 | g512 | g256 | g128 | g1024 + L0-1 int8 | g256 + L0-1 int8 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4_0 | 43.40 | 44.22 | 96.94 | 93.89 | 69.01 | 63.84 | 84.52 | 69.70 |
| Qwen3-0.6B Q8_0 | 34.28 | 36.69 | 65.09 | 59.67 | 56.05 | 50.71 | 61.14 | 52.73 |
| Qwen3-1.7B Q4_0 | 24.41 | (still running when stopped) | | | | | | |

On 0.6B, plain round-to-nearest int4 costs +44% to +120% ppl over w8a8. The
RK3576 int4 config at ppl 81 broke chat on this model
(feedback-ppl-hides-a-broken-chat). **W4A8 must not ship on 0.6B without a
better quantiser.** The chat check was not run. 1.7B was unfinished.

Their accuracy comes from offline checkpoints (README:118-139): per-channel
symmetric W4, QQQ, a Hadamard rotation, and mixed W4/W8 per layer. charsiu
loads GGUF files, so the equivalents are:
- a load-time rotation;
- GPTQ (CHARSIU_W4_FILE, which exists for the RK3576);
- ACLIP (on another branch);
- INT8_LAYERS.

A load-time rotation knob was written (CHARSIU_NPU_ROT), but it came back
null: equal to the control to the last digit. A null arm means a bug, not a
result. It is not committed; the patch is parked at
`~/Desktop/charsiu-wf/orli-ideas-rot-unverified.patch`. The bug was not found
before time ran out. npu_matvec does run on that path, so the next check is
whether `t->rot` is actually set: add a stderr print in `npu_tensor_build`.

int16 certification on Qwen3-0.6B Q4_0, requantised to int4 by charsiu's
rule. 0 of 860160 (row, slice) kernels fail at slice 512, 0 of 430080 at
1024, and 5.3% fail at 2048 [ours, desk scan,
scratchpad `ana/w4bound_scan.py`]. So K slice 1024 needs no int32 output on
real weights. That is the same slice count as today's int8 path, so no
extra tasks.

### 2. Long-context attention: partly closed already, and what remains is bytes

They run decode attention as fp16 on the NPU, with the exponent from a DPU
lookup table (`rk_npu_attention_f16*.cpp`; docs
ATTENTION_Q1_DECODE_ROUTING_20261118).

charsiu closed NPU fp16 attention for prompts in r450: 0.6B prompt
355 -> 470 ms, and ppl +7.4%.

At 3800 tokens the fp16 KV for 0.6B is 3800 x 28 x 8 x 128 x 2 x 2 B =
436 MB a token, about as much as the weights. That makes decode KV-bandwidth
bound whichever unit computes it. Moving it to the NPU does not reduce the
bytes; int8 KV halves them (CHARSIU_KV_BITS quality probe, r404). Expected
gain from NPU attention at long context is unknown and possibly zero, which
is inference. Not opened.

### 3. Per-model autotuning with a cache: transfers, small expected gain

They search tile, layout, K tile, threads and pipeline per shape and cache
the result (`src/rk_npu_w4a8_tune*.cpp`, `rk_npu_autotune_cache.cpp`; README
"Tuning and inference setup").

charsiu has few knobs per shape, and board sweeps found ties or a few percent
(layouts h/w/wh tie, r440; WEIGHT_REUSE no gain, r453). Expected 0-5%, which
is inference. Low priority.

### 4. Dual-ubatch prefill: already in charsiu

Two ubatches are pipelined layer-wise, +12-16% on 4B
(DUAL_UBATCH_C7_SPEED_20261025, README:302-310). charsiu's prompt pipeline
(src/llama.c:10761, CHARSIU_PREFILL_PIPE, r463/r465) does the same thing:
A/B halves, LAG 1, -10..-15%. It is closed.

### 5. Other ideas

- **CPU tail after the NPU.** Their own doc (QWEN3_W4A8_UTILIZATION,
  FFN_DOWN_BOTTLENECK) finds the CPU reduce/dequant tail leaves the NPU idle
  for about 47% of a W4 call, and they pipeline pack and reduce against the
  NPU waves (I4Executor pipeline). charsiu already has FUSE_DEQ, the prompt
  pipeline and the CPU share.
- **Panel8 input layout.** CONV_CON1 bit 29 GROUP_LINE_OFF, input as
  [M/8, K/32, 8, 32], allows M up to 512 rows a task
  (`rk_npu_i4_regs.cpp:27`, `rk_npu_i4_layout.h`) [theirs]. This is a
  possible mechanism for charsiu's closed r448 finding that MMAX > 128
  corrupts: charsiu used the plain layout there. This is a lead, not opened.
- **Zero-copy.** charsiu already packs straight into mmapped rocket BOs.

## (b) Prototype and desk results

- `a7cc86d` rk3588: the int4 x int4 arm in the emitter and the simulator
  (`rk3588_mm.w4`, `w4_out32`, `w4_nib_lo`). New helpers:
  `rk3588_w4_pack_input`, `rk3588_w4_pack_weights`,
  `rk3588_w4_unpack_output`, `rk3588_w4_split`, `rk3588_w4_bound_ok`.
  The simulator reads the program from its own registers and refuses any
  int16 overflow. The int8 and fp16 streams are byte-identical to the base
  (rk3588_emit_dump, 8 shapes).
  `rk3588_emit_dump --w4 --stream --slack 1 --w 4 4 1024 1024` prints
  0x100c=0x360, 0x3010=0x601, 0x4010=0x38000006, 0x1044=32. These are the
  TRM-derived values, and they also match theirs.
- `2f852a5` tools/rk3588_w4_probe.c: one W4A8 matmul on rocket, exact
  against the CPU int32 sum. It includes the distinct-value and rotated
  reference checks, and timing. Also tests/rk3588_w4_probe_sim.sh in
  `make test`: 9 shapes PASS, the mixed nibble orders FAIL as they must,
  uncertifiable int16 is REFUSED, bad geometry is a usage error. Also
  tools/rk3588_w4_probe.sh (board run) and `make rk3588-w4-kit`.
- `make test` rc=0 on those two commits (read from the log).
- **Not done:** the backend integration in src/npu3588.c (entry packing at
  4 bits, 2x rows in q1 packing, per-slice int16 recombine plus per-group
  dequant, an int4 CPU share). It is deliberately waiting for phase A/B to
  confirm the layouts, and for a quantiser that keeps 0.6B usable.

## (c) Board run, TaishanPi 4M (RK3588, mainline, rocket)

1. On the desk, run `make rk3588-w4-kit`. This writes
   `~/Desktop/charsiu-rk3588-kit-w4` (the probe, rk3588_gemm_bench,
   run-w4-probe.sh, SHA256SUMS). The kit was not built in this session
   because the heavy queue was full. Then
   `scp -O -r` it to the 4M.
2. On the 4M: boot the DVFS dtb, and load rocket (the attach module is fine).
   Check that nothing else is using the NPU. The user's account needs write
   access to `/sys/class/devfreq/fdab0000.npu/min_freq`, or run as root.
3. `./run-w4-probe.sh 50 2>&1 | tee w4.txt`. The script stops itself on the
   first NPU timeout. After a timeout, nothing else should run on the NPU;
   a reboot is the user's decision.
4. Read the output by phase:
   - **A:** which nibble order passes (hh expected). If none passes, the
     layouts from their code are wrong on our stack, and everything stops.
   - **B:** whether `--out 32 --wdist max` is exact. If so, the accumulator
     is wider than 16 bits.
   - **C:** the backend's shapes all pass.
   - **D:** int4 GB/s against int8 GB/s at the same decode shapes, A B A B.
     For the 64-token chunk: int4 at 128 rows against int8 at 64 and at
     128 rows. That gives the int4 MAC rate, which decides prefill.
5. Bring back w4.txt plus the temperature lines (no fan). That is about
   10 minutes of board time.

## (d) Risks

- No int4 job has run on our stack. The nibble order, weight grouping,
  QD_EN and the output cube all come from their code [theirs]. The probe
  checks each one.
- A wrong int4 program could hang the NPU or the IOMMU and need a reboot.
  The script starts with a tiny task and stops at the first timeout.
- Accuracy is the real wall. On 0.6B, RTN W4A8 at any group size is
  +44..+120% ppl over w8a8, and no chat check was run. The rotation
  experiment is unverified (null arm, a bug).
- Prefill: 2x rows. If int4 MACs are not 2x int8 (ggml-rocket's 0.34x fp16
  hint), W4A8 prompts get slower. In that case use W4A8 for decode only and
  keep int8 for prefill, at the cost of two weight copies in memory.
- Their N=8192 corruption of later int8 jobs [theirs]. charsiu caps a task
  at 4096 channels.
- int16 partials at slice 2048 fail certification on 5.3% of 0.6B kernels.
  Keep the slice at 1024, or use int32 out if phase B allows it.
