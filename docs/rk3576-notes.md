# RK3576 notes

Measured on a TaishanPi 3M unless a line says otherwise.

## The CPU path against llama.cpp (2026-12-23)

The path a run without the NPU takes, and decode on an RK3566
([rk356x-notes.md](rk356x-notes.md)).

What was slow: gguf_matvec took one row at a time (four with SDOT on an
out-of-order core), so every 18-byte block paid a sum across lanes, a scalar
half conversion and a scalar float step, and four rows were four streams.
llama.cpp interleaves four rows (ggml-cpu/repack.cpp) and pays those once for
four. src/cpukern.c does the same with its own layout (src/cpukern.h: eight
blocks' scales in one line, the codes after them aligned to 64), for q4_0,
q8_0 and q6_K, with SDOT and without. The text does not move: the float step
is the old expression in the old order (tests/cpukern_exact.c, memcmp).

- A tensor is repacked on the pool once that pays: at a prompt of 16 tokens
  (q8_0: 24), or after 32 decoded ones (q8_0: 256), then a few tensors a
  token. Until then the file's layout and the old kernels run. The counts and
  the readings behind them are in src/cpukern.c (pay_rows). One the NPU takes
  is never asked for, and nothing is repacked when the memory plan already
  left something out.
- A prompt's rows go through the weights together, four activations a kernel;
  they went one row at a time and read every weight from memory for each.
- q, k and v (gate and up) are one pool job.
- CHARSIU_CPU_REPACK=0, CHARSIU_CPU_BATCH=0 and CHARSIU_CPU_GROUP=0 are the
  old behaviour of each.

TaishanPi 3M, four A72 (cpu4-7), 4 threads, Qwen3-0.6B, governor performance,
every arm started under 68 C, medians of 3 interleaved repeats, llama.cpp
de66854b3 built for armv8-a. Two jobs, separated by a semicolon: 128 tokens
decoded, the prompt still a row at a time; 64 tokens, the prompt batched.

| | Q4_0 decode at 127 | Q8_0 decode at 127 | Q4_0 prompt of 127 | Q8_0 prompt |
|---|---:|---:|---:|---:|
| dev 315aa75 | 15.7 | 10.1 | 23.3 | 15.3 |
| llama.cpp | 16.7; 17.4 | 9.6; 9.9 | 69.6; 70.4 | 54.7; 54.6 |
| cpukern | 18.2; 18.7 | 10.3; 10.6 | 28.9; 51.2 | 13.9; 37.8 |

All tok/s. From an empty context Q4_0 ties llama.cpp (18.95 against 18.91) and
Q8_0 is 2.7% ahead (10.55 against 10.27). The dev arm's mean clock was about 7%
under the others'. Four A72 read memory at 7.5 GB/s here and one kernel does
3.8 GB/s of q4_0 and 7.1 of q8_0 (1.7 and 3.6 before), so decode is at the
memory now and a faster kernel would not show. The prompt still loses.

THE NPU PATH DOES NOT CHANGE. A routed projection never reaches cpukern_get,
and nothing was repacked in these runs: Qwen3-0.6B Q8_0 at int4 with its step
table, 127 tokens then 128, four interleaved pairs in one boot, dev 25.7-26.6
tok/s and 509-528 ms, this branch 25.7-26.5 and 511-524, the same text.

Costs on the A72: repacking Q4_0 takes 0.26-0.31 s and Q8_0 0.63-0.88 s, once
a run. It was done at first use to begin with, and a one-token prompt went
from 0.1 to 0.75-1.0 s with Q8_0, which is why it waits until it pays. Peak
memory with everything repacked 366 -> 445 MB and 650 -> 802 MB.
The tables here were taken with everything repacked from the start
(CHARSIU_CPU_REPACK=2 is that).

Short prompts, dev 315aa75 against c02f68a, medians of three interleaved
repeats, prompt ms (Qwen3-0.6B on the CPU, 4 threads, the same text in every
pair):

| prompt | 3M Q4_0 | 3M Q8_0 | 1M Q4_0 | 1M Q8_0 |
|---|---:|---:|---:|---:|
| 1 token | 74 -> 73 | 107 -> 106 | 146 -> 146 | 191 -> 192 |
| 21 tokens | 1014 -> 627 | 1578 -> 1096 | 1933 -> 1003 | 2497 -> 1453 |
| 127 tokens | 5535 -> 2529 | 8439 -> 3454 | | |

Two larger files on the 3M's A72, the same text as dev: Llama-3.2-1B Q4_0, a
128-token prompt 11.8 -> 5.5 s and decode 8.14 -> 9.01 tok/s (three pairs);
Phi-3.5-mini Q4_0 on the 4 GB board, one pair, a 136-token prompt 62.6 -> 26.0
s with 1.89 GB repacked in 4.5 s and never less than 1.5 GB available.

## The prompt in `charsiu serve` (2026-12-23)

serve read a prompt a token at a time. It reads it in charsiu_run's chunks now
(src/prompt.c), from wherever the kept cache ends. Seconds from sending the
request to the first text, medians of three interleaved server starts at 2048
context, 610ac54 against f6e300a, with what scripts/charsiu-serve sets and
CHARSIU_WCACHE=0. The last columns are charsiu_run on the same bytes (its
prompt time alone, the first pass of a process). gemma-3-1b ran on a later day,
b4dcc7b (the same code), with the step table of md5
9d603993d6d8194bc92f625cba3a06a8.

| new tokens | Qwen3-0.6B Q8_0 | run | Llama-3.2-1B Q8_0 | run | gemma-3-1b Q4_0 | run |
|---|---:|---:|---:|---:|---:|---:|
| 14, 15: the first request | 4.95 -> 0.09 | 0.11 | 8.06 -> 0.11 | 0.11 | 6.96 -> 0.13 | 0.13 |
| 12 | 0.40 -> 0.08 | | 0.55 -> 0.10 | | 0.60 -> 0.11 | |
| 124 (gemma 121) | 4.40 -> 0.45 | 0.48 | 5.83 -> 0.61 | 0.61 | 6.18 -> 0.74 | 0.71 |
| 493, 492, 486 | 20.2 -> 2.61 | 2.61 | 24.0 -> 2.87 | 2.84 | 26.7 -> 2.96 | 2.92 |
| 25, a follow-up at 576 (568) | 1.26 -> 0.27 | | 1.30 -> 0.27 | | 1.66 -> 0.43 | |
| 119 (117), after the long one | 4.24 -> 0.43 | | 5.59 -> 0.54 | | 6.01 -> 0.65 | |

A long context, gemma-3-1b, one start each: 1356 new tokens 79.9 -> 9.15 s,
then 25 more 1.90 -> 0.65, 67 more 4.52 -> 1.08, 148 more 9.62 -> 1.43.

The first request also staged every tensor again: the warm-up freed the state
it had staged. Costs: a start 0.6 to 1.9 s longer, 3 to 13 MB at the peak, and a
client that hangs up is noticed after a chunk, not after 32 tokens.

THE TEXT IS NOT ALWAYS THE OLD ONE. A batch and the token loop round
differently on the NPU. Of the 15 new conversations above serve answered
charsiu_run's bytes in 14, and old serve those of charsiu_run with
CHARSIU_NO_BATCH_PREFILL=1 in all 15; old and new serve differ from each other
in 10. gemma answers "Paris" where it answered "Paris is the capital of France."
The one that is not charsiu_run's is gemma's 495 tokens: serve had kept the
first nine and cut the rest elsewhere, which is the likely reason and was not
tested. A follow-up can differ from both, its history having been decoded, not
read.

Perplexity, 499 positions, the same step tables. The mirror column is a batch
with CHARSIU_ATTN_NPU=1, which serve uses from 272 new tokens up:

| | token loop | batch | batch, mirror |
|---|---:|---:|---:|
| Qwen3-0.6B Q8_0, long.txt | 40.2159 | 40.1601 | 40.1390 |
| heldout3 | 35.6158 | 35.2816 | 35.1868 |
| gemma-3-1b Q4_0, long.txt | 61.9140 | 62.3011 | 61.8875 |
| heldout3 | 44.7543 | 44.9819 | 45.6127 |
| Llama-3.2-1B Q8_0, long.txt | 24.6216 | 24.5744 | 24.5433 |
| heldout3 | 22.0014 | 22.0537 | 22.0118 |

From -1.2% to +1.9%, both signs, the worst gemma's mirror on heldout3.

Two things one long prompt leaves behind in a server: its
attention mirror and its wide buffers. New tokens at the
position they end at, Qwen3-0.6B then Llama-3.2-1B, seconds:

| | fp16 mirror | CPU attention |
|---|---:|---:|
| 25 at 1339 | 1.03, 0.55 | 0.52, 0.46 |
| 68 at 1387 (64 at 1385) | 0.64, 0.79 | 1.18, 1.05 |
| 154 at 1536 (153 at 1526) | 1.38, 1.49 | 2.84, 2.28 |

serve asks for each prompt which to use, by rows times positions
(attn_npu_get). On the final build Qwen3-0.6B read 25 at 1420 in 0.52, 68 at
1468 in 0.71 and 154 at 1617 in 1.38. On gemma-3-1b the choice is worth less:
67 at 1448 took 1.08 with the mirror it chose and 1.03 without, 148 at 1591
1.43 and 1.74. charsiu_run's later turns keep the mirror as before. And up to
32 rows get buffers of their own (CHARSIU_NPU_SMALL_M=32): 12 rows 0.10 -> 0.075
and 0.14 -> 0.09 s. 64 made Llama's 1300-token prompt slower, 8.4 -> 9.8 s.

On the CPU ([npu] enable = no), one start each: 124 tokens 11.5 -> 3.1 s, 493
46.5 -> 11.0, the follow-up 2.5 -> 0.73.

Not measured on a board: the RK3588 and the RK356x.

## Which projections stay at eight bits

Default for the architectures llama and gemma3 (src/llama.c, R76_INT8_KV):
attn_k and attn_v at int8 in every layer, the rest int4. That is the scope of
the measurements, not a property of the architectures: qwen3 keeps its
validated settings or all int4, and qwen2, phi3, smollm3 and gemma4 were not
measured and stay all int4. `CHARSIU_NPU_INT8_LAYERS=` (empty) is all int4 on
any model.

TaishanPi 3M, 2026-12-23, evaluation texts long / heldout3 / wiki (300, 300
and 400 tokens, token loop), which chose nothing. "gguf" is the file on the
CPU; KL is to its logits.

| model | ppl gguf | ppl int4 | ppl default | KL int4 | KL default |
|---|---|---|---|---|---|
| SmolLM2-1.7B Q4_0 | 12.8 / 11.5 / 10.6 | 23.2 / 16.3 / 19.2 | 17.3 / 13.5 / 15.6 | 0.451 / 0.401 / 0.552 | 0.291 / 0.255 / 0.365 |
| gemma-3-1b Q4_0 | 43.9 / 39.2 / 47.4 | 54.6 / 51.1 / 51.8 | 52.9 / 48.7 / 50.0 | 0.462 / 0.367 / 0.485 | 0.425 / 0.342 / 0.428 |
| Llama-3.2-1B Q8_0 | 17.8 / 18.3 / 14.1 | 22.7 / 22.2 / 20.2 | 22.2 / 21.0 / 17.9 | 0.292 / 0.286 / 0.307 | 0.219 / 0.194 / 0.217 |
| Llama-3.2-1B Q4_0 | 19.8 / 20.8 / 17.4 | 22.2 / 23.3 / 22.3 | 21.0 / 22.8 / 21.5 | 0.159 / 0.177 / 0.174 | 0.114 / 0.141 / 0.137 |

The Llama Q4_0 file played no part in choosing the rule.

What it costs, same boot, interleaved, 3 or 4 runs an arm, --spec 0:

| model | weight bytes a token | decode | prompt |
|---|---|---|---|
| SmolLM2-1.7B Q4_0 | +12% | 14.77 -> 13.19 tok/s (-11%) | 4-12% slower |
| gemma-3-1b Q4_0 | +1.5% | 23.07 -> 21.95 (-5%) | 7-9% slower |
| Llama-3.2-1B Q8_0 | +2.7% | 22.10 -> 21.04 (-5%) | 4-6% slower |

Chat (tests/chat_quality.sh, 30 replies): gemma 26 -> 28 and SmolLM2 26 -> 28,
each from FAIL to PASS; Llama Q8_0 29 -> 30, PASS both ways. No broken reply
in any arm. The Llama Q4_0 file's chat was not run.

qwen3 is why the rule has a scope. k and v at eight bits, against all int4:
Qwen3-1.7B Q8_0 23.996 / 25.996 / 20.550 against 21.875 / 26.848 / 20.309, two
of three worse; Qwen3-0.6B Q8_0 42.8 / 35.7 / 29.8 against 44.2 / 37.9 / 30.3,
better, but its validated mix reads 38.8 / 34.7 / 28.6 (those three with the
outlier split on; the shipped default runs it off).

When memory is short, a context nobody chose is shortened before the eight bits
go (src/membudget.c, charsiu_mem_kv8). Without `-c`, charsiu_run takes the
largest context that keeps every weight on the NPU with k and v at eight bits,
if it is 2048 or more, or at least three quarters of what all int4 would get
(never under 1024). Otherwise, and whenever the caller gave a context (`-c`,
config.ini, charsiu_serve), the context stays as it is and k and v go to int4
first. A model's validated mix and a caller's `CHARSIU_NPU_INT8_LAYERS` are not
taken back. On an RK3576 with 3.5 GB available, SmolLM2-1.7B now runs at 3328
with them; it ran all int4 at 3584, and the chat check says 28/30 against 26/30
(the 28/30 was run with the projections named by hand).

The price is about n_embd / 12 tokens of context, whatever else the model is:
the eight bits add n_layer x n_embd x kv_dim bytes, and a token of context is
n_layer x kv_dim x 12 (the float KV and its fp16 copy). That is 171 tokens on
SmolLM2 and 256 at n_embd 3072, and rounding to 256 can add one step. 2048 is
what config.ini and charsiu_serve run by default. By the plan's arithmetic on
the shapes of the zoo's llama and gemma3 files (tests/mem_budget.c, no board),
three change with 3.5 GB available: SmolLM2-1.7B 3584 -> 3328, Llama-3.2-3B
3328 -> 3072 and gemma-3-4b 1280 -> 1024. With 7.3 GB none does. The chat and
perplexity of the last two were not measured with or without the eight bits.

What was tried and lost. Chosen on KL over 1024 tokens of calibration text
(all int4: SmolLM2 0.464, gemma 0.410, Llama Q8_0 0.347; k and v: 0.334, 0.371,
0.240):

- Layers 0-1: worse than int4 on SmolLM2 (0.496), little on gemma (0.398),
  0.174 on Llama, where layer 1 alone gives back 0.142.
- ffn_down everywhere: worse than int4 on SmolLM2 (0.512).
- k, v and attn_output: 0.321 on gemma, but its ppl is worse than k and v
  alone on all three texts.
- k, v and ffn_down in layers 0-1: 0.142 on Llama, 0.368 on gemma, and worse
  than k and v alone on SmolLM2 (0.368).
- attn_q: nothing on gemma or Llama.
- Ranking matrices by activation-weighted output error from the calibration
  statistics, best error a byte first: it does not find the damage. Its
  correlation with the measured gain of each layer is -0.22 on Llama and 0.48
  on gemma. Only measuring each call on the NPU would; not built.

SmolLM2 can buy more with more bytes: all attention 16.0 / 13.1 / 14.8 for
about 15% less decode, every layer 15.1 / 12.7 / 12.1 (speed not measured).

## Int4 codes by error feedback on the ACLIP step: works, not enough to ship

A solver (not in this tree) keeps ACLIP's step and chooses the codes against calibration
rows (CHARSIU_CALIB_ROWS): one Cholesky factor per 1024 inputs, each code
cancelling the error already made, then coordinate descent, with the covariance
shrunk halfway to ACLIP's own model (diagonal plus means; --rho 0.5). Same
bytes, same jobs. SmolLM2-1.7B Q4_0, TaishanPi 3M, about 3800 calibration
tokens from three texts, `charsiu_ppl --batch`. Default is k and v at eight
bits with the self-made step table; "new rows" is ACLIP's own rounding with
steps from the same 3800 tokens.

| text | default | new rows | solved codes |
|---|---|---|---|
| cal-c, KL to the CPU | 0.296 | 0.240 | 0.149 |
| cal-c | 22.54 | 22.33 | 20.74 |
| long | 17.27 | 17.20 | 16.64 |
| heldout3 | 13.61 | 14.75 | 13.91 |
| wiki | 16.79 | 16.64 | 16.33 |

The rule set before the first run was a geometric mean of 0.93 or less on the
three evaluation texts with none worse. It is 0.986 with heldout3 2% worse, so
it stops here. Against rounding on the same rows the codes win on every text
(0.964). cal-c was not fitted, but it and cal-b are by one author, so its gain
overstates what other text gets. The solve took 847 s on the board. Not
measured: other models, chat, speed, more or broader calibration text.

## Int4 without a step table (2026-12-25)

A model with no table beside it runs with `CHARSIU_NPU_W4_GROUP_FIT=1` (every
tensor's group is the widest divisor of its K) and
`CHARSIU_NPU_INT8_LAYERS=0-999:attn_k+attn_v+ffn_down`. Before, it made its own
table on the first run, which took minutes, and a small model could still loop.

Replies that loop, of 40 greedy questions, half of them Chinese, at most 110
tokens each (tests/ci_loops.py; the CPU in the NPU's
configuration, not a board). An arm passed with at most one more than the CPU,
fixed before the run:

| arm | Qwen2.5-1.5B | Qwen3-0.6B | Llama-3.2-1B | gemma-3-1b |
|---|---|---|---|---|
| the gguf on the CPU | 1 | 0 | 1 | 1 |
| plain int4 | 19 | 6 | 5 | 7 |
| **no table, the default** | **0** | **0** | **1** | **1** |
| own table, all int4 | 10 | 0 | 3 | 0 |
| own table, fitted groups | 3 | 0 | 3 | 0 |
| own table, ffn_down 0-6 at eight bits | 6 | 0 | 2 | 1 |
| own table, layers 0-1 at eight bits | 4 | 0 | 2 | 0 |
| own table, v at eight bits | 8 | 0 | 0 | 0 |
| own table, k and v at eight bits | 8 | 0 | 0 | 0 |

All four are Q4_0 files. Qwen2.5 is the only one a table does not help enough, so
qwen2 takes this default even with a table beside it. The others keep their
table, with k and v at eight bits on llama and gemma3. Only loops were counted;
in the few replies read, int4 got more facts wrong than the CPU did. A table
together with this mix was not tried.

Decode on a TaishanPi 3M (Windows port, not Linux): Qwen2.5-1.5B 12.4-12.6 tok/s
plain, 10.4-10.7 with this, about 6 on the CPU; Qwen3-0.6B Q4_0 23.8, 19.4 and
18.9. Llama and gemma were not timed.

`CHARSIU_ACLIP_SELFCAL=1` (`[npu] aclip_selfcal = yes`) makes and uses the
model's own table as before, and `CHARSIU_NPU_W4_ACLIP=0` is plain int4.

## Defaults that change the numbers

Each was measured on a board before it was turned on. A logits hash from before
one of them does not match one from after. The RK3588's own (attention on the
NPU, int4 weights) are in [rk3588-notes.md](rk3588-notes.md).

| Switch | Default | Measured |
|---|---|---|
| `CHARSIU_KV16=0`: fp32 KV cache for decode attention | an fp16 copy, on every chip | RK3576: decode +5% at 148 tokens and +16% at 520 on Qwen3-1.7B, the same text (r487). RK3588: +20% at 1754 and +29% at 3407 tokens, ppl +0.5..1.1%, chat 29/30 and 30/30 (r489) |
| `CHARSIU_ATTN_PV_FMA=0`: the exact two-rounding attention values | fused on the RK3576 and the RK3588, exact elsewhere | RK3576: decode +8% at 520 tokens on Qwen3-0.6B, chat 29/30 (r500), 30/30 on 1.7B (r490). RK3588: 4-5% off a 127-token prompt, 17% off a 2049-token one, chat 30/30 on both (r488) |
| `CHARSIU_CPU_HOLD=0`: leave the CPU clock to the governor | held at maximum on the RK3576 and the RK3588 while the NPU is open | exact; +2..8% decode (r487). As a user it needs `62-charsiu-cpufreq.rules`, which the installer and the `.deb` install |
| `CHARSIU_NPU_INT8_LAYERS=`: all int4 | Qwen3-0.6B Q8_0 with its step table: `0-6:ffn_down,14-27:attn`. llama and gemma3 with a table: k and v ([above](#which-projections-stay-at-eight-bits)). No table, or qwen2: k, v and ffn_down ([above](#int4-without-a-step-table-2026-12-25)) | Qwen3-0.6B: ppl -7..-14%, chat 30/30 against 26/30, decode -10% (r487) |

## What slows a measurement

- **Deep idle.** The CPUs may sleep between NPU calls unless charsiu can open
  `/dev/cpu_dma_latency` (`60-charsiu-cpu-dma-latency.rules`, group `render`).
  Without it decode lost 6% on a TaishanPi 3M and 19% on a CM5 (r458). charsiu
  says so at start.
- **The governor.** Switching the CPU governor resets Armbian's boot tuning of
  `ondemand` (`io_is_busy`, `up_threshold`, `sampling_down_factor`,
  `sampling_rate`) to the kernel's defaults, which are slower. Compare arms within
  one boot, interleaved.
- **Heat.** A TaishanPi 3M without its fan reached 86-88 C and throttled its big
  cores in most of a run. Thirty back-to-back runs went from about 26 to 18-22
  tok/s (r458).

## Image classification on the three chips

`charsiu vision` runs MobileNet through TensorFlow Lite's C library and Mesa's
Teflon delegate, which `charsiu pull mobilenet-v1` fetches with the model. The
delegate is built per SoC: upstream Mesa for the RK3588, branches of it for the
RK3576 and the RK3566/RK3568. Each file is checked against a sha256 in
`scripts/charsiu-get`. With no NPU, or with `--cpu`, TensorFlow Lite runs the
model on the CPU with XNNPACK. `--details` adds the libraries and how many
operations the NPU took.

A model uses the NPU only on a SoC where it was checked against the CPU on a board
(a table in `tools/charsiu_classify.c`, by sha256). `--npu-anyway` skips the table,
for testing. One picture, NPU against CPU:

| Model | SoC | Outputs | NPU | CPU |
|---|---|---|---:|---:|
| MobileNet V1 | RK3576 (r534) | top-5 the same | 5.0 ms | 18.0 ms |
| MobileNet V2 | RK3576 (r571) | top-1 the same, largest difference 3 of 255; 63 of 65 operations on the NPU | 6.4 ms | 14.8 ms |
| MobileNet V1 | RK3588 (r580) | top-1 the same | 3.9 ms | 9.6 ms |
| MobileNet V2 | RK3588 (r580) | top-1 the same | 4.9 ms | 7.1 ms |
| MobileNet V1 | RK3566 (r580) | 999 of 1001 outputs equal | 6.1 ms | 18.1 ms |

MobileNet V2 stays on the CPU on the RK3566/RK3568: its adds come out wrong on
that NPU.

`tools/vision_board.sh` puts the NPU against the CPU on one picture.
`tools/vision_runtime_build.sh` rebuilds the runtime from the commits it names.
Mesa and libdrm are MIT, TensorFlow Lite is Apache-2.0; the runtime carries their
licences in `LICENSES`.
