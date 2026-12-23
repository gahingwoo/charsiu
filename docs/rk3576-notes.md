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

A solver (branch int4/quant, tools/w4_solve.c, not merged) keeps ACLIP's step and chooses the codes against calibration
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

## Defaults that change the numbers

Each was measured on a board before it was turned on. A logits hash from before
one of them does not match one from after. The RK3588's own (attention on the
NPU, int4 weights) are in [rk3588-notes.md](rk3588-notes.md).

| Switch | Default | Measured |
|---|---|---|
| `CHARSIU_KV16=0`: fp32 KV cache for decode attention | an fp16 copy, on every chip | RK3576: decode +5% at 148 tokens and +16% at 520 on Qwen3-1.7B, the same text (r487). RK3588: +20% at 1754 and +29% at 3407 tokens, ppl +0.5..1.1%, chat 29/30 and 30/30 (r489) |
| `CHARSIU_ATTN_PV_FMA=0`: the exact two-rounding attention values | fused on the RK3576 and the RK3588, exact elsewhere | RK3576: decode +8% at 520 tokens on Qwen3-0.6B, chat 29/30 (r500), 30/30 on 1.7B (r490). RK3588: 4-5% off a 127-token prompt, 17% off a 2049-token one, chat 30/30 on both (r488) |
| `CHARSIU_CPU_HOLD=0`: leave the CPU clock to the governor | held at maximum on the RK3576 and the RK3588 while the NPU is open | exact; +2..8% decode (r487). As a user it needs `62-charsiu-cpufreq.rules`, which the installer and the `.deb` install |
| `CHARSIU_NPU_INT8_LAYERS=`: all int4 | Qwen3-0.6B Q8_0 with its step table: `0-6:ffn_down,14-27:attn`. llama and gemma3: k and v ([above](#which-projections-stay-at-eight-bits)) | Qwen3-0.6B: ppl -7..-14%, chat 30/30 against 26/30, decode -10% (r487) |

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
