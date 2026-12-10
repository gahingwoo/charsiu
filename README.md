# charsiu

An open LLM runtime for the Rockchip RK3576 and RK3588 NPUs on a mainline
Linux kernel. It drives the NPU through the mainline `rocket` DRM-accel driver;
no vendor library is in the execution path.

## Against the vendor

ArmSoM CM5-IO, Qwen3-0.6B, the same token ids on both sides. The vendor is
rkllm v1.3.1 on its own kernel (Armbian vendor 6.1, rknpu 0.9.8) with its own
w4a16 model. charsiu runs the NPU at 594 MHz, the mainline clock. The vendor is
shown at 600 MHz and at 950 MHz, its maximum.

```
  time to first token, ms        115 tok  124 tok  128 tok  131 tok  139 tok
  charsiu        594 MHz           405      441      443      459      462
  vendor         600 MHz           556      584      597      682      696
  vendor         950 MHz           510      494      502      564      585

  decode, tok/s, speculation off
  charsiu        594 MHz         27.0 - 28.0
  vendor         600 MHz         18.2 - 18.8
  vendor         950 MHz         23.2 - 23.75

  peak memory    charsiu 0.73 GB, vendor 1.12 GB
```

charsiu is the median of three runs (a79ff74, 2026-11-26), every run ahead of
the vendor at 950 MHz; the vendor rows are from another boot of the same board,
which drifts about 3% between boots. Speculative decoding is on by default and
gives the same text as with it off.

## Quality

On the RK3576 the NPU runs int4 weights, one scale per 1024 inputs, and pays
for it in perplexity on long.txt against llama.cpp's q4_0 on the CPU
(Qwen3-0.6B 81.5 vs 43.7, Llama-3.2-1B 33.3 vs 18.0, Qwen3-1.7B 36.8 vs 21.3).
`CHARSIU_NPU_INT8_LAYERS=0-1` keeps the first two layers, almost half of the
loss, in int8 (76.8, 22.6, 34.9) for 1-6% more prompt time and 4-10% less
decode; it is off by default because it changes the text.

## Install

```
curl -fsSL https://raw.githubusercontent.com/gahingwoo/charsiu/stable/scripts/charsiu-install.sh | sh
```

It builds charsiu, checks the kernel can drive the NPU, fetches a model and
asks it something (`--dry-run` changes nothing). On Armbian, `sudo apt install
charsiu && charsiu pull`; on other arm64 Debian or Ubuntu, the `.deb` from the
releases page.

Two channels: `stable` is the runtime; `dev` adds RK3588, the board probes,
the test corpora and `charsiu_ppl`. `charsiu update dev|stable` switches.

## Use

```
charsiu                       a conversation, or the guided setup on a new board
charsiu "what is a bandgap"   ask once
charsiu --image FILE "..."    ask about a picture
charsiu pull | list | rm | show | ps | bench | doctor
charsiu serve [--port N]      an OpenAI and Anthropic compatible endpoint
charsiu_whisper MODEL --transcribe --audio clip.wav
charsiu_clip MODEL --image FILE --text "a cat" "a dog"
```

It loads llama, qwen2, qwen3, gemma3, gemma4 and phi3 gguf files (smollm3 loads
but has never been run), llama.cpp `mmproj` files for vision and whisper.cpp
files for speech. `CHARSIU_NPU=0` runs on the CPU only, `CHARSIU_SPEC=0` turns
speculation off.

## Requirements

RK3576 (tested on the ArmSoM CM5-IO, Radxa ROCK 4D and LCKFB TaishanPi 3M):
a kernel with RK3576 support in `rocket`. It is not in mainline yet; it is on
the list as
[PATCH v18](https://lore.kernel.org/all/cover.1795478392.git.gahing@gahingwoo.com/),
and Armbian's edge kernel carries it. The kernel and Mesa work is in
[linux-rk3576-npu](https://github.com/gahingwoo/linux-rk3576-npu). charsiu also
runs under Windows on Arm through
[woa-rk3576-npu](https://github.com/gahingwoo/woa-rk3576-npu).

## RK3588

RK3588 is supported on the `dev` channel, w8a8 only, on mainline `rocket`.
On a TaishanPi 4M (Armbian edge 7.3.8, 2026-12-10, medians of three) the NPU
gives the CPU's exact logits on one, two and three cores (`CHARSIU_NPU3588_CORES`; the front
door uses three):

```
  Qwen3-0.6B-Q4_0, w8a8, -n 64              decode tok/s   164-token prompt
  CPU, 4 x A76                                 11.0            6.8 s
  NPU, 3 cores, 200 MHz (mainline's clock)      9.6            1.0 s
  NPU, 3 cores, DVFS up to 1 GHz               18.6            0.8 s

  larger models, -n 32, 3 reps              decode tok/s   ~165-token prompt
  Llama-3.2-1B Q4_0      CPU                    4.9            22.5 s
                         NPU, DVFS             12.0             0.95 s
  Qwen3-1.7B Q4_0        CPU                    3.5            30.5 s
                         NPU, DVFS              8.3             1.27 s
```

Every model above gives the CPU's exact logits on the NPU. The bigger the
model, the bigger the NPU's lead: decode 2.4x and the prompt 24x at 1-1.7B.

Mainline pins the NPU clock at 200 MHz. The DVFS rows need Igor Paunovic's
rocket DVFS series, which is posted but not merged. Weights are packed for the
NPU at load, so loading takes longer (about 4 s for 0.6B, 9 s for 1B, 13 s for
1.7B). int4, AWQ and speculation stay on the CPU there. Checks and numbers:
[docs/rk3588-day-one.md](https://github.com/gahingwoo/charsiu/blob/dev/docs/rk3588-day-one.md).

## Evidence

Every number a paper may cite, with how it was measured, is in
[docs/paper-evidence.md](docs/paper-evidence.md); the lab notebook is in the git
history (removed 2026-11-26).

## Name and licence

Char siu is Cantonese barbecue pork; [kiln](https://github.com/gahingwoo/kiln),
the harness that runs the vendor stack for comparison, is the oven.

GPL-2.0-or-later.
