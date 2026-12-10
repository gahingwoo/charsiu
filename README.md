# charsiu

An open LLM runtime for the Rockchip RK3576 and RK3588 NPUs on a mainline
Linux kernel. It drives the NPU through the mainline `rocket` DRM-accel driver;
no vendor library is in the execution path.

| SoC | Channel | NPU weights | Kernel | Tested on |
|---|---|---|---|---|
| RK3576 | `stable` | int4, one scale per 1024 inputs | `rocket` with RK3576 support ([PATCH v18](https://lore.kernel.org/all/cover.1795478392.git.gahing@gahingwoo.com/), carried by Armbian edge) | ArmSoM CM5-IO, Radxa ROCK 4D, LCKFB TaishanPi 3M |
| RK3588 | `dev` | int8 (w8a8) | mainline `rocket`; full speed needs NPU DVFS (below) | LCKFB TaishanPi 4M |

The kernel and Mesa work is in
[linux-rk3576-npu](https://github.com/gahingwoo/linux-rk3576-npu). charsiu also
runs under Windows on Arm through
[woa-rk3576-npu](https://github.com/gahingwoo/woa-rk3576-npu).

## RK3576 against the vendor

ArmSoM CM5-IO, Qwen3-0.6B, the same token ids on both sides. The vendor is
rkllm v1.3.1 on its own kernel (Armbian vendor 6.1, rknpu 0.9.8) with its own
w4a16 model. charsiu runs the NPU at 594 MHz, the mainline clock.

| Time to first token, ms | 115 tok | 124 tok | 128 tok | 131 tok | 139 tok |
|---|---:|---:|---:|---:|---:|
| charsiu, 594 MHz | **405** | **441** | **443** | **459** | **462** |
| vendor, 600 MHz | 556 | 584 | 597 | 682 | 696 |
| vendor, 950 MHz (its maximum) | 510 | 494 | 502 | 564 | 585 |

| | Decode tok/s, speculation off | Peak memory |
|---|---:|---:|
| charsiu, 594 MHz | **27.0 - 28.0** | **0.73 GB** |
| vendor, 600 MHz | 18.2 - 18.8 | 1.12 GB |
| vendor, 950 MHz | 23.2 - 23.75 | 1.12 GB |

charsiu is the median of three runs (a79ff74, 2026-11-26), every run ahead of
the vendor at 950 MHz; the vendor rows are from another boot of the same board,
which drifts about 3% between boots. Speculative decoding is on by default on
the RK3576 and gives the same text as with it off.

## RK3588

On a TaishanPi 4M (Armbian edge 7.3.8, 2026-12-10) the NPU gives exactly the
logits of charsiu's own CPU w8a8 path on one, two and three cores
(`CHARSIU_NPU3588_CORES`; the front door uses three).

| Model (Q4_0 file) | Arm | Decode tok/s | 164-token prompt |
|---|---|---:|---:|
| Qwen3-0.6B | llama.cpp, CPU, Q4_0 | **56.1** | **0.56 s** |
| | charsiu, CPU, w8a8 | 20.6 | 3.3 s |
| | charsiu, NPU, w8a8 | 22.7 | 0.62 s |
| Llama-3.2-1B | llama.cpp, CPU, Q4_0 | **30.0** | 1.02 s |
| | charsiu, CPU, w8a8 | 15.4 | 7.5 s |
| | charsiu, NPU, w8a8 | 16.2 | **0.81 s** |
| Qwen3-1.7B | llama.cpp, CPU, Q4_0 | **19.3** | 1.69 s |
| | charsiu, CPU, w8a8 | 10.8 | 10.2 s |
| | charsiu, NPU, w8a8 | 11.3 | **1.09 s** |

One boot, CPU governor `performance`, every CPU arm 4 threads on the four A76
(`taskset -c 4-7`), the NPU on three cores with DVFS up to 1 GHz. charsiu: a
164-token prompt then 64 decoded tokens, `--spec 0`, NPU medians of three.
llama.cpp 648018d: `llama-bench -p 164 -n 64 -t 4 -r 3`.

llama.cpp's CPU Q4_0 path decodes 1.7x to 2.5x faster than charsiu's NPU: the
RK3588 NPU has no int4, so charsiu streams int8 weights, twice Q4_0's bytes.
The NPU wins the prompt from 1B up (1.3x at 1B, 1.55x at 1.7B). An earlier
version of this table ran the CPU under the `ondemand` governor, which
throttled the CPU arm 2-3x and overstated the NPU.

Mainline pins the RK3588 NPU at 200 MHz; the NPU rows need Igor Paunovic's
rocket DVFS series, posted but not merged. Weights are packed for the NPU at
load (about 4 s for 0.6B, 9 s for 1B, 13 s for 1.7B). int4, AWQ and
speculation stay on the CPU there.

## Quality (RK3576)

Perplexity on long.txt. The NPU's int4 costs quality against llama.cpp's q4_0
on the CPU; almost half of the loss is in the first two layers, which
`CHARSIU_NPU_INT8_LAYERS=0-1` keeps in int8 for 1-6% more prompt time and
4-10% less decode. It is off by default because it changes the text.

| Model | llama.cpp q4_0, CPU | charsiu NPU | charsiu NPU, `INT8_LAYERS=0-1` |
|---|---:|---:|---:|
| Qwen3-0.6B | 43.7 | 81.5 | 76.8 |
| Llama-3.2-1B | 18.0 | 33.3 | 22.6 |
| Qwen3-1.7B | 21.3 | 36.8 | 34.9 |

## Install

```
curl -fsSL https://raw.githubusercontent.com/gahingwoo/charsiu/stable/scripts/charsiu-install.sh | sh
```

It builds charsiu, checks the kernel can drive the NPU, fetches a model and
asks it something (`--dry-run` changes nothing).

| System | How |
|---|---|
| Armbian | `sudo apt install charsiu && charsiu pull` |
| Other arm64 Debian or Ubuntu | the `.deb` from the releases page |
| Switch channel | `charsiu update dev` or `charsiu update stable` |

`stable` is the runtime; `dev` adds RK3588, the board probes, the test corpora
and `charsiu_ppl`.

## Use

| Command | Does |
|---|---|
| `charsiu` | a conversation, or the guided setup on a new board |
| `charsiu "what is a bandgap"` | ask once |
| `charsiu --image FILE "..."` | ask about a picture |
| `charsiu pull`, `list`, `rm`, `show`, `ps`, `bench`, `doctor` | manage models and the board |
| `charsiu serve [--port N]` | an OpenAI and Anthropic compatible endpoint |
| `charsiu_whisper MODEL --transcribe --audio clip.wav` | speech to text |
| `charsiu_clip MODEL --image FILE --text "a cat" "a dog"` | match a picture to captions |

| Switch | Effect |
|---|---|
| `CHARSIU_NPU=0` | CPU only |
| `CHARSIU_SPEC=0` | speculation off |

It loads llama, qwen2, qwen3, gemma3, gemma4 and phi3 gguf files (smollm3 loads
but has never been run), llama.cpp `mmproj` files for vision and whisper.cpp
files for speech.

## Evidence

Every number a paper may cite, with how it was measured, is in
[docs/paper-evidence.md](docs/paper-evidence.md); the lab notebook is in the git
history (removed 2026-11-26).

## Name and licence

Char siu is Cantonese barbecue pork; [kiln](https://github.com/gahingwoo/kiln),
the harness that runs the vendor stack for comparison, is the oven.

GPL-2.0-or-later.
