# charsiu

One open LLM runtime for three generations of Rockchip NPU (RK3566/RK3568,
RK3576, RK3588), on the mainline Linux `rocket` driver. No vendor library is
in the execution path.

```
curl -fsSL https://raw.githubusercontent.com/gahingwoo/charsiu/stable/scripts/charsiu-install.sh | sh
```

On the RK3576, charsiu v0.2.0 on mainline at 594 MHz was faster than Rockchip's
own closed runtime (rkllm v1.3.1) on Rockchip's own kernel at its maximum NPU
clock, 950 MHz. ArmSoM CM5-IO, Qwen3-0.6B, the same token ids on both sides.
charsiu ran the Q4_0 file in all int4, which is not the file to chat with on this
chip ([details](#rk3576-against-the-vendor)):

| | charsiu | rkllm, 950 MHz |
|---|---:|---:|
| Time to first token, 128-token prompt | **443 ms** | 502 ms |
| Decode | **27.0 - 28.0 tok/s** | 23.2 - 23.75 tok/s |
| Peak memory | **0.73 GB** | 1.12 GB |

It also reads pictures, transcribes speech (Whisper), matches pictures to
captions (CLIP) and serves an OpenAI and Anthropic compatible endpoint. Its CPU
decode is ahead of llama.cpp's on the RK3576 and the RK3566
([RK3576](#rk3576-against-the-vendor), [RK3566](#rk3566--rk3568)). On the
RK3588, llama.cpp's Q4_0 on the four A76 decodes faster than charsiu: 53.9
tok/s on Qwen3-0.6B against 46.2-46.5 on a kernel that keeps the IOMMU attached
between jobs and 41.0 on one that does not. charsiu reads the prompt about twice
as fast ([details](#rk3588-against-the-vendor)). No RK3588 has run v0.4.0.

| SoC | Channel | NPU weights | Kernel | Tested on |
|---|---|---|---|---|
| RK3576 | `stable` | int4, one scale per 1024 inputs | `rocket` with RK3576 support ([PATCH v19](https://lore.kernel.org/all/cover.1797916149.git.gahing@gahingwoo.com/), not merged; Armbian edge carries the series) | ArmSoM CM5-IO, Radxa ROCK 4D, LCKFB TaishanPi 3M |
| RK3588 | `stable` | int4 (W4A8) for Qwen3-0.6B and Qwen3-1.7B Q8_0 with their step table and for any 4-bit (Q4_0/Q4_1) gguf on its own step table; int8 (w8a8) for every other model | mainline `rocket`; full speed needs NPU DVFS (below) | LCKFB TaishanPi 4M |
| RK3566 / RK3568 | `stable` | fp16 for the prompt; decode on the CPU | `rocket` with Midgy BALON's RK3568 series and the RK356x fixes ([PATCH v13](https://lore.kernel.org/all/20261222134433.120031-1-midgy971@gmail.com/), not merged; an earlier version with the fixes is carried by Armbian edge from 7.3.9 through [armbian/build#11860](https://github.com/armbian/build/pull/11860)); without them charsiu runs on the CPU | LCKFB TaishanPi 1M (RK3566) |

The kernel and Mesa work is in
[linux-rockchip-npu](https://github.com/gahingwoo/linux-rockchip-npu). charsiu also
runs under Windows on Arm through
[woa-rockchip-npu](https://github.com/gahingwoo/woa-rockchip-npu).

## Install

| Board | Kernel | Install |
|---|---|---|
| RK3576 on Armbian (ArmSoM CM5-IO, Radxa ROCK 4D, TaishanPi 3M) | Armbian edge | `sudo apt install charsiu`, or the installer |
| Other RK3576 boards | one with the RK3576 `rocket` series; the installer says how to get Armbian's edge kernel | the installer |
| RK3588 (TaishanPi 4M) | Armbian edge 7.3.9 or newer: Igor Paunovic's NPU DVFS series and the IOMMU patch | the same |
| RK3566 / RK3568 (TaishanPi 1M) | Armbian edge 7.3.9 or newer, with the NPU overlay on (below); any kernel for the CPU path | the same |

```
curl -fsSL https://raw.githubusercontent.com/gahingwoo/charsiu/stable/scripts/charsiu-install.sh | sh
```

### Armbian edge 7.3.9 and the TaishanPi 1M

[armbian/build#11860](https://github.com/armbian/build/pull/11860) was merged on
14 December, and Armbian's edge kernel carries it from 7.3.9 (package 26.11.9
in apt.armbian.com): the RK356x NPU, and for the RK3588 the rocket patch that
keeps the IOMMU attached between jobs. On a TaishanPi 1M the NPU is off in the
device tree until its overlay is on:

```
sudo apt update && sudo apt upgrade     # linux-image-edge-rockchip64 7.3.9 or newer
grep -q '^overlays=' /boot/armbianEnv.txt \
  && sudo sed -i '/^overlays=/ s/$/ npu/' /boot/armbianEnv.txt \
  || echo overlays=npu | sudo tee -a /boot/armbianEnv.txt
sudo reboot
```

`ls /dev/accel` then shows `accel0`. On a TaishanPi 1M, Armbian's 7.3.9 with
its own rocket.ko passes the same checks as kernel-preview-1 did (r588): the
vendor 1x1 convolution 200/200, runtime PM 20/20, MobileNet V1 through Teflon
with the CPU's top-5 (largest difference 2, 6.4 ms), and `charsiu vision`.
On Armbian the installer never installs a kernel by itself; on another system
without NPU support it offers Armbian's edge kernel and asks first.

kernel-preview-1's packages are numbered 27.02.0-trunk, above Armbian's
26.11.9, so `apt upgrade` keeps them. To move from it to Armbian's kernel:

```
sudo apt-mark unhold linux-image-edge-rockchip64 linux-dtb-edge-rockchip64
sudo apt install --allow-downgrades \
  linux-image-edge-rockchip64=26.11.9 linux-dtb-edge-rockchip64=26.11.9
sudo reboot
```

For an image that cannot move to 7.3.9,
[kernel-preview-1](https://github.com/gahingwoo/charsiu/releases/tag/kernel-preview-1)
(Armbian edge 7.3.8 with the same PR, built before the merge; r586) still
works, on an Armbian edge image for the board:

```
sha256sum -c SHA256SUMS
sudo dpkg -i linux-image-edge-rockchip64_*.deb linux-dtb-edge-rockchip64_*.deb
sudo apt-mark hold linux-image-edge-rockchip64 linux-dtb-edge-rockchip64
```

then the overlay step above on a TaishanPi 1M.

The installer builds charsiu, installs the udev rules, checks the kernel can
drive the NPU, fetches a model and asks it something (`--dry-run` changes
nothing). Anything that keeps charsiu off the NPU (no driver, a blacklisted
module, a user outside the `render` group, an RK3588 kernel without NPU DVFS)
is named with the command that fixes it. On another arm64 Debian or Ubuntu,
take the `.deb` from the releases page. Armbian's repository can be behind the
newest release: on 23 December 2026 it had v0.3.2.

Then take the Q8_0 file of your model where it helps. On an RK3576 that is
Qwen3-0.6B (`charsiu pull qwen3-0.6b-q8`): its Q4_0 file loops in a chat there.
On an RK3588 the Q8_0 file had lower perplexity on all three models measured
(r466). The Qwen3-0.6B and Qwen3-1.7B Q8_0 files run int4 weights there with the
step table `charsiu pull` fetches; other Q8_0 files run int8, and a 4-bit file
runs int4, which decodes faster (RK3588, below).

Three channels: `release` is the newest tagged release (vX.Y.Z), `stable` the
stable branch between releases, and `dev` adds the board probes, the test
corpora and `charsiu_ppl`. A fresh install takes `release` (v0.3.0 and later;
v0.2.0 predates the channel). An install from the installer switches with `charsiu update release`,
`charsiu update stable` or `charsiu update dev`; a package from Armbian updates through apt, and one from the releases
page by installing the next `.deb`.

## Use

| Command | Does |
|---|---|
| `charsiu` | the home screen (chat, models, settings, doctor), or the guided setup on a new board |
| `charsiu chat` | a conversation; `/new` starts over, `/quit` leaves and Ctrl-C stops a reply |
| `charsiu "what is a bandgap"` | ask once |
| `charsiu --image FILE "..."` | ask about a picture |
| `charsiu pull`, `list`, `rm`, `show`, `ps`, `bench`, `doctor` | manage models and the board |
| `charsiu serve [--port N]` | an OpenAI and Anthropic compatible endpoint |
| `charsiu_whisper MODEL --transcribe --audio clip.wav` | speech to text |
| `charsiu_clip MODEL --image FILE --text "a cat" "a dog"` | match a picture to captions |
| `charsiu vision FILE [--cpu] [--top N]` | name what is in a picture (MobileNet, 1000 classes) |

| Switch | Effect |
|---|---|
| `CHARSIU_NPU=0` | CPU only |
| `CHARSIU_SPEC=0` | speculation off (default: on, for greedy output only; a chat samples, so it does not speculate) |
| `CHARSIU_NPU3588_W4=0` / `=1` | RK3588: int8 weights (w8a8) / int4 weights (W4A8) on any model (default: int4 for Qwen3-0.6B and Qwen3-1.7B Q8_0 with their step table and for 4-bit ggufs on their own step table) |
| `CHARSIU_KV16=0` | fp32 KV cache for decode attention (default: an fp16 copy) |
| `CHARSIU_ATTN_PV_FMA=0` / `=1` | the exact two-rounding / the fused prompt attention values (default: fused on the RK3576 and RK3588, exact elsewhere) |
| `CHARSIU_NPU3588_LATTN=0` | RK3588: prompt attention on the CPU at any length (default: on the NPU once the context reaches 1024 tokens, `CHARSIU_NPU3588_LATTN_MIN`) |
| `CHARSIU_NPU3588_DATTN=0` | RK3588: decode attention on the CPU at any length (default: on the NPU from 3072 positions, `CHARSIU_NPU3588_DATTN_MIN`) |
| `CHARSIU_NPU356X=0` | RK3566/RK3568: the prompt on the CPU too |
| `CHARSIU_CPU_HOLD=0` | leave the CPU clock to the governor (default, RK3576 and RK3588: held at max while the NPU is open) |
| `CHARSIU_NPU_INT8_LAYERS=` | all int4 (default on the RK3576: eight bits in `attn_k` and `attn_v` on llama and gemma3 models; in `ffn_down` 0-6 and attention 14-27 on Qwen3-0.6B Q8_0 with its table; all int4 elsewhere) |

Defaults that changed the numbers, each measured on a board before it was
turned on (2026-12-12): the fp16 KV cache gives the same text on the RK3576 at
148 and 520 tokens and +5..16% decode, and on the RK3588 +20..29% decode at
1754-3407 tokens for +0.5..1.1% ppl, chat 29/30 and 30/30 (r489); the fused
attention values take 4-5% off a 127-token prompt and 17% off a 2049-token one
on the RK3588, chat 30/30 on 0.6B and 1.7B (r488), and on the RK3576 give +8%
decode at 520 tokens on 0.6B, chat 29/30 (r500); the CPU clock hold is exact
and +2..8% decode (r487); the RK3588's NPU attention for long prompts
(below) halves a 3407-token prompt for +0.3% ppl (r493); on the RK3576 Qwen3-0.6B Q8_0 with its table keeps
eight bits in `ffn_down` of blocks 0-6 and attention of blocks 14-27, ppl -7..-14%, chat 30/30 against
26/30, decode -10% (r487); the RK3588's NPU decode attention from 3072
positions gives Qwen3-4B 7.63-7.76 tok/s at 3800 tokens against 7.13-7.23 on
the CPU, the same text below 3072, ppl +0.4..0.5% on 4B and up to +1.7% on
1.7B (r547, 2026-12-13). The clock hold needs
`62-charsiu-cpufreq.rules` (installed with charsiu) when not run as root;
without it the governor keeps the clock. Tables below that predate these name
their date and round.

`charsiu serve` answers on port 11434 (ollama's), one request at a time. It
reads `messages`, `system`, `stream`, `max_tokens`, `temperature`, `top_p`,
`seed` and `stop`, and ignores the rest; `charsiu serve --help` has the list.
It feeds the prompt one token at a time and does not speculate, so a long
prompt is slower than in `charsiu`. Speculation matters little there: in a
chat turn it gives 0-7% (r477, below).

It loads llama, qwen2, qwen3, gemma3, gemma4 and phi3 gguf files (smollm3 loads
but has never been run), llama.cpp `mmproj` files for vision and whisper.cpp
files for speech.

## Image classification (`charsiu vision`)

`charsiu pull mobilenet-v1` fetches MobileNet V1 (TensorFlow's int8 model, from
its own archive) and the runtime: TensorFlow Lite's C library and Mesa's Teflon
delegate built for this SoC (RK3588: upstream Mesa; RK3576 and RK3566/RK3568:
branches of it), each file checked against a sha256 in `scripts/charsiu-get`.
`charsiu vision photo.jpg` prints the top five classes and one line saying
whether it ran on the NPU, how long a picture took, and, when it was the CPU,
why; `--details` adds the libraries, how many operations the NPU took and what
the libraries printed. With no NPU (or `--cpu`) TensorFlow Lite runs it on the
CPU with XNNPACK. A model uses the NPU only on a SoC where it has been checked
against the CPU on a board (a table in `tools/charsiu_classify.c`, by sha256):
MobileNet V1 on the RK3576 (r534: top-5 identical, 5.0 ms against 18.0 ms on
the CPU) and MobileNet V2 on the RK3576 (r571: top-1 identical, largest output
difference 3 of 255, 6.4 ms against 14.8 ms on the CPU, 63 of 65 operations on
the NPU including its ten residual adds); on the RK3588 both (r580: top-1
identical, V1 3.9 ms against 9.6 ms on the CPU, V2 4.9 against 7.1); on the
RK3566/RK3568 V1 only (r580, on a kernel with the RK356x rocket support, such as
Armbian edge with armbian/build#11860: 999 of 1001 outputs equal, 6.1 ms against
18.1 ms on the four A55; V2's adds come out wrong there). `--npu-anyway` skips
the table, for testing. `tools/vision_board.sh` puts the NPU against the CPU on one
picture; `tools/vision_runtime_build.sh` rebuilds the runtime from the commits
it names. Mesa and libdrm are MIT, TensorFlow Lite is Apache-2.0; the runtime
carries their licences in `LICENSES`.

## RK3576 against the vendor

ArmSoM CM5-IO, Qwen3-0.6B, the same token ids on both sides. The vendor is
rkllm v1.3.1 on its own kernel (Armbian vendor 6.1, rknpu 0.9.8) with its own
w4a16 model. charsiu is v0.2.0 with the Q4_0 file in all int4, the NPU at 594
MHz, the mainline clock. That file loops in a chat on this chip (`charsiu pull`
warns about it), and the comparison has not been repeated with the Q8_0 file
charsiu recommends.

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
the vendor at 950 MHz; the vendor rows (board log r431) are from another boot
of the same board, which drifts about 3% between boots. Speculative decoding is on by default for
greedy output and gives the same text as with it off.

Against llama.cpp on the same board's four Cortex-A72 (TaishanPi 3M, one boot,
governor `performance`, r573; llama.cpp b13171's own arm64 build, llama-bench
pp128/tg128 pinned to cpu4-7; charsiu Qwen3-0.6B Q8_0 with its step table,
`--spec 0`, 127-token prompt). llama-bench measures decode from an empty
context, charsiu after the prompt:

| | Decode tok/s | Prompt |
|---|---:|---:|
| charsiu, NPU | **26.0 - 26.5** | **127 tokens in 557-573 ms** |
| llama.cpp Q4_0, 4 x A72 | 19.5 | 128 tokens in 1.53 s |
| llama.cpp Q8_0, 4 x A72 | 10.4 | 128 tokens in 1.95 s |

Without the NPU (`CHARSIU_NPU=0`), Qwen3-0.6B on the four A72 against llama.cpp
de66854b3, medians of three interleaved repeats, 2026-12-23
([details](docs/rk3576-notes.md#the-cpu-path-against-llamacpp-2026-12-23)):

| | Q4_0 decode after 127 tokens | Q8_0 decode | Q4_0 prompt | Q8_0 prompt |
|---|---:|---:|---:|---:|
| charsiu, CPU | **18.7** | **10.6** | 51.2 | 37.8 |
| llama.cpp | 17.4 | 9.9 | **70.4** | **54.6** |

## RK3588 against the vendor

Rockchip's runtime (rknn-llm) has not been run on the RK3588 here; its
numbers below are cited, and so are open_rknpu2_lm_infer's, an open runtime
on the vendor rknpu driver. Both ran with the CPU pinned at 2.4 GHz, the NPU
at 1 GHz and the DDR at 2112 MHz. charsiu ran on a TaishanPi 4M on mainline
`rocket` with Igor Paunovic's NPU DVFS, governor `performance`.

Qwen3-0.6B, with llama.cpp on the same board's four Cortex-A76 beside it:

| | Decode tok/s | Prompt |
|---|---:|---:|
| llama.cpp Q4_0, 4 x A76 (llama-bench, measured) | **53.9** | 128 tokens in 418 ms |
| llama.cpp Q8_0, 4 x A76 (llama-bench, measured) | 31.4 | 128 tokens in 507 ms |
| rknn-llm, w8a8 (its benchmark.md, cited) | 32.9 | 128 tokens in 199 ms |
| charsiu, w8a8 | 31.2 | 127 tokens in 225-228 ms |
| charsiu, W4A8 (the default with its step table) | 41.0 | **127 tokens in 212-218 ms** |

**llama.cpp's Q4_0 decodes 1.31x faster than charsiu here**; charsiu reads the
prompt about twice as fast. Every row but the
cited one is r572, one boot, governor `performance`, the NPU at 1 GHz,
speculation off, and the NPU's three interrupts pinned to one A76 (`echo 80 >
/proc/irq/N/smp_affinity`): left to roam they cost charsiu a sixth of its
decode (W4A8 34.1-34.4, w8a8 27.5-27.8); `63-charsiu-npu-irq.rules`, which
the installer and the .deb now ship, sets them when rocket binds. The
rocket here is the DVFS-only build. r486 and r491 (44.8-46.9 W4A8, 34.7 w8a8)
ran on one that also keeps the IOMMU domain attached between jobs: on one
boot, with r572's binary and protocol, that module takes W4A8 from 40.5-40.8
to 46.2-46.5 tok/s (r585), and three boots of the same module differ by 1-2%
(r584). The patch is in Midgy BALON's RK3568 series, which Armbian edge
carries from 7.3.9 (armbian/build#11860); r572 ran on 7.3.8, without it.

Qwen3-4B (the numbers from open_rknpu2_lm_infer's README, its protocol: decode
of 128 tokens after a history of 512 or 3800, a 512-token prompt, WikiText-2
perplexity over 32 windows of 512):

| | Decode at 512 | Decode at 3800 | 512-token prompt | WikiText-2 ppl |
|---|---:|---:|---:|---:|
| rknn-llm 1.3.1, W8A8 (cited) | 5.77 tok/s | 2.31 tok/s | 105 tok/s | 12.87 |
| open_rknpu2_lm_infer, W4A8 (cited) | **10.73** | **8.54** | **191** (222 with two ubatches) | **12.59** |
| charsiu, W4A8 | 10.05 - 10.18 | 7.63 - 7.76 | 109 - 123 | 12.62 |

charsiu decodes 1.7x (512) and 3.3x (3800) as fast as rknn-llm and reads its
prompt at about the same rate, with lower perplexity. It is behind
open_rknpu2_lm_infer by 5-10% and 10-15% in decode, depending on the boot
(r547 above; 9.71 and 7.28 on r575's), and by about 40% in the prompt. The
prompt gap is DRAM traffic: each K slice of 1024 writes 4 bytes an output, so
a 512-token prompt moves ~8.3 GB of partial sums from the NPU to the CPU, as
much as the weights themselves; overlapping the sums with the NPU hides the
wait but slows both by the same amount (r576). charsiu's 4B rows use a
step table, `CHARSIU_NPU3588_W4=1` and `CHARSIU_NPU_ASPLIT=0` (r519, r547). The table is
not in a release yet, so a plain `charsiu` on this file runs w8a8.

## RK3588

On a TaishanPi 4M (Armbian edge 7.3.8, 2026-12-11) the NPU gives exactly the
logits of charsiu's own CPU w8a8 path on one, two and three cores
(`CHARSIU_NPU3588_CORES`; the front door uses three).

| Model (Q4_0 file) | Arm | Decode tok/s | 164-token prompt |
|---|---|---:|---:|
| Qwen3-0.6B | llama.cpp, CPU, Q4_0 | **56.1** | 0.56 s |
| | charsiu, NPU, w8a8 | 34.7 | **0.26 s** |
| Llama-3.2-1B | llama.cpp, CPU, Q4_0 | **30.0** | 1.02 s |
| | charsiu, NPU, w8a8 | 21.5 | **0.35 s** |
| Qwen3-1.7B | llama.cpp, CPU, Q4_0 | **19.3** | 1.69 s |
| | charsiu, NPU, w8a8 | 14.8 | **0.51 s** |

CPU governor `performance`, llama.cpp on 4 threads on the four A76
(`taskset -c 4-7`). NPU: three cores, Igor Paunovic's rocket DVFS plus a
rocket patch that keeps the IOMMU domain attached between jobs (in
Armbian edge from 7.3.9, armbian/build#11860; without it Qwen3-0.6B decodes about 8% slower, Llama-3.2-1B
2.4% and Qwen3-1.7B 3.4%, r447), the NPU interrupts moved
to an A76 (`/proc/irq/N/smp_affinity`; they sit on cpu0, an A55, by default,
which costs about 3% of decode, r446), charsiu holding the NPU clock at 1 GHz
while it runs (below). The NPU rows are charsiu as a user runs it, no
taskset: a 164-token prompt then 64 decoded tokens, `--spec 0`, `-t 4`,
medians of three from one boot (2026-12-12, rk3588/llm 91f9b4c, r468). llama.cpp
648018d: `llama-bench -p 164 -n 64 -t 4 -r 3`, 2026-12-10 (r445).

The NPU wins the prompt on every model (2.2x at 0.6B, 2.9x at 1B, 3.3x at
1.7B). With speculation off and int8 weights, llama.cpp's CPU Q4_0 path
decodes 1.3x to 1.6x faster: w8a8 streams int8 weights to the RK3588 NPU,
twice Q4_0's bytes.

### Long prompts

From 1024 tokens of context on, the RK3588 runs the prompt's attention on
the NPU as well (fp16, not exact; `CHARSIU_NPU3588_LATTN=0` keeps it on the
CPU). TaishanPi 4M, Qwen3-0.6B Q4_0 file at w8a8, three cores, three
interleaved reps from one boot (r493):

| Prompt | CPU attention | NPU attention | ppl, CPU -> NPU |
|---|---:|---:|---:|
| 512 tokens | 1.11-1.13 s | the same (below 1024) | |
| 1023 tokens | 3.21-3.23 s | 2.83-2.87 s | |
| 2049 tokens | 10.6-10.8 s | **7.0-7.2 s** | 32.4912 -> 32.4940 (+0.01%) |
| 3407 tokens | 26.2-27.4 s | **13.0-13.1 s** | 28.1085 -> 28.2026 (+0.3%) |

The text repeats in every rep and `tests/chat_quality.sh` passes with the
threshold at 0, where every chat prompt takes this path. Measured before the
fp16 KV cache and the fused attention values were defaults.

### int4 weights (W4A8)

The NPU's int4 x int4 mode runs bit-exact through rocket (r479). With the
step table from release `aclip-1` beside the gguf (`charsiu pull` fetches it)
charsiu runs int4 weights and int8 activations on it. That is the default for
4-bit ggufs (end of this section) and for the two Q8_0 files it was validated on: Qwen3-0.6B Q8_0 (with eight bits kept for
`ffn_down` in blocks 0-6 and attention in blocks 14-27) and Qwen3-1.7B Q8_0
(the table alone). TaishanPi 4M, three cores, 128 tokens decoded after a
127-token prompt, three interleaved reps a arm from one boot, `--spec 0`
(r486):

| Model (Q8_0 file) | Weights | Decode tok/s | 127-token prompt | Peak MB | ppl, long.txt 300 tok |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | w8a8 | 34.7 | 208 ms | 1283 | 37.16 |
| | **W4A8** | **44.8** | **198 ms** | **1054** | 39.96 (+7.5%) |
| Qwen3-1.7B | w8a8 | 14.6 | 420 ms | 3493 | 21.67 |
| | **W4A8** | **21.3** | **390 ms** | **2693** | 22.23 (+2.6%) |

Under W4 the CPU's share of a decode call defaults to 0.15 instead of
w8a8's 0.35 (`CHARSIU_NPU3588_CPU_FRAC`; r491 measured 0.25 on 0.6B, r508
0.15 on 4B), same text and ppl hash. The absolute rates in this table are
r486's, on the rocket module that keeps the IOMMU domain attached between
jobs; without it 0.6B W4A8 reads 41.0 (r572, the vendor section above), and
the two modules swapped within one boot give 40.5-40.8 and 46.2-46.5 (r585). Decode is 1.29x and
1.46x in the table (1.31x on 0.6B in r572), and the price is perplexity: +7.5% on 0.6B and
+2.6% on 1.7B against w8a8. Every board perplexity hash equals the desk's
W4A8 reference. `tests/chat_quality.sh` passes on both (0.6B 29/30, 1.7B
30/30). Plain int4 without a table is 1.68x the w8a8 perplexity on 0.6B
(docs/rk3588-notes.md#w4a8-accuracy-and-the-step-tables), so every other 8-bit or 16-bit model, and these
two without their table, stays on w8a8. A 4-bit gguf (Q4_0/Q4_1) is the
exception: in int8 its weights are twice the bytes the CPU reads from the
file, and gemma-3-1b Q4_0 decoded at 1.00x its CPU rate (SmolLM2-1.7B Q4_0
1.10x). Such a file runs int4 on a step table made from the model itself
on its first load and cached (the RK3576 int4 recipe), with layers 0-1 at
eight bits; without a table it stays w8a8. Desk perplexity (400 tokens of
WikiText-2): gemma-3-1b Q4_0 CPU 37.25, w8a8 39.35, this int4 48.81;
SmolLM2-1.7B Q4_0 10.40, 10.88, 14.27; the RK3576's int4 default gives
49.99 and 14.25 on the same text. The runtime prints one line saying
which weights run and why. `CHARSIU_NPU3588_W4=0` forces w8a8,
`=1` forces int4 on any model.

Speculation is on by default for greedy output and gives the same text as
without it (`CHARSIU_NPU3588_SPEC=0` turns it off). It only pays when the text repeats
what is already in the context. In a chat turn, where Qwen3 thinks first,
it gives 0-7% on Qwen3-0.6B and nothing on Qwen3-1.7B, sampled or greedy
(r477). As a plain completion it gives 1.5x on the Q8_0 file; the 2.6x
measured on the Q4_0 file (r472) is that file's greedy text looping, which
speculation copies. Under `--temp`, `CHARSIU_SPEC_SAMPLE=1` speculates
losslessly: the same text as plain sampling for the same seed (r477).

Against Rockchip's own runtime (a citation from its benchmark.md, not run
here: Qwen3-0.6B w8a8, 32.9 tok/s decode, 128 tokens in 199 ms) charsiu's
0.6B w8a8 decode is about 5% ahead (34.7 tok/s) with the IOMMU patch above and
about 5% behind without it (31.2, r572), and its 164-token prompt (1.60
ms a token) at about 97% of the vendor's rate per token (r468; 1.57 ms a
token in r476). At the vendor's own size it is level: 127 tokens take 201-204
ms (198-200 in a second check), 99% of the vendor's rate per token, now that
the prompt pipeline splits a one-job chunk and each call's buffers are sized
to it, both on by default (r476).

charsiu requantises every gguf for the RK3588, so a Q4_0 file is rounded twice.
In int8 (w8a8) on both sides, the Q8_0 file of the same model is better and the
speed is the same (TaishanPi 4M, r466, perplexity on long.txt / a held-out
passage, 300 tokens, 200 for 1.7B): Qwen3-0.6B 45.1 / 79.3 -> 37.2 / 61.4,
Llama-3.2-1B 20.3 / 38.8 -> 18.1 / 34.4, Qwen3-1.7B 22.6 / 54.9 -> 21.2 /
49.1, for 0.3 to 0.75 GB more memory. `charsiu pull qwen3-0.6b-q8`,
`llama3.2-1b-q8`, `qwen3-1.7b-q8`.

Mainline pins the RK3588 NPU at 200 MHz; the NPU rows need Igor Paunovic's
rocket DVFS series, posted but not merged (Armbian edge carries it). Under its `simple_ondemand`
governor a prompt starts at 200 MHz, so charsiu raises the NPU's devfreq
`min_freq` to the maximum while it holds the NPU and puts it back at exit
(a third off the 0.6B prompt, r447). That file is root's: the installer and a `.deb` built from `stable` or `dev`
(v0.3.0 and later; the v0.2.0 `.deb` is RK3576 only) install `etc/udev/61-charsiu-npu-devfreq.rules` to give it to the `render` group. Weights are packed for the NPU at load (about 0.7 s for 0.6B, 1.4 s
for 1B, 2.1 s for 1.7B, r468). AWQ stays on the CPU there.

## RK3566 / RK3568

The RK356x NPU has one core and no int32 output, so charsiu runs the prompt's
matmuls on it in fp16 and decodes on the four A55s. The CPU decode reads at
82-87% of the board's memory rate (r538), so moving decode to the NPU would
gain little. TaishanPi 1M (RK3566, no fan), Qwen3-0.6B, defaults, a
124-token prompt and 32 tokens decoded in a fresh process, three interleaved
repeats, the same text in every pair (2026-12-23):

| | Q4_0 prompt | Q4_0 decode | Q8_0 prompt | Q8_0 decode |
|---|---:|---:|---:|---:|
| v0.3.2 | 11.1 - 11.3 s | 6.9 - 7.0 tok/s | 11.6 - 12.1 s | 6.6 tok/s |
| now | **3.7 - 3.8 s** | **7.6 - 7.8 tok/s** | **3.9 s** | **6.7 tok/s** |

The new CPU kernels start only once a run is long enough to pay for repacking
the weights. With them in full use, `CHARSIU_NPU=0`, four A55, against llama.cpp
de66854b3 (medians of three jobs, a 127-token prompt, then decode):

| | Q4_0 decode | Q8_0 decode | Q4_0 prompt | Q8_0 prompt |
|---|---:|---:|---:|---:|
| charsiu, CPU | **11.5** | **6.8** | 32.5 | 21.5 |
| llama.cpp | 9.9 | 6.2 | **48.6** | **35.9** |

All tok/s. The fp16 prompt changes perplexity by +0.4% (long.txt 34.28 to
34.43) and the 30-reply chat check passes, 29/30. A Q4_0 file decodes faster at
+27% perplexity, so Q8_0 stays the recommended file. The board reaches its
thermal limit in minutes under load; cool it.

The kernel needs Midgy BALON's RK3568 `rocket` series and fixes to it: the
command stream length counted in single entries (the RK356x counts what the
RK3588 counts in pairs), no 1 GHz kick at probe, the submit error, the rate
changed only between jobs, and the v2 IOMMU compatible, plus an overlay with
the 200-700 MHz table. The series is at
[PATCH v13](https://lore.kernel.org/all/20261222134433.120031-1-midgy971@gmail.com/)
(2026-12-22), not merged, and has taken in the command stream count and the
submit error; all of the fixes, on an earlier version, are in [armbian/build#11860](https://github.com/armbian/build/pull/11860),
merged, so in Armbian's edge kernel from 7.3.9 and in kernel-preview-1. The CMAC enable is userspace's: charsiu's
register stream and the vision runtime's libteflon-rk356x. Notes: [docs/rk356x-notes.md](docs/rk356x-notes.md).

## Quality (RK3576)

Perplexity on three texts (long / heldout3 / wiki, lower is better; TaishanPi
3M, 2026-12-23). The NPU's int4 has one scale for 1024 weights where a Q4_0 file
has one for 32, and that costs quality against the same file on the CPU.

| Model | The gguf on the CPU | NPU, default | NPU, all int4 |
|---|---|---|---|
| SmolLM2-1.7B Q4_0 | 12.8 / 11.5 / 10.6 | 17.3 / 13.5 / 15.6 | 23.2 / 16.3 / 19.2 |
| gemma-3-1b Q4_0 | 43.9 / 39.2 / 47.4 | 52.9 / 48.7 / 50.0 | 54.6 / 51.1 / 51.8 |
| Llama-3.2-1B Q8_0 | 17.8 / 18.3 / 14.1 | 22.2 / 21.0 / 17.9 | 22.7 / 22.2 / 20.2 |
| Llama-3.2-1B Q4_0 | 19.8 / 20.8 / 17.4 | 21.0 / 22.8 / 21.5 | 22.2 / 23.3 / 22.3 |
| Qwen3-0.6B Q8_0 | 34.5 / 29.7 / 26.6 | 38.7 / 35.2 / 28.3 | 44.2 / 37.9 / 30.3 |
| Qwen3-1.7B Q8_0 | 21.1 / 23.2 / 18.8 | 21.9 / 26.8 / 20.3 | the default |

- llama and gemma3 models keep the k and v projections of every layer in int8
  by default. It costs 5% of decode on Llama-3.2-1B and gemma-3-1b and 11% on
  SmolLM2-1.7B, and 4-12% of prompt time. gemma-3-1b and SmolLM2-1.7B fail the
  chat check in all int4 and pass it with this default.
- Qwen3-0.6B Q8_0 with its published step table has its own mix, Qwen3-1.7B Q8_0
  with its table is all int4, and so are other Qwen3 files and every other
  architecture, where the k and v default lost or was not measured.
- `CHARSIU_NPU_INT8_LAYERS=` (empty) runs everything in int4.
- For Qwen3-0.6B take the Q8_0 file (`charsiu pull qwen3-0.6b-q8`): the NPU
  rounds a Q4_0 file a second time.

What else was tried, and what it cost:
[docs/rk3576-notes.md](docs/rk3576-notes.md#which-projections-stay-at-eight-bits).

## Measuring

- Give the `render` group `/dev/cpu_dma_latency` (`etc/udev/60-charsiu-cpu-dma-latency.rules`, installed by the installer and the .deb). Without it the CPUs may sleep deeply between NPU calls; that cost 6% of decode on a TaishanPi 3M, 19% on a CM5 (r458) and 2-5% on a TaishanPi 4M (r574). charsiu says so at start.
- On an RK3588, the NPU's three interrupts belong on one A76: `etc/udev/63-charsiu-npu-irq.rules` (installed by the installer and the .deb) puts them on cpu7 when rocket binds. Left to roam they cost a sixth of decode (r572). `charsiu doctor` checks where they are.
- Switching the CPU governor resets Armbian's boot tuning of `ondemand` (`io_is_busy`, `up_threshold`, `sampling_down_factor`, `sampling_rate`) to the kernel's defaults, which are slower. Compare arms within one boot, interleaved.
- Check the temperature before and during a run. A board without its fan reached 86-88 C and throttled its big cores in most of a run; thirty back-to-back runs on it slowed from about 26 to 18-22 tok/s (r458).

## Evidence

The RK3576 evidence pack of 12 September 2026, with how each number was measured,
is [docs/paper-evidence.md](docs/paper-evidence.md). A round number such as r468
names a board log in
[linux-rockchip-npu/board-logs](https://github.com/gahingwoo/linux-rockchip-npu/tree/main/board-logs).
The lab notebook is in the git history (removed 2026-11-26).

## Name and licence

Char siu is Cantonese barbecue pork; [kiln](https://github.com/gahingwoo/kiln),
the harness that runs the vendor stack for comparison, is the oven.

GPL-2.0-or-later.
