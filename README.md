# charsiu

charsiu runs language models on the NPU of Rockchip SoCs: RK3566/RK3568, RK3576
and RK3588. It reads the gguf files llama.cpp uses and needs a mainline Linux
kernel with the `rocket` driver. No vendor library is in the execution path.

```
curl -fsSL https://raw.githubusercontent.com/gahingwoo/charsiu/stable/scripts/charsiu-install.sh | sh
```

It also answers questions about pictures, transcribes speech (Whisper), matches
pictures to captions (CLIP), and serves an OpenAI and Anthropic compatible
endpoint.

How fast it is, on Qwen3-0.6B:

- **RK3576:** the NPU decodes 27.4 tok/s, against 19.5 for llama.cpp on the
  four big cores. Rockchip's own runtime is faster by its table of December 2026:
  30.7 tok/s, and the prompt in half the time
  ([RK3576](#rk3576-against-the-vendor)).
- **RK3588:** llama.cpp on the four big cores decodes faster, 53.9 tok/s against
  51.0, and so does Rockchip's own runtime (54.5 in its table). charsiu
  reads the prompt about twice as fast as llama.cpp
  ([RK3588](#rk3588-against-the-vendor)).
- **RK3566:** the NPU reads the prompt of a Q8_0 file; the CPU does the rest
  ([RK3566 / RK3568](#rk3566--rk3568)).

On the RK3576, int4 weights cost some answer quality against the same file on
the CPU ([Quality](#quality-rk3576)).

## Boards and kernels

| SoC | What the NPU runs | Kernel support | charsiu tested on |
|---|---|---|---|
| RK3576 | prompt and decode, int4 with some int8 | `rocket` with the RK3576 series ([PATCH v19](https://lore.kernel.org/all/cover.1797916149.git.gahing@gahingwoo.com/), not merged) | ArmSoM CM5-IO, Radxa ROCK 4D, LCKFB TaishanPi 3M |
| RK3588 | prompt and decode, int4 or int8 by model | mainline `rocket`, which holds the NPU at 200 MHz; full speed needs Igor Paunovic's [DVFS series](https://lore.kernel.org/all/20260922080114.44662-1-royalnet026@gmail.com/), not merged | LCKFB TaishanPi 4M |
| RK3566 / RK3568 | the prompt of a Q8_0 file, in int8; the rest is on the CPU | `rocket` with Midgy BALON's RK3568 series ([PATCH v13](https://lore.kernel.org/all/20261222134433.120031-1-midgy971@gmail.com/), not merged) | LCKFB TaishanPi 1M (RK3566) |

**Armbian's edge kernel carries all three from 7.3.9** (package 26.11.9), some of
them in an earlier version. That is the kernel to use. Without NPU support in
the kernel, charsiu runs on the CPU.

v0.4.4 was checked on a TaishanPi 3M (RK3576) and a TaishanPi 4M (RK3588). The
last release checked on a TaishanPi 1M (RK3566) is v0.4.1.

Armbian edge also turns the NPU on for the DshanPi A1 and the NanoPi R76S
(RK3576). charsiu has not been run on those two.

## Install

On Armbian, with the edge kernel (`uname -r` says 7.3.9 or newer; the packages
are `linux-image-edge-rockchip64` and `linux-dtb-edge-rockchip64`):

```
sudo apt update && sudo apt install charsiu
sudo usermod -aG render $USER     # then log in again; this group may open the NPU
charsiu pull                      # pick a model
charsiu doctor                    # says what is missing, with the command that fixes it
```

Armbian's repository can be behind the newest release: on 23 December 2026 it
had v0.3.2. For the newest, use one of these:

- **The installer**, the `curl` line above. It builds charsiu from source,
  installs the udev rules, adds you to `render`, fetches a model and tries it.
  `--dry-run` changes nothing. On Armbian it leaves the kernel alone. On another
  system without NPU support it offers Armbian's edge kernel, and asks first.
- **The `.deb`** from the [releases page](https://github.com/gahingwoo/charsiu/releases),
  for arm64 Debian and Ubuntu.

### TaishanPi 1M: turn the NPU on

On a TaishanPi 1M the NPU is off until its overlay is on. Do this once:

```
grep -q '^overlays=' /boot/armbianEnv.txt \
  && sudo sed -i '/^overlays=/ s/$/ npu/' /boot/armbianEnv.txt \
  || echo overlays=npu | sudo tee -a /boot/armbianEnv.txt
sudo reboot
```

`ls /dev/accel` then shows `accel0`.

### Preview kernel (TaishanPi 1M and 4M)

kernel-preview-1 was for the time before Armbian 7.3.9. A new install does not
need it. If you have it, `apt upgrade` does not replace it:
[how to move to Armbian's kernel](docs/rk356x-notes.md#moving-off-kernel-preview-1).

### Updating

An install from the installer follows one of three channels. `charsiu update
release` (or `stable`, or `dev`) switches, and a plain `charsiu update` stays on
the one you have.

| Channel | What it is |
|---|---|
| `release` | the newest tagged release; a fresh install takes this one |
| `stable` | the stable branch, between releases |
| `dev` | the development branch, with the board probes, test texts and `charsiu_ppl` |

A package from Armbian updates through apt. A `.deb` from the releases page is
updated by installing the next one.

## Use

| Command | Does |
|---|---|
| `charsiu` | the home screen: chat, models, settings, doctor. On a new board, the guided setup |
| `charsiu chat` | a conversation; `/new` starts over, `/quit` leaves, Ctrl-C stops a reply |
| `charsiu "what is a bandgap"` | ask once |
| `charsiu --image FILE "..."` | ask about a picture (a model marked SEES PICTURES in `charsiu pull`) |
| `charsiu run MODEL ["..."]` | use another model than the configured one |
| `charsiu pull`, `list`, `show`, `rm` | manage models |
| `charsiu config`, `doctor`, `bench`, `ps` | settings, what works, speed, what is running |
| `charsiu serve [--port N]` | the OpenAI and Anthropic compatible endpoint |
| `charsiu vision FILE` | name what is in a picture ([below](#image-classification-charsiu-vision)) |
| `charsiu_whisper MODEL --transcribe --audio clip.wav` | speech to text |
| `charsiu_clip MODEL --image FILE --text "a cat" "a dog"` | match a picture to captions |

### Which model file

Take the Q8_0 file of Qwen3-0.6B on every chip: `charsiu pull qwen3-0.6b-q8`.
charsiu makes its own NPU weights from the file, so a Q4_0 file is rounded twice.
On an RK3576 the Q4_0 file of this model loops in a chat.

On an RK3588, Q8_0 files of Qwen3-0.6B and Qwen3-1.7B run int4, and other Q8_0
files run int8. A 4-bit file runs int4, which decodes faster than int8
([notes](docs/rk3588-notes.md#int8-from-a-q8_0-file-or-a-q4_0-file)).

charsiu loads llama, qwen2, qwen3, gemma3, gemma4, phi3 and smollm3 files, with
weights in f32, f16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, Q5_0, Q5_1, Q4_0 or Q4_1
(so Q4_K_M and Q5_K_M files too). There is no run of smollm3 on
a board on record. Vision uses llama.cpp `mmproj` files, speech whisper.cpp files.

### Where models come from

`charsiu pull` downloads from Hugging Face. When huggingface.co does not answer,
as in mainland China, it downloads the same file from ModelScope (modelscope.cn),
says so, and checks its sha256. To choose the source yourself:

```sh
CHARSIU_MODEL_SOURCE=modelscope charsiu pull qwen3-0.6b-q8   # or huggingface
```

`source = modelscope` under `[pull]` in the config keeps the choice.
`HF_ENDPOINT` names a Hugging Face mirror; then only that server is used.
`clip-b32` is only on Hugging Face.

中文：在中国大陆无法访问 Hugging Face 时，`charsiu pull` 会自动改从魔搭
（ModelScope）下载同一个文件，并校验 sha256。想固定用魔搭，在配置文件的 `[pull]`
下写 `source = modelscope`，或设置环境变量 `CHARSIU_MODEL_SOURCE=modelscope`。

### The first run

- On the RK3588 a 4-bit file without a published step table calibrates once, on
  its first run, which takes minutes. The RK3576 does without a table
  ([Quality](#quality-rk3576)).
- On the RK3576, charsiu keeps the prepared weights under `~/.cache/charsiu`, so
  later starts are faster. They take about 1.2 times the size of the gguf, 4 GB
  at most over all models. `CHARSIU_WCACHE=0` turns this off.

### The endpoint

`charsiu serve` listens on port 11434 (ollama's) on every network interface,
with no password, and says so when it starts; `--host 127.0.0.1` keeps it on the
board. It handles one request at a time. It reads a prompt in batches, as
`charsiu chat` does, and keeps the last conversation, so a follow-up only reads
its new part. It does not speculate, so on the RK3588 its replies are slower
than in `charsiu chat`. `charsiu serve --help` lists what a request may set.

A model with its vision tower beside it (`charsiu pull` marks those SEES
PICTURES) takes pictures too, as base64 in the request: OpenAI's `image_url`
with a `data:` URL, or Anthropic's `image`. A model without one answers a
picture with a 400.

### Switches

charsiu picks the defaults for the board and the model. These environment
variables change them:

| Switch | Effect |
|---|---|
| `CHARSIU_NPU=0` | CPU only |
| `CHARSIU_NPU_INT8_LAYERS=none` | RK3576: all int4 (default: see [Quality](#quality-rk3576)) |
| `CHARSIU_NPU3588_W4=0` / `=1` | RK3588: int8 / int4 weights on any model |
| `CHARSIU_NPU356X=0` | RK3566/RK3568: the prompt on the CPU too |
| `CHARSIU_NPU356X_INT8=0` | RK3566/RK3568: every prompt on the NPU in fp16, as in v0.4.0 |
| `CHARSIU_ACLIP_SELFCAL=0` / `=1` | RK3588: no calibration on the first run, a 4-bit file then runs int8. RK3576: `=1` calibrates once and uses that table |
| `CHARSIU_NPU_W4_ACLIP=0` | RK3576: plain int4, no table and nothing at eight bits; faster, and a small model can loop |
| `CHARSIU_SPEC=0` | speculation off. It is on for greedy output only (`-p "..."`, `--temp 0`) and does not change the text; a chat samples and does not use it |
| `CHARSIU_CPU_HOLD=0` | RK3576 and RK3588: leave the CPU clock to the governor (default: held at its maximum while the NPU is open) |

More, with what each was measured to do:
[RK3576](docs/rk3576-notes.md#defaults-that-change-the-numbers),
[RK3588](docs/rk3588-notes.md#decode-attention-and-long-context).

### Image classification (`charsiu vision`)

`charsiu pull mobilenet-v1` fetches MobileNet V1 and the libraries it needs
(TensorFlow Lite and Mesa's Teflon). `charsiu vision photo.jpg` then prints the
top five classes and says whether the NPU or the CPU ran it. MobileNet V1 uses
the NPU on all three chips, `mobilenet-v2` on the RK3576 and the RK3588.
[Speeds and checks](docs/rk3576-notes.md#image-classification-on-the-three-chips).

## RK3576 against the vendor

### llama.cpp

Qwen3-0.6B on a TaishanPi 3M, one boot, governor `performance`, 4 threads
(r573). charsiu ran the Q8_0 file with its default weights. llama.cpp is b13171
on the four Cortex-A72; its llama-bench measures decode from an empty context,
charsiu after the prompt.

| | Decode tok/s | Prompt |
|---|---:|---:|
| charsiu, NPU | **26.0 - 26.5** | **127 tokens in 557-573 ms** |
| llama.cpp Q4_0 | 19.5 | 128 tokens in 1.53 s |
| llama.cpp Q8_0 | 10.4 | 128 tokens in 1.95 s |

Without the NPU (`CHARSIU_NPU=0`), charsiu's CPU decode is a little ahead of
llama.cpp's after a 127-token prompt, and its prompt is slower. Medians of three
repeats on the same board, llama.cpp de66854b3, 23 December 2026, all tok/s
([details](docs/rk3576-notes.md#the-cpu-path-against-llamacpp-2026-12-23)):

| | Q4_0 decode | Q8_0 decode | Q4_0 prompt | Q8_0 prompt |
|---|---:|---:|---:|---:|
| charsiu, CPU | **18.7** | **10.6** | 51.2 | 37.8 |
| llama.cpp | 17.4 | 9.9 | **70.4** | **54.6** |

From an empty context the two tie on Q4_0 (18.95 against 18.91).

### Rockchip's runtime

**RKLLM 2.0.0 is faster than charsiu on both counts.** These are the numbers of
[its table of 22 December 2026](https://github.com/airockchip/rknn-llm/blob/main/benchmark.md),
not run here, with the CPU and NPU at their maximum clocks. charsiu's are from a
TaishanPi 3M on a mainline kernel, which runs this NPU at 594 MHz.

| Qwen3-0.6B | Decode tok/s | Prompt |
|---|---:|---:|
| RKLLM 2.0.0, w4a16 | **30.7** | **128 tokens in 283 ms** |
| charsiu v0.4.4, its default int4 with some int8 | 27.4 | 127 tokens in 427-429 ms |

What follows is older, and against an older version.

rkllm v1.3.1 ran on the same board as charsiu, an ArmSoM CM5-IO, on its own kernel
with its own w4a16 model of Qwen3-0.6B. Both read the same token ids.

**This is charsiu v0.2.0 with the Q4_0 file in all int4, not today's defaults.**
That file loops in a chat on this chip. The comparison has not been repeated with
the Q8_0 file charsiu recommends. On another board that file's prompt (the
llama.cpp table above) takes longer than rkllm's at 950 MHz here.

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

charsiu's rows are the median of three runs (a79ff74, 26 November 2026). The
vendor's are from another boot (r431); this board drifts about 3% between boots.

## RK3588 against the vendor

Qwen3-0.6B on a TaishanPi 4M, governor `performance`, the NPU at 1 GHz, 4 threads,
speculation off. llama.cpp (648018d) ran on the four Cortex-A76.

| | Decode tok/s | Prompt |
|---|---:|---:|
| llama.cpp Q4_0 | 53.9 | 128 tokens in 418 ms |
| llama.cpp Q8_0 | 31.4 | 128 tokens in 507 ms |
| charsiu v0.4.4, int4 (the default), Armbian edge 7.4.0 | 51.0 | 127 tokens in 188-192 ms |
| charsiu before it, int4, kernel that keeps the IOMMU attached | 46.2 - 46.5 | not in that round |
| charsiu, int4, kernel with DVFS only | 41.0 | 127 tokens in 212-218 ms |
| charsiu, int8, kernel with DVFS only | 31.2 | 127 tokens in 225-228 ms |
| Rockchip's RKLLM 2.0.0, int4 with an int8 output layer (its benchmark.md, not run here) | **54.5** | 128 tokens in 142 ms |
| Rockchip's RKLLM 2.0.0, int8 (the same table) | 40.0 | 128 tokens in 105 ms |

**Rockchip's runtime and llama.cpp both decode faster on either kernel.** The
rows for Rockchip are from
[its table of 22 December 2026](https://github.com/airockchip/rknn-llm/blob/main/benchmark.md);
v1.3.1 had 32.9 tok/s and 199 ms for int8. The patch that keeps the IOMMU
attached between jobs is in Armbian edge from 7.3.9. The 46.2-46.5 is from a test
build with that patch (r585), the other measured rows are one boot on 7.3.8
without it (r572).

Except for the v0.4.4 row (governor `ondemand`), these numbers are older than v0.4.0.

On larger models charsiu wins one and loses one. charsiu ran with the IOMMU patch;
the rows are from different days (r445, r468, r486):

| | charsiu decode | llama.cpp Q4_0 decode |
|---|---:|---:|
| Llama-3.2-1B, int8 | 21.5 | **30.0** |
| Qwen3-1.7B Q8_0, int4 | **21.3** | 19.3 |

On Qwen3-4B, open_rknpu2_lm_infer, an open runtime on Rockchip's own driver, is
faster than charsiu by its published numbers: 10.73 tok/s against 10.05-10.18
after 512 tokens, and 191 tok/s against 109-122 at the prompt. charsiu needs
settings by hand for that
([side by side](docs/rk3588-notes.md#qwen3-4b-against-open_rknpu2_lm_infer)).

int4 costs quality: perplexity is 7.5% higher than int8 on Qwen3-0.6B and 2.6% on
Qwen3-1.7B (r486). Both pass the 30-reply chat check.

More models, long prompts, speculation and clocks:
[docs/rk3588-notes.md](docs/rk3588-notes.md).

## RK3566 / RK3568

The RK356x NPU has one core and no int32 output. charsiu gives it the prompts of
Q8_0 files, from 96 tokens up, in int8 with an fp16 output. The four A55s decode,
which reads at 82-87% of the board's memory rate (r538), so the NPU would gain
little there. Shorter prompts and every other file, Q4_0 among them, run on the
CPU because that is faster; charsiu says so when it happens.

TaishanPi 1M (RK3566, no fan), Qwen3-0.6B, defaults, a fresh process (2026-12-23;
124 tokens of prompt and 32 decoded for v0.3.2, 127 for the row under it with 16
decoded for Q4_0 and 128 for Q8_0). The Q8_0 decode there includes 0.9 s in which
the CPU rearranges the weights for itself; 6.8 tok/s after that:

| | Q4_0 prompt | Q4_0 decode | Q8_0 prompt | Q8_0 decode |
|---|---:|---:|---:|---:|
| v0.3.2 | 11.1 - 11.3 s | 6.9 - 7.0 tok/s | 11.6 - 12.1 s | 6.6 tok/s |
| now | **3.1 s** | **10.2 - 10.5 tok/s** | **2.7 s** | 6.0 - 6.4 tok/s |

Against llama.cpp de66854b3 on the four A55s, a 127-token prompt and then decode,
in tok/s. charsiu's prompt includes preparing the weights, llama.cpp's does not,
and its Q8_0 decode is the rate once that is done:

| | Q4_0 decode | Q8_0 decode | Q4_0 prompt | Q8_0 prompt |
|---|---:|---:|---:|---:|
| charsiu | **11.5** | **6.8** | 42.8 | **46.5** |
| llama.cpp | 9.9 | 6.2 | **49.1** | 36.3 |

The int8 prompt changes Qwen3-0.6B's perplexity by +1.5% and +0.5% on two texts
(long.txt 34.28 to 34.78), and the 30-reply chat check passes, 29/30, the same as
in fp16. A Q4_0 file decodes faster at +27% perplexity, so Q8_0 stays the
recommended file. The board reaches its thermal limit in minutes under load; cool
it.

The NPU needs Armbian edge 7.3.9 or newer. What is in that kernel, and more
measurements: [docs/rk356x-notes.md](docs/rk356x-notes.md).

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

- A model without a step table keeps k, v and ffn_down of every layer in int8,
  and its int4 groups divide the row. So does every Qwen2.5 file, with a table or
  without. Of 40 greedy questions, Qwen2.5-1.5B Q4_0 looped on 19 in plain int4,
  on 10 with its own table and on none with this (one on the CPU). That was
  counted on the CPU in the NPU's arithmetic. It costs 15-20% of decode against
  plain int4: 10.5 instead of 12.5 tok/s on that model.
- llama and gemma3 models with a table keep the k and v projections of every
  layer in int8. It costs 5% of decode on Llama-3.2-1B and gemma-3-1b and 11% on
  SmolLM2-1.7B, and 4-12% of prompt time. gemma-3-1b and SmolLM2-1.7B fail the
  chat check in all int4 and pass it with this default.
- Qwen3-0.6B Q8_0 with its published step table has its own mix, Qwen3-1.7B Q8_0
  with its table is all int4, and so are other Qwen3 files with a table and every
  other architecture with one, where the k and v default lost or was not measured.
- `CHARSIU_NPU_INT8_LAYERS=none` (or empty) runs everything in int4. When memory is short
  the eight bits are given up first, ffn_down before k and v.
- For Qwen3-0.6B take the Q8_0 file (`charsiu pull qwen3-0.6b-q8`): the NPU
  rounds a Q4_0 file a second time.

What else was tried, and what it cost:
[docs/rk3576-notes.md](docs/rk3576-notes.md#which-projections-stay-at-eight-bits).

## Measuring

`charsiu bench` gives a decode rate, and `charsiu doctor` finds the usual reasons for
a slow one. To compare two setups, run them in turn within one boot, and watch the
temperature: a TaishanPi 3M without its fan dropped from about 26 to 18-22 tok/s
over thirty runs (r458). What the udev rules, the CPU governor and the NPU's
interrupts are worth: [RK3576](docs/rk3576-notes.md#what-slows-a-measurement),
[RK3588](docs/rk3588-notes.md#clocks-and-interrupts).

## Evidence

- Notes per chip: [RK3566/RK3568](docs/rk356x-notes.md), [RK3576](docs/rk3576-notes.md),
  [RK3588](docs/rk3588-notes.md). They hold the protocols and what was tried and lost.
- A round number such as r573 names a board log in
  [linux-rockchip-npu/board-logs](https://github.com/gahingwoo/linux-rockchip-npu/tree/main/board-logs).
  r585 is in r584's directory, r587 in r586's.
- [docs/paper-evidence.md](docs/paper-evidence.md) is the RK3576 evidence pack of
  12 September 2026. The older lab notebook is in the git history.
- The kernel and Mesa work is in
  [linux-rockchip-npu](https://github.com/gahingwoo/linux-rockchip-npu). charsiu also
  runs under Windows on Arm through
  [woa-rockchip-npu](https://github.com/gahingwoo/woa-rockchip-npu).

## Name and licence

Char siu is Cantonese barbecue pork; [kiln](https://github.com/gahingwoo/kiln),
the harness that runs the vendor stack for comparison, is the oven.

GPL-2.0-or-later.
