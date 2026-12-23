# RK3566 / RK3568 notes

## A job that leaves DPU_RDMA busy poisons every later RDMA job

On the RK3566, if a command stream finishes while the DPU's read DMA
(DPU_RDMA) is still busy, the core stays that way: after the job, DPU_RDMA
is enabled and reports op 1, status 0x20005, and its ping-pong pointer is out
of step with the other four units. One stream that does this is the synthetic
vendor-body stream of a standalone rocket test program used during the
RK3566 bring-up (op_en 0x1f with no matching RDMA work). Every later job that uses the RDMA (charsiu's int8 and
fp16 matmuls fetch their bias/scale words through it) then fails to finish.
rocket times it out at 500 ms, and the next one times out too, until the NPU is
reset by reloading rocket or rebooting. Clearing the ping-pong pointers of all
five units (S_POINTER PP_CLEAR) at job start did not fix it in one repro, so it
is more than the pointer. A real fix would reset the core when a job ends with
a unit still busy, or would correct the stream. Neither has been done.
charsiu's and Mesa's own streams have never triggered it. Before treating
timeouts on an RK3566 board as a charsiu bug, check whether anything else
submitted to the NPU since the last reset.

## The kernel

Mainline `rocket` does not know this NPU. Midgy BALON's RK3568 series adds it:
[PATCH v13](https://lore.kernel.org/all/20261222134433.120031-1-midgy971@gmail.com/)
(2026-12-22), not merged. charsiu needs these fixes on top of the version Armbian
took:

- the command stream length counted in single entries (the RK356x counts what the
  RK3588 counts in pairs), and an error returned when a job of a submit fails.
  Both are in v13;
- no 1 GHz kick at probe, the rate changed only between jobs, the v2 IOMMU
  compatible, and an overlay with the 200-700 MHz table for the TaishanPi 1M.

The command stream count and the 1 GHz kick were first
[posted as an RFC](https://lore.kernel.org/all/20261214064554.3678160-1-gahing@gahingwoo.com/)
on that series' thread. All of them are in
[armbian/build#11860](https://github.com/armbian/build/pull/11860), merged on 14
December 2026, so in Armbian's edge kernel from 7.3.9 (package 26.11.9). The CMAC
enable is userspace's: charsiu's register stream and the vision runtime's
libteflon-rk356x.

On a TaishanPi 1M, Armbian's 7.3.9 with its own rocket.ko passes the checks
kernel-preview-1 did (r588): the vendor 1x1 convolution 200/200, runtime PM 20/20,
MobileNet V1 through Teflon with the CPU's top-5 (largest difference 2, 6.4 ms),
and charsiu's classifier.

[armbian/build#11995](https://github.com/armbian/build/pull/11995), merged on 22
December 2026, turns the NPU on for more RK3566/RK3568 boards. It is newer than
26.11.9, and charsiu has not been run on those boards.

### Moving off kernel-preview-1

[kernel-preview-1](https://github.com/gahingwoo/charsiu/releases/tag/kernel-preview-1)
is Armbian edge 7.3.8 with #11860, built before the merge (r586). Its packages are
numbered 27.02.0-trunk, above Armbian's 26.11.9, so `apt upgrade` keeps them. To
move to Armbian's kernel:

```
sudo apt-mark unhold linux-image-edge-rockchip64 linux-dtb-edge-rockchip64
sudo apt install --allow-downgrades \
  linux-image-edge-rockchip64=26.11.9 linux-dtb-edge-rockchip64=26.11.9
sudo reboot
```

An Armbian edge image that cannot move to 7.3.9 can still use it:

```
sha256sum -c SHA256SUMS
sudo dpkg -i linux-image-edge-rockchip64_*.deb linux-dtb-edge-rockchip64_*.deb
sudo apt-mark hold linux-image-edge-rockchip64 linux-dtb-edge-rockchip64
```

On a TaishanPi 1M it needs the same overlay as Armbian's kernel
([README](../README.md#taishanpi-1m-turn-the-npu-on)).

## CPU decode against llama.cpp (2026-12-23)

The four A55 decode, so this is the board's decode speed. src/cpukern.c
repacks the weights four rows at a time (what and why: [rk3576-notes.md](rk3576-notes.md)). The text is the same as before.

TaishanPi 1M, kernel 7.3.9, Qwen3-0.6B, 4 threads, governor performance, a
127-token prompt then 40 tokens. llama.cpp de66854b3, armv8.2-a+dotprod+fp16.
Medians of three jobs with the order turned, every arm started at 57 C:

| | Q4_0 decode | Q8_0 decode | Q4_0 prompt | Q8_0 prompt |
|---|---:|---:|---:|---:|
| dev 315aa75 | 7.93 | 6.48 | 11.7 | 9.0 |
| llama.cpp | 9.91 | 6.18 | 48.6 | 35.9 |
| cpukern | 11.46 | 6.78 | 32.5 | 21.5 |

All tok/s. Mean clocks over an arm: cpukern 1597-1615 MHz, llama.cpp
1631-1674, dev 1486-1565, so dev's row is somewhat low. In the third job both
charsiu arms read Q8_0 slowly (decode 5.51 and 6.17, prompt 9.0 and 13.5);
that did not come back in three more runs (prompt 23.9-25.4, decode
6.75-6.83) and is not explained. The prompt loses to llama.cpp.

One A55 at 1.8 GHz, weights in L1: q4_0 1.03 -> 2.97 GB/s (llama.cpp's kernel
2.78), q8_0 1.86 -> 5.08 (5.20), q6_K 0.65 -> 2.43. Memory gives four threads
5.3 GB/s (r538). llvm-mca's A55 model was wrong about these kernels twice;
measure on the board. A software prefetch 128-512 bytes ahead never helped
q4_0 and cost q8_0 up to 45%.

What it costs: repacking the weights, 0.6 GB in 1.2-1.3 s for the Q8_0 file
here, once a run and only when a prompt or the tokens so far have earned it
back (rk3576-notes.md); the table was taken with everything repacked in
the prompt. Peak memory goes from 424 to 503 MB for Q4_0 and from 705
to 857 for Q8_0, and those bytes are anonymous where the file's pages could be
dropped. A tensor is left as it is when memory is short, and all copies are
given back when a filling context needs the room (cpukern_room).

THE BOARD HAS NO FAN. Arms run back to back took it to 92 C, and it reset
(the critical trip is 95 C). tools/cpu_kit.sh cools before every arm and stops
at 78 C.

### The prompt on the A55s

The prompt kernel multiplies four activations at once. Written in C it ran at
4.40 GB/s (q4_0) and 8.56 GB/s (q8_0) of weights times activations on one A55,
llama.cpp's hand-written gemm at 6.23 and 9.32. By hand, every vector loaded
as two 64-bit halves beside other work and joined with INS (XNNPACK's
Cortex-A55 kernels do this), it runs at 6.08 and 12.63, llama.cpp's at 6.23
and 9.30 beside it. Interleaving the four activations beforehand, to load them
with one LD1, lost 7-24% on both and was dropped.

Qwen3-0.6B, a 127-token prompt on the CPU, 4 threads, 57 C starts, three
turned repeats, medians; charsiu's includes repacking the weights (0.49 s and
0.94 s), llama.cpp's does it at load:

| | Q4_0 tok/s | Q8_0 tok/s |
|---|---:|---:|
| in C | 36.1 | 27.4 |
| by hand | 42.8 | 32.0 |
| llama.cpp | 49.1 | 36.3 |

Mean clocks: by hand 1590-1614 MHz, in C 1645-1745, llama.cpp 1645-1682.

### Repacking when the NPU runs the prompt

Then no prompt passes through the CPU's kernels, and decode only earned the
repack after 32 tokens. A background thread (SCHED_IDLE) now repacks between
the load and the first prompt, which a chat has while somebody types, and
stops when the prompt starts. In a single run it has no time, and the layers are
repacked over the first tokens after the first one, for Q8_0 too since the
prompt runs in int8 (below). CHARSIU_CPU_REPACK_BG=0 is without both.

TaishanPi 1M, Qwen3-0.6B, a 127-token prompt on the NPU (fp16), 45d677b, three
turned repeats (six at Q4_0, 24 tokens), medians, the same text with and
without:

| | first token ms | decode tok/s |
|---|---:|---:|
| Q4_0, 24 tokens | 3706 -> 3736 | 8.56 -> 9.00 |
| Q4_0, 64 | 3799 -> 3699 | 8.48 -> 10.24 |
| Q4_0, 128 | 3719 -> 3690 | 9.57 -> 10.54 |
| Q8_0, 24 | 4033 -> 4028 | 6.56 -> 6.52 |
| Q4_0, chat, prompt after 6 s, 24 tokens | | 8.5 -> 11.3 |
| Q8_0, the same | | 6.5 -> 6.8 |

The first token is unchanged within the spread (30-700 ms). Tried first and
dropped: repacking behind the NPU's prompt. It decoded at 11.2 from the start,
but that prompt keeps the cores and the memory busy, and the first token came
7% later with Q4_0 and 13% with Q8_0.

In the same runs CHARSIU_NPU=0 had the first Q4_0 token at 3071-3111 ms, before
the NPU's fp16 prompt, and Q8_0's at 3958, level with it.

## The NPU's prompt (2026-12-23)

**The rule: a Q8_0 file's prompt, from 96 tokens up, in int8.** Everything else is
the CPU's: shorter prompts, Q4_0 files at any length, and every other type (Q6_K
and the rest are not packed for this NPU; F16 is, and no board has run it, so it
needs `CHARSIU_NPU356X_MIN` set). A file the NPU does not take runs exactly as
with `CHARSIU_NPU=0`, and charsiu says so on stderr and in /details.

Seconds of prompt on a TaishanPi 1M (RK3566), Armbian 7.3.9, CPU governor
performance, the NPU's devfreq left alone (`simple_ondemand`, 200-700 MHz; r536
and r545 pinned it at 700). Qwen3-0.6B, a fresh process a run, so preparing the
weights is in the time, both runs, cooled to 59.5 C before each
(`tests/board_r356x_joint.sh`, builds bb69f47 and c1e68b7). int8 is forced here
where the rule leaves it out:

| tokens | Q8_0, `CHARSIU_NPU=0` | Q8_0, int8 | Q4_0, `CHARSIU_NPU=0` | Q4_0, int8 |
|---:|---:|---:|---:|---:|
| 28 | 1.61 1.71 | 1.16 1.17 | 1.01 1.04 | 1.11 1.13 |
| 46 | 1.95 2.08 | 1.46 1.52 | 1.42 | 1.44 1.46 |
| 82 | 2.98 3.00 | 1.98 2.07 | 2.17 | 1.98 2.01 |
| 127 | 4.16 4.25 | 2.74 2.75 | 3.12 3.15 | 2.65 2.68 |
| 209 | 6.41 6.51 | 4.31 4.31 | 5.10 5.23 | 4.29 |
| 300 | | | 7.21 - 7.26 | 6.49 - 6.59 |

Mean CPU clocks were 1.53-1.80 GHz, throttled in every arm. At 564 tokens int8
takes 14.2 to 16 s; the CPU alone reached 77 C there and was stopped.

**Why not Q4_0.** The four A55 read it at half the bytes, and a prompt on the
CPU leaves the weights repacked for decode. Behind an int8 prompt the first 16
tokens took 2.2 to 2.3 s, behind a CPU prompt 1.5 to 1.7: what the prompt won
was gone again at every length up to 300.

**Why 96 tokens.** The first token comes sooner from 24 up. But 0.9 s of the
CPU's Q8_0 prompt is the repacking, and behind an NPU prompt decode has to pay
for that. With 64 tokens decoded, 28 tokens of prompt took 11.1 and 11.3 s in
all, 11.0 and 11.1 on the CPU. And from the second turn of a chat on, when the
weights are repacked already, the CPU needs 25 ms a token against int8's 0.72 s
and 16 ms: level near 75 tokens.

**The whole run**, 127 tokens of Q8_0 prompt, turned rounds, prompt + decode in
seconds (build 1a644cf):

| | `CHARSIU_NPU=0` | default |
|---|---:|---:|
| 16 tokens decoded, 2 rounds | 4.0 + 2.3 = 6.4 | 2.7 + 3.3 to 3.5 = 6.0 and 6.3 |
| 128 tokens decoded, 7 rounds | 4.0 + 19.0 to 19.4 = 23.0 to 23.4 | 2.7 + 19.9 to 20.3 = 22.6 to 23.1, and once 23.9 |

The 23.9 ran at a mean clock of 1.46 GHz, the others at 1.52 to 1.55. So the
first token comes 1.3 s sooner and the whole reply a little sooner or level.

That needs the layers repacked over the first tokens, as for Q4_0. Q8_0 used to
wait for 128 tokens behind an NPU prompt: one such run took 26.6 s at a throttled
1.3 GHz and two others reached 77 C, because decoding from the file's layout is a
little slower and a good deal hotter. The output head (0.43 of the 1.30 s) waits
for 256 tokens, as on the CPU alone.

**How it got here.** On the same 141-token Q8_0 prompt, before the CPU's new
prompt kernels:

| | seconds | runs |
|---|---:|---:|
| 315aa75: q, o, gate and down in fp16, scalar packing | 14.1 - 15.0 | 7 |
| `CHARSIU_NPU356X_PIPE=1`: packing on the pool while the NPU works | 9.8 - 10.1 | 5 |
| and `CHARSIU_NPU356X_KVUP=1`: all seven projections | 4.8 - 4.9 | 11 |
| and int8, each slice's four largest inputs on the CPU | 3.0 - 3.2 | 3 |

- **k, v and up never reached the NPU.** Their entry, `matmul_rows_same_x`, did
  not ask this backend, and a third of a layer's weights ran on the CPU a row
  at a time. Every log said so: 112 calls for a 28-layer prompt is four a
  layer. A count that is not the one expected is worth a minute.
- **The weights are packed once a chunk**, and the chunk was 80 rows: 564
  tokens took int8 18.5 s. With 512 rows it is 14 to 16 s, most of it
  attention, which is the CPU's.
- r545's "GB/s of weights" is twice the real figure: `rk3588_weight_bytes` is
  Mesa's allocation, twice what the CNA reads.
- fp16 with k, v and up on the NPU stopped paying when the CPU got its repacked
  kernels: 24.9 and 25.3 s against 22.8 and 23.1 at 564 tokens, Q4_0.

`CHARSIU_NPU356X_INT8=0` is the fp16 path of v0.4.0 for every file it took, with
the same logits hashes on long.txt and long2.txt.

## int8 needs its outliers taken out

int8 has one scale for the 1024 inputs of a (row, K slice). With all seven
projections in int8 SmolLM2-1.7B's perplexity rose by a third. Taking the four
largest inputs of each slice out of the codes and multiplying them on the CPU
(`CHARSIU_NPU356X_I8_TOP=4`) brings the rise down to a few percent. Four was picked
on excerpts of a book that no evaluation uses; these are other texts, 512
tokens, every row on the NPU, on `src/npu356x_sim.c` (`tests/ci_r356x_ppl.sh`):

| | CPU | fp16 | int8 | int8, 4 out |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0, long | 34.28 | 34.38 | 35.80 | **34.78** |
| Qwen3-0.6B Q8_0, long2 | 50.78 | 50.62 | 52.76 | **51.03** |
| SmolLM2-1.7B Q4_0, long | 14.44 | 14.68 | 19.62 | 14.89 |
| SmolLM2-1.7B Q4_0, long2 | 20.93 | 21.29 | 27.78 | 21.39 |
| gemma-3-1b Q4_0, long | 49.65 | 50.07 | 48.44 | 49.60 |
| gemma-3-1b Q4_0, long2 | 73.47 | 73.39 | 70.51 | 71.94 |

The two in bold are the TaishanPi 1M's own, 34.7750 and 51.0261, and the
simulator gives the same digits: the shift before the fp16 output rounds half to
even, as 512 of 512 cells of two raw dumps do. (The fp16 column is the
simulator's fp32 sum, close and not equal; the plain int8 one was taken when it
still floored.) On the board with 256 tokens, long and long2:

| | CPU | fp16 | int8 default |
|---|---:|---:|---:|
| SmolLM2-1.7B Q4_0 | 11.71 22.67 | 11.90 23.21 | 12.27 23.62 |
| gemma-3-1b Q4_0 | 36.28 90.23 | 36.45 89.75 | 37.35 89.50 |

SmolLM2 loses most, 4 to 5%. Both pass six short chat prompts as fp16 does. As
Q4_0 files neither reaches the NPU by default; they are here because their
outliers are the worst known. Speed in int8 against the CPU before its new prompt
kernels, 126 and 123 tokens: SmolLM2 11.3 and 11.7 s against 16.3, gemma 5.6
against 6.6 and 6.8.

As a Q8_0 file gemma-3-1b does go to the NPU. On the board, 256 tokens of long and
long2: CPU 30.71 and 67.66, fp16 30.78 and 66.53, int8 30.51 and 67.60; six of six
short chat replies in both. The file is 1.07 GB and the board has 2, so neither
arm keeps all of it in memory: a 123-token prompt and 16 tokens took 8.9, 9.8 and
13.0 s by default and 14.2, 15.1 and 25.4 s with `CHARSIU_NPU=0`. Behind an NPU
prompt such a file is not repacked early. With that it took 11.0 s once and 27.6
once, because the copy pushed the file's pages out while decode still read them.

Q8_0 files run on the board: Qwen3-0.6B and gemma-3-1b. On the simulator also
Llama-3.2-1B (long and long2: CPU 20.09 and 30.94, int8 20.03 and 30.95) and
SmolLM2-360M (22.30 and 29.46, 22.16 and 29.38). Those score every row through
the NPU. A prompt of 257 tokens there and the next 255 decoded on the CPU, as a
run is: Qwen3-0.6B 36.93 and 42.53 on the CPU, 36.96 and 42.63 in int8; Llama
26.24 and 28.66, 26.38 and 28.61; SmolLM2-360M 27.19 and 23.84, 27.33 and 23.66.

Chat (tests/chat_quality.sh, Qwen3-0.6B Q8_0, int8 from 24 rows): 14 of 15 greedy
replies and 15 of 15 sampled, as in fp16, and the same one missed (7 x 8).
With every prompt on the NPU (`CHARSIU_NPU356X_MIN=8`) the sampled ones are 15 of 15
again.

The accumulator leaves through an fp16 cell, so a large one overflows, and its
row goes back to the CPU. At r545's shift gemma lost 1200 to 1400 rows of 512
tokens that way; two more bits (`CHARSIU_NPU356X_I8_GUARD=2`) left none, and
perplexity did not move.

## Tried: fewer cache walks

`CHARSIU_NPU356X_LEAN=1` skips the PREP_BO and FINI_BO that have nothing to do.
Same logits hash, and 1 to 2% of the prompt over three interleaved rounds,
where the pack takes 1.1 s of 3.0. The syncs are not what the pack costs. Off.

## Tried: the packs on disk

A file of the packed int8 weights (442 MB for Qwen3-0.6B), read back only where
it is in the page cache: the eMMC reads 182 MB/s, 2.4 s for what packing does
in 1.1. All 448 chunks came from memory and the prompt was no faster: 127
tokens in 2.6 and 3.5 s against 2.7, 3.4 and 3.4 without it on Q4_0, 3.6 and
3.6 against 2.8, 3.6 and 3.6 on Q8_0. Copying 442 MB into the device's buffers
took 0.6 to 1.1 s by itself, so the pack costs memory traffic, not arithmetic.
Dropped. (Timed while something logged in every 10 s, see below, which is where
the two groups come from.) Packs left on the device (`CHARSIU_NPU356X_CACHE=1`) take the second
prompt of a process to 2.3 s and cost 0.9 s and 440 MB on the first.

## Heat, and timing on this board

The TaishanPi 1M throttles from 70 C, idles at about 59 C under the performance
governor, and one 14-second CPU run takes it from 61 to 73 C. A round without
pauses reached 92 C before the board reset; heat is the likely cause, not a
proven one. Cool before every run, compare only arms that kept the same clock,
and hold long decodes: `tests/board_r356x.sh` does all three.

Runs of one arm fell into two groups 0.4 to 0.7 s apart while something logged
in every 10 s and a script started three processes five times a second to read
the clocks. Without the logins and with one `read` every 0.5 s they did not
come back. The first run of a model after another one reads its file from the
eMMC (182 MB/s): read the file first, or drop that run.
