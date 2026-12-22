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

## The prompt backend on a stock setup (2026-12-23)

TaishanPi 1M (RK3566), Armbian 7.3.9, CPU governor performance, the NPU's
devfreq left alone (`simple_ondemand`, 200-700 MHz; r536 and r545 pinned it at
700). Qwen3-0.6B Q8_0, a 141-token prompt, `tests/board_r356x.sh speed`: a
fresh process a run, so packing the weights is in the time. The board throttled
in every arm, to a lowest CPU clock of 1.1-1.4 GHz.

| | prompt, seconds | runs |
|---|---:|---:|
| dev 315aa75: q, o, gate and down on the NPU, scalar packing | 14.1 - 15.0 | 7 |
| `CHARSIU_NPU356X_PIPE=1`: packing on the pool, while the NPU works | 9.8 - 10.1 | 5 |
| and `CHARSIU_NPU356X_KVUP=1`: all seven projections | 4.8 - 4.9 | 11 |
| and int8 (`CHARSIU_NPU356X_INT8=1`) | 2.7 | 6 |
| and int8's four largest inputs a slice on the CPU (`_I8_TOP=4`) | 3.0 - 3.2 | 3 |

PIPE is exact: the logits hash of long.txt and long2.txt is dev's. The others
change the numbers.

Why the old one was slow:

- **k, v and up never reached the NPU.** Their entry, `matmul_rows_same_x`, did
  not ask this backend, and a third of a layer's weights ran on the CPU a row
  at a time. Every log said so: 112 calls for a 28-layer prompt is four a
  layer. A count that is not the one expected is worth a minute.
- **The scalar pack cost the same for 28 rows as for 141**, so a 28-token
  prompt took 5.4 s on the NPU and 3.0 s on the CPU. It is 1.6 s in fp16 now.
- r545's "GB/s of weights" is twice the real figure: `rk3588_weight_bytes` is
  Mesa's allocation, twice what the CNA reads.

The devfreq governor polls every 50 ms and lowers the rate below 50% load, and
the NPU waits for the CPU part of the time: at 700 MHz in 14 of 17 samples of
the fp16 arm and 8 of 10 of the int8 arm. What a pinned clock is worth has not
been measured on this code.

## int8 needs its outliers taken out

int8 has one scale for the 1024 inputs of a (row, K slice). With all seven
projections in int8, perplexity over a text rose by up to 6%. Taking the four
largest inputs of each slice out of the codes and multiplying them on the CPU
(`CHARSIU_NPU356X_I8_TOP=4`) leaves it within 1% of the CPU's there. Four was picked
on excerpts of a book that no evaluation uses; these are other texts, 512
tokens, every row on the NPU, on `src/npu356x_sim.c` (`tests/ci_r356x_ppl.sh`):

| | CPU | fp16 | int8 | int8, 4 out |
|---|---:|---:|---:|---:|
| Qwen3-0.6B, long | 34.28 | 34.38 | 35.80 | 34.49 |
| Qwen3-0.6B, long2 | 50.78 | 50.62 | 52.76 | 50.96 |
| Llama-3.2-1B, long | 20.09 | 19.99 | 20.29 | 20.03 |
| Llama-3.2-1B, long2 | 30.94 | 30.85 | 31.20 | 30.87 |
| SmolLM2-360M, long | 22.30 | 22.26 | 23.62 | 22.21 |
| SmolLM2-360M, long2 | 29.46 | 29.29 | 31.19 | 29.63 |

On the TaishanPi 1M, Qwen3-0.6B Q8_0, long and long2: CPU 34.28 and 50.78, fp16
34.38 and 50.62, int8 with four out 34.71 and 51.31 (+1.3% and +1.0% on the
CPU). The simulator is close and not equal: 34.38, 35.80 and 34.49 on long.txt
for fp16, int8 and four out, where the board has 34.38, 35.77 and 34.71.

## Tried: fewer cache walks

`CHARSIU_NPU356X_LEAN=1` skips the PREP_BO and FINI_BO that have nothing to do.
Same logits hash, and 1 to 2% of the prompt over three interleaved rounds,
where the pack takes 1.1 s of 3.0. The syncs are not what the pack costs. Off.

## Heat

The TaishanPi 1M throttles from 70 C, idles at about 59 C under the performance
governor, and one 14-second CPU run takes it from 61 to 73 C. One round run
without pauses reached 92 C before the board reset; heat is the likely cause,
not a proven one. Cool before every run, compare only arms that kept the same
clock, and hold long decodes: `tests/board_r356x.sh` does all three.
