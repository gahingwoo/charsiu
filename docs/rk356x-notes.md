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
repacks the weights four rows at a time (what and why: the last section of
rk3576-port-notes.md). The text is the same as before.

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

What it costs: the first use of the weights repacks them, 0.6 GB in 1.2-1.3 s
for the Q8_0 file here (A72: 0.63-0.88 s, Q4_0 0.26-0.31 s), once a run and
inside the prompt's time, so a one-token prompt with a short Q8_0 answer is
slower than before. Peak memory goes from 424 to 503 MB for Q4_0 and from 705
to 857 for Q8_0, and those bytes are anonymous where the file's pages could be
dropped. A tensor is left as it is when memory is short, and all copies are
given back when a filling context needs the room (cpukern_room).

THE BOARD HAS NO FAN. Arms run back to back took it to 92 C, and it reset
(the critical trip is 95 C). tools/cpu_kit.sh cools before every arm and stops
at 78 C.
