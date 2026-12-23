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
