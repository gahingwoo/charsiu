# RK3588: the first day on a board

The emitter is register-word identical to rocket-userspace
(tools/rk3588_rku_diff.sh), and the w8a8 backend equals npu_matvec to the
float bit through src/npu3588_sim.c (tests/npu3588_host.c, 56 cases on one
core and 68 more split over two and three; charsiu_ppl_r88sim logits fnv64
f0073e7c9771faf8 on Qwen3-0.6B-Q4_0, long.txt, -n 64, on one, two and three
cores).

On silicon, 2026-12-10, LCKFB TaishanPi 4M (RK3588, 8 GB), Armbian edge
7.3.8, mainline rocket: steps 0 to 4 below pass. charsiu_ppl gives
f0073e7c9771faf8 on the CPU and on the NPU at one, two and three cores, token
loop and --batch, with no call refused, and a three-core run raises all three
NPU interrupt lines. Speed (step 5), one boot, CPU governor `performance`
(the `ondemand` governor throttled every CPU arm 2-3x in r435-r444, so the CPU
figures from those rounds are low), 4 threads on the A76, NPU on three cores
with DVFS up to 1 GHz, 164-token prompt then 64 tokens (r445):

    model         llama.cpp CPU Q4_0     charsiu CPU w8a8     charsiu NPU w8a8
    Qwen3-0.6B    56.1 tok/s, 0.56 s     20.6, 3.3 s          22.7, 0.62 s
    Llama-3.2-1B  30.0, 1.02 s           15.4, 7.5 s          16.2, 0.81 s
    Qwen3-1.7B    19.3, 1.69 s           10.8, 10.2 s         11.3, 1.09 s

llama.cpp's Q4_0 CPU path decodes 1.7-2.5x faster than the NPU (no int4 on
the RK3588 NPU, so int8 weights are twice the bytes); the NPU wins the prompt
from 1B up. Mainline pins the NPU at 200 MHz; the NPU column needs Igor
Paunovic's posted, unmerged rocket DVFS series. What got the NPU there: a
second out/reg scratch for the output projection, q/k/v and gate/up as one job
a core, packing at load, the host side on the thread pool, lean sync, layout w
for prompts, and weight streaming for decode (section 5b). At 600 MHz and
above a decode call is bytes, not tasks.

The order below stops at the first step that fails, because every
later step reads the earlier one's result.

## 0. The board

- Kernel with accel/rocket for rk3588 (mainline). Expect one node,
  `/dev/accel/accel0`, for all three cores: rocket registers one device and
  its scheduler hands each fd's jobs to whichever core is free. `dmesg | grep
  -i rocket` should show three cores probing with no IOMMU fault.
- `charsiu-doctor` must name the SoC rk3588 (device.c reads
  `rockchip,rk3588-rknn-core` or the machine compatible). If it says other or
  unknown, stop: the SoC guard keeps the NPU closed and everything falls back
  to the CPU. `CHARSIU_SOC=rk3588` overrides it, but only once the DT is
  understood.
- Copy the models and tests/corpus/long.txt to the board, as on the CM5.
- The kit: `make rk3588-kit` puts the static binaries, long.txt, this file,
  charsiu-doctor and tools/rk3588_day_one.sh (as run-day-one.sh) in one
  directory with a SHA256SUMS. `./run-day-one.sh Qwen3-0.6B-Q4_0.gguf` runs
  steps 0 to 3 below in order and stops at the first failure.
- LCKFB TaishanPi 4M: boot the Armbian **edge** kernel, not vendor. The
  board config (config/boards/lckfb-taishanpi-4m.csc, Armbian branch
  lckfb-taishanpi-4m-followup) is `KERNEL_TARGET="vendor,edge"`. Vendor is
  Rockchip's 6.1 kernel with its own rknpu driver (CONFIG_ROCKCHIP_RKNPU=y)
  and no accel/rocket, so it has no /dev/accel and charsiu stays on the CPU.
  Edge is rockchip64 7.3, and its config/kernel/linux-rockchip64-edge.config
  has CONFIG_DRM_ACCEL=y, CONFIG_DRM_ACCEL_ROCKET=m, CONFIG_ROCKCHIP_IOMMU=y
  and CONFIG_REGULATOR_FAN53555=y. Its device tree
  (patch/kernel/archive/rockchip64-7.3/dt/rk3588-lckfb-tspi-4m.dts) is
  `"lckfb,tspi-4m-rk3588", "rockchip,rk3588"` and enables rknn_core_0..2 and
  rknn_mmu_0..2 with npu-supply, sram-supply and pd_npu's domain-supply on
  vdd_npu_s0 (RK8602 on i2c1 at 0x42), as the ROCK 5B does, so device.c reads
  it as an rk3588 from either the core or the machine compatible. No overlay
  is needed. (An earlier note here called the kernel config a gap; that was
  a mainline build tree used only to check the DTS, not the image the board
  runs.)

## 1. The int8 control (Mesa's program)

    rk3588_gemm_test

The w = h = 4 control runs first. If it does not pass, the emitter or the
kernel is wrong and no other row means anything. The rotated-B control must
come out mostly wrong, or a PASS is void.

## 2. The int32 accumulator (rocket-userspace's program)

    rk3588_gemm_test --i32 64 32
    rk3588_gemm_test --i32 1024 256
    rk3588_gemm_test --i32 --tiled 2048 2048

The oracle has no tolerance: every int32 must equal the CPU sum. One wrong
value is a failure. The rows that decide are the control and the w = 1 rows,
the only layout the backend emits; the w > 1 rows are reported, not gated.

The shapes are ones the emitter takes. Untiled, `--i32 1024 2048` is refused
at every row (one task holds at most 288 channels at K = 1024, 128 at
M = 32), so the control "fails" without reaching the NPU; 256 is the widest
that every row fits. Tiled, an explicit tile of 512 at K = 2048 fits no
task (the widest is 128), so `--tiled 2048 2048 512` plans no tiling; the
default tile is used instead, 16 tiles of 128. If this fails while step 1 passes, retry with
`--no-slack`, then rerun tools/rk3588_rku_diff.sh on the desk at the failing
shape (it diffs our words against rocket-userspace's encoder, no board needed).

## 3. The backend against the CPU, bit for bit

    E="CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0"
    env $E CHARSIU_NPU=0 charsiu_ppl Qwen3-0.6B-Q4_0.gguf long.txt -n 64
    env $E CHARSIU_NPU=1 charsiu_ppl Qwen3-0.6B-Q4_0.gguf long.txt -n 64
    env $E CHARSIU_NPU=1 charsiu_ppl Qwen3-0.6B-Q4_0.gguf long.txt -n 64 --batch

All three must print the same logits fnv64, and the desk says it is
f0073e7c9771faf8. This step is one core: CHARSIU_NPU3588_CORES unset or 1
(run-day-one.sh sets 1). `CHARSIU_NPU_W4V=0` is required: the backend refuses int4,
and with W4V on the RK3576 path would be asked for. A refused call falls back
to the CPU silently, so read the "refused to the CPU" count on stderr: a hash that matches
because every call was refused is not a pass.

## 4. The same on two and three cores

    for c in 2 3; do
      env $E CHARSIU_NPU=1 CHARSIU_NPU3588_CORES=$c charsiu_ppl Qwen3-0.6B-Q4_0.gguf long.txt -n 64
      env $E CHARSIU_NPU=1 CHARSIU_NPU3588_CORES=$c charsiu_ppl Qwen3-0.6B-Q4_0.gguf long.txt -n 64 --batch
    done

Only after step 3 passes. CHARSIU_NPU3588_CORES (1 to 3, default 1; any
other value is refused on stderr and read as 1) opens one fd a core, gives
each core a disjoint share of every tensor's output channels (packed only on
that core, so the weights take one copy in all), and submits one job a core
a call before waiting on any. All four runs must print f0073e7c9771faf8 with
0 refused to the CPU and no "OFF after a failure". Also read the
"rk3588 NPU per core" line: every core must show jobs and tasks. On the desk
the token loop gives 7119 jobs on every core (18459 tasks each on three
cores, 18837 on two; with the decode defaults of 5b off, 55188 and 69552)
and --batch 113 jobs on every core (898 tasks each on three, 1137 on two). A matching hash with one core doing everything is not
a pass. If two passes and three does not, keep the failing log and dmesg:
the three fds share the rocket scheduler, and which core runs a job is
rocket's choice, not the fd's.

## 5. Then, and only then, speed

- One core, token loop and --batch, against the CPU w8a8 arm in the same boot,
  interleaved, three reps (board_arms.sh).
- Read the per-call floor first (submit plus wait on an empty job), since on
  the RK3576 that floor decided decode.
- Then the same on two and three cores (CHARSIU_NPU3588_CORES), each only
  after step 4 passed at that count. Splitting a share into tiles costs
  tasks: on the desk the token loop runs 20034 tasks on one core, 37674 on
  two and 55377 on three, because each share is cut on its own (with the
  decode defaults of 5b off: 135576, 139104 and 165564).

### 5a. Batched prefill: the layout of M

A batched call has always put its M rows on the input HEIGHT (w = 1, h = M),
the layout rocket-userspace runs. rk3588_gemm_bench times one job of the
backend's shape in any layout and checks its int32 output exactly against
the CPU first, so a fast wrong layout prints FAIL and no time:

    ./run-bench-sweep.sh 50 > sweep.txt
    ./rk3588_gemm_bench --k 1024 --n 3072 --m 128 --layout w --cores 3 --reps 50

--layout is h (w = 1), w (M on the width, h = 1), wh (h = 4), whN (h = N) or
WxH. The backend takes the same choice for batched calls only, decode stays
w = 1 (h = 1 by default since r443, 5b):

    CHARSIU_NPU3588_LAYOUT=h|w|wh|whN    default w (r442); anything else refused, read as w
    CHARSIU_NPU3588_LEAN_SYNC=1          skip PREP_BO on in/reg and FINI_BO on out

Both must pass step 3's hash (and 0 refused) at one and three cores before a
time means anything; on the desk every value gives f0073e7c9771faf8. PREP_BO
and FINI_BO take only a handle and sync the whole BO (rocket_accel.h), so
their cost is the buffer's size; a batched call now has scratch of its own,
so decode's buffers stay decode-sized.

### 5b. Decode: tasks, the cube, the K slice, the host floor

Decode at 600 MHz and above is bytes plus a floor: one core streams a
whole-tile 3072x1024 at about 6.5 GB/s and the 151936x1024 head on three
cores reaches about 18.5 GB/s, but every task costs about 13 us of idle NPU
(rocket submits the next task of a job from its irq thread,
drivers/accel/rocket/rocket_job.c, rocket_job_handle_irq) and a small call
sits on about 100 us a round. With whole tiles the desk counts 876 tasks a
token a core at three cores, 176 of them the head (tiles of 288 at
K = 1024). Six knobs, each exact on the desk on and off (f0073e7c9771faf8, 0
refused, 1/2/3 cores, token and --batch, each alone and all together):

    CHARSIU_NPU3588_STREAM=0|1|2     default 1: one decode task per K slice covers up
                                     to 4096 channels, the weights streaming through
                                     the CBUF; 2 = batched too; 0 = whole tiles
    CHARSIU_NPU3588_STREAM_NT=N      the widest streamed task (32..4096, default 4096)
    CHARSIU_NPU3588_DECODE_H=1|0     default 1: decode's row is a 1 x 1 cube; 0 (or 4)
                                     pads it to 4 rows, as before r443
    CHARSIU_NPU3588_KSLICE=K         K slice at pack time (default 1024; 3072 = whole K
                                     for Qwen3-0.6B); batched rows a job shrink to fit
    CHARSIU_NPU3588_REGCACHE=1|0     default 1: decode streams emitted once a key, reused
    CHARSIU_NPU3588_FLAG_WAIT=1|0    default 1: poll a one-page output, not the whole out

STREAM=1, DECODE_H=1, REGCACHE=1 and FLAG_WAIT=1 are the defaults since r443
(TaishanPi 4M, same boot, interleaved, three cores, text identical in every
arm; all four together exact at one and three cores, token and --batch).
run-decode-ab.sh, Qwen3-0.6B, -n 64 --spec 0, three reps, tok/s:

    all off 18.63-18.67   STREAM=1 21.29-22.26   DECODE_H=1 18.83-19.07
    STREAM+DECODE_H 21.43-22.36   the four + KSLICE=3072 22.65-23.33

A 164-token prompt then decode, two reps, with DECODE_H=1 REGCACHE=1
FLAG_WAIT=1 on every arm:

                          0.6B prompt / decode      1.7B prompt / decode
    STREAM off            835, 879 ms / 18.3        1279, 1250 ms / 8.28, 8.23
    STREAM=1              847, 877 ms / 22.5, 21.3  1209, 1318 ms / 11.03, 11.00
    STREAM=1 KSLICE=3072  766, 750 ms / 23.2, 22.7  1446, 1462 ms / 11.3, 11.2
    STREAM=2              848, 849 ms / 21.0, 21.8  1528, 1488 ms / 10.9

So KSLICE stays 1024 (it costs Qwen3-1.7B's prompt) and STREAM=2 stays
opt-in; STREAM=2 with KSLICE was worse still. In the decode bench streaming
was faster at M = 1 in every shape, the three-core head streamed 22-27 GB/s,
and one core streamed 4096x4096 at 9.5-10.1 GB/s.

Streaming is rocket-userspace's int8 default (mm_cbuf, stream_on_geom; their
gemv_bw_probe measures decode-shape streaming), and the stream is
register-identical to their gen_gemm_int8 at 48 streamed shapes
(tools/rk3588_rku_diff.sh DIR --stream). With STREAM=1 the desk token loop
runs 293 tasks a token a core at three cores instead of 876 (209 with
KSLICE=3072 as well). The decode
bench (run-decode-bench.sh) times every knob the bench can express at the
decode shapes; run-decode-ab.sh runs charsiu_run arms interleaved.

rocket-userspace's README also says the NPU reads DDR at half rate behind a
boot loader that does not program SPLL (center interconnect clock): one core
streams int8 4096x4096 at about 10.4 GB/s with it, 5.4 without. The decode
bench's 4096x4096 row at one core with --stream 4096 answers that for a
board's U-Boot: 9.5-10.1 GB/s on the TaishanPi 4M (r443), so SPLL looks
programmed there.

## What is not supported on this backend yet

int4, AWQ, grouped int8, A16, the fp16 attention mirror and speculation. Each
is refused and falls back to the CPU, and charsiu_run says speculation is off.
