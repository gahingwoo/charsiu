# RK3588: the first day on a board

Everything on branch rk3588/llm is proven on the desk only. The emitter is
register-word identical to rocket-userspace (tools/rk3588_rku_diff.sh), and the
w8a8 backend equals npu_matvec to the float bit through src/npu3588_sim.c
(tests/npu3588_host.c, 56 cases; charsiu_ppl_r88sim logits fnv64
f0073e7c9771faf8 on Qwen3-0.6B-Q4_0, long.txt, -n 64). None of it has run on
silicon. The order below stops at the first step that fails, because every
later step reads the earlier one's result.

## 0. The board

- Kernel with accel/rocket for rk3588 (mainline). Expect three nodes:
  `ls /dev/accel/` gives accel0..2, and `dmesg | grep -i rocket` shows three
  cores probing with no IOMMU fault.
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
- LCKFB TaishanPi 4M: its device tree (rk3588-lckfb-tspi-4m.dts) is
  `"lckfb,tspi-4m-rk3588", "rockchip,rk3588"` and enables rknn_core_0..2 and
  rknn_mmu_0..2 with npu-supply, sram-supply and pd_npu's domain-supply on
  vdd_npu_s0 (RK8602 on i2c1 at 0x42), as the ROCK 5B does, so device.c reads
  it as an rk3588 from either the core or the machine compatible. No overlay
  is needed. The kernel config is the gap: the TaishanPi 4M build as of
  2026-12-08 has `# CONFIG_DRM_ACCEL is not set`, so rocket is not built.
  It needs CONFIG_DRM_ACCEL=y and CONFIG_DRM_ACCEL_ROCKET=m (ROCKCHIP_IOMMU,
  ROCKCHIP_PM_DOMAINS and REGULATOR_FAN53555 are already on).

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
f0073e7c9771faf8. `CHARSIU_NPU_W4V=0` is required: the backend refuses int4,
and with W4V on the RK3576 path would be asked for. A refused call falls back
to the CPU silently, so read the "refused to the CPU" count on stderr: a hash that matches
because every call was refused is not a pass.

## 4. Then, and only then, speed

- One core, token loop and --batch, against the CPU w8a8 arm in the same boot,
  interleaved, three reps (board_arms.sh).
- Read the per-call floor first (submit plus wait on an empty job), since on
  the RK3576 that floor decided decode.
- The three-core split is a marked hook (NPU3588_CORES, struct r88_core), not
  written. Write it after one core is exact and timed.

## What is not supported on this backend yet

int4, AWQ, grouped int8, A16, the fp16 attention mirror and speculation. Each
is refused and falls back to the CPU, and charsiu_run says speculation is off.
