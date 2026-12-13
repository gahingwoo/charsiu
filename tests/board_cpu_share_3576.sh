#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# THE RK3576 CPU SHARE OF DECODE, PRICED BEFORE IT IS JUDGED.
#
# Round 371 ran CHARSIU_NPU_CPU_FRAC on one A72 and lost 42% at 0.10 (12.33 ->
# 7.20 tok/s): one thread dequantising int4 was about sixteen times slower a
# row than the NPU. The RK3588 got +3..6% (r462) once the share ran on the
# pool's four cores. This build cuts the RK3576 share across the pool
# (CHARSIU_NPU_CPU_POOL, default on; the bits are the same as one thread, see
# tests/cpu_rows_pool.c) and prints the share's price at exit:
#   charsiu NPU: CPU share (...): R rows in C calls, T ms, X us a row, Y us a call
#
# What this measures, per model, interleaved, two reps, cool gate 65 C:
#   f0       CHARSIU_NPU_CPU_FRAC=0 (the control: no share)
#   p03/p06/p10   0.03/0.06/0.10 on the pool, head 0
#   s06      0.06 on ONE thread (CHARSIU_NPU_CPU_POOL=0), head 0
#   h06      0.06 on the pool, head 0.06 too
# --spec 0, -n 128 --ignore-eos, a short prompt. THE PROMPT IS NOT A RESULT
# HERE: a tensor with a CPU share refuses the batched path ("batched cannot
# split rows with the CPU") and the prompt runs a row at a time. Only decode
# tok/s, the text hash and the price line count.
#
# The text WILL differ between f0 and the share arms (the CPU's fp32 sum is not
# the NPU's), and must NOT differ between p06 and s06 (same rows, same kernel).
#
# usage: sh board_cpu_share_3576.sh [charsiu_run] [zoo dir]
#   default ~/charsiu_run.port3576 and /home/gahingwoo/zoo
set -u
RUN=${1:-$HOME/charsiu_run.port3576}
ZOO=${2:-/home/gahingwoo/zoo}
E="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_DIAG=1"
P="Explain in three paragraphs what a neural processing unit does."
OUT=${OUT:-$HOME/cpushare-3576}
mkdir -p "$OUT" && cd "$OUT" || exit 1

[ -x "$RUN" ] || { echo "no $RUN (scp -O build/charsiu_run.aarch64 there first)"; exit 1; }
cool() {
	w=0
	while [ "$(cat /sys/class/thermal/thermal_zone1/temp)" -gt 65000 ] && [ $w -lt 300 ]; do
		sleep 5; w=$((w + 5))
	done
}
temp() { echo $(( $(cat /sys/class/thermal/thermal_zone1/temp) / 1000 )); }

echo "# cpushare-3576 $(date -u +%FT%TZ) $(uname -r) $($RUN --version 2>&1 | head -1)"
echo "# governor $(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_governor) npu $(cat /sys/kernel/debug/clk/clk_rknn_dsu0/clk_rate 2>/dev/null || echo '?')"

arm() {   # name, env...
	name=$1; shift
	cool
	t0=$(temp)
	env $E "$@" "$RUN" "$ZOO/$M.gguf" -n 128 -t 4 --spec 0 --ignore-eos -p "$P" > o.txt 2> e.txt
	rc=$?
	txt=$(sed '/^\[load/,$d' o.txt | sha256sum | cut -c1-8)
	gen=$(grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' o.txt e.txt | head -1 | sed 's/^[^:]*://')
	price=$(grep -o 'CPU share (.*' e.txt | head -1)
	refuse=$(grep -c 'batched cannot split' e.txt)
	[ "$name" = f0 ] && cp e.txt "f0-$M.err"
	echo "$M $name rep$rep rc=$rc text $txt | $gen | ${t0}->$(temp)C | refused-batched $refuse | ${price:-no share}"
}

for M in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
	[ -f "$ZOO/$M.gguf" ] || { echo "skip $M: not in $ZOO"; continue; }
	for rep in 1 2; do
		arm f0  CHARSIU_NPU_CPU_FRAC=0
		arm p03 CHARSIU_NPU_CPU_FRAC=0.03 CHARSIU_NPU_CPU_FRAC_HEAD=0
		arm p06 CHARSIU_NPU_CPU_FRAC=0.06 CHARSIU_NPU_CPU_FRAC_HEAD=0
		arm p10 CHARSIU_NPU_CPU_FRAC=0.10 CHARSIU_NPU_CPU_FRAC_HEAD=0
		arm s06 CHARSIU_NPU_CPU_FRAC=0.06 CHARSIU_NPU_CPU_FRAC_HEAD=0 CHARSIU_NPU_CPU_POOL=0
		arm h06 CHARSIU_NPU_CPU_FRAC=0.06 CHARSIU_NPU_CPU_FRAC_HEAD=0.06
	done
done
echo "# the NPU's own rate beside the price lines, from each model's last f0 arm"
for f in f0-*.err; do
	[ -f "$f" ] || continue
	echo "$f: $(grep -o 'us a call = .*' "$f" | head -1)"
	echo "$f: $(grep -o 'rk3576 NPU staged: .*' "$f" | head -1)"
done
echo CPUSHARE3576DONE
