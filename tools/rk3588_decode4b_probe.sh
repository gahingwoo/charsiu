#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Where a Qwen3-4B W4A8 decode token goes on the RK3588 (TaishanPi 4M), at
# 512 and 3800 tokens of history, and what the four-query decode attention
# kernel (CHARSIU_ATTN_QUAD, exact) and its fused opt-in (CHARSIU_DATTN_FMA=1,
# not exact) buy there. One boot, nothing else on the NPU.
#
#   ./run-decode4b.sh Q4BKIT MODEL [REPS] 2>&1 | tee d4b.txt
#
# Q4BKIT is the r503 kit directory (p512.txt, p3800.txt and
# Qwen3-4B-Q8_0.gguf.aclip are read from it); MODEL is Qwen3-4B-Q8_0.gguf.
# The binaries come from THIS directory: charsiu_run (the new build),
# dattn_bench and charsiu_membw. REPS defaults to 2.
#
# Parts:
#   A  the machine: governors, NPU and DDR devfreq, CPU read bandwidth
#      (charsiu_membw, 1 and 4 readers on the A76s, 4 on all eight)
#   B  the decode attention alone at the 4B's shape (36 layers, 8 kv heads,
#      32 query heads, head_dim 128) at 576 and 3864 positions, the average
#      live context of decode128 after 512 and 3800: old fp32 / grouped
#      fp32 / half cache through the scratch (QUAD=0, r503) / quad / quad+fma
#   C  stage tables (CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1), one run each:
#      QUAD=0 and quad at p512 and p3800, and quad after a one-word prompt
#      (whose per call backend lines are decode's alone), -n 128
#   D  timing, REPS interleaved, no stage clocks: base (QUAD=0, the r503
#      config), quad, qfma at p512 and p3800; and the CPU share of decode
#      calls at p512 under quad: CPU_FRAC 0 (the NPU alone), 0.15, 0.35
#      (0.25 is the W4 default, the quad arm); and at p3800 the decode
#      attention on the NPU over the long-prompt mirror (CHARSIU_NPU3588_DATTN=1,
#      not exact, from LATTN_MIN = 1024 positions on)
#
# The quad arm must print the SAME text hash as base at both lengths (it is
# bit exact); qfma's may differ (it rounds each product once).
#
# A wait that times out turns the NPU off for that process ("failed on
# core"); this script then STOPS. Reboot the board before using the NPU again.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
QK=${1:?usage: run-decode4b.sh Q4BKIT MODEL [REPS]}
MF=${2:?usage: run-decode4b.sh Q4BKIT MODEL [REPS]}
REPS=${3:-2}
RUN=$HERE/charsiu_run
M=Qwen3-4B-Q8_0
for f in "$MF" "$QK/$M.gguf.aclip" "$QK/p512.txt" "$QK/p3800.txt" "$RUN" \
	"$HERE/dattn_bench" "$HERE/charsiu_membw"; do
	[ -f "$f" ] || { echo "missing $f"; exit 2; }
done

# the r503 W4 arm, every knob named
W4="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 \
CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024 \
CHARSIU_NPU_W4_ACLIP=$QK/$M.gguf.aclip CHARSIU_NPU_W4_GROUP_TAIL=1 \
CHARSIU_NPU_INT8_LAYERS=1:ffn_down \
CHARSIU_NPU3588_DATTN=0 CHARSIU_NPU3588_LATTN_KB=512 CHARSIU_NPU3588_DATTN_DCC=0"
# (the defaults before 2026-12-13 named, so every arm stays the arm it was)
arm_env() { # ARM
	case $1 in
	base) echo "$W4 CHARSIU_ATTN_QUAD=0 CHARSIU_DATTN_FMA=0" ;;
	quad) echo "$W4 CHARSIU_ATTN_QUAD=1 CHARSIU_DATTN_FMA=0" ;;
	qfma) echo "$W4 CHARSIU_ATTN_QUAD=1 CHARSIU_DATTN_FMA=1" ;;
	npua) echo "$W4 CHARSIU_ATTN_QUAD=1 CHARSIU_DATTN_FMA=0 CHARSIU_NPU3588_DATTN=1" ;;
	f0)   echo "$W4 CHARSIU_ATTN_QUAD=1 CHARSIU_DATTN_FMA=0 CHARSIU_NPU3588_CPU_FRAC=0" ;;
	f15)  echo "$W4 CHARSIU_ATTN_QUAD=1 CHARSIU_DATTN_FMA=0 CHARSIU_NPU3588_CPU_FRAC=0.15" ;;
	f35)  echo "$W4 CHARSIU_ATTN_QUAD=1 CHARSIU_DATTN_FMA=0 CHARSIU_NPU3588_CPU_FRAC=0.35" ;;
	esac
}

dead() { # FILE
	if grep -q "failed on core" "$1"; then
		echo "STOP: an NPU job failed in $1:"
		grep "failed on core" "$1"
		echo "the NPU is off for that process; nothing else is run. Reboot the board before using the NPU again."
		exit 3
	fi
}

temps() {
	t=""
	for z in /sys/class/thermal/thermal_zone*/temp; do
		[ -r "$z" ] && t="$t $(( $(cat "$z") / 1000 ))"
	done
	echo "# temps C:$t  memavail $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MB"
}

# one run: ARM PROMPT TAG [VAR=VALUE ...]; PROMPT p512, p3800 or short (-p Hello);
# prints the line, leaves o-TAG.txt and e-TAG.txt
run() {
	a=$1 p=$2 tag=$3
	shift 3
	envx=$*
	set --
	if [ "$p" = short ]; then set -- "$@" -p "Hello"; else set -- "$@" -f "$QK/$p.txt"; fi
	# shellcheck disable=SC2046,SC2086
	env $(arm_env "$a") $envx "$RUN" "$MF" -n 128 -c 4096 -t 4 --spec 0 --ignore-eos \
		"$@" > "o-$tag.txt" 2> "e-$tag.txt"
	dead "e-$tag.txt"
	h=$(sed '/^\[load /,$d' "o-$tag.txt" | sha256sum | cut -c1-16)
	l=$(grep -o 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' "o-$tag.txt" | tr '\n' ' ')
	echo "$tag $h $l"
}

echo "# run-decode4b $(sha256sum "$RUN" | cut -c1-12) charsiu_run ($("$RUN" --version 2>&1 | head -1)), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "## A: the machine"
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ "$(cat "$g")" = performance ] && continue
	if [ -w "$g" ]; then echo performance > "$g"; else echo "# WARN: $g is $(cat "$g") and not writable"; fi
done
echo "# cpu max kHz: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq 2>/dev/null | tr '\n' ' ')"
for d in /sys/class/devfreq/*; do
	[ -d "$d" ] || continue
	echo "# devfreq $(basename "$d"): gov $(cat "$d/governor" 2>/dev/null) cur $(cat "$d/cur_freq" 2>/dev/null) min $(cat "$d/min_freq" 2>/dev/null) max $(cat "$d/max_freq" 2>/dev/null)"
done
ls /sys/class/devfreq 2>/dev/null | grep -qi dmc || echo "# no dmc devfreq: DDR runs at the rate the loader set"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-decode4b || echo none)"
temps
for spec in "1 4" "4 4-7" "8 0-7"; do
	set -- $spec
	echo "# membw $1 readers on cpus $2: $(CHARSIU_THREADS=$1 CHARSIU_SECONDS=3 taskset -c "$2" "$HERE/charsiu_membw" 2>&1 | grep -i 'GB/s' | tail -1)"
done

echo "## B: decode attention alone, the 4B's shape, 4 threads on the pool"
"$HERE/dattn_bench" -L 36 -G 4 -p 576,3864 -m 1 -T 4 -r 9 2>&1
temps

echo "## C: stage tables (CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1)"
echo "# C-quad-short: a one-word prompt, so the backend's per call lines are decode's"
for a in base quad; do
	for p in short p512 p3800; do
		[ "$a" = base ] && [ "$p" = short ] && continue
		run "$a" "$p" "C-$a-$p" CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1
		echo "### C-$a-$p, the decode table (the last 64 tokens) and the backend's lines"
		awk '/^--- and the last/ {f=1} f && /^charsiu stages:/ {g=1} g' "e-C-$a-$p.txt" | sed -n '1,17p'
		grep -E "rk3588 NPU( \(simulated\))?:|NPU rounds|NPU per call|CPU share of decode|out prep at the end|wait by shape" "e-C-$a-$p.txt" | head -24
	done
done
temps

echo "## D: timing, $REPS reps interleaved"
for rep in $(seq "$REPS"); do
	for a in base quad qfma; do
		for p in p512 p3800; do
			run "$a" "$p" "D$rep-$a-$p"
		done
	done
	for a in f0 f15 f35; do
		run "$a" p512 "D$rep-$a-p512"
	done
	run npua p3800 "D$rep-npua-p3800"
	grep "long-prompt attention (LATTN" "e-D$rep-npua-p3800.txt" | tail -1
	temps
done
echo "# done $(date -u +%FT%TZ)"
