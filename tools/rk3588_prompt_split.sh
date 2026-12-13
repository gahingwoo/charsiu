#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Where a Qwen3-4B W4A8 prompt's projection time goes on the RK3588
# (TaishanPi 4M). p4b2's stage table put 4.43 ms a row "in the wrapper" of
# the grouped matmuls with "0.00 inside the NPU entry": that line reads the
# RK3576 backend's counters, and the RK3588 one never filled them. This
# prints the RK3588 backend's own split of its batched rounds
# (CHARSIU_NPU3588_PROF): quantise X, prep, input packing and streams, fini,
# submit, the wait exposed after the CPU's work, slice sums and dequant,
# the dequant/outlier/join pass, and how much CPU stage ran under pipelined
# rounds. One boot, nothing else on the NPU.
#
#   ./run-prompt-split.sh Q4BKIT MODEL [REPS] 2>&1 | tee split.txt
#
# Arms at p512, -n 4, REPS interleaved, CHARSIU_NPU_ASPLIT=0:
#   stages  CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1: the stage table and the
#           split, the prompt pipeline off (STAGES turns it off)
#   pipe    CHARSIU_NPU3588_PROF=1 alone: the split as the prompt really
#           runs, the pipeline on (its prompt ms is the real one)
#   nodefer pipe with CHARSIU_NPU3588_DEFER=0 (each round's sums before the
#           next round is begun, as r544)
#   rowloop pipe with CHARSIU_NPU3588_W4_SLICE_OUTER=0 (the row-major sums)
#   both0   pipe with both off: r544's build, the control
#   plain   neither: the prompt ms with no clocks at all
# Every arm must print the same text hash: all of it is exact.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
QK=${1:?usage: run-prompt-split.sh Q4BKIT MODEL [REPS]}
MF=${2:?usage: run-prompt-split.sh Q4BKIT MODEL [REPS]}
REPS=${3:-2}
RUN=$HERE/charsiu_run
M=Qwen3-4B-Q8_0
for f in "$MF" "$QK/$M.gguf.aclip" "$QK/p512.txt" "$RUN"; do
	[ -f "$f" ] || { echo "missing $f"; exit 2; }
done
W4="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 \
CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024 \
CHARSIU_NPU_W4_ACLIP=$QK/$M.gguf.aclip CHARSIU_NPU_W4_GROUP_TAIL=1 \
CHARSIU_NPU_INT8_LAYERS=1:ffn_down CHARSIU_NPU_ASPLIT=0"
arm_env() {
	case $1 in
	stages) echo "$W4 CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1" ;;
	pipe)   echo "$W4 CHARSIU_NPU3588_PROF=1" ;;
	nodefer) echo "$W4 CHARSIU_NPU3588_PROF=1 CHARSIU_NPU3588_DEFER=0" ;;
	rowloop) echo "$W4 CHARSIU_NPU3588_PROF=1 CHARSIU_NPU3588_W4_SLICE_OUTER=0" ;;
	both0)  echo "$W4 CHARSIU_NPU3588_PROF=1 CHARSIU_NPU3588_DEFER=0 CHARSIU_NPU3588_W4_SLICE_OUTER=0" ;;
	plain)  echo "$W4" ;;
	esac
}
temps() {
	t=""
	for z in /sys/class/thermal/thermal_zone*/temp; do
		[ -r "$z" ] && t="$t $(( $(cat "$z") / 1000 ))"
	done
	echo "# temps C:$t  memavail $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MB"
}
echo "# run-prompt-split $(sha256sum "$RUN" | cut -c1-12) charsiu_run ($("$RUN" --version 2>&1 | head -1)), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-prompt || echo none)"
temps
for rep in $(seq "$REPS"); do
	for a in stages pipe nodefer rowloop both0 plain; do
		tag=R$rep-$a
		# shellcheck disable=SC2046
		env $(arm_env $a) "$RUN" "$MF" -n 4 -c 4096 -t 4 --spec 0 --ignore-eos \
			-f "$QK/p512.txt" > "o-$tag.txt" 2> "e-$tag.txt"
		if grep -q "failed on core\|timed out" "e-$tag.txt"; then
			echo "STOP: an NPU job failed in e-$tag.txt; reboot is the user's call"
			exit 3
		fi
		h=$(sed '/^\[load /,$d' "o-$tag.txt" | sha256sum | cut -c1-16)
		echo "$tag $h $(grep -o 'prompt [0-9]* tok in [0-9]* ms' "o-$tag.txt")"
		[ "$a" = stages ] && awk '/^charsiu batched stages:/ {f=1} f' "e-$tag.txt" | sed -n '1,14p'
		grep -o "rk3588 NPU batched rounds.*\|rk3588 NPU prompt pipeline.*" "e-$tag.txt" | sed 's/^/#   /'
	done
	temps
done
echo "# done $(date -u +%FT%TZ)"
