#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Qwen3-4B W4A8 decode at 3800 tokens of history on the RK3588 (TaishanPi 4M):
# does all-NPU decode attention beat the CPU quad kernel once its tasks are
# halved (1024-position key blocks, CHARSIU_NPU3588_LATTN_KB) and its mirror
# append stops syncing whole blocks (CHARSIU_NPU3588_DATTN_DCC)? r519: 1.46 ms
# a layer all-NPU against the CPU's 1.31. One boot, nothing else on the NPU.
#
#   ./run-dattn-kb.sh Q4BKIT MODEL [REPS] 2>&1 | tee dkb.txt
#
# Arms at p3800, -n 128, REPS interleaved (CHARSIU_NPU_ASPLIT=0 in all):
#   base      the CPU quad kernel (exact; the default)
#   kv8       every head on the NPU, 512-position blocks (r519's arm)
#   kv8kb     kv8 with 1024-position blocks
#   kv8kbdcc  kv8kb with the mirror appended by cache line
#   kv4kbdcc  half the heads on the NPU, the rest on the CPU, same knobs
#   kb        base with 1024-position blocks: only the long prompt's NPU
#             attention changes (its prompt ms is the number to read)
# Each NPU arm prints the backend's decode-attention line (per call split).
# base and kb print different text only if the prompt's block size moves a
# token: the prompt arm is not bit exact against itself across block sizes.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
QK=${1:?usage: run-dattn-kb.sh Q4BKIT MODEL [REPS]}
MF=${2:?usage: run-dattn-kb.sh Q4BKIT MODEL [REPS]}
REPS=${3:-2}
RUN=$HERE/charsiu_run
M=Qwen3-4B-Q8_0
for f in "$MF" "$QK/$M.gguf.aclip" "$QK/p3800.txt" "$RUN"; do
	[ -f "$f" ] || { echo "missing $f"; exit 2; }
done

W4="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 \
CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024 \
CHARSIU_NPU_W4_ACLIP=$QK/$M.gguf.aclip CHARSIU_NPU_W4_GROUP_TAIL=1 \
CHARSIU_NPU_INT8_LAYERS=1:ffn_down CHARSIU_NPU_ASPLIT=0 \
CHARSIU_NPU3588_DATTN=0 CHARSIU_NPU3588_LATTN_KB=512 CHARSIU_NPU3588_DATTN_DCC=0"
# (the defaults before 2026-12-13 named, so every arm stays the arm it was)
D8="CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=8"
D4="CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=4"
KB="CHARSIU_NPU3588_LATTN_KB=1024"
arm_env() { # ARM
	case $1 in
	base)     echo "$W4" ;;
	kv8)      echo "$W4 $D8" ;;
	kv8kb)    echo "$W4 $D8 $KB" ;;
	kv8kbdcc) echo "$W4 $D8 $KB CHARSIU_NPU3588_DATTN_DCC=1" ;;
	kv4kbdcc) echo "$W4 $D4 $KB CHARSIU_NPU3588_DATTN_DCC=1" ;;
	kb)       echo "$W4 $KB" ;;
	esac
}

dead() { # FILE
	if grep -q "failed on core\|timed out\|attention failed" "$1"; then
		echo "STOP: an NPU job failed in $1:"
		grep "failed on core\|timed out\|attention failed" "$1" | head -3
		echo "the NPU is off for that process; nothing else is run. Reboot is the user's call."
		exit 3
	fi
	if grep -q "exited on signal" "$1"; then
		echo "STOP: $(grep 'exited on signal' "$1") (4 is SIGILL: DC CVAC not allowed at EL0 here)"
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

echo "# run-dattn-kb $(sha256sum "$RUN" | cut -c1-12) charsiu_run ($("$RUN" --version 2>&1 | head -1)), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-dattn || echo none)"
temps
for rep in $(seq "$REPS"); do
	for a in base kv8 kv8kb kv8kbdcc kv4kbdcc kb; do
		tag=R$rep-$a
		# shellcheck disable=SC2046
		env $(arm_env "$a") "$RUN" "$MF" -n 128 -c 4096 -t 4 --spec 0 --ignore-eos \
			-f "$QK/p3800.txt" > "o-$tag.txt" 2> "e-$tag.txt"
		rc=$?
		[ $rc -ge 128 ] && echo "# $tag exited on signal $((rc - 128))" >> "e-$tag.txt"
		dead "e-$tag.txt"
		h=$(sed '/^\[load /,$d' "o-$tag.txt" | sha256sum | cut -c1-16)
		l=$(grep -o 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' "o-$tag.txt" | tr '\n' ' ')
		echo "$tag $h $l"
		grep -o "decode attention (CHARSIU_NPU3588_DATTN).*" "e-$tag.txt" | sed 's/^/#   /'
		grep "exited on signal" "e-$tag.txt"
	done
	temps
done
echo "# done $(date -u +%FT%TZ)"
