#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Qwen3-4B W4A8 decode on the RK3588 (TaishanPi 4M), the second probe: the
# decode attention split between the NPU and the CPU (CHARSIU_NPU3588_DATTN,
# not exact), the decode slice sums on the pool (CHARSIU_NPU3588_SUM_POOL,
# exact, default 1024) and the int4 K diagonal for down and o
# (CHARSIU_NPU3588_W4DIAG=1, exact, off by default), on top of r508's quad
# kernel and CPU share 0.15 (both defaults in this binary). One boot, nothing
# else on the NPU.
#
#   ./run-decode4b2.sh Q4BKIT MODEL [REPS] 2>&1 | tee d4b2.txt
#
# Q4BKIT is the r503 kit directory (p512.txt, p3800.txt and the .aclip);
# MODEL is Qwen3-4B-Q8_0.gguf; charsiu_run comes from this directory.
#
#   C  stage tables and backend lines (CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1):
#      a one-word prompt with the sums pooled, not pooled, and with the
#      diagonal (decode's per call lines alone), p3800 with DATTN_KV=4, and
#      base at p512 for the PROMPT's batched stage table (where the 4.2 s go)
#   D  timing, REPS interleaved, no stage clocks:
#      p512   base | spool0 (SUM_POOL=0, r508's serial sums) | fma (DATTN_FMA=1)
#             | diag (W4DIAG=1)
#      p3800  base | fma | kv3 | kv4 | kv5 (DATTN with 3, 4, 5 of the 8 kv
#             heads on the NPU, from 1024 positions) | kv8 (every head on the
#             NPU: its device time is no longer hidden behind the CPU's
#             heads) | kv4fma | diag | diagkv4
#
# base, spool0 and diag must print the same text hash (all three exact);
# the DATTN and FMA arms may differ. A wait that times out turns the NPU off for
# that process ("failed"); this script then STOPS. Reboot the board before using the NPU again.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
QK=${1:?usage: run-decode4b2.sh Q4BKIT MODEL [REPS]}
MF=${2:?usage: run-decode4b2.sh Q4BKIT MODEL [REPS]}
REPS=${3:-2}
RUN=$HERE/charsiu_run
M=Qwen3-4B-Q8_0
for f in "$MF" "$QK/$M.gguf.aclip" "$QK/p512.txt" "$QK/p3800.txt" "$RUN"; do
	[ -f "$f" ] || { echo "missing $f"; exit 2; }
done

W4="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 \
CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024 \
CHARSIU_NPU_W4_ACLIP=$QK/$M.gguf.aclip CHARSIU_NPU_W4_GROUP_TAIL=1 \
CHARSIU_NPU_INT8_LAYERS=1:ffn_down \
CHARSIU_NPU3588_DATTN=0 CHARSIU_NPU3588_LATTN_KB=512 CHARSIU_NPU3588_DATTN_DCC=0"
# (the defaults before 2026-12-13 named, so every arm stays the arm it was)
arm_env() { # ARM
	case $1 in
	base)   echo "$W4" ;;
	spool0) echo "$W4 CHARSIU_NPU3588_SUM_POOL=0" ;;
	fma)    echo "$W4 CHARSIU_DATTN_FMA=1" ;;
	kv3)    echo "$W4 CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=3" ;;
	kv4)    echo "$W4 CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=4" ;;
	kv5)    echo "$W4 CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=5" ;;
	kv8)    echo "$W4 CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=8" ;;
	kv4fma) echo "$W4 CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=4 CHARSIU_DATTN_FMA=1" ;;
	diag)   echo "$W4 CHARSIU_NPU3588_W4DIAG=1" ;;
	diagkv4) echo "$W4 CHARSIU_NPU3588_W4DIAG=1 CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=4" ;;
	esac
}

dead() { # FILE
	if grep -q "failed on core\|attention failed" "$1"; then
		echo "STOP: an NPU job failed in $1:"
		grep "failed on core\|attention failed" "$1"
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

# one run: ARM PROMPT TAG [VAR=VALUE ...]; PROMPT p512, p3800 or short (-p Hello)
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
	grep -o "decode attention (CHARSIU_NPU3588_DATTN).*" "e-$tag.txt" | sed 's/^/#   /'
}

echo "# run-decode4b2 $(sha256sum "$RUN" | cut -c1-12) charsiu_run ($("$RUN" --version 2>&1 | head -1)), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ "$(cat "$g")" = performance ] && continue
	if [ -w "$g" ]; then echo performance > "$g"; else echo "# WARN: $g is $(cat "$g") and not writable"; fi
done
echo "# npu devfreq: $(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null) cur, $(cat /sys/class/devfreq/fdab0000.npu/min_freq 2>/dev/null) min"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-decode4b || echo none)"
temps

echo "## C: stage tables (CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1)"
for spec in "base short" "spool0 short" "diag short" "kv4 p3800"; do
	set -- $spec
	run "$1" "$2" "C-$1-$2" CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1
	echo "### C-$1-$2, the decode table (the last 64 tokens) and the backend's lines"
	awk '/^--- and the last/ {f=1} f && /^charsiu stages:/ {g=1} g' "e-C-$1-$2.txt" | sed -n '1,17p'
	grep -E "NPU rounds|NPU per call|CPU share of decode|out prep at the end|wait by shape|K diagonal" "e-C-$1-$2.txt" | head -15
done
echo "### C-base-p512: the PROMPT's batched stage table (512 tokens) and the backend's lines"
run base p512 C-base-p512 CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1
awk '/^charsiu batched stages:/ {f=1} f' "e-C-base-p512.txt" | sed -n '1,40p'
grep -E "prompt pipeline|long-prompt attention|NPU per call|wait by shape" "e-C-base-p512.txt" | head -12
temps

echo "## D: timing, $REPS reps interleaved"
for rep in $(seq "$REPS"); do
	for a in base spool0 fma diag; do
		run "$a" p512 "D$rep-$a-p512"
	done
	for a in base fma kv3 kv4 kv5 kv8 kv4fma diag diagkv4; do
		run "$a" p3800 "D$rep-$a-p3800"
	done
	temps
done
echo "# done $(date -u +%FT%TZ)"
