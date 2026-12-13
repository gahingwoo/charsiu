#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Confirms the NPU decode attention as a default (CHARSIU_NPU3588_DATTN on
# from 3072 positions, 1024-position key blocks, the mirror appended by cache
# line) on the TaishanPi 4M, Qwen3-4B W4A8. One boot, nothing else on the NPU.
#
#   ./run-dattn-confirm.sh Q4BKIT MODEL [REPS] 2>&1 | tee confirm.txt
#
# Arms, -n 128, REPS interleaved, CHARSIU_NPU_ASPLIT=0, everything else the
# build's defaults:
#   dflt  the defaults
#   cpu   CHARSIU_NPU3588_DATTN=0 (the CPU kernel at every length)
# at p1000 (~1000 tokens cut from p3800.txt: under 3072, so dflt must take
# the CPU path and print cpu's text hash, and no decode-attention line) and
# at p3800 (dflt on the NPU: about 7.6 tok/s in r530 against ~7.2).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
QK=${1:?usage: run-dattn-confirm.sh Q4BKIT MODEL [REPS]}
MF=${2:?usage: run-dattn-confirm.sh Q4BKIT MODEL [REPS]}
REPS=${3:-2}
RUN=$HERE/charsiu_run
M=Qwen3-4B-Q8_0
for f in "$MF" "$QK/$M.gguf.aclip" "$QK/p3800.txt" "$RUN"; do
	[ -f "$f" ] || { echo "missing $f"; exit 2; }
done
W4="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 \
CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024 \
CHARSIU_NPU_W4_ACLIP=$QK/$M.gguf.aclip CHARSIU_NPU_W4_GROUP_TAIL=1 \
CHARSIU_NPU_INT8_LAYERS=1:ffn_down CHARSIU_NPU_ASPLIT=0"
n=$(( $(wc -c < "$QK/p3800.txt") * 27 / 100 ))
head -c "$n" "$QK/p3800.txt" | sed '$ s/ [^ ]*$//' > p1000.txt
cp "$QK/p3800.txt" p3800.txt

temps() {
	t=""
	for z in /sys/class/thermal/thermal_zone*/temp; do
		[ -r "$z" ] && t="$t $(( $(cat "$z") / 1000 ))"
	done
	echo "# temps C:$t  memavail $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MB"
}
echo "# run-dattn-confirm $(sha256sum "$RUN" | cut -c1-12) charsiu_run ($("$RUN" --version 2>&1 | head -1)), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-dattn || echo none)"
temps
for rep in $(seq "$REPS"); do
	for p in p1000 p3800; do
		for a in dflt cpu; do
			tag=R$rep-$a-$p
			x=""
			[ "$a" = cpu ] && x="CHARSIU_NPU3588_DATTN=0"
			# shellcheck disable=SC2086
			env $W4 $x "$RUN" "$MF" -n 128 -c 4096 -t 4 --spec 0 --ignore-eos \
				-f "$p.txt" > "o-$tag.txt" 2> "e-$tag.txt"
			rc=$?
			if [ $rc -ge 128 ] || grep -q "failed on core\|timed out\|attention failed" "e-$tag.txt"; then
				echo "STOP: $tag (rc $rc):"
				grep "failed on core\|timed out\|attention failed" "e-$tag.txt" | head -3
				echo "nothing else is run. Reboot is the user's call."
				exit 3
			fi
			h=$(sed '/^\[load /,$d' "o-$tag.txt" | sha256sum | cut -c1-16)
			echo "$tag $h $(grep -o 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' "o-$tag.txt" | tr '\n' ' ')"
			grep -o "decode attention (CHARSIU_NPU3588_DATTN): [0-9]* layer calls.*begin to end" "e-$tag.txt" | sed 's/^/#   /'
		done
	done
	temps
done
echo "# done $(date -u +%FT%TZ)"
