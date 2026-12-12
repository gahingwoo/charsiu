#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The long-prompt attention's CPU stages on the RK3588 (TaishanPi 4M): r503's
# softmax and sum against r504's, in one boot, arms interleaved rep by rep.
# Every arm is exact against every other (same bits by construction, hashed
# on the desk by tools/lattn_soft_bench.c and tools/lattn_bench.c), so the
# text hash must be the same in every arm of one model and length; what
# moves is the arm's own stage line ("ms mirror ... softmax ... sum ...").
#
#   sh rk3588_lattn_soft.sh MODEL.gguf [REPS] 2>&1 | tee lsoft.txt
#
# The kit directory (this script's) holds charsiu_run (a plain `make
# build/charsiu_run` on the desk) and longcat.txt (tools/kit-p128/): the
# whole file is about 3790 Qwen3 tokens, the first 12513 bytes 3407.
# REPS defaults to 3; LENS (default "12513 13930") picks the byte cuts.
#
# Arms, on top of the fixed knobs in E (LATTN on, from 1024, QK 1, PIPE 1):
#   r503   CHARSIU_NPU3588_LATTN_SOFT=0 CHARSIU_NPU3588_LATTN_LEAN=0
#          r503's functions and every end-of-call sync: the control
#   lean   CHARSIU_NPU3588_LATTN_SOFT=0 CHARSIU_NPU3588_LATTN_LEAN=1
#          r503's functions, no end-of-call PREP_BO (charged to "sum")
#   r504   CHARSIU_NPU3588_LATTN_SOFT=1 SQ=4 PF=8 LEAN=1: the new default
#   sq1    the same at r503's item size (SQ=1, PF=0): fused max and the
#          unrolled exp alone
#   sq2    SQ=2 PF=8 (the scratch a thread holds is half SQ 4's)
#   pf0    SQ=4 PF=0 (no software prefetch)
#
# What to read: (1) the text sha is one value across every arm of a model
# and length (a second value is a bug, stop); (2) softmax and sum ms in the
# arm's lattn line, reps 2-3, against r503's own spread; (3) prompt ms.
#
# A wait that times out turns the NPU off for the rest of that process
# ("failed"); this script then STOPS, and a reboot is the user's call.
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
MF=${1:?usage: rk3588_lattn_soft.sh MODEL.gguf [REPS]}
REPS=${2:-3}
LENS=${LENS:-"12513 13930"}
RUN=$KIT/charsiu_run
W=${W:-$HOME/lsoft}
mkdir -p "$W" && cd "$W" || exit 2
[ -f "$MF" ] || { echo "no $MF"; exit 2; }
[ -x "$RUN" ] || { echo "no $RUN"; exit 2; }
[ -f "$KIT/longcat.txt" ] || { echo "no $KIT/longcat.txt"; exit 2; }

E="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_CORES=3 CHARSIU_NPU3588_LATTN=1 CHARSIU_NPU3588_LATTN_MIN=1024 CHARSIU_NPU3588_LATTN_QK=1 CHARSIU_NPU3588_LATTN_PIPE=1 CHARSIU_DIAG=1"
ARMS="r503 lean r504 sq1 sq2 pf0"
arm_env() {
	case $1 in
	r503) echo "CHARSIU_NPU3588_LATTN_SOFT=0 CHARSIU_NPU3588_LATTN_LEAN=0" ;;
	lean) echo "CHARSIU_NPU3588_LATTN_SOFT=0 CHARSIU_NPU3588_LATTN_LEAN=1" ;;
	r504) echo "CHARSIU_NPU3588_LATTN_SOFT=1 CHARSIU_NPU3588_LATTN_SQ=4 CHARSIU_NPU3588_LATTN_PF=8 CHARSIU_NPU3588_LATTN_LEAN=1" ;;
	sq1) echo "CHARSIU_NPU3588_LATTN_SOFT=1 CHARSIU_NPU3588_LATTN_SQ=1 CHARSIU_NPU3588_LATTN_PF=0 CHARSIU_NPU3588_LATTN_LEAN=1" ;;
	sq2) echo "CHARSIU_NPU3588_LATTN_SOFT=1 CHARSIU_NPU3588_LATTN_SQ=2 CHARSIU_NPU3588_LATTN_PF=8 CHARSIU_NPU3588_LATTN_LEAN=1" ;;
	pf0) echo "CHARSIU_NPU3588_LATTN_SOFT=1 CHARSIU_NPU3588_LATTN_SQ=4 CHARSIU_NPU3588_LATTN_PF=0 CHARSIU_NPU3588_LATTN_LEAN=1" ;;
	esac
}

echo "# lsoft $(sha256sum "$RUN" | cut -c1-12) charsiu_run, $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
"$RUN" --version 2>&1 | head -1 | sed 's/^/# /'
echo "# model $MF $(ls -l "$MF" | awk '{print $5}') bytes; fixed: $E -c 4096 -n 16 -t 4 --spec 0"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ "$(cat "$g")" = performance ] && continue
	if [ -w "$g" ]; then echo performance > "$g"; else echo "# WARN: $g is $(cat "$g") and not writable"; fi
done
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c | tr '\n' ' ')"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v rk3588_lattn_soft || echo none)"
echo "# mem: $(free -m | awk '/Mem:/ {print $2" total, "$7" available"}') MB; temps $(cat /sys/class/thermal/thermal_zone*/temp | tr '\n' ' ')"
for n in $LENS; do head -c "$n" "$KIT/longcat.txt" > "long-$n.txt"; done

echo "== REP BYTES ARM text SHA | prompt N tok in T ms | lattn: calls, refused, stage ms"
for r in $(seq 1 "$REPS"); do
	for n in $LENS; do
		for a in $ARMS; do
			env $E $(arm_env "$a") "$RUN" "$MF" -c 4096 -n 16 -t 4 --spec 0 \
				-f "long-$n.txt" > o.txt 2> "e-$a-$n-$r.txt"
			if grep -q "failed" "e-$a-$n-$r.txt"; then
				echo "STOP: an NPU job failed in e-$a-$n-$r.txt:"
				grep "failed" "e-$a-$n-$r.txt"
				echo "the NPU is off for that process; nothing else is run. Reboot is the user's call."
				exit 3
			fi
			echo "$r $n $a text $(sed '/^\[load/,$d' o.txt | sha256sum | cut -c1-8)" \
				"| $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt)" \
				"| lattn $(grep -m1 'long-prompt attention (' "e-$a-$n-$r.txt" |
					grep -oE '[0-9]+ layer calls|[0-9]+ refused|ms mirror.*' | tr '\n' ' ')"
		done
		echo "# temps $(cat /sys/class/thermal/thermal_zone*/temp | tr '\n' ' ')"
	done
done
grep -h "softmax and sum" e-*-1.txt | sort | uniq -c | sed 's/^/# /'
echo LSOFTDONE
