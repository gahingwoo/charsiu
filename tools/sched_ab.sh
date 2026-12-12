#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# CHARSIU_SCHED (src/sched.h) against today's fixed splits, on a TaishanPi 4M
# (RK3588) or 3M (RK3576), arms interleaved rep by rep in one boot.
#
#   sh sched_ab.sh MODELDIR [REPS] 2>&1 | tee sched.txt
#
# ARMS_OVERRIDE="fixed sched" runs a subset of the arms.
#
# MODELDIR holds Qwen3-0.6B-Q8_0.gguf and Qwen3-1.7B-Q8_0.gguf (with their
# .aclip tables beside them where the board has them: the runtime picks the
# weights as the front door does). The kit directory (this script's) holds
# charsiu_run (`make build/charsiu_run` on the desk), long.txt
# (tests/corpus/long.txt) and, for p3400, longcat.txt (tools/kit-p128/).
# REPS defaults to 3. Six arms x three workloads x two models is about
# 36 runs a rep; ARMS_OVERRIDE and LONG=0 cut it down.
#
# The SoC comes from /proc/device-tree/compatible; every arm gets the front
# door's NPU environment for it (scripts/charsiu-runner), named here:
#   RK3588  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3
#   RK3576  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1
#           CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024
#           CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536
# plus CHARSIU_DIAG=1 (the one lines below are diag lines), -t 4 (but the
# *8 arms), --spec 0, -c 2048 (4096 for p3400), no taskset. Arms, every one naming CHARSIU_SCHED:
#   fixed   CHARSIU_SCHED=0: today (CPU_FRAC 0.35, 0.25 under W4; the pool's
#           n / (4 threads) chunks; the fast cluster by equal max clock)
#   sched   CHARSIU_SCHED=1: all three pieces
#   chunk   CHARSIU_SCHED=1 CHARSIU_SCHED_SPLIT=0 CHARSIU_SCHED_TOPO=0:
#           the guided, speed-scaled pool chunks alone
#   split   CHARSIU_SCHED=1 CHARSIU_SCHED_CHUNK=0 CHARSIU_SCHED_TOPO=0:
#           the searched CPU share alone (RK3588 only; the RK3576 has no
#           runtime share, its CPU_FRAC is cut at the pack and r507 found it
#           dead at the DDR wall)
#   fixed8  fixed with -t 8 instead of -t 4
#   sched8  sched with -t 8 instead of -t 4
#           r510 (4M): -t 8 made 3842-token prompts 50-60% slower (0.6B 15.4
#           -> 24.1-24.9 s, 4B 49.8 -> 77.8 s), almost all of it outside the
#           long-prompt attention: pool threads on the A55s holding every
#           other stage's barrier. sched8 asks whether chunks sized to each
#           CPU's measured speed take that back; fixed8 is r510's arm.
# Workloads, per model:
#   dec   a short prompt, -n 128 --ignore-eos: decode tok/s
#   p512  the first 2300 bytes of long.txt (about 512 Qwen3 tokens; the line
#         says how many), -n 16: prompt ms
#   p3400 when the kit has longcat.txt (tools/kit-p128/): its first 12513
#         bytes, 3407 Qwen3 tokens, -n 16 -c 4096: the long prompt r510 lost
#         at -t 8 (LONG=0 skips it)
#
# One line a run:
#   REP MODEL WORK ARM TEXT-SHA prompt N tok in T ms ... gen N tok in T ms, R tok/s
# and, for the sched arms, what the scheduler chose (the frozen shares per
# shape and core; the pool's measured speed per CPU). At the end, per model
# and workload, the text shas across every arm and rep: ONE value is the
# claim (every adaptive choice is exact); two is a bug, and the run says so.
#
# A wait that times out turns the NPU off for that process ("failed on
# core"); this script then STOPS. Reboot is the user's call.
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
MD=${1:?usage: sched_ab.sh MODELDIR [REPS]}
REPS=${2:-3}
RUN=$KIT/charsiu_run
[ -x "$RUN" ] || { echo "no $RUN"; exit 2; }
[ -f "$KIT/long.txt" ] || { echo "no $KIT/long.txt"; exit 2; }
P512=$(head -c 2300 "$KIT/long.txt")
PDEC="Explain in three paragraphs what a neural processing unit does."
WORKS="dec p512"
if [ "${LONG:-1}" = 1 ] && [ -f "$KIT/longcat.txt" ]; then
	PLONG=$(head -c 12513 "$KIT/longcat.txt")
	WORKS="$WORKS p3400"
fi

# SOC=rk3588|rk3576 in the environment skips the detection (a desk dry run)
if [ -z "${SOC:-}" ]; then
	if grep -q 'rockchip,rk3588' /proc/device-tree/compatible 2>/dev/null; then SOC=rk3588
	elif grep -q 'rockchip,rk3576' /proc/device-tree/compatible 2>/dev/null; then SOC=rk3576
	fi
fi
if [ "${SOC:-}" = rk3588 ]; then
	NPU="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3"
	ARMS="fixed sched chunk split fixed8 sched8"
elif [ "${SOC:-}" = rk3576 ]; then
	NPU="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024"
	NPU="$NPU CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536"
	ARMS="fixed sched chunk fixed8 sched8"
else
	echo "neither an RK3588 nor an RK3576"; exit 2
fi
ARMS=${ARMS_OVERRIDE:-$ARMS}

arm_env() {
	case $1 in
	fixed|fixed8) echo "CHARSIU_SCHED=0" ;;
	sched|sched8) echo "CHARSIU_SCHED=1" ;;
	chunk) echo "CHARSIU_SCHED=1 CHARSIU_SCHED_SPLIT=0 CHARSIU_SCHED_TOPO=0" ;;
	split) echo "CHARSIU_SCHED=1 CHARSIU_SCHED_CHUNK=0 CHARSIU_SCHED_TOPO=0" ;;
	esac
}

dead() {
	if grep -q "failed on core" "$1"; then
		echo "STOP: an NPU job failed in $1:"
		grep "failed on core" "$1"
		echo "the NPU is off for that process; nothing else is run. Reboot is the user's call."
		exit 3
	fi
}

temps() {
	t=""
	for z in /sys/class/thermal/thermal_zone*/temp; do
		[ -r "$z" ] && t="$t $(( $(cat "$z") / 1000 ))"
	done
	echo "# temps C:$t"
}

echo "# sched_ab $SOC $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id) charsiu_run $("$RUN" --version 2>&1 | head -1)"
for p in /sys/devices/system/cpu/cpufreq/policy*; do
	[ -d "$p" ] && echo "# $(basename "$p"): cpus $(cat "$p/related_cpus") governor $(cat "$p/scaling_governor") max $(cat "$p/cpuinfo_max_freq")"
done
for c in /sys/devices/system/cpu/cpu[0-9]*; do
	[ -r "$c/cpu_capacity" ] && printf '%s ' "$(basename "$c"):$(cat "$c/cpu_capacity")"
done
echo
echo "# arms: $ARMS; NPU env: $NPU"
: > shas.txt
for rep in $(seq "$REPS"); do
	temps
	for m in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
		[ -f "$MD/$m.gguf" ] || { echo "skip $m: no $MD/$m.gguf"; continue; }
		for w in $WORKS; do
			for a in $ARMS; do
				tag="$m-$w-$a-$rep"
				t=4
				case $a in *8) t=8 ;; esac
				case $w in
				dec)  n=128; c=2048; p=$PDEC ;;
				p512) n=16; c=2048; p=$P512 ;;
				*)    n=16; c=4096; p=$PLONG ;;
				esac
				# shellcheck disable=SC2046
				env $NPU CHARSIU_DIAG=1 $(arm_env $a) "$RUN" "$MD/$m.gguf" \
					-n $n -c $c -t $t --spec 0 --ignore-eos -p "$p" \
					> "o-$tag.txt" 2> "e-$tag.txt"
				dead "e-$tag.txt"
				h=$(sed '/^\[load /,$d' "o-$tag.txt" | sha256sum | cut -c1-16)
				l=$(grep -ho 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' \
					"o-$tag.txt" "e-$tag.txt" | sort -u | tr '\n' ' ')
				echo "$rep $m $w $a $h $l"
				echo "$m $w $h" >> shas.txt
				grep -h 'sched: rk3588 CPU share in\|sched: pool speeds\|sched: CPUs' \
					"e-$tag.txt" | sed 's/^charsiu: /    /'
			done
		done
	done
done
echo "# text shas per model and workload, over every arm and rep:"
for m in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
	for w in $WORKS; do
		n=$(grep "^$m $w " shas.txt | awk '{print $3}' | sort -u | wc -l)
		[ "$n" -eq 0 ] && continue
		if [ "$n" -eq 1 ]; then
			echo "$m $w: one text ($(grep "^$m $w " shas.txt | awk '{print $3}' | sort -u))"
		else
			echo "$m $w: $n DIFFERENT TEXTS -- an adaptive choice changed bits; stop and look:"
			grep "^$m $w " shas.txt | sort | uniq -c
		fi
	done
done
