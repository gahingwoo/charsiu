#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# CHARSIU_SCHED (src/sched.h) against today's fixed splits, on a TaishanPi 4M
# (RK3588) or 3M (RK3576), arms interleaved rep by rep in one boot.
#
#   sh sched_ab.sh MODELDIR [REPS] 2>&1 | tee sched.txt
#
# ARMS_OVERRIDE="fixed chunk" runs a subset of the arms.
#
# MODELDIR holds Qwen3-0.6B-Q8_0.gguf and Qwen3-1.7B-Q8_0.gguf (with their
# .aclip tables beside them where the board has them: the runtime picks the
# weights as the front door does). The kit directory (this script's) holds
# charsiu_run (`make build/charsiu_run` on the desk), long.txt
# (tests/corpus/long.txt) and, for p3400, longcat.txt (tools/kit-p128/).
# REPS defaults to 3. Five arms x three workloads x two models is 30
# runs a rep (old8 at p3400 is ~3 min a run on the 3M); ARMS_OVERRIDE and
# LONG=0 cut it down.
#
# The SoC comes from /proc/device-tree/compatible; every arm gets the front
# door's NPU environment for it (scripts/charsiu-runner), named here:
#   RK3588  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3
#   RK3576  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1
#           CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024
#           CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536
# plus CHARSIU_DIAG=1 (the one lines below are diag lines), -t 4 (but notd
# and the *8 arms), --spec 0, -c 2048 (4096 for p3400), no taskset. Arms,
# every one naming CHARSIU_SCHED:
#   fixed   CHARSIU_SCHED=0: the pool's n / (4 threads) chunks
#   chunk   CHARSIU_SCHED=1: guided chunks scaled by each CPU's measured
#           speed (r516: prompts 1-2% faster on the 4M, decode equal; the
#           candidate default). The CPU share search is opt in since r516
#           (CHARSIU_SCHED_SPLIT=1, -4.5% on 1.7B decode) and not an arm.
#   notd    fixed with no -t at all: the pool's own default, which is now
#           the fast cluster's size (it was one thread a CPU)
#   little8 fixed at -t 8 CHARSIU_POOL_LITTLE=1: eight threads on purpose,
#           with the entered fan in (CHARSIU_POOL_JOIN, default on)
#   old8    little8 with CHARSIU_POOL_JOIN=0: r516's -t 8 arm exactly
#           (0.6B p3400 39-41 s at -t 4 -> 184-188 s; r510 on the 4M
#           -50-60%). old8 against little8 is what the fan in fixed;
#           little8 against fixed is what the little cores still cost.
#   Every arm runs this build, so fixed already has the fast cluster cap
#   and the entered fan in; old8 is the only arm with the old fan in.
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
# and the scheduler's lines: the CPU classes found, the pool's measured
# speed per CPU (chunk), a -t that was capped. At the end, per model
# and workload, the text shas across every arm and rep: ONE value is the
# claim (every adaptive choice is exact); two is a bug, and the run says so.
#
# A wait that times out turns the NPU off for that process ("failed on
# core"); this script then STOPS. Reboot the board before using the NPU again.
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
	ARMS="fixed chunk notd little8 old8"
elif [ "${SOC:-}" = rk3576 ]; then
	NPU="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024"
	NPU="$NPU CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536"
	ARMS="fixed chunk notd little8 old8"
else
	echo "neither an RK3588 nor an RK3576"; exit 2
fi
ARMS=${ARMS_OVERRIDE:-$ARMS}

arm_env() {
	case $1 in
	fixed|notd) echo "CHARSIU_SCHED=0" ;;
	chunk) echo "CHARSIU_SCHED=1 CHARSIU_SCHED_SPLIT=0" ;;
	little8) echo "CHARSIU_SCHED=0 CHARSIU_POOL_LITTLE=1 CHARSIU_POOL_JOIN=1" ;;
	old8) echo "CHARSIU_SCHED=0 CHARSIU_POOL_LITTLE=1 CHARSIU_POOL_JOIN=0" ;;
	esac
}

dead() {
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
				t="-t 4"
				case $a in *8) t="-t 8" ;; notd) t="" ;; esac
				case $w in
				dec)  n=128; c=2048; p=$PDEC ;;
				p512) n=16; c=2048; p=$P512 ;;
				*)    n=16; c=4096; p=$PLONG ;;
				esac
				# shellcheck disable=SC2046
				env $NPU CHARSIU_DIAG=1 $(arm_env $a) "$RUN" "$MD/$m.gguf" \
					-n $n -c $c $t --spec 0 --ignore-eos -p "$p" \
					> "o-$tag.txt" 2> "e-$tag.txt"
				dead "e-$tag.txt"
				h=$(sed '/^\[load /,$d' "o-$tag.txt" | sha256sum | cut -c1-16)
				l=$(grep -ho 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' \
					"o-$tag.txt" "e-$tag.txt" | sort -u | tr '\n' ' ')
				echo "$rep $m $w $a $h $l"
				echo "$m $w $h" >> shas.txt
				grep -h 'sched: rk3588 CPU share in\|sched: pool speeds\|charsiu: CPUs \|threads asked for' \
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
