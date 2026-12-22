#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# charsiu's CPU decode against llama.cpp on one board: one kit for the RK3588
# (four A76, cpu4-7), the RK3576 (four A72, cpu4-7) and the RK3566 (four A55,
# cpu0-3); it reads which from the device tree. It changes nothing on the
# board and writes only in its own directory.
#
# Put beside this script: long.txt (tests/corpus/long.txt), charsiu_run.new,
# charsiu_membw, cpukern_exact, cpukern_bench, and llama-bench.dot (A55, A76)
# or llama-bench.v8 (A72) from tools/ci_llama_bench.sh. Arms that have no
# binary are left out: charsiu_run.old (the baseline), llama-bench.dot-kai.
#
#   MODELS="a.gguf b.gguf" REPS=3 sh cpu_kit.sh
#
#   NPU=1        adds the NPU arm (the prompt, and decode where the NPU does it)
#   KERN=0       leaves out the kernels alone      E2E=0 leaves out the models
#   PRFM="0 256" sweeps CHARSIU_CPU_PRFM in the kernels
#                Never run it back to back on a board without a fan: a
#                TaishanPi 1M (RK3566) reached 92 C and reset that way. HOT
#                (default 78000 on the RK356x, 95000 on the others) stops the
#                whole kit; COOL defaults to 52000 on the RK356x (and N to 40),
#                to 68000 on the others.
#   SHORT=1      leaves out the 127-token prompt
#   DEEP=1       leaves out the runs from an empty context
#   ARMS="new dot old"  which arms, in which order (ROT=1 starts one later);
#                a board that needs minutes to cool takes a repeat a job
#   N=128        tokens to decode               COOL=52000 waits before every arm
#                until the board is under that many millidegrees, so that a
#                board that throttles (the RK3566 does from 70 C) compares the
#                code and not the order; without it the arms run back to back,
#                in an order that turns with the repeat, and share the heat
# Per repeat, interleaved: a 127-token prompt then 128 tokens decoded, and 128
# tokens decoded from an empty context; llama-bench the same (-p 127, -n 128 at
# depth 0 and at depth 127). Each line ends with the
# temperature at its end and the mean clock of its core over the arm.
cd "$(dirname "$0")" || exit 1
C=$(tr '\0' ' ' < /proc/device-tree/compatible 2>/dev/null)
case $C in
*rk3588*) B=rk3588; CPUS=4-7; ONE=4; V=dot ;;
*rk3576*) B=rk3576; CPUS=4-7; ONE=4; V=v8 ;;
*rk3566*|*rk3568*) B=rk356x; CPUS=0-3; ONE=1; V=dot ;;
*) echo "not one of the three boards: $C"; exit 2 ;;
esac
REPS=${REPS:-3}; P=$(head -c 540 long.txt)
if [ $B = rk356x ]; then COOL=${COOL:-52000}; N=${N:-40}; HOT=${HOT:-78000}; fi
N=${N:-128}; HOT=${HOT:-95000}; COOL=${COOL:-68000}
# run a command, and stop it and the kit if the board gets to HOT
watch() {
	"$@" & w=$!
	while kill -0 $w 2>/dev/null; do
		if [ "$(cat /sys/class/thermal/thermal_zone0/temp)" -ge "$HOT" ]; then
			kill $w; sleep 1; kill -9 $w 2>/dev/null
			echo "STOPPED: the board reached $HOT mC" >&3; echo hot > hot; break
		fi
		sleep 0.5
	done
	wait $w 2>/dev/null
}
rm -f hot; exec 3>&1
F=/sys/devices/system/cpu/cpu$ONE/cpufreq
tis() { cat $F/stats/time_in_state 2>/dev/null > $1; }
cool() {
	i=0
	while [ -n "${COOL:-}" ] && [ "$(cat /sys/class/thermal/thermal_zone0/temp)" -gt "${COOL:-0}" ] && [ $i -lt 120 ]; do
		sleep 3; i=$((i + 1))
	done
	tis t0
}
en() { # after cool
	tis t1
	echo "$(cat /sys/class/thermal/thermal_zone0/temp) mC, mean $(paste t0 t1 2>/dev/null | awk '{d=$4-$2; s+=d*$1; n+=d} END {printf "%d", n ? s/n/1000 : 0}') MHz"
}
st() { echo "$(cat /sys/class/thermal/thermal_zone0/temp) mC $(cat /sys/devices/system/cpu/cpu$ONE/cpufreq/scaling_cur_freq) kHz"; }
echo "# kit $B cpus $CPUS $(uname -r) $(date -u +%FT%TZ) governor $(cat /sys/devices/system/cpu/cpu$ONE/cpufreq/scaling_governor)"
echo "# THP $(cat /sys/kernel/mm/transparent_hugepage/enabled) start $(st)"
for f in charsiu_run.new charsiu_run.old; do [ -x ./$f ] && echo "# $f $(./$f --version | head -1)"; done
cat llama-commit.txt 2>/dev/null
free -m | sed -n 2p

ch() { # label binary model args, environment in E
	l=$1; b=$2; m=$3; shift 3; cool
	# shellcheck disable=SC2086
	watch env $E taskset -c $CPUS ./$b $m -t 4 --spec 0 --ignore-eos -n $N "$@" > out.txt 2> err.txt
	[ ! -f hot ] || exit 3
	echo "$l $(basename $m .gguf) | $(cat err.txt out.txt | grep -E 'prompt [0-9]+ tok in' | tail -1) | text $(sed '/tok\/s/d' out.txt | sha256sum | cut -c1-12) | $(en)"
}
lb1() { # label binary model args
	l=$1; b=$2; m=$3; shift 3; cool
	watch taskset -c $CPUS ./$b -m $m -t 4 -r 1 "$@" 2>/dev/null > o1.txt
	x=$(cat o1.txt | grep -E 'pp[0-9]|tg[0-9]' | awk -F'|' '{print $(NF-2), $(NF-1)}')
	[ ! -f hot ] || exit 3
	echo "$l $(basename $m .gguf) | $x tok/s | $(en)"
}

if [ "${KERN:-1}" = 1 ]; then
	watch ./cpukern_exact || echo "THE KERNELS ARE NOT EXACT HERE"
	for t in 1 4; do echo "$(CHARSIU_THREADS=$t CHARSIU_SECONDS=4 taskset -c $CPUS ./charsiu_membw 2>&1 | tail -1)"; done
	for d in ${PRFM:-0}; do for t in q4_0 q8_0 q6_K; do for mb in 0.02 0.2 64; do
		cool; echo "prfm $d"; watch env CHARSIU_CPU_PRFM=$d taskset -c $ONE ./cpukern_bench 1024 $mb 5 $t
		[ ! -f hot ] || exit 3
	done; done; done
	echo "# after the kernels $(st)"
fi
[ "${E2E:-1}" = 1 ] || exit 0
arm() { # name model
	case $1 in
	new|old)
		[ -x ./charsiu_run.$1 ] || return
		E="CHARSIU_NPU=0 ${XENV:-}"
		[ -n "${SHORT:-}" ] || ch "charsiu-$1-cpu p127" charsiu_run.$1 $2 -p "$P"
		[ -n "${DEEP:-}" ] || ch "charsiu-$1-cpu p1" charsiu_run.$1 $2 -p Hello ;;
	npu)
		[ -n "${NPU:-}" ] || return
		E="CHARSIU_NPU=1 ${NPUENV:-}"; b=charsiu_run.new; [ -x ./$b ] || b=charsiu_run.old
		ch "charsiu-npu p127" $b $2 -p "$P" ;;
	*)
		[ -x ./llama-bench.$1 ] || return
		[ -n "${SHORT:-}" ] || lb1 "llama-$1" llama-bench.$1 $2 -p 127 -n 0
		[ -n "${SHORT:-}" ] || lb1 "llama-$1" llama-bench.$1 $2 -p 0 -n $N -d 127
		[ -n "${DEEP:-}" ] || lb1 "llama-$1" llama-bench.$1 $2 -p 0 -n $N ;;
	esac
}
r=0; IFS=' ' ; set -- ${ARMS:-new $V old $V-kai npu}
while [ $r -lt "${ROT:-0}" ]; do r=$((r + 1)); x=$1; shift; set -- "$@" $x; done
r=0
while [ $r -lt "$REPS" ]; do
	r=$((r + 1)); echo "== repeat $r: $*"
	for m in $MODELS; do
		for a in "$@"; do arm $a $m; done
	done
	x=$1; shift; set -- "$@" $x
done
echo "# end $(st)"
