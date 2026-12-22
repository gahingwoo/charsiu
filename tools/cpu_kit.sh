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
#   SHORT=1      leaves out the 127-token prompt
# Per repeat, interleaved: a 127-token prompt then 128 tokens decoded, and 128
# tokens decoded from an empty context; llama-bench the same (-p 127, -n 128 at
# depth 0 and at depth 127). Each line has the temperature and the clock after it.
cd "$(dirname "$0")" || exit 1
C=$(tr '\0' ' ' < /proc/device-tree/compatible 2>/dev/null)
case $C in
*rk3588*) B=rk3588; CPUS=4-7; ONE=4; V=dot ;;
*rk3576*) B=rk3576; CPUS=4-7; ONE=4; V=v8 ;;
*rk3566*|*rk3568*) B=rk356x; CPUS=0-3; ONE=1; V=dot ;;
*) echo "not one of the three boards: $C"; exit 2 ;;
esac
REPS=${REPS:-3}; P=$(head -c 540 long.txt)
st() { echo "$(cat /sys/class/thermal/thermal_zone0/temp) mC $(cat /sys/devices/system/cpu/cpu$ONE/cpufreq/scaling_cur_freq) kHz"; }
echo "# kit $B cpus $CPUS $(uname -r) $(date -u +%FT%TZ) governor $(cat /sys/devices/system/cpu/cpu$ONE/cpufreq/scaling_governor)"
echo "# THP $(cat /sys/kernel/mm/transparent_hugepage/enabled) start $(st)"
for f in charsiu_run.new charsiu_run.old; do [ -x ./$f ] && echo "# $f $(./$f --version | head -1)"; done
cat llama-commit.txt 2>/dev/null
free -m | sed -n 2p

ch() { # label binary model args, environment in E
	l=$1; b=$2; m=$3; shift 3
	# shellcheck disable=SC2086
	env $E taskset -c $CPUS ./$b $m -t 4 --spec 0 --ignore-eos "$@" > out.txt 2> err.txt
	echo "$l $(basename $m .gguf) | $(grep -E 'tok/s' err.txt out.txt | sed 's/^[a-z.]*txt://' | tail -1) | text $(sed '/tok\/s/d' out.txt | sha256sum | cut -c1-12) | $(st)"
}
lb() { # label binary model
	taskset -c $CPUS ./$2 -m $3 -t 4 -r 1 -p "$PP" -n 0 -o csv 2>/dev/null > o1.txt
	taskset -c $CPUS ./$2 -m $3 -t 4 -r 1 -p 0 -n 128 -d "$DD" 2>/dev/null | grep tg128 > o2.txt
	[ "$PP" = 0 ] || echo "$1 $(basename $3 .gguf) | prompt $PP tokens: $(tail -1 o1.txt | awk -F'","' '{print $(NF-1)}') tok/s | $(st)"
	sed "s/^/$1 $(basename $3 .gguf) /" o2.txt; echo "  $(st)"
}

if [ "${KERN:-1}" = 1 ]; then
	./cpukern_exact || echo "THE KERNELS ARE NOT EXACT HERE"
	for t in 1 4; do echo "$(CHARSIU_THREADS=$t CHARSIU_SECONDS=4 taskset -c $CPUS ./charsiu_membw 2>&1 | tail -1)"; done
	for d in ${PRFM:-0}; do for t in q4_0 q8_0 q6_K; do for mb in 0.02 0.2 64; do
		echo "prfm $d"; CHARSIU_CPU_PRFM=$d taskset -c $ONE ./cpukern_bench 1024 $mb 5 $t
	done; done; done
	echo "# after the kernels $(st)"
fi
[ "${E2E:-1}" = 1 ] || exit 0
PP=127; DD=0,127; [ -z "${SHORT:-}" ] || { PP=0; DD=0; }
r=0
while [ $r -lt "$REPS" ]; do
	r=$((r + 1)); echo "== repeat $r"
	for m in $MODELS; do
		for a in new old; do
			[ -x ./charsiu_run.$a ] || continue
			E="CHARSIU_NPU=0 ${XENV:-}"
			[ -n "${SHORT:-}" ] || ch "charsiu-$a-cpu p127" charsiu_run.$a $m -n 128 -p "$P"
			ch "charsiu-$a-cpu p1" charsiu_run.$a $m -n 128 -p Hello
		done
		if [ -n "${NPU:-}" ]; then
			E="CHARSIU_NPU=1 ${NPUENV:-}"; a=new; [ -x ./charsiu_run.new ] || a=old
			ch "charsiu-$a-npu p127" charsiu_run.$a $m -n 128 -p "$P"
		fi
		for v in $V $V-kai; do
			[ -x ./llama-bench.$v ] && lb "llama-$v" llama-bench.$v $m
		done
	done
done
echo "# end $(st)"
