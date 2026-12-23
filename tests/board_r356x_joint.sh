#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# llama.cpp, charsiu on the CPU and charsiu with the RK356x NPU, one after the
# other on one board, for the RK3566/RK3568:
#
#   LLAMA=llama-bench CPU=charsiu_run NPU=charsiu_run I8=charsiu_run \
#   P=prompt.txt PN=127 MODELS="a.gguf b.gguf" sh board_r356x_joint.sh
#
#   llama  llama-bench: PN random tokens, then N decoded after them. Its load,
#          where it repacks the weights, is NOT in the prompt's time
#   cpu    charsiu, the CPU alone          fp16  the NPU in fp16
#   def    the NPU, no knob set       defrp  and the CPU repacks at its first token
#   int8   the NPU in int8, each slice's four largest inputs on the CPU
# charsiu runs are fresh processes: repacking or packing IS in the prompt's
# time, and the line under it says how much. The NPU arms decode on the CPU with
# whatever kernels their build has. ARMS and REPS choose; ROT=1 starts one arm later; N tokens decoded.
#
# PROMPTS="a.txt b.txt" runs every arm on each (then PN is only llama's).
# Before every arm it cools to COOL millidegrees; it kills an arm at HOT. The mean and
# the lowest CPU clock and the highest temperature of an arm end its line: only
# arms that kept the same clock compare the code.
T=/sys/class/thermal/thermal_zone0/temp; F=/sys/devices/system/cpu/cpu0/cpufreq
COOL=${COOL:-60000}; HOT=${HOT:-77500}; N=${N:-32}; REPS=${REPS:-1}; TMP=${TMPDIR:-$PWD}
DF=$(ls -d /sys/class/devfreq/*.npu | head -1); PROMPTS=${PROMPTS:-$P}
T0=$(dmesg | grep -c "timed out")
watch() {  # pid: the clocks and the heat while it runs
	hi=0; lo=9999999; sum=0; n=0; up=0
	# read, not cat: a process every sample is work for the arm to wait on
	while kill -0 "$1" 2>/dev/null; do
		read -r c < $F/scaling_cur_freq; read -r t < $T; read -r f < "$DF/cur_freq"
		n=$((n + 1)); sum=$((sum + c / 1000))
		[ "$c" -lt $lo ] && lo=$c; [ "$t" -gt $hi ] && hi=$t
		[ "$f" -ge 700000000 ] && up=$((up + 1))
		[ "$t" -gt "$HOT" ] && { kill "$1"; S="too hot"; return 1; }
		sleep 0.5
	done
	S="CPU mean $((sum / n)) min $((lo / 1000)) MHz, max $((hi / 1000)) C, NPU at 700 MHz in $up of $n"
}
go() {  # label, model, command
	l=$1; m=$2; shift 2
	w=0; while [ "$(cat $T)" -gt "$COOL" ] && [ $w -lt 100 ]; do sleep 3; w=$((w + 1)); done
	"$@" > "$TMP/j.$$" 2>&1 &
	watch $! || { echo "$l | $(basename "$m" .gguf) | killed at $((t / 1000)) C, no number"; return 0; }
	r=$(grep -ao '\[load .*' "$TMP/j.$$"; awk -F'|' '/ (pp|tg)[0-9]/{print $(NF-2), $(NF-1), "tok/s"}' "$TMP/j.$$")
	echo "$l | $(basename "$m" .gguf) | $r | $S"
	# the part of a fresh process's prompt that is repacking (the CPU) or
	# packing (the NPU, some of it while the NPU works)
	grep -ao 'charsiu: .*repacked.*\|charsiu: rk356x NPU pipeline: .*waiting.*' "$TMP/j.$$" | sed 's/^/    /'
	[ "$(dmesg | grep -c "timed out")" -gt "$T0" ] && { echo "STOP: a new NPU timeout"; exit 1; }
	return 0
}
arm() {
	case $1 in
	llama) go "llama p$PN" "$2" "$LLAMA" -m "$2" -t 4 -r 1 -p "$PN" -n 0
	       [ "$N" -lt 8 ] || go "llama d$N" "$2" "$LLAMA" -m "$2" -t 4 -r 1 -p 0 -n "$N" -d "$PN" ;;
	cpu)   go "cpu" "$2" env CHARSIU_NPU=0 "$CPU" "$2" -t 4 --spec 0 --ignore-eos -n "$N" -f "$P" ;;
	fp16)  go "fp16" "$2" env CHARSIU_NPU=1 CHARSIU_NPU356X_INT8=0 "$NPU" "$2" -t 4 --spec 0 --ignore-eos -n "$N" -f "$P" ;;
	defrp) go "defrp" "$2" env CHARSIU_NPU=1 CHARSIU_CPU_REPACK=2 "$NPU" "$2" -t 4 --spec 0 --ignore-eos -n "$N" -f "$P" ;;
	def)   go "def" "$2" env CHARSIU_NPU=1 "$NPU" "$2" -t 4 --spec 0 --ignore-eos -n "$N" -f "$P" ;;
	# one build, the NPU with and without k, v and up (KVUP): the default's question
	fp16k[01]) go "$1" "$2" env CHARSIU_NPU356X_MIN=8 CHARSIU_NPU=1 CHARSIU_NPU356X_INT8=0 CHARSIU_NPU356X_KVUP=${1#fp16k} "$NPU" "$2" -t 4 --spec 0 --ignore-eos -n "$N" -f "$P" ;;
	int8k[01]) go "$1" "$2" env CHARSIU_NPU356X_MIN=8 CHARSIU_NPU=1 CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_I8_TOP=4 CHARSIU_NPU356X_KVUP=${1#int8k} "$NPU" "$2" -t 4 --spec 0 --ignore-eos -n "$N" -f "$P" ;;
	int8)  go "int8" "$2" env CHARSIU_NPU=1 CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_I8_TOP=4 "$I8" "$2" -t 4 --spec 0 --ignore-eos -n "$N" -f "$P" ;;
	esac
}
echo "$(uname -r) governor $(cat $F/scaling_governor), NPU $(cat "$DF/governor") $(cat "$DF/min_freq")-$(cat "$DF/max_freq"), start $(cat $T)"
for b in $CPU $NPU $I8; do echo "$b $($b --version 2>&1 | head -1)"; done
# shellcheck disable=SC2086
set -- ${ARMS:-llama cpu fp16 int8}
k=0; while [ $k -lt "${ROT:-0}" ]; do x=$1; shift; set -- "$@" "$x"; k=$((k + 1)); done
k=0; while [ $k -lt "$REPS" ]; do
	echo "== $*"
	for P in $PROMPTS; do echo "-- $P"
		for m in $MODELS; do for a in "$@"; do arm "$a" "$m"; done; done
	done
	x=$1; shift; set -- "$@" "$x"; k=$((k + 1))
done
rm -f "$TMP/j.$$"; echo "== done, $(cat $T)"
