#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# RK3588: who should decode? The NPU, the four A76, or both, against
# llama.cpp's Q4_0 on the same boot. One session, 28 minutes at the most.
#
#   setsid nohup bash run-modes.sh MODELDIR > modes.txt 2>&1 < /dev/null &
#   REPS=3  LIMIT=1680 (s, cooling and the last run in it)  RUNMAX=120 (s a run)
#    GATE=72 COOL=300 (C, s)  HOT=88 (C)  NPU=0 (CPU arms only)
#
# MODELDIR: Qwen3-0.6B-Q8_0.gguf and Qwen3-1.7B-Q8_0.gguf, each with its .aclip
# beside it (release aclip-1), and Qwen3-*-Q4_0.gguf for llama-bench and the
# arms that decode the file's own weights. A missing file is said and skipped.
#
# UNATTENDED. It does not reboot, load a module, touch the kernel, the clocks'
# limits for good, or run anything meant to fail. The CPU governor and the
# NPU's min_freq are set for the session and put back at the end, however it
# ends (KEEP=1 leaves them alone, and then it needs `performance` already).
# It stops for good at HOT, at LIMIT, and when anything on the NPU ends with a
# status other than 0 or says a job failed, and prints the table of what it has.
# A CPU arm that fails is only left out. A run is never killed while it works,
# only one that has made no end in RUNMAX: TERM, and KILL ten seconds later. One
# that not even KILL ends (a thread stuck in the kernel) leaves this script
# waiting, so a second process watches: past that run's deadline, or when this
# script is gone, it puts the clocks back, says why, prints the table and starts
# nothing.
#
# Arms of W4A8 weights: they move work, not bits, and must print one text.
#   f0       no CPU share                               (the NPU alone, for speed)
#   auto     today's default: a CPU share of 0.15; the control
#   eo       auto + CHARSIU_NPU3588_W4_EO=1             (the row kernel alone)
#   early    auto + CHARSIU_NPU3588_CPU_EARLY=1         (the early submits alone)
#   npu      --mode npu
#   both     --mode both, which is auto + eo + early
#   both25 both40 both60 both80   --mode both at that share
#   both100  the CPU has every layer's rows, the NPU the prompt and the head
#   cpurows  the head's rows too: the NPU has the prompt alone
# Arms of the gguf's own weights by the repacked kernels: another text.
#   cpu8     --mode cpu, the Q8_0 file        cpu4   --mode cpu, the Q4_0 file
#   q4dec    the Q4_0 file, prompt on the NPU (int8), decode on the CPU
#            (CHARSIU_NPU3588_DECODE_CPU=1); its first tokens carry the
#            repacking, so its last 64 are in the table as well
#   llama    llama-bench Q4_0, -t 4 on the A76: 127 tokens of prompt, and 128
#            decoded behind 127, which is what every charsiu arm does
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MD=${1:?usage: run-modes.sh MODELDIR}
WATCH=; [ "$MD" != --watchdog ] || { WATCH=1; OUT=$2; PARENT=$3; }
REPS=${REPS:-3} LIMIT=${LIMIT:-1680} GATE=${GATE:-72} COOL=${COOL:-300} HOT=${HOT:-88}
RUNMAX=${RUNMAX:-120} GRACE=${GRACE:-10}
START=$(date +%s)
CPUS=${CPUS:-4-7}                # the A76
RUN=$HERE/charsiu_run LB=$HERE/llama-bench.dot
[ -n "$WATCH" ] || { OUT=$HERE/out-$(date -u +%m%d-%H%M%S); mkdir -p "$OUT" || exit 2; }
RES=$OUT/results.tsv
[ -n "$WATCH" ] || : > "$RES" || { echo "STOP: cannot write in $OUT"; exit 2; }
S=${SYSROOT:-}                   # a made-up /sys and /proc, for a dry run
N=$S/sys/class/devfreq/fdab0000.npu

hot() { (cat "$S"/sys/class/thermal/thermal_zone*/temp 2>/dev/null; echo 0) | sort -n | tail -1; }
left() { echo $((LIMIT - $(date +%s) + START)); }
STOP=
stop() { [ -n "$STOP" ] || { STOP=$1; echo "STOP: $1"; }; }
# may another run start, one that may take $1 s? Never one whose own limit would
# pass the session's, the wait for the board to cool counted.
may() {
	local need=$(($1 + GRACE))
	[ -z "$STOP" ] || return 1
	while :; do
		[ ! -e "$OUT/gave-up" ] || { stop "the watchdog had to end the session"; return 1; }
		[ "$(left)" -ge "$need" ] || { stop "$(left) of the $LIMIT s are left and the next run may take $need"; return 1; }
		[ "$COOL" -gt 0 ] && [ "$(hot)" -ge $((GATE * 1000)) ] || return 0
		sleep 2; COOL=$((COOL - 2))
		[ "$COOL" -gt 0 ] || echo "# the time for cooling is used up; read the temperatures"
	done
}
# lim SECONDS COMMAND...: the command under its limit, its deadline where the
# watchdog reads it (one file a caller: two of them run at once in part 3)
lim() {
	local t=$1 f=$OUT/run.$BASHPID rc x w=; shift
	for x; do case $x in "$HERE"/*) w=${x##*/}; break ;; esac; done
	echo "$(($(date +%s) + t + GRACE + ${SLACK:-20})) ${w:-$1}" > "$f.new"; mv "$f.new" "$f"
	timeout -k "$GRACE" "$t" "$@"; rc=$?
	rm -f "$f"
	return $rc
}
# after npu|cpu STATUS FILE WHAT: what ends the session after a run
after() {
	[ "$(hot)" -lt $((HOT * 1000)) ] || stop "the board reached $(($(hot) / 1000)) C"
	if [ "$1" = npu ]; then
		if [ -f "$3" ] && grep -q "failed on core\|attention failed\|timed out\|submit failed" "$3"; then
			stop "an NPU job failed in $3; reboot the board before using the NPU again"
		elif [ "$2" != 0 ]; then
			stop "$4 ended with status $2 (124 its time limit, 137 killed); the NPU may be stuck: look at dmesg and reboot before using it again"
		fi
	elif [ "$2" != 0 ]; then
		echo "# $4 ended with status $2: left out, it does not use the NPU"
	fi
}
clocks() { echo "$(cat "$S"/sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq 2>/dev/null)/$(cat "$S"/sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq 2>/dev/null) kHz npu $(cat "$N"/cur_freq 2>/dev/null)"; }

table() {
	echo; echo "## medians (decode tok/s, lowest, highest; the last 64 tokens; prompt ms; cores busy in decode)"
	sort -t"$(printf '\t')" -k1,1 -k2,2 -k4,4n "$RES" | awk -F'\t' '
	function med1(s,   x, k, i, j, t) { k = split(s, x, " "); for (i = 2; i <= k; i++) for (j = i; j > 1 && x[j] + 0 < x[j-1] + 0; j--) { t = x[j]; x[j] = x[j-1]; x[j-1] = t } return x[int((k + 1) / 2)] }
	function flush() { if (n) { k = m "\t" a; med[k] = v[int((n + 1) / 2)]; lo[k] = v[1]; hi[k] = v[n]; cp[k] = med1(c); pr[k] = med1(p); la[k] = med1(l); h[k] = tx; cnt[k] = n; ord[++q] = k } n = 0; tx = c = p = l = "" }
	$1 != m || $2 != a { flush(); m = $1; a = $2 }
	{ v[++n] = $4; c = c " " $5; p = p " " $7; l = l " " $8; if (tx == "") tx = $6; else if (tx != $6) tx = "DIFFERS" }
	END {
		flush()
		for (i = 1; i <= q; i++) {
			k = ord[i]; split(k, z, "\t"); L = med[z[1] "\tllama"]; T = h[z[1] "\tauto"]
			own = z[2] == "llama" || z[2] ~ /^cpu[48]$/ || z[2] == "q4dec"
			w = own ? "own text" : T == "" ? "no auto to compare" : h[k] == T ? "same text" : "TEXT DIFFERS FROM auto"
			printf "%-11s %-8s %6.2f (%6.2f %6.2f)  last %6s  prompt %5s  %4s cores  %s  %s, %d runs\n", z[1], z[2], med[k], lo[k], hi[k], la[k], pr[k], cp[k], L ? sprintf("%.2fx llama.cpp", med[k] / L) : "-", w, cnt[k]
		}
		print ""
		for (i = 1; i <= q; i++) { split(ord[i], z, "\t"); if (!(z[1] in seen)) { seen[z[1]] = 1; ms[++nm] = z[1] } }
		for (j = 1; j <= nm; j++) {
			x = ms[j]; A = x "\tauto"; best = ""; o = ""
			if (!(A in med)) { print "RULE " x ": no auto arm, nothing to decide"; continue }
			for (i = 1; i <= q; i++) {
				k = ord[i]; split(k, z, "\t"); if (z[1] != x || z[2] == "llama" || k == A) continue
				if (z[2] ~ /^cpu[48]$/ || z[2] == "q4dec") { if (cnt[k] >= 3 && lo[k] > hi[A] && (o == "" || med[k] > med[o])) o = k; continue }
				if (h[k] != h[A] || h[k] == "DIFFERS" || cnt[k] < 3) continue
				if (lo[k] > hi[A] && (best == "" || med[k] > med[best])) best = k
			}
			if (best != "") { split(best, z, "\t"); printf "RULE %s: auto becomes %s, %.2f against %.2f tok/s, the same text", x, z[2], med[best], med[A] }
			else printf "RULE %s: auto stays as it is, %.2f tok/s; no arm with its text is clearly faster", x, med[A]
			L = med[x "\tllama"]; if (L) printf "; llama.cpp %.2f", L
			print ""
			if (o != "" && (best == "" || med[o] > med[best])) { split(o, z, "\t"); printf "     %s is faster still at %.2f with other weights: it needs a perplexity and a chat check first\n", z[2], med[o] }
		}
	}'
	cat <<'R'

# THE RULE. auto takes the arm with auto's own text whose LOWEST run is above
# auto's HIGHEST, three runs or more, the highest median of those; else it stays.
# It is a rule per model size only if both models agree. An arm of the file's own
# weights never wins by speed alone. npu is judged by its cores, not its speed.
# TEXT DIFFERS, or a wrong hash above, means that knob is broken and none of its
# speeds count.
R
}
# what was changed, "FILE VALUE" a line, put back and read back. Each write is a
# process of its own with five seconds: one that a stuck driver holds must not
# keep the others from being put back.
restore() {
	local f v p i bad=
	while read -r f v; do
		( echo "$v" > "$f" ) 2>/dev/null & p=$!
		for i in $(seq 50); do kill -0 $p 2>/dev/null || break; sleep 0.1; done
		v="$v $(timeout -k 1 3 cat "$f" 2>/dev/null)"
		[ "${v% *}" = "${v#* }" ] || bad="$bad
# NOT PUT BACK: $f is ${v#* }, it was ${v% *}"
	done 2>/dev/null < "$OUT/changed"
	RESTORED=$bad
}
# a signal is taken where the script stands, which is inside a redirected run
exec 3>&1 4>&2
finish() {
	trap '' INT TERM HUP; trap - EXIT
	exec 1>&3 2>&4
	restore; : > "$OUT/restored"
	[ -n "$RESTORED" ] && echo "$RESTORED" || { [ ! -s "$OUT/changed" ] || echo "# put back and read back: $(cut -d' ' -f1 "$OUT/changed" | sed 's/.*\/\([^/]*\/[^/]*\)$/\1/' | tr '\n' ' ')"; }
	table
	echo "# end $(date -u +%FT%TZ), $(($(date +%s) - START)) s, $(($(hot) / 1000)) C${STOP:+, stopped: $STOP}; files in $OUT"
}
if [ -n "$WATCH" ]; then
	trap '' INT TERM HUP
	while [ ! -e "$OUT/restored" ]; do
		sleep 1; why=
		kill -0 "$PARENT" 2>/dev/null || why="the session is gone (killed)"
		for f in "$OUT"/run.*; do
			case $f in *.new) continue ;; esac
			{ read -r t x < "$f"; } 2>/dev/null || continue
			[ "$(date +%s)" -le "$t" ] || why="$x did not end, not even when killed: stuck in the kernel"
		done
		[ -n "$why" ] && [ ! -e "$OUT/restored" ] || continue
		: > "$OUT/gave-up"; restore
		echo; echo "WATCHDOG: $why. The clocks were put back and nothing else is started; reboot before using the NPU again.$RESTORED"
		table
		echo "# end by the watchdog $(date -u +%FT%TZ); files in $OUT"
		exit 0
	done
	exit 0
fi
trap finish EXIT
trap 'stop "a signal" >&3; exit 1' INT TERM HUP

chmod +x "$RUN" "$LB" "$HERE"/charsiu_ppl "$HERE"/charsiu_membw "$HERE"/rk3588_gemm_bench 2>/dev/null
for f in "$RUN" "$LB" "$HERE/charsiu_ppl" "$HERE/charsiu_membw" "$HERE/rk3588_gemm_bench" "$HERE/long.txt"; do
	[ -e "$f" ] || { stop "missing $f"; exit 2; }
done
tr '\0' ' ' < "$S/proc/device-tree/compatible" 2>/dev/null | grep -q rockchip,rk3588 || { stop "not an RK3588"; exit 2; }
others=$(pgrep -x 'charsiu_run|charsiu_serve|charsiu_ppl|llama-bench.*' | tr '\n' ' ')
[ -z "$others" ] || { stop "something is running already (pid $others)"; exit 2; }
echo "# run-modes $(sha256sum "$RUN" | cut -c1-12) ($("$RUN" --version 2>&1 | head -1)), $(cat "$HERE/llama-commit.txt" 2>/dev/null | head -1 | cut -c1-60), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# disk: $(df -h "$OUT" "$MD" 2>/dev/null | awk 'NR > 1 {print $4 " free on " $6}' | sort -u | tr '\n' ';')"
[ "$(df -Pk "$OUT" | awk 'NR == 2 {print $4}')" -ge 20480 ] || { stop "under 20 MB free for the logs in $OUT"; exit 2; }
fan=
for d in "$S"/sys/class/thermal/cooling_device*; do
	case "$(cat "$d/type" 2>/dev/null)" in *fan*) fan="$fan $(cat "$d/type") at $(cat "$d/cur_state" 2>/dev/null) of $(cat "$d/max_state" 2>/dev/null);" ;; esac
done
for f in "$S"/sys/class/hwmon/hwmon*/fan1_input "$S"/sys/class/hwmon/hwmon*/pwm1; do
	[ ! -r "$f" ] || fan="$fan $(basename "$f") $(cat "$f" 2>/dev/null);"
done
echo "# fan:${fan:- not readable}"
echo "# /dev/accel: $(ls -l "$S/dev/accel" 2>&1 | grep -v '^total' | tr '\n' ';')"
USE_NPU=${NPU:-1}
[ -e "$S/dev/accel/accel0" ] || { echo "# no /dev/accel/accel0: the CPU arms only"; USE_NPU=0; }
if [ $USE_NPU = 1 ] && ! { [ -r "$S/dev/accel/accel0" ] && [ -w "$S/dev/accel/accel0" ]; }; then
	echo "# this user cannot open the NPU (group render): the CPU arms only"; USE_NPU=0
fi
set_for_now() { # FILE VALUE
	[ "$(cat "$1" 2>/dev/null)" != "$2" ] && [ "${KEEP:-0}" = 0 ] && [ -w "$1" ] || return 0
	echo "$1 $(cat "$1")" >> "$OUT/changed"; echo "$2" > "$1"
}
# before the first change, so there is no moment without it
: > "$OUT/changed"
setsid bash "$0" --watchdog "$OUT" $$ < /dev/null &
for g in "$S"/sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	set_for_now "$g" performance
	[ "$(cat "$g" 2>/dev/null)" = performance ] || { stop "$g is not performance and this user cannot set it: the CPU arms would be throttled (r445)"; exit 2; }
done
[ $USE_NPU = 0 ] || set_for_now "$N/min_freq" "$(cat "$N/max_freq" 2>/dev/null)"
[ $USE_NPU = 0 ] || [ "$(cat "$N/max_freq" 2>/dev/null)" = 1000000000 ] || echo "# WARN the NPU has no 1 GHz here (devfreq max $(cat "$N/max_freq" 2>/dev/null || echo none)): its arms are not the ones the README has"
irq=$(for d in "$S"/proc/irq/[0-9]*; do ls "$d" 2>/dev/null | grep -q '\.npu$' && printf '%s ' "$(cat "$d/smp_affinity_list")"; done)
echo "# NPU interrupts on CPUs: ${irq:-not found} (one A76 each is right; roaming costs a sixth of decode, r572)"
echo "# rocket srcversion $(cat "$S"/sys/module/rocket/srcversion 2>/dev/null || echo unknown); $(clocks); $(($(hot) / 1000)) C; $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB free"

PROMPT=$(head -c 540 "$HERE/long.txt")
base_env() { # MODEL FILE
	# ASPLIT=0 is what the front door runs on these two files
	echo "CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_ASPLIT=0 CHARSIU_NPU_W4_ACLIP=$2.aclip"
	[ "$1" != Qwen3-0.6B ] || echo "CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn"
}
arm_env() { # ARM; the knobs beside base_env, every one named
	local o="CHARSIU_NPU3588_W4_EO=0 CHARSIU_NPU3588_CPU_EARLY=0" b="CHARSIU_MODE=both CHARSIU_NPU3588_W4_EO=1 CHARSIU_NPU3588_CPU_EARLY=1"
	case $1 in
	f0)      echo "$o CHARSIU_NPU3588_CPU_FRAC=0" ;;
	auto)    echo "CHARSIU_MODE=auto $o CHARSIU_NPU3588_CPU_FRAC=0.15" ;;
	eo)      echo "CHARSIU_NPU3588_W4_EO=1 CHARSIU_NPU3588_CPU_EARLY=0 CHARSIU_NPU3588_CPU_FRAC=0.15" ;;
	early)   echo "CHARSIU_NPU3588_W4_EO=0 CHARSIU_NPU3588_CPU_EARLY=1 CHARSIU_NPU3588_CPU_FRAC=0.15" ;;
	npu)     echo "CHARSIU_MODE=npu" ;;
	both)    echo "$b CHARSIU_NPU3588_CPU_FRAC=0.15" ;;
	both25)  echo "$b CHARSIU_NPU3588_CPU_FRAC=0.25" ;;
	both40)  echo "$b CHARSIU_NPU3588_CPU_FRAC=0.4" ;;
	both60)  echo "$b CHARSIU_NPU3588_CPU_FRAC=0.6" ;;
	both80)  echo "$b CHARSIU_NPU3588_CPU_FRAC=0.8" ;;
	both100) echo "$b CHARSIU_NPU3588_CPU_FRAC=1" ;;
	cpurows) echo "$b CHARSIU_NPU3588_CPU_FRAC=1 CHARSIU_NPU3588_CPU_FRAC_HEAD=1" ;;
	esac
}
go() { # MODEL ARM REP FILE ENV...: one timed run and its line
	local m=$1 a=$2 r=$3 f=$4 o h g c p l T0 rc kind=cpu
	shift 4
	case " $* " in *" CHARSIU_NPU=1 "*) kind=npu ;; esac
	may "$RUNMAX" || return
	T0=$(hot); o=$OUT/$m-$a-$r
	lim "$RUNMAX" env "$@" "$RUN" "$f" -n 128 -t 4 --spec 0 --temp 0 --ignore-eos -p "$PROMPT" > "$o.out" 2> "$o.err"; rc=$?
	h=$(sed '/^\[load /,$d' "$o.out" | sha256sum | cut -c1-12)
	g=$(grep -ho 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' "$o.out" | awk '{print $(NF-1)}')
	l=$(grep -ho 'last [0-9]* tok [0-9.]*' "$o.out" | awk '{print $NF}')
	p=$(grep -ho 'prompt [0-9]* tok in [0-9]* ms' "$o.out" | awk '{print $5}')
	c=$(grep -ho 'CPU during decode: [0-9.]*' "$o.err" | awk '{print $NF}')
	[ $rc != 0 ] || [ -z "$g" ] || printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$m" "$a" "$r" "$g" "${c:-?}" "$h" "${p:-?}" "${l:-?}" >> "$RES"
	echo "$r $m $a: ${g:-FAILED: $(tail -1 "$o.err")} tok/s, last 64 ${l:-?}, prompt ${p:-?} ms, ${c:-?} cores, $(grep -ho 'peak [0-9]* MB' "$o.out"), text $h, $((T0 / 1000))-$(($(hot) / 1000)) C, $(clocks)"
	grep -h "is what runs:" "$o.err" | sed 's/^/#   /'
	[ $rc != 0 ] || [ -n "$g" ] || rc="0 and no result"
	after $kind "$rc" "$o.err" "$m $a"
}
llama() { # MODEL REP FILE
	local v p
	may $((2 * RUNMAX + GRACE)) || return
	p=$(lim "$RUNMAX" taskset -c $CPUS "$LB" -m "$3" -t 4 -p 127 -n 0 -r 1 2>/dev/null | awk -F'|' '/pp127/ {split($(NF-1), x, " "); if (x[1] > 0) printf "%d", 127000 / x[1]}')
	v=$(lim "$RUNMAX" taskset -c $CPUS "$LB" -m "$3" -t 4 -p 0 -n 128 -d 127 -r 1 2>/dev/null | awk -F'|' '/tg128/ {split($(NF-1), x, " "); print x[1]}')
	[ -z "$v" ] || printf '%s\tllama\t%s\t%s\t4\t-\t%s\t-\n' "$1" "$2" "$v" "${p:-?}" >> "$RES"
	echo "$2 $1 llama: ${v:-FAILED} tok/s behind 127 tokens, prompt ${p:-?} ms, 4 threads, $(($(hot) / 1000)) C, $(clocks)"
	after cpu 0 "" llama
}

models=""
for m in Qwen3-0.6B Qwen3-1.7B; do
	if [ -f "$MD/$m-Q8_0.gguf" ]; then models="$models $m"; else echo "# $m skipped: no $m-Q8_0.gguf in $MD"; fi
	[ -f "$MD/$m-Q8_0.gguf.aclip" ] || echo "# no $m-Q8_0.gguf.aclip: no W4A8 arms for $m"
	[ -f "$MD/$m-Q4_0.gguf" ] || echo "# no $m-Q4_0.gguf: no llama.cpp, cpu4 or q4dec for $m"
done
one() { # MODEL ARM REP
	local F=$MD/$1-Q8_0.gguf Q=$MD/$1-Q4_0.gguf
	case $2 in
	llama) [ ! -f "$Q" ] || llama "$1" "$3" "$Q" ;;
	cpu8)  go "$1" cpu8 "$3" "$F" CHARSIU_MODE=cpu ;;
	cpu4)  [ ! -f "$Q" ] || go "$1" cpu4 "$3" "$Q" CHARSIU_MODE=cpu ;;
	q4dec) [ $USE_NPU = 0 ] || [ ! -f "$Q" ] || go "$1" q4dec "$3" "$Q" CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 \
			CHARSIU_NPU3588_CORES=3 CHARSIU_NPU3588_W4=0 CHARSIU_NPU3588_DECODE_CPU=1 ;;
	*)     [ $USE_NPU = 0 ] || [ ! -f "$F.aclip" ] || go "$1" "$2" "$3" "$F" $(base_env "$1" "$F") $(arm_env "$2") ;;
	esac
}
interleave() { # REPS MODEL ARM...: every other repeat backwards, so no arm is always the warm one
	local n=$1 m=$2 r a arms; shift 2
	for r in $(seq "$n"); do
		arms="$*"; [ $((r % 2)) = 1 ] || arms=$(echo "$@" | tr ' ' '\n' | tac | tr '\n' ' ')
		for a in $arms; do one "$m" "$a" "${TAG:-}$r"; [ -z "$STOP" ] || return; done
	done
}

echo "## 1. the arms whose NPU shapes a board has run before, interleaved"
for m in $models; do
	if [ $m = Qwen3-0.6B ]; then interleave "$REPS" $m llama auto f0 eo early npu both both25 both40 both100 cpurows cpu4 q4dec cpu8
	else interleave "$REPS" $m llama auto npu both both40 both100 cpu4 q4dec; fi
done

echo "## 2. the logits, long.txt -n 300, decode path, r491's arithmetic (KV16=0, ATTN_PV_FMA=0)"
for m in $models; do
	F=$MD/$m-Q8_0.gguf; want=9e8fca7176bf8426; [ $m = Qwen3-0.6B ] || want=9d799f392c0b7a8a
	[ $USE_NPU = 1 ] && [ -f "$F.aclip" ] || continue
	for a in auto both both100; do
		may "$RUNMAX" || break
		lim "$RUNMAX" env $(base_env $m "$F") $(arm_env $a) CHARSIU_KV16=0 CHARSIU_ATTN_PV_FMA=0 "$HERE/charsiu_ppl" "$F" "$HERE/long.txt" -n 300 > "$OUT/l-$m-$a.txt" 2>&1; rc=$?
		x=$(grep -ho 'fnv64 [0-9a-f]*' "$OUT/l-$m-$a.txt" | tail -1 | cut -d' ' -f2)
		echo "$m $a ${x:-none} $([ "$x" = $want ] && echo "as r491" || echo "WRONG, r491 has $want")"
		after npu $rc "$OUT/l-$m-$a.txt" "charsiu_ppl $m $a"
	done
done

if [ $USE_NPU = 1 ]; then
	echo "## 3. memory: the A76 alone, the NPU alone, both at once (r443's shape, the head)"
	rd() { CHARSIU_THREADS=$1 CHARSIU_SECONDS=$2 lim 60 taskset -c $CPUS "$HERE/charsiu_membw" 2>&1 | grep -o '[0-9.]* GB/s' | tail -1; }
	np() { # REPS: the rate on stdout, all of it in np.txt, the status in np.rc
		echo "no status" > "$OUT/np.rc"
		lim 60 "$HERE/rk3588_gemm_bench" --k 1024 --n 151936 --m 1 --layout 1x1 --cores 3 --stream 4096 --reps "$1" > "$OUT/np.txt" 2>&1
		echo $? > "$OUT/np.rc"
		grep -o 'med [0-9]* min.*GB/s' "$OUT/np.txt" | head -1
	}
	npok() { after npu "$(cat "$OUT/np.rc")" "$OUT/np.txt" rk3588_gemm_bench; [ -z "$STOP" ]; }
	nirq() { awk '$NF ~ /\.npu$/ {for (i = 2; i <= NF; i++) if ($i ~ /^[0-9]+$/) s += $i} END {print s + 0}' "$S/proc/interrupts"; }
	may 130 && { echo "4 readers alone: $(rd 4 3)"; echo "NPU alone, 156 MB a job: $(np 400)"; npok; }
	for t in 1 4; do
		may 210 || break
		# readers over the whole of the NPU's run, then the NPU over the whole of theirs
		rd $t 20 > /dev/null & p=$!
		x=$(np 400); kill -0 $p 2>/dev/null || x="$x (the readers had finished: not valid)"
		wait $p; npok || break
		np 2000 > /dev/null & p=$!
		for i in $(seq 100); do kill -0 $p 2>/dev/null || break; a=$(nirq); sleep 0.2; [ $(($(nirq) - a)) -lt 30 ] || break; done
		y=$(rd $t 3); kill -0 $p 2>/dev/null || y="$y (the NPU had finished: not valid)"
		wait $p; npok
		echo "$t readers and the NPU: NPU $x; readers $y"
	done

	echo "## 4. where the time goes (stage clocks on: not for the table)"
	for m in $models; do
		F=$MD/$m-Q8_0.gguf; [ -f "$F.aclip" ] || continue
		for a in auto both100; do
			may "$RUNMAX" || break
			lim "$RUNMAX" env $(base_env $m "$F") $(arm_env $a) CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1 "$RUN" "$F" -n 128 -t 4 \
				--spec 0 --temp 0 --ignore-eos -p Hello > "$OUT/p-$m-$a.out" 2> "$OUT/p-$m-$a.err"; rc=$?
			echo "### $m $a"
			awk '/^charsiu stages:/ {f=1; n=0} f && n++ < 17' "$OUT/p-$m-$a.err"
			grep -E "NPU rounds|NPU per call|CPU share of decode|wait by shape" "$OUT/p-$m-$a.err"
			after npu $rc "$OUT/p-$m-$a.err" "the stage run $m $a"
		done
	done

	echo "## 5. last, the shares no board has run (fewer channels a core than any run so far)"
	# auto again beside them: its runs join its row in the table
	for m in $models; do [ -z "$STOP" ] && TAG=5- && interleave "$REPS" $m auto both60 both80; done
fi
exit 0
