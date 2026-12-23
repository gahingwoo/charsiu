#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# The RK3566/RK3568 (TaishanPi 1M) round: is the prompt backend right, and how
# fast is each arm. Run it as root or as a user in the `render` group:
#
#   BIN=dir M=Qwen3-0.6B-Q8_0.gguf sh board_r356x.sh [SECTION ...]
#
#   exact   every tensor shape of a layer against the CPU, per arm
#   speed   interleaved arms, REPS (3) rounds, a P-token prompt and -n N
#   tiles   the time of one call per tile shape (the knobs of the pipeline)
#   ppl     PPLN tokens of long.txt and long2.txt in CORPUS, per arm
#           (in chunks of 80 rows: the arm "default" is the CPU there, unless
#           CHARSIU_NPU356X_MIN=8 is in the environment)
#   chat    tests/chat_quality.sh, for the arms in CHAT
#   bench   llama.cpp's llama-bench, when LLAMA_BENCH names one (and LM a Q4_0)
#   new     exact and tiles for WEIGHT_REUSE and tall tasks: register programs
#           no board had run before this kit, so last
# Default: exact speed tiles bench. With all but ppl and chat about 25 min.
#
# BASE=binary adds an arm that runs another charsiu_run (the commit before).
# ARMS="a b c" picks speed and ppl arms by name. PIN=1 holds the NPU at its top
# devfreq rate and puts min_freq back at exit; without it nothing outside this
# process is changed. The script stops at the first new NPU timeout in dmesg
# and above HOT (74000) millidegrees.
BIN=${BIN:-.}; M=${M:?the model}; REPS=${REPS:-3}; N=${N:-32}; HOT=${HOT:-74000}
COOL=${COOL:-61000}; CORPUS=${CORPUS:-corpus}; PROMPT=${PROMPT:-p128.txt}; PPLN=${PPLN:-512}
TMP=${TMPDIR:-$PWD}
DF=$(ls -d /sys/class/devfreq/*.npu 2>/dev/null | head -1)
timeouts() { dmesg 2>/dev/null | grep -c "timed out"; }
temp() { cat /sys/class/thermal/thermal_zone0/temp; }
T0=$(timeouts)
gate() {
	[ "$(timeouts)" -gt "$T0" ] && { echo "STOP: a new NPU timeout in: $1"; dmesg | tail -5; exit 1; }
	[ "$(temp)" -gt "$HOT" ] && { echo "STOP: $(temp) in $1"; exit 1; }
	return 0
}
cool() { w=0; while [ "$(temp)" -gt "$COOL" ] && [ $w -lt 200 ]; do sleep 3; w=$((w + 1)); done; }
if [ -n "$PIN" ] && [ -w "$DF/min_freq" ]; then
	OLD=$(cat "$DF/min_freq"); trap 'echo $OLD > $DF/min_freq' EXIT INT TERM
	cat "$DF/max_freq" > "$DF/min_freq"
fi
P="CHARSIU_NPU=1 CHARSIU_NPU356X_MIN=8 CHARSIU_NPU356X_PIPE=1 CHARSIU_NPU356X_KVUP=1"
arm() {
	case $1 in
	cpu)       echo "CHARSIU_NPU=0";;
	npu)       echo "CHARSIU_NPU=1 CHARSIU_NPU356X_KVUP=0 CHARSIU_NPU356X_PIPE=0 CHARSIU_NPU356X_INT8=0";;
	default)   echo "CHARSIU_NPU=1";;
	base)      echo "CHARSIU_NPU=1";;
	cache)     echo "CHARSIU_NPU=1 CHARSIU_NPU356X_KVUP=0 CHARSIU_NPU356X_PIPE=0 CHARSIU_NPU356X_CACHE=1 CHARSIU_NPU356X_INT8=0";;
	kvup)      echo "CHARSIU_NPU=1 CHARSIU_NPU356X_PIPE=0 CHARSIU_NPU356X_KVUP=1 CHARSIU_NPU356X_INT8=0";;
	pipe)      echo "CHARSIU_NPU=1 CHARSIU_NPU356X_KVUP=0 CHARSIU_NPU356X_PIPE=1 CHARSIU_NPU356X_INT8=0";;
	pk)        echo "$P CHARSIU_NPU356X_INT8=0";;
	pkc)       echo "$P CHARSIU_NPU356X_CACHE=1 CHARSIU_NPU356X_INT8=0";;
	i8)        echo "CHARSIU_NPU=1 CHARSIU_NPU356X_KVUP=0 CHARSIU_NPU356X_PIPE=0 CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_I8_TOP=0";;
	i8c)       echo "CHARSIU_NPU=1 CHARSIU_NPU356X_KVUP=0 CHARSIU_NPU356X_PIPE=0 CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_CACHE=1 CHARSIU_NPU356X_I8_TOP=0";;
	i8p)       echo "CHARSIU_NPU=1 CHARSIU_NPU356X_KVUP=0 CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_PIPE=1 CHARSIU_NPU356X_I8_TOP=0";;
	i8pk)      echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_I8_TOP=0";;
	i8pkc)     echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_CACHE=1 CHARSIU_NPU356X_I8_TOP=0";;
	i8pk96)    echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_MTILE=96 CHARSIU_NPU356X_I8_TOP=0";;
	i8t2)      echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_I8_TOP=2";;
	i8t4)      echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_I8_TOP=4";;
	i8t4l)     echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_I8_TOP=4 CHARSIU_NPU356X_LEAN=1";;
	pkl)       echo "$P CHARSIU_NPU356X_LEAN=1 CHARSIU_NPU356X_INT8=0";;
	i8t4c)     echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_I8_TOP=4 CHARSIU_NPU356X_CACHE=1";;
	i8pkw)     echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_WREUSE=1 CHARSIU_NPU356X_I8_TOP=0";;
	i8pk96w)   echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_MTILE=96 CHARSIU_NPU356X_WREUSE=1 CHARSIU_NPU356X_I8_TOP=0";;
	i8pk96wc)  echo "$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_MTILE=96 CHARSIU_NPU356X_WREUSE=1 CHARSIU_NPU356X_CACHE=1 CHARSIU_NPU356X_I8_TOP=0";;
	pkw)       echo "$P CHARSIU_NPU356X_WREUSE=1 CHARSIU_NPU356X_INT8=0";;
	*)         echo "unknown arm $1" >&2; exit 2;;
	esac
}
# the clocks while a process runs: passive throttling starts at 70 C, and arms
# that did not keep the same CPU clock are not comparable
watch() {
	lo=9999999; hi=0; nl=0; nn=0
	while kill -0 "$1" 2>/dev/null; do
		c=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq); t=$(temp)
		[ "$c" -lt $lo ] && lo=$c; [ "$t" -gt $hi ] && hi=$t
		nn=$((nn + 1)); [ "$(cat "$DF/cur_freq")" -ge 700000000 ] && nl=$((nl + 1))
		[ "$t" -gt "$HOT" ] && { kill "$1"; echo "STOP: $t"; }
		sleep 0.3
	done
	CLK="cpu min $((lo / 1000)) MHz, max $((hi / 1000)) C, npu at 700 in $nl of $nn"
}
run() {   # arm, extra charsiu_run arguments
	cool; a=$1; shift; r=$BIN/charsiu_run; [ "$a" = base ] && r=$BASE
	# shellcheck disable=SC2046
	env $(arm "$a") "$r" "$M" "$@" > $TMP/r356.$$ 2>&1 &
	watch $!
	h=$(grep -av '^\[load\|^\[first\|^charsiu' $TMP/r356.$$ | sed 's/charsiu: .*//;s/\[load .*//' | md5sum | cut -c1-12)
	grep -ao '\[load .*' $TMP/r356.$$ | while read -r l; do echo "$a | $l | text $h | $CLK"; done
	[ -n "$SAY" ] && grep -a 'rk356x\|stage\|ms a row' $TMP/r356.$$
	rm -f $TMP/r356.$$
	gate "$a"
}
chk() {   # arm, npu356x_check arguments
	cool; a=$1; shift
	# shellcheck disable=SC2046
	env $(arm "$a") "$BIN/npu356x_check" "$M" "$@" 2>&1 | grep -a 'blk\|output\|refus\|charsiu: rk356x NPU p'
	gate "$a"
}
# Long steady work overheats the board. $W runs a binary and holds it (SIGSTOP)
# at 71 C until 63 C, which changes its time and not its output.
held() {
	W=$TMP/held.$$; cat > "$W" <<EOW
#!/bin/sh
t=/sys/class/thermal/thermal_zone0/temp
$(readlink -f "$BIN/$1") "\$@" & p=\$!
trap 'kill -CONT \$p; kill \$p' TERM INT
while kill -0 \$p 2>/dev/null; do
	if [ "\$(cat \$t)" -gt 71000 ]; then
		kill -STOP \$p
		while [ "\$(cat \$t)" -gt 63000 ]; do sleep 1; done
		kill -CONT \$p
	fi
	sleep 0.3
done
wait \$p
EOW
	chmod +x "$W"
}
LAYER="blk.0.attn_q.weight blk.0.attn_k.weight blk.0.attn_v.weight blk.0.attn_output.weight blk.0.ffn_gate.weight blk.0.ffn_up.weight blk.0.ffn_down.weight"
echo "$("$BIN/charsiu_run" --version 2>&1 | head -1) | $(uname -r) | gov $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) | npu $(cat "$DF/governor") min $(cat "$DF/min_freq") max $(cat "$DF/max_freq") | temp $(temp) | timeouts $T0"
for sec in ${*:-exact speed tiles bench}; do
echo "== $sec"
case $sec in
exact)
	# shellcheck disable=SC2086
	for a in ${ARMS:-npu pipe i8 i8p}; do echo "-- $a"; chk "$a" $LAYER --m 80 --tol 1e-2; done;;
speed)
	for round in $(seq "$REPS"); do for arm in ${ARMS:-cpu npu pk i8 i8pk i8pkc}; do
		run "$arm" -f "$PROMPT" -n "$N" --spec 0 ${REPEAT:+--repeat $REPEAT}
	done; echo "   round $round, temp $(temp), npu $(cat "$DF/cur_freq")"; done;;
tiles)
	for t in "32 128" "32 64" "32 160" "16 128"; do
		export CHARSIU_NPU356X_MTILE=${t% *} CHARSIU_NPU356X_NTILE=${t#* }
		echo "-- $t"; chk i8pkc blk.0.ffn_gate.weight blk.0.ffn_down.weight --m 144 --tol 1e-2 --reps 30
	done; unset CHARSIU_NPU356X_MTILE CHARSIU_NPU356X_NTILE;;
new)
	for t in "64 128" "96 128" "160 64"; do
		export CHARSIU_NPU356X_MTILE=${t% *} CHARSIU_NPU356X_NTILE=${t#* }
		echo "-- $t"; chk i8pkc $LAYER --m 144 --tol 1e-2 --reps 30
	done; unset CHARSIU_NPU356X_MTILE CHARSIU_NPU356X_NTILE
	export CHARSIU_NPU356X_WREUSE=1
	for t in "32 128" "96 128"; do
		export CHARSIU_NPU356X_MTILE=${t% *} CHARSIU_NPU356X_NTILE=${t#* }
		echo "-- $t, weight reuse"; chk i8pkc $LAYER --m 144 --tol 1e-2 --reps 30
	done; unset CHARSIU_NPU356X_MTILE CHARSIU_NPU356X_NTILE CHARSIU_NPU356X_WREUSE;;
ppl)
	held charsiu_ppl
	for f in long long2; do for a in ${ARMS:-cpu npu pk i8pk}; do
		cool
		# shellcheck disable=SC2046
		echo "$a $f $(env $(arm "$a") "$W" "$M" "$CORPUS/$f.txt" --batch -n "$PPLN" 2>&1 | grep -aE '^ppl|fnv|rk356x NPU p' | tr '\n' ' ')"
		gate "$a"
	done; done; rm -f "$W";;
chat)
	held charsiu_run
	for a in ${CHAT:-i8pk}; do
		# shellcheck disable=SC2046
		(cd "${CQ:-cq}" && CHARSIU_RUN=$W sh chat_quality.sh "$M" $(arm "$a") 2>&1)
		gate "$a"
	done; rm -f "$W";;
bench)
	if [ -x "$LLAMA_BENCH" ]; then
		cool; for q in "$M" $LM; do "$LLAMA_BENCH" -m "$q" -t 4 -p 141 -n "$N" -r "$REPS" 2>/dev/null | grep -E 'pp|tg'; done
	else echo "no LLAMA_BENCH: llama.cpp NOT measured, so no claim against it"; fi;;
esac
done
echo "== done, temp $(temp), new timeouts $(( $(timeouts) - T0 ))"
