#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# The two RK3588 cliffs of the r524 zoo sweep, A/B in one boot:
#
#   1. a 4-bit gguf (q4_0) ran int8 on the NPU, twice the bytes the CPU reads
#      from the q4_0 itself: gemma-3-1b Q4_0 decoded at 1.00x its CPU rate,
#      SmolLM2-1.7B Q4_0 at 1.10x. B runs such a file int4 (W4A8) on the
#      model's own step table (made once on the first load, cached).
#   2. charsiu_run with no -c priced Phi-3.5-mini's KV at 4096 tokens, the
#      memory plan had no NPU plan left, and the whole model ran on the CPU
#      (r513: a 558-token prompt 90 s). B lowers an unchosen context to one
#      at which every weight stays on the NPU; B runs Phi int4 (1), which
#      fits at 4096 by itself, so arm B8 (B with CHARSIU_NPU3588_W4=0) is
#      the context change alone.
#
#   sh rk3588_cliffs_ab.sh A_BINARY B_BINARY [MODEL_DIR]
#
# A is dev, B the branch; both charsiu_run, static. B's charsiu_calibrate
# must sit beside B (the step table is made by it). For every model: one
# load of B first (the calibration, timed, and the plan lines it printed),
# then REPEATS (2) interleaved A/B runs of a ~530-token prompt with no -c and
# -n 64, greedy, no speculation (prompt ms, decode tok/s, an md5 of the
# generated text), one CPU-only run, and chat_quality's five greedy prompts
# with each binary. Controls: Qwen3-0.6B Q8_0 and Llama-3.2-1B Q8_0, which
# nothing here should touch (same text hash, same rates).
#
# Nothing but this script on the NPU while it runs.
set -u
A=${1:-}
B=${2:-}
DIR=${3:-/home/gahingwoo/zoo}
[ -x "$A" ] && [ -x "$B" ] || { echo "usage: rk3588_cliffs_ab.sh A_BINARY B_BINARY [MODEL_DIR]" >&2; exit 2; }
KIT=$(cd "$(dirname "$0")" && pwd)
for f in chat_quality.sh chat_quality.py chat_quality.txt long.txt; do
	[ -r "$KIT/$f" ] || { echo "needs $f beside this script" >&2; exit 2; }
done
N=${REPEATS:-2}
OUT=${OUT:-$HOME/cliffs-ab.$(date -u +%Y%m%d-%H%M%S)}
mkdir -p "$OUT" || exit 2
P=$OUT/prompt.txt
head -c 2400 "$KIT/long.txt" > "$P"
# the runner's own environment (charsiu-runner, config.ini defaults)
ENVB="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 CHARSIU_CPUS=4-7 CHARSIU_DIAG=1"
CQ_ONLY=${CQ_ONLY:-"hi cap_france add water colors"}
MODELS=${MODELS:-"gemma-3-1b-it-Q4_0.gguf SmolLM2-1.7B-Instruct-Q4_0.gguf Phi-3.5-mini-instruct-Q4_0.gguf Qwen3-0.6B-Q8_0.gguf Llama-3.2-1B-Instruct-Q8_0.gguf"}

OLD=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "")
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
	[ -w "$g" ] && echo performance > "$g" 2>/dev/null
done
trap '[ -n "$OLD" ] && for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -w "$g" ] && echo "$OLD" > "$g" 2>/dev/null; done' EXIT

field() { grep -o "$2" "$1" | head -1 | sed "s#$2#\\1#"; }
others=$(for p in /proc/[0-9]*; do
	[ "$p" = "/proc/$$" ] && continue
	ls -l "$p/fd" 2>/dev/null | grep -q 'dri/renderD\|accel' && cat "$p/comm" 2>/dev/null
done | sort -u | tr '\n' ' ')
echo "# cliffs A/B $(date -u +%FT%TZ) $(uname -n) $(uname -r)"
echo "# A $A $("$A" --version 2>/dev/null | head -1)"
echo "# B $B $("$B" --version 2>/dev/null | head -1)"
echo "# governor $(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor 2>/dev/null); other NPU users: ${others:-none}; MemAvailable $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MB"
echo "# models $DIR, $N reps, prompt $(wc -c < "$P") bytes, -n 64, no -c, --spec 0 --temp 0; logs $OUT"

one() {   # one ARM BIN MODEL NAME REP [VAR=VALUE ...]
	arm=$1 bin=$2 mod=$3 nm=$4 rep=$5
	shift 5
	o=$OUT/$nm-$arm-$rep
	# shellcheck disable=SC2086
	env $ENVB "$@" "$bin" "$mod" -f "$P" -n 64 --spec 0 --temp 0 -t 4 > "$o.out" 2> "$o.err"
	rc=$?
	h=$(grep -v '^\[load\|^\[first' "$o.out" | md5sum | cut -c1-10)
	pr=$(field "$o.out" 'prompt [0-9]* tok in \([0-9]*\) ms')
	pt=$(field "$o.out" 'prompt \([0-9]*\) tok in')
	ge=$(field "$o.out" 'gen [0-9]* tok in [0-9]* ms, \([0-9.]*\) tok/s')
	wt=$(grep -o 'rk3588 int[48] weights ([wW][48][aA]8)' "$o.err" | head -1 | sed 's/rk3588 //')
	ctx=$(grep -o 'context [0-9]* instead of [0-9]*' "$o.err" | head -1)
	plan=$(grep -o 'memory plan [a-z]*\|runs on the CPU' "$o.err" | head -1)
	printf '  %s rep %s rc %s  prompt %s tok %6s ms  decode %6s tok/s  text %s  %s %s %s\n' \
		"$arm" "$rep" "$rc" "${pt:--}" "${pr:--}" "${ge:--}" "$h" "${wt:-?}" "${plan:-}" "${ctx:-}"
	echo "$nm $arm $rep ${pr:--} ${ge:--} $h" >> "$OUT/rows.txt"
}

for mf in $MODELS; do
	M=$DIR/$mf
	[ -r "$M" ] || { echo "## $mf: not in $DIR, skipped"; continue; }
	name=${mf%.gguf}
	echo "## $mf ($(( $(stat -c %s "$M") / 1048576 )) MB)"
	t0=$(date +%s)
	# shellcheck disable=SC2086
	env $ENVB "$B" "$M" -p "Hi" -n 1 --temp 0 -t 4 > "$OUT/$name-first.out" 2> "$OUT/$name-first.err"
	frc=$?
	t1=$(date +%s)
	echo "#   B first load $((t1 - t0)) s (rc $frc), it said:"
	grep 'int[48] weights\|calibrat\|memory:\|memory plan\|context [0-9]* instead\|step table\|too big' \
		"$OUT/$name-first.err" | grep -v 'reading calibration text' | head -8 | sed 's/^/#     /'
	i=1
	while [ $i -le "$N" ]; do
		one A "$A" "$M" "$name" $i
		one B "$B" "$M" "$name" $i
		# Phi-3.5 in int8 as well: the context alone (cliff 2 without
		# the int4 that also fixes it)
		case $mf in Phi-3*) one B8 "$B" "$M" "$name" $i CHARSIU_NPU3588_W4=0 ;; esac
		i=$((i + 1))
	done
	env CHARSIU_NPU=0 CHARSIU_CPUS=4-7 "$B" "$M" -f "$P" -n 64 --spec 0 --temp 0 -t 4 \
		> "$OUT/$name-cpu.out" 2> "$OUT/$name-cpu.err"
	echo "#   cpu: prompt $(field "$OUT/$name-cpu.out" 'prompt [0-9]* tok in \([0-9]*\) ms') ms, decode $(field "$OUT/$name-cpu.out" 'gen [0-9]* tok in [0-9]* ms, \([0-9.]*\) tok/s') tok/s, text $(grep -v '^\[load\|^\[first' "$OUT/$name-cpu.out" | md5sum | cut -c1-10)"
	for arm in A B; do
		bin=$A; [ $arm = B ] && bin=$B
		# shellcheck disable=SC2086
		CHARSIU_RUN=$bin CQ_ONLY=$CQ_ONLY CQ_PASSES=greedy CQ_MISS_MAX=1 \
			CQ_OUT=$OUT/cq-$name-$arm.d sh "$KIT/chat_quality.sh" "$M" $ENVB \
			> "$OUT/cq-$name-$arm.txt" 2>&1
		crc=$?
		chat=$(sed -n 's/^chat_quality: \([0-9]*\/[0-9]*\) passed, \([0-9]*\) broken.*/\1, \2 broken/p' "$OUT/cq-$name-$arm.txt")
		[ $crc -eq 0 ] && chat="${chat:-?} PASS" || chat="${chat:-?} FAIL"
		echo "#   chat_quality $arm: $chat"
		grep '^FAIL\|^MISS' "$OUT/cq-$name-$arm.txt" | head -5 | sed 's/^/#     /'
	done
done

echo
echo "## summary (median of the reps; x = how many times faster B is than A)"
awk '{k=$1" "$2; pr[k]=pr[k]" "$4; ge[k]=ge[k]" "$5; h[k]=h[k]" "$6; m[$1]=1}
function med(s,  a,n,i,j,t){n=split(s,a," ");for(i=1;i<=n;i++)for(j=i+1;j<=n;j++)if(a[j]+0<a[i]+0){t=a[i];a[i]=a[j];a[j]=t}return n?a[int((n+1)/2)]:"-"}
function uniq(s,  a,n,i,o,seen){n=split(s,a," ");o="";for(i=1;i<=n;i++)if(!(a[i] in seen)){seen[a[i]]=1;o=o (o?",":"") a[i]}return o}
END{printf "%-34s %4s %9s %9s %7s %8s %8s %7s  %s\n","model","arm","promptA","prompt","x","decA","dec","x","text A / arm";
for(k in pr){split(k,q," ");n=q[1];a=q[2];if(a=="A")continue;pa=med(pr[n" A"]);pb=med(pr[k]);da=med(ge[n" A"]);db=med(ge[k]);
printf "%-34s %4s %9s %9s %7.2f %8s %8s %7.2f  %s / %s\n",n,a,pa,pb,(pb>0?pa/pb:0),da,db,(da>0?db/da:0),uniq(h[n" A"]),uniq(h[k])}}' "$OUT/rows.txt"
echo CLIFFSDONE
