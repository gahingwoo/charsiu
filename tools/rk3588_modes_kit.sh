#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# RK3588: who should decode? The NPU, the four A76, or both, on W4A8 weights,
# against llama.cpp's Q4_0 on the same boot. One session, under 30 minutes.
#
#   ./run-modes.sh MODELDIR LLAMA_BENCH [REPS] 2>&1 | tee modes.txt
#
# MODELDIR: Qwen3-0.6B-Q8_0.gguf and Qwen3-1.7B-Q8_0.gguf, each with its .aclip
# beside it (release aclip-1), and their Q4_0 files for llama-bench and the two
# gguf arms. A missing model is said and skipped. REPS defaults to 3.
#
# Every arm of a model reads the same weights (W4A8) and must print the same
# text: the arms move work, not bits. Two are other weights and are marked so.
#
#   f0       no CPU share                                    (NPU only)
#   auto     CHARSIU_MODE=auto: the share at 0.15, the old kernel; the control
#   eo       auto + CHARSIU_NPU3588_W4_EO=1                  (the kernel alone)
#   early    auto + CHARSIU_NPU3588_CPU_EARLY=1              (the submits alone)
#   npu      CHARSIU_MODE=npu
#   both     CHARSIU_MODE=both, share 0.15
#   both25 both40 both60 both80   CHARSIU_MODE=both at that share
#   both100  the CPU has every layer row, the NPU the head (and any prompt)
#   cpurows  the head's rows on the CPU too: no NPU in decode at all
#   gguf8    CHARSIU_MODE=cpu on the Q8_0 file               (other weights)
#   q4dec    CHARSIU_NPU3588_DECODE_CPU=1 on the Q4_0 file   (other weights)
#   llama    llama-bench Q4_0, -t 4 on the four A76, tg128
#
# Order: memory (what the CPU and the NPU can read together, never measured),
# then the arms interleaved, then where the time goes, then the logits hash.
# The last lines are medians, spreads and the rule for reading them. A wait
# that times out stops everything: reboot before using the NPU again.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MD=${1:?usage: run-modes.sh MODELDIR LLAMA_BENCH [REPS]}
LB=${2:?usage: run-modes.sh MODELDIR LLAMA_BENCH [REPS]}
REPS=${3:-3}
GATE=${GATE:-72}                 # C: a run waits to be under this
COOL=${COOL:-300}                # s: all the waiting there may be in the session
RUN=$HERE/charsiu_run
OUT=$HERE/out-$(date -u +%m%d-%H%M); mkdir -p "$OUT"
RES=$OUT/results.tsv; : > "$RES"
PROMPT=$(head -c 540 "$HERE/long.txt")

hot() { (cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null; echo 0) | sort -n | tail -1; }
cool() {
	while [ "$COOL" -gt 0 ] && [ "$(hot)" -ge $((GATE * 1000)) ]; do
		sleep 2; COOL=$((COOL - 2))
		[ "$COOL" -gt 0 ] || echo "# the time for cooling is used up; read the temperatures"
	done
}
clocks() {
	echo "$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq 2>/dev/null)/$(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq 2>/dev/null) kHz npu $(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null)"
}
dead() {
	grep -q "failed on core\|attention failed" "$1" || return 0
	echo "STOP: an NPU job failed in $1:"; grep "failed on core\|attention failed" "$1"
	echo "nothing else is run. Reboot the board before using the NPU again."
	exit 3
}

base_env() { # MODEL FILE
	local x="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3"
	x="$x CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024"
	# ASPLIT=0 is what the front door runs on these two files
	x="$x CHARSIU_NPU_W4_ACLIP=$2.aclip CHARSIU_NPU_ASPLIT=0"
	[ "$1" = Qwen3-0.6B ] && x="$x CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn"
	echo "$x"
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

# go MODEL ARM REP TAG FILE ENV...: one timed run and its line
go() {
	local m=$1 a=$2 r=$3 t=$4 f=$5 o h g c T0
	shift 5
	cool
	T0=$(hot)
	o=$OUT/$t
	env "$@" "$RUN" "$f" -n 128 -t 4 --spec 0 --temp 0 --ignore-eos -p "$PROMPT" > "$o.out" 2> "$o.err"
	dead "$o.err"
	h=$(sed '/^\[load /,$d' "$o.out" | sha256sum | cut -c1-12)
	g=$(grep -ho 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' "$o.out" | awk '{print $(NF-1)}')
	c=$(grep -ho 'CPU during decode: [0-9.]*' "$o.err" | awk '{print $NF}')
	printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$m" "$a" "$r" "${g:-0}" "${c:-?}" "$h" >> "$RES"
	echo "$r $m $a: ${g:-FAILED} tok/s, ${c:-?} cores busy, $(grep -ho 'prompt [0-9]* tok in [0-9]* ms' "$o.out"), $(grep -ho 'peak [0-9]* MB' "$o.out"), text $h, $((T0 / 1000))-$(($(hot) / 1000)) C, $(clocks)"
	grep -h "is what runs:" "$o.err" | sed 's/^/#   /'
}
llama() { # MODEL REP FILE
	local v
	cool
	v=$(taskset -c 4-7 "$LB" -m "$3" -t 4 -p 0 -n 128 -r 1 2>/dev/null | awk -F'|' '/tg128/ {split($(NF-1), x, " "); print x[1]}')
	printf '%s\tllama\t%s\t%s\t4\t-\n' "$1" "$2" "${v:-0}" >> "$RES"
	echo "$2 $1 llama: ${v:-FAILED} tok/s (llama-bench Q4_0 tg128, 4 threads on the A76), $(($(hot) / 1000)) C, $(clocks)"
}

# a CI artifact and some copies lose the mode bits
chmod +x "$HERE"/charsiu_* "$HERE"/rk3588_gemm_bench 2>/dev/null
for f in "$RUN" "$HERE/charsiu_ppl" "$HERE/charsiu_membw" "$HERE/rk3588_gemm_bench" "$HERE/long.txt"; do
	[ -e "$f" ] || { echo "missing $f"; exit 2; }
done
[ -x "$LB" ] || { echo "no llama-bench at $LB: there is no reference without it"; exit 2; }
echo "# run-modes $(sha256sum "$RUN" | cut -c1-12) ($("$RUN" --version 2>&1 | head -1)), llama-bench $(sha256sum "$LB" | cut -c1-12), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# rocket srcversion $(cat /sys/module/rocket/srcversion 2>/dev/null || echo unknown): one that keeps the IOMMU attached is worth 14% on the 0.6B NPU arms (r585)"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ "$(cat "$g" 2>/dev/null)" = performance ] || { [ -w "$g" ] && echo performance > "$g"; }
	[ "$(cat "$g" 2>/dev/null)" = performance ] || { echo "$g is not performance and cannot be set: every CPU arm would be throttled (r445)"; [ "${FORCE:-0}" = 1 ] || exit 2; }
done
irq=$(for d in /proc/irq/[0-9]*; do ls "$d" 2>/dev/null | grep -q '\.npu$' && printf '%s ' "$(cat "$d/smp_affinity_list")"; done)
echo "# NPU interrupts on CPUs: ${irq:-not found} (r572: they belong on one A76; roaming costs a sixth of decode)"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-modes || echo none)"
N=/sys/class/devfreq/fdab0000.npu
OLDMIN=$(cat $N/min_freq 2>/dev/null)
trap '[ -n "$OLDMIN" ] && [ -w $N/min_freq ] && echo "$OLDMIN" > $N/min_freq' EXIT
[ -w $N/min_freq ] && cat $N/max_freq > $N/min_freq
echo "# $(clocks), $(($(hot) / 1000)) C"

echo "## 1. memory: the A76 alone, the NPU alone, both at once"
rd() { CHARSIU_THREADS=$1 CHARSIU_SECONDS=$2 taskset -c 4-7 "$HERE/charsiu_membw" 2>&1 | grep -o '[0-9.]* GB/s' | tail -1; }
np() { "$HERE/rk3588_gemm_bench" --k 1024 --n 151936 --m 1 --layout 1x1 --cores 3 --stream 4096 --reps "$1" 2>&1 | grep -o 'med [0-9]* min.*GB/s' | head -1; }
nirq() { awk '$NF ~ /\.npu$/ {for (i = 2; i <= NF; i++) if ($i ~ /^[0-9]+$/) s += $i} END {print s + 0}' /proc/interrupts; }
echo "4 readers alone: $(rd 4 3)"
echo "NPU alone, 156 MB a job: $(np 400)"
for t in 1 2 4; do
	# the NPU's rate with readers over the whole of its run
	rd $t 60 > /dev/null & p=$!
	x=$(np 400); pkill -x charsiu_membw; wait $p 2>/dev/null
	# the readers' rate inside a run of the NPU, once its jobs have begun
	np 2500 > /dev/null & p=$!
	for i in $(seq 150); do a=$(nirq); sleep 0.2; [ $(($(nirq) - a)) -lt 30 ] || break; done
	y=$(rd $t 3)
	kill -0 $p 2>/dev/null && z= || z=" (the NPU had finished: not valid)"
	wait $p
	echo "$t readers and the NPU: NPU $x; readers $y$z"
done

echo "## 2. the arms, interleaved"
models=""
for m in Qwen3-0.6B Qwen3-1.7B; do
	if [ -f "$MD/$m-Q8_0.gguf" ] && [ -f "$MD/$m-Q8_0.gguf.aclip" ]; then models="$models $m"
	else echo "# $m skipped: no $m-Q8_0.gguf with its .aclip in MODELDIR"; fi
done
arms_of() {
	[ "$1" = Qwen3-0.6B ] && echo "f0 auto eo early npu both both25 both40 both60 both80 both100 cpurows" \
		|| echo "f0 auto npu both both40 both60 both100"
}
for m in $models; do
	F=$MD/$m-Q8_0.gguf; Q=$MD/$m-Q4_0.gguf
	for r in $(seq "$REPS"); do
		arms=$(arms_of $m)
		# every other rep backwards, so no arm is always the warm one
		[ $((r % 2)) = 0 ] && arms=$(echo $arms | tr ' ' '\n' | tac | tr '\n' ' ')
		if [ -f "$Q" ]; then llama $m $r "$Q"; else echo "# no $Q: no llama.cpp reference for $m"; fi
		for a in $arms; do
			# shellcheck disable=SC2046
			go $m $a $r "$m-$a-$r" "$F" $(base_env $m "$F") $(arm_env $a)
		done
		go $m gguf8 $r "$m-gguf8-$r" "$F" CHARSIU_MODE=cpu
		[ -f "$Q" ] && go $m q4dec $r "$m-q4dec-$r" "$Q" CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 \
			CHARSIU_NPU3588_CORES=3 CHARSIU_NPU3588_W4=0 CHARSIU_NPU3588_DECODE_CPU=1
	done
done

echo "## 3. where the time goes (stage clocks on, so not for the table)"
for m in $models; do
	F=$MD/$m-Q8_0.gguf
	for a in auto both both100; do
		# shellcheck disable=SC2046
		env $(base_env $m "$F") $(arm_env $a) CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1 "$RUN" "$F" -n 128 -t 4 \
			--spec 0 --temp 0 --ignore-eos -p Hello > "$OUT/p-$m-$a.out" 2> "$OUT/p-$m-$a.err"
		dead "$OUT/p-$m-$a.err"
		echo "### $m $a"
		awk '/^charsiu stages:/ {f=1; n=0} f && n++ < 17' "$OUT/p-$m-$a.err"
		grep -E "NPU rounds|NPU per call|CPU share of decode|wait by shape" "$OUT/p-$m-$a.err"
	done
done

echo "## 4. logits, long.txt -n 300, decode path, r491's arithmetic (KV16=0, ATTN_PV_FMA=0); Qwen3-0.6B must be 9e8fca7176bf8426, 1.7B 9d799f392c0b7a8a"
for m in $models; do
	F=$MD/$m-Q8_0.gguf
	for a in auto both both100; do
		# shellcheck disable=SC2046
		env $(base_env $m "$F") $(arm_env $a) CHARSIU_KV16=0 CHARSIU_ATTN_PV_FMA=0 "$HERE/charsiu_ppl" "$F" "$HERE/long.txt" -n 300 > "$OUT/l-$m-$a.txt" 2>&1
		dead "$OUT/l-$m-$a.txt"
		echo "$m $a $(grep -ho 'fnv64 [0-9a-f]*' "$OUT/l-$m-$a.txt" | tail -1) $(grep -hio 'ppl [0-9.]*' "$OUT/l-$m-$a.txt" | tail -1)"
	done
done

echo "## medians of $REPS (tok/s, lowest, highest, cores busy), against llama.cpp"
sort -t"$(printf '\t')" -k1,1 -k2,2 -k4,4n "$RES" | awk -F'\t' '
function flush() { if (n) { k = m "\t" a; med[k] = v[int((n + 1) / 2)]; lo[k] = v[1]; hi[k] = v[n]; cpu[k] = c; h[k] = tx; ord[++q] = k } n = 0; tx = "" }
$1 != m || $2 != a { flush(); m = $1; a = $2 }
{ v[++n] = $4; c = $5; if (tx == "") tx = $6; else if (tx != $6) tx = "DIFFERS" }
END {
	flush()
	for (i = 1; i <= q; i++) {
		split(ord[i], p, "\t"); L = med[p[1] "\tllama"]; T = h[p[1] "\tauto"]
		w = p[2] == "llama" || p[2] == "gguf8" || p[2] == "q4dec" ? "other weights" : h[ord[i]] == T ? "same text" : "TEXT DIFFERS FROM auto"
		printf "%-11s %-8s %6.2f  (%6.2f %6.2f)  %s cores  %s  %s\n", p[1], p[2], med[ord[i]], lo[ord[i]], hi[ord[i]], cpu[ord[i]], L ? sprintf("%.2fx llama.cpp", med[ord[i]] / L) : "-", w
	}
}'
cat <<'R'
# READING IT. An arm beats another only if its lowest is above the other's highest.
#   auto becomes, per chip and model, the fastest arm with "same text".
#   both100 or cpurows first on the 0.6B: decode there is the CPU's work, and
#     the NPU keeps the prompt, the head and speculation's passes.
#   a both25..both80 first: the share is that number; check 1.7B agrees or make
#     it a rule on the round's bytes.
#   npu is not chosen for speed: compare its "cores busy" with both's.
#   any "TEXT DIFFERS" or a wrong hash in 4: that knob is broken, none of its
#     speeds count.
R
echo "# done $(date -u +%FT%TZ), files in $OUT"
