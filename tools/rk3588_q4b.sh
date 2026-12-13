#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Qwen3-4B on the RK3588 (TaishanPi 4M): W4A8 (CHARSIU_NPU3588_W4) and,
# when it fits, w8a8, in one boot, arms interleaved, for a same-model table
# against open_rknpu2_lm_infer's published Qwen3-4B numbers (decode128 at
# 512 and 3800 tokens of history, pp512, WikiText-2 32 x 512 windows).
#
#   ./run-q4b.sh MODELDIR [REPS] 2>&1 | tee q4b.txt
#
# MODELDIR holds Qwen3-4B-Q8_0.gguf (unsloth/Qwen3-4B-GGUF, sha256
# eed555233267a33c...; the .aclip table in this kit is sealed to that file).
# REPS defaults to 3. W8=0 skips the w8a8 arm, W8=1 runs it even when
# MemAvailable says it will not fit (default: auto, see below). PPL=0 skips
# the hashes, WIKI=0 skips the 32-window WikiText-2 pass (16384 batched
# positions an arm), CHAT=0 skips chat quality (30 replies of 128 tokens).
#
# Arms, every knob named (both: CHARSIU_NO_WCACHE=1, -t 4, --spec 0,
# --ignore-eos, -n 128, -c 4096, no taskset):
#   w8  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_CORES=3
#   w4  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3
#       CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024
#       CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_ACLIP=<kit>/Qwen3-4B-Q8_0.gguf.aclip
#       plus W4_EXTRA below (the INT8_LAYERS mix chosen on the desk)
#
# Prompts are raw text from WikiText-2 *train* (not the test set the ppl
# reads), cut to 512 and 3800 tokens with the model's own tokenizer:
#   p512   prompt ms = the 512-token prompt; gen = decode128 at 512
#   p3800  gen = decode128 at 3800 (prompt ms printed, a second prompt point)
# One line an arm, prompt and rep:
#   REP ARM PROMPT TEXT-HASH prompt N tok in T ms ... gen 128 tok in T ms, R tok/s peak M MB
#
# A wait that times out turns the NPU off for the rest of that process and
# says so on stderr ("failed on core"); this script then STOPS, and nothing
# else should touch the NPU until the user decides about a reboot.
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
MD=${1:?usage: run-q4b.sh MODELDIR [REPS]}
REPS=${2:-3}
W8=${W8:-auto}
PPL=${PPL:-1}
WIKI=${WIKI:-1}
CHAT=${CHAT:-1}
RUN=$KIT/charsiu_run
PPLB=$KIT/charsiu_ppl
M=Qwen3-4B-Q8_0
MF=$MD/$M.gguf

# the board arm; see docs/rk3588-notes.md#qwen3-4b-against-open_rknpu2_lm_infer
W4_EXTRA="CHARSIU_NPU_W4_GROUP_TAIL=1 CHARSIU_NPU_INT8_LAYERS=1:ffn_down"
# w8a8 needs about this much MemAvailable (MB) at the start, by the desk
# estimate; r499 showed it misses the host copy of the staged weights (see
# docs/rk3588-notes.md#qwen3-4b-against-open_rknpu2_lm_infer)
W8_NEED=6000

# desk references, logits fnv64: charsiu_ppl with CHARSIU_NPU=0 and the
# arm's quantiser knobs. long = long.txt -n 300 (token loop and --batch give
# the same bits on the desk); wiki = wiki.test.raw -c 512 --prefix 257
# --windows 32 --batch (the open_rknpu2_lm_infer protocol; all rows batched,
# which on the desk gives the same bits as the token loop)
DESK_W8_LONG=a70da87c89aa8975
DESK_W4_LONG=14f0c5accdcd58f0
DESK_W8_WIKI=e45c6b114bab7ad3
DESK_W4_WIKI=c3b48a4b23a1da7d

[ -f "$MF" ] || { echo "no $MF"; exit 2; }
[ -f "$KIT/$M.gguf.aclip" ] || { echo "no $KIT/$M.gguf.aclip"; exit 2; }

COMMON="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3"
arm_env() { # ARM
	case $1 in
	w8) echo "$COMMON CHARSIU_NPU_W4V=0" ;;
	w4) echo "$COMMON CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024" \
		"CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_ACLIP=$KIT/$M.gguf.aclip $W4_EXTRA" ;;
	esac
}

dead() { # FILE: did the NPU turn itself off in this run?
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
	echo "# temps C:$t  memavail $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MB"
}

echo "# run-q4b $(sha256sum "$RUN" | cut -c1-12) charsiu_run, $(sha256sum "$PPLB" | cut -c1-12) charsiu_ppl, $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# model $(ls -l "$MF" | awk '{print $5}') bytes; W4_EXTRA=[$W4_EXTRA]"
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ "$(cat "$g")" = performance ] && continue
	if [ -w "$g" ]; then echo performance > "$g"; else echo "# WARN: $g is $(cat "$g") and not writable; the CPU share runs under it"; fi
done
echo "# npu devfreq: $(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null) cur, $(cat /sys/class/devfreq/fdab0000.npu/min_freq 2>/dev/null) min"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-q4b || echo none)"
echo "# mem: $(free -m | awk '/Mem:/ {print $2" total, "$7" available"}') MB, swap $(free -m | awk '/Swap:/ {print $2}') MB"
temps

avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
ARMS=w4
case $W8 in
1) ARMS="w8 w4" ;;
auto) if [ "$avail" -ge "$W8_NEED" ]; then ARMS="w8 w4"; else
	echo "# w8a8 SKIPPED: MemAvailable $avail MB < $W8_NEED MB the desk estimate needs (W8=1 forces it)"; fi ;;
esac
echo "# arms: $ARMS"

# first contact: one short W4 run before the reps
env $(arm_env w4) "$RUN" "$MF" -n 8 -t 4 --spec 0 -p "Hello" > smoke.out 2> smoke.err
dead smoke.err
echo "# smoke w4: $(grep -o 'int4 arm (CHARSIU_NPU3588_W4): [^,]*, [^,]*' smoke.err) | $(grep -o 'staging [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' smoke.out | tr '\n' ' ')"
grep -i "uncertified\|stays on the CPU\|refus" smoke.err | head -5 | sed 's/^/# smoke: /'

for rep in $(seq "$REPS"); do
	for a in $ARMS; do
		for p in p512 p3800; do
			# shellcheck disable=SC2046
			env $(arm_env $a) "$RUN" "$MF" -n 128 -c 4096 -t 4 --spec 0 --ignore-eos \
				-f "$KIT/$p.txt" > o-$a-$p-$rep.txt 2> e-$a-$p-$rep.txt
			dead e-$a-$p-$rep.txt
			h=$(sed '/^\[load /,$d' o-$a-$p-$rep.txt | sha256sum | cut -c1-16)
			l=$(grep -o 'staging [0-9]* ms\|prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' o-$a-$p-$rep.txt | tr '\n' ' ')
			echo "$rep $a $p $h $l"
		done
	done
	temps
done

if [ "$PPL" = 1 ]; then
	echo "## ppl, logits fnv64 against the desk"
	for a in $ARMS; do
		case $a in w8) wl=$DESK_W8_LONG; ww=$DESK_W8_WIKI ;; w4) wl=$DESK_W4_LONG; ww=$DESK_W4_WIKI ;; esac
		for mode in token batch wiki; do
			case $mode in
			token) args="$KIT/long.txt -n 300"; want=$wl ;;
			batch) args="$KIT/long.txt -n 300 --batch"; want=$wl ;;
			wiki) [ "$WIKI" = 1 ] || continue
				args="$KIT/wiki.test.raw -c 512 --prefix 257 --windows 32 --batch"; want=$ww ;;
			esac
			# shellcheck disable=SC2046,SC2086
			env $(arm_env $a) "$PPLB" "$MF" $args > p-$a-$mode.txt 2>&1
			dead p-$a-$mode.txt
			got=$(grep -o 'fnv64 [0-9a-f]*' p-$a-$mode.txt | head -1 | cut -d' ' -f2)
			p=$(grep '^ppl' p-$a-$mode.txt | cut -d' ' -f2)
			echo "ppl $a $mode $p fnv64 ${got:-NONE} desk $want $([ "$got" = "$want" ] && echo MATCH || echo DIFFERS)"
		done
		temps
	done
fi

if [ "$CHAT" = 1 ]; then
	echo "## chat quality, w4 arm"
	# shellcheck disable=SC2046
	CHARSIU_RUN=$RUN CQ_OUT=cq.d sh "$KIT/chat_quality.sh" "$MF" $(arm_env w4) > cq.txt 2>&1
	rc=$?
	for f in cq.d/*.err; do [ -f "$f" ] && dead "$f"; done
	echo "chat w4 rc=$rc $(grep 'passed,' cq.txt)"
	temps
fi
echo Q4BDONE
