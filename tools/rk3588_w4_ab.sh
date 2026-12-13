#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# RK3588 W4A8 decode (CHARSIU_NPU3588_W4) against w8a8 on the board, in one
# boot, arms interleaved: every rep runs every arm of a model once, in order.
#
#   ./run-w4-ab.sh MODELDIR [REPS] 2>&1 | tee w4ab.txt
#
# MODELDIR holds Qwen3-0.6B-Q8_0.gguf and Qwen3-1.7B-Q8_0.gguf (ggml-org and
# unsloth, the files the desk numbers were measured on; the .aclip tables in
# this kit are for those two files). REPS defaults to 3. CHAT=0 skips the
# chat-quality runs (about 15 minutes); PPL=0 skips the hashes.
#
# Arms, every knob named (both: CHARSIU_NO_WCACHE=1, -t 4, --spec 0, no
# taskset, prompt = the first 540 bytes of long.txt, -n 128):
#   w8  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0 CHARSIU_NPU3588_CORES=3
#   w4  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3
#       CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024
#       CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_ACLIP=<kit>/<model>.gguf.aclip
#       and on 0.6B only CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn
#
# One line an arm a rep:
#   REP MODEL ARM TEXT-HASH prompt N tok in T ms gen N tok in T ms, R tok/s peak M MB
# Then, once an arm, charsiu_ppl on long.txt -n 300 (token by token, the
# decode path) and -n 300 --batch (the prompt path): the logits fnv64 must be
# the desk's (DESK_* below: charsiu_ppl with CHARSIU_NPU=0 and the same
# quantiser knobs, which charsiu_ppl_r88sim equals bit for bit).
# Then tests/chat_quality.sh on the w4 arm of both models.
#
# A wait that times out turns the NPU off for the rest of that process and
# says so on stderr ("failed on core"); this script then STOPS, and nothing
# else should touch the NPU until the user decides about a reboot.
set -u
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
KIT=$(cd "$(dirname "$0")" && pwd)
MD=${1:?usage: run-w4-ab.sh MODELDIR [REPS]}
REPS=${2:-3}
CHAT=${CHAT:-1}
PPL=${PPL:-1}
RUN=$KIT/charsiu_run
PPLB=$KIT/charsiu_ppl
PROMPT=$(head -c 540 "$KIT/long.txt")

# desk references, long.txt -n 300, logits fnv64: charsiu_ppl with CHARSIU_NPU=0 and the
# arm's quantiser knobs (w4 also equal to charsiu_ppl_r88sim, token and --batch, 3 cores)
DESK_06_W8=d57b915dce940114
DESK_06_W4=9e8fca7176bf8426
DESK_17_W8=f9e192164e358deb
DESK_17_W4=9d799f392c0b7a8a

for m in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
	[ -f "$MD/$m.gguf" ] || { echo "no $MD/$m.gguf"; exit 2; }
	[ -f "$KIT/$m.gguf.aclip" ] || { echo "no $KIT/$m.gguf.aclip"; exit 2; }
done

COMMON="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3"
arm_env() { # MODEL ARM
	case $2 in
	w8) echo "$COMMON CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0" ;;
	w4)
		x="$COMMON CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024"
		x="$x CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_ACLIP=$KIT/$1.gguf.aclip"
		[ "$1" = Qwen3-0.6B-Q8_0 ] && x="$x CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn"
		echo "$x" ;;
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
	echo "# temps C:$t"
}

echo "# run-w4-ab $(sha256sum "$RUN" | cut -c1-12) charsiu_run, $(sha256sum "$PPLB" | cut -c1-12) charsiu_ppl, $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ "$(cat "$g")" = performance ] && continue
	if [ -w "$g" ]; then echo performance > "$g"; else echo "# WARN: $g is $(cat "$g") and not writable; the CPU share runs under it"; fi
done
echo "# npu devfreq: $(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null) cur, $(cat /sys/class/devfreq/fdab0000.npu/min_freq 2>/dev/null) min"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-w4-ab || echo none)"
temps

# first contact of the whole runtime: one short W4 run per model before the reps
for m in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
	# shellcheck disable=SC2046
	env $(arm_env $m w4) "$RUN" "$MD/$m.gguf" -n 8 -t 4 --spec 0 -p "Hello" > smoke-$m.out 2> smoke-$m.err
	dead smoke-$m.err
	echo "# smoke $m w4: $(grep -o 'int4 arm (CHARSIU_NPU3588_W4): [^,]*, [^,]*' smoke-$m.err) | $(grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' smoke-$m.out)"
done

for m in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
	echo "## $m"
	for rep in $(seq "$REPS"); do
		for a in w8 w4; do
			# shellcheck disable=SC2046
			env $(arm_env $m $a) "$RUN" "$MD/$m.gguf" -n 128 -t 4 --spec 0 -p "$PROMPT" \
				> o-$m-$a-$rep.txt 2> e-$m-$a-$rep.txt
			dead e-$m-$a-$rep.txt
			h=$(sed '/^\[load /,$d' o-$m-$a-$rep.txt | sha256sum | cut -c1-16)
			l=$(grep -o 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' o-$m-$a-$rep.txt | tr '\n' ' ')
			echo "$rep $m $a $h $l"
		done
		temps
	done
done

if [ "$PPL" = 1 ]; then
	echo "## ppl, long.txt -n 300, logits fnv64 against the desk"
	for m in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
		for a in w8 w4; do
			case $m-$a in
			Qwen3-0.6B-Q8_0-w8) want=$DESK_06_W8 ;; Qwen3-0.6B-Q8_0-w4) want=$DESK_06_W4 ;;
			Qwen3-1.7B-Q8_0-w8) want=$DESK_17_W8 ;; Qwen3-1.7B-Q8_0-w4) want=$DESK_17_W4 ;;
			esac
			for mode in token batch; do
				b=; [ $mode = batch ] && b=--batch
				# shellcheck disable=SC2046
				env $(arm_env $m $a) "$PPLB" "$MD/$m.gguf" "$KIT/long.txt" -n 300 $b \
					> p-$m-$a-$mode.txt 2>&1
				dead p-$m-$a-$mode.txt
				got=$(grep -o 'fnv64 [0-9a-f]*' p-$m-$a-$mode.txt | head -1 | cut -d' ' -f2)
				p=$(grep '^ppl' p-$m-$a-$mode.txt | cut -d' ' -f2)
				echo "ppl $m $a $mode $p fnv64 ${got:-NONE} desk $want $([ "$got" = "$want" ] && echo MATCH || echo DIFFERS)"
			done
		done
	done
fi

if [ "$CHAT" = 1 ]; then
	echo "## chat quality, w4 arm"
	for m in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
		# shellcheck disable=SC2046
		CHARSIU_RUN=$RUN CQ_OUT=cq-$m.d sh "$KIT/chat_quality.sh" "$MD/$m.gguf" \
			$(arm_env $m w4) > cq-$m.txt 2>&1
		rc=$?
		for f in cq-$m.d/*.err; do dead "$f"; done
		echo "chat $m w4 rc=$rc $(grep 'passed,' cq-$m.txt)"
		temps
	done
fi
echo W4ABDONE
