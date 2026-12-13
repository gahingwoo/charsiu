#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The gate for making all-NPU decode attention a default (r530: kv8kbdcc,
# every kv head on the NPU over 1024-position key blocks, the mirror appended
# by cache line: 7.53/7.70 tok/s at 3800 against the CPU's 7.17). One boot,
# nothing else on the NPU. Not exact; the arm is
#   npu = CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=8
#         CHARSIU_NPU3588_LATTN_KB=1024 CHARSIU_NPU3588_DATTN_DCC=1
# and the control base is the CPU quad kernel with 512-position blocks.
#
#   ./run-dattn-gate.sh Q4BKIT MODELDIR [REPS] 2>&1 | tee gate.txt
#
# Q4BKIT is the r503 kit (p512.txt, p3800.txt, wiki.test.raw, the 4B .aclip);
# MODELDIR holds Qwen3-0.6B-Q8_0.gguf, Qwen3-1.7B-Q8_0.gguf and
# Qwen3-4B-Q8_0.gguf; this directory holds charsiu_run, charsiu_ppl, the
# chat-quality files and the 0.6B/1.7B .aclip tables. Every arm runs the
# board's W4A8 config by name, CHARSIU_NPU_ASPLIT=0.
#
#   A  decode tok/s at ~1000, ~2000 and 3800 tokens of history, REPS
#      interleaved, base | npu, Qwen3-4B (the crossover: below it the NPU
#      arm should stay off, as LATTN_MIN does for the prompt); and the p3800
#      prompt ms of both arms (the prompt's NPU attention at 1024 blocks)
#   B  ppl where the NPU arm runs, every model, base | npu: WikiText-2's
#      first 2048 tokens with a 1100-token prompt then the token loop (948
#      targets at 1100..2047), and p3800.txt with a 2900-token prompt then
#      the token loop to 3800 (900 targets) -- logits fnv64 and ppl
#   C  chat_quality (30 replies) every model on the npu arm with
#      CHARSIU_NPU3588_DATTN_MIN=16, so the NPU attention answers from the
#      sixteenth position on (the replies are shorter than 1024)
#
# PARTS="B" MODELS="Qwen3-4B-Q8_0" runs a subset (r532 stopped at 4B's p3800
# ppl: the kernel OOM-killed charsiu_ppl at 13.3 GB of address space). The
# 4B ppl rows now run with CHARSIU_MEM_AVAIL_MB=4500 CHARSIU_MEM_VERBOSE=1:
# the memory budget then plans as if 4.5 GB were free and drops the host
# copies of the staged weights (exact: the CPU share, which reads them, is
# off, and its bits are the NPU's), and prints its plan.
#
# A wait that times out turns the NPU off ("failed on core", "timed out",
# "attention failed"); this script then STOPS. Reboot is the user's call.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
QK=${1:?usage: run-dattn-gate.sh Q4BKIT MODELDIR [REPS]}
MD=${2:?usage: run-dattn-gate.sh Q4BKIT MODELDIR [REPS]}
REPS=${3:-2}
RUN=$HERE/charsiu_run
PPLB=$HERE/charsiu_ppl
MODELS=${MODELS:-"Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0 Qwen3-4B-Q8_0"}
PARTS=${PARTS:-"A B C"}
has() { case " $PARTS " in *" $1 "*) return 0 ;; esac; return 1; }
TIMEV=""
[ -x /usr/bin/time ] && TIMEV="/usr/bin/time -v"   # for the max RSS, when installed
for f in "$RUN" "$PPLB" "$HERE/chat_quality.sh" "$QK/p3800.txt" "$QK/wiki.test.raw" \
	"$QK/Qwen3-4B-Q8_0.gguf.aclip" "$HERE/Qwen3-0.6B-Q8_0.gguf.aclip" \
	"$HERE/Qwen3-1.7B-Q8_0.gguf.aclip"; do
	[ -f "$f" ] || { echo "missing $f"; exit 2; }
done
for m in $MODELS; do
	[ -f "$MD/$m.gguf" ] || { echo "missing $MD/$m.gguf"; exit 2; }
done

NPUARM="CHARSIU_NPU3588_DATTN=1 CHARSIU_NPU3588_DATTN_KV=8 CHARSIU_NPU3588_LATTN_KB=1024 CHARSIU_NPU3588_DATTN_DCC=1"
model_env() { # MODEL: the board's W4A8 config for it, by name
	x="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3"
	x="$x CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024"
	x="$x CHARSIU_NPU_ASPLIT=0 CHARSIU_NPU3588_DATTN=0 CHARSIU_NPU3588_LATTN_KB=512 CHARSIU_NPU3588_DATTN_DCC=0"   # base: the CPU kernel, 512 blocks, by name
	case $1 in
	Qwen3-0.6B-Q8_0) x="$x CHARSIU_NPU_W4_ACLIP=$HERE/$1.gguf.aclip CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn" ;;
	Qwen3-1.7B-Q8_0) x="$x CHARSIU_NPU_W4_ACLIP=$HERE/$1.gguf.aclip CHARSIU_NPU_INT8_LAYERS=" ;;
	Qwen3-4B-Q8_0)   x="$x CHARSIU_NPU_W4_ACLIP=$QK/$1.gguf.aclip CHARSIU_NPU_W4_GROUP_TAIL=1 CHARSIU_NPU_INT8_LAYERS=1:ffn_down" ;;
	esac
	echo "$x"
}
arm_env() { # MODEL ARM
	case $2 in
	base) model_env "$1" ;;
	npu)  echo "$(model_env "$1") $NPUARM" ;;
	esac
}

dead() { # FILE
	if grep -q "failed on core\|timed out\|attention failed\|exited on signal" "$1"; then
		echo "STOP: $1:"
		grep "failed on core\|timed out\|attention failed\|exited on signal" "$1" | head -3
		echo "nothing else is run. Reboot is the user's call."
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

# the ~1000- and ~2000-token prompts: p3800.txt cut at a space, by bytes
cut_prompt() { # FRACTION_PERCENT OUT
	n=$(( $(wc -c < "$QK/p3800.txt") * $1 / 100 ))
	head -c "$n" "$QK/p3800.txt" | sed '$ s/ [^ ]*$//' > "$2"
}
cut_prompt 27 p1000.txt
cut_prompt 54 p2000.txt
cp "$QK/p3800.txt" p3800.txt

echo "# run-dattn-gate $(sha256sum "$RUN" | cut -c1-12) charsiu_run ($("$RUN" --version 2>&1 | head -1)), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-dattn || echo none)"
temps

if has A; then
echo "## A: decode against context, Qwen3-4B, $REPS reps interleaved (-n 128)"
M4=Qwen3-4B-Q8_0
for rep in $(seq "$REPS"); do
	for p in p1000 p2000 p3800; do
		for a in base npu; do
			tag=A$rep-$a-$p
			# shellcheck disable=SC2046
			env $(arm_env $M4 $a) "$RUN" "$MD/$M4.gguf" -n 128 -c 4096 -t 4 --spec 0 \
				--ignore-eos -f "$p.txt" > "o-$tag.txt" 2> "e-$tag.txt"
			rc=$?
			[ $rc -ge 128 ] && echo "exited on signal $((rc - 128))" >> "e-$tag.txt"
			dead "e-$tag.txt"
			h=$(sed '/^\[load /,$d' "o-$tag.txt" | sha256sum | cut -c1-16)
			l=$(grep -o 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' "o-$tag.txt" | tr '\n' ' ')
			echo "$tag $h $l"
			grep -o "decode attention (CHARSIU_NPU3588_DATTN): [0-9]* layer calls.*begin to end" "e-$tag.txt" | sed 's/^/#   /'
		done
	done
	temps
done
fi

if has B; then
echo "## B: ppl where the NPU arm runs (token loop past a prompt)"
for m in $MODELS; do
	for a in base npu; do
		for t in wiki p3800; do
			case $t in
			wiki)  args="$QK/wiki.test.raw -c 2048 -n 2048 --prefix 1100" ;;
			p3800) args="$QK/p3800.txt -c 4096 -n 3800 --prefix 2900" ;;
			esac
			mem=""
			[ "$m" = Qwen3-4B-Q8_0 ] && mem="CHARSIU_MEM_AVAIL_MB=4500 CHARSIU_MEM_VERBOSE=1"
			# shellcheck disable=SC2046,SC2086
			env $(arm_env $m $a) $mem $TIMEV "$PPLB" "$MD/$m.gguf" $args \
				> "b-$m-$a-$t.txt" 2>&1
			rc=$?
			[ $rc -ge 128 ] && echo "exited on signal $((rc - 128))" >> "b-$m-$a-$t.txt"
			dead "b-$m-$a-$t.txt"
			echo "B $m $a $t $(grep -o 'fnv64 [0-9a-f]*\|ppl [0-9.]*  over [0-9]* scored' "b-$m-$a-$t.txt" | tail -2 | tr '\n' ' ') maxrss $(awk '/Maximum resident/ {print int($NF/1024)}' "b-$m-$a-$t.txt") MB"
		done
	done
	temps
done
fi

if has C; then
echo "## C: chat_quality on the npu arm, NPU attention from the 16th position"
for m in $MODELS; do
	# shellcheck disable=SC2046
	CHARSIU_RUN=$RUN sh "$HERE/chat_quality.sh" "$MD/$m.gguf" $(arm_env $m npu) \
		CHARSIU_NPU3588_DATTN_MIN=16 > "c-$m.txt" 2>&1
	echo "C $m rc=$? $(grep '^chat_quality:' "c-$m.txt" | tr '\n' ' ')"
	dead "c-$m.txt"
done
temps
fi
echo "# done $(date -u +%FT%TZ)"
