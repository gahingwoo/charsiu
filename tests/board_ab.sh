#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# One environment variable, two arms, one binary, one session: does setting it
# change the batched matmul, and by more than the run to run spread?
#
# ONE BINARY, ONE SESSION, THE PERFORMANCE GOVERNOR. Three phase 9 runs
# measured this by rebuilding between them and disagreed by more than the
# change: Phi-3.5 packed 4384, 6583 and 3158 ms on paths that were the same
# twice over, because phase 9 runs under ondemand and packing is CPU work.
# So the arms are an environment variable, they alternate, and each is run
# REPEATS times so the spread is visible next to the difference.
#
#   CHARSIU_AB_VAR=CHARSIU_NPU_PACK_GATHER=1   what arm B sets (required)
#   CHARSIU_AB_MODEL=  a gguf (default: the first Phi or Qwen found)
#   CHARSIU_AB_WIDTH=80    the batch width to probe
#   CHARSIU_AB_REPEATS=3
#   CHARSIU_AB_MAXT=40     tensors a pass, so a repeat is quick
set -u
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"

# SOURCED HERE AND NOT FURTHER DOWN: board_clk.sh is what makes
# CHARSIU_RUN and CHARSIU_RUN_BIN two names for one knob, and this
# script picks its binary below. Sourcing it after that point set the
# alias too late to be read -- which is how round 414 measured the
# INSTALLED binary for twenty minutes while believing otherwise.
. "$(dirname "$0")/board_clk.sh"
VAR=${CHARSIU_AB_VAR:-CHARSIU_NPU_PACK_GATHER=1}
W=${CHARSIU_AB_WIDTH:-80}
N=${CHARSIU_AB_REPEATS:-3}
RUN=${CHARSIU_RUN_BIN:-}
[ -n "$RUN" ] || for d in /opt/charsiu ./build .; do [ -x "$d/charsiu_run" ] && { RUN=$d/charsiu_run; break; }; done
[ -n "${RUN:-}" ] || { echo "no charsiu_run" >&2; exit 1; }
M=${CHARSIU_AB_MODEL:-}
if [ -z "$M" ]; then
	for p in '*Phi-3*Q4_0*.gguf' '*Qwen2.5*Q4_0*.gguf' '*Q4_0*.gguf'; do
		for d in "$HOME/.charsiu/models" /opt/charsiu/models /opt/vendor/models; do
			for f in $d/$p; do [ -r "$f" ] && { M=$f; break 3; }; done
		done
	done
fi
[ -r "${M:-/nonexistent}" ] || { echo "no model" >&2; exit 1; }

# THE GOVERNOR IS THE WHOLE POINT. Put it back on the way out.
OLD=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "")
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
	[ -w "$g" ] && echo performance > "$g" 2>/dev/null
done
trap '[ -n "$OLD" ] && for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -w "$g" ] && echo "$OLD" > "$g" 2>/dev/null; done' EXIT

#
# KMAX AND W4_GROUP MUST BE EQUAL, AND THIS SCRIPT HAD THEM AT 2048 AND
# 1024, WHICH SENDS EVERY WIDE TENSOR TO THE CPU.
#
# tensor_grouped() wants `t->kgroup == g->kmax` -- the hardware sums a whole K
# slice into one accumulator, so a slice can carry exactly one group's scale --
# and charsiu_npu_add REFUSES a tensor whose grouping the consumer cannot
# honour rather than reading a [row][ngrp] array as one scale a row. With
# KMAX 2048 and W4_GROUP 1024 that refusal fires on every tensor with k > 1024:
# on Llama-3.2-1B that is the whole of attention (k = 2048) and ffn_down
# (k = 8192), so an A/B harness measuring "the batched matmul" was measuring
# the CPU fallback for most of the model.
#
# It is not silent -- the guard whines -- but this script never read stderr,
# which is the same failure tests/board_awq.sh was given positive tells for.
# The check below is that tell. The other fourteen configs in this tree use
# 1024/1024; this now matches them.
#
W4="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024 \
CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536 \
CHARSIU_PROBE_WIDTHS=$W CHARSIU_PROBE_MAXT=${CHARSIU_AB_MAXT:-40}"

# SOURCED FOR charsiu_build ONLY, and npu_clk is deliberately NOT called:
# it refuses when debugfs is unmounted, and turning this probe into one that
# refuses to start is a different change from making it say which build
# produced its numbers.
echo "build     $(charsiu_build "$RUN")"
echo "model     $M"
echo "governor  $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null) (was $OLD)"
echo "arm B sets $VAR"
echo "width $W, $N repeats an arm, arms alternate"
echo
echo "arm    pass  batched ms   pack   read   fence   rows"
i=1
while [ "$i" -le "$N" ]; do
	for arm in off on; do
		case $arm in
		on) E="$VAR" ;;
		*)  E="" ;;
		esac
		# shellcheck disable=SC2086
		out=$(env $W4 $E "$RUN" "$M" --batch-probe "$W" 2>&1)
		#
		# THE TELL THAT THIS HARNESS DID NOT HAVE. If the grouping
		# the quantiser chose is one the consumer cannot honour, every
		# affected tensor falls to the CPU and the "batched matmul"
		# being timed is the fallback. It whined all along; nothing
		# read it. KMAX 2048 against W4_GROUP 1024 did exactly this to
		# the whole of Llama's attention and ffn_down.
		#
		if printf '%s' "$out" | grep -q "the consumer cannot honour"; then
			echo
			echo "ABORT: tensors fell to the CPU -- the grouping is one"
			echo "   the consumer cannot honour, so this would time the CPU"
			echo "   fallback and call it the batched matmul."
			printf '%s' "$out" | grep "the consumer cannot honour" | head -1
			echo "   CHARSIU_NPU_W4_GROUP must EQUAL CHARSIU_NPU_KMAX."
			exit 3
		fi
		line=$(printf '%s' "$out" | grep -E "^ *$W  " | tail -1)
		# THE SECOND 'ms' IS THE BATCHED ONE. The first is the row at a
		# time reference, which no arm here can move: reading it as the
		# result made two arms look identical when one was 18% faster.
		# NO LINE IS AN ANSWER TOO. awk over an empty line prints nothing,
		# `set --` then leaves $1 unset, and under set -u the script dies
		# mid table: that is what happened when the NPU had moved to
		# another accel node and every probe came back empty.
		set -- $(printf '%s' "$line" | awk '{
			b=""; p=""; r=""; f=""; n=0;
			for (i=1;i<=NF;i++) {
				if ($i=="ms") { n++; if (n==2) b=$(i-1) }
				if ($i=="pack")  p=$(i+1);
				if ($i=="read")  r=$(i+1);
				if ($i=="fence") f=$(i+1);
			}
			print (b==""?"?":b), (p==""?"?":p), (r==""?"?":r), (f==""?"?":f) }')
		[ "$#" -ge 4 ] || set -- "?" "?" "?" "?"
		rows=$(printf '%s' "$line" | sed -n 's/.*\([0-9]* of [0-9]*\).*/\1/p')
		printf '%-6s %-5s %-12s %-6s %-6s %-7s %s\n' "$arm" "$i" "$1" "$2" "$3" "$4" "${rows:-?}"
	done
	i=$((i + 1))
done
echo
echo "read the spread within an arm before believing any gap between them."
