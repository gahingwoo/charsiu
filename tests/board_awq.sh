#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# THE AWQ BOARD ROUND, AS ONE COMMAND.
#
# Four things about AWQ were built on a machine with no NPU and none of them
# has a number from the hardware. Three of the four are IDENTITY questions --
# two arms that must produce the same tokens -- and one is a price.
#
#   arm            question                                    decides
#   batch          does applying AWQ's factor at the batched    ship the batch,
#                  gather give the same tokens as applying      or keep the
#                  it a row at a time, and what does it save    refusal
#   share          does one packed input shared by a group      AWQ_SHARE on by
#                  give the same tokens as one pack each,       default
#                  and what does it save
#   layers         is AWQ on the first three blocks worth       AWQ_LAYERS as
#                  most of AWQ everywhere                       the default form
#   alpha          where is the exponent's minimum on this      the number the
#                  board's own quantiser                        README prints
#
# THE IDENTITY ARMS COMPARE charsiu TO charsiu, AND HERE THAT IS THE RIGHT
# QUESTION. It is the wrong question when both arms are the same graph -- a
# shared bug is invisible to it. These two are not that: the control arm in
# each is the path that has ALWAYS applied the factor and has evidence behind
# it (the single matvec, decode, shipped since 09-07), and the arm under test
# is a new place to apply the same factor. So "identical" means the new place
# computes what the old one does, which is exactly the claim being made.
#
# AND AN ARM THAT NEVER RAN IS NOT A NULL RESULT. Every identity here can
# pass vacuously: if the batched path refuses for some OTHER reason, arm B is
# arm A and the tokens match for no reason at all. So each identity arm also
# checks a positive tell that the path it is about actually ran, and says so
# when it did not. The tells:
#
#   batch   the batched matmul entry is non-zero in the stage report AND the
#           "applied a row at a time by request" refusal appears in arm A's
#           diagnostics and NOT in arm B's
#   share   "does not share a packed input unless CHARSIU_NPU_AWQ_SHARE=1"
#           appears in arm A's diagnostics and not in arm B's
#
#   usage: tests/board_awq.sh MODEL.gguf [CALIB.txt]
#
# The model must be one AWQ can help: four bits (CHARSIU_NPU_W4V=1) and a
# calibration file beside it, or one recorded here.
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
D=$(cd "$(dirname "$0")" && pwd)
M=${1:?usage: board_awq.sh MODEL.gguf [CALIB.txt]}
C=${2:-$D/corpus/calib.txt}
E=$D/corpus/long.txt

RUN=${CHARSIU_RUN_BIN:-}
PPL=${CHARSIU_PPL_BIN:-}
for c in "$D/../build/charsiu_run" "$D/charsiu_run" /opt/charsiu/charsiu_run; do
	[ -z "$RUN" ] && [ -x "$c" ] && RUN=$c
done
for c in "$D/../build/charsiu_ppl" "$D/charsiu_ppl" /opt/charsiu/charsiu_ppl; do
	[ -z "$PPL" ] && [ -x "$c" ] && PPL=$c
done
[ -x "${RUN:-/nonexistent}" ] || { echo "no charsiu_run"; exit 2; }
[ -x "${PPL:-/nonexistent}" ] || { echo "no charsiu_ppl"; exit 2; }
[ -r "$C" ] || { echo "no calibration text at $C"; exit 2; }

T=${TMPDIR:-/tmp}/charsiu-awq.$$
mkdir -p "$T"
trap 'rm -rf "$T"' EXIT

# THE GOVERNOR. Every timing below is CPU work as much as hardware work and
# the board ships ondemand; three phase 9 runs disagreed by more than the
# change they were measuring because of it. Put it back on the way out.
OLD=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "")
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
	[ -w "$g" ] && echo performance > "$g" 2>/dev/null
done
trap 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -n "$OLD" ] && [ -w "$g" ] && echo "$OLD" > "$g" 2>/dev/null; done; rm -rf "$T"' EXIT

#
# CHARSIU_AWQ_BASE EXISTS SO THIS SCRIPT CAN BE RUN BEFORE THE BOARD IS.
#
# AND A DESK OVERRIDE MUST CARRY W4_GROUP=1024 ITSELF. llama_auto_kmax()
# pins KMAX and the group to 1024 and is called only when the NPU is on, so a
# base with CHARSIU_NPU=0 measures one absmax a row -- not what the board runs.
# The full desk base is:
#
#   CHARSIU_AWQ_BASE="CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 \
#                     CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024"
#
# Setting it to "CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1" runs
# every arm against the host CPU reference on the SAME quantised weights:
# arms 3 and 4 are quality questions and that is a complete answer to them,
# arms 1 and 2 are about the hardware paths and will correctly report
# themselves vacuous. A script that has never been run is not a board round,
# it is a plan for one, and this tree has lost a round to a dead loop before.
#
W4=${CHARSIU_AWQ_BASE:-"CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1"}
# 0.20 IS THE CORRECTED OPTIMUM, AND EVERY EARLIER NUMBER IN THIS SCRIPT
# WAS MEASURED THROUGH A BINDING CLAMP. The clamp acts while it is tighter
# than the floor's (1/floor)^alpha, which at the old default of 2.0 meant from
# alpha 0.10 upward -- so the exponent and the bound were being swept together.
# With the clamp inert the optimum is 0.20 to 0.25 on both models and both
# passages, and AWQ is worth 32-38% rather than 15-22%.
#
# Llama-3.2-1B, host, at the board's own group 1024:
#   int4 33.8071 -> +AWQ 25.3664 -> +INT8_LAYERS=3-4 23.1453 ; all int8 17.9772
#
# qwen3 prefers 0.25. Arm 4 sweeps it; this is only the default the other
# arms run at.
ALPHA=${CHARSIU_AWQ_ALPHA:-0.20}
NTOK=${CHARSIU_AWQ_NTOK:-32}
# long enough that the prompt is BATCHED, which is the whole subject of arm 1
PROMPT=${CHARSIU_AWQ_PROMPT:-"The keeper of the lighthouse wrote down the barometer and the wind every morning for eleven years, and what he remembered afterwards was not the storms but the particular quality of the light in the hour before one arrived. Explain, in plain words, why a written record outlasts a memory:"}

#
# SAY WHICH FILE. charsiu re-quantises whatever it loads, so the source
# format is inside every perplexity below: the same Llama-3.2-1B reads 33.8071
# from Q4_0 and 28.7072 from Q8_0 at group 1024, a 20% spread, and a round that
# does not name its file cannot be put beside one that does. A whole evening
# went to a number that would not reproduce because the configuration was the
# first suspect and the input was never one at all.
#
echo "   model $M  ($(wc -c < "$M" 2>/dev/null || echo '?') bytes)"

#
# AND WHICH BUILD, FOR charsiu_run ONLY. charsiu_ppl is compiled from
# THIS COMMENT DESCRIBED THE OPPOSITE FOR A WHILE. It said the tool "has
# no --version to print it back" and warned that its first argument is read
# through atoi, so asking would submit a dimension of zero. Both halves were
# true when written; the flag went into every tool afterwards and is checked
# before any positional argument, so asking is safe now.
# this same tree with the same -DCHARSIU_BUILD, but it has no --version to
# print it back, so every perplexity below is identified by the path on the
# ppl line and nothing finer. A build line read as covering both binaries is
# worse than no build line: the next round would assume the number and the
# hash came from one tree.
#
# SOURCED FOR charsiu_build ONLY, and npu_clk is deliberately NOT called:
# it refuses when debugfs is unmounted, and turning this probe into one that
# refuses to start is a different change from making it say which build
# produced its numbers.
echo "   build $(charsiu_build "$RUN")   (charsiu_run only)"
echo "   ppl   $PPL"

STATS=$T/awq.stats
echo "== recording calibration statistics"
env $W4 CHARSIU_NPU=0 CHARSIU_CALIB="$STATS" \
	"$PPL" "$M" "$C" -n 150 >/dev/null 2>&1
[ -s "$STATS" ] || { echo "FAIL: the calibration pass wrote nothing"; exit 1; }
echo "   $(wc -c < "$STATS") bytes"

#
# THE SUMMARY IS ON STDOUT AND IT DOES NOT SAY "TTFT". charsiu_run prints
#
#   [load N ms | staging N ms | prompt N tok in N ms, N tok/s
#                             | gen N tok in N ms, N tok/s | peak N MB]
#
# on STDOUT, next to the generated text; the refusals and the stage report go
# to stderr. The first version of this read timings out of the .err file and
# grepped for "TTFT", so every timing it printed was blank -- which the host
# dry run showed, and which on the board would have been a round that measured
# nothing and said so in a column of empty fields.
#
# And `head -1` on "tok/s" takes the PROMPT rate, not the decode one. They are
# different quantities wearing the same unit.
#
text()      { sed '/^\[load /,$d'; }
prompt_ms() { grep -o 'prompt [0-9]* tok in [0-9.]* ms' | head -1 | awk '{print $5}'; }
gen_tps()   { grep -o 'gen [0-9]* tok in [0-9.]* ms, [0-9.]* tok/s' | head -1 | awk '{print $7}'; }

# run one arm: $1 extra env, writes $T/$2.out and $T/$2.err
arm() {
	_e=$1; _n=$2
	# shellcheck disable=SC2086
	env $W4 CHARSIU_NPU_AWQ="$ALPHA" CHARSIU_AWQ_STATS="$STATS" \
		CHARSIU_STAGES=1 $_e \
		"$RUN" "$M" -p "$PROMPT" -n "$NTOK" \
		> "$T/$_n.out" 2> "$T/$_n.err"
}

fail=0
say_same() {
	if [ "$1" = "$2" ]; then echo "   tokens IDENTICAL"; else
		echo "   TOKENS DIFFER"
		printf '      A: %.90s\n      B: %.90s\n' "$1" "$2"
		fail=$((fail + 1))
	fi
}

echo
echo "== arm 1: AWQ's factor on the batched path"
arm "CHARSIU_NPU_AWQ_BATCH=0" b0
arm "CHARSIU_NPU_AWQ_BATCH=1" b1
A=$(text < "$T/b0.out"); B=$(text < "$T/b1.out")
say_same "$A" "$B"
# the tell: A refused and B did not
if ! grep -q "applied a row at a time by request" "$T/b0.err"; then
	echo "   arm A never refused -- this identity proved nothing"
	echo "      (no kscale on any tensor? AWQ off? then the whole arm is vacuous)"
	fail=$((fail + 1))
fi
if grep -q "applied a row at a time by request" "$T/b1.err"; then
	echo "   arm B refused too -- the batched path did not run"
	fail=$((fail + 1))
fi
if ! grep -q "charsiu NPU batched" "$T/b1.err"; then
	echo "   no batched matmul entry in arm B's report -- nothing was batched"
	fail=$((fail + 1))
fi
printf '   prompt   refuse %s ms   batch %s ms\n' \
	"$(prompt_ms < "$T/b0.out")" "$(prompt_ms < "$T/b1.out")"
grep -h "a different AWQ factor" "$T/b1.err" | sed 's/^/   reuse: /'

echo
echo "== arm 2: one packed input shared by a group"
arm "CHARSIU_NPU_AWQ_SHARE=0" s0
arm "CHARSIU_NPU_AWQ_SHARE=1" s1
A=$(text < "$T/s0.out"); B=$(text < "$T/s1.out")
say_same "$A" "$B"
# THE TELL, because identical tokens is what BOTH "the knob works" and "the
# knob never ran" look like. npudev whines this only where a factored tensor
# meets the group path with sharing off.
SH="does not share a packed input unless"
if ! grep -q "$SH" "$T/s0.err"; then
	echo "   arm A never refused to share -- this identity proved nothing"
	fail=$((fail + 1))
fi
if grep -q "$SH" "$T/s1.err"; then
	echo "   arm B refused to share too -- the knob did not take effect"
	fail=$((fail + 1))
fi
grep -h "cannot share one packed input" "$T/s1.err" | sed 's/^/   /'
printf '   decode %s tok/s (no share)   %s tok/s (shared)\n' \
	"$(gen_tps < "$T/s0.out")" "$(gen_tps < "$T/s1.out")"

echo
# AT WHATEVER CHARSIU_AWQ_ALPHA IS, WHICH ARM 4 IS WHAT CHOOSES. The two
# arms are in this order because arm 3 only needs the comparison to be
# internally consistent, but a LAYERS number quoted without its alpha is not
# comparable to anything -- Llama's optimum measures 0.15 on the tree corpus,
# not the 0.20 the README used to name, and the whole surface moves with it.
echo "== arm 3: AWQ on the first three blocks only, at alpha $ALPHA"
for L in "" "0-2"; do
	# shellcheck disable=SC2086
	P=$(env $W4 CHARSIU_NPU_AWQ="$ALPHA" CHARSIU_AWQ_STATS="$STATS" \
		${L:+CHARSIU_NPU_AWQ_LAYERS=$L} \
		"$PPL" "$M" "$E" -n 300 2>/dev/null | tail -1 |
		grep -o 'ppl [0-9.]*' | awk '{print $2}')
	printf '   AWQ_LAYERS=%-6s ppl %s\n' "${L:-all}" "${P:-?}"
done

echo
echo "== arm 4: the exponent, on this board's own quantiser"
for a in 0.00 0.05 0.10 0.15 0.20 0.35 0.50; do
	# shellcheck disable=SC2086
	# alpha 0.00 IS "AWQ OFF", not "AWQ at zero". The knob's absence is
	# the control arm; setting it to 0 still walks the factor code with a
	# vector of ones and rounds differently, which is a third thing.
	[ "$a" = 0.00 ] && A="" || A="CHARSIU_NPU_AWQ=$a"
	P=$(env $W4 CHARSIU_AWQ_STATS="$STATS" $A \
		"$PPL" "$M" "$E" -n 300 2>/dev/null | tail -1 |
		grep -o 'ppl [0-9.]*' | awk '{print $2}')
	printf '   alpha %s   ppl %s\n' "$a" "${P:-?}"
done
echo
echo "THE SURFACE MUST BE MONOTONE ON EACH SIDE OF ITS MINIMUM, AND ON THE
   HOST AT 300 TOKENS QWEN3'S IS NOT. That measures the instrument rather
   than the knob: ~10% resolution at 299 scored positions of one passage.
   Two cells closer than that cannot be ordered -- re-run the best pair at
   -n 500, or on another corpus, before believing either.
And a winner on the boundary of the grid is not a winner, it is an edge:
   extend the grid before naming it."

echo
echo "== arm 5: does the factor's clamp BIND, which is worth a third of the method"
# THE ARM IS "DOES IT BIND", NOT "WHICH hi". The factor has a SECOND bound:
# the statistic is floored at 1e-3 * mean, which caps the factor at
# (1/floor)^alpha whatever the data does. The clamp only acts while it is the
# tighter of the two -- and at the 2.0 that was the default until 2026-09-10
# that means it binds from alpha 0.10 UPWARD, always. A sweep of hi below the cap measures the bound and
# the exponent together, which is what every alpha sweep in this tree did
# before 2026-09-10.
#
# 64 is inert for any alpha up to 0.6, since 1000^0.6 = 63.1.
#
# On the host, releasing it is worth a third of the whole method:
# Llama 41.5289 off -> 32.5094 at clamp 2.0 -> 28.0368 clamp-free (alpha 0.20).
#
# NOT "remove the clamp". At alpha 0.65 the floor allows factors to 89 and
# the narrow clamp is what saves the model -- it earns its keep exactly where
# the exponent is too large to be used at all.
for c in 2.0 6.0 64.0; do
	# shellcheck disable=SC2086
	P=$(env $W4 CHARSIU_NPU_AWQ="$ALPHA" CHARSIU_AWQ_STATS="$STATS" 		CHARSIU_NPU_AWQ_CLAMP=$c 		"$PPL" "$M" "$E" -n 300 2>/dev/null | tail -1 |
		grep -o 'ppl [0-9.]*' | awk '{print $2}')
	printf '   clamp hi=%-5s alpha %s   ppl %s%s
' "$c" "$ALPHA" "${P:-?}" \
	       "$([ "$c" = 64.0 ] && echo '   (inert: the floor is the only bound)')$([ "$c" = 6.0 ] && echo '   (the shipped default since 09-10)')"
done
echo "The default IS 6.0 as of 09-10, chosen because it is inert wherever the
   exponent is usable (1000^0.25 = 5.62) and still bounds above it. hi=2.0
   reproduces every AWQ number recorded before that date. If the board
   disagrees with the host here, the default is what to revisit."

echo
echo "== arm 6: INT8_LAYERS -- is 0-1 still the range, with AWQ on?"
# 0-1 WAS CHOSEN FROM A TABLE MEASURED UNGROUPED AND WITH AWQ OFF, and at
# the board's own group with AWQ on, blk.0 ranks NINTH of sixteen for the
# damage it carries -- AWQ already treats what the first layers suffer from.
# Host, Llama, both passages, against a 25.3664 / 44.0703 baseline:
#
#   0-1   23.4235 / 41.8643   12.5% of the weight bytes
#   1-1   23.5415 / 41.8468   6.25%  -- the same, for HALF the bytes
#   3-4   23.1453 / 40.5593   12.5%  -- more, for the same bytes
#
# So 0-1 is dominated on both sides. This arm asks the board's own quantiser
# the same question.
for R in "" 0-1 1-1 3-4; do
	# shellcheck disable=SC2086
	P=$(env $W4 CHARSIU_NPU_AWQ="$ALPHA" CHARSIU_AWQ_STATS="$STATS" \
		${R:+CHARSIU_NPU_INT8_LAYERS=$R} \
		"$PPL" "$M" "$E" -n 300 2>/dev/null | tail -1 |
		grep -o 'ppl [0-9.]*' | awk '{print $2}')
	printf '   INT8_LAYERS=%-6s ppl %s%s\n' "${R:-off}" "${P:-?}" \
	       "$([ "$R" = 1-1 ] && echo '   (half the bytes of 0-1)')"
done

echo
echo "board_awq: $fail identity checks failed"
exit "$fail"
