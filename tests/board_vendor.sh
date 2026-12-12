#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# charsiu against Rockchip's own published numbers, on their protocol.
#
# The table below is copied from
#   https://raw.githubusercontent.com/airockchip/rknn-llm/main/benchmark.md
# fetched 2026-08-28, RK3576 section, and it is the vendor's runtime on the
# vendor's driver. Their protocol is a 128 token prompt and 64 new tokens, so
# that is what this runs.
#
# THEIR NUMBERS ARE AT MAXIMUM CPU AND NPU FREQUENCY. Their own header says
# so: "collected based on the maximum CPU and NPU frequencies of each platform",
# with a script in their repo to set them. This runs at whatever the governor is
# doing, which on an idle board is ondemand. That is not a small difference and
# it is not one to quietly leave out of a comparison -- CHARSIU_BENCH_PERF=1
# sets the performance governor first and says it did.
#
# AND w4a16 IS THEIR int4, WHICH IS OURS. w4a16_g128 is a finer group size
# and w8a8 is int8; the rows compared here are w4a16 against CHARSIU_NPU_W4V=1.
#
# CHARSIU_BENCH_W4V=0 scores our w8a8 instead, which is a different question and
# not the one the vendor column answers -- their w4a16 row stays where it is, so
# the ratio printed is int8 against their int4. It is here because the format
# choice used to be priced in tok/s alone and the quality column disagrees:
# qwen3, 600 tokens, int4 49.89 against int8 27.07 with llama.cpp's q4_0 at
# 26.64. Whoever reads that wants to know what the speed costs at a real prompt
# length, and this is where that number comes from.
#
#   sh tests/board_vendor.sh
set -eu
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

REPEAT=${CHARSIU_BENCH_REPEAT:-1}
W4V=${CHARSIU_BENCH_W4V:-1}
DIR=${CHARSIU_BOARD_DIR:-$HOME/charsiu-board}
mkdir -p "$DIR"
# PRICING THE CORRECTNESS FIX, AND THIS ARM RETURNS WRONG TEXT.
#
# The two NPU cores corrupt each other when their batched submits overlap --
# phi3 at width 24 came back wrong 13 runs of 16 overlapped and 0 of 16
# serialised -- so serialised is the default and it costs a batched
# projection's parallelism. How much that costs is a fair question and it has
# exactly one honest answer: run the broken configuration and read the clock.
#
# CHARSIU_VENDOR_PRICE_SERIAL=1 does that. Every number it produces is the
# speed of an answer that may be wrong, it is not a configuration to ship, and
# the banner says so on every round that sets it.
PRICE_ENV=""
if [ -n "${CHARSIU_VENDOR_PRICE_SERIAL:-}" ]; then
	PRICE_ENV="CHARSIU_NPU_BATCH_PARALLEL=1"
	echo "======================================================================"
	echo "CHARSIU_VENDOR_PRICE_SERIAL: the two cores' submits OVERLAP in"
	echo "   this round. That is the configuration measured wrong 13 runs of"
	echo "   16 on phi3. EVERY NUMBER BELOW IS THE SPEED OF A POSSIBLY WRONG"
	echo "   ANSWER, and exists only to price what serialising costs."
	echo "   Compare its TTFT column against a normal round; ship neither"
	echo "   this build nor this conclusion without board_text_all.sh."
	echo "======================================================================"
	echo
fi

#
# RESOLVE PER FILE, NOT PER DIRECTORY. This picked $HOME/.charsiu/models
# whenever that directory merely EXISTED, and on a board where `charsiu pull`
# had put gemma4 there while the installer had put the other three in
# /opt/charsiu/models, the table came back saying "charsiu pull" for models
# that were on the card. The loop below already walks a list; the list just
# has to contain both.
#
MODELS=${CHARSIU_MODELS:-$HOME/.charsiu/models}
ALTMODELS=/opt/charsiu/models
[ -d "$MODELS" ] || MODELS=$ALTMODELS

# CHARSIU_RUN_BIN, so the shell around the table can be exercised without a
# board. The repeat loop below went in untested because a missing model takes a
# different branch and a present-but-empty one takes the failure branch, so
# neither reaches it; a stand-in binary that prints one [load ...] line does.
RUN=${CHARSIU_RUN_BIN:-}
[ -n "$RUN" ] || for d in /usr/bin /opt/charsiu "$PWD/build"; do
	[ -x "$d/charsiu_run" ] && { RUN="$d/charsiu_run"; break; }
done
[ -n "$RUN" ] || { echo "charsiu_run not found" >&2; exit 1; }

# THE PULL NAME IS IN THE ROW, because "not here" without it is a dead end:
# the zoo's name and the file's name are not the same string and nobody should
# have to grep charsiu-get to find out which to type.
#
# pull name | file | vendor tok/s (w4a16) | vendor TTFT ms | vendor MB | label
rows() {
cat <<'ROWS'
qwen3-0.6b-q4|Qwen3-0.6B-Q4_0.gguf|24.85|468.61|512.71|Qwen3 0.6B
tinyllama-1.1b-q4|tinyllama-1.1b-chat-v1.0.Q4_0.gguf|19.71|543.68|601.09|TinyLLAMA 1.1B
phi3.5-mini-q4|Phi-3.5-mini-instruct-Q4_0.gguf|6.58|1829.12|1995.78|Phi3 3.8B
gemma4-e2b-q4|gemma-4-E2B-it-Q4_0.gguf|9.23|1219.25|1463.42|Gemma4 E2B
ROWS
}

# 128 TOKENS IS THEIR SEQLEN, so the prompt has to be about that and the
# actual count is printed rather than assumed -- a comparison whose left column
# ran 40 tokens against their 128 is not a comparison.
PROMPT="The history of computing begins long before the first electronic machine.
Mechanical calculators, punched cards and tabulating engines each solved a part
of the problem, and each was built by somebody who wanted an answer faster than
a room full of clerks could produce one. What changed with the stored program
computer was not arithmetic but instruction: the machine could be told what to
do next by the same medium that held its data. Explain in your own words why
that distinction matters, and what it made possible that had not been possible."

if [ "${CHARSIU_BENCH_PERF:-0}" = 1 ]; then
	echo "setting the performance governor, as their protocol does"
	for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
		[ -w "$g" ] && echo performance > "$g" || true
	done
	echo "  governors now: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
else
	echo "the governor is left alone; their numbers are at MAXIMUM frequency."
	echo "  CHARSIU_BENCH_PERF=1 sets it, and this line changes when you do."
fi
# SOURCED FOR charsiu_build ONLY, and npu_clk is deliberately NOT called:
# it refuses when debugfs is unmounted, and this script is a correctness
# gate rather than a timing sweep. The build stamp is what it needs.
echo "  governor: $(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
  echo "  build    $(charsiu_build "$RUN")"
# THE BOOT ID, AT BOTH ENDS, because this table is the round of record and the
# rule this project runs on is that a comparison never crosses a boot. Round
# 413 made "the boot id is the same at the start and the finish" its first
# check, and then the script that produces the table printed neither. A round
# whose own output cannot say which boot it ran on is a round that has to be
# taken on trust, and the previous attempt at this table died when the board
# reset mid-run. The closing line is printed by the trap below so it survives
# an interrupt.
  echo "  binary   $RUN  md5 $(md5sum "$RUN" 2>/dev/null | cut -c1-12)"
  echo "  boot     $(npu_boot)"
trap 'echo ""; echo "  boot at the finish  $(npu_boot)"' EXIT
# SAY WHICH FORMAT WAS SCORED. A table that does not is a table whose rows
# cannot be compared to any other table.
[ "$W4V" = 1 ] || echo "  OUR column is w8a8 (CHARSIU_BENCH_W4V=0); theirs is still their w4a16."
echo

#
# THE TWO COLUMNS ARE NOT THE SAME KIND OF NUMBER, AND A MARGIN READ ACROSS
# THEM IS NOT A MEASUREMENT OF A DIFFERENCE. "ours" is measured here, now, on
# this board, with a spread this script prints. "theirs" is a PUBLISHED POINT
# ESTIMATE with no N, no spread and no method beyond their one sentence about
# maximum frequencies -- so it cannot be beaten "within the noise", because it
# has not got any. Say so wherever the ratio is quoted.
#
# AND THE STATISTIC MATTERS MORE THAN THE COUNT. This printed BEST of N,
# and best-of-N systematically favours the arm with the wider spread: run the
# noisier side more times and it wins by its own variance. gemma4's TTFT has
# read 2133 to 3221 in one build while phi3 repeats to 0.2%, so the models here
# do not even share a spread with each other, let alone with the vendor.
#
# It reports the MEDIAN now, with the full range and every reading beside it.
# The best is still printed, because every earlier round in this tree recorded
# one and they have to remain readable -- but it is no longer the headline.
#
# mid: median of a whitespace-separated list. Even N takes the two central.
mid() {
	printf '%s\n' $1 | sort -g |
		awk '{a[NR]=$0}
		     END{ if (NR == 0) exit
		          if (NR % 2) printf "%g\n", a[(NR+1)/2]
		          else         printf "%g\n", (a[NR/2] + a[NR/2+1]) / 2 }'
}

printf '%-16s %10s %10s   %10s %10s   %8s %8s\n' \
	model "ours t/s" "theirs" "ours TTFT" "theirs" "ours MB" "theirs"

rows | while IFS='|' read -r name file vt vttft vmb label; do
	M=""
	for d in "$MODELS" "$ALTMODELS" /opt/vendor/models "$DIR"; do
		[ -f "$d/$file" ] && { M="$d/$file"; break; }
	done
	if [ -z "$M" ]; then
		printf '%-16s %10s %10s   %10s %10s   %8s %8s   charsiu pull %s\n' \
			"$label" "-" "$vt" "-" "$vttft" "-" "$vmb" "$name"
		continue
	fi
	# STDERR IS KEPT. The refusal that decides whether the batched prefill
	# does anything at all -- "int4 computes one row" -- is on it, and a
	# comparison that throws it away cannot tell a batched run from a run
	# that fell back to exactly what it was being compared against.
	# A FAILING RUN USED TO END THE WHOLE SCRIPT, IN SILENCE. `set -e`
	# plus OUT=$(cmd) means one model that will not load takes every model
	# after it with it -- three rounds of this table printed exactly one row
	# and nobody, me included, asked where the other four went. A row that
	# fails is a row, and it says so.
	# ONE RUN IS A READING AND THIS COLUMN IS THE HEADLINE. Qwen3's TTFT
	# came back 2055, 1867 and 2191 on three consecutive rounds of the same
	# build -- a spread of 9% -- because the governor is ondemand and each
	# model runs once. A change worth less than that cannot be seen here at
	# all, and the round that added the four-at-a-time gather read WORSE on
	# this table while the probe's own read column, which compares inside
	# one run, said 28% better.
	#
	# CHARSIU_BENCH_REPEAT=3 runs each model three times and prints the
	# best with the spread beside it, so a number and its noise arrive
	# together. The default is still 1, because three times four models is
	# a long round.
	# THE DECODE COLUMN NEEDS ITS OWN BEST AND WORST, and it had
	# neither. BEST_TS was whatever the run with the best TTFT happened to
	# decode at, and no spread was printed for it at any REPEAT -- so the
	# headline tokens-a-second was an unqualified single reading even when
	# the round was told to repeat.
	#
	# That cost a wrong call. TinyLLAMA read 12.64 t/s here on one round and
	# 17.39 on the next, same build, same board, minutes apart, and the 12.64
	# was read as a 24% regression against a 16.54 baseline that was itself
	# one reading. A 27% spread on the number this table exists to report.
	BEST_TT=; BEST_TS=; BEST_MB=; BEST_NP=; WORST_TT=; nrun=0
	BTS=; WTS=
	# EVERY READING IS KEPT. A median cannot be computed from two
	# extremes, and a round whose individual readings were thrown away
	# cannot be re-read later with a different statistic.
	TTL=; TSL=
	while [ $nrun -lt "$REPEAT" ]; do
		nrun=$((nrun + 1))
		# env, NOT A BARE ASSIGNMENT PREFIX. A shell only treats
		# NAME=VALUE as an assignment when it is written literally in
		# the command position; a VARIABLE that expands to NAME=VALUE is
		# looked up as a COMMAND. Adding $PRICE_ENV to the prefix form
		# turned four rows into
		#
		#   board_vendor.sh: 142: CHARSIU_NPU_BATCH_PARALLEL=1: not found
		#
		# `env` takes them as arguments, so an expanded one works.
		# shellcheck disable=SC2086
		# KMAX IS NOT PINNED, AND THAT IS THE POINT. This set
		# CHARSIU_NPU_KMAX=1024 and CHARSIU_NPU_W4_GROUP=1024 until
		# llama_auto_kmax landed, and pinning them turns it off -- so
		# the scoreboard would have scored a configuration nobody
		# ships, and scored it LOWER than what does. A probe that
		# sweeps an axis pins it; a probe that scores the product must
		# not.
		OUT=$(env CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V="$W4V" \
		      CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536 \
		      $PRICE_ENV \
		      "$RUN" "$M" -p "$PROMPT" -n 64 --ignore-eos -c 512 -t 4 \
		      2>"$DIR/.v.err" | grep '^\[load') || OUT=""
		[ -n "$OUT" ] || continue
		NP=$(echo "$OUT" | sed 's/.*| *prompt \([0-9]*\) tok.*/\1/')
		TT=$(echo "$OUT" | sed 's/.*prompt [0-9]* tok in \([0-9]*\) ms.*/\1/')
		TS=$(echo "$OUT" | sed 's/.*| *gen [0-9]* tok in [0-9]* ms, \([0-9.]*\) tok.*/\1/')
		MB=$(echo "$OUT" | sed 's/.*peak \([0-9]*\) MB.*/\1/')
		if [ -z "$BEST_TT" ] || [ "$TT" -lt "$BEST_TT" ] 2>/dev/null; then
			BEST_TT=$TT; BEST_TS=$TS; BEST_MB=$MB; BEST_NP=$NP
		fi
		if [ -z "$WORST_TT" ] || [ "$TT" -gt "$WORST_TT" ] 2>/dev/null; then
			WORST_TT=$TT
		fi
		# awk, because tok/s is a float and the shell cannot compare one
		[ -n "$BTS" ] || BTS=$TS
		[ -n "$WTS" ] || WTS=$TS
		BTS=$(awk -v a="$BTS" -v b="$TS" 'BEGIN{print (b>a)?b:a}')
		WTS=$(awk -v a="$WTS" -v b="$TS" 'BEGIN{print (b<a)?b:a}')
		TTL="$TTL $TT"; TSL="$TSL $TS"
	done
	# A FAILING RUN USED TO END THE WHOLE SCRIPT, IN SILENCE. `set -e`
	# plus OUT=$(cmd) means one model that will not load takes every model
	# after it with it -- three rounds of this table printed exactly one row
	# and nobody, me included, asked where the other four went. A row that
	# fails is a row, and it says so.
	if [ -z "$BEST_TT" ]; then
		printf '%-16s %10s %10s   %10s %10s   %8s %8s   THE RUN FAILED\n' \
			"$label" "-" "$vt" "-" "$vttft" "-" "$vmb"
		tail -3 "$DIR/.v.err" | sed 's/^/     /'
		continue
	fi
	MB=$BEST_MB; NP=$BEST_NP
	# THE HEADLINE IS THE MEDIAN. The decode column also reports its own
	# statistic rather than the reading that came with the best prompt --
	# the two are not the same run and there is no reason they should be.
	TS=$(mid "$TSL"); TT=$(mid "$TTL")
	[ -n "$TS" ] || TS=${BTS:-$BEST_TS}
	[ -n "$TT" ] || TT=$BEST_TT
	spread=""
	[ "$REPEAT" -gt 1 ] && spread=" ttft $BEST_TT..$WORST_TT, decode $WTS..$BTS over $REPEAT runs"
	printf '%-16s %10s %10s   %10s %10s   %8s %8s   (%s tok prompt)%s\n' \
		"$label" "$TS" "$vt" "$TT" "$vttft" "$MB" "$vmb" "$NP" "$spread"
	# AND THE READINGS THEMSELVES, so a later question can ask a
	# different statistic of this round instead of needing a new one.
	if [ "$REPEAT" -gt 1 ]; then
		printf '     readings  ttft %s\n' "$(echo $TTL)"
		printf '     readings  decode %s   best ttft %s, best decode %s\n' \
			"$(echo $TSL)" "$BEST_TT" "$BTS"
	fi
	# THE REFUSAL STRING MOVED ON 2026-08-29 and this grep did not: it
	# looked for "int4 computes one row", which no longer exists anywhere,
	# so it matched nothing and said nothing for a round. It looks for the
	# m = 8 fallback and the batch_why_not list now.
	#
	# AND THE DEVICE'S OWN REPORT. "how many submits" is the difference
	# between a prefill that runs on the hardware one row at a time -- a
	# fence each, and the fence has been measured at 94% of the hardware
	# path -- and one that fell back to the CPU. Nothing else in this table
	# can tell those two apart.
	# MATCH THE REFUSAL BY ITS PREFIX, NOT BY ONE OF ITS REASONS. This
	# read "int4 at m=", which is the m = 8 refusal's own words, so the
	# odd-width refusal added later would have gone through this filter
	# unseen -- a prefill silently falling back a row at a time, in the
	# table that exists to tell exactly those two cases apart.
	grep -E "prompt batched|prompt a token|NOT on the NPU|not batched" \
		"$DIR/.v.err" | sed 's/^/     /' | sort -u || true
	grep -E "^charsiu NPU: .*(submits|hardware path)" "$DIR/.v.err" \
		| sed 's/^/     /' || true
done

echo
# THE MEMORY COLUMN UNDERSTATES US, AND BY MORE THAN THE GAP IT SHOWS.
#
# charsiu_run's `peak N MB` is VmHWM, and every DRM buffer object is invisible
# to it: rocket's objects come from drm_gem_shmem, whose mmap sets VM_PFNMAP
# and faults with vmf_insert_pfn, and VM_PFNMAP pages are never added to the
# RSS counters. So the weights on the hardware, the coefficient buffers and
# the batched output buffers are all absent from this column.
#
# Computed from the real shapes at the settings above: Qwen3 holds another
# 488 MiB of device buffers and Phi-3.5 another 2618 MiB. True DRAM is nearer
# 1556 and 8528 MiB against the 1068 and 5910 printed here.
#
# Three board logs say the same thing from the other side. r382 measured 2526
# MiB where the host-anon model predicts 2472; adding the device buffers would
# put the prediction 27% ABOVE a measurement. r364 and r366 change the slice
# count enough to move the device buffers by 60 MB and the peak does not move.
# r371 sweeps CPU_FRAC, whose buffer is host anon, and the peak tracks it
# exactly.
#
# AND THE UNITS DIFFER. This column is MiB (hwm/1024) and Rockchip's is
# labelled MB, so 1068 here is 1120 of theirs and the honest ratio is 2.18x
# rather than 2.08x.
echo
if [ "$REPEAT" -eq 1 ]; then
	echo "EVERY NUMBER ABOVE IS ONE READING. TinyLLAMA has read 12.64 and"
	echo "   17.39 tok/s on the same build minutes apart, and Qwen3's TTFT"
	echo "   2055, 1867 and 2191 -- so a change worth less than about 25%"
	echo "   cannot be seen here at all, and a single round must not be read"
	echo "   as a regression. CHARSIU_BENCH_REPEAT=N prints the MEDIAN, the
   full range, and every individual reading."
	echo
fi
echo "THE MEMORY COLUMN IS VmHWM AND DOES NOT SEE THE DEVICE BUFFERS."
echo "  Weights on the hardware, coefficient buffers and batched output"
echo "  buffers are all VM_PFNMAP and never counted. Computed at these"
echo "  settings that is another 488 MiB on Qwen3 and 2618 MiB on Phi-3.5."
echo "  It is not the number that decides which models fit on the board."
echo "  Our column is MiB and theirs is MB, which is a further 5%."
echo
echo "TTFT AND PROMPT TIME ARE NOT THE SAME THING. Theirs is time to the first"
echo "  token, ours is the prompt's forward passes; the first token's own step is"
echo "  in theirs and not in ours, which is one token's worth in our favour."
echo
echo "SmolVLM-256M, the one multimodal model both sides publish, RK3576 w4a16:"
echo "  theirs   img-encoder 512x512   768 ms   prefill(128) 180 ms   decode 57.73 t/s"
if [ -f "$DIR/mmproj.gguf" ] && [ -f "$DIR/smolvlm.gguf" ]; then
	VIS=""
	for d in /usr/bin /opt/charsiu "$PWD/build"; do
		[ -x "$d/charsiu_vision" ] && { VIS="$d/charsiu_vision"; break; }
	done
	if [ -n "$VIS" ]; then
		t0=$(awk '{printf "%d", $1 * 1000}' /proc/uptime)
		CHARSIU_NPU=1 CHARSIU_STAGES=1 "$VIS" "$DIR/mmproj.gguf" \
			--encode >/dev/null 2>"$DIR/.vis2.err"
		t1=$(awk '{printf "%d", $1 * 1000}' /proc/uptime)
		echo "  ours     img-encoder 512x512   $((t1 - t0)) ms   (staging included)"
		echo
		# WHERE, not just how much. 768 ms against ours is a number to
		# chase and the table is the only thing that says which part of
		# it to chase.
		sed -n '/charsiu vision:/,/pixel shuffle/p' "$DIR/.vis2.err" \
			| sed 's/^/  /'
		grep -E "NPU pool|ON THE HARDWARE" "$DIR/.vis2.err" | sed 's/^/  /' || true
	fi
fi
