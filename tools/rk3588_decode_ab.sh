#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The decode knobs on the board, interleaved: every rep runs every arm once,
# in order, in the same boot, so drift lands on all arms alike.
#
#   ./run-decode-ab.sh MODEL REPS ARM...
#
# An ARM is NAME:VAR=V,VAR=V (no spaces), or NAME: for the defaults. Every
# arm runs charsiu_run MODEL -n 64 -t 4 --spec 0 under taskset -c 4-7 with
# CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0 CHARSIU_NPU3588_CORES=3
# and CHARSIU_NPU3588_PROF=$PROF (default 0), then the arm's own variables. PROMPT (env)
# overrides the prompt. One line an arm a rep:
#
#   REP NAME TEXT-HASH gen N tok in T ms, R tok/s
#
# The hash is of the generated text alone (up to the [load ...] summary), so
# a knob that changes a single token shows as a different hash. The arm's
# whole stderr (the per-call profile, the knobs it read) is kept in
# ab-NAME-REP.err beside this script's output.
set -u
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
KIT=$(cd "$(dirname "$0")" && pwd)
MODEL=${1:?usage: run-decode-ab.sh MODEL REPS ARM...}
REPS=${2:?usage: run-decode-ab.sh MODEL REPS ARM...}
shift 2
PROMPT=${PROMPT:-"Explain in three paragraphs what a neural processing unit does."}
echo "# charsiu_run $(sha256sum "$KIT/charsiu_run" | cut -c1-12) $(date -u +%FT%TZ) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
for rep in $(seq "$REPS"); do
	for arm in "$@"; do
		name=${arm%%:*}
		vars=$(echo "${arm#*:}" | tr ',' ' ')
		# shellcheck disable=SC2086
		env CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0 CHARSIU_NPU3588_CORES=3 \
			CHARSIU_NPU3588_PROF="${PROF:-0}" $vars \
			taskset -c 4-7 "$KIT/charsiu_run" "$MODEL" -n 64 -t 4 --spec 0 -p "$PROMPT" \
			> "ab-$name-$rep.out" 2> "ab-$name-$rep.err"
		h=$(sed '/^\[load /,$d' "ab-$name-$rep.out" | sha256sum | cut -c1-8)
		g=$(grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' "ab-$name-$rep.out" "ab-$name-$rep.err" | head -1 | sed 's/^[^:]*://')
		echo "$rep $name $h ${g:-NO GEN LINE}"
	done
done
