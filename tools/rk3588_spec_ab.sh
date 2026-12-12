#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Speculative decoding on the rk3588 NPU backend (CHARSIU_NPU3588_SPEC=1),
# interleaved: every rep runs every arm once, in order, in the same boot.
#
#   ./run-spec-ab.sh MODEL REPS ARM...
#
# An ARM is NAME:VAR=V,VAR=V (no spaces). Speculation is set by the arm
# through CHARSIU_SPEC (0, a number of drafts, or auto); there is no --spec
# on the command line, so the arm's value is the one that runs. Every arm
# runs charsiu_run MODEL -n $N (default 128) -t 4 under taskset -c 4-7 with
# CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0 CHARSIU_NPU3588_CORES=3
# CHARSIU_NPU3588_SPEC=1, then the arm's own variables. PROMPT (env)
# overrides the prompt; ARGS (env) is added to every command line, e.g.
# ARGS="--chat --temp 0.7 --top-p 0.8 --seed 7" for a sampled chat turn.
# One line an arm a rep:
#
#   REP NAME TEXT-HASH gen N tok in T ms, R tok/s | [spec ...] summary
#
# EVERY ARM OF ONE MODEL AND PROMPT MUST PRINT THE SAME HASH: speculation is
# greedy and decides how many tokens a pass yields, never which. A hash that
# differs from the CHARSIU_SPEC=0 arm's is a bug, whatever the speed says.
# SAMPLED (ARGS with --temp) the same holds for CHARSIU_SPEC_SAMPLE=1, the
# match rule, which draws the plain loop's numbers in the plain loop's order;
# CHARSIU_SPEC_SAMPLE=2 (residual) is the same distribution with a different
# draw, so its hash is its own and only has to repeat across reps.
set -u
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
KIT=$(cd "$(dirname "$0")" && pwd)
MODEL=${1:?usage: run-spec-ab.sh MODEL REPS ARM...}
REPS=${2:?usage: run-spec-ab.sh MODEL REPS ARM...}
shift 2
PROMPT=${PROMPT:-"Explain in three paragraphs what a neural processing unit does."}
echo "# charsiu_run $(sha256sum "$KIT/charsiu_run" | cut -c1-12) $(date -u +%FT%TZ) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id) $(basename "$MODEL") prompt $(printf %s "$PROMPT" | sha256sum | cut -c1-8) args ${ARGS:-none}"
for rep in $(seq "$REPS"); do
	for arm in "$@"; do
		name=${arm%%:*}
		vars=$(echo "${arm#*:}" | tr ',' ' ')
		# shellcheck disable=SC2086
		env CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0 CHARSIU_NPU3588_CORES=3 \
			CHARSIU_NPU3588_SPEC=1 $vars \
			taskset -c 4-7 "$KIT/charsiu_run" "$MODEL" -n "${N:-128}" -t 4 -p "$PROMPT" ${ARGS:-} \
			> "sab-$name-$rep.out" 2> "sab-$name-$rep.err"
		h=$(sed '/^\[load /,$d' "sab-$name-$rep.out" | sha256sum | cut -c1-8)
		g=$(grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' "sab-$name-$rep.out" | head -1)
		s=$(grep -h -o '^\[spec [^;]*;[^;]*;[^;]*' "sab-$name-$rep.out" | head -1)
		echo "$rep $name $h ${g:-NO GEN LINE} | ${s:-no speculation}"
	done
done
