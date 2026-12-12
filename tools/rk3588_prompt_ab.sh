#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# A long prompt then decode, by arm, interleaved: every rep runs every arm
# once, in order, in the same boot, so drift lands on all arms alike.
#
#   ./run-prompt-ab.sh MODEL REPS ARM...
#
# An ARM is NAME:VAR=V,VAR=V (no spaces), or NAME: for the defaults. Every
# arm runs charsiu_run MODEL -n $N (default 64) -t 4 --spec 0 under
# taskset -c 4-7 with CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0
# CHARSIU_NPU3588_CORES=3, then the arm's own variables. The prompt is the
# first $PBYTES bytes (default 680, about 165 tokens on Qwen3) of $PFILE (default the
# kit's long.txt). One line an arm a rep:
#
#   REP NAME TEXT-HASH staging S ms prompt P tok in T ms gen N tok in T ms, R tok/s
#
# The hash is of the generated text alone (up to the [load ...] summary).
# The arm's whole stderr is kept in pab-NAME-REP.err.
set -u
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
KIT=$(cd "$(dirname "$0")" && pwd)
MODEL=${1:?usage: run-prompt-ab.sh MODEL REPS ARM...}
REPS=${2:?usage: run-prompt-ab.sh MODEL REPS ARM...}
shift 2
PFILE=${PFILE:-$KIT/long.txt}
PROMPT=$(head -c "${PBYTES:-680}" "$PFILE")
echo "# charsiu_run $(sha256sum "$KIT/charsiu_run" | cut -c1-12) $(date -u +%FT%TZ) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id) $(basename "$MODEL") prompt $(printf %s "$PROMPT" | sha256sum | cut -c1-8)"
for rep in $(seq "$REPS"); do
	for arm in "$@"; do
		name=${arm%%:*}
		vars=$(echo "${arm#*:}" | tr ',' ' ')
		# shellcheck disable=SC2086
		env CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0 CHARSIU_NPU3588_CORES=3 $vars \
			taskset -c 4-7 "$KIT/charsiu_run" "$MODEL" -n "${N:-64}" -t 4 --spec 0 -p "$PROMPT" \
			> "pab-$name-$rep.out" 2> "pab-$name-$rep.err"
		h=$(sed '/^\[load /,$d' "pab-$name-$rep.out" | sha256sum | cut -c1-8)
		l=$(grep -h '^\[load ' "pab-$name-$rep.out" | tr -d '[]|,' |
			sed -n 's/.*\(staging [0-9]* ms\).*\(prompt [0-9]* tok in [0-9]* ms\).*\(gen [0-9]* tok in [0-9]* ms\) \([0-9.]* tok\/s\).*/\1 \2 \3, \4/p')
		echo "$rep $name $h ${l:-NO SUMMARY LINE}"
	done
done
