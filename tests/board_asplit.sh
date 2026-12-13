#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# What the int8 activation's outlier split costs on a board, and whether the
# model still talks: one binary, one session, the arms alternating.
#
#   sh tests/board_asplit.sh MODEL.gguf [MODEL.gguf ...]
#
# For each model, arms ASPLIT=0, the default (no ASPLIT set: what a user
# gets, which for the validated Qwen3 files is off) and ASPLIT=1, REPEATS
# (default 2) times each, alternating: a ~520-token prompt from long.txt,
# then 64 tokens with --spec 0 (the plain loop). Prints prompt ms and decode
# tok/s per run, and the split's own counters (CHARSIU_NPU_ASPLIT_STATS=1:
# activations split, the float half's time, columns copied, reads in place).
# CQ=1 also runs chat_quality.sh on each model at the default.
#
#   CHARSIU_RUN   the binary (default /opt/charsiu/charsiu_run, ./build)
#   REPEATS=2  CQ=0  ASPLIT_T=  ASPLIT_G=  (set CHARSIU_NPU_ASPLIT_T / _G for
#   every arm). Anything else exported reaches every arm too: a model with
#   no model_defaults entry runs int4 only with CHARSIU_NPU3588_W4=1.
set -u
D=$(cd "$(dirname "$0")" && pwd)
RUN=${CHARSIU_RUN:-}
[ -n "$RUN" ] || for d in /opt/charsiu "$D/../build" "$D"; do
	[ -x "$d/charsiu_run" ] && { RUN=$d/charsiu_run; break; }; done
[ -x "${RUN:-}" ] || { echo "no charsiu_run" >&2; exit 2; }
TXT=$D/corpus/long.txt; [ -r "$TXT" ] || TXT=$D/long.txt
[ -r "$TXT" ] || { echo "no long.txt" >&2; exit 2; }
[ $# -gt 0 ] || { echo "usage: board_asplit.sh MODEL.gguf ..." >&2; exit 2; }
N=${REPEATS:-2}
P=$(mktemp); trap 'rm -f "$P"' EXIT
head -c 2400 "$TXT" > "$P"

OLD=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "")
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
	[ -w "$g" ] && echo performance > "$g" 2>/dev/null; done
trap 'rm -f "$P"; [ -n "$OLD" ] && for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -w "$g" ] && echo "$OLD" > "$g" 2>/dev/null; done' EXIT

ENVB="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 CHARSIU_NPU_ASPLIT_STATS=1"
[ -n "${ASPLIT_T:-}" ] && ENVB="$ENVB CHARSIU_NPU_ASPLIT_T=$ASPLIT_T"
[ -n "${ASPLIT_G:-}" ] && ENVB="$ENVB CHARSIU_NPU_ASPLIT_G=$ASPLIT_G"
echo "# $(date -u +%FT%TZ) $(uname -n) $RUN $($RUN --version 2>/dev/null | head -1)"
for M in "$@"; do
	echo "## $(basename "$M")"
	i=0
	while [ $i -lt "$N" ]; do
		for arm in "CHARSIU_NPU_ASPLIT=0" "" "CHARSIU_NPU_ASPLIT=1"; do
			out=$(env $ENVB $arm "$RUN" "$M" -f "$P" -n 64 --spec 0 --temp 0 2>&1)
			pr=$(echo "$out" | grep -o 'prompt [0-9]* tok in [0-9]* ms' | head -1)
			ge=$(echo "$out" | grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' | head -1)
			sp=$(echo "$out" | grep -o '[0-9]* of [0-9]* activations split.*' | head -1)
			ln=$(echo "$out" | grep -o 'outlier split off for [^;]*' | head -1)
			printf '  %-22s %s | %s | %s %s\n' "${arm:-default}" "$pr" "$ge" "${sp:-no split stats}" "$ln"
		done
		i=$((i + 1))
	done
	if [ "${CQ:-0}" = 1 ]; then
		CHARSIU_RUN=$RUN sh "$D/chat_quality.sh" "$M" CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 \
			CHARSIU_NPU3588_CORES=3 2>&1 | tail -2 | sed 's/^/  /'
	fi
done
