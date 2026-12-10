#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The batched-prefill sweep on the board: rk3588_gemm_bench at Qwen3-0.6B's
# slowest batched shapes (N x K as the backend's "wait by shape" prints them),
# M = 64 and 128, every layout, one core and three. One bench at a time; each
# prints one "bench ..." line, PASS with times or FAIL/REFUSED with the reason.
#
#   ./run-bench-sweep.sh [REPS] [stream] > sweep.txt
#
# With "stream" every point runs twice, whole tiles and then --stream (weight
# streaming, CHARSIU_NPU3588_WSTREAM), interleaved so the two share the clock,
# over layouts h and w.
#
# A layout that FAILs is wrong on this silicon at that shape, whatever its
# time; the sweep goes on to the next one. Anything in the environment passes
# through (CHARSIU_NPU_SPIN_US=0 runs the waits without the poll).
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
REPS=${1:-50}
if [ "${2:-}" = stream ]; then LAYS="h w"; ARMS="whole stream"; else LAYS="h w wh"; ARMS=whole; fi
echo "# $("$KIT/rk3588_gemm_bench" --version) reps $REPS arms $ARMS $(date -u +%FT%TZ)"
for m in 64 128; do
	for shape in 1024x1024 3072x1024 1024x3072; do
		n=${shape%x*}; k=${shape#*x}
		for c in 1 3; do
			for l in $LAYS; do
				for a in $ARMS; do
					f=; [ "$a" = stream ] && f=--stream
					# shellcheck disable=SC2086
					"$KIT/rk3588_gemm_bench" --k "$k" --n "$n" --m "$m" --layout "$l" \
						--cores "$c" --reps "$REPS" $f 2>&1 | grep -E '^bench ' ||
						echo "bench K=$k N=$n M=$m layout=$l $f cores=$c NO RESULT LINE"
				done
			done
		done
	done
done
