#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The decode (M = 1) shapes of Qwen3-0.6B on the board, one job each, every
# decode knob the bench can express: the cube (h = 4 as today, 1x1 as
# CHARSIU_NPU3588_DECODE_H=1), the K slice (1024 as today, whole K as
# CHARSIU_NPU3588_KSLICE) and streamed weights (CHARSIU_NPU3588_STREAM), at
# one core and three. One bench at a time; each prints one "bench ..." line,
# PASS with the time and the weight rate, or FAIL/REFUSED with the reason.
#
#   ./run-decode-bench.sh [REPS] > decode-bench.txt
#
# The shapes are N x K as "wait by shape" prints them: q 2048x1024, k/v
# 1024x1024, o 1024x2048, gate/up 3072x1024, down 1024x3072, the head
# 151936x1024, and 4096x4096 (rocket-userspace's gemv_bw_probe shape, whose
# one-core stream rate tells whether the boot loader programmed SPLL: about
# 10.4 GB/s if it did, 5.4 if not, by their README).
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
REPS=${1:-50}
echo "# $("$KIT/rk3588_gemm_bench" --version) reps $REPS $(date -u +%FT%TZ)"
for shape in 2048x1024 1024x1024 1024x2048 3072x1024 1024x3072 151936x1024 4096x4096; do
	n=${shape%x*}; k=${shape#*x}
	for c in 1 3; do
		for lay in h 1x1; do
			kss=1024; [ "$k" != 1024 ] && kss="1024 $k"
			for ks in $kss; do
				for st in 0 4096; do
					"$KIT/rk3588_gemm_bench" --k "$k" --n "$n" --m 1 --layout "$lay" \
						--kslice "$ks" --stream "$st" --cores "$c" \
						--reps "$REPS" 2>&1 | grep -E '^bench ' ||
						echo "bench K=$k N=$n M=1 layout=$lay cores=$c kslice=$ks stream=$st NO RESULT LINE"
				done
			done
		done
	done
done
