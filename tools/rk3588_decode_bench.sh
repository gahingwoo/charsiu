#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The decode (M = 1) shapes of Qwen3-0.6B on the board, one job each. One
# bench at a time; each prints one "bench ..." line, PASS with the time and
# the weight rate, or FAIL/REFUSED with the reason.
#
#   ./run-decode-bench.sh [REPS] > decode-bench.txt
#
# Four parts:
#   1. every shape (N x K as "wait by shape" prints them: q 2048x1024, k/v
#      1024x1024, o 1024x2048, gate/up 3072x1024, down 1024x3072, the head
#      151936x1024, and 4096x4096) at one core and three, the cube (h = 4 or
#      1x1) by the K slice (1024 or whole K) by streaming (off or 4096);
#   2. the K diagonal (CHARSIU_NPU3588_KDIAG) on the K > 1024 shapes, o and
#      down, and Qwen3-1.7B's down 2048x6144, against the same streamed and
#      sliced job without it;
#   3. a fused group (CHARSIU_NPU3588_FUSE): gate and up as one 6144-channel
#      pass a core of 2048 (--stream 4096) against the same channels cut
#      into two tasks a core (--stream 1024), and q, k, v (4096 channels);
#   4. the per-round floor: a tiny job (K 32, 32 channels a core) at one core
#      and three, alone (queue 1) and with the next seven already queued.
#      The one-at-a-time time is submit, schedule, run, irq, signal and the
#      waiter's wakeup; the queued time a job is what remains when the next
#      job is waiting.
# The 4096x4096 one-core streamed row tells whether the boot loader programmed
# SPLL: about 10.4 GB/s if it did, 5.4 if not (rocket-userspace's README).
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
REPS=${1:-50}
B="$KIT/rk3588_gemm_bench"
run() {
	"$B" --reps "$REPS" "$@" 2>&1 | grep -E '^bench ' || echo "bench $* NO RESULT LINE"
}
echo "# $("$B" --version) reps $REPS $(date -u +%FT%TZ)"
for shape in 2048x1024 1024x1024 1024x2048 3072x1024 1024x3072 151936x1024 4096x4096; do
	n=${shape%x*}; k=${shape#*x}
	for c in 1 3; do
		for lay in h 1x1; do
			kss=1024; [ "$k" != 1024 ] && kss="1024 $k"
			for ks in $kss; do
				for st in 0 4096; do
					run --k "$k" --n "$n" --m 1 --layout "$lay" --kslice "$ks" \
						--stream "$st" --cores "$c"
				done
			done
		done
	done
done
for shape in 1024x2048 1024x3072 2048x6144; do
	n=${shape%x*}; k=${shape#*x}
	for c in 1 3; do
		for kd in 0 1; do
			run --k "$k" --n "$n" --m 1 --layout 1x1 --stream 4096 --kdiag "$kd" --cores "$c"
		done
	done
done
for c in 1 3; do
	for st in 4096 1024; do
		run --k 1024 --n 6144 --m 1 --layout 1x1 --stream "$st" --cores "$c"
	done
	run --k 1024 --n 4096 --m 1 --layout 1x1 --stream 4096 --cores "$c"
done
for c in 1 3; do
	for q in 1 8; do
		run --k 32 --n $((32 * c)) --m 1 --layout 1x1 --queue "$q" --cores "$c"
	done
done
