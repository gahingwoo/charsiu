#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# tools/rk3588_gemm_bench under the desk simulator (build/rk3588_gemm_bench_sim):
# every layout the board sweep runs must PASS its exactness check here, where
# the NPU is src/npu3588_sim.c, at one core and three, with K = 3072 (three
# slices) and a ragged N and K, and the decode shapes: streamed weights
# (--stream), the 1 x 1 cube, a whole-K slice. The times printed mean nothing.
#
# AND THE TWO WAYS IT MUST SAY NO: a width past CNA_DATA_SIZE0's eleven bits
# is REFUSED by the emitter (exit 1), and a layout the bench cannot read is a
# usage error (exit 2). A bench that passed everything would pass those too.
set -u
BIN=${1:-build/rk3588_gemm_bench_sim}
fails=0
run() {   # want-exit, then the bench's arguments
	want=$1; shift
	out=$("$BIN" --reps 2 "$@" 2>&1)
	rc=$?
	line=$(printf '%s\n' "$out" | grep -E '^bench ' | tail -1)
	if [ "$rc" -ne "$want" ]; then
		echo "  FAIL (exit $rc, want $want): $* :: ${line:-$(printf '%s\n' "$out" | tail -1)}"
		fails=$((fails + 1))
		return
	fi
	if [ "$want" -eq 0 ] && ! printf '%s\n' "$line" | grep -q ' PASS '; then
		echo "  FAIL (no PASS line): $*"
		fails=$((fails + 1))
		return
	fi
	echo "  ok   exit $rc: $*"
}
echo "rk3588_gemm_bench under the simulator"
# a prompt past NPU3588_MMAX in one job: the blocks' tasks in every order,
# each reuse bit only where the operand is the one the task before left
for o in "block none" "block d" "tile w" "snake dw" "snake w"; do
	set -- $o
	run 0 --k 3072 --n 1024 --m 164 --mblock 128 --cores 3 --order "$1" --reuse "$2"
done
# and a reuse bit where it is not legal must not pass
run 1 --k 1024 --n 1024 --m 164 --mblock 128 --cores 1 --order block --reuse wrong
for c in 1 3; do
	for l in h w wh wh8 16x4; do
		run 0 --k 1024 --n 1024 --m 64 --layout "$l" --cores "$c"
	done
	run 0 --k 3072 --n 1024 --m 64 --layout w --cores "$c"
	run 0 --k 1024 --n 3072 --m 128 --layout w --cores "$c"
	run 0 --k 1000 --n 100 --m 7 --layout wh --cores "$c"
	run 0 --k 1000 --n 100 --m 7 --layout w --cores "$c"
	# decode: streamed weights, the 1 x 1 cube, a whole-K slice
	run 0 --k 3072 --n 3072 --m 1 --layout 1x1 --stream 4096 --cores "$c"
	run 0 --k 3072 --n 1024 --m 4 --kslice 3072 --stream 4096 --cores "$c"
	run 0 --k 1024 --n 9000 --m 1 --layout 1x1 --stream 1024 --cores "$c"
	run 0 --k 1000 --n 100 --m 7 --layout wh --stream 4096 --cores "$c"
	run 0 --k 2048 --n 1024 --m 1 --layout 1x1 --kslice 2048 --cores "$c"
	# the K diagonal (one task a core over every slice), and a queue of jobs
	run 0 --k 3072 --n 1024 --m 1 --layout 1x1 --stream 4096 --kdiag 1 --cores "$c"
	run 0 --k 6144 --n 2048 --m 1 --layout 1x1 --stream 4096 --kdiag 1 --cores "$c"
	run 0 --k 3072 --n 1000 --m 1 --layout 1x1 --stream 4096 --kdiag 1 --kslice 512 --cores "$c"
	run 0 --k 32 --n 96 --m 1 --layout 1x1 --queue 8 --cores "$c"
done
run 1 --k 64 --n 32 --m 2048 --layout w
run 2 --k 64 --n 32 --m 8 --layout bogus
# the diagonal is decode's: M = 4 is a usage error
run 2 --k 3072 --n 1024 --m 4 --stream 4096 --kdiag 1
# a 12288-channel kernel neither fits whole nor streams (12 banks an atom)
run 1 --k 12288 --n 64 --m 4 --kslice 12288 --stream 4096
if [ "$fails" -ne 0 ]; then
	echo "rk3588_gemm_bench_sim: $fails FAILED"
	exit 1
fi
echo "rk3588_gemm_bench_sim: every layout exact, and the refusals refuse"
