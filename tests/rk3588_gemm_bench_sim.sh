#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# tools/rk3588_gemm_bench under the desk simulator (build/rk3588_gemm_bench_sim):
# every layout the board sweep runs must PASS its exactness check here, where
# the NPU is src/npu3588_sim.c, at one core and three, with K = 3072 (three
# slices) and a ragged N and K. The times printed mean nothing.
#
# --stream (weight streaming) at the board sweep's shapes, layouts h and w,
# one core and three, must PASS too, and at N = 3072, K = 1024 it must be one
# task a core, which is what it is for.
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
for c in 1 3; do
	for l in h w wh wh8 16x4; do
		run 0 --k 1024 --n 1024 --m 64 --layout "$l" --cores "$c"
	done
	run 0 --k 3072 --n 1024 --m 64 --layout w --cores "$c"
	run 0 --k 1024 --n 3072 --m 128 --layout w --cores "$c"
	run 0 --k 1000 --n 100 --m 7 --layout wh --cores "$c"
	run 0 --k 1000 --n 100 --m 7 --layout w --cores "$c"
done
for c in 1 3; do
	for l in h w; do
		for m in 64 128; do
			run 0 --stream --k 1024 --n 1024 --m "$m" --layout "$l" --cores "$c"
			run 0 --stream --k 1024 --n 3072 --m "$m" --layout "$l" --cores "$c"
			run 0 --stream --k 3072 --n 1024 --m "$m" --layout "$l" --cores "$c"
		done
	done
	run 0 --stream --k 1000 --n 100 --m 7 --layout h --cores "$c"
done
for c in 1 3; do
	want=$([ "$c" = 1 ] && echo 1 || echo 1,1,1)
	got=$("$BIN" --reps 1 --stream --k 1024 --n 3072 --m 128 --cores "$c" 2>&1 |
		sed -n 's/^bench .* tasks=\([0-9,]*\) PASS.*/\1/p')
	if [ "$got" != "$want" ]; then
		echo "  FAIL: --stream N=3072 K=1024 M=128 on $c core(s) ran tasks=${got:-none}, want $want"
		fails=$((fails + 1))
	else
		echo "  ok   --stream N=3072 K=1024 M=128 on $c core(s): tasks=$got"
	fi
done
run 1 --k 64 --n 32 --m 2048 --layout w
run 2 --k 64 --n 32 --m 8 --layout bogus
if [ "$fails" -ne 0 ]; then
	echo "rk3588_gemm_bench_sim: $fails FAILED"
	exit 1
fi
echo "rk3588_gemm_bench_sim: every layout exact, and the refusals refuse"
