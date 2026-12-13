#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# tools/rk3588_w4_probe under the desk simulator (build/rk3588_w4_probe_sim):
# the int4 arm's host half (split, packers, tiles, slices, unpack, recombine)
# against the layouts struct rk3588_mm.w4 names, at the shapes the board
# checklist runs. The simulator restates those layouts; it cannot say whether
# the chip agrees, and the times mean nothing.
#
# AND THE WAYS IT MUST SAY NO, so a probe that passed everything would fail
# here: a mixed nibble order (input one way, weights the other) must FAIL the
# exactness check, an int16 run whose partials cannot be certified must be
# REFUSED before submit, and bad geometry is a usage error.
set -u
BIN=${1:-build/rk3588_w4_probe_sim}
fails=0
run() {   # want-exit, want-word (PASS, FAIL, REFUSED or -), then the arguments
	want=$1; word=$2; shift 2
	out=$("$BIN" --reps 1 "$@" 2>&1)
	rc=$?
	line=$(printf '%s\n' "$out" | grep -E '^w4probe ' | tail -1)
	if [ "$rc" -ne "$want" ]; then
		echo "  FAIL (exit $rc, want $want): $* :: ${line:-$(printf '%s\n' "$out" | tail -1)}"
		fails=$((fails + 1))
		return
	fi
	if [ "$word" != - ] && ! printf '%s\n' "$line" | grep -q " $word"; then
		echo "  FAIL (no $word): $* :: $line"
		fails=$((fails + 1))
		return
	fi
	echo "  ok   exit $rc $word: $*"
}
echo "rk3588_w4_probe under the simulator"
run 0 PASS --k 1024 --n 1024 --m 1
run 0 PASS --k 1024 --n 1024 --m 1 --nib ll
run 0 PASS --k 1024 --n 3072 --m 1 --kslice 512 --cores 3 --reuse 1 --stream 1024
run 0 PASS --k 1024 --n 1024 --m 64 --cores 3
run 0 PASS --k 3072 --n 1024 --m 4 --kslice 512 --cores 3
run 0 PASS --k 2048 --n 1024 --m 2 --kslice 256 --cores 2
run 0 PASS --k 1024 --n 128 --m 1 --stream 0
run 0 PASS --k 1024 --n 1024 --m 1 --out 32
run 0 PASS --k 1024 --n 1024 --m 1 --out 32 --wdist max
run 1 FAIL --k 1024 --n 1024 --m 1 --nib hl
run 1 FAIL --k 1024 --n 1024 --m 1 --nib lh
run 1 REFUSED --k 1024 --n 1024 --m 1 --wdist max
run 2 - --k 1000
run 2 - --n 96
run 2 - --m 257
run 2 - --m 64 --hh 3
run 0 PASS --k 1024 --n 1024 --m 128 --cores 3 --hh 8
run 0 PASS --k 3072 --n 2560 --m 128 --cores 3 --hh 8 --wdist q3
run 0 PASS --k 1024 --n 1024 --m 256 --cores 3 --hh 32 --stream 0
if [ "$fails" -ne 0 ]; then
	echo "rk3588_w4_probe_sim: $fails FAILED"
	exit 1
fi
echo "rk3588_w4_probe_sim: all passed"
