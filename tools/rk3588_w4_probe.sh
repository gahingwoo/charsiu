#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# THE FIRST BOARD CONTACT OF THE RK3588 int4 ARM (rk3588_mm.w4), one job at a
# time, on a TaishanPi 4M on mainline with rocket:
#
#   ./run-w4-probe.sh [REPS] 2>&1 | tee w4.txt
#
# Every step prints one "w4probe ..." or "bench ..." line. It STOPS at the
# first line that says the NPU timed out: an int4 program the chip does not
# accept can leave the NPU or its IOMMU needing a reboot, and that is the
# user's call, not this script's.
#
#   A  does it compute at all, and in which nibble order. A tiny task first
#      (K 128, N 64, one core, resident weights), then K 1024. hh is the
#      order read from the vendor-driver project; if hh fails, ll is the
#      same question and is skipped, and hl / lh ask whether the chip reads
#      the input's nibbles one way and the weights' the other. If no order
#      passes, the script stops: nothing after A means anything.
#   B  how wide the int4 accumulator is: --out 32 with ordinary codes (is an
#      int32 output legal for int4 at all), then --wdist max, whose partials
#      are 49 K, past int16 at K 1024: exact means the sum is wider than 16
#      bits and the host need not certify slices. The int16 control at
#      K 512 (25 K, fits) must pass either way.
#   C  the shapes the backend would run: 64 tokens (128 int4 rows), three
#      cores, K 3072 in slices, streamed and resident, DATA_REUSE on.
#   D  the price, interleaved A B A B with the int8 bench at the same shape
#      (int8 at its backend slice, 1024; int4 at the slice B allows):
#      Qwen3-0.6B's decode projections (q; k, v; o; gate+up; down) and one
#      1.7B one, M = 1, three cores, streamed; then a 64-token prompt chunk,
#      int4 at 128 rows against int8 at 64 rows (the same tokens) and at 128
#      rows (the same rows).
#
# The NPU clock is held at its maximum for the run (min_freq = max_freq, as
# charsiu does while it is open) and put back at the end. The package
# temperature is printed before every step (the board has no fan running).
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
REPS=${1:-50}
P="$KIT/rk3588_w4_probe"
G="$KIT/rk3588_gemm_bench"
DF=/sys/class/devfreq/fdab0000.npu
NIB=hh
old_min=

temp() {
	t=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)
	echo "# temp ${t:-?} mC $(date -u +%T)"
}

finish() {
	[ -n "$old_min" ] && echo "$old_min" > "$DF/min_freq" 2>/dev/null
	echo "# done $(date -u +%FT%TZ)"
}
trap finish EXIT

# one step: print its line; stop the whole run on a timeout
step() {
	temp
	out=$("$@" 2>&1)
	line=$(printf '%s\n' "$out" | grep -E '^(w4probe|bench) ' | tail -1)
	printf '%s\n' "$out" | grep -E '^exact:' | tail -1
	echo "${line:-NO RESULT LINE: $* :: $(printf '%s\n' "$out" | tail -1)}"
	if printf '%s\n' "$out" | grep -q 'timed out'; then
		echo "# STOP: the NPU timed out on: $*"
		echo "# do not run anything else on the NPU; a reboot is the user's call"
		exit 3
	fi
	printf '%s\n' "$line" | grep -q ' PASS '
}

echo "# $("$P" --version) reps $REPS $(date -u +%FT%TZ) $(uname -r)"
if [ -w "$DF/min_freq" ]; then
	old_min=$(cat "$DF/min_freq")
	cat "$DF/max_freq" > "$DF/min_freq"
	echo "# npu clock held at $(cat "$DF/cur_freq" 2>/dev/null) (min_freq was $old_min)"
else
	echo "# WARNING: cannot write $DF/min_freq; the NPU may sit at 200 MHz (times bimodal)"
fi

echo "## A: does it compute, and the nibble order"
if ! step "$P" --k 128 --n 64 --m 1 --stream 0 --reps 3 --nib hh; then
	NIB=
	for o in hl lh; do
		if step "$P" --k 128 --n 64 --m 1 --stream 0 --reps 3 --nib $o; then
			NIB=$o
			break
		fi
	done
	if [ -z "$NIB" ]; then
		echo "# STOP: no nibble order computes the tiny task; the int4 arm is wrong on this chip"
		exit 4
	fi
fi
echo "# nibble order: $NIB"
step "$P" --k 1024 --n 1024 --m 1 --reps 3 --nib $NIB --stream 0 || exit 4
step "$P" --k 1024 --n 1024 --m 1 --reps 3 --nib $NIB || exit 4

echo "## B: the accumulator's width"
OUT32=0
step "$P" --k 512 --n 1024 --m 1 --kslice 512 --reps 3 --nib $NIB --wdist max
if step "$P" --k 1024 --n 1024 --m 1 --reps 3 --nib $NIB --out 32; then
	step "$P" --k 1024 --n 1024 --m 1 --reps 3 --nib $NIB --out 32 --wdist max && OUT32=1
fi
echo "# int32 out with partials past int16: $([ $OUT32 = 1 ] && echo exact || echo NOT exact or not legal)"
if [ $OUT32 = 1 ]; then OUTA="--out 32"; KS=1024; else OUTA=""; KS=512; fi

echo "## C: the backend's shapes"
step "$P" --k 1024 --n 1024 --m 64 --cores 3 --reps 3 --nib $NIB $OUTA
step "$P" --k 3072 --n 1024 --m 64 --cores 3 --kslice $KS --reps 3 --nib $NIB $OUTA
step "$P" --k 1024 --n 6144 --m 1 --cores 3 --kslice $KS --reps 3 --nib $NIB $OUTA --reuse 1
step "$P" --k 1024 --n 1024 --m 8 --cores 3 --stream 0 --reps 3 --nib $NIB $OUTA
step "$P" --k 2048 --n 2048 --m 2 --cores 2 --kslice $KS --reps 3 --nib $NIB $OUTA

echo "## D: the price against int8 (A B A B), M = 1, three cores, streamed, slice $KS"
for shape in 2048x1024 1024x1024 1024x2048 6144x1024 1024x3072 12288x2048; do
	n=${shape%x*}; k=${shape#*x}
	for rep in 1 2; do
		step "$G" --k $k --n $n --m 1 --layout w --cores 3 --kslice 1024 --stream 4096 --reps "$REPS"
		step "$P" --k $k --n $n --m 1 --cores 3 --kslice $KS --stream 4096 --reps "$REPS" --nib $NIB $OUTA
	done
done
echo "## D: a 64-token prompt chunk, K 1024 N 3072"
for rep in 1 2; do
	step "$G" --k 1024 --n 3072 --m 64 --layout w --cores 3 --kslice 1024 --stream 4096 --reps "$REPS"
	step "$G" --k 1024 --n 3072 --m 128 --layout w --cores 3 --kslice 1024 --stream 4096 --reps "$REPS"
	step "$P" --k 1024 --n 3072 --m 64 --cores 3 --kslice $KS --stream 4096 --reps "$REPS" --nib $NIB $OUTA
done
exit 0
