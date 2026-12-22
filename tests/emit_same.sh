#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Are the RK3588 command streams, and the RK356x ones the RK3588 emitter's file
# also holds, the same words as at another commit?
#   tests/emit_same.sh [BASE]     (default origin/dev's 315aa75)
# Builds tools/rk3588_emit_dump from both trees and compares every stream over
# a grid of shapes. A shape both refuse counts as refused, not as equal.
set -eu
BASE=${1:-315aa75dcbaa15eb76f7e87f2dc5b50e3ce53525}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
F="src/job_rk3588.c include tools/rk3588_emit_dump.c"
git cat-file -e "$BASE^{commit}" 2>/dev/null || git fetch -q --depth 60 origin dev
mkdir "$T/a"; git archive "$BASE" $F | tar -x -C "$T/a"
for t in a b; do
	D=$T/a; [ $t = b ] && D=.
	cc -O2 -std=c11 -I"$D/include" -DCHARSIU_BUILD='"x"' -o "$T/$t.bin" "$D/tools/rk3588_emit_dump.c" "$D/src/job_rk3588.c" -lm
done
same=0 ref=0 bad=0
for arm in "" "--i32" "--i32 --slack 1" "--i32 --slack 1 --stream" "--f16" "--w4" "--w4-out32" "--rk356x" "--rk356x --f16"; do
	for wd in 1 4; do for m in 1 4 16 32 64 124; do for k in 32 128 512 1024 2048; do for n in 16 32 64 160 1024; do
		[ $((m % wd)) = 0 ] || continue
		ra=0; rb=0
		"$T/a.bin" $arm --w $wd $m $k $n > "$T/a.txt" 2> "$T/a.err" || ra=$?
		"$T/b.bin" $arm --w $wd $m $k $n > "$T/b.txt" 2> "$T/b.err" || rb=$?
		if [ $ra != $rb ] || ! cmp -s "$T/a.txt" "$T/b.txt" || ! cmp -s "$T/a.err" "$T/b.err"; then
			bad=$((bad + 1)); echo "DIFFERS: $arm --w $wd $m $k $n (exit $ra, $rb)"
		elif [ $ra != 0 ] || [ ! -s "$T/a.txt" ]; then ref=$((ref + 1)); else same=$((same + 1)); fi
	done; done; done; done
	echo "emit_same: after '${arm:-int8}': $same equal, $ref refused by both, $bad differ"
done
[ $bad = 0 ] && [ $same -gt 0 ]
