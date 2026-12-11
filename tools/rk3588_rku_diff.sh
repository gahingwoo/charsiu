#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# charsiu's RK3588 int32 program against rocket-userspace's gen_gemm_int8,
# word for word, with no board.
#
#   tools/rk3588_rku_diff.sh ROCKET_USERSPACE_DIR [--control | --stream | --f16]
#
# rocket-userspace (MIT) reports its int8 -> int32 matmul bit-exact on RK3588
# boards, and its encoder runs on any host. So before a board sees the i32
# arm, the program it will run is held to one that is known to run: every
# shape below must come out IDENTICAL, in order. A difference is printed as
# the two writes side by side, by register.
#
# --control diffs the int8 Mesa control instead, which is expected to differ
# (it requantises), so the differences are the list of what the two
# encoders disagree on rather than a failure.
#
# N wider than one task: charsiu tiles N, so both sides are asked for the
# first tile's width.
#
# --stream diffs the streamed-weight task (rk3588_mm.stream: one task wider
# than its weight banks) up to 4096 channels, at decode's rows and at the K
# diagonal's pixel counts (2, 3, 6, 8 rows, CHARSIU_NPU3588_KDIAG), at the K
# slices either may take. rocket-userspace's gen_gemm_int8 streams any weight
# cube past its banks by itself (mm_cbuf), so both sides get the same N.
# --f16 diffs the fp16 arm (rk3588_mm.f16) against gen_matmul_fp16 with
# fp32tofp16 = 0, at the attention's shapes: head dims 64 and 128 against
# positions, and positions against head dims, at prompt chunk heights.
set -u
RKU=${1:?usage: rk3588_rku_diff.sh ROCKET_USERSPACE_DIR [--control | --stream]}
MODE=${2:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${TMPDIR:-/tmp}/rk3588_rku_diff.$$
mkdir -p "$OUT"
trap 'rm -rf "$OUT"' EXIT INT TERM

make -s -C "$ROOT" build/rk3588_emit_dump || exit 2
gcc -O1 -std=gnu11 -I"$RKU/include" -I"$RKU/src" -o "$OUT/rku_gemm_dump" \
	"$ROOT/tools/rku_gemm_dump.c" "$RKU/src/npu_regcmd.c" \
	"$RKU/src/rocket_hw_profile.c" "$RKU/src/rocket_log.c" \
	$(ls "$RKU/src/rocket_sysfs.c" 2>/dev/null) -lpthread || exit 2
echo "rocket-userspace $(git -C "$RKU" log -1 --format='%h %cs' 2>/dev/null || echo '(not a git checkout)')"

if [ "$MODE" = --control ]; then ARM=""; else ARM="--i32 --slack 1"; fi
MS="1 4 16"; KS="64 1024 2048"; NS="32 512 2048"
if [ "$MODE" = --stream ]; then
	ARM="--i32 --slack 1 --stream"; MS="1 2 3 4 6 8 16"; KS="512 1024 2048 3072 4096"
	NS="512 1056 1376 2048 3072 4096"
fi
RKUARG=""
if [ "$MODE" = --f16 ]; then
	ARM="--f16"; RKUARG="--f16"; MS="4 16 32 64 160"; KS="64 128 256 512 1024"; NS="16 64 128 256 512"
fi
same=0; differ=0; refused=0
for m in $MS; do for k in $KS; do for n in $NS; do
	tag="M=$m K=$k N=$n"
	# shellcheck disable=SC2086
	if ! "$ROOT/build/rk3588_emit_dump" $ARM "$m" "$k" "$n" > "$OUT/ours" 2> "$OUT/err"; then
		echo "  $tag  charsiu refused: $(cat "$OUT/err")"; refused=$((refused + 1)); continue
	fi
	nt=$(sed -n 's/.*first tile of \([0-9]*\).*/\1/p' "$OUT/err")
	[ -n "$nt" ] && tag="$tag (tile N=$nt)"
	if ! ROCKET_CHIP=rk3588 ROCKET_LOG_LEVEL=error "$OUT/rku_gemm_dump" $RKUARG "$m" "$k" "${nt:-$n}" \
			> "$OUT/rku" 2> "$OUT/err"; then
		echo "  $tag  rocket-userspace refused: $(cat "$OUT/err")"; refused=$((refused + 1)); continue
	fi
	if cmp -s "$OUT/ours" "$OUT/rku"; then
		echo "  $tag  IDENTICAL, $(wc -l < "$OUT/ours") words"; same=$((same + 1)); continue
	fi
	differ=$((differ + 1))
	if sort "$OUT/ours" | cmp -s - "$OUT/rku.sorted" 2>/dev/null ||
	   [ "$(sort "$OUT/ours")" = "$(sort "$OUT/rku")" ]; then
		echo "  $tag  the same writes in a different order"; continue
	fi
	echo "  $tag  DIFFERENT ($(wc -l < "$OUT/ours") words here, $(wc -l < "$OUT/rku") there):"
	# by register: the last value each side writes, and a write only one side makes
	awk '{print $1, $2, $3}' "$OUT/ours" | sort -k2,2 -s | awk '{v[$1" "$2]=$3} END {for (r in v) print r, v[r]}' | sort > "$OUT/o"
	awk '{print $1, $2, $3}' "$OUT/rku"  | sort -k2,2 -s | awk '{v[$1" "$2]=$3} END {for (r in v) print r, v[r]}' | sort > "$OUT/r"
	join -a1 -a2 -e '-' -o 0,1.2,2.2 -j1 \
		"$(sed 's/ /:/' "$OUT/o" > "$OUT/o2"; echo "$OUT/o2")" \
		"$(sed 's/ /:/' "$OUT/r" > "$OUT/r2"; echo "$OUT/r2")" |
		awk '$2 != $3 {printf "      %-10s charsiu %-9s rocket-userspace %s\n", $1, $2, $3}'
	no=$(wc -l < "$OUT/ours"); nr=$(wc -l < "$OUT/rku")
	[ "$no" != "$nr" ] && echo "      (and the write counts differ: repeated writes on one side)"
done; done; done
echo "rk3588_rku_diff: $same identical, $differ different, $refused refused"
[ "$MODE" = --control ] && exit 0
[ "$differ" = 0 ] && [ "$refused" = 0 ]
