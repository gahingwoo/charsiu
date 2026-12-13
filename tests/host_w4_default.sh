#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The RK3588 weights default, end to end on the desk simulator: int4 (W4A8)
# only for a validated model with a step table that validates for that exact
# file beside it, w8a8 for everything else; and the default arm gives the
# same logits as the explicit config the board validated (r486).
#
#   tests/host_w4_default.sh SRCDIR TABLEDIR
#
# SRCDIR holds Qwen3-0.6B-Q8_0.gguf, Qwen3-1.7B-Q8_0.gguf and
# Llama-3.2-1B-Instruct-Q8_0.gguf (any subdirectory); TABLEDIR the release
# aclip-1 tables. Needs build/charsiu_ppl_r88sim. SKIP_17=1 leaves out the
# 1.7B runs (the slow half). tests/r88_w4_pick.c is the model-free half and
# runs in make test.
#
# Hashes: charsiu_ppl long.txt -n 300 logits fnv64, the desk references the
# board matched in r486 (tools/rk3588_w4_ab.sh, docs/rk3588-notes.md#board-results-and-the-default), taken
# with CHARSIU_KV16=0 and CHARSIU_ATTN_PV_FMA=0, which the arms name, and
# before the int8 activation's outlier split existed, so CHARSIU_NPU_ASPLIT=0
# is named too: these hashes are the arithmetic the board matched, and the
# split's own default needs its own board round before it has references.
set -u
SRC=${1:?usage: host_w4_default.sh SRCDIR TABLEDIR}
TAB=${2:?usage: host_w4_default.sh SRCDIR TABLEDIR}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PPL=$ROOT/build/charsiu_ppl_r88sim
TXT=$ROOT/tests/corpus/long.txt
[ -x "$PPL" ] || { echo "no $PPL (make build/charsiu_ppl_r88sim)" >&2; exit 2; }
W8_06=d57b915dce940114 W4_06=9e8fca7176bf8426
W8_17=f9e192164e358deb W4_17=9d799f392c0b7a8a

find_m() { find "$SRC" -name "$1" | head -1; }
Q06=$(find_m Qwen3-0.6B-Q8_0.gguf); Q17=$(find_m Qwen3-1.7B-Q8_0.gguf)
L1B=$(find_m Llama-3.2-1B-Instruct-Q8_0.gguf)
for f in "$Q06" "$Q17" "$L1B"; do [ -f "$f" ] || { echo "missing a model in $SRC" >&2; exit 2; }; done

T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir "$T/tab" "$T/none" "$T/wrong"
ln -s "$Q06" "$T/tab/Qwen3-0.6B-Q8_0.gguf"; cp "$TAB/Qwen3-0.6B-Q8_0.gguf.aclip" "$T/tab/"
ln -s "$Q17" "$T/tab/Qwen3-1.7B-Q8_0.gguf"; cp "$TAB/Qwen3-1.7B-Q8_0.gguf.aclip" "$T/tab/"
ln -s "$L1B" "$T/tab/Llama-3.2-1B-Instruct-Q8_0.gguf"
cp "$TAB/Llama-3.2-1B-Instruct-Q8_0.gguf.aclip" "$T/tab/"
ln -s "$Q06" "$T/none/Qwen3-0.6B-Q8_0.gguf"
# the 0.6B's table with one hex digit of its md5 changed: same size, wrong file
ln -s "$Q06" "$T/wrong/Qwen3-0.6B-Q8_0.gguf"
python3 -I -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
i = b.index(b"md5=") + 4
b[i] = ord("0") if b[i] != ord("0") else ord("1")
open(sys.argv[2], "wb").write(b)' "$TAB/Qwen3-0.6B-Q8_0.gguf.aclip" "$T/wrong/Qwen3-0.6B-Q8_0.gguf.aclip"

bad=0
# run NAME MODEL WANT_LINE WANT_HASH [VAR=V...]: the environment the runner
# sets on an RK3588 (no CHARSIU_NPU_W4V), plus the arm's own
run() {
	name=$1 m=$2 line=$3 want=$4; shift 4
	env -i PATH="$PATH" HOME="$T" CHARSIU_SOC=rk3588 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 \
		CHARSIU_NPU3588_CORES=3 CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024 \
		CHARSIU_NO_WCACHE=1 CHARSIU_NPU_LOCK=0 CHARSIU_KV16=0 CHARSIU_ATTN_PV_FMA=0 CHARSIU_NPU3588_LATTN=0 \
		CHARSIU_NPU_ASPLIT=0 "$@" \
		"$PPL" "$m" "$TXT" -n 300 > "$T/out" 2>&1
	got=$(grep -o 'fnv64 [0-9a-f]*' "$T/out" | head -1 | cut -d' ' -f2)
	wl=$(grep -c 'charsiu: rk3588 int[48] weights' "$T/out")
	if ! grep -q "$line" "$T/out" || [ "$wl" != 1 ] || { [ -n "$want" ] && [ "$got" != "$want" ]; }; then
		echo "  FAIL $name: lines $wl, fnv64 ${got:-NONE} want ${want:-any}"
		grep 'charsiu: rk3588\|steps\|aclip' "$T/out" | sed 's/^/       /'
		bad=$((bad + 1))
	else
		echo "  ok   $name: $(grep 'charsiu: rk3588 int' "$T/out" | cut -c10-) fnv64 ${got:-none}"
	fi
}
W4L='charsiu: rk3588 int4 weights (W4A8) with the step table; CHARSIU_NPU3588_W4=0 for int8'
W8L='charsiu: rk3588 int8 weights (w8a8)'

run "0.6B, table: default W4" "$T/tab/Qwen3-0.6B-Q8_0.gguf" "$W4L" $W4_06
run "0.6B, table, knob 0" "$T/tab/Qwen3-0.6B-Q8_0.gguf" "$W8L: CHARSIU_NPU3588_W4=0" $W8_06 CHARSIU_NPU3588_W4=0
run "0.6B, no table" "$T/none/Qwen3-0.6B-Q8_0.gguf" "$W8L: no step table" $W8_06
run "0.6B, table for another file" "$T/wrong/Qwen3-0.6B-Q8_0.gguf" "$W8L: the .aclip beside the model was recorded on another file" $W8_06
run "Llama-3.2-1B, its own table" "$T/tab/Llama-3.2-1B-Instruct-Q8_0.gguf" "$W8L: int4 is validated only" ""
run "0.6B, the caller's INT8_LAYERS kept" "$T/tab/Qwen3-0.6B-Q8_0.gguf" "$W4L" "" CHARSIU_NPU_INT8_LAYERS=
# that arm is all int4, so it must not be the default's (mixed) logits
[ "$got" = "$W4_06" ] && { echo "  FAIL INT8_LAYERS= gave the mix's logits"; bad=$((bad + 1)); }
if [ "${SKIP_17:-0}" != 1 ]; then
	run "1.7B, table: default W4" "$T/tab/Qwen3-1.7B-Q8_0.gguf" "$W4L" $W4_17
	run "1.7B, table, knob 0" "$T/tab/Qwen3-1.7B-Q8_0.gguf" "$W8L: CHARSIU_NPU3588_W4=0" $W8_17 CHARSIU_NPU3588_W4=0
fi
if [ "$bad" = 0 ]; then echo "W4_DEFAULT PASS"; else echo "W4_DEFAULT FAIL ($bad)"; exit 1; fi
