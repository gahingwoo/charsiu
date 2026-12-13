#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# RK3576 STARTUP WITH THE PACKED CACHE, EXACTNESS FIRST (wf/port3576).
#
# The weight cache now has two files a model under XDG_CACHE_HOME/charsiu:
# <model>.wq (codes, read through a mapping, so codes nobody reads are never
# read off the disk) and <model>.wq.pk (the bytes add_slice puts in each
# slice's weight and coefficient buffers). A warm start copies the packed
# bytes into the buffers and skips quantising, packing and the coefficients.
# r514 (codes only): 0.6B warm 3.1-3.4 s, 1.7B 7.0-7.7 s.
#
# A. Per model, interleaved, 2 reps: off / cold (both files removed, so both
#    are written) / warm / warm again / codes only (CHARSIU_NPU_PACK_CACHE=0,
#    r514's arm). Text hash must be ONE per model across all arms. Prints the
#    staging ms, the staging split, the pack-and-upload parts (the int8
#    device's share named now), and which cache files were read or written.
# B. Exactness the strong way: charsiu_ppl long.txt -n 64 logits fnv64 with
#    no cache, writing both files, and reading both: three equal hashes per
#    model. Its own cache path, so it cannot disturb part A's.
# C. With root only: one warm start after dropping the page cache, the cost
#    of reading the cache off the disk (r514's 1.8 s warm "quantise" on the
#    1.7B was that: 870 MB of fread, the page cache not holding it).
#
# usage: sh board_startup_3576.sh [charsiu_run] [charsiu_ppl] [zoo]
#   defaults ~/charsiu_run.port3576 ~/charsiu_ppl.port3576 /home/gahingwoo/zoo
#   long.txt must be in KIT (default: beside this script).
set -u
KIT=${KIT:-$(cd "$(dirname "$0")" && pwd)}
RUN=${1:-$HOME/charsiu_run.port3576}
PPL=${2:-$HOME/charsiu_ppl.port3576}
ZOO=${3:-/home/gahingwoo/zoo}
OUT=${OUT:-$HOME/startup-3576}
E="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_DIAG=1"
P="Explain in three paragraphs what a neural processing unit does."
mkdir -p "$OUT/xdg" "$OUT/pplc" && cd "$OUT" || exit 1
[ -x "$RUN" ] || { echo "no $RUN"; exit 1; }

cool() {
	w=0
	while [ "$(cat /sys/class/thermal/thermal_zone1/temp)" -gt 65000 ] && [ $w -lt 300 ]; do
		sleep 5; w=$((w + 5))
	done
}
hash() { sed '/^\[load/,$d' "$1" | sha256sum | cut -c1-8; }
show() {
	grep -o 'weight cache [^ ]*, [a-z ()]*\|packed cache [^ ]*, [a-z]*\|packed cache .*removed.*\|rk3576 NPU staged: .*\|pack and upload, by part: .*\|of which the int8 device: .*\|keeping this model.s prepared weights.*' "$1" \
		| sed 's#/[^ ]*/##; s/^/    /'
}
start() {   # model arm env...
	M=$1; arm=$2; shift 2
	sync; cool
	env $E XDG_CACHE_HOME="$OUT/xdg" "$@" "$RUN" "$ZOO/$M.gguf" -n 32 -t 4 --spec 0 \
		--ignore-eos -p "$P" > o.txt 2> e.txt
	echo "A $M $arm rep$rep rc=$? text $(hash o.txt) | $(grep -o 'staging [0-9]* ms' o.txt | head -1) | $(grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' o.txt | head -1)"
	show e.txt
}

echo "# startup-3576 $(date -u +%FT%TZ) $(uname -r) $($RUN --version 2>&1 | head -1)"
MODELS="Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0"

echo "== A. off / cold / warm / warm / codes only"
for rep in 1 2; do
	for M in $MODELS; do
		[ -f "$ZOO/$M.gguf" ] || { echo "skip $M"; continue; }
		start $M off CHARSIU_WCACHE=0
		rm -f "$OUT/xdg/charsiu/$M.gguf.wq" "$OUT/xdg/charsiu/$M.gguf.wq.pk"
		start $M cold CHARSIU_WCACHE=1
		start $M warm CHARSIU_WCACHE=1
		start $M warm2 CHARSIU_WCACHE=1
		start $M codes CHARSIU_WCACHE=1 CHARSIU_NPU_PACK_CACHE=0
	done
done
ls -la "$OUT/xdg/charsiu/" | sed 's/^/    /'

echo "== B. charsiu_ppl fnv64: none / writing / reading (must be equal)"
if [ -x "$PPL" ] && [ -r "$KIT/long.txt" ]; then
	for M in $MODELS; do
		[ -f "$ZOO/$M.gguf" ] || continue
		C="$OUT/pplc/$M.wq"
		rm -f "$C" "$C.pk"
		ST=$(stat -c '%s:%Y' "$ZOO/$M.gguf")
		for arm in none write read; do
			X=""
			[ $arm != none ] && X="CHARSIU_NPU_CACHE=$C CHARSIU_NPU_CACHE_STAMP=$ST"
			cool
			env $E $X "$PPL" "$ZOO/$M.gguf" "$KIT/long.txt" -n 64 > p.txt 2>&1
			echo "B $M $arm $(grep -o 'fnv64 [0-9a-f]*' p.txt | tail -1) $(grep -o 'ppl [0-9.]*  over' p.txt | tail -1) | $(grep -o 'packed cache [^ ]*, [a-z]*\|weight cache [^ ]*, [a-z ()]*' p.txt | sed 's#/[^ ]*/##' | tr '\n' ' ')$(grep -o 'from the packed cache [0-9]* ms ([0-9]* slices, [0-9]* written)' p.txt)"
		done
	done
else
	echo "B skipped: no $PPL or $KIT/long.txt"
fi

if [ "$(id -u)" = 0 ]; then
	echo "== C. warm with the page cache dropped (root)"
	rep=d
	for M in $MODELS; do
		[ -f "$ZOO/$M.gguf" ] || continue
		sync; echo 3 > /proc/sys/vm/drop_caches
		start $M warm-cold-disk CHARSIU_WCACHE=1
	done
else
	echo "== C. skipped (not root): warm with the page cache dropped"
fi
echo STARTUP3576DONE
