#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# THE RK3576 SQUEEZE, ONE ROUND (wf/port3576). Two parts, every arm
# interleaved with its control, 65 C cool gate between runs.
#
# A. STARTUP, EXACT. The weight cache now takes a model that mixes widths
#    (the 0.6B's default int8 mix turned it off before), and CHARSIU_WCACHE=1
#    turns it on from the environment (under XDG_CACHE_HOME, here $OUT/xdg).
#    Arms per model: off / cold (cache removed first, so it is written) /
#    warm (read). Staging ms, the staging split lines, and the text hash,
#    which must be the SAME in all three arms (the cache holds the codes the
#    quantiser would have made). r507: 0.6B staging 4558 ms (quantise 1646),
#    1.7B 10670 ms (quantise 5510).
#
# B. FEWER BYTES ON THE 0.6B, TEXT-CHANGING, OPT-IN. The default int8 mix
#    (0-6:ffn_down,14-27:attn) costs ~10% of decode for chat 30/30 (r487: the
#    table alone 26/30). Cheaper specs, most of the mix's extra bytes are the
#    attention matrices of 14-27 (88M of 110M weights):
#      def   the default mix (CHARSIU_NPU_INT8_LAYERS unset)
#      none  all int4 (CHARSIU_NPU_INT8_LAYERS=)
#      kv    0-6:ffn_down,14-27:attn_k+attn_v      (+14 MB/token, not +55)
#      down  0-6:ffn_down
#      half  0-6:ffn_down,21-27:attn
#    Each: decode tok/s (2 reps, --spec 0, -n 128), ppl long.txt -n 256, and
#    chat_quality (30 replies). A spec only replaces def if it keeps 30/30 (or
#    def's own count) and ppl within def's.
#
# usage: sh board_squeeze_3576.sh [charsiu_run] [charsiu_ppl] [zoo]
#   defaults ~/charsiu_run.port3576 ~/charsiu_ppl.port3576 /home/gahingwoo/zoo
#   chat_quality.sh/.py/.txt and long.txt must sit in KIT (default: beside
#   this script; they are not installed with it).
#   SKIP_A=1 or SKIP_B=1 skips a part.
set -u
KIT=${KIT:-$(cd "$(dirname "$0")" && pwd)}
RUN=${1:-$HOME/charsiu_run.port3576}
PPL=${2:-$HOME/charsiu_ppl.port3576}
ZOO=${3:-/home/gahingwoo/zoo}
OUT=${OUT:-$HOME/squeeze-3576}
E="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_DIAG=1"
P="Explain in three paragraphs what a neural processing unit does."
mkdir -p "$OUT/xdg" && cd "$OUT" || exit 1
[ -x "$RUN" ] || { echo "no $RUN"; exit 1; }
for f in chat_quality.sh chat_quality.py chat_quality.txt long.txt; do
	[ -r "$KIT/$f" ] || { echo "no $KIT/$f"; exit 1; }
done

cool() {
	w=0
	while [ "$(cat /sys/class/thermal/thermal_zone1/temp)" -gt 65000 ] && [ $w -lt 300 ]; do
		sleep 5; w=$((w + 5))
	done
}
temp() { echo $(( $(cat /sys/class/thermal/thermal_zone1/temp) / 1000 )); }
hash() { sed '/^\[load/,$d' "$1" | sha256sum | cut -c1-8; }

echo "# squeeze-3576 $(date -u +%FT%TZ) $(uname -r) $($RUN --version 2>&1 | head -1)"
echo "# governor $(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_governor)"

if [ "${SKIP_A:-0}" != 1 ]; then
echo "== A. startup: weight cache off / cold / warm (text must match)"
for rep in 1 2; do
	for M in Qwen3-0.6B-Q8_0 Qwen3-1.7B-Q8_0; do
		[ -f "$ZOO/$M.gguf" ] || { echo "skip $M"; continue; }
		for arm in off cold warm; do
			case $arm in
			off)  X="CHARSIU_WCACHE=0" ;;
			cold) rm -f "$OUT/xdg/charsiu/$M.gguf.wq"; X="CHARSIU_WCACHE=1" ;;
			warm) X="CHARSIU_WCACHE=1" ;;
			esac
			sync; cool; t0=$(temp)
			env $E XDG_CACHE_HOME="$OUT/xdg" $X "$RUN" "$ZOO/$M.gguf" -n 32 -t 4 --spec 0 \
				--ignore-eos -p "$P" > o.txt 2> e.txt
			rc=$?
			echo "A $M $arm rep$rep rc=$rc text $(hash o.txt) | $(grep -o 'load [0-9]* ms | staging [0-9]* ms' o.txt e.txt | head -1 | sed 's/^[^:]*://') | $(grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' o.txt | head -1) | ${t0}->$(temp)C"
			grep -o 'weight cache [^ ]*, [a-z]*\|weight cache is off.*\|rk3576 NPU staged: .*\|pack and upload, by part: .*\|tensors read from the weight cache' e.txt | sed 's/^/    /'
		done
	done
done
ls -la "$OUT/xdg/charsiu/" 2>/dev/null | sed 's/^/    /'
fi

if [ "${SKIP_B:-0}" != 1 ]; then
M=Qwen3-0.6B-Q8_0
echo "== B. $M int8 mix specs: decode, ppl, chat"
spec() {
	case $1 in
	def)  echo "" ;;
	none) echo "CHARSIU_NPU_INT8_LAYERS=" ;;
	kv)   echo "CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn_k+attn_v" ;;
	down) echo "CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down" ;;
	half) echo "CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,21-27:attn" ;;
	esac
}
ARMS="def none kv down half"
for rep in 1 2; do
	for a in $ARMS; do
		cool; t0=$(temp)
		env $E $(spec $a) "$RUN" "$ZOO/$M.gguf" -n 128 -t 4 --spec 0 --ignore-eos \
			-p "$P" > o.txt 2> e.txt
		echo "B decode $a rep$rep rc=$? text $(hash o.txt) | $(grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' o.txt | head -1) | ${t0}->$(temp)C | $(grep -o 'eight bits on [^;]*' e.txt | head -1)"
	done
done
if [ -x "$PPL" ]; then
	for a in $ARMS; do
		cool
		env $E $(spec $a) "$PPL" "$ZOO/$M.gguf" "$KIT/long.txt" -n 256 > p.txt 2>&1
		echo "B ppl $a $(grep -o 'ppl [0-9.]*  over [0-9]*' p.txt | tail -1) $(grep -o 'fnv64 [0-9a-f]*' p.txt | tail -1)"
	done
else
	echo "B ppl skipped: no $PPL"
fi
for a in $ARMS; do
	cool
	CHARSIU_RUN=$RUN sh "$KIT/chat_quality.sh" "$ZOO/$M.gguf" $E $(spec $a) > "cq-$a.txt" 2>&1
	echo "B chat $a $(grep -E '^chat_quality: [0-9]' "cq-$a.txt")"
	grep -E '^(MISS|FAIL)' "cq-$a.txt" | cut -c1-120 | sed 's/^/    /'
done
fi
echo SQUEEZE3576DONE
