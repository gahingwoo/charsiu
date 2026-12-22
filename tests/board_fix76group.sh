#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# r528's WRONG PROMPT ON THE 0.6B, CHECKED AND BISECTED (wf/fix76group).
#
# r528: Qwen3-0.6B Q8_0 with its default int8 mix was wrong past one chunk
# with the batched group call (ppl 1766.78 against 36.44 with
# CHARSIU_NPU_BATCH_GROUP=0). r533 localised it to the int8 device's own
# group call. The cause was the row tiles (CHARSIU_NPU_MTILE) running before
# the int8 device's row scales were computed; tests/exact8_tiles.c holds it on
# the desk. Every arm must now give group0's hashes. Arms:
#   def      this build's default (groups on both devices)
#   group0   CHARSIU_NPU_BATCH_GROUP=0, r528's correct reference
#   mixoff   CHARSIU_NPU_GROUP_MIX=off: no group at all on a mixed model
#   mixon    CHARSIU_NPU_GROUP_MIX=on: the default again; wrong on a build
#            from before the fix
#
# For telling causes apart on such a build (not run by default;
# ARMS="mixon mt mz mp mc" picks them), mixon with one existing knob each:
#   mt   CHARSIU_NPU_MTILE=1: no row tiles. The one that is right.
#   mz   CHARSIU_NPU_BATCH_ZERO=1: Y zeroed before the gather. If this alone
#        fixes it, the gather adds into the previous chunk's Y (a first
#        write taken as an add) -- which would explain "only past one chunk".
#   mp   CHARSIU_NPU_MM_PIPE=0: no read of one core while the other computes
#   mc   CHARSIU_NPU_PACK2_COPY=0: the second core packs its own input
#
# Qwen3-0.6B: charsiu_ppl --batch at 320 and 1000 tokens (chunks of 160),
# greedy text of ~520 and ~1500-token prompts (-n 64, 2 reps), and
# chat_quality (30 replies) on def. Qwen3-1.7B (no int8 device, keeps the
# group call): ppl 320 def against group0, which must match.
#
# usage: sh board_fix76group.sh [charsiu_run] [charsiu_ppl] [zoo]
#   defaults ~/charsiu_run.fix76 ~/charsiu_ppl.fix76 /home/gahingwoo/zoo
#   long.txt, chat_quality.sh/.py/.txt in KIT (default: beside this script)
set -u
KIT=${KIT:-$(cd "$(dirname "$0")" && pwd)}
RUN=${1:-$HOME/charsiu_run.fix76}
PPL=${2:-$HOME/charsiu_ppl.fix76}
ZOO=${3:-/home/gahingwoo/zoo}
OUT=${OUT:-$HOME/fix76}
E="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_DIAG=1 CHARSIU_WCACHE=1"
M=Qwen3-0.6B-Q8_0
M2=Qwen3-1.7B-Q8_0
ARMS=${ARMS:-"def group0 mixoff mixon"}
mkdir -p "$OUT/xdg" && cd "$OUT" || exit 1
for x in "$RUN" "$PPL"; do [ -x "$x" ] || { echo "no $x"; exit 1; }; done
for f in long.txt chat_quality.sh chat_quality.py chat_quality.txt; do
	[ -r "$KIT/$f" ] || { echo "no $KIT/$f"; exit 1; }
done
# a corpus of at least 1000 tokens: long.txt, twice over if short
cat "$KIT/long.txt" "$KIT/long.txt" > corpus2.txt
awk -v w=400  'BEGIN{RS="[ \t\n]+"} {a[n++]=$0} END{for(i=0;i<w;i++) printf "%s ", a[i%n]; print ""}' "$KIT/long.txt" > p520.txt
awk -v w=1150 'BEGIN{RS="[ \t\n]+"} {a[n++]=$0} END{for(i=0;i<w;i++) printf "%s ", a[i%n]; print ""}' "$KIT/long.txt" > p1500.txt

cool() {
	w=0
	while [ "$(cat /sys/class/thermal/thermal_zone1/temp)" -gt 65000 ] && [ $w -lt 300 ]; do
		sleep 5; w=$((w + 5))
	done
}
hash() { sed '/^\[load/,$d' "$1" | sha256sum | cut -c1-8; }
arm_env() {
	case $1 in
	def)    echo "" ;;
	group0) echo "CHARSIU_NPU_BATCH_GROUP=0" ;;
	mixoff) echo "CHARSIU_NPU_GROUP_MIX=off" ;;
	mixon)  echo "CHARSIU_NPU_GROUP_MIX=on" ;;
	mt)     echo "CHARSIU_NPU_GROUP_MIX=on CHARSIU_NPU_MTILE=1" ;;
	mz)     echo "CHARSIU_NPU_GROUP_MIX=on CHARSIU_NPU_BATCH_ZERO=1" ;;
	mp)     echo "CHARSIU_NPU_GROUP_MIX=on CHARSIU_NPU_MM_PIPE=0" ;;
	mc)     echo "CHARSIU_NPU_GROUP_MIX=on CHARSIU_NPU_PACK2_COPY=0" ;;
	esac
}

echo "# fix76group $(date -u +%FT%TZ) $(uname -r) $($RUN --version 2>&1 | head -1)"
env $E XDG_CACHE_HOME="$OUT/xdg" "$RUN" "$ZOO/$M.gguf" -n 1 -t 4 --spec 0 -p "Hi" > /dev/null 2>&1

echo "== $M charsiu_ppl --batch, chunks of 160"
for N in 320 1000; do
	for a in $ARMS; do
		cool
		env $E CHARSIU_PREFILL_CHUNK=160 $(arm_env $a) "$PPL" "$ZOO/$M.gguf" corpus2.txt -n $N --batch > p.txt 2>&1
		echo "ppl n$N $a $(grep -o 'fnv64 [0-9a-f]*' p.txt | tail -1) $(grep -o 'ppl [0-9.]*  over' p.txt | tail -1) | $(grep -o '[0-9]* grouped batches ran as one tensor' p.txt | head -1)"
	done
done

echo "== $M greedy text (-n 64, 2 reps)"
for P in p520 p1500; do
	for rep in 1 2; do
		for a in $ARMS; do
			cool
			env $E XDG_CACHE_HOME="$OUT/xdg" $(arm_env $a) "$RUN" "$ZOO/$M.gguf" -f "$P.txt" -n 64 -t 4 -c 2048 --spec 0 > o.txt 2> e.txt
			echo "text $P $a rep$rep rc=$? $(hash o.txt) | $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt | head -1) | $(grep -o 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' o.txt | head -1)"
		done
	done
done

echo "== $M2 (no int8 device: the group call stays) ppl 320"
for a in def group0; do
	cool
	env $E CHARSIU_PREFILL_CHUNK=160 $(arm_env $a) "$PPL" "$ZOO/$M2.gguf" corpus2.txt -n 320 --batch > p.txt 2>&1
	echo "ppl $M2 $a $(grep -o 'fnv64 [0-9a-f]*' p.txt | tail -1) $(grep -o 'ppl [0-9.]*  over' p.txt | tail -1)"
done

echo "== $M chat_quality on def"
cool
CHARSIU_RUN=$RUN sh "$KIT/chat_quality.sh" "$ZOO/$M.gguf" $E > cq.txt 2>&1
grep -E '^chat_quality: [0-9]' cq.txt
grep -E '^(MISS|FAIL)' cq.txt | cut -c1-120
echo FIX76DONE
