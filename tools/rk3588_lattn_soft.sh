#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The long-prompt attention's CPU stages on the RK3588 (TaishanPi 4M): r503's
# softmax and sum against r504's and r507's, in one boot, arms interleaved rep by rep.
# Every arm is exact against every other (same bits by construction, hashed
# on the desk by tools/lattn_soft_bench.c and tools/lattn_bench.c), so the
# text hash must be the same in every arm of one model and length; what
# moves is the arm's own stage line ("ms mirror ... softmax ... sum ...").
#
#   sh rk3588_lattn_soft.sh MODEL.gguf [REPS] 2>&1 | tee lsoft.txt
#
# The kit directory (this script's) holds charsiu_run and charsiu_ppl (plain
# `make build/charsiu_run build/charsiu_ppl` on the desk), chat_quality.sh,
# .py and .txt (tests/), and longcat.txt (tools/kit-p128/): the
# whole file is about 3790 Qwen3 tokens, the first 12513 bytes 3407.
# REPS defaults to 3; LENS (default "12513 13930") picks the byte cuts.
#
# Arms, on top of the fixed knobs in E (LATTN on, from 1024, QK 1, PIPE 1);
# every one names SOFT, SQ, PF, LEAN, PARTS and FEXP:
#   r503   SOFT=0 LEAN=0 PARTS=2: r503's code, the anchor
#   p2     SOFT=1 SQ=2 PF=8 LEAN=1 PARTS=2: r506's best arm (sq2)
#   p4     the same, PARTS=4
#   p8     the same, PARTS=8: the default since r510
#   t8     p4 with -t 8 instead of -t 4 (the pool's thread count; exact)
#   fexp   p4 with FEXP=1: the fast exp, NOT EXACT (its own text sha)
#
# What to read: (1) the text sha is one value across r503 p2 p4 p8 t8 at a
# model and length (a second value is a bug, stop; if t8 alone differs, it is
# the thread count elsewhere in the run, not this arm); fexp has its own, the
# same every rep; (2) softmax, values and sum ms in the arm's lattn line, reps 2-3;
# (3) prompt ms.
# PPL=1 (default) then runs charsiu_ppl over longcat.txt (-n 3407, --batch,
# CHUNK 256) for p4 and fexp (and p2, whose fnv64 must equal p4's), and
# CHAT=1 (default) tests/chat_quality.sh for p4 and fexp with LATTN_MIN=0, so
# even the short chat prompts take the arm. That is the gate for FEXP: ppl
# within noise of p4 and chat 0 FAIL, at most 2 MISS. For the 4B run, PPL=0
# CHAT=0 keeps it to the speed table.
#
# A wait that times out turns the NPU off for the rest of that process
# ("failed"); this script then STOPS, and reboot the board before using the NPU again.
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
MF=${1:?usage: rk3588_lattn_soft.sh MODEL.gguf [REPS]}
REPS=${2:-3}
LENS=${LENS:-"12513 13930"}
PPL=${PPL:-1}
CHAT=${CHAT:-1}
RUN=$KIT/charsiu_run
W=${W:-$HOME/lsoft}
mkdir -p "$W" && cd "$W" || exit 2
[ -f "$MF" ] || { echo "no $MF"; exit 2; }
[ -x "$RUN" ] || { echo "no $RUN"; exit 2; }
[ -f "$KIT/longcat.txt" ] || { echo "no $KIT/longcat.txt"; exit 2; }

E="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_CORES=3 CHARSIU_NPU3588_LATTN=1 CHARSIU_NPU3588_LATTN_MIN=1024 CHARSIU_NPU3588_LATTN_QK=1 CHARSIU_NPU3588_LATTN_PIPE=1 CHARSIU_DIAG=1"
ARMS="r503 p2 p4 p8 t8 fexp"
N="CHARSIU_NPU3588_LATTN_SOFT=1 CHARSIU_NPU3588_LATTN_SQ=2 CHARSIU_NPU3588_LATTN_PF=8 CHARSIU_NPU3588_LATTN_LEAN=1"
arm_env() {
	case $1 in
	r503) echo "CHARSIU_NPU3588_LATTN_SOFT=0 CHARSIU_NPU3588_LATTN_LEAN=0 CHARSIU_NPU3588_LATTN_PARTS=2 CHARSIU_NPU3588_LATTN_FEXP=0" ;;
	p2) echo "$N CHARSIU_NPU3588_LATTN_PARTS=2 CHARSIU_NPU3588_LATTN_FEXP=0" ;;
	p4|t8) echo "$N CHARSIU_NPU3588_LATTN_PARTS=4 CHARSIU_NPU3588_LATTN_FEXP=0" ;;
	p8) echo "$N CHARSIU_NPU3588_LATTN_PARTS=8 CHARSIU_NPU3588_LATTN_FEXP=0" ;;
	fexp) echo "$N CHARSIU_NPU3588_LATTN_PARTS=4 CHARSIU_NPU3588_LATTN_FEXP=1" ;;
	esac
}
arm_t() { [ "$1" = t8 ] && echo 8 || echo 4; }

echo "# lsoft $(sha256sum "$RUN" | cut -c1-12) charsiu_run, $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
"$RUN" --version 2>&1 | head -1 | sed 's/^/# /'
echo "# model $MF $(ls -l "$MF" | awk '{print $5}') bytes; fixed: $E -c 4096 -n 16 --spec 0, -t 4 (t8: -t 8)"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ "$(cat "$g")" = performance ] && continue
	if [ -w "$g" ]; then echo performance > "$g"; else echo "# WARN: $g is $(cat "$g") and not writable"; fi
done
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c | tr '\n' ' ')"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v rk3588_lattn_soft || echo none)"
echo "# mem: $(free -m | awk '/Mem:/ {print $2" total, "$7" available"}') MB; temps $(cat /sys/class/thermal/thermal_zone*/temp | tr '\n' ' ')"
for n in $LENS; do head -c "$n" "$KIT/longcat.txt" > "long-$n.txt"; done

echo "== REP BYTES ARM text SHA | prompt N tok in T ms | lattn: calls, refused, stage ms"
for r in $(seq 1 "$REPS"); do
	for n in $LENS; do
		for a in $ARMS; do
			env $E $(arm_env "$a") "$RUN" "$MF" -c 4096 -n 16 -t "$(arm_t "$a")" --spec 0 \
				-f "long-$n.txt" > o.txt 2> "e-$a-$n-$r.txt"
			if grep -q "failed" "e-$a-$n-$r.txt"; then
				echo "STOP: an NPU job failed in e-$a-$n-$r.txt:"
				grep "failed" "e-$a-$n-$r.txt"
				echo "the NPU is off for that process; nothing else is run. Reboot the board before using the NPU again."
				exit 3
			fi
			echo "$r $n $a text $(sed '/^\[load/,$d' o.txt | sha256sum | cut -c1-8)" \
				"| $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt)" \
				"| lattn $(grep -m1 'long-prompt attention (' "e-$a-$n-$r.txt" |
					grep -oE '[0-9]+ layer calls|[0-9]+ refused|ms mirror.*' | tr '\n' ' ')"
		done
		echo "# temps $(cat /sys/class/thermal/thermal_zone*/temp | tr '\n' ' ')"
	done
done
grep -h "softmax and sum" e-*-1.txt | sort | uniq -c | sed 's/^/# /'

if [ "$PPL" = 1 ]; then
	echo "== ppl (charsiu_ppl longcat.txt -n 3407 --batch, CHARSIU_PREFILL_CHUNK=256): fnv64, ppl"
	for a in p4 fexp p2; do
		env $E $(arm_env "$a") CHARSIU_PREFILL_CHUNK=256 "$KIT/charsiu_ppl" "$MF" "$KIT/longcat.txt" \
			-c 4096 -n 3407 --batch > p.txt 2> "pe-$a.txt"
		echo "ppl $a $(grep -oE 'fnv64 [0-9a-f]+' "pe-$a.txt") $(grep -oE '^ppl [0-9.]+' p.txt)" \
			"| lattn $(grep -m1 'long-prompt attention (' "pe-$a.txt" |
				grep -oE '[0-9]+ layer calls|[0-9]+ refused' | tr '\n' ' ')"
	done
fi
if [ "$CHAT" = 1 ]; then
	echo "== chat quality (tests/chat_quality.sh), LATTN_MIN=0 so every prompt takes the arm"
	for a in p4 fexp; do
		CHARSIU_RUN=$RUN sh "$KIT/chat_quality.sh" "$MF" $E $(arm_env "$a") \
			CHARSIU_NPU3588_LATTN_MIN=0 > "cq-$a.txt" 2>&1
		echo "chat $a rc $? $(tail -1 "cq-$a.txt")"
	done
fi
echo LSOFTDONE
