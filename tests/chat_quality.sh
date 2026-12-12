#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# Does the model still TALK? A chat-quality regression check.
#
#   sh tests/chat_quality.sh MODEL.gguf [VAR=VALUE ...]
#
# Asks the fifteen questions in tests/chat_quality.txt through
# `charsiu_run --chat -q`, twice each -- greedy (--temp 0) and sampled at a
# fixed seed -- and judges every reply with tests/chat_quality.py. A reply is
#   FAIL  broken: empty, no words, looping, opening with a lowercase
#         fragment, or running to the token limit repeating itself
#   MISS  readable, but the known answer ("Paris", "4") is not in it
#   PASS  neither
# The run fails on any FAIL, or on more than CQ_MISS_MAX (2) MISSes: the
# 0.6B itself misses one of the thirty at full precision (7 x 8 = 28), so
# zero would fail a healthy model. Exit 1 on failure, 2 on a usage error.
#
# WHY THIS EXISTS. On 2026-12-12 Qwen3-0.6B from the Q4_0 gguf, on the RK3576
# int4 path (one scale per 1024 inputs, A16), answered "Hi" with "introducing
# the user introducing the user ..." -- and its long.txt perplexity was 81
# against llama.cpp's 44, which reads as "somewhat worse". Perplexity cannot
# tell a model that talks badly from one that has stopped talking. This can.
#
# ANY CHANGE TO QUANTISATION, STAGING OR NUMERICS RUNS THIS on both SoCs'
# configurations before it ships -- see `make chat-quality` for the desk
# recipes and the end of this comment for the boards.
#
# The VAR=VALUE arguments are the configuration, set for each charsiu_run.
# The desk has no NPU, so it is told which quantiser to run on the CPU
# reference:
#
#   RK3576 int4 (board-identical; without the GROUP/KMAX pair the host runs
#   one scale a row, which the board never does; ASPLIT=0 because the
#   RK3576 int8 device does not split the activation's outliers out)
#     CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 \
#     CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_A16=1 \
#     CHARSIU_NPU_ASPLIT=0
#   RK3588 w8a8
#     CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0
#   the plain gguf path, the healthy reference to compare against
#     CHARSIU_NPU=0
#
# On a board, copy chat_quality.{sh,py,txt} into one directory (or
# `charsiu update dev` puts them in /opt/charsiu) and pass the environment
# the front door uses (`charsiu --show` prints it):
#   RK3576  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1
#           CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024
#           CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536
#   RK3588  CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3
#           (the runtime picks int4 W4A8 for Qwen3-0.6B/1.7B Q8_0 with their
#           step table, w8a8 for the rest; name the arm:
#           CHARSIU_NPU3588_W4=0 for w8a8, =1 for int4)
#
# Knobs, from the environment:
#   CHARSIU_RUN   the binary (default: ../build/charsiu_run, then one beside
#                 this script, then charsiu_run on PATH, then
#                 /opt/charsiu/charsiu_run)
#   CQ_N          tokens a reply (default 128: Qwen3 thinks first, and the
#                 healthy 0.6B reaches its answer by about word 50)
#   CQ_PASSES     "greedy sampled" (default) or either one
#   CQ_ONLY       space-separated prompt ids, to run a subset
#   CQ_MISS_MAX   MISSes allowed in the whole run (default 2)
#   CQ_OUT        keep the raw replies in this directory (default: a
#                 temporary one, removed at the end)
#
# DO NOT REBUILD build/charsiu_run WHILE THIS RUNS: every prompt execs it
# afresh, and a relink in the middle fails the rest with exit 127.
set -u

[ $# -ge 1 ] || { sed -n '7p' "$0" >&2; exit 2; }
MODEL=$1; shift
[ -r "$MODEL" ] || { echo "chat_quality: cannot read $MODEL" >&2; exit 2; }
for kv in "$@"; do
	case "$kv" in
	*=*) ;;
	*) echo "chat_quality: '$kv' is not VAR=VALUE" >&2; exit 2 ;;
	esac
done

HERE=$(cd "$(dirname "$0")" && pwd)
QS=$HERE/chat_quality.txt
JUDGE=$HERE/chat_quality.py
[ -r "$QS" ] && [ -r "$JUDGE" ] || {
	echo "chat_quality: needs chat_quality.txt and chat_quality.py beside it" >&2
	exit 2
}

RUN=${CHARSIU_RUN:-}
if [ -z "$RUN" ]; then
	for c in "$HERE/../build/charsiu_run" "$HERE/charsiu_run" \
		 "$(command -v charsiu_run 2>/dev/null)" \
		 /opt/charsiu/charsiu_run; do
		[ -n "$c" ] && [ -x "$c" ] && { RUN=$c; break; }
	done
fi
[ -n "$RUN" ] && [ -x "$RUN" ] || { echo "chat_quality: no charsiu_run" >&2; exit 2; }

N=${CQ_N:-128}
PASSES=${CQ_PASSES:-greedy sampled}
ONLY=${CQ_ONLY:-}
MISS_MAX=${CQ_MISS_MAX:-2}
if [ -n "${CQ_OUT:-}" ]; then
	OUT=$CQ_OUT; mkdir -p "$OUT" || exit 2
else
	OUT=$(mktemp -d) || exit 2
	trap 'rm -rf "$OUT"' EXIT
fi

echo "chat_quality: $MODEL"
echo "  binary  $RUN ($("$RUN" --version 2>&1 | head -1))"
echo "  config  ${*:-(none: the binary's defaults)}"
echo "  passes  $PASSES, $N tokens a reply"

fail=0 miss=0 total=0 t0=$(date +%s)
for pass in $PASSES; do
	case "$pass" in
	greedy)  SAMP="--temp 0" ;;
	sampled) SAMP="--temp 0.7 --top-p 0.9 --seed 1234" ;;
	*) echo "chat_quality: unknown pass $pass" >&2; exit 2 ;;
	esac
	# tab-separated, read without a subshell so the counters survive
	while IFS='	' read -r id expect prompt; do
		case "$id" in ''|'#'*) continue ;; esac
		if [ -n "$ONLY" ]; then
			case " $ONLY " in *" $id "*) ;; *) continue ;; esac
		fi
		o=$OUT/$pass.$id.out
		# env with the VAR=VALUE list: the config reaches this run only
		env "$@" "$RUN" "$MODEL" --chat -q -n "$N" $SAMP -p "$prompt" \
			>"$o" 2>"$OUT/$pass.$id.err"
		rc=$?
		total=$((total + 1))
		if [ $rc -ne 0 ]; then
			verdict="FAIL: charsiu_run exited $rc ($(tail -1 "$OUT/$pass.$id.err"))"
		else
			verdict=$(python3 "$JUDGE" "$o" "$expect" "$N")
		fi
		case "$verdict" in
		ok)    printf 'PASS  %-7s %-11s' "$pass" "$id" ;;
		MISS*) printf 'MISS  %-7s %-11s %s\n%30s' "$pass" "$id" \
				"${verdict#MISS: }" ""
		       miss=$((miss + 1)) ;;
		*)     printf 'FAIL  %-7s %-11s %s\n%30s' "$pass" "$id" \
				"${verdict#FAIL: }" ""
		       fail=$((fail + 1)) ;;
		esac
		# the start of the reply on one line, so a log shows WHAT it said
		python3 -c 'import sys
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
t = t[:t.rfind("\n\n[load ")] if "\n\n[load " in t else t
print(" | " + " ".join(t.split())[:90])' "$o"
	done <"$QS"
done

echo "chat_quality: $((total - fail - miss))/$total passed, $fail broken," \
     "$miss missed the answer (allowed $MISS_MAX), $(( $(date +%s) - t0 )) s"
[ $total -gt 0 ] || { echo "chat_quality: no prompt ran" >&2; exit 2; }
[ $fail -eq 0 ] && [ $miss -le "$MISS_MAX" ] && { echo "chat_quality: PASS"; exit 0; }
echo "chat_quality: FAIL"
exit 1
