#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# What int4 should do without a step table: tests/ci_notable.sh REPO FILE, on a
# CI runner, the CPU reference in the RK3576's configuration (A16). Perplexity
# on two corpora and two greedy chat replies an arm; the arms marked T use the
# model's own activation statistics.
set -u
R=$1 F=$2 M=work/$2 O=build/notable; mkdir -p work "$O/keep"
curl -sfL --retry 3 -A "charsiu-ci/1.0" "https://huggingface.co/$R/resolve/main/$F" -o "$M" || { echo "FAIL download"; exit 1; }
echo "$F md5 $(md5sum < "$M" | cut -c1-32)"
A="CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_A16=1 CHARSIU_NPU_ASPLIT=0 CHARSIU_NO_WCACHE=1 CHARSIU_NPU_W4_ACLIP=0"
K="CHARSIU_NPU_INT8_LAYERS=0-999:attn_k+attn_v"
arm() { # NAME VAR=VALUE...
	local n=$1 c i=0 p t=$SECONDS l=; shift
	for c in long eval-zh; do
		env "$@" timeout 1500 build/charsiu_ppl "$M" tests/corpus/$c.txt -n 192 > "$O/$n.$c.txt" 2>&1 || echo "$n $c: ppl failed"
		l="$l $c $(grep -hoiE '(ppl|perplexity)[^0-9]*[0-9]+\.[0-9]+' "$O/$n.$c.txt" | tail -1 | grep -oE '[0-9.]+$')"
	done
	echo "ARM $n:$l"
	while IFS= read -r p; do
		i=$((i+1)); echo "--- $n / $p"
		env "$@" timeout 1200 build/charsiu_run "$M" --chat -q --temp 0 -n 120 -p "$p" 2> "$O/$n.$i.err" | sed '/^\[load/,$d' | tr -s '\n'
	done <<'Q'
写一个反转字符串的 Python 函数。
什么是 NPU？
Q
	echo "($n took $((SECONDS-t)) s)"
}
if [ "${ROUND:-1}" = 2 ]; then
	# the winner of round 1 against narrower groups, with the chat check
	for g in 1024 512 256; do
		G="$A $K CHARSIU_NPU_W4_GROUP_FIT=1 CHARSIU_NPU_KMAX=$g CHARSIU_NPU_W4_GROUP=$g"
		arm fit$g $G
		CQ_PASSES=greedy CQ_MISS_MAX=99 CQ_OUT=$O/cq$g sh tests/chat_quality.sh "$M" $G > "$O/cq$g.txt" 2>&1
		grep -E 'FAIL|MISS' "$O/cq$g.txt" | sed "s/^/CQ fit$g /" || true
		tail -1 "$O/cq$g.txt" | sed "s/^/CQ fit$g: /"
	done
	exit 0
fi
if [ "${ROUND:-1}" = 3 ]; then
	# fit only where 1024 does not divide; then more tensors at eight bits
	while read -r n l; do
		G="$A CHARSIU_NPU_W4_GROUP_FIT=2 CHARSIU_NPU_INT8_LAYERS=$l"
		arm $n $G
		CQ_PASSES=greedy CQ_MISS_MAX=99 CQ_OUT=$O/cq$n sh tests/chat_quality.sh "$M" $G > "$O/cq$n.txt" 2>&1
		grep -E 'FAIL|MISS' "$O/cq$n.txt" | sed "s/^/CQ $n /" || true
	done <<'Q'
need.kv 0-999:attn_k+attn_v
need.attn 0-999:attn
need.kvdown 0-999:attn_k+attn_v+ffn_down
Q
	exit 0
fi
/usr/bin/time -v build/charsiu_calibrate "$M" -o "$O/t.aclip" --keep "$O/keep" > "$O/cal.log" 2>&1 || { tail -5 "$O/cal.log"; exit 1; }
grep -hE 'took|Maximum resident' "$O/cal.log"; T=$PWD/$O/t.aclip S=$PWD/$O/keep/cal.sq
arm cpu CHARSIU_NPU=0
arm plain $A
arm kv8 $A $K
arm fit $A CHARSIU_NPU_W4_GROUP_FIT=1
arm fitkv8 $A $K CHARSIU_NPU_W4_GROUP_FIT=1
arm g256kv8 $A $K CHARSIU_NPU_KMAX=256 CHARSIU_NPU_W4_GROUP=256
arm T.kv8 $A $K CHARSIU_NPU_W4_ACLIP="$T"
arm T.fitkv8 $A $K CHARSIU_NPU_W4_GROUP_FIT=1 CHARSIU_NPU_W4_ACLIP="$S" CHARSIU_NPU_W4_ACLIP_MEAN=1
rm -rf "$O/keep"
