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
if [ "${ROUND:-1}" = 5 ]; then
	# rounds 1 and 3 together: every K fitted, k, v and ffn_down at eight bits
	G="$A CHARSIU_NPU_W4_GROUP_FIT=1 CHARSIU_NPU_INT8_LAYERS=0-999:attn_k+attn_v+ffn_down"
	arm fit1.kvdown $G
	CQ_MISS_MAX=99 CQ_OUT=$O/cq sh tests/chat_quality.sh "$M" $G > "$O/cq.txt" 2>&1
	grep -E 'FAIL|MISS' "$O/cq.txt" | sed "s/^/CQ fit1.kvdown /" || true
	exit 0
fi
if [ "${ROUND:-1}" = 9 ]; then
	# with a table (calib.txt, 400 tokens), how few eight-bit tensors stop
	# the loops? They cost decode speed on the board.
	# Counted over forty replies an arm, tests/ci_loops.py. Fixed before
	# the run: an arm passes with at most one loop more than the CPU
	A=$(echo "$A" | sed -e 's/CHARSIU_NPU_A16=1/CHARSIU_NPU_A16=0 CHARSIU_NPU_A16_W4=1/' -e 's/CHARSIU_NPU_ASPLIT=0/CHARSIU_NPU_ASPLIT=1/')
	build/charsiu_calibrate "$M" -o "$O/x.aclip" --keep "$O/k" > "$O/cal.log" 2>&1 || { echo "FAIL calibration"; exit 1; }
	for fit in 0 1; do
		env $A CHARSIU_NPU_W4_GROUP_FIT=$fit CHARSIU_NPU_W4_ACLIP=$O/k/cal.sq CHARSIU_NPU_W4_ACLIP_MEAN=1 CHARSIU_NPU_W4_ACLIP_DUMP="$PWD/$O/t$fit.aclip" \
			build/charsiu_run "$M" -n 1 --temp 0 -p Hi > /dev/null 2> "$O/search$fit.err"
		[ -s "$O/t$fit.aclip" ] || { echo "FAIL search $fit"; exit 1; }
	done
	python3 -P tests/ci_loops.py build/charsiu_serve "$M" cpu "$O" CHARSIU_NPU=0
	while read -r n fit t l; do
		G="$A CHARSIU_NPU_W4_GROUP_FIT=$fit"; [ "$l" = - ] || G="$G CHARSIU_NPU_INT8_LAYERS=$l"
		[ "$t" = - ] || G="$G CHARSIU_NPU_W4_ACLIP=$PWD/$O/t$fit.aclip"
		python3 -P tests/ci_loops.py build/charsiu_serve "$M" $n "$O" $G || echo "FAIL $n"
	done <<Q
plain 0 - -
D 1 - 0-999:attn_k+attn_v+ffn_down
T.i4 0 t -
T.fit 1 t -
T.down7 0 t 0-6:ffn_down
T.l01 0 t 0-1:attn+ffn
T.v 0 t 0-999:attn_v
T.kv 0 t 0-999:attn_k+attn_v
Q
	rm -rf "$O/k" "$O"/*.aclip; exit 0
fi
if [ "${ROUND:-1}" = 8 ]; then
	# which text makes the table. Round 7's came from eval-qa.txt, which
	# has two of chat_quality.sh's questions in it; these share none with
	# any check here. en: English prose; mix: English, Chinese and code of
	# about the same length; mix2: twice that
	A=$(echo "$A" | sed -e 's/CHARSIU_NPU_A16=1/CHARSIU_NPU_A16=0 CHARSIU_NPU_A16_W4=1/' -e 's/CHARSIU_NPU_ASPLIT=0/CHARSIU_NPU_ASPLIT=1/')
	head -c 450 tests/corpus/calib.txt > work/en
	cat > work/mix <<'Q'
How do I keep bread fresh for longer? Store it in a paper bag at room
temperature, and freeze what you will not eat within two days.
怎样才能让面包保存得更久？把面包放在纸袋里，室温保存；两天内吃不完的部分可以切片冷冻，吃之前再烤一下。
for (i = 0; i < n; i++)
	total += price[i] * count[i];
Q
	{ cat work/mix; cat <<'Q'
The train leaves at half past six, so we should be at the station by six.
If you miss it, the next one runs an hour later and stops at every village.
请把下面这句话改得更礼貌一些：“把文件发给我。”可以改成：“麻烦您方便的时候把文件发给我，谢谢。”
SELECT name, city FROM customers WHERE orders > 10 ORDER BY name;
Q
	} > work/mix2
	G="$A CHARSIU_NPU_W4_GROUP_FIT=1 CHARSIU_NPU_INT8_LAYERS=0-999:attn_k+attn_v+ffn_down"
	for c in en mix mix2; do
		build/charsiu_calibrate "$M" --text work/$c -o "$O/x.aclip" --keep "$O/k" > "$O/cal$c.log" 2>&1 || { echo "FAIL calibration $c"; exit 1; }
		tr '\r' '\n' < "$O/cal$c.log" | grep tokens | tail -1
		env $G CHARSIU_NPU_W4_ACLIP=$O/k/cal.sq CHARSIU_NPU_W4_ACLIP_MEAN=1 CHARSIU_NPU_W4_ACLIP_DUMP="$PWD/$O/$c.aclip" \
			build/charsiu_run "$M" -n 1 --temp 0 -p Hi > /dev/null 2> "$O/$c.search"
		[ -s "$O/$c.aclip" ] || { echo "FAIL search $c"; exit 1; }
		T="$G CHARSIU_NPU_W4_ACLIP=$PWD/$O/$c.aclip"
		arm $c $T
		CQ_PASSES=greedy CQ_MISS_MAX=99 CQ_OUT=$O/cq$c sh tests/chat_quality.sh "$M" $T > "$O/cq$c.txt" 2>&1
		grep -E 'FAIL|MISS' "$O/cq$c.txt" | sed "s/^/CQ $c /" || true
		rm -rf "$O/k"
	done
	rm -f "$O"/*.aclip; exit 0
fi
if [ "${ROUND:-1}" = 7 ]; then
	# rounds 1 to 6 gave the eight-bit tensors a 16-bit activation too. The
	# RK3576's int8 device has eight bits and the outlier split: A16_W4
	# keeps A16 for the int4 tensors alone, and the split is on
	A=$(echo "$A" | sed -e 's/CHARSIU_NPU_A16=1/CHARSIU_NPU_A16=0 CHARSIU_NPU_A16_W4=1/' -e 's/CHARSIU_NPU_ASPLIT=0/CHARSIU_NPU_ASPLIT=1/')
	head -c 400 tests/corpus/eval-qa.txt > work/c100
	D="0-999:attn_k+attn_v+ffn_down"
	build/charsiu_calibrate "$M" --text work/c100 -o "$O/b.aclip" --keep "$O/k100" > "$O/cal100.log" 2>&1 || exit 1
	arm cpu CHARSIU_NPU=0
	while read -r n l fit sq; do
		G="$A CHARSIU_NPU_W4_GROUP_FIT=$fit"; [ "$l" = - ] || G="$G CHARSIU_NPU_INT8_LAYERS=$l"
		if [ "$sq" != - ]; then
			env $G CHARSIU_NPU_W4_ACLIP=$sq CHARSIU_NPU_W4_ACLIP_MEAN=1 CHARSIU_NPU_W4_ACLIP_DUMP="$PWD/$O/$n.aclip" \
				build/charsiu_run "$M" -n 1 --temp 0 -p Hi > /dev/null 2> "$O/$n.search" || echo "$n: search failed"
			G="$G CHARSIU_NPU_W4_ACLIP=$PWD/$O/$n.aclip"
		fi
		arm $n $G
		CQ_PASSES=greedy CQ_MISS_MAX=99 CQ_OUT=$O/cq$n sh tests/chat_quality.sh "$M" $G > "$O/cq$n.txt" 2>&1
		grep -E 'FAIL|MISS' "$O/cq$n.txt" | sed "s/^/CQ $n /" || true
	done <<Q
b.plain - 0 -
b.kv8 0-999:attn_k+attn_v 0 -
b.fit - 1 -
b.fitkv8 0-999:attn_k+attn_v 1 -
b.D $D 1 -
b.own100.D $D 1 $O/k100/cal.sq
b.own100.fit - 1 $O/k100/cal.sq
Q
	rm -rf "$O/k100" "$O"/*.aclip; exit 0
fi
if [ "${ROUND:-1}" = 6 ]; then
	# statistics and eight-bit ffn_down together: the model's own at 400 and
	# about 100 tokens, a published imatrix with the head's from about 100
	# and 50; and with no statistics, a quarter of 28 layers' ffn_down
	IM=work/im; curl -sfL --retry 3 -A "charsiu-ci/1.0" "https://huggingface.co/$3/resolve/main/$4" -o $IM || { echo "FAIL imatrix"; exit 1; }
	head -c 400 tests/corpus/eval-qa.txt > work/c100; head -c 200 tests/corpus/eval-qa.txt > work/c50
	D="0-999:attn_k+attn_v+ffn_down" V="0-999:attn_k+attn_v"
	build/charsiu_calibrate "$M" -o "$O/a.aclip" --keep "$O/k400" > "$O/cal400.log" 2>&1 || exit 1
	for c in 100 50; do
		build/charsiu_calibrate "$M" --text work/c$c -o "$O/b$c.aclip" --keep "$O/k$c" > "$O/cal$c.log" 2>&1 || { echo "calibration $c failed"; exit 1; }
		tr '\r' '\n' < "$O/cal$c.log" | grep 'tokens' | tail -1
		python3 -P tools/imatrix_sq.py $IM work/im$c.sq "$O/k$c/cal.sq"
	done
	while read -r n sq mean l; do
		G="$A CHARSIU_NPU_W4_GROUP_FIT=1 CHARSIU_NPU_INT8_LAYERS=$l"
		if [ "$sq" != - ]; then
			T=$PWD/$O/$n.aclip t=$SECONDS
			env $G CHARSIU_NPU_W4_ACLIP=$sq CHARSIU_NPU_W4_ACLIP_MEAN=$mean CHARSIU_NPU_W4_ACLIP_DUMP="$T" \
				build/charsiu_run "$M" -n 1 --temp 0 -p Hi > /dev/null 2> "$O/$n.search" || echo "$n: search failed"
			echo "SEARCH $n $((SECONDS-t)) s, table $(stat -c %s "$T" 2>/dev/null) bytes"
			G="$G CHARSIU_NPU_W4_ACLIP=$T"
		else
			case $F in *wen2.5-1.5b*|*wen2.5-1.5B*|*Qwen3-0.6B*) ;; *) continue ;; esac
		fi
		arm $n $G
		CQ_PASSES=greedy CQ_MISS_MAX=99 CQ_OUT=$O/cq$n sh tests/chat_quality.sh "$M" $G > "$O/cq$n.txt" 2>&1
		grep -E 'FAIL|MISS' "$O/cq$n.txt" | sed "s/^/CQ $n /" || true
	done <<Q
own400.D $O/k400/cal.sq 1 $D
own100.D $O/k100/cal.sq 1 $D
imh100.D work/im100.sq 0 $D
imh50.D work/im50.sq 0 $D
first7 - 0 $V,0-6:ffn_down
spread7 - 0 $V,0-0:ffn_down,4-4:ffn_down,8-8:ffn_down,12-12:ffn_down,16-16:ffn_down,20-20:ffn_down,24-24:ffn_down
Q
	rm -rf "$O"/k[0-9]* "$O"/*.aclip; exit 0
fi
if [ "${ROUND:-1}" = 4 ]; then
	# whose statistics: the model's own (with and without the mean), or a
	# published imatrix (IREPO IFILE), its head plain or with our own
	IM=work/im; curl -sfL --retry 3 -A "charsiu-ci/1.0" "https://huggingface.co/$3/resolve/main/$4" -o $IM || { echo "FAIL imatrix"; exit 1; }
	build/charsiu_calibrate "$M" -o "$O/t.aclip" --keep "$O/keep" > "$O/cal.log" 2>&1 || exit 1
	S=$O/keep/cal.sq
	python3 -P tools/imatrix_sq.py $IM work/im.sq && python3 -P tools/imatrix_sq.py $IM work/imhead.sq "$S"
	while read -r n sq mean fit chat; do
		D=$PWD/$O/$n.aclip; t=$SECONDS
		env $A $K CHARSIU_NPU_W4_GROUP_FIT=$fit CHARSIU_NPU_W4_ACLIP=$sq CHARSIU_NPU_W4_ACLIP_MEAN=$mean CHARSIU_NPU_W4_ACLIP_DUMP="$D" \
			build/charsiu_run "$M" -n 1 --temp 0 -p Hi > /dev/null 2> "$O/$n.search" || echo "$n: search failed"
		echo "SEARCH $n $((SECONDS-t)) s, table $(stat -c %s "$D" 2>/dev/null) bytes"
		G="$A $K CHARSIU_NPU_W4_GROUP_FIT=$fit CHARSIU_NPU_W4_ACLIP=$D"
		arm $n $G
		[ "$chat" = 1 ] || continue
		CQ_PASSES=greedy CQ_MISS_MAX=99 CQ_OUT=$O/cq$n sh tests/chat_quality.sh "$M" $G > "$O/cq$n.txt" 2>&1
		grep -E 'FAIL|MISS' "$O/cq$n.txt" | sed "s/^/CQ $n /" || true
	done <<Q
own $S 1 0 0
own.nomean $S 0 0 0
own.fit2 $S 1 2 1
im work/im.sq 0 0 0
im.fit2 work/im.sq 0 2 1
imhead.fit2 work/imhead.sq 0 2 1
Q
	rm -rf "$O/keep" "$O"/*.aclip; exit 0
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
