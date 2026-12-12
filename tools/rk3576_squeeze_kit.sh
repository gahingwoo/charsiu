#!/bin/bash
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# wf/r76-squeeze board kit, RK3576 (TaishanPi 3M, no fan). One boot, arms
# interleaved, every knob named in every arm, a cool gate before each run.
#
#   built on the desk:   sh tools/rk3576_squeeze_build.sh   (-> ~/Desktop/charsiu-wf/r76-squeeze-kit)
#   copied:              scp -O -r ~/Desktop/charsiu-wf/r76-squeeze-kit gahingwoo@192.168.2.58:
#   run on the board:    cd r76-squeeze-kit && sudo ./rk3576_squeeze_kit.sh > ~/r483.txt 2>&1
#
# Root is wanted for part A's hold arm (scaling_min_freq is root's unless
# etc/udev/62-charsiu-cpufreq.rules is installed) and for the debugfs clock
# read; every other part runs as a user. Without root part A says so and its
# H arm equals its G arm (the hold line count is printed, 0 = not taken).
#
# PARTS (each prints its own header; PARTS="A B C D E" picks them):
#   A  the CPU clock: G = governor as found (CHARSIU_CPU_HOLD=0) against
#      H = scaling_min_freq held at max while the NPU is open
#      (CHARSIU_CPU_HOLD=1). Qwen3-1.7B Q4_0 + table and Qwen3-0.6B Q8_0 +
#      table, 148-token prompt, -n 128, greedy, --spec 0. Exact: text equal.
#   B  fp16 KV for decode's CPU attention: K0 = CHARSIU_KV16=0 against
#      K1 = CHARSIU_KV16=1, Qwen3-1.7B + table, prompts of ~148 and ~520
#      tokens. LOSSY: the text may differ; speed is the question.
#   C  eight bit projections on the second device: U = table only
#      (CHARSIU_NPU_INT8_LAYERS empty) against X = table +
#      CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn, Qwen3-0.6B Q8_0.
#      Speed (3 reps), perplexity -n 300 on long / long2 / heldout3 (fnv64 to
#      compare with the desk's A16_W4 numbers), and tests/chat_quality.sh
#      on X (U scored 26/30 in r481).
#   D  stage tables (CHARSIU_STAGES=1), one run each: Qwen3-1.7B + table at
#      148 tokens, so the decode and prompt budgets in the notes become
#      measured. Not timed against anything.
#   E  the clock and rail as the board has them, read back (no change made).
#   F  r484's long-context repeat failure, bisected (CHARSIU_ATTN_NPU_MAX=0 so
#      the fp16 path is on as it was in r484/r487): the 1754-token prompt
#      (r484's own builder over ~/charsiu-longctx-kit/corpus.txt), -n 64,
#      -c 4400, --spec 0, Qwen3-0.6B Q8_0 + table, REPS_F (3) interleaved
#      reps of: C0 CPU only (CHARSIU_NPU=0), N1 NPU default, T1 NPU with
#      CHARSIU_THREADS=1 -t 1, A0 NPU with CHARSIU_ATTN_NPU=0 (attention on
#      the CPU in fp32: 445, 878 and 1754 all build the fp16 mirror, which
#      starts at 272 tokens), S0 NPU with CHARSIU_NPU_BATCH_PARALLEL=0 (the
#      two cores never in flight together, src/overlap.h), W1 = N1 with the
#      weight cache on, as r484 ran it (every other arm has
#      CHARSIU_NO_WCACHE=1; r484's rep 2 started 535 MB higher at 14 tokens
#      with a 774 ms first prompt against 283, so something on disk changed
#      between its reps, and the cache is what the .deb writes). Every run's
#      stderr is kept and its failure counters printed beside the hash:
#      fp16 jobs refused, rows never written, groups abandoned, the NPU
#      retired, rows that fell back. The arm whose hash repeats is the side
#      that does not vary.
#   G  (after r487: F showed only CHARSIU_ATTN_NPU=0 repeats) the fp16
#      attention itself, checked: CHARSIU_ATTN_NPU_CHECK=2 on one layer
#      (CHECK_LAYERS, default "14 0") of the 1788-token prompt, -n 1, REPS_G
#      (3) runs each. Every chunk prints: the NPU run twice on the same inputs
#      (cells that differ), the gap to a CPU emulation of the fp16 path (max,
#      rms, cells over 1e-2 of their row, the worst cell), non-finite cells,
#      and the fp32 CPU arm's gap to the same emulation (the yardstick: about
#      1e-3 of |v| on the desk). A wrong word shows as an emulation gap far
#      above the yardstick; nondeterminism as a "rep" count or as lines that
#      change between runs.
#   I  (after r492: corruption from the chunk that takes the V surface to
#      1024 positions) the unit alone, against a CPU reference, no model:
#      npu_fp16_test K N --api 3 at CHARSIU_TEST_M=80 and 148, each shape
#      in REPS_G separate processes. The attention's two shapes are the
#      values matmul (K = the V rung, N = head_dim 128) and the scores
#      matmul (K = 128, N = columns). Reading it:
#      The cause found on the desk (4c2756a's successor): the attention
#      sized its row blocks as (k / 32) * m <= 5120 with k in fp16
#      ELEMENTS, while the 5120 CBUF-entry ceiling npudev measured is in
#      bytes; past the 1024 rung a 148-row chunk asked for 9472 entries.
#      The prediction this part tests, input surface (2k/32)*m entries:
#        K=1024 m=80 -> 5120  EXACT        K=1024 m=148 -> 9472  WRONG
#        K=512 m=148 -> 4736  EXACT        K=2048 m=80  -> 10240 WRONG
#        K=128, any N, m <= 148 -> <= 1184 EXACT (the scores shape)
#      (npu_fp16_test --api is the bare unit with no guard, so a WRONG
#      cell here is the hardware answering an over-wide surface.) If the
#      table comes out that way, G with CHARSIU_ATTN_NPU_MAX=0 on the
#      fixed binary must show rep 0 and an emulation gap near 1e-6 on
#      every chunk; then the ceiling can go.
#   H  the length boundary: r484 repeated at 878 tokens (V surface rung 1024)
#      and not at 1754 (rung 2048). Prompts of about 990 and 1100 tokens
#      straddle the rung, REPS_G runs each, NPU default, -n 64: whichever
#      repeats says whether the rung is the line.
#
# Nothing here changes the governor, the NPU clock or the rail. Knobs read:
#   M17, M06 model paths; COOL_C (65) and COOL_MAX_S (240) the gate; REPS (3).
set -u
K=$(cd "$(dirname "$0")" && pwd)
RUN=$K/charsiu_run
PPL=$K/charsiu_ppl
M17=${M17:-$HOME/r454-models/Qwen3-1.7B-Q4_0.gguf}
M06=${M06:-$HOME/r461-models/Qwen3-0.6B-Q8_0.gguf}
T17=$K/Qwen3-1.7B-Q4_0.gguf.aclip
T06=$K/Qwen3-0.6B-Q8_0.gguf.aclip
COOL_C=${COOL_C:-65}
COOL_MAX_S=${COOL_MAX_S:-240}
REPS=${REPS:-3}
PARTS=${PARTS:-"I G H E F A B C D"}
REPS_G=${REPS_G:-3}
REPS_F=${REPS_F:-3}
W=${W:-$HOME/r76-squeeze-out}
mkdir -p "$W"

# the front door's RK3576 environment (charsiu --show), named in every arm
BASE="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536 CHARSIU_NO_WCACHE=1"

tz() { cat /sys/class/thermal/thermal_zone1/temp 2>/dev/null || echo 0; }
tmax() { m=0; for z in /sys/class/thermal/thermal_zone*/temp; do t=$(cat "$z" 2>/dev/null || echo 0); [ "$t" -gt "$m" ] && m=$t; done; echo $((m / 1000)); }
cool() {
	w=0
	while [ "$(tz)" -gt $((COOL_C * 1000)) ] && [ $w -lt "$COOL_MAX_S" ]; do sleep 3; w=$((w + 3)); done
	COOLW=$w
}
gov() {
	for p in /sys/devices/system/cpu/cpufreq/policy*; do
		g=$(cat $p/scaling_governor 2>/dev/null)
		t=""
		[ "$g" = ondemand ] && t=" up=$(cat /sys/devices/system/cpu/cpufreq/ondemand/up_threshold 2>/dev/null) io=$(cat /sys/devices/system/cpu/cpufreq/ondemand/io_is_busy 2>/dev/null) sdf=$(cat /sys/devices/system/cpu/cpufreq/ondemand/sampling_down_factor 2>/dev/null) rate=$(cat /sys/devices/system/cpu/cpufreq/ondemand/sampling_rate 2>/dev/null)"
		printf '%s %s min %s max %s cur %s%s; ' "${p##*/}" "$g" "$(cat $p/scaling_min_freq)" "$(cat $p/scaling_max_freq)" "$(cat $p/scaling_cur_freq)" "$t"
	done
	echo
}
# one charsiu_run: ARM LABEL MODEL PROMPTFILE N ENV...
one() {
	arm=$1; lab=$2; m=$3; pf=$4; n=$5; shift 5
	cool
	t0=$(tmax)
	env $BASE "$@" "$RUN" "$m" -n "$n" -t 4 --spec 0 --temp 0 -p "$(cat "$pf")" > "$W/o.txt" 2> "$W/e.txt"
	rc=$?
	t1=$(tmax)
	h=$(sed '/^\[load/,$d' "$W/o.txt" | sha256sum | cut -c1-8)
	s=$(grep -o 'staging [0-9]* ms\|prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' "$W/o.txt" | tr '\n' ' ')
	extra="hold=$(grep -c 'CPU clock held' "$W/e.txt") tbl=$(grep -c 'int4 steps chosen\|step table' "$W/e.txt") alt=$(grep -c 'eight bit\|INT8_LAYERS' "$W/e.txt") fellback=$(grep -o '[0-9]* rows fell back' "$W/e.txt" | head -1)"
	echo "$lab $arm rc=$rc text $h $s| cool ${COOLW}s T ${t0}->${t1}C cpu4 $(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq) | $extra"
	cp "$W/e.txt" "$W/$lab.$arm.err"
}

P148=$W/p148.txt; P520=$W/p520.txt
head -c 640 "$K/long.txt" > "$P148"
cp "$K/long.txt" "$P520"

echo "== r76-squeeze kit, $(date -u +%FT%TZ), boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), $(uname -r), uid $(id -u)"
echo "== run $(md5sum "$RUN" | cut -c1-8) ppl $(md5sum "$PPL" | cut -c1-8) m17 $(md5sum "$M17" | cut -c1-8) m06 $(md5sum "$M06" | cut -c1-8) t17 $(md5sum "$T17" | cut -c1-8) t06 $(md5sum "$T06" | cut -c1-8)"
echo "== corpora $(cd "$K" && md5sum long.txt long2.txt heldout3.txt | cut -c1-8 | tr '\n' ' ')"
echo "== governor at start: $(gov)"
echo "== cool gate thermal_zone1 < ${COOL_C} C (max wait ${COOL_MAX_S} s); now $(tmax) C max over zones"

for part in $PARTS; do
case $part in
E)
	echo "== E: NPU clock and rail as found"
	mount | grep -q debugfs || mount -t debugfs none /sys/kernel/debug 2>/dev/null
	echo "clk_rknn_dsu0 $(cat /sys/kernel/debug/clk/clk_rknn_dsu0/clk_rate 2>/dev/null || echo unreadable) parent $(cat /sys/kernel/debug/clk/clk_rknn_dsu0/clk_parent 2>/dev/null || echo ?)"
	# the vendor's 950 MHz is the firmware's NPU PVTPLL behind SCMI clock 238:
	# whether this board's BL31 even offers it decides whether that road exists
	echo "scmi_clk_npu $(cat /sys/kernel/debug/clk/scmi_clk_npu/clk_rate 2>/dev/null || echo absent) (firmware NPU clock; read only)"
	echo "aupll $(cat /sys/kernel/debug/clk/aupll/clk_rate 2>/dev/null || echo ?) gpll $(cat /sys/kernel/debug/clk/gpll/clk_rate 2>/dev/null || echo ?) cpll $(cat /sys/kernel/debug/clk/cpll/clk_rate 2>/dev/null || echo ?)"
	dmesg 2>/dev/null | grep -i "scmi" | head -3
	for r in /sys/class/regulator/regulator.*; do
		[ "$(cat $r/name 2>/dev/null)" = vdd_npu_s0 ] && echo "vdd_npu_s0 $(cat $r/microvolts 2>/dev/null) uV"
	done
	grep -h . /sys/class/devfreq/*/cur_freq 2>/dev/null | head -3 | sed 's/^/devfreq cur /'
	;;
I)
	echo "== I: npu_fp16_test --api, K x N at m = 80 and 148, $REPS_G processes a shape"
	for sh in "512 128" "1024 64" "1024 128" "2048 128" "128 464" "128 512" "128 608" "128 1024" "128 1792"; do
		for mm in 80 148; do
			for r in $(seq "$REPS_G"); do
				cool
				set -- $sh
				out=$(CHARSIU_TEST_M=$mm "$K/npu_fp16_test" "$1" "$2" --api 3 2>&1)
				echo "I K=$1 N=$2 m=$mm r$r: $(echo "$out" | grep -o 'worst |result - reference| [^ ]*\( *<== EXACT\)\?\|refused or wrote nothing' | head -1) | $(echo "$out" | grep -o '[0-9]* refused' | head -1)"
			done
		done
	done
	dmesg 2>/dev/null | grep -i "rocket\|iommu\|timed out" | tail -5
	;;
G)
	LC=${LC:-$HOME/charsiu-longctx-kit/corpus.txt}
	[ -r "$LC" ] || LC=$K/long.txt
	PF=$W/p1754.txt
	awk -v w=$((2048 * 3 / 4)) 'BEGIN{RS="[ \t\n]+"} {a[n++]=$0} END{for(i=0;i<w;i++) printf "%s ", a[i%n]; print ""}' "$LC" > "$PF"
	echo "== G: fp16 attention check, prompt $(md5sum "$PF" | cut -c1-8), layers ${CHECK_LAYERS:-14 0}, $REPS_G runs"
	for r in $(seq "$REPS_G"); do
		for L in ${CHECK_LAYERS:-14 0}; do
			cool
			t0=$(tmax)
			env $BASE CHARSIU_ATTN_NPU_MAX=0 CHARSIU_ATTN_NPU_CHECK=2 CHARSIU_ATTN_NPU_CHECK_LAYER=$L CHARSIU_NPU_W4_ACLIP="$T06" CHARSIU_KV16=0 CHARSIU_CPU_HOLD=0 CHARSIU_NPU_INT8_LAYERS= \
				"$RUN" "$M06" -f "$PF" -n 1 -t 4 -c 4400 --spec 0 --temp 0 > "$W/o.txt" 2> "$W/G.L$L.r$r.err"
			echo "G.r$r L$L rc=$? T ${t0}->$(tmax)C"
			grep 'attn check' "$W/G.L$L.r$r.err" | sed 's/^charsiu: //'
		done
	done
	;;
H)
	LC=${LC:-$HOME/charsiu-longctx-kit/corpus.txt}
	[ -r "$LC" ] || LC=$K/long.txt
	echo "== H: the rung boundary, NPU default, $REPS_G runs"
	for r in $(seq "$REPS_G"); do
		for wds in 870 965; do
			PF=$W/pw$wds.txt
			awk -v w=$wds 'BEGIN{RS="[ \t\n]+"} {a[n++]=$0} END{for(i=0;i<w;i++) printf "%s ", a[i%n]; print ""}' "$LC" > "$PF"
			cool
			t0=$(tmax)
			env $BASE CHARSIU_ATTN_NPU_MAX=0 CHARSIU_NPU_W4_ACLIP="$T06" CHARSIU_KV16=0 CHARSIU_CPU_HOLD=0 CHARSIU_NPU_INT8_LAYERS= \
				"$RUN" "$M06" -f "$PF" -n 64 -t 4 -c 4400 --spec 0 --temp 0 > "$W/o.txt" 2> "$W/H.w$wds.r$r.err"
			echo "H.r$r words$wds rc=$? text $(sed '/^\[load/,$d' "$W/o.txt" | sha256sum | cut -c1-8) $(grep -o 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' "$W/o.txt" | tr '\n' ' ')| T ${t0}->$(tmax)C | $(grep -o 'V surface ladder[^)]*)' "$W/H.w$wds.r$r.err" | head -1)"
		done
	done
	;;
F)
	LC=${LC:-$HOME/charsiu-longctx-kit/corpus.txt}
	[ -r "$LC" ] || LC=$K/long.txt
	PF=$W/p1754.txt
	awk -v w=$((2048 * 3 / 4)) 'BEGIN{RS="[ \t\n]+"} {a[n++]=$0} END{for(i=0;i<w;i++) printf "%s ", a[i%n]; print ""}' "$LC" > "$PF"
	echo "== F: r484 repeat failure, prompt $(md5sum "$PF" | cut -c1-8) from $LC, $REPS_F reps"
	for r in $(seq "$REPS_F"); do
		for a in C0 N1 W1 T1 A0 S0; do
			case $a in
			C0) e="CHARSIU_NPU=0"; t=4 ;;
			N1) e="CHARSIU_NPU=1"; t=4 ;;
			W1) e="CHARSIU_NPU=1 CHARSIU_NO_WCACHE=0"; t=4 ;;
			T1) e="CHARSIU_NPU=1 CHARSIU_THREADS=1"; t=1 ;;
			A0) e="CHARSIU_NPU=1 CHARSIU_ATTN_NPU=0"; t=4 ;;
			S0) e="CHARSIU_NPU=1 CHARSIU_NPU_BATCH_PARALLEL=0"; t=4 ;;
			esac
			cool
			t0=$(tmax)
			env $BASE CHARSIU_ATTN_NPU_MAX=0 $e CHARSIU_NPU_W4_ACLIP="$T06" CHARSIU_KV16=0 CHARSIU_CPU_HOLD=0 CHARSIU_NPU_INT8_LAYERS= \
				"$RUN" "$M06" -f "$PF" -n 64 -t $t -c 4400 --spec 0 --temp 0 > "$W/o.txt" 2> "$W/F.$a.r$r.err"
			rc=$?
			E2=$W/F.$a.r$r.err
			echo "F.r$r $a rc=$rc text $(sed '/^\[load/,$d' "$W/o.txt" | sha256sum | cut -c1-8) $(grep -o 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' "$W/o.txt" | tr '\n' ' ')| T ${t0}->$(tmax)C | refused $(grep -o '[0-9]* refused' "$E2" | tr '\n' ',') neverwritten $(grep -c 'WERE NEVER WRITTEN' "$E2") abandoned $(grep -c 'never waited on' "$E2") retired $(grep -c 'stopped answering\|already retired\|runs on the CPU' "$E2") slow $(grep -c 'NPU is SLOW' "$E2") timeout $(grep -ci 'timed out\|time out' "$E2")"
			cp "$W/o.txt" "$W/F.$a.r$r.out"
		done
	done
	dmesg 2>/dev/null | grep -i "rocket\|iommu\|timed out" | tail -5
	;;
A)
	echo "== A: CPU clock hold, G (CHARSIU_CPU_HOLD=0) vs H (=1), interleaved, $REPS reps"
	for r in $(seq "$REPS"); do
		for a in G H; do
			[ $a = G ] && v=0 || v=1
			one $a "A.1.7B.r$r" "$M17" "$P148" 128 CHARSIU_CPU_HOLD=$v CHARSIU_NPU_W4_ACLIP="$T17" CHARSIU_KV16=0 CHARSIU_NPU_INT8_LAYERS=
			one $a "A.0.6B.r$r" "$M06" "$P148" 128 CHARSIU_CPU_HOLD=$v CHARSIU_NPU_W4_ACLIP="$T06" CHARSIU_KV16=0 CHARSIU_NPU_INT8_LAYERS=
		done
	done
	echo "governor after A: $(gov)"
	;;
B)
	echo "== B: KV16, K0 (CHARSIU_KV16=0) vs K1 (=1), Qwen3-1.7B + table, $REPS reps"
	for r in $(seq "$REPS"); do
		for pl in 148 520; do
			for a in K0 K1; do
				[ $a = K0 ] && v=0 || v=1
				[ $pl = 148 ] && pf=$P148 || pf=$P520
				one $a "B.p$pl.r$r" "$M17" "$pf" 128 CHARSIU_KV16=$v CHARSIU_CPU_HOLD=0 CHARSIU_NPU_W4_ACLIP="$T17" CHARSIU_NPU_INT8_LAYERS=
			done
		done
	done
	;;
C)
	MIX="0-6:ffn_down,14-27:attn"
	echo "== C: Qwen3-0.6B Q8_0 + table, U (CHARSIU_NPU_INT8_LAYERS=) vs X (=$MIX)"
	for r in $(seq "$REPS"); do
		one U "C.speed.r$r" "$M06" "$P148" 128 CHARSIU_NPU_INT8_LAYERS= CHARSIU_NPU_W4_ACLIP="$T06" CHARSIU_CPU_HOLD=0 CHARSIU_KV16=0
		one X "C.speed.r$r" "$M06" "$P148" 128 CHARSIU_NPU_INT8_LAYERS="$MIX" CHARSIU_NPU_W4_ACLIP="$T06" CHARSIU_CPU_HOLD=0 CHARSIU_KV16=0
	done
	for c in long long2 heldout3; do
		for a in U X; do
			[ $a = U ] && L= || L=$MIX
			cool
			echo "C.ppl $c $a $(env $BASE CHARSIU_NPU_INT8_LAYERS="$L" CHARSIU_NPU_W4_ACLIP="$T06" CHARSIU_CPU_HOLD=0 "$PPL" "$M06" "$K/$c.txt" -n 300 2>&1 | grep -oE 'fnv64 [0-9a-f]+|^ppl [0-9.]+|[0-9]+ rows fell back' | tr '\n' ' ') T $(tmax)C"
		done
	done
	echo "== C.chat: tests/chat_quality.sh on X (greedy + sampled, 128 tokens)"
	cool
	CHARSIU_RUN=$RUN CQ_OUT=$W/cq-X sh "$K/chat_quality.sh" "$M06" $BASE CHARSIU_NPU_INT8_LAYERS="$MIX" CHARSIU_NPU_W4_ACLIP="$T06" 2>&1 | tail -25
	;;
D)
	echo "== D: stage tables, Qwen3-1.7B + table, 148-token prompt, -n 64 (CHARSIU_STAGES=1)"
	one S "D.1.7B" "$M17" "$P148" 64 CHARSIU_STAGES=1 CHARSIU_NPU_W4_ACLIP="$T17" CHARSIU_CPU_HOLD=0 CHARSIU_KV16=0 CHARSIU_NPU_INT8_LAYERS=
	sed -n '/batched stages/,/^charsiu NPU: weights are/p;/us a call =/p;/DECODE hardware path/p' "$W/D.1.7B.S.err"
	;;
esac
done
echo "== governor at end: $(gov)"
echo "== r76-squeeze kit done, $(tmax) C"
