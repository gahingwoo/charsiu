#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# THE ZOO SWEEP: the installed charsiu, its defaults, on every family we list.
#
#   sh run-zoo-sweep.sh MODELDIR [REPS] 2>&1 | tee zoo-$(hostname).txt
#
# For the requirement that a model we do not compare against the vendor must
# still not be absurdly slow or broken next to the ones we do: one table, one
# board, every family, outliers visible.
#
# For each zoo row in ZOO (default below; any `charsiu-get` name works):
#   1. download it into MODELDIR with the installed charsiu-get (needs the
#      network; a file already there is kept, and a model that would leave
#      less than FREE_MB free is skipped and says so). charsiu-get also fetches
#      the published int4 step table for the six files that have one.
#   2. FIRST LOAD, timed by the wall clock: a 1-token run on the installed
#      defaults. On an RK3576 a model with no published table makes its own
#      here, once (charsiu_calibrate); the column says which steps ran.
#   3. REPS runs (default 2) on the installed defaults, `charsiu --show`'s
#      environment and flags exactly, plus -n 128 --ignore-eos and the first
#      540 bytes of long.txt as a completion prompt (~120-150 tokens; the
#      table prints the real count): load, staging, prompt ms, decode tok/s,
#      peak MB. The best decode of the reps is NOT taken -- both are printed.
#   4. the CPU-only rate: the same run with every CHARSIU_NPU* setting
#      removed and CHARSIU_NPU=0 (the plain gguf path, same threads), so
#      "slower than the CPU" shows as a ratio below 1.
#   5. a chat sanity check: tests/chat_quality.sh on five of its prompts
#      (CQ_ONLY, greedy), on the installed defaults.
#
# Then one table, a row a model, and a FLAGS column: NPU<CPU (the NPU arm
# decodes slower than the CPU-only arm), CHAT-FAIL, and SLOW: decode times
# billions of weights under half the best row's, i.e. slow for its size.
#
# Knobs (environment):
#   ZOO        zoo names (default: the six below; phi3.5 only when it fits)
#   CQ_ONLY    chat prompts (default "hi cap_france add water colors")
#   FREE_MB    keep this much free on MODELDIR's filesystem (default 1024)
#   CPU=0      skip the CPU-only arm;  CHAT=0  skip the chat check
#   CHARSIU    the front door (default: charsiu on PATH, then /usr/bin/charsiu)
#
# It drives the NPU one process at a time and stops if a job fails on a
# core ("failed on core"): reboot the board before going on.
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
MD=${1:?usage: run-zoo-sweep.sh MODELDIR [REPS]}
REPS=${2:-2}
ZOO=${ZOO:-"qwen3-0.6b-q8 qwen3-1.7b-q8 llama3.2-1b-q8 gemma3-1b-q4 smollm2-1.7b-q4 phi3.5-mini-q4"}
CQ_ONLY=${CQ_ONLY:-"hi cap_france add water colors"}
FREE_MB=${FREE_MB:-1024}
CPU=${CPU:-1}
CHAT=${CHAT:-1}
N=128
mkdir -p "$MD" || exit 2
MD=$(cd "$MD" && pwd)
OUT=$PWD/zoo-sweep.$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT" || exit 2

FRONT=${CHARSIU:-$(command -v charsiu 2>/dev/null || echo /usr/bin/charsiu)}
GET=$(command -v charsiu-get 2>/dev/null || echo /opt/charsiu/charsiu-get)
RUNNER=$(command -v charsiu-runner 2>/dev/null || echo /opt/charsiu/charsiu-runner)
[ -x "$RUNNER" ] || RUNNER=$(dirname "$FRONT")/charsiu-runner
[ -x "$GET" ] || { echo "no charsiu-get ($GET)"; exit 2; }
[ -x "$RUNNER" ] || { echo "no charsiu-runner ($RUNNER)"; exit 2; }
for f in chat_quality.sh chat_quality.py chat_quality.txt long.txt; do
	[ -r "$KIT/$f" ] || { echo "no $KIT/$f (the kit is this script plus those four)"; exit 2; }
done
PROMPT=$(head -c 540 "$KIT/long.txt")

dead() { # FILE: did the NPU turn itself off in this run?
	if grep -q "failed on core" "$1" 2>/dev/null; then
		echo "STOP: an NPU job failed in $1:"
		grep "failed on core" "$1"
		echo "nothing else is run; reboot the board before using the NPU again."
		exit 3
	fi
}
temps() {
	t=""
	for z in /sys/class/thermal/thermal_zone*/temp; do
		[ -r "$z" ] && t="$t $(( $(cat "$z") / 1000 ))"
	done
	echo "#   temps C:$t"
}
# one number out of charsiu_run's summary line
field() { # FILE PATTERN(sed -n regex with one group)
	sed -n "s/.*$2.*/\\1/p" "$1" | tail -1
}

SOC=unknown
for c in /sys/bus/platform/drivers/rocket/*/of_node/compatible; do
	[ -r "$c" ] && SOC=$(tr '\0' '\n' < "$c" | sed -n 's/^rockchip,\(rk35[0-9]*\)-rknn-core$/\1/p' | head -1) && break
done
echo "# zoo sweep $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id) soc $SOC"
echo "# charsiu $("$FRONT" --version 2>&1 | head -1), charsiu-runner $RUNNER"
echo "# models $MD, $REPS reps, -n $N, logs $OUT"
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ -e "$g" ] || continue
	[ "$(cat "$g" 2>/dev/null)" = performance ] && continue
	if [ -w "$g" ]; then echo performance > "$g"; else echo "# WARN: $g is $(cat "$g") and not writable: the CPU arm runs under it"; fi
done
echo "# other NPU users: $(pgrep -a 'charsiu_run|charsiu_serve|rknn' || echo none)"
temps

ROWS=$OUT/rows.txt
: > "$ROWS"
for name in $ZOO; do
	echo "## $name"
	# the zoo rows live in charsiu-get itself: name|repo|file|MB|note
	file=$(sed -n "s/^$name|[^|]*|\([^|]*\)|.*/\1/p" "$GET" | head -1)
	[ -n "$file" ] || { echo "#   $name is not a zoo row of $GET; skipped"; echo "$name - skip:not-in-zoo" >> "$ROWS"; continue; }
	mb=$(sed -n "s/^$name|[^|]*|[^|]*|\([0-9]*\)|.*/\1/p" "$GET" | head -1)
	if [ ! -f "$MD/$file" ]; then
		free=$(df -Pm "$MD" | awk 'NR==2 {print $4}')
		if [ -n "$mb" ] && [ "$free" -lt $(( mb + FREE_MB )) ]; then
			echo "#   $file needs ${mb} MB and $free MB is free (keeping $FREE_MB): skipped"
			echo "$name $file skip:disk" >> "$ROWS"
			continue
		fi
		CHARSIU_MODELS_DIR=$MD "$GET" "$name" > "$OUT/get-$name.txt" 2>&1 \
			|| { echo "#   download failed: $(tail -1 "$OUT/get-$name.txt")"; echo "$name $file skip:download" >> "$ROWS"; continue; }
	fi
	M=$MD/$file
	[ -f "$M" ] || { echo "$name $file skip:missing" >> "$ROWS"; continue; }
	echo "#   $file $(( $(wc -c < "$M") / 1048576 )) MB, step table beside it: $([ -f "$M.aclip" ] && echo yes || echo no)"

	# the installed defaults for this model, as the front door would run it
	show=$(CHARSIU_MODEL=$M "$RUNNER" --show -p x 2>"$OUT/show-$name.err")
	if [ -z "$show" ]; then
		echo "#   charsiu-runner --show printed nothing: $(tail -1 "$OUT/show-$name.err")"
		echo "$name $file skip:no-defaults" >> "$ROWS"
		continue
	fi
	E=$(printf '%s\n' "$show" | sed -n '1s/^env//; 1s/ \\$//p')
	set -- $(printf '%s\n' "$show" | sed -n '2p')
	RUN=$1; shift 2           # the binary, then the model
	FLAGS=""
	while [ $# -gt 0 ]; do
		case "$1" in
		-c|-t) FLAGS="$FLAGS $1 $2"; shift 2 ;;
		-p) shift 2 ;;
		*) FLAGS="$FLAGS $1"; shift ;;
		esac
	done
	echo "#   defaults: env$E $RUN MODEL$FLAGS"
	# shellcheck disable=SC2086
	CPUE=$(for kv in $E; do case "$kv" in CHARSIU_NPU*) ;; *) printf ' %s' "$kv" ;; esac; done)

	# first load: what a user meets, calibration included
	t0=$(date +%s)
	# shellcheck disable=SC2086
	env $E "$RUN" "$M" $FLAGS -n 1 -p "Hello" > "$OUT/first-$name.out" 2> "$OUT/first-$name.err"
	rc=$?
	first=$(( $(date +%s) - t0 ))
	dead "$OUT/first-$name.err"
	steps=$(grep -o "int4 steps[^;(]*\|rk3588 int[48] weights[^:;]*\|calibrating int4 steps[^:]*\|int4 calibration did not finish" "$OUT/first-$name.err" | head -2 | tr '\n' ' ')
	cal=$(sed -n 's/.*int4 steps calibrated in \([0-9.]*\) s.*/\1/p' "$OUT/first-$name.err" | tail -1)
	echo "#   first load ${first} s (rc $rc)${cal:+, calibration $cal s}: ${steps:-no int4 step line}"

	for rep in $(seq "$REPS"); do
		# shellcheck disable=SC2086
		env $E "$RUN" "$M" $FLAGS -n $N --ignore-eos -p "$PROMPT" \
			> "$OUT/npu-$name-$rep.out" 2> "$OUT/npu-$name-$rep.err"
		dead "$OUT/npu-$name-$rep.err"
		o=$OUT/npu-$name-$rep.out
		echo "#   rep $rep: $(grep -o '\[load .*\]' "$o" | tail -1)"
	done
	cpu_tok=-
	if [ "$CPU" = 1 ]; then
		# shellcheck disable=SC2086
		env $CPUE CHARSIU_NPU=0 "$RUN" "$M" $FLAGS -n $N --ignore-eos -p "$PROMPT" \
			> "$OUT/cpu-$name.out" 2> "$OUT/cpu-$name.err"
		echo "#   cpu: $(grep -o '\[load .*\]' "$OUT/cpu-$name.out" | tail -1)"
		cpu_tok=$(field "$OUT/cpu-$name.out" 'gen [0-9]* tok in [0-9]* ms, \([0-9.]*\) tok\/s')
	fi
	chat=-
	if [ "$CHAT" = 1 ]; then
		# shellcheck disable=SC2086
		CHARSIU_RUN=$RUN CQ_ONLY=$CQ_ONLY CQ_PASSES=greedy CQ_MISS_MAX=1 \
			CQ_OUT=$OUT/cq-$name.d sh "$KIT/chat_quality.sh" "$M" $E \
			> "$OUT/cq-$name.txt" 2>&1
		crc=$?
		for f in "$OUT/cq-$name.d"/*.err; do dead "$f"; done
		chat=$(sed -n 's/^chat_quality: \([0-9]*\/[0-9]*\) passed, \([0-9]*\) broken.*/\1,\2broken/p' "$OUT/cq-$name.txt")
		[ $crc -eq 0 ] && chat="${chat:-?} PASS" || chat="${chat:-?} FAIL"
		grep '^FAIL\|^MISS' "$OUT/cq-$name.txt" | sed 's/^/#   /'
	fi
	temps

	# the row: worst rep for decode, both shown
	o1=$OUT/npu-$name-1.out
	load=$(field "$o1" '\[load \([0-9]*\) ms')
	stg=$(field "$o1" 'staging \([0-9]*\) ms')
	ptok=$(field "$o1" 'prompt \([0-9]*\) tok')
	pms=$(field "$o1" 'prompt [0-9]* tok in \([0-9]*\) ms')
	peak=$(field "$o1" 'peak \([0-9]*\) MB')
	dec=$(for rep in $(seq "$REPS"); do field "$OUT/npu-$name-$rep.out" 'gen [0-9]* tok in [0-9]* ms, \([0-9.]*\) tok\/s'; done | tr '\n' '/' | sed 's/\/$//')
	# billions of weights, from the file's size and its format (Q8_0 is
	# 34 bytes a 32, Q4_0 18): what decode has to read, whatever the file
	case "$file" in
	*Q8_0*) bpw=1.0625 ;; *Q4_0*) bpw=0.5625 ;; *Q4_1*) bpw=0.625 ;;
	*[Ff]16*) bpw=2 ;; *) bpw=1 ;;
	esac
	gb=$(awk -v b="$(wc -c < "$M")" -v w="$bpw" 'BEGIN { printf "%.2f", b / w / 1e9 }')
	printf '%s %s %s %s %s %s %s %s %s %s %s %s %s\n' "$name" "$file" "$gb" "$first" "${cal:--}" \
		"${load:--}" "${stg:-0}" "${ptok:--}" "${pms:--}" "${dec:--}" "$cpu_tok" "${peak:--}" "$chat" >> "$ROWS"
done

echo
echo "## table (Gw: billions of weights; decode: every rep; x cpu: the slowest rep over the CPU-only rate;"
echo "##        tok*Gw: the slowest decode times Gw, a speed with the model's size taken out)"
awk '
function minof(s,  a, n, i, m) { n = split(s, a, "/"); m = a[1] + 0; for (i = 2; i <= n; i++) if (a[i] + 0 < m) m = a[i] + 0; return m }
$3 ~ /^skip/ || $2 == "-" { skip[++ns] = $0; next }
{ r[++n] = $0; d = minof($10); s = d * $3; sz[n] = s; if (s > best) best = s }
END {
	printf "%-16s %6s %6s %6s %7s %7s %5s %7s %-13s %6s %6s %7s %6s  %s\n", "model", "Gw", "first", "calib", "load", "stage", "ptok", "ptok_ms", "decode", "cpu", "x cpu", "tok*Gw", "peakMB", "chat / FLAGS"
	for (i = 1; i <= n; i++) {
		split(r[i], f, " ")
		d = minof(f[10]); x = (f[11] + 0 > 0) ? d / f[11] : 0
		flags = ""
		if (f[11] + 0 > 0 && x < 1.0) flags = flags " NPU<CPU"
		if (best > 0 && sz[i] < best / 2) flags = flags " SLOW(<half-best)"
		if (f[13] " " f[14] ~ /FAIL/) flags = flags " CHAT-FAIL"
		chat = f[13]; if (f[14] != "") chat = chat " " f[14]
		printf "%-16s %6s %6s %6s %7s %7s %5s %7s %-13s %6s %6s %7.1f %6s  %s%s\n", f[1], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], (x > 0 ? sprintf("%.2f", x) : "-"), sz[i], f[12], chat, flags
	}
	for (i = 1; i <= ns; i++) { split(skip[i], f, " "); printf "%-16s %s\n", f[1], f[3] }
}' "$ROWS"
echo
echo "# raw rows: $ROWS; every run: $OUT"
