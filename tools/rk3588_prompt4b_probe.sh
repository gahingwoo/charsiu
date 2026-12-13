#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The Qwen3-4B W4A8 PROMPT on the RK3588 (TaishanPi 4M): 512 tokens took
# 4.2-4.3 s in r519 against open_rknpu2_lm_infer's ~2.68 s. One boot, nothing
# else on the NPU.
#
#   ./run-prompt4b.sh Q4BKIT MODEL [REPS] 2>&1 | tee p4b.txt
#
# Q4BKIT is the r503 kit directory (p512.txt, wiki.test.raw and the .aclip);
# MODEL is Qwen3-4B-Q8_0.gguf; charsiu_run, charsiu_ppl and rk3588_w4_probe
# come from this directory. Every arm sets CHARSIU_NPU_ASPLIT=0 (the outlier
# split, on by default for a model not in model_defaults, as r519 did) except
# the one named asplit.
#
#   B  int4 jobs past 128 rows, on the silicon, cell by cell against the CPU
#      (weights in [-4, 3], --wdist q3, so no case is refused for int16):
#      rk3588_w4_probe at 64 tokens (today's job) and 128 tokens (256 nibble
#      rows) at cube heights 1, 2, 8 and 32, and 256 tokens at 8 and 32, on
#      two shapes. r448 saw int8 above 128 rows come out as garbage in the
#      width layout; the simulator cannot see it. A height is "ok" when both
#      shapes PASS at 128 tokens.
#   C  prompt timing, REPS interleaved, -n 16: base | nojoin
#      (CHARSIU_NPU3588_JOIN=0: silu * up as its own pass again; exact) |
#      t128hH (128 tokens a job, height H, for each ok H, at most three) |
#      best (the first ok H with 1024-position key blocks). base, nojoin and
#      every t128 arm must print the same text hash. (r526 already timed
#      LATTN_MIN 512/256: no gain; and the outlier split: -13..-40%.)
#   D  the prompt's batched stage table (CHARSIU_STAGES=1): base and the
#      first ok t128 arm.
#   E  (PPL=1, the default) WikiText-2, 32 x 512 windows, --batch: base and
#      best (128-token jobs are exact: the same fnv64 as base, or a bug).
#
# A wait that times out turns the NPU off for that process ("failed on core"
# or "timed out"); this script then STOPS. A reboot is the user's call.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
QK=${1:?usage: run-prompt4b.sh Q4BKIT MODEL [REPS]}
MF=${2:?usage: run-prompt4b.sh Q4BKIT MODEL [REPS]}
REPS=${3:-2}
PPL=${PPL:-1}
RUN=$HERE/charsiu_run
PPLB=$HERE/charsiu_ppl
PROBE=$HERE/rk3588_w4_probe
M=Qwen3-4B-Q8_0
for f in "$MF" "$QK/$M.gguf.aclip" "$QK/p512.txt" "$RUN" "$PPLB" "$PROBE"; do
	[ -f "$f" ] || { echo "missing $f"; exit 2; }
done

W4="CHARSIU_NO_WCACHE=1 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 \
CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024 \
CHARSIU_NPU_W4_ACLIP=$QK/$M.gguf.aclip CHARSIU_NPU_W4_GROUP_TAIL=1 \
CHARSIU_NPU_INT8_LAYERS=1:ffn_down"
arm_env() { # ARM
	case $1 in
	base)    echo "$W4 CHARSIU_NPU_ASPLIT=0" ;;
	nojoin)  echo "$W4 CHARSIU_NPU_ASPLIT=0 CHARSIU_NPU3588_JOIN=0" ;;
	asplit)  echo "$W4" ;;
	lmin512) echo "$W4 CHARSIU_NPU_ASPLIT=0 CHARSIU_NPU3588_LATTN_MIN=512" ;;
	lmin256) echo "$W4 CHARSIU_NPU_ASPLIT=0 CHARSIU_NPU3588_LATTN_MIN=256" ;;
	t128h*)  echo "$W4 CHARSIU_NPU_ASPLIT=0 CHARSIU_NPU3588_W4_TOKENS=128 CHARSIU_NPU3588_W4_HH=${1#t128h}" ;;
	best)    echo "$W4 CHARSIU_NPU_ASPLIT=0 CHARSIU_NPU3588_W4_TOKENS=128 CHARSIU_NPU3588_W4_HH=$BEST_H CHARSIU_NPU3588_LATTN_KB=1024" ;;
	esac
}

dead() { # FILE
	if grep -q "failed on core\|timed out\|attention failed" "$1"; then
		echo "STOP: an NPU job failed in $1:"
		grep "failed on core\|timed out\|attention failed" "$1" | head -3
		echo "the NPU is off for that process; nothing else is run. Reboot is the user's call."
		exit 3
	fi
}

temps() {
	t=""
	for z in /sys/class/thermal/thermal_zone*/temp; do
		[ -r "$z" ] && t="$t $(( $(cat "$z") / 1000 ))"
	done
	echo "# temps C:$t  memavail $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MB"
}

run() { # ARM TAG [VAR=VALUE ...]
	a=$1 tag=$2
	shift 2
	# shellcheck disable=SC2046
	env $(arm_env "$a") "$@" "$RUN" "$MF" -n 16 -c 4096 -t 4 --spec 0 --ignore-eos \
		-f "$QK/p512.txt" > "o-$tag.txt" 2> "e-$tag.txt"
	dead "e-$tag.txt"
	h=$(sed '/^\[load /,$d' "o-$tag.txt" | sha256sum | cut -c1-16)
	l=$(grep -o 'prompt [0-9]* tok in [0-9]* ms\|gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s\|peak [0-9]* MB' "o-$tag.txt" | tr '\n' ' ')
	echo "$tag $h $l"
	grep -o "long-prompt attention (LATTN.*layer calls, [0-9]* rows" "e-$tag.txt" | sed 's/^/#   /'
}

echo "# run-prompt4b $(sha256sum "$RUN" | cut -c1-12) charsiu_run ($("$RUN" --version 2>&1 | head -1)), $(date -u +%FT%TZ) $(uname -r) boot $(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "# governors: $(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
	[ "$(cat "$g")" = performance ] && continue
	if [ -w "$g" ]; then echo performance > "$g"; else echo "# WARN: $g is $(cat "$g") and not writable"; fi
done
echo "# npu devfreq: $(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null) cur, $(cat /sys/class/devfreq/fdab0000.npu/min_freq 2>/dev/null) min"
echo "# other NPU users: $(pgrep -a 'charsiu|rknn' | grep -v run-prompt4b || echo none)"
temps

echo "## B: int4 jobs past 128 rows (rk3588_w4_probe, 3 cores, DATA_REUSE on)"
OKH=""
for hh in 1 2 8 32; do
	both=1
	for shape in "1024 4096" "3072 2560"; do
		set -- $shape
		for m in 64 128 256; do
			[ "$m" = 256 ] && [ "$hh" -lt 8 ] && continue
			[ "$m" = 64 ] && [ "$hh" != 1 ] && continue
			out=$("$PROBE" --k "$1" --n "$2" --m "$m" --hh "$hh" --cores 3 --reuse 1 --reps 20 --wdist q3 2>&1)
			line=$(echo "$out" | grep "^w4probe" | tail -1)
			echo "${line:-$out}" | cut -c1-260
			case $out in *"timed out"*|*"submit failed"*)
				echo "STOP: the probe's job did not finish; nothing else is run. Reboot is the user's call."
				exit 3 ;;
			esac
			if [ "$m" = 128 ]; then
				case $line in *PASS*) ;; *) both=0 ;; esac
			fi
		done
	done
	[ "$both" = 1 ] && OKH="$OKH $hh"
done
echo "# heights exact at 128 tokens:${OKH:- none}"
BEST_H=$(echo $OKH | cut -d' ' -f1)
T128=""
for hh in $OKH; do
	[ "$(echo $T128 | wc -w)" -lt 3 ] && T128="$T128 t128h$hh"
done
temps

echo "## C: prompt timing, $REPS reps interleaved (-n 16)"
ARMS="base nojoin$T128"
[ -n "$BEST_H" ] && ARMS="$ARMS best"
echo "# arms: $ARMS"
for rep in $(seq "$REPS"); do
	for a in $ARMS; do
		run "$a" "C$rep-$a"
	done
	temps
done

echo "## D: the prompt's batched stage table (CHARSIU_STAGES=1)"
for a in base nojoin ${T128%% *}; do
	[ -n "$a" ] || continue
	run "$a" "D-$a" CHARSIU_STAGES=1 CHARSIU_NPU3588_PROF=1
	echo "### D-$a"
	awk '/^charsiu batched stages:/ {f=1} f' "e-D-$a.txt" | sed -n '1,16p'
done
temps

if [ "$PPL" = 1 ]; then
	echo "## E: WikiText-2, 32 x 512 windows, --batch"
	for a in base best; do
		[ "$a" = best ] && [ -z "$BEST_H" ] && continue
		# shellcheck disable=SC2046
		env $(arm_env "$a") "$PPLB" "$MF" "$QK/wiki.test.raw" -c 512 --prefix 257 \
			--windows 32 --batch > "p-$a.txt" 2>&1
		dead "p-$a.txt"
		echo "E $a $(grep -o 'fnv64 [0-9a-f]*\|ppl [0-9.]*  over' "p-$a.txt" | tail -2 | tr '\n' ' ')"
	done
fi
echo "# done $(date -u +%FT%TZ)"
