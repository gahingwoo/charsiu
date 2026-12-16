#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The RK3588 first-day checks, steps 0 to 3, on the board, in order, stopping
# at the first failure. Installed into the kit as run-day-one.sh (make
# rk3588-kit), next to the static binaries it runs.
#
#   ./run-day-one.sh MODEL [CORPUS]
#
# MODEL is Qwen3-0.6B-Q4_0.gguf (md5 45f23a28...); the desk hash below belongs
# to that file and to long.txt, so either one being another file stops the
# run before anything is compared. CORPUS defaults to the kit's long.txt.
#
# HASH THE TEXT, NOT THE TIMINGS: step 3 compares the "logits fnv64" value
# only. AND A REFUSED CALL IS NOT A PASS: a call the backend refuses falls
# back to the CPU and computes the CPU's bits, so every NPU arm must also
# report calls > 0, 0 refused to the CPU and not "OFF after a failure".
#
# Every output goes to a log directory beside the script, one file a command.
set -u
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"

KIT=$(cd "$(dirname "$0")" && pwd)
MODEL=${1:?usage: run-day-one.sh MODEL [CORPUS]}
CORPUS=${2:-$KIT/long.txt}
WANT=9363d6e93c06e3ac        # the board CPU arm, Linux and Windows alike (f0073e7c9771faf8 was the desk simulator)
MODEL_MD5=45f23a28           # Qwen3-0.6B-Q4_0.gguf
CORPUS_SHA=$(sed -n 's/^\([0-9a-f]*\)  long.txt$/\1/p' "$KIT/SHA256SUMS" 2>/dev/null)
DESK_CALLS=12411             # token loop, -n 64, simulated on the desk
DESK_BATCH_CALLS=197         # --batch
LOG=$KIT/log-$(date +%Y%m%d-%H%M%S)
mkdir -p "$LOG" || exit 2

say()  { printf '%s\n' "$*" | tee -a "$LOG/summary.txt"; }
stop() { say "STOP at $1: $2"; say "logs: $LOG"; exit 1; }

# Nothing from the shell's environment reaches an arm except what each
# command names: a stray CHARSIU_* from a profile would change the arm.
for v in $(env | sed -n 's/^\(CHARSIU_[A-Z0-9_]*\)=.*/\1/p'); do
	[ "$v" = CHARSIU_SOC ] && continue
	say "note: unsetting $v from the environment"
	unset "$v"
done
[ -n "${CHARSIU_SOC:-}" ] &&
	say "note: CHARSIU_SOC=$CHARSIU_SOC overrides the SoC reading (the doc: only once the DT is understood)"

# ---- 0. the kit, the inputs, the board ---------------------------------
say "== 0. the kit, the inputs and the board"
(cd "$KIT" && sha256sum -c SHA256SUMS) > "$LOG/0-sha256.txt" 2>&1 ||
	stop 0 "the kit does not match its SHA256SUMS (see 0-sha256.txt)"
[ -r "$MODEL" ] || stop 0 "no model at $MODEL"
m=$(md5sum "$MODEL" | cut -c1-8)
[ "$m" = "$MODEL_MD5" ] || stop 0 "model md5 $m, not $MODEL_MD5: the desk hash belongs to another file"
c=$(sha256sum "$CORPUS" | cut -d' ' -f1)
[ -n "$CORPUS_SHA" ] && [ "$c" != "$CORPUS_SHA" ] &&
	stop 0 "corpus $CORPUS is not the kit's long.txt"
say "  model md5 $m..., corpus sha256 $(echo "$c" | cut -c1-12)..."

n=$(ls /dev/accel/accel* 2>/dev/null | wc -l)
[ "$n" -ge 1 ] || stop 0 "no /dev/accel/accel*: rocket is not loaded or did not probe"
cores=$(ls -d /sys/bus/platform/drivers/rocket/*.npu 2>/dev/null | wc -l)
[ "$cores" -eq 3 ] || say "  WARN: rocket has $cores core(s) bound, an RK3588 has 3"
say "  rocket cores bound: $cores (mainline registers one accel node for all of them)"
say "  $n accel node(s): $(ls /dev/accel/ | tr '\n' ' ')"
dmesg 2>/dev/null | grep -i -E 'rocket|rknn' > "$LOG/0-dmesg.txt"
grep -qi 'fault' "$LOG/0-dmesg.txt" && say "  WARN: dmesg has a fault line next to rocket (0-dmesg.txt)"

# the SoC as src/device.c reads it: a core bound to rocket, then the machine
soc=
for f in /sys/bus/platform/drivers/rocket/*/of_node/compatible; do
	[ -r "$f" ] || continue
	soc=$(tr '\0' '\n' < "$f" | sed -n 's/^rockchip,\(rk35[0-9]*\)-rknn-core$/\1/p' | head -1)
	say "  rocket core: $(tr '\0' ' ' < "$f")($f)"
	break
done
if [ -z "$soc" ] && [ -r /proc/device-tree/compatible ]; then
	tr '\0' '\n' < /proc/device-tree/compatible | grep -qx 'rockchip,rk3588s\{0,1\}' && soc=rk3588
	say "  machine: $(tr '\0' ' ' < /proc/device-tree/compatible)"
fi
[ -n "${CHARSIU_SOC:-}" ] && soc=$CHARSIU_SOC
[ "$soc" = rk3588 ] || stop 0 "the SoC reads as '${soc:-unknown}', not rk3588: the guard keeps the NPU closed"
"$KIT/charsiu-doctor" > "$LOG/0-doctor.txt" 2>&1
grep -q 'the SoC is an RK3588' "$LOG/0-doctor.txt" ||
	stop 0 "charsiu-doctor does not name the SoC rk3588 (0-doctor.txt)"
say "  SoC rk3588; charsiu-doctor agrees"

# ---- 1. the int8 control ----------------------------------------------
say "== 1. rk3588_gemm_test (Mesa's int8 program)"
"$KIT/rk3588_gemm_test" > "$LOG/1-gemm.txt" 2>&1
rc=$?
case $rc in
0) ;;
1) stop 1 "rk3588_gemm_test could not open the RK3588 NPU (1-gemm.txt)" ;;
2) stop 1 "THE CONTROL DID NOT PASS: the emitter or the kernel is wrong, nothing later means anything" ;;
*) stop 1 "rk3588_gemm_test exited $rc (crash?)" ;;
esac
ctl=$(grep -m1 '^  control ' "$LOG/1-gemm.txt")
case $ctl in *PASS*) ;; *) stop 1 "no PASS on the control line: $ctl" ;; esac
grep -A1 '^  control ' "$LOG/1-gemm.txt" | grep -q VOID &&
	stop 1 "the control's PASS is VOID: the rotated-B reference did not come out mostly wrong"
say "  control: $(echo "$ctl" | sed 's/  */ /g')"
say "  $(grep 'shapes pass' "$LOG/1-gemm.txt")  (not gated: h = 1, 2, 3 were wrong on the ROCK 5T)"

# ---- 2. the int32 accumulator -------------------------------------------
say "== 2. rk3588_gemm_test --i32 (rocket-userspace's program)"
# untiled: the control and every w = 1 row (the only layout the backend
# emits) must PASS, not VOID; the w > 1 rows are reported, not gated
i=0
for args in "--i32 64 32" "--i32 1024 256"; do
	i=$((i + 1))
	out="$LOG/2$i-i32.txt"
	# shellcheck disable=SC2086
	"$KIT/rk3588_gemm_test" $args > "$out" 2>&1
	rc=$?
	[ $rc -eq 2 ] && stop 2 "rk3588_gemm_test $args: the i32 control did not pass ($out). Retry with --no-slack, then tools/rk3588_rku_diff.sh on the desk"
	[ $rc -eq 0 ] || stop 2 "rk3588_gemm_test $args exited $rc ($out)"
	bad=$(grep -E '^  (control|height) ' "$out" | grep -v -E 'PASS *$' | wc -l)
	all=$(grep -c -E '^  (control|height) ' "$out")
	[ "$all" -ge 8 ] || stop 2 "rk3588_gemm_test $args printed $all w = 1 rows, expected 8 ($out)"
	[ "$bad" -eq 0 ] || stop 2 "rk3588_gemm_test $args: $bad of $all w = 1 rows not a clean PASS ($out). Retry with --no-slack, then tools/rk3588_rku_diff.sh at this shape"
	wbad=$(grep -E '^  width' "$out" | grep -v -E 'PASS *$' | wc -l)
	say "  $args: $all of $all w = 1 rows PASS; $wbad w > 1 rows not PASS (not gated)"
done
out="$LOG/23-i32-tiled.txt"
"$KIT/rk3588_gemm_test" --i32 --tiled 2048 2048 > "$out" 2>&1
rc=$?
[ $rc -eq 0 ] || stop 2 "rk3588_gemm_test --i32 --tiled 2048 2048 exited $rc ($out)"
line=$(grep -E '^[0-9]+ of [0-9]+ pass$' "$out")
p=${line%% of *}; t=${line#* of }; t=${t%% pass}
[ -n "$line" ] && [ "$t" -gt 0 ] && [ "$p" -eq "$t" ] ||
	stop 2 "--i32 --tiled 2048 2048: '${line:-no summary}' ($out). Retry with --no-slack"
grep -q VOID "$out" && stop 2 "--i32 --tiled 2048 2048: a VOID row ($out)"
say "  --i32 --tiled 2048 2048: $line"

# ---- 3. the backend against the CPU, bit for bit ---------------------------
say "== 3. charsiu_ppl, CPU and NPU, logits fnv64 against $WANT"
arm() {   # tag, CHARSIU_NPU value, extra args
	out="$LOG/3-$1.txt"
	# one core: CHARSIU_NPU3588_CORES 2 and 3 are the doc's step 4, by hand
	env CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_W4=0 CHARSIU_NPU="$2" CHARSIU_NPU3588_CORES=1 \
		"$KIT/charsiu_ppl" "$MODEL" "$CORPUS" -n 64 $3 > "$out" 2>&1
	rc=$?
	[ $rc -eq 0 ] || stop 3 "$1 exited $rc ($out)"
	h=$(sed -n 's/.*logits fnv64 \([0-9a-f]\{16\}\).*/\1/p' "$out" | tail -1)
	[ -n "$h" ] || stop 3 "$1 printed no logits fnv64 ($out)"
	[ "$h" = "$WANT" ] || stop 3 "$1 logits fnv64 $h, want $WANT ($out)"
}
npu_counts() {   # tag, desk calls
	out="$LOG/3-$1.txt"
	grep -q 'SIMULATED' "$out" && stop 3 "$1 ran the simulator, not the NPU (wrong binary)"
	grep -E 'rk3588 NPU not used|could not be opened|NPU job of .* failed|stays on the CPU on the rk3588' "$out" &&
		stop 3 "$1: the NPU did not run every call ($out)"
	r=$(grep 'charsiu: rk3588 NPU: ' "$out" | tail -1)
	[ -n "$r" ] || stop 3 "$1: no rk3588 NPU report on stderr, the backend never opened ($out)"
	case $r in *'OFF after a failure'*) stop 3 "$1: the backend turned itself OFF after a failure ($out)" ;; esac
	calls=$(echo "$r" | sed -n 's/.*NPU: \([0-9]*\) calls.*/\1/p')
	refused=$(echo "$r" | sed -n 's/.* \([0-9]*\) refused to the CPU.*/\1/p')
	[ -n "$calls" ] && [ "$calls" -gt 0 ] || stop 3 "$1: 0 NPU calls, a CPU run with the NPU flag on ($out)"
	[ "$refused" = 0 ] || stop 3 "$1: $refused calls refused to the CPU; a matching hash proves nothing for them ($out)"
	[ "$calls" -eq "$2" ] || say "  WARN: $1 made $calls NPU calls, the desk simulator made $2"
	say "  $1: fnv64 $WANT, $calls NPU calls, 0 refused"
}
arm cpu 0 ""
say "  cpu: fnv64 $WANT"
arm npu 1 ""
npu_counts npu $DESK_CALLS
arm npu-batch 1 --batch
npu_counts npu-batch $DESK_BATCH_CALLS

say "== steps 0 to 3 PASS. Next by hand: step 3 again with CHARSIU_NPU3588_CORES=2 and 3, then speed"
say "logs: $LOG"
exit 0
