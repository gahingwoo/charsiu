#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# charsiu vision on a board: the NPU against the CPU on the same picture.
#
#   sh vision_board.sh [IMAGE] [MODEL.tflite ...] 2>&1 | tee vision.txt
#
# For every model: one run through Mesa's Teflon delegate (the NPU arm) and
# one with --cpu (TensorFlow Lite's XNNPACK, the reference arm), each the
# median of RUNS timed runs (default 20) after a first one. Printed: where
# each arm ran and how many operations the NPU took, the ms of each, top-1
# and top-5 of each, and how far the two output vectors are apart (largest
# difference in quantized steps, share of outputs exactly equal).
#
# THE NPU ARM IGNORES THE ALLOW-LIST (--npu-anyway): a PASS here is the
# evidence for adding this model and SoC to the table in
# tools/charsiu_classify.c, and the "model sha256" line says whether it is
# already there.
#
# PASS needs all three: the NPU arm really ran on the NPU (an arm that fell
# back to the CPU would agree with the CPU and prove nothing), the same top-1,
# and the same top-5 set. A top-5 in a different order is reported, not
# failed: two classes a step apart can swap on one rounding.
#
# Finds things beside itself first, then where charsiu installs them:
#   charsiu_classify   ./, /opt/charsiu, $PATH          (or CLS=...)
#   the runtime        ./, ~/.charsiu/vision, /opt/charsiu/vision
#   models             ./, ~/.charsiu/models, /opt/charsiu/models
#   labels, picture    ./, ~/.charsiu/vision, /opt/charsiu/vision
# Runs one job at a time and changes nothing on the board.
#
# Exit 0 when every model passes, 1 when one does not, 2 when there is
# nothing to run.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
RUNS=${RUNS:-20}

first() { for _f in "$@"; do [ -e "$_f" ] && { echo "$_f"; return 0; }; done; return 1; }

CLS=${CLS:-$(first "$HERE/charsiu_classify" /opt/charsiu/charsiu_classify \
	"$(command -v charsiu_classify 2>/dev/null)")} \
	|| { echo "vision_board: charsiu_classify not found (set CLS=)" >&2; exit 2; }
VDIRS="$HERE $HOME/.charsiu/vision /opt/charsiu/vision"
MDIRS="$HERE $HOME/.charsiu/models /opt/charsiu/models"
LABELS=$(for d in $VDIRS; do first "$d/imagenet_1001.labels" && break; done)

IMG=""
case "${1:-}" in
*.tflite|"") ;;
*) IMG=$1; shift ;;
esac
[ -n "$IMG" ] || IMG=$(for d in $VDIRS; do first "$d/grace_hopper.jpg" && break; done)
[ -n "$IMG" ] && [ -f "$IMG" ] || { echo "vision_board: no picture (give one, or put grace_hopper.jpg here)" >&2; exit 2; }

if [ $# -eq 0 ]; then
	for m in mobilenet_v1_1.0_224_quant.tflite mobilenet_v2_1.0_224_quant.tflite; do
		p=$(for d in $MDIRS; do first "$d/$m" && break; done)
		[ -n "$p" ] && set -- "$@" "$p"
	done
fi
[ $# -gt 0 ] || { echo "vision_board: no model (charsiu pull mobilenet-v1, or put the .tflite here)" >&2; exit 2; }

TMP=${TMPDIR:-/tmp}/vision_board.$$
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT INT TERM

echo "== vision_board $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
echo "   charsiu_classify $("$CLS" --version) ($CLS)"
echo "   kernel $(uname -r); $( { tr '\0' ' ' </proc/device-tree/model; } 2>/dev/null)"
echo "   cpufreq governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo '?')" \
	"(not changed here; the CPU arm's ms depend on it)"
for f in /sys/class/devfreq/*npu*/cur_freq /sys/class/devfreq/*rknn*/cur_freq; do
	[ -r "$f" ] && echo "   NPU devfreq $(cat "$f") Hz ($f)"
done
echo "   picture $IMG"
echo

top5() { sort -k2,2nr -k1,1n "$1" | head -5 | awk '{ printf "%s%s", (NR > 1 ? " " : ""), $1 }'; }

bad=0
for M in "$@"; do
	echo "-- $(basename "$M")"
	"$CLS" "$M" "$IMG" --raw --runs "$RUNS" --details --npu-anyway ${LABELS:+--labels "$LABELS"} \
		>"$TMP/npu.out" 2>"$TMP/npu.err"
	rn=$?
	"$CLS" "$M" "$IMG" --raw --runs "$RUNS" --cpu ${LABELS:+--labels "$LABELS"} \
		>"$TMP/cpu.out" 2>"$TMP/cpu.err"
	rc=$?
	sed -n '1p' "$TMP/npu.err" | sed 's/^/   NPU arm: /'
	sed -n '1p' "$TMP/cpu.err" | sed 's/^/   CPU arm: /'
	if [ $rn -ne 0 ] || [ $rc -ne 0 ]; then
		echo "   FAIL: exit $rn (NPU arm) / $rc (CPU arm)"
		sed 's/^/   npu| /' "$TMP/npu.err"; sed 's/^/   cpu| /' "$TMP/cpu.err"
		bad=1; echo; continue
	fi
	on_npu=0
	grep -q '^charsiu: ran on the [A-Z0-9/]* NPU,' "$TMP/npu.err" && on_npu=1
	t5n=$(top5 "$TMP/npu.out"); t5c=$(top5 "$TMP/cpu.out")
	t1n=${t5n%% *}; t1c=${t5c%% *}
	sn=$(echo "$t5n" | tr ' ' '\n' | sort -n | tr '\n' ' ')
	sc=$(echo "$t5c" | tr ' ' '\n' | sort -n | tr '\n' ' ')
	cmp=$(paste "$TMP/npu.out" "$TMP/cpu.out" | awk '
		{ d = $2 - $4; if (d < 0) d = -d; if (d > m) m = d; if (d == 0) e++; n++ }
		END { printf "largest difference %g, %d of %d outputs equal (%.1f%%)", m, e, n, 100 * e / n }')
	lab() { [ -n "$LABELS" ] && sed -n "$(( $1 + 1 ))p" "$LABELS"; }
	echo "   top-1  NPU $t1n ($(lab "$t1n"))  CPU $t1c ($(lab "$t1c"))"
	echo "   top-5  NPU $t5n   CPU $t5c"
	echo "   $cmp"
	grep -E '^  (delegate|first run|SoC|NPU delegate|model sha256)' "$TMP/npu.err" | sed 's/^  /   /'
	why=""
	[ $on_npu = 1 ] || why="the NPU arm did not run on the NPU"
	[ -n "$why" ] || [ "$t1n" = "$t1c" ] || why="top-1 differs"
	[ -n "$why" ] || [ "$sn" = "$sc" ] || why="top-5 sets differ"
	if [ -z "$why" ]; then
		ord=""; [ "$t5n" = "$t5c" ] || ord=" (top-5 order differs)"
		echo "   PASS$ord"
	else
		echo "   FAIL: $why"
		sed 's/^/   npu| /' "$TMP/npu.err"
		bad=1
	fi
	echo
done
[ $bad = 0 ] && echo "== all PASS" || echo "== FAIL"
exit $bad
