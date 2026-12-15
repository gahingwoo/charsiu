#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# charsiu vision on the desk: what it says when things are missing, and the
# CPU path's answer against TensorFlow Lite's reference interpreter.
#
#   tests/vision_cpu.sh [BUILD_DIR]
#
# PART 1 needs nothing but the build: no runtime -> exit 3 and the pull
# command; no model -> the pull command; the zoo names resolve to files.
#
# PART 2 needs the vision runtime (CHARSIU_VISION_RUNTIME, or
# ~/.charsiu/vision) and MobileNet V1 (CHARSIU_VISION_MODEL, or the models
# directories). Without them it says SKIP in capitals and why -- it does not
# pass quietly. With them: grace_hopper.jpg on the CPU gives the top-5 the
# reference interpreter (ai_edge_litert 2.4.1, BuiltinOpResolver without
# XNNPACK) gives for the same input bytes, top-1 653 "military uniform";
# and each way of not reaching the NPU names its own reason.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=${1:-$ROOT/build}
CLS=$B/charsiu_classify
IMG=$ROOT/third_party/vision/grace_hopper.jpg
LAB=$ROOT/third_party/vision/imagenet_1001.labels
TMP=${TMPDIR:-/tmp}/vision_cpu.$$
mkdir -p "$TMP/home" "$TMP/models" "$TMP/root/dev/accel"
trap 'rm -rf "$TMP"' EXIT INT TERM
bad=0
ok()   { echo "  ok    $*"; }
fail() { echo "  FAIL  $*"; bad=1; }

[ -x "$CLS" ] || { echo "vision_cpu: $CLS is not built" >&2; exit 1; }

# --- part 1 ---------------------------------------------------------------
rc=0; out=$(env -u CHARSIU_VISION_RUNTIME CHARSIU_HOME="$TMP/home" "$CLS" m.tflite "$IMG" 2>&1) || rc=$?
if [ "$rc" = 3 ] && echo "$out" | grep -q 'charsiu pull mobilenet-v1'; then
	ok "no runtime: exit 3, names charsiu pull mobilenet-v1"
else fail "no runtime: exit $rc, said: $out"; fi

rc=0; "$CLS" >/dev/null 2>&1 || rc=$?
[ "$rc" = 2 ] && ok "no arguments: exit 2" || fail "no arguments: exit $rc"

f=$("$ROOT/scripts/charsiu-get" --vision-file mobilenet-v1)
[ "$f" = mobilenet_v1_1.0_224_quant.tflite ] && ok "mobilenet-v1 is $f" || fail "mobilenet-v1 resolves to '$f'"

rc=0; out=$(CHARSIU_LIB="$ROOT/scripts" PATH="$B:$PATH" CHARSIU_HOME="$TMP/home" \
	CHARSIU_MODELS="$TMP/models" "$ROOT/scripts/charsiu-vision" "$IMG" --model mobilenet-v2 2>&1) || rc=$?
if [ "$rc" = 1 ] && echo "$out" | grep -q 'charsiu pull mobilenet-v2'; then
	ok "no model: names charsiu pull mobilenet-v2"
else fail "no model: exit $rc, said: $out"; fi

# --- part 2 ---------------------------------------------------------------
RT=""
for d in "${CHARSIU_VISION_RUNTIME:-}" "$HOME/.charsiu/vision"; do
	[ -n "$d" ] && [ -f "$d/libtensorflowlite_c.so" ] && { RT=$d; break; }
done
M=${CHARSIU_VISION_MODEL:-}
if [ -z "$M" ]; then
	for d in "$HOME/.charsiu/models" /opt/charsiu/models; do
		[ -f "$d/mobilenet_v1_1.0_224_quant.tflite" ] && { M=$d/mobilenet_v1_1.0_224_quant.tflite; break; }
	done
fi
if [ -z "$RT" ] || [ -z "$M" ]; then
	echo "  SKIP  the CPU answer: no vision runtime (${RT:-none}) or no MobileNet V1 (${M:-none});"
	echo "        charsiu pull mobilenet-v1, or set CHARSIU_VISION_RUNTIME and CHARSIU_VISION_MODEL"
	[ $bad = 0 ] && echo "vision_cpu: part 1 passed, part 2 SKIPPED" || echo "vision_cpu: FAILED"
	exit $bad
fi
sum=$(sha256sum "$M" | cut -d' ' -f1)
[ "$sum" = ecc3a67c47c5a609ec35f6a58a7d97532834e43df4cb7d3f1204a8164b7d20dd ] \
	|| fail "$M is not the pinned MobileNet V1 (sha256 $sum)"

# The reference: ai_edge_litert 2.4.1's interpreter without XNNPACK, on the
# bytes charsiu_classify fed its own (--dump-input), 2026-12-13: all 1001
# outputs equal to charsiu_classify --cpu --raw (458 and 466 tie at 4; the
# lower index first, as the reference sorts). The input bytes are pinned too,
# so a change in the resize shows up as itself and not as a different answer.
REF_TOP5="653 907 458 466 668"
REF_INPUT=c191d926b8897711
rc=0
"$CLS" "$M" "$IMG" --cpu --runtime "$RT" --labels "$LAB" --dump-input "$TMP/in.bin" \
	>"$TMP/out" 2>"$TMP/err" || rc=$?
[ "$rc" = 0 ] || { fail "--cpu run: exit $rc: $(cat "$TMP/err")"; echo "vision_cpu: FAILED"; exit 1; }
top5=$(sed -n 's/.*(class \([0-9]*\))$/\1/p' "$TMP/out" | tr '\n' ' ' | sed 's/ $//')
[ "$top5" = "$REF_TOP5" ] && ok "--cpu top-5 $top5 = the reference interpreter's" \
	|| fail "--cpu top-5 '$top5', the reference interpreter says '$REF_TOP5'"
head -1 "$TMP/out" | grep -q 'military uniform' && ok "top-1 is military uniform" \
	|| fail "top-1 is not military uniform: $(head -1 "$TMP/out")"
grep -q '^charsiu: ran on the CPU, .* because you asked for the CPU (--cpu)\.$' "$TMP/err" \
	&& ok "--cpu says why it is the CPU" || fail "--cpu status line: $(cat "$TMP/err")"
ih=$(sha256sum "$TMP/in.bin" | cut -c1-16)
[ "$ih" = "$REF_INPUT" ] && ok "input bytes $ih as pinned" || fail "input bytes $ih, pinned $REF_INPUT"

# --synthetic: no picture, the same input on every run (two runs, one output)
"$CLS" "$M" --synthetic --cpu --raw --runtime "$RT" --runs 0 >"$TMP/s1" 2>/dev/null
"$CLS" "$M" --synthetic --cpu --raw --runtime "$RT" --runs 0 >"$TMP/s2" 2>/dev/null
if [ -s "$TMP/s1" ] && cmp -s "$TMP/s1" "$TMP/s2"; then ok "--synthetic runs without a picture, the same output twice"
else fail "--synthetic: outputs missing or different"; fi

# --dump-output then --input-raw: the input bytes of one run fed to the next
"$CLS" "$M" "$IMG" --cpu --runtime "$RT" --runs 0 --dump-input "$TMP/in.raw" --dump-output "$TMP/o1" >/dev/null 2>&1
"$CLS" "$M" --input-raw "$TMP/in.raw" --cpu --runtime "$RT" --runs 0 --dump-output "$TMP/o2" >/dev/null 2>&1
if [ -s "$TMP/o1" ] && cmp -s "$TMP/o1" "$TMP/o2"; then ok "--input-raw of the picture's bytes gives the picture's output"
else fail "--input-raw / --dump-output round trip"; fi
head -c 100 "$TMP/in.raw" > "$TMP/short.raw"
rc=0; "$CLS" "$M" --input-raw "$TMP/short.raw" --cpu --runtime "$RT" --runs 0 >/dev/null 2>"$TMP/r" || rc=$?
[ "$rc" != 0 ] && grep -q "is not the input's 150528 bytes" "$TMP/r" && ok "--input-raw refuses a file of the wrong size" \
	|| fail "--input-raw short file: exit $rc, said: $(cat "$TMP/r")"

# each way of not reaching the NPU, with its own reason
reason() {   # reason LABEL PATTERN ENV...   (RUNTIME= picks the runtime dir)
	_l=$1; _p=$2; shift 2
	_rc=0; env "$@" "$CLS" "$M" "$IMG" --runtime "${RUNTIME:-$RT}" --runs 0 >/dev/null 2>"$TMP/r" || _rc=$?
	if [ "$_rc" = 0 ] && grep -q "^charsiu: ran on the CPU.*because $_p" "$TMP/r"; then ok "$_l"
	else fail "$_l: exit $_rc, said: $(cat "$TMP/r")"; fi
}
reason "a board with no known NPU says so" "this board has no NPU that charsiu" \
	CHARSIU_SOC_ROOT="$TMP/root" CHARSIU_SOC=
reason "no /dev/accel node says the driver is not loaded" "there is no NPU device" \
	CHARSIU_SOC_ROOT="$TMP/root" CHARSIU_SOC=rk3576
: > "$TMP/root/dev/accel/accel0"
mkdir -p "$TMP/rt"; ln -s "$RT/libtensorflowlite_c.so" "$TMP/rt/"
RUNTIME=$TMP/rt reason "no delegate for the SoC says which and how to get it" \
	"the NPU delegate for the RK3576 is not installed" \
	CHARSIU_SOC_ROOT="$TMP/root" CHARSIU_SOC=rk3576
if [ -f "$RT/libteflon-rk3576.so" ] && [ ! -e /dev/accel/accel0 ]; then
	reason "a delegate with no NPU behind it says Mesa could not open it" "Mesa's NPU delegate could not open the NPU" \
		CHARSIU_SOC_ROOT="$TMP/root" CHARSIU_SOC=rk3576
fi
# THE ALLOW-LIST: V1 is verified on all three SoCs now (r534, r580), so the
# model that is not is V1 with one byte appended (another sha256): it stays on
# the CPU and says so -- before the delegate is opened -- and --npu-anyway
# goes past it to the next reason.
M_V1=$M
cp "$M" "$TMP/unverified.tflite"; printf '\000' >>"$TMP/unverified.tflite"
M=$TMP/unverified.tflite
reason "a model not verified on this NPU stays on the CPU" "this model is not verified on the RK3588 NPU yet" \
	CHARSIU_SOC_ROOT="$TMP/root" CHARSIU_SOC=rk3588
RUNTIME=$TMP/rt reason "--npu-anyway goes past the allow-list" "the NPU delegate for the RK3588 is not installed" \
	CHARSIU_SOC_ROOT="$TMP/root" CHARSIU_SOC=rk3588 CHARSIU_VISION_NPU_ANYWAY=1
M=$M_V1

# THE NPU PATH, with XNNPACK standing in for Teflon (tests/vision_shim.c):
# the delegate is loaded by SoC name (--npu-anyway kept so the stand-in runs
# whatever the allow-list says), its Prepare is wrapped, and the count
# it prints is what XNNPACK takes of MobileNet V1 (29 of the 31 operations
# in two partitions, on this TensorFlow Lite 2.18.1). XNNPACK's
# uint8 rounding is not the reference's, so only top-1 is held to it here.
if [ -f "$B/vision_shim.so" ]; then
	rm -rf "$TMP/rt"; mkdir -p "$TMP/rt"
	ln -s "$RT/libtensorflowlite_c.so" "$TMP/rt/"
	cp "$B/vision_shim.so" "$TMP/rt/libteflon-rk356x.so"
	rc=0
	CHARSIU_SOC_ROOT="$TMP/root" CHARSIU_SOC=rk3566 VISION_SHIM_TFLITE="$TMP/rt/libtensorflowlite_c.so" \
		"$CLS" "$M" "$IMG" --runtime "$TMP/rt" --labels "$LAB" --runs 1 --npu-anyway --compare \
		>"$TMP/out" 2>"$TMP/err" || rc=$?
	if [ "$rc" = 0 ] && grep -q '^charsiu: ran on the RK3566/RK3568 NPU, .* (29 of 31 operations on the NPU)\.$' "$TMP/err"; then
		ok "a delegate that takes most of the graph: 29 of 31 on the NPU, said so"
	else fail "the stand-in delegate: exit $rc, said: $(cat "$TMP/err")"; fi
	t=$(sed -n '1s/.*(class \([0-9]*\))$/\1/p' "$TMP/out")
	[ "$t" = "${REF_TOP5%% *}" ] && ok "and the same top-1" || fail "the stand-in delegate's top-1 '$t'"
	grep -q '^charsiu: NPU against CPU: top-1 653 / 653, [0-9]* of 1001 outputs equal, largest difference [0-9]*$' "$TMP/err" \
		&& ok "--compare: $(sed -n 's/^charsiu: NPU against CPU: //p' "$TMP/err")" \
		|| fail "--compare line: $(cat "$TMP/err")"
else
	echo "  SKIP  the NPU path: $B/vision_shim.so is not built"
fi
[ $bad = 0 ] && echo "vision_cpu: all passed" || echo "vision_cpu: FAILED"
exit $bad
