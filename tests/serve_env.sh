#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# `charsiu serve` gives charsiu_serve the NPU settings `charsiu` gives
# charsiu_run, on each chip, with and without an NPU device, and with the
# config's opt-outs. No board: both binaries are a stub that prints its
# environment, on a made-up SoC (CHARSIU_SOC, CHARSIU_ACCEL_DEV).
set -u
SCR=$(cd "$(dirname "$0")/../scripts" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FAIL=0
mkdir -p "$T/bin" "$T/home/.charsiu"; : > "$T/m.gguf"; : > "$T/accel0"
for b in charsiu_run charsiu_serve; do
	printf '#!/bin/sh\nenv | grep "^CHARSIU_\\(MODE\\|NPU\\|COEF\\|WCACHE\\|ACLIP\\)" | sort > "%s/%s.env"\n' \
		"$T" "$b" > "$T/bin/$b"
	chmod +x "$T/bin/$b"
done
# CHARSIU_LIB is searched first, so the stubs win over anything in build/
cp "$SCR"/charsiu-lib.sh "$SCR"/charsiu-tui.sh "$T/bin/"

# got SOC DEV CONFIG-LINE [NAME=VALUE]: both environments, in run.env and serve.env
got() {
	printf '[model]\npath = %s\n[npu]\nenable = yes\n%s\n' "$T/m.gguf" "$3" \
		> "$T/home/.charsiu/config.ini"
	rm -f "$T"/*.env
	for s in runner serve; do
		a=; [ $s = runner ] && a=hi
		env -i PATH="$T/bin:$PATH" HOME="$T/home" CHARSIU_SOC="$1" \
			CHARSIU_ACCEL_DEV="$2" CHARSIU_LIB="$T/bin" ${4:+"$4"} \
			sh "$SCR/charsiu-$s" $a > "$T/$s.out" 2>&1 < /dev/null
	done
	for b in charsiu_run charsiu_serve; do
		[ -f "$T/$b.env" ] || { echo "FAIL [$1]: $b did not start"; FAIL=1
			cat "$T"/*.out; : > "$T/$b.env"; }
		grep -v '^CHARSIU_\(ACCEL_DEV\|SOC\|LIB\)=' "$T/$b.env" > "$T/$b.cmp"
	done
}
same() {
	cmp -s "$T/charsiu_run.cmp" "$T/charsiu_serve.cmp" && return
	echo "FAIL [$1]: serve and run differ"; FAIL=1
	diff "$T/charsiu_run.cmp" "$T/charsiu_serve.cmp"
}
set_() { grep -qx "$1" "$T/charsiu_serve.cmp" || { echo "FAIL [$2]: serve has no $1"; FAIL=1; }; }

for soc in rk3576 rk3588 rk356x; do
	got $soc "$T/accel0" ""; same "$soc"; set_ CHARSIU_NPU=1 "$soc"
	got $soc "$T/none" ""; same "$soc, no NPU device"
	grep -q '^CHARSIU_NPU=1' "$T/charsiu_serve.cmp" && {
		echo "FAIL [$soc]: serve turns the NPU on without a device"; FAIL=1; }
done
# the mode, from the file and from the environment (what --mode exports), with a
# device and without: the same word and the same knobs to both
for soc in rk3576 rk3588 rk356x; do
	for m in npu both cpu; do
		for d in accel0 none; do
			got $soc "$T/$d" "mode = $m"; same "$soc mode = $m, $d"
			set_ CHARSIU_MODE=$m "$soc mode = $m, $d"
			cp "$T/charsiu_serve.cmp" "$T/file.cmp"
			got $soc "$T/$d" "" CHARSIU_MODE=$m; same "$soc CHARSIU_MODE=$m, $d"
			cmp -s "$T/file.cmp" "$T/charsiu_serve.cmp" || {
				echo "FAIL [$soc $m $d]: the file and the variable differ"; FAIL=1; }
			case $m$d in
			cpu*)  grep -q '^CHARSIU_NPU' "$T/charsiu_serve.cmp" && {
				echo "FAIL [$soc $m $d]: cpu with NPU settings"; FAIL=1; } ;;
			*none) set_ CHARSIU_NPU=0 "$soc $m without a device" ;;
			*)     set_ CHARSIU_NPU=1 "$soc $m" ;;
			esac
		done
	done
	got $soc "$T/accel0" "mode = auto"; same "$soc mode = auto"; cp "$T/charsiu_serve.cmp" "$T/auto.cmp"
	got $soc "$T/accel0" ""
	cmp -s "$T/auto.cmp" "$T/charsiu_serve.cmp" || { echo "FAIL [$soc]: auto is not the default"; FAIL=1; }
done
got rk3576 "$T/accel0" "aclip_selfcal = no"; same selfcal; set_ CHARSIU_ACLIP_SELFCAL=0 selfcal
got rk3576 "$T/accel0" "group_fit = yes"; same group_fit; set_ CHARSIU_NPU_W4_GROUP_FIT=1 group_fit
[ "$FAIL" = 0 ] && echo "serve_env: serve and run give the same NPU settings"
exit "$FAIL"
