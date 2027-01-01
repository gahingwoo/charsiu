#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# `charsiu serve` gives charsiu_serve the NPU settings `charsiu` gives
# charsiu_run, on each chip, with and without an NPU device, and with the
# config's opt-outs. No board: both binaries are a stub that prints its
# environment and its -t, on a made-up SoC (CHARSIU_SOC, CHARSIU_ACCEL_DEV).
set -u
SCR=$(cd "$(dirname "$0")/../scripts" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FAIL=0
mkdir -p "$T/bin" "$T/home/.charsiu"; : > "$T/m.gguf"; : > "$T/accel0"
for b in charsiu_run charsiu_serve; do
	cat > "$T/bin/$b" <<-EOF
	#!/bin/sh
	{ env | grep "^CHARSIU_\(NPU\|COEF\|WCACHE\|ACLIP\|CPUS\|POOL\)"
	  while [ \$# -gt 0 ]; do [ "\$1" = -t ] && echo "threads=\$2"
	    [ "\$1" = -c ] && echo "\$2" > "$T/$b.ctx"; shift; done
	} | sort > "$T/$b.env"
	EOF
	chmod +x "$T/bin/$b"
done
# CHARSIU_LIB is searched first, so the stubs win over anything in build/
cp "$SCR"/charsiu-lib.sh "$SCR"/charsiu-tui.sh "$T/bin/"

# got SOC DEV CONFIG-LINE: both environments, in run.env and serve.env
got() {
	printf '[run]\nthreads = 3\ncpus = 4-7\n[model]\npath = %s\n[npu]\nenable = yes\n%s\n' "$T/m.gguf" "$3" \
		> "$T/home/.charsiu/config.ini"
	rm -f "$T"/*.env "$T"/*.ctx
	for s in runner serve; do
		a=; [ $s = runner ] && a=hi
		env -i PATH="$T/bin:$PATH" HOME="$T/home" CHARSIU_SOC="$1" \
			CHARSIU_ACCEL_DEV="$2" CHARSIU_LIB="$T/bin" ${TH:+CHARSIU_THREADS=$TH} ${NP:+CHARSIU_NPU=$NP} \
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
	set_ threads=3 "$soc"; set_ CHARSIU_CPUS=4-7 "$soc"
	got $soc "$T/none" ""; same "$soc, no NPU device"
	grep -q '^CHARSIU_NPU=1' "$T/charsiu_serve.cmp" && {
		echo "FAIL [$soc]: serve turns the NPU on without a device"; FAIL=1; }
done
got rk3576 "$T/accel0" "aclip_selfcal = no"; same selfcal; set_ CHARSIU_ACLIP_SELFCAL=0 selfcal
got rk3576 "$T/accel0" "aclip_selfcal = always"; same selfcal; set_ CHARSIU_ACLIP_SELFCAL=1 selfcal
# what configs were shipped with is nobody's choice: the engine decides
for v in yes auto; do
	got rk3576 "$T/accel0" "aclip_selfcal = $v"; same "selfcal $v"
	grep -q '^CHARSIU_ACLIP_SELFCAL=' "$T/charsiu_serve.cmp" && {
		echo "FAIL [selfcal $v]: the front end decided for the engine"; FAIL=1; }
done
got rk3576 "$T/accel0" "group_fit = yes"; same group_fit; set_ CHARSIU_NPU_W4_GROUP_FIT=1 group_fit
# the context: the shipped 2048, and none, may be lowered; another is kept.
# (the [npu] section is the last one, so the line reopens [run])
ctx_() { r=$(cat "$T/charsiu_run.ctx" 2>/dev/null); s=$(cat "$T/charsiu_serve.ctx" 2>/dev/null)
	[ "$r" = "$2" ] && [ "$s" = "$3" ] || {
		echo "FAIL [$1]: run -c '$r', wanted '$2'; serve -c '$s', wanted '$3'"; FAIL=1; }; }
NLR='
[run]
'
got rk3576 "$T/accel0" "";                      ctx_ "no context" -2048 ""
got rk3576 "$T/accel0" "${NLR}context = 2048";  ctx_ "shipped context" -2048 ""
got rk3576 "$T/accel0" "${NLR}context = 1024";  ctx_ "chosen context" 1024 1024
# CHARSIU_NPU=0: the CPU, and nothing of the NPU's beside it
for soc in rk3576 rk3588 rk356x; do
	NP=0; got $soc "$T/accel0" ""; same "$soc, CHARSIU_NPU=0"; NP=
	grep '^CHARSIU_\(NPU_\|NPU3588\|COEF\|WCACHE\|ACLIP\)' "$T/charsiu_serve.cmp" && {
		echo "FAIL [$soc, CHARSIU_NPU=0]: NPU settings on the CPU"; FAIL=1; }
done
TH=2; got rk3576 "$T/accel0" ""; same CHARSIU_THREADS; set_ threads=2 CHARSIU_THREADS
[ "$FAIL" = 0 ] && echo "serve_env: serve and run give the same NPU settings and threads"
exit "$FAIL"
