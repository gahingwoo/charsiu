#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# What an installed charsiu gives its engine: the package's files, laid out by
# the installer as mkdeb.sh has it do, with the SHIPPED config.ini and only the
# model's path filled in. charsiu_run and charsiu_serve are stubs that write
# down their CHARSIU_* environment and arguments, and that is compared with
# tests/installed_config.expect for each chip.
#
#   sh tests/installed_config.sh              compare
#   sh tests/installed_config.sh --accept     write the expectation anew; read
#                                             the git diff before committing it
#   sh tests/installed_config.sh --tree DIR   DIR's scripts/ and etc/ instead
#
# A difference is not always a fault, but somebody has to have meant it. Every
# other test here sets its own config or variables, so a value that only the
# shipped config has ("context = 2048", "aclip_selfcal = yes") reached boards.
#
# WHAT IT CANNOT SEE is what the engine does with a setting: the picture's
# tower taking the language model's int4 settings is tests/tower_int8.c's. The
# "a picture" entries only show which settings the tower is started under.
set -u
LC_ALL=C; export LC_ALL
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$HERE/..; ACCEPT=0
while [ $# -gt 0 ]; do
	case "$1" in
	--accept) ACCEPT=1; shift ;;
	--tree)   TREE=${2:?--tree needs a directory}; shift 2 ;;
	*) echo "usage: $0 [--accept] [--tree DIR]" >&2; exit 2 ;;
	esac
done
WANT=$HERE/installed_config.expect
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FAIL=0
fail() { echo "FAIL $*"; FAIL=1; }

# ---- the package's files ----------------------------------------------------
# a copy of the tree with stubs in build/, and the installer run on it with
# mkdeb.sh's own options. An empty Makefile tells it that it has its source.
# It takes aarch64 only, so uname says that on the x86_64 runner; and its
# doctor asks the network, which nothing here may.
mkdir -p "$T/src/build" "$T/shim" "$T/home"
cp -R "$TREE/scripts" "$TREE/etc" "$T/src/" || exit 1
: > "$T/src/Makefile"; echo test > "$T/src/.charsiu-commit"
for b in charsiu_run charsiu_serve; do
	cat > "$T/src/build/$b" <<-STUB
	#!/bin/sh
	{ echo "$b"
	  env | grep '^CHARSIU_' | grep -v '^CHARSIU_\(SOC\|ACCEL_DEV\|SYS_CONF\)=' | sort | sed 's/^/  /'
	  for a in "\$@"; do case "\$a" in *" "*) a="'\$a'" ;; esac; printf '  arg %s\n' "\$a"; done
	} > "$T/got"
	STUB
done
printf '#!/bin/sh\nexit 0\n' > "$T/src/build/charsiu_check"
for c in curl wget git getent ping ip sudo; do printf '#!/bin/sh\nexit 1\n' > "$T/shim/$c"; done
printf '#!/bin/sh\ncase "$*" in -m) echo aarch64 ;; *) echo Linux ;; esac\n' > "$T/shim/uname"
chmod +x "$T"/src/build/* "$T"/shim/*
R=$T/root
env -i PATH="$T/shim:$PATH" HOME="$T/home" CHARSIU_PLAIN=1 CHARSIU_SOC_ROOT="$T/none" \
	sh "$T/src/scripts/charsiu-install.sh" --prefix "$R" --no-kernel --no-model \
	--no-demo --no-build --yes --stable > "$T/install.log" 2>&1 < /dev/null \
	|| { echo "FAIL: the installer"; tail -20 "$T/install.log"; exit 1; }
INI=$R/etc/charsiu/config.ini
cmp "$TREE/etc/config.ini" "$INI" || fail "the installed config is not etc/config.ini"

# ---- every key is read, and every key read is there ---------------------------
# A key only the settings screen or the doctor reads changes nothing.
reads() { sed 's/^[[:space:]]*#.*//' "$@" \
	| grep -oE 'ini_get [a-z_]+ [a-z_]+' | awk '{ print $2 "." $3 }' | sort -u; }
keys=$(awk '/^\[/ { gsub(/[][ \t]/, ""); s = $0; next }
	/^[a-z_]+[ \t]*=/ { sub(/[ \t]*=.*/, ""); print s "." $0 }' "$INI")
reads "$R"/usr/bin/charsiu* "$R/opt/charsiu/charsiu-lib.sh" > "$T/all"
# shellcheck disable=SC2046
reads $(ls "$R"/usr/bin/charsiu* | grep -v -e '-config$' -e '-doctor$') \
	"$R/opt/charsiu/charsiu-lib.sh" > "$T/used"
[ -n "$keys" ] && [ -s "$T/used" ] || fail "no keys found: this check looks for 'ini_get SECTION KEY'"
for k in $keys; do
	grep -qxF "$k" "$T/used" || fail "config.ini has $k, and nothing that runs reads it"
done
# READ BUT NOT IN config.ini, ON PURPOSE:
#   run.pool_cpus   the worker threads' cores; not set, all of them
#   npu.group_fit   the int4 group to the row; off, in the settings screen
#   update.auto     what `charsiu update --auto` saves (see charsiu --help)
UNLISTED="run.pool_cpus npu.group_fit update.auto"
while read -r k; do
	case " $(echo $keys) $UNLISTED " in *" $k "*) ;;
	*) fail "a script reads $k, which config.ini does not have (or list it in UNLISTED)" ;; esac
done < "$T/all"
for k in $UNLISTED; do
	grep -qxF "$k" "$T/all" || fail "UNLISTED has $k, and no script reads it"
	case " $(echo $keys) " in *" $k "*) fail "UNLISTED has $k, and config.ini has it too" ;; esac
done

# ---- what each front end passes ---------------------------------------------
M=$T/model.gguf; : > "$M"; : > "$T/accel0"
sed "s|^path = .*|path = $M|" "$INI" > "$T/ini" && cat "$T/ini" > "$INI"
grep -qxF "path = $M" "$INI" || fail "the model's path did not go into config.ini"

# run NAME SOC DEVICE EXTRA-ENV ARGS...: one `charsiu ARGS`, added to $T/out
run() {
	_t="$2, $1"; _s=$2; _d=$3; _e=$4; shift 4
	rm -f "$T/got"
	env -i PATH="$T/shim:$PATH" HOME="$T/home" CHARSIU_SYS_CONF="$INI" \
		CHARSIU_SOC="$_s" CHARSIU_ACCEL_DEV="$T/$_d" ${_e:+"$_e"} \
		sh "$R/usr/bin/charsiu" "$@" > "$T/log" 2>&1 < /dev/null
	[ -f "$T/got" ] || { fail "[$_t]: the engine did not start"; cat "$T/log"; echo none > "$T/got"; }
	{ echo "[$_t]"; sed "s|$M|MODEL|" "$T/got"; echo; } >> "$T/out"
}
for soc in rk3576 rk3588 rk356x; do
	run "a conversation" $soc accel0 ""
	run "a question"     $soc accel0 "" "what is a bandgap"
	run "-p"             $soc accel0 "" -p "The capital" -n 8
	run "a picture"      $soc accel0 "" --image a.jpg --mmproj v.gguf "what is this"
	run "bench"          $soc accel0 "" bench
	run "serve"          $soc accel0 "" serve
	run "-p, CHARSIU_NPU=0"    $soc accel0 CHARSIU_NPU=0 -p hi
	run "serve, CHARSIU_NPU=0" $soc accel0 CHARSIU_NPU=0 serve
	run "-p, no NPU device"    $soc none "" -p hi
	run "serve, no NPU device" $soc none "" serve
done

if [ "$ACCEPT" = 1 ]; then
	cp "$T/out" "$WANT"; echo "installed_config: wrote $WANT; read its git diff"
elif ! diff -U 30 "$WANT" "$T/out" > "$T/diff"; then
	fail "an installed charsiu passes other settings than tests/installed_config.expect"
	# only the changed lines, each under the case it is in
	awk 'NR <= 2 || /^@@/ { next }
		/^[ +-]\[/ { h = substr($0, 2) }
		/^[+-]/ { if (h != p) { print "  " h; p = h } print "    " $0 }' "$T/diff"
	echo "  - is expected, + is what it does. If it is meant: sh tests/installed_config.sh --accept"
fi
[ "$FAIL" = 0 ] && echo "installed_config: the shipped config gives the engine what is expected on three chips"
exit "$FAIL"
