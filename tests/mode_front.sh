#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# The mode setting (auto, npu, both, cpu) through the front door, on a made-up
# machine: `charsiu --mode`, CHARSIU_MODE and [npu] mode reach charsiu_run and
# charsiu_serve as the same CHARSIU_MODE, in that order of precedence, with
# enable = no and the older knobs where they were. What a mode sets on each
# chip is tests/mode_unit.c. No board, no model, no network.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FAIL=0
bad() { echo "FAIL $*"; FAIL=1; }
has() { case " $(echo $1) " in *" $2 "*) ;; *) bad "[$3] no $2 in: $1" ;; esac; }
hasnt() { case " $(echo $1) " in *" $2"*) bad "[$3] unexpected $2 in: $1" ;; esac; }

mkdir -p "$T/bin" "$T/models" "$T/home/.charsiu"
: > "$T/models/m.gguf"; : > "$T/accel0"
# the two engines print the settings they were started with
for b in charsiu_run charsiu_serve; do
	printf '#!/bin/sh\necho $(env | grep "^CHARSIU_\\(MODE\\|NPU\\)" | sort)\necho "ARGS $*"\n' > "$T/bin/$b"
	chmod +x "$T/bin/$b"
done
for s in charsiu charsiu-runner charsiu-serve charsiu-config charsiu-lib.sh charsiu-tui.sh; do
	cp "$HERE/scripts/$s" "$T/bin/$s"; chmod +x "$T/bin/$s"
done
conf() { printf '[model]\npath = %s\n[npu]\n%b' "$T/models/m.gguf" "$1" > "$T/home/.charsiu/config.ini"; }
# go [NAME=VALUE ...] -- ARGS: the front door, a one-shot question
go() {
	_e=""
	while [ "$1" != -- ]; do _e="$_e $1"; shift; done; shift
	# shellcheck disable=SC2086
	env -i PATH="$PATH" HOME="$T/home" CHARSIU_LIB="$T/bin" CHARSIU_SOC="${SOC:-rk3588}" \
		CHARSIU_ACCEL_DEV="${DEV:-$T/accel0}" $_e sh "$T/bin/charsiu" "$@" 2>"$T/err" </dev/null
}

conf ''
o=$(go -- -p hi); hasnt "$o" CHARSIU_MODE= default; has "$o" CHARSIU_NPU=1 default
conf 'mode = auto\n'
o=$(go -- -p hi); hasnt "$o" CHARSIU_MODE= auto; has "$o" CHARSIU_NPU=1 auto
for m in npu both; do
	conf "mode = $m\n"
	a=$(go -- -p hi); conf ''
	b=$(go CHARSIU_MODE=$m -- -p hi)
	c=$(go -- --mode $m -p hi); d=$(go -- -p hi --mode=$m)
	has "$a" CHARSIU_MODE=$m "config $m"; has "$a" CHARSIU_NPU=1 "config $m"
	[ "$a" = "$b" ] && [ "$a" = "$c" ] && [ "$a" = "$d" ] || bad "$m is not the same three ways: $a / $b / $c / $d"
done
for w in config env option; do
	conf ''; case $w in
	config) conf 'mode = cpu\n'; o=$(go -- -p hi) ;;
	env)    o=$(go CHARSIU_MODE=cpu -- -p hi) ;;
	option) o=$(go -- --mode cpu -p hi) ;; esac
	has "$o" CHARSIU_MODE=cpu "$w cpu"; hasnt "$o" CHARSIU_NPU "$w cpu"
done
echo "ok  the option, the environment and config.ini mean the same"

conf 'mode = npu\n'
o=$(go CHARSIU_MODE=both -- -p hi); has "$o" CHARSIU_MODE=both "env over config"
o=$(go CHARSIU_MODE=both -- --mode cpu -p hi); has "$o" CHARSIU_MODE=cpu "option over env"
conf 'enable = no\nmode = both\n'
o=$(go -- -p hi); has "$o" CHARSIU_MODE=cpu "enable = no over mode"; hasnt "$o" CHARSIU_NPU "enable = no"
o=$(go -- --mode npu -p hi); has "$o" CHARSIU_MODE=npu "option over enable"; has "$o" CHARSIU_NPU=1 "option over enable"
conf 'enable = no\n'
o=$(go -- -p hi); hasnt "$o" CHARSIU_NPU "enable = no alone"
conf 'mode = npu\n[extra]\nCHARSIU_NPU3588_CPU_FRAC=0.25\n'
o=$(go -- -p hi); has "$o" CHARSIU_NPU3588_CPU_FRAC=0.25 "[extra] beside a mode"; has "$o" CHARSIU_MODE=npu "[extra]"
o=$(go CHARSIU_NPU=0 -- -p hi); has "$o" CHARSIU_NPU=0 "an exported CHARSIU_NPU is kept"
echo "ok  option, environment, enable = no, mode, in that order; the old knobs are passed on"

conf ''
go -- --mode fast -p hi >/dev/null; [ $? = 2 ] && grep -q "auto, npu, both or cpu" "$T/err" || bad "a wrong --mode was taken"
go -- --mode >/dev/null; [ $? = 2 ] || bad "--mode with no value was taken"
conf 'mode = fast\n'
o=$(go -- -p hi); hasnt "$o" CHARSIU_MODE= "a wrong word in the file"; grep -q "using auto" "$T/err" || bad "a wrong word in the file was not said"
conf ''
o=$(go -- -p --mode); has "$o" "-p" "a prompt that looks like the option"; has "$o" "--mode" "a prompt that looks like the option"
# words that only START like what the parser looks for are not its words
mkdir -p "$T/w/models"; cp "$T/models/m.gguf" "$T/w/models/m.gguf"; : > "$T/w/models/x.png"
( cd "$T/w" || exit 1
  o=$(go -- run models/m.gguf -p hi); has "$o" "$T/w/models/m.gguf" "run models/m.gguf"; has "$o" CHARSIU_NPU=1 "run models/m.gguf"
  o=$(go -- modern); has "$o" modern "a question that is one word, modern"
  o=$(go -- --image models/x.png -p hi); has "$o" models/x.png "--image models/x.png"
  o=$(go -- show models/m.gguf); grep -q -- "--mode takes" "$T/err" && bad "show models/m.gguf: read as a --mode"
  o=$(go -- raw rawhide); has "$o" raw "a question of raw"; has "$o" rawhide "a question of raw"
  o=$(go -- --sys mode -p raw --mode npu); has "$o" CHARSIU_MODE=npu "values that are mode and raw"; has "$o" "--sys mode" "--sys mode"
  exit $FAIL ) || FAIL=1
DEV="$T/none"; o=$(go -- --mode npu -p hi); has "$o" CHARSIU_NPU=0 "no device"; DEV=
SOC=rk356x; o=$(go -- --mode npu -p hi); hasnt "$o" CHARSIU_NPU_QUANT "rk356x takes CHARSIU_NPU alone"; SOC=
o=$(go -- --mode npu serve); has "$o" CHARSIU_MODE=npu serve
echo "ok  wrong words, no device, the RK356x and serve"

[ "$FAIL" = 0 ] && echo "mode_front: ok" || echo "mode_front: FAILED"
exit "$FAIL"
