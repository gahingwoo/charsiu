#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# tests/serve_prompt.py on a CI runner: the CPU, the RK3588 and RK356x
# simulators, and two faults put in on purpose, which it has to report.
set -eu
export SERVE_PROMPT_LOG=1
make -s build/charsiu_serve build/charsiu_serve_r88sim build/charsiu_serve_r356sim
time python3 -P tests/serve_prompt.py build/charsiu_serve || echo "cpu: rc $?"
echo "=== RK3588 simulator"
time python3 -P tests/serve_prompt.py build/charsiu_serve_r88sim \
	CHARSIU_SOC=rk3588 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 || echo "r88sim: rc $?"
# it splits: from 96 rows a prompt is the NPU's int8 there and the token loop is
# the CPU's, so the longer prompts are expected to answer differently
echo "=== RK356x simulator"
time python3 -P tests/serve_prompt.py build/charsiu_serve_r356sim \
	CHARSIU_SOC=rk356x CHARSIU_NPU=1 || echo "r356sim: rc $?"
echo "=== the test against two faults"
fault() {
	cp src/prompt.c /tmp/prompt.c
	sed -i "$1" src/prompt.c
	cmp -s src/prompt.c /tmp/prompt.c && { echo "the fault did not apply"; exit 1; }
	# the clean tree's stamp, or make empties build/ for a dirty one
	make -s CHARSIU_BUILD="$(cat build/.stamp)" build/charsiu_serve
	cp /tmp/prompt.c src/prompt.c
	if python3 -P tests/serve_prompt.py build/charsiu_serve > /tmp/fault.txt 2>&1; then
		echo "NOT CAUGHT: $1"; exit 1
	fi
	echo "caught: $1"; grep -c FAIL /tmp/fault.txt
}
# a padded chunk one position off, and its pad rows taken for the prompt
fault 's/buf, w, st->pos,/buf, w, st->pos + 1,/'
fault 's/^\t\t\t\t\t\t      rem);/\t\t\t\t\t\t      w);/'
