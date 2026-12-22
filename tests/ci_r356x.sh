#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# What a CI runner can say about the RK356x work: the RK3588's streams are
# untouched, and the host suites that hold the emitter and both backends pass.
set -eu
bash tests/emit_same.sh
for t in rk3588_i32_host rk3588_int8_host rk3588_f16_host npu3588_host; do
	make -s build/$t; ./build/$t > /tmp/$t.log 2>&1 && echo "PASS $t" || { tail -20 /tmp/$t.log; echo "FAIL $t"; exit 1; }
done
make -s build/npu356x_host
time ./build/npu356x_host 2> /tmp/err.txt || { grep -v SIMULATED /tmp/err.txt | sort | uniq -c | head -20; exit 1; }
[ -z "${PPL:-1}" ] || bash tests/ci_r356x_ppl.sh
