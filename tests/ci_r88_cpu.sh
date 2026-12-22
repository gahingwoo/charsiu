#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# The RK3588 decode levers on an arm64 host: the simulator's bits, then the
# same tests with one deliberate mistake each, which must fail, then the row
# kernels' speed on that host (not a board's).
#   make build/npu3588_w4_host build/npu3588_host build/w4_rows && bash tests/ci_r88_cpu.sh
set -eu
cd "$(dirname "$0")/.."
./build/w4_rows --bench
[ ! -x build/mode_unit ] || ./build/mode_unit
sum() { grep -c BIT-IDENTICAL "$1" || true; }
./build/npu3588_w4_host > build/w4h.txt || { grep FAIL build/w4h.txt; exit 1; }
echo "npu3588_w4_host: $(sum build/w4h.txt) comparisons bit identical, $(grep -c FAIL build/w4h.txt || true) failed"
CHARSIU_NPU3588_CPU_SDOT=0 ./build/npu3588_w4_host > /dev/null && echo "no SDOT: ok"
for e in "CHARSIU_NPU3588_CPU_EARLY=1" "CHARSIU_NPU3588_CPU_EARLY=1 CHARSIU_NPU3588_CPU_FRAC=0.8"; do
	env $e ./build/npu3588_host > build/h.txt || { grep FAIL build/h.txt; exit 1; }
	echo "npu3588_host $e: ok"
done
# in a copy: make empties build when the sources it was built from change
C=$(mktemp -d); trap 'rm -rf "$C"' EXIT
git archive HEAD | tar -x -C "$C"
mutant() { # NAME SED TARGET
	cp src/npu3588.c "$C/src/npu3588.c"
	sed -i "$2" "$C/src/npu3588.c"
	cmp -s src/npu3588.c "$C/src/npu3588.c" && { echo "mutant $1 changed nothing"; exit 1; }
	make -s -C "$C" "build/$3" > /dev/null
	if "$C/build/$3" > "$C/m.txt" 2>&1; then r=MISSED; else r=caught; fi
	echo "mutant $1: $r"
	[ $r = caught ]
}
mutant "even and odd swapped" 's/^\tcc->xe = e;$/\tcc->xe = o;/' w4_rows
mutant "no shift back" 's/vaddq_s32(a2, a3))) \/ 16;/vaddq_s32(a2, a3))) \/ 8;/' npu3588_w4_host
mutant "the first item's rows lost" 's/if (x->sub \&\& !it) {/if (x->sub \&\& it <= 1) {/' npu3588_w4_host
mutant "nsub not read back" 's/^\t\t\tnsub = p->nsub;$/\t\t\tnsub = 0;/' npu3588_w4_host
