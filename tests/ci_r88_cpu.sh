#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# The RK3588 decode levers on an arm64 host: the simulator's bits, then the
# same tests with one deliberate mistake each, which must fail, then the row
# kernels' speed on that host (not a board's).
#   make build/npu3588_w4_host build/npu3588_host build/w4_rows && bash tests/ci_r88_cpu.sh
set -eu
cd "$(dirname "$0")/.."
./build/w4_rows
echo "## the CPU share's kernel (W4A8 codes) and cpukern's q4_0, one thread of this host, not a board"
make -s build/cpukern_bench.aarch64
for mb in 0.1 400; do
	CHARSIU_MB=$mb taskset -c 1 ./build/w4_rows --bench | tail -1
	taskset -c 1 ./build/cpukern_bench.aarch64 1024 $mb 9 q4_0 | grep -v "four at once"
done
echo "(a q4_0 byte is 1.78 weights, a W4A8 one 2)"
if sudo apt-get install -y -qq llvm > /dev/null 2>&1; then
	echo "## llvm-mca, cycles for 100 iterations of the inner loop"
	for f in npu3588 cpukern; do
		gcc -Iinclude -O2 -std=c11 '-DCHARSIU_BUILD="ci"' -DCPUKERN_MCA -S -o - src/$f.c |
			sed -E 's/(movi\s+v[0-9]+\.16b, )0xf{14}([0-9a-f]{2})/\10x\2/; s/(movi\s+v[0-9]+\.16b, )-16/\1240/' > /tmp/$f.s
	done
	for x in "npu3588 w4_eo 64" "cpukern dot_q4_0 128"; do
		set -- $x
		awk -v n=$2 '/LLVM-MCA-BEGIN/ && $3 == n {on = 1; t = ""; next} /LLVM-MCA-END/ {if (on) {k = split(t, a, "\n"); if (!best || k < best) {best = k; keep = t}} on = 0} on && !/^#|^\/\// {t = t $0 "\n"} END {printf "%s", keep}' /tmp/$1.s > /tmp/r.s
		for c in cortex-a76 cortex-a55; do
			echo "$2 on $c, $3 weights an iteration: $(llvm-mca -mtriple=aarch64-linux-gnu -mcpu=$c -mattr=+dotprod -iterations=100 /tmp/r.s 2>&1 | grep -E "^Total Cycles|^Instructions|^Block RThr|error" | tr -s ' ' | tr '\n' ' ')"
		done
	done
fi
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
