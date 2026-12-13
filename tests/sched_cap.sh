#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# THE POOL NEVER OUTGROWS THE FAST CLUSTER BY DEFAULT (llama.c pool_start).
# A fake sysfs makes the desk a big.LITTLE board -- CPUs 0-3 at 1416 MHz,
# 4-5 at 1800 -- and the pool's thread count is read back:
#   no -t                       2  (the fast cluster, not nproc)
#   -t 6                        2  (capped, and said once)
#   -t 6, CHARSIU_POOL_LITTLE=1 6  (the operator asked)
#   -t 1                        1
#   -t 6, CHARSIU_CPUS=0-5      6  (an explicit mask is not second-guessed)
#   no -t, homogeneous tree     every online CPU, as before
#   usage: tests/sched_cap.sh build/sched_pool
set -u
BIN=${1:?usage: sched_cap.sh build/sched_pool}
NCPU=$(getconf _NPROCESSORS_ONLN)
[ "$NCPU" -ge 6 ] || { echo "sched_cap: skipped, needs 6 CPUs (have $NCPU)"; exit 0; }
T=$(mktemp -d)
H=$(mktemp -d)
trap 'rm -rf "$T" "$H"' EXIT
for c in 0 1 2 3 4 5; do
	mkdir -p "$T/cpu$c/cpufreq" "$H/cpu$c/cpufreq"
	if [ $c -lt 4 ]; then echo 1416000; else echo 1800000; fi > "$T/cpu$c/cpufreq/cpuinfo_max_freq"
	echo 1800000 > "$H/cpu$c/cpufreq/cpuinfo_max_freq"
done
fail=0
one() { # WANT ROOT THREADS [ENV...]
	want=$1 root=$2 t=$3
	shift 3
	got=$(env CHARSIU_SYSFS_CPU="$root" SCHED_POOL_THREADS_ONLY=1 "$@" "$BIN" "$t" 2>/dev/null)
	if [ "$got" = "$want" ]; then r=ok; else r=FAIL; fail=1; fi
	echo "  $r  -t $t $* -> $got threads (want $want)"
}
one 2 "$T" 0
one 2 "$T" 6
one 6 "$T" 6 CHARSIU_POOL_LITTLE=1
one 1 "$T" 1
one 6 "$T" 6 CHARSIU_CPUS=0-5
one "$NCPU" "$H" 0
one 2 "$T" 6 CHARSIU_SCHED=1
[ $fail = 0 ] && echo "sched_cap: all passed" || { echo "sched_cap: FAILED"; exit 1; }
