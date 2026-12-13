#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# THE MEMORY BUDGET ON A BOARD (src/membudget.c), one model at a time, with
# the zoo sweep's own defaults for this SoC:
#
#   sh mem_budget_board.sh ./charsiu_run.aarch64 MODEL.gguf... 2>&1 | tee mb.txt
#
# For every model: MemAvailable before, the plan line the runtime prints and
# its breakdown (CHARSIU_MEM_VERBOSE=1), the counters after the load and at
# the end (device buffers are VM_PFNMAP and invisible to VmRSS: these are the
# only place they show), a 24-token greedy completion, the exit status, and
# whether the kernel logged an OOM kill during it. Nothing is run with the
# budget off: that is the arm that was OOM-killed in r497/r498.
#
# On a model with no step table the RK3576 int4 self-calibration runs only if
# the plan uses the NPU; a plan that says "cpu" also says it skipped it.
set -u
RUN=${1:?usage: mem_budget_board.sh CHARSIU_RUN MODEL.gguf...}
shift
[ $# -gt 0 ] || { echo "usage: mem_budget_board.sh CHARSIU_RUN MODEL.gguf..." >&2; exit 2; }

if tr '\0' '\n' </proc/device-tree/compatible 2>/dev/null | grep -q rk3588; then
	SOC=rk3588
	DEF="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3"
elif tr '\0' '\n' </proc/device-tree/compatible 2>/dev/null | grep -q rk3576; then
	SOC=rk3576
	DEF="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1"
else
	echo "mem_budget_board: neither an rk3588 nor an rk3576" >&2
	exit 2
fi
DEF="$DEF CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_MAXN=262144"
DEF="$DEF CHARSIU_COEF_ELEMS=65536 CHARSIU_CPUS=4-7 CHARSIU_DIAG=0 CHARSIU_MEM_VERBOSE=1"
# the technical memory lines; with CHARSIU_DIAG=0 a run prints the plain
# sentence instead, and this script reads the technical one
DEF="$DEF CHARSIU_DETAILS=1"

# /proc/vmstat, not dmesg: dmesg_restrict=1 on these boards makes an
# unprivileged dmesg print nothing, which would read as zero kills
ooms() { awk '/^oom_kill /{print $2}' /proc/vmstat; }

echo "# mem_budget_board $SOC $(uname -r), $(grep MemTotal /proc/meminfo)"
echo "# defaults: $DEF"
for m in "$@"; do
	echo "## $(basename "$m") $(($(stat -c %s "$m") / 1048576)) MB"
	echo "#   before: $(grep MemAvailable /proc/meminfo)"
	o0=$(ooms)
	# shellcheck disable=SC2086
	env $DEF "$RUN" "$m" -c 2048 -t 4 -n 24 -p "The capital of France is" \
		>/tmp/mb.out 2>/tmp/mb.err
	rc=$?
	grep "memory" /tmp/mb.err | sed 's/^/#   /'
	grep "stay on the CPU\|staged at load\|calibrat" /tmp/mb.err | sed 's/^/#   /'
	echo "#   text: $(tr '\n' ' ' </tmp/mb.out | sed 's/\[load.*//' | cut -c1-160)"
	echo "#   $(grep -o '\[load[^]]*\]' /tmp/mb.out | head -1)"
	o1=$(ooms)
	echo "#   rc $rc, OOM kills during the run: $((o1 - o0))"
	echo "#   after: $(grep MemAvailable /proc/meminfo)"
done
echo MEMBUDGETDONE
