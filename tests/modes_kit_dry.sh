#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# tools/rk3588_modes_kit.sh on a made-up RK3588 with stand-in binaries: it runs
# through and names the arm its rule should, and every way it stops early (heat,
# an NPU job that failed, the time limit, a signal, no NPU, a governor it cannot
# set) still prints the table and puts the governor and min_freq back.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FAIL=0
bad() { echo "FAIL $*"; FAIL=1; }
K=$T/kit; R=$T/root; mkdir -p "$K" "$T/m" "$R/proc/device-tree" "$R/dev/accel" "$R/sys/class/thermal/thermal_zone0" \
	"$R/sys/class/devfreq/fdab0000.npu" "$R/sys/devices/system/cpu/cpufreq/policy4" "$R/proc/irq/100/fdab0000.npu"
cp "$HERE/tools/rk3588_modes_kit.sh" "$K/run-modes.sh"; echo text > "$K/long.txt"
for m in 0.6B 1.7B; do : > "$T/m/Qwen3-$m-Q8_0.gguf"; : > "$T/m/Qwen3-$m-Q8_0.gguf.aclip"; : > "$T/m/Qwen3-$m-Q4_0.gguf"; done
cat > "$K/charsiu_run" <<'X'
#!/bin/bash
[ "$1" = --version ] && { echo stand-in; exit; }
f=${CHARSIU_NPU3588_CPU_FRAC:-0}; r=46.2
[ "$f" = 1 ] && r=${FAST:-55.1}
[ "${CHARSIU_MODE:-}" = cpu ] && r=54.0
t=same; [ "${CHARSIU_NPU:-0}" = 1 ] && [ "${CHARSIU_NPU3588_W4:-0}" = 1 ] || t=other
printf '%s\n\n[load 5 ms | prompt 127 tok in 212 ms, 3 tok/s | gen 128 tok in 2800 ms, %s tok/s | peak 1053 MB]\n[first 64 tok 45.00 tok/s, last 64 tok 47.00 tok/s]\n' $t $r
echo "charsiu: CPU during decode: 2.31 cores busy, 50.1 ms of CPU a token" >&2
[ "$f" = "${BREAK:-none}" ] && echo "charsiu: rk3588 NPU job of 3 tasks failed on core 1" >&2
[ "$f" = "${HEAT:-none}" ] && echo 95000 > "$TEMP"
exit 0
X
printf '#!/bin/sh\necho "logits fnv64 9e8fca7176bf8426"\n' > "$K/charsiu_ppl"
printf '#!/bin/sh\necho "MEMBW: 26.1 GB/s"\n' > "$K/charsiu_membw"
printf '#!/bin/sh\necho "x med 5700 min 5300 us, weights 27.1 GB/s"\n' > "$K/rk3588_gemm_bench"
printf '#!/bin/sh\ncase "$*" in *"-n 0"*) echo "| q | 4 | pp127 | 306.50 ± 0.09 |" ;; *) echo "| q | 4 | tg128 @ d127 | 53.92 ± 0.04 |" ;; esac\n' > "$K/llama-bench.dot"
chmod +x "$K"/*
export CPUS=0 TEMP=$R/sys/class/thermal/thermal_zone0/temp SYSROOT=$R
G=$R/sys/devices/system/cpu/cpufreq/policy4/scaling_governor F=$R/sys/class/devfreq/fdab0000.npu
fresh() {
	printf 'lckfb,x\0rockchip,rk3588\0' > "$R/proc/device-tree/compatible"; : > "$R/dev/accel/accel0"
	echo 45000 > "$TEMP"; rm -f "$G"; echo ondemand > "$G"; echo 1000000000 > "$F/max_freq"; echo 200000000 > "$F/min_freq"
	echo 7 > "$R/proc/irq/100/smp_affinity_list"; echo "100: 0 0 fdab0000.npu" > "$R/proc/interrupts"
}
kit() { env "$@" bash "$K/run-modes.sh" "$T/m" > "$T/o" 2>&1; }
want() { grep -q -- "$1" "$T/o" || { bad "[$2] no line with: $1"; tail -30 "$T/o"; }; }
back() { [ "$(cat "$G") $(cat "$F/min_freq")" = "ondemand 200000000" ] || bad "[$1] not put back: $(cat "$G") $(cat "$F/min_freq")"; }
quick="REPS=3"

fresh; kit $quick; back whole
want "RULE Qwen3-0.6B: auto becomes both100, 55.10 against 46.20 tok/s, the same text; llama.cpp 53.92" whole
want "Qwen3-0.6B  llama     53.92 .*prompt   414" whole
want "Qwen3-1.7B auto 9e8fca7176bf8426 WRONG" whole
want "last  47.00" whole
grep -q "TEXT DIFFERS FROM" "$T/o" && bad "a text reads as different"
grep -q "^# end .*stopped" "$T/o" && bad "a whole session says it stopped"
fresh; kit $quick FAST=46.2; want "auto stays as it is" slower; want "cpu[48] is faster still at 54.00 with other weights" slower
fresh; kit $quick HEAT=0.4; want "STOP: the board reached 95 C" heat; want "RULE Qwen3-0.6B" heat; back heat
[ "$(grep -c '^1 Qwen3-0.6B both100' "$T/o")" = 0 ] || bad "ran on after the heat"
fresh; kit $quick BREAK=0.25; want "STOP: an NPU job failed" broken; back broken
[ "$(grep -c '^1 Qwen3-0.6B both40' "$T/o")" = 0 ] || bad "ran on after a failed job"
fresh; kit $quick LIMIT=30; want "STOP: the 30 s are used up" limit; back limit
fresh; rm "$R/dev/accel/accel0"; kit $quick; want "the CPU arms only" noaccel; want "no auto arm, nothing to decide" noaccel
grep -q "^1 Qwen3-0.6B both" "$T/o" && bad "an NPU arm ran without an NPU"
fresh; kit KEEP=1; want "not performance and this user cannot set it" governor; back governor
fresh; printf 'rockchip,rk3576\0' > "$R/proc/device-tree/compatible"; kit; want "not an RK3588" chip
fresh; sed -i 's/^exit 0$/sleep 1; exit 0/' "$K/charsiu_run"; bash "$K/run-modes.sh" "$T/m" > "$T/o" 2>&1 & p=$!
sleep 3; kill -TERM $p; wait $p; want "stopped: a signal" signal; back signal
[ $FAIL = 0 ] && echo "modes_kit_dry: ok" || echo "modes_kit_dry: FAILED"
exit $FAIL
