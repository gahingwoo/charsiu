#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# tools/rk3588_modes_kit.sh on a made-up RK3588 with stand-in binaries: it runs
# through and names the arm its rule should, and every way it stops early still
# prints the table and puts the governor and min_freq back: heat, an NPU job that
# failed, an NPU run that ends with a status (124, a signal, one that ignores
# TERM), a failed submit, the time limit with a board that will not cool, a
# signal, more signals while it finishes, a kill -9, a run nothing can end, no
# NPU, a governor it cannot set. KIT=FILE tests another version of the kit.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FAIL=0
bad() { echo "FAIL $*"; FAIL=1; }
K=$T/kit; R=$T/root; mkdir -p "$K" "$T/m" "$R/proc/device-tree" "$R/dev/accel" "$R/sys/class/thermal/thermal_zone0" \
	"$R/sys/class/devfreq/fdab0000.npu" "$R/sys/devices/system/cpu/cpufreq/policy4" "$R/proc/irq/100/fdab0000.npu"
cp "${KIT:-$HERE/tools/rk3588_modes_kit.sh}" "$K/run-modes.sh"; echo text > "$K/long.txt"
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
[ "$f" = "${RC:-none}" ] && exit 124
[ "$f" = "${SIG:-none}" ] && kill -TERM $$
[ "$f" = "${IGN:-none}" ] && { trap '' TERM; for i in $(seq 40); do sleep 1; done; }
[ "${CHARSIU_MODE:-}" = cpu ] && [ -n "${CPUFAIL:-}" ] && exit 1
exit 0
X
printf '#!/bin/sh\necho "logits fnv64 9e8fca7176bf8426"\n' > "$K/charsiu_ppl"
printf '#!/bin/sh\necho "MEMBW: 26.1 GB/s"\n' > "$K/charsiu_membw"
printf '#!/bin/sh\n[ -z "$SUBMIT" ] || echo "bench FAIL: a timed submit failed"\necho "x med 5700 min 5300 us, weights 27.1 GB/s"\n' > "$K/rk3588_gemm_bench"
printf '#!/bin/sh\ncase "$*" in *"-n 0"*) echo "| q | 4 | pp127 | 306.50 ± 0.09 |" ;; *) echo "| q | 4 | tg128 @ d127 | 53.92 ± 0.04 |" ;; esac\n' > "$K/llama-bench.dot"
chmod +x "$K"/*
export CPUS=0 TEMP=$R/sys/class/thermal/thermal_zone0/temp SYSROOT=$R
G=$R/sys/devices/system/cpu/cpufreq/policy4/scaling_governor F=$R/sys/class/devfreq/fdab0000.npu
fresh() {
	printf 'lckfb,x\0rockchip,rk3588\0' > "$R/proc/device-tree/compatible"; : > "$R/dev/accel/accel0"
	echo 45000 > "$TEMP"; rm -f "$G"; echo ondemand > "$G"; echo 1000000000 > "$F/max_freq"; echo 200000000 > "$F/min_freq"
	for d in 0 1; do mkdir -p "$R/sys/class/thermal/cooling_device$d"; done
	echo pwm-fan > "$R/sys/class/thermal/cooling_device1/type"; echo 2 > "$R/sys/class/thermal/cooling_device1/cur_state"; echo 3 > "$R/sys/class/thermal/cooling_device1/max_state"
	echo 7 > "$R/proc/irq/100/smp_affinity_list"; echo "100: 0 0 fdab0000.npu" > "$R/proc/interrupts"
}
kit() { env "$@" bash "$K/run-modes.sh" "$T/m" > "$T/o" 2>&1; }
want() { grep -q -- "$1" "$T/o" || { bad "[$2] no line with: $1"; tail -30 "$T/o"; }; }
# the stand-ins outlive a killed kit, as a real run would
none() { pkill -9 -f "$K/charsiu_run"; sleep 0.3; }
back() { [ "$(cat "$G") $(cat "$F/min_freq")" = "ondemand 200000000" ] || bad "[$1] not put back: $(cat "$G") $(cat "$F/min_freq")"; }
quick="REPS=3"

fresh; kit $quick; back whole
want "# fan: pwm-fan at 2 of 3" whole; want "# disk: .* free on" whole; want "# /dev/accel: .*accel0" whole; want "# put back and read back" whole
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
# 2: any status of an NPU arm ends the session; a CPU arm's does not
ended() { # NAME: both25 was the last arm to run
	back "$1"; want "RULE Qwen3-0.6B" "$1"
	[ "$(grep -c '^1 Qwen3-0.6B both40' "$T/o")" = 0 ] || bad "[$1] ran on after it"
}
fresh; kit $quick RC=0.25; want "STOP: Qwen3-0.6B both25 ended with status 124" status; ended status
fresh; kit $quick SIG=0.25; want "STOP: Qwen3-0.6B both25 ended with status 143" "a signal"; ended "a signal"
fresh; kit $quick SUBMIT=1; want "STOP: an NPU job failed in .*np.txt" submit; back submit
grep -q "^### \|^5-" "$T/o" && bad "[submit] ran on after it"
fresh; kit $quick CPUFAIL=1; want "Qwen3-0.6B cpu4 ended with status 1: left out" "a CPU arm"; want "auto becomes both100" "a CPU arm"; back "a CPU arm"
# 4: a run that ignores TERM is killed; one that nothing ends is the watchdog's
fresh; kit $quick IGN=0.25 RUNMAX=2 GRACE=1; want "STOP: Qwen3-0.6B both25 ended with status 137" "ignores TERM"; ended "ignores TERM"
mkdir -p "$T/stuck"; printf '#!/bin/bash\n[ "$1" = -k ] && shift 2\nshift\nexec "$@"\n' > "$T/stuck/timeout"; chmod +x "$T/stuck/timeout"
fresh; PATH="$T/stuck:$PATH" IGN=0.25 RUNMAX=2 GRACE=1 SLACK=1 setsid bash "$K/run-modes.sh" "$T/m" > "$T/o" 2>&1 & p=$!
for i in $(seq 40); do grep -q "end by the watchdog" "$T/o" 2>/dev/null && break; sleep 1; done
want "WATCHDOG: charsiu_run did not end" "nothing ends it"; want "RULE Qwen3-0.6B" "nothing ends it"; back "nothing ends it"
kill -0 $p 2>/dev/null || bad "[nothing ends it] the kit was not waiting, so this proved nothing"
kill -9 -- -$p 2>/dev/null; wait $p 2>/dev/null
none
fresh; IGN=0.25 setsid bash "$K/run-modes.sh" "$T/m" > "$T/o" 2>&1 & p=$!
for i in $(seq 40); do grep -q "Qwen3-0.6B both:" "$T/o" 2>/dev/null && break; sleep 0.2; done
kill -9 -- -$p; wait $p 2>/dev/null; sleep 3; want "WATCHDOG: the session is gone" "kill -9"; back "kill -9"
none
# 5: a board that will not cool uses up the time, and nothing starts in the end of it
fresh; echo 80000 > "$TEMP"; t0=$(date +%s); kit $quick LIMIT=8 RUNMAX=3 GRACE=1; t1=$(($(date +%s) - t0))
want "STOP: . of the 8 s are left and the next run may take [48]" limit; back limit
[ $t1 -le 8 ] || bad "[limit] took $t1 s of 8"
grep -q "^1 " "$T/o" && bad "[limit] started a run it had no time for"
fresh; kit $quick LIMIT=100; want "STOP: .* of the 100 s are left and the next run may take" "limit, cool"; back "limit, cool"
# the 0.6B files alone
mkdir "$T/m6"; cp "$T"/m/Qwen3-0.6B* "$T/m6/"; fresh; bash "$K/run-modes.sh" "$T/m6" > "$T/o" 2>&1
want "Qwen3-1.7B skipped" "0.6B alone"; want "RULE Qwen3-0.6B: auto becomes both100" "0.6B alone"; back "0.6B alone"
grep -q "RULE Qwen3-1.7B\|1.7B auto" "$T/o" && bad "[0.6B alone] a 1.7B arm ran"
fresh; rm "$R/dev/accel/accel0"; kit $quick; want "the CPU arms only" noaccel; want "no auto arm, nothing to decide" noaccel
grep -q "^1 Qwen3-0.6B both" "$T/o" && bad "an NPU arm ran without an NPU"
fresh; kit KEEP=1; want "not performance and this user cannot set it" governor; back governor
fresh; printf 'rockchip,rk3576\0' > "$R/proc/device-tree/compatible"; kit; want "not an RK3588" chip
fresh; sed -i 's/^exit 0$/sleep 1; exit 0/' "$K/charsiu_run"; bash "$K/run-modes.sh" "$T/m" > "$T/o" 2>&1 & p=$!
sleep 3; kill -TERM $p; wait $p; want "stopped: a signal" signal; back signal
# 3: the clocks go back first, and more signals while the table is made change nothing
mkdir -p "$T/slow"; printf '#!/bin/sh\nsleep 1\nexec %s "$@"\n' "$(command -v awk)" > "$T/slow/awk"; chmod +x "$T/slow/awk"
fresh; PATH="$T/slow:$PATH" bash "$K/run-modes.sh" "$T/m" > "$T/o" 2>&1 & p=$!
sleep 6; kill -TERM $p
for i in $(seq 60); do kill -0 $p 2>/dev/null || break; kill -TERM $p 2>/dev/null; sleep 0.1; done
wait $p; want "stopped: a signal" "more signals"; want "^# THE RULE" "more signals"; back "more signals"
a=$(grep -n "put back and read back" "$T/o" | cut -d: -f1) b=$(grep -n "^## medians" "$T/o" | cut -d: -f1)
[ "${a:-9999}" -lt "${b:-0}" ] || bad "[more signals] the table came before the clocks"
# and it says so when one will not go back
fresh; bash "$K/run-modes.sh" "$T/m" > "$T/o" 2>&1 & p=$!
sleep 3; rm "$G"; mkdir "$G"; kill -TERM $p; wait $p; want "NOT PUT BACK: .*scaling_governor" "cannot put back"; rmdir "$G"
[ $FAIL = 0 ] && echo "modes_kit_dry: ok" || echo "modes_kit_dry: FAILED"
exit $FAIL
