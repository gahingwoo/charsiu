#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# tools/cm5_rkllm/kit.py on a made-up CM5 with stand-ins for both runtimes: a
# whole round (mainline, vendor, mainline) ends in one table with the winner the
# stand-ins were given, and every way a session ends early (heat, an NPU error,
# the time limit, a signal, a kill) still prints the table and puts the
# governors back. rkllm_ask is the real program on tests/cm5_rkllm_stub.cpp.
#
#   cm5_rkllm_dry.sh RKLLM_ASK STUB_LIBRKLLMRT     tools/cm5_rkllm/ci_kit.sh runs it
set -u
ASK=$(readlink -f "$1") STUB=$(readlink -f "$2")
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FAIL=0; bad() { echo "FAIL $*"; FAIL=1; }
K=$T/kit R=$T/root M=$T/kit/models; mkdir -p "$K" "$M" "$T/slow"
cp "$HERE"/tools/cm5_rkllm/kit.py "$HERE"/tools/cm5_rkllm/boot-*.sh "$HERE"/tests/chat_quality.* "$HERE"/tests/corpus/long.txt "$K/"
cp "$ASK" "$K/rkllm_ask"; cp "$STUB" "$K/librkllmrt.so"
cat > "$K/charsiu_run" <<'X'
#!/usr/bin/env python3
import os, resource, sys, time
a = sys.argv[1:]
E = os.environ.get
if a[0] == "--version":
    sys.exit(print("stand-in"))
def opt(o, d=None): return a[a.index(o) + 1] if o in a else d
def put(s): sys.stdout.write(s); sys.stdout.flush()
n, cpu = int(opt("-n")), E("CHARSIU_NPU") == "0"
if "--chat" in a:
    ans = dict(l.rstrip("\n").split("\t") for l in open(E("FAKE_ANSWERS")))
    put(ans[opt("-p")] + "\n\n[load 1 ms | prompt 9 tok in 1 ms, 1.00 tok/s | gen 9 tok in 9 ms, 1.00 tok/s | peak 1 MB]\n")
    sys.exit()
p = len(open(opt("-f")).read()) // 4
if E("FAKE_HOT") and not cpu: open(E("FAKE_HOT"), "w").write("86000")
if E("FAKE_NPU_ERR") and not cpu: sys.stderr.write("charsiu NPU: 3 tasks failed on device 0\n")
if E("FAKE_DIE") and not cpu: sys.exit(1)
for r in range(int(opt("--repeat", 1))):
    if r: put("\n--- charsiu repeat %d ---\n" % (r + 1))
    t = time.monotonic(); time.sleep(0.04); t1 = time.monotonic()
    for i in range(n):
        put(" tok")
        e = time.monotonic() + 0.004
        while time.monotonic() < e: pass
    d = time.monotonic() - t1
    put("\n\n[load 5 ms | staging 3 ms | prompt %d tok in %.0f ms, 9 tok/s | gen %d tok in %.0f ms, %.2f tok/s | peak 9 MB]\n[first 2 tok]\n"
        % (p, (t1 - t) * 1e3, n, d * 1e3, n / d))
X
printf '#!/bin/sh\necho "4 threads: 11.92 GB/s"\n' > "$K/charsiu_membw"
chmod +x "$K"/charsiu_* "$K/rkllm_ask"
for m in 0.6B 1.7B; do echo "gguf $m" > "$M/Qwen3-$m-Q8_0.gguf"; echo "table $m" > "$M/Qwen3-$m-Q8_0.gguf.aclip"; echo "rkllm $m" > "$M/any-$m.rkllm"; done
python3 - "$K" "$M" "$T" <<'X'
import hashlib, json, os, re, sys
k, m, t = sys.argv[1:]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
L = []
for n in ("0.6B", "1.7B"):
    g, r = m + "/Qwen3-%s-Q8_0.gguf" % n, m + "/any-%s.rkllm" % n
    L.append(["Qwen3-" + n, os.path.basename(g), os.path.getsize(g), sha(g), sha(g + ".aclip"), os.path.getsize(r), sha(r)])
json.dump([L, sha(k + "/librkllmrt.so"), sha(k + "/charsiu_run")], open(t + "/test.json", "w"))
with open(t + "/answers", "w") as f:
    for q in open(k + "/chat_quality.txt"):
        q = q.rstrip("\n").split("\t")
        if len(q) == 3 and q[0][0] != "#":
            f.write("%s\tThe answer: %s.\n" % (q[2], " and ".join(re.sub(r"\*", "", x) for x in q[1].split(":")[1].split("|")[:2])))
X
export SYSROOT=$R KIT_TEST=$T/test.json FAKE_ANSWERS=$T/answers FG=1 N=30 REPS=3 DMESG=$T/dmesg PYTHONDONTWRITEBYTECODE=1
printf '#!/bin/sh\ncat "%s/klog"\n' "$T" > "$T/dmesg"; chmod +x "$T/dmesg"
P=$R/sys/devices/system/cpu/cpufreq V=$R/sys/class/devfreq/27700000.npu Z=$R/sys/class/thermal/thermal_zone0/temp
boot() { # mainline|vendor ID
	rm -rf "$R"; : > "$T/klog"
	mkdir -p "$P/policy0" "$P/policy4" "$P/ondemand" "$(dirname "$Z")" "$R/proc/device-tree" "$R/proc/sys/kernel/random" "$R/dev"
	printf 'armsom,cm5-io\0rockchip,rk3576\0' > "$R/proc/device-tree/compatible"; echo "$2" > "$R/proc/sys/kernel/random/boot_id"
	for p in 0 4; do echo ondemand > "$P/policy$p/scaling_governor"; echo 2208000 > "$P/policy$p/scaling_max_freq"; done
	echo 25 > "$P/ondemand/up_threshold"; echo 45000 > "$Z"; : > "$R/dev/cpu_dma_latency"
	if [ "$1" = mainline ]; then echo 7.3.9-edge > "$R/proc/sys/kernel/osrelease"; mkdir -p "$R/dev/accel" "$R/sys/kernel/debug/clk/scmi_clk_npu"; : > "$R/dev/accel/accel0"; echo 594000000 > "$R/sys/kernel/debug/clk/scmi_clk_npu/clk_rate"
	else echo 6.1.172-vendor > "$R/proc/sys/kernel/osrelease"; mkdir -p "$V/userspace"; echo rknpu_ondemand > "$V/governor"; echo 950000000 > "$V/cur_freq"; ln -s ../cur_freq "$V/userspace/set_freq"; echo "300000000 500000000 600000000 950000000" > "$V/available_frequencies"; fi
}
kit() { b=$1; shift; env "$@" sh "$K/boot-$b.sh" > "$T/o" 2>&1; }
want() { grep -qE -- "$1" "$T/o" || { bad "[$2] no line with: $1"; tail -45 "$T/o"; }; }
wont() { grep -qE -- "$1" "$T/o" && { bad "[$2] a line with: $1"; grep -E -- "$1" "$T/o" | head -3; }; }
back() { [ "$(cat "$P"/policy*/scaling_governor | sort -u) $(cat "$P/ondemand/up_threshold")" = "ondemand 25" ] || bad "[$1] the CPU governor was not put back"
	[ ! -d "$V" ] || [ "$(cat "$V/governor")" = rknpu_ondemand ] || bad "[$1] the NPU governor was not put back"; [ ! -e "$K/out/saved-clocks.json" ] || bad "[$1] saved clocks are left"; }

boot mainline aaaa; kit vendor; want "this is the mainline boot" "wrong boot"
mv "$K/long.txt" "$T/"; kit mainline; want "missing long.txt" "missing file"; mv "$T/long.txt" "$K/"
mkdir "$R/proc/77"; echo charsiu_serve > "$R/proc/77/comm"; kit mainline; want "running already: charsiu_serve .77" "busy board"; rm -r "$R/proc/77"
kit mainline; back first
want "chat Qwen3-1.7B: 30/30 passed.*PASS" first; want "session -  vendor +NOT MEASURED" first
want "rkllm-max +NOT MEASURED" first; want "NEXT: boot the vendor" first; want "^Qwen3-0.6B +145 +charsiu .*594,perf .* [01]\.[0-9]+ +30/30" first; wont "FAILED|Error" first
boot vendor bbbb; kit vendor; back vendor
want "chat Qwen3-0.6B: 30/30 passed.*PASS" vendor; want "too low" vendor; want "NEXT: boot mainline again" vendor
want "^Qwen3-1.7B +[0-9]+ +rkllm-near .*600,perf +3 " vendor; want "rkllm-max .*950,perf" vendor; wont "FAILED|Error" vendor
boot mainline cccc; kit mainline; back third; cp "$T/o" "$T/whole"
want "round is complete" third; want "session 3 +mainline boot cccc.*complete" third; wont "too low|NOT MEASURED|NOT STABLE|FAILED|Error" third
want "^Qwen3-0.6B p580 charsiu against rkllm-max: first token charsiu ahead by [0-9]+%; decode charsiu ahead" third
want "^Qwen3-1.7B +560 +charsiu +7.3.9-edge +594,perf +6 " third
boot vendor dddd; kit vendor FAKE_RK_LOOPS=1 REPS=1; want "round-02" "next round"; back loops
want "chat Qwen3-0.6B: 0/30 passed, 30 broken" loops; want "rkllm-near .*withheld: it fails" loops
want "charsiu +NOT MEASURED" "no old number"; want "not both measured in this round" "no old number"

mv "$M/any-1.7B.rkllm" "$T/"; rm -rf "$K/out"          # one model from here on
kit vendor REPS=1; want "not measured here, missing: Qwen3-1.7B" "one model"
mv "$M/Qwen3-1.7B-Q8_0.gguf" "$T/"
boot mainline eeee
kit mainline FAKE_HOT="$Z"; want "STOP: the board reached 86 C" heat; want "what can be said" heat; back heat
wont "^3 Qwen3-0.6B" heat; wont "^Qwen3-0.6B +[0-9]+ +charsiu " heat
echo 45000 > "$Z"; kit mainline FAKE_NPU_ERR=1; want "STOP: an NPU job failed" "npu error"; back "npu error"
kit mainline FAKE_DIE=1 REPS=1; want "charsiu: FAILED: exit 1" "a run that dies"; want "STOP: no timed run worked" "a run that dies"; want "charsiu +NOT MEASURED" "a run that dies"; back dies
kit mainline LIMIT=60; want "STOP: the 60 s are used up" limit; back limit
echo ondemand > "$P/policy4/scaling_governor"; rm "$R/dev/cpu_dma_latency"; kit mainline; want "STOP: cannot hold" latency; back latency; : > "$R/dev/cpu_dma_latency"
sh "$K/boot-mainline.sh" > "$T/o" 2>&1 & p=$!; sleep 9; pkill -TERM -f "$K/kit.py mainline|kit.py mainline"; wait $p
want "STOP: signal 15" signal; want "what can be said" signal; back signal
sh "$K/boot-mainline.sh" > "$T/o" 2>&1 & p=$!; sleep 9; grep -q performance "$P/policy0/scaling_governor" || bad "[kill] it had not begun"
pkill -KILL -f "kit.py mainline"; wait $p; want "governors as found: ondemand" kill; back kill
rm -rf "$K/out"; kit mainline; boot vendor ffff; kit vendor FAKE_RK_MORE=3; want "NOT COMPARABLE, prompt tokens" tokens
echo "=== the table of a whole round, stand-ins, so the numbers mean nothing"; sed -n '/^## charsiu/,$p' "$T/whole"
[ $FAIL = 0 ] && echo "cm5_rkllm_dry: ok" || echo "cm5_rkllm_dry: FAILED"
exit $FAIL
