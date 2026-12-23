#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""charsiu against Rockchip's rkllm on a CM5, one boot at a time: README.txt.

    kit.py check mainline|vendor    are the files and the boot right
    kit.py mainline|vendor          measure (boot-*.sh starts it)
    kit.py table [ROUND_DIR]        the table again
    kit.py gate, kit.py restore     used by the kit itself

Environment: MODELS=dir:dir  REPS=5  N=128  GATE=60 (C, a run starts below it)
COOL=1200 (s of waiting for that, a session)  HOT=85 (C)  LIMIT=5400 (s)
"""
import fcntl
import glob
import hashlib
import json
import os
import re
import select
import signal
import statistics
import struct
import subprocess
import sys
import time

KIT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(KIT, "out")
SYS = os.environ.get("SYSROOT", "")        # a made-up /sys, /proc and /dev, for a dry run


def knob(name, default):
    return int(os.environ.get(name, default))


REPS, N = knob("REPS", 5), knob("N", 128)
GATE, COOL, HOT, LIMIT = knob("GATE", 60), knob("COOL", 1200), knob("HOT", 85), knob("LIMIT", 5400)
KILL = HOT + 10             # a run under way may finish above HOT; not above this
CTX = 1024                  # what the .rkllm files were converted for
NEAR = 594000000            # the NPU clock mainline's device tree sets
PROMPTS = [("p580", 580), ("p2240", 2240)]      # about 128 and 500 tokens
VDEV = SYS + "/sys/class/devfreq/27700000.npu"

# model, gguf, its size and sha256, its step table's sha256, the .rkllm's size and sha256
MODELS = [
    ("Qwen3-0.6B", "Qwen3-0.6B-Q8_0.gguf", 804753632,
     "361cc68159042c36ebff7715dc5a2e4612153e88f3e9c9c234820849d6dc9e1d",
     "4b7ef7c9abcf109459ae4b971f2c05160811feee41e17ab58ca8d9fd7bedf0ee",
     716056374, "ccaa2013808fb7d5a0e684c9506978543df5ebe4af86a677d4d5c52a2a15c5c8"),
    ("Qwen3-1.7B", "Qwen3-1.7B-Q8_0.gguf", 1834426944,
     "0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd",
     "23787be0ef9cd08255ca787729f1e26761e3466bb936bea59652784af91a28a2",
     1673314230, "22206814111d24f8fd7b57f000732ce396c72ce147dccca57cc41093561667a9"),
]
LIBSHA = "f25e9b099db08aaacd0a3ac62b4697d3951d6ae61ae41ea09f6702cfa89eb32c"
RUNSHA = "f6f46869aff2f3f2e828c097fe8aaf8f7c1fa521eb5ef88b9a2bdcbe452759ef"
if os.environ.get("KIT_TEST"):              # the dry run's files, with their own sums
    with open(os.environ["KIT_TEST"]) as _f:
        MODELS, LIBSHA, RUNSHA = json.load(_f)

# what `charsiu run` sets on an RK3576 (scripts/charsiu-runner, v0.4.1)
CHARSIU = dict(CHARSIU_NPU="1", CHARSIU_NPU_QUANT="1", CHARSIU_NPU_W4V="1", CHARSIU_WCACHE="1",
               CHARSIU_NPU_KMAX="1024", CHARSIU_NPU_W4_GROUP="1024", CHARSIU_NPU_MAXN="262144",
               CHARSIU_COEF_ELEMS="65536", CHARSIU_CPUS="4-7")
ARMS = {"mainline": ["charsiu", "charsiu-spec"], "vendor": ["rkllm-near", "rkllm-max"]}


def rd(path, default=""):
    try:
        with open(path) as f:
            return f.read().replace("\0", " ").strip()
    except (OSError, UnicodeDecodeError):
        return default


def wr(path, value):
    try:
        with open(path, "w") as f:
            f.write(value + "\n")
        return True
    except OSError as e:
        print("# cannot write %s to %s: %s" % (value, path, e))
        return False


def say(*a):
    print(*a, flush=True)


def temp():
    t = [int(x) / 1000 for x in (rd(p) for p in
         glob.glob(SYS + "/sys/class/thermal/thermal_zone*/temp")) if x.lstrip("-").isdigit()]
    return max(t) if t else None


def available_mb():
    m = re.search(r"MemAvailable:\s+(\d+)", rd("/proc/meminfo"))
    return int(m.group(1)) / 1024 if m else 0


# ---------------------------------------------------------------- the files

def sha(path):
    """sha256, remembered by size and time: a model is 2 GB."""
    st, cache = os.stat(path), os.path.join(OUT, "sha256.json")
    key = "%s:%d:%d" % (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    known = json.loads(rd(cache, "{}") or "{}")
    if key not in known:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        known[key] = h.hexdigest()
        os.makedirs(OUT, exist_ok=True)
        wr(cache, json.dumps(known))
    return known[key]


def places():
    return [d for d in os.environ.get("MODELS", os.path.join(KIT, "models")).split(":") if d]


def find(kind):
    """(models this boot can run, what is missing). The 0.6B is required."""
    have, missing = {}, []
    for name, gguf, gsize, gsha, asha, rsize, rsha in MODELS:
        path = None
        why = ""
        if kind == "vendor":
            for p in (q for d in places() for q in sorted(glob.glob(d + "/*.rkllm"))):
                if os.path.getsize(p) == rsize and sha(p) == rsha:
                    path = p
                    break
            why = "a .rkllm with sha256 %s..." % rsha[:12]
        else:
            for p in (os.path.join(d, gguf) for d in places()):
                if not os.path.isfile(p):
                    continue
                if os.path.getsize(p) != gsize or sha(p) != gsha:
                    why = "%s is another file (sha256 not %s...)" % (p, gsha[:12])
                elif not os.path.isfile(p + ".aclip") or sha(p + ".aclip") != asha:
                    why = "%s.aclip (release aclip-1, sha256 %s...)" % (p, asha[:12])
                else:
                    path = p
                    break
            why = why or gguf
        if path:
            have[name] = path
        else:
            missing.append("%s: %s" % (name, why))
    return have, missing


def control_model():
    """The control's file is the 0.6B gguf, which both boots need."""
    name, gguf, gsize, gsha = MODELS[0][:4]
    for p in (os.path.join(d, gguf) for d in places()):
        if os.path.isfile(p) and os.path.getsize(p) == gsize and sha(p) == gsha:
            return p
    return None


def busy():
    """Another model runner, which would share the NPU and the CPUs."""
    r = []
    for d in glob.glob(SYS + "/proc/[0-9]*"):
        c = rd(d + "/comm")
        if re.match(r"(charsiu_(run|serve|ppl|calib)|rkllm_|llm_demo|llama-)", c):
            r.append("%s (%s)" % (c, os.path.basename(d)))
    return r


def check(kind):
    """What stops this session, as sentences, and the models it has."""
    bad = []
    chip = rd(SYS + "/proc/device-tree/compatible")
    if "rockchip,rk3576" not in chip:
        bad.append("not an RK3576 (%s)" % (chip or "no device tree"))
    mainline, vendor = os.path.exists(SYS + "/dev/accel/accel0"), os.path.isdir(VDEV)
    if kind == "mainline" and not mainline:
        bad.append("no /dev/accel/accel0: " + ("this is the vendor boot, run boot-vendor.sh"
                                               if vendor else "rocket did not bind the NPU"))
    if kind == "vendor" and not vendor:
        bad.append("no rknpu devfreq: " + ("this is the mainline boot, run boot-mainline.sh"
                                           if mainline else "the vendor driver did not bind the NPU"))
    if temp() is None:
        bad.append("no temperature can be read, so nothing would stop the board at %d C" % HOT)
    if os.geteuid() and not SYS:
        bad.append("run as root: the governors have to be set")
    need = ["charsiu_run", "charsiu_membw", "chat_quality.sh", "chat_quality.py",
            "chat_quality.txt", "long.txt"]
    for f in need + (["rkllm_ask", "librkllmrt.so"] if kind == "vendor" else []):
        if not os.path.isfile(os.path.join(KIT, f)):
            bad.append("missing " + f)
    for f, want, what in (("charsiu_run", RUNSHA, "v0.4.1's"),
                          ("librkllmrt.so", LIBSHA, "release-v1.3.1's")):
        p = os.path.join(KIT, f)
        if os.path.isfile(p) and (kind == "vendor" or f != "librkllmrt.so") and sha(p) != want:
            bad.append("%s is not %s" % (f, what))
    if kind == "vendor" and not bad:
        r = subprocess.run([KIT + "/rkllm_ask", KIT + "/librkllmrt.so", "symbols"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode:
            bad.append("rkllm_ask cannot use librkllmrt.so: " + r.stdout.decode(errors="replace").strip())
    have, missing = find(kind)
    if not have:
        bad.append("no model; missing " + "; ".join(missing))
    if not control_model():
        bad.append("the control needs %s in both boots" % MODELS[0][1])
    if busy():
        bad.append("something is running already: " + ", ".join(busy()))
    return bad, have, missing


# ---------------------------------------------------- heat, time, the clocks

class Stop(Exception):
    pass


def gate():
    """Wait for GATE. False: the session is over (heat, or stopped before)."""
    cool, stopf = os.path.join(OUT, "cool"), os.path.join(OUT, "stop")
    left = float(rd(cool, str(COOL)) or 0)
    while True:
        t = temp()
        if os.path.exists(stopf):
            return False
        if t is None or t >= HOT:
            wr(stopf, "the board reached %s C" % (t and round(t)))
            return False
        if t < GATE or left <= 0:
            return True
        time.sleep(1)
        left -= 1
        wr(cool, str(left))


def governors():
    return sorted(glob.glob(SYS + "/sys/devices/system/cpu/cpufreq/policy*/scaling_governor"))


def boot_id():
    return rd(SYS + "/proc/sys/kernel/random/boot_id") or rd("/proc/sys/kernel/random/boot_id")


SAVED = os.path.join(OUT, "saved-clocks.json")


def save_clocks():
    """Ondemand's own settings too: leaving ondemand resets them."""
    old = [(p, rd(p)) for p in governors()]
    for p in (glob.glob(SYS + "/sys/devices/system/cpu/cpufreq/ondemand/*") +
              glob.glob(SYS + "/sys/devices/system/cpu/cpufreq/policy*/ondemand/*")):
        if os.access(p, os.W_OK) and rd(p):
            old.append((p, rd(p)))
    if os.path.isdir(VDEV):
        old.append((VDEV + "/governor", rd(VDEV + "/governor")))
    wr(SAVED, json.dumps({"boot": boot_id(), "old": old}))


def restore():
    try:
        s = json.loads(rd(SAVED) or "{}")
    except ValueError:
        s = {}
    if not s:
        return
    if s["boot"] == boot_id():
        for p, v in s["old"]:
            wr(p, v)
        say("# governors as found: " + ", ".join(sorted({rd(p) for p in governors()})))
    os.unlink(SAVED)


def set_npu(arm):
    """The vendor NPU at the arm's clock; the clock it says it has."""
    opp = sorted(int(x) for x in rd(VDEV + "/available_frequencies").split() if x.isdigit())
    if not opp:
        raise Stop("the vendor NPU lists no clocks")
    hz = opp[-1] if arm == "rkllm-max" else min(opp, key=lambda f: abs(f - NEAR))
    wr(VDEV + "/governor", "userspace")
    wr(VDEV + "/userspace/set_freq", str(hz))
    time.sleep(0.3)
    if rd(VDEV + "/cur_freq") != str(hz):
        raise Stop("the NPU is at %s Hz, not %d" % (rd(VDEV + "/cur_freq"), hz))


def npu_mhz():
    d = SYS + "/sys/kernel/debug/clk/"
    for f in (d + "scmi_clk_npu/clk_rate", d + "clk_rknn_dsu0/clk_rate"):
        if rd(f).isdigit() and int(rd(f)) > 250000000:
            return int(rd(f)) / 1e6
    c = rd(VDEV + "/cur_freq")
    return int(c) / 1e6 if c.isdigit() else None


NPU_ERR = re.compile(r"(rocket|rknpu|iommu|\.npu).*(timed out|timeout|fault|soft reset)", re.I)


def kernel_errors():
    try:
        r = subprocess.run([os.environ.get("DMESG", "dmesg")], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL)
    except OSError:
        return 0
    return len([x for x in r.stdout.decode(errors="replace").splitlines() if NPU_ERR.search(x)])


# ------------------------------------------------------------- one measured run

MARK = re.compile(rb"\n--- (?:charsiu )?repeat \d+ ---\n")
LINE = re.compile(r"prompt (\d+) tok in ([\d.]+) ms.*\| gen (\d+) tok in [\d.]+ ms, ([\d.]+) tok/s")
TICK = os.sysconf("SC_CLK_TCK")
child = None


def cpu_s(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            v = f.read().rsplit(")", 1)[1].split()
        return (int(v[11]) + int(v[12])) / TICK
    except (OSError, IndexError):
        return None


def kill_child():
    if child and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(20)
        except (OSError, subprocess.TimeoutExpired):
            pass


def start(cmd, env, errfile, stdout):
    """The child gets every CPU back: this program keeps to the small ones."""
    global child
    e = {k: v for k, v in os.environ.items() if not k.startswith("CHARSIU_")}
    e.update(env, XDG_CACHE_HOME=os.path.join(KIT, "cache"))
    allcpu = range(os.cpu_count() or 1)
    child = subprocess.Popen(cmd, env=e, stdout=stdout, stderr=errfile, stdin=subprocess.DEVNULL,
                             start_new_session=True,
                             preexec_fn=lambda: os.sched_setaffinity(0, allcpu))
    return child


def measure(cmd, env, base, limit=300):
    """Run cmd, whose stdout has a marker before every repeat, and time the last
    one from outside: the same clock for both runtimes."""
    before, low, hot, mhz = available_mb(), 1e9, 0.0, None
    chunks, size, data = [], 0, b""
    err = open(base + ".err", "wb")
    p = start(cmd, env, err, subprocess.PIPE)
    fd, t0, tslow, why = p.stdout.fileno(), time.monotonic(), 0, None
    while True:
        ready = select.select([fd], [], [], 0.1)[0]
        now = time.monotonic()
        if ready:
            b = os.read(fd, 65536)
            if not b:
                break
            data += b
            size += len(b)
            chunks.append((now, size, cpu_s(p.pid)))
            if len(chunks) == 20:
                mhz = npu_mhz()
        if now - tslow > 0.4:
            tslow, low = now, min(low, available_mb())
            hot = max(hot, temp() or 0)
            if len(chunks) > 20:
                mhz = npu_mhz() or mhz
            if hot >= KILL or now - t0 > limit:
                why = "%d C" % hot if hot >= KILL else "no end after %d s" % limit
                kill_child()
                break
    p.stdout.close()
    rusage = os.wait4(p.pid, 0) if p.returncode is None else None
    if rusage:
        p.returncode = os.waitstatus_to_exitcode(rusage[1])
    err.close()
    with open(base + ".out", "wb") as f:
        f.write(data)
    r = {"start_c": round(temp() or 0), "hot_c": round(hot), "rc": p.returncode,
         "npu_mhz": mhz, "drop_mb": round(max(0, before - low)),
         "rss_mb": round(rusage[2].ru_maxrss / 1024) if rusage else None}
    marks, tail = list(MARK.finditer(data)), data.rfind(b"\n\n[load ")
    m = LINE.search(data[tail:].decode(errors="replace")) if tail >= 0 else None
    if why or p.returncode or not m or not marks or marks[-1].end() >= tail:
        with open(base + ".err", "rb") as f:
            last = f.read().decode(errors="replace").strip().splitlines()[-1:]
        r["failed"] = why or "exit %s, %s" % (p.returncode, " ".join(last)[:120])
        return r
    b = marks[-1].end()
    t_mark = next(c for c in chunks if c[1] >= b)
    first = next(c for c in chunks if c[1] > b)
    last = next(c for c in chunks if c[1] >= tail)
    gen, span = int(m.group(3)), last[0] - first[0]
    r.update(prompt_tok=int(m.group(1)), gen=gen, ttft_ms=round((first[0] - t_mark[0]) * 1e3, 1),
             own_prompt_ms=float(m.group(2)), own_tps=float(m.group(4)),
             tps=round((gen - 1) / span, 2) if span > 0 else None,
             cores=round((last[2] - first[2]) / span, 2) if span > 0 and first[2] and last[2] else None,
             text=hashlib.sha256(data[b:tail]).hexdigest()[:10],
             says=" ".join(data[b:tail].decode(errors="replace").split())[:110])
    if r["tps"] is None:
        r["failed"] = "the text came all at once"
    return r


# ----------------------------------------------------------------- a session

class Session:
    def __init__(self, kind, have, missing):
        self.kind, self.have, self.missing = kind, have, missing
        self.t0 = time.monotonic()
        me = {"kit": sha(__file__), "n": N}
        self.dir, self.k = pick_round(kind, me)
        self.path = os.path.join(self.dir, "%d-%s.jsonl" % (self.k, kind))
        self.files = os.path.join(self.dir, "%d-%s" % (self.k, kind))
        os.makedirs(self.files)
        for f in ("cool", "stop"):
            if os.path.exists(os.path.join(OUT, f)):
                os.unlink(os.path.join(OUT, f))
        self.errors, self.good = kernel_errors(), 0
        self.rec(type="session", kind=kind, boot=boot_id()[:8],
                 kernel=rd(SYS + "/proc/sys/kernel/osrelease") or os.uname().release,
                 board=rd(SYS + "/proc/device-tree/model"), when=time.strftime("%F %T %Z"),
                 missing=missing, me=me,
                 cpu_max=[rd(p.replace("scaling_governor", "scaling_max_freq")) for p in governors()],
                 ddr=rd(SYS + "/sys/kernel/debug/clk/scmi_clk_ddr/clk_rate"),
                 was=[rd(p) for p in governors()])

    def rec(self, **k):
        with open(self.path, "a") as f:
            f.write(json.dumps(k) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def may(self, seconds=90):
        if time.monotonic() - self.t0 > LIMIT - seconds:
            raise Stop("the %d s are used up" % LIMIT)
        if not gate():
            raise Stop(rd(os.path.join(OUT, "stop"), "heat"))

    def after(self, base=None):
        """What ends a session behind a run."""
        t = temp()
        if t is None or t >= HOT:
            raise Stop("the board reached %s C" % (t and round(t)))
        if base and re.search(r"timed out|failed on (device|core)", rd(base + ".err")):
            raise Stop("an NPU job failed, see %s.err; reboot before using the NPU again" % base)
        if kernel_errors() > self.errors:
            raise Stop("the kernel logged an NPU error (dmesg); reboot before using the NPU again")

    def one(self, arm, model, prompt, rep, cmd, env):
        self.may()
        if arm.startswith("rkllm"):
            set_npu(arm)
        t = temp()
        base = os.path.join(self.files, "%s-%s-%s-%s" % (arm, model, prompt, rep))
        r = measure(cmd, env, base)
        gov = "/".join(sorted({rd(p) for p in governors()}))
        r["start_c"] = round(t or 0)
        self.good += arm != "control" and "failed" not in r
        if r["hot_c"] >= HOT:
            r["failed"] = "ran at %d C" % r["hot_c"]
        self.rec(type="run", arm=arm, model=model, prompt=prompt, rep=rep, governor=gov, **r)
        say("%s %s %s %s: %s" % (rep, model, prompt, arm, "FAILED: " + r["failed"] if "failed" in r else
            "%.0f ms to the first of %d+%d tokens, %.2f tok/s, %s cores, %s MB, text %s, NPU %s MHz, %d-%d C"
            % (r["ttft_ms"], r["prompt_tok"], r["gen"], r["tps"], r["cores"], r["rss_mb"], r["text"],
               r["npu_mhz"] and round(r["npu_mhz"]), r["start_c"], r["hot_c"])))
        self.after(base)

    def control(self, rep):
        self.one("control", MODELS[0][0], "p580", rep,
                 [KIT + "/charsiu_run", control_model(), "-t", "4", "-c", str(CTX), "-n", "48", "--temp", "0",
                  "--ignore-eos", "-q", "--spec", "0", "--repeat", "2", "-f", OUT + "/p580.txt"],
                 {"CHARSIU_NPU": "0", "CHARSIU_CPUS": "4-7"})
        self.may()
        e = dict(os.environ, CHARSIU_THREADS="4", CHARSIU_SECONDS="3")
        r = subprocess.run([KIT + "/charsiu_membw"], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           preexec_fn=lambda: os.sched_setaffinity(0, big_cpus()))
        m = re.findall(r"([\d.]+) GB/s", r.stdout.decode(errors="replace"))
        if m:
            self.rec(type="membw", rep=rep, gbs=float(m[-1]))
            say("%s control: memory read %s GB/s" % (rep, m[-1]))
        self.after()

    def timed(self, arm, model, prompt, rep):
        f, text = self.have[model], "%s/%s.txt" % (OUT, prompt)
        if arm.startswith("rkllm"):
            self.one(arm, model, prompt, rep, [KIT + "/rkllm_ask", KIT + "/librkllmrt.so", f, "time", text,
                                               str(N), "2", str(CTX)], {})
        else:
            self.one(arm, model, prompt, rep,
                     [KIT + "/charsiu_run", f, "-t", "4", "-c", str(CTX), "-n", str(N), "--temp", "0",
                      "--ignore-eos", "-q", "--repeat", "2", "-f", text] +
                     (["--spec", "0"] if arm == "charsiu" else []), CHARSIU)

    def chat(self, model):
        """The fifteen questions, greedy and sampled, one judge for both."""
        self.may()
        d = os.path.join(self.files, "chat-" + model)
        os.makedirs(d)
        gatecmd = "%s %s/kit.py gate" % (sys.executable, KIT)
        log = d + ".txt"
        if self.kind == "vendor":
            set_npu("rkllm-max")
            for p in ("greedy", "sampled"):
                with open(log, "ab") as f:
                    start([KIT + "/rkllm_ask", KIT + "/librkllmrt.so", self.have[model], "chat",
                           KIT + "/chat_quality.txt", d, "128", str(CTX), p], {"KIT_GATE": gatecmd}, f, f)
                    self.wait_chat()
            score = judge(d, log)
        else:
            wrap = os.path.join(OUT, "gated_run")
            wr(wrap, "#!/bin/sh\n[ \"$1\" = --version ] && exec '%s/charsiu_run' --version\n%s || exit 75\n"
                     "exec '%s/charsiu_run' \"$@\" -c %d\n" % (KIT, gatecmd, KIT, CTX))
            os.chmod(wrap, 0o755)
            with open(log, "wb") as f:
                start(["sh", KIT + "/chat_quality.sh", self.have[model]] +
                      ["%s=%s" % x for x in CHARSIU.items()], {"CHARSIU_RUN": wrap, "CQ_OUT": d}, f, f)
                self.wait_chat()
            m = re.search(r"chat_quality: (\d+)/(\d+) passed, (\d+) broken, (\d+) missed", rd(log))
            score = [int(x) for x in m.groups()] if m else [0, 0, 0, 0]
        if os.path.exists(OUT + "/stop"):
            score = [0, 0, 0, 0]
        ok = score[1] == 30 and score[2] == 0 and score[3] <= 2
        self.rec(type="chat", model=model, passed=score[0], total=score[1], broken=score[2],
                 missed=score[3], ok=ok)
        say(rd(log))
        say("chat %s: %d/%d passed, %d broken, %d missed: %s" % (model, *score, "PASS" if ok else "FAIL"))
        for e in glob.glob(d + "/*.err"):
            self.after(e[:-4])
        self.after()

    def wait_chat(self):
        end = time.monotonic() + 1500
        while child.poll() is None:
            time.sleep(0.5)
            if (temp() or 0) >= KILL or time.monotonic() > end:
                kill_child()

    def go(self):
        if self.missing:
            say("# not measured here, missing: " + "; ".join(self.missing))
        with open(KIT + "/long.txt") as f:
            long = " ".join(f.read().split("\n"))
        for name, size in PROMPTS:
            with open("%s/%s.txt" % (OUT, name), "w") as f:
                f.write(long[:size])
        self.control(0)
        for m in self.have:
            self.chat(m)
        todo = [(a, m, p) for m in self.have for p, _ in PROMPTS for a in ARMS[self.kind]]
        for rep in range(1, REPS + 1):          # every other repeat backwards
            for a, m, p in todo if rep % 2 else todo[::-1]:
                self.timed(a, m, p, rep)
            if not self.good:
                raise Stop("no timed run worked")
            self.control(rep)


def big_cpus():
    n = os.cpu_count() or 1
    return range(4, 8) if n >= 8 else range(n)


def judge(d, log):
    score = [0, 0, 0, 0]
    with open(log, "a") as f:
        for p in ("greedy", "sampled"):
            for line in rd(KIT + "/chat_quality.txt").splitlines():
                q = line.split("\t")
                if line.startswith("#") or len(q) < 3:
                    continue
                o = "%s/%s.%s.out" % (d, p, q[0])
                v = "FAIL: no reply"
                if os.path.exists(o):
                    v = subprocess.run([sys.executable, KIT + "/chat_quality.py", o, q[1], "128"],
                                       stdout=subprocess.PIPE).stdout.decode().strip()
                score[1] += 1
                score[0 if v == "ok" else 3 if v.startswith("MISS") else 2] += 1
                f.write("%-5s %-7s %-11s | %s\n" % ("PASS" if v == "ok" else v, p, q[0], " ".join(
                    rd(o).rpartition("\n\n[load ")[0].split())[:90]))
    return score


# ---------------------------------------------------------------- rounds, table

def load(d):
    """The sessions of a round, in order: dicts with their records."""
    r = []
    for p in sorted(glob.glob(d + "/[0-9]*.jsonl"), key=lambda p: int(os.path.basename(p).split("-")[0])):
        recs = [json.loads(x) for x in rd(p).splitlines() if x.endswith("}")]
        s = dict(recs[0], k=int(os.path.basename(p).split("-")[0]), recs=recs[1:])
        s["end"] = next((x for x in recs if x["type"] == "end"), {"stopped": "it was killed"})
        r.append(s)
    return r


def rounds():
    return sorted(glob.glob(OUT + "/round-*"))


def pick_round(kind, me):
    """A round is mainline, vendor, mainline. A session that does not fit the last
    one, or comes from a changed kit, starts the next: old numbers never fill in."""
    last = rounds()[-1:]
    if last and os.environ.get("ROUND") != "new":
        s = load(last[0])
        done = [x["kind"] for x in s if not x["end"]["stopped"]]
        same = all(x["me"] == me for x in s)
        if same and s and (kind == "vendor" and "vendor" not in done and "mainline" in done or
                           kind == "mainline" and "vendor" in done and done[-1] == "vendor"):
            return last[0], len(s) + 1
    d = "%s/round-%02d" % (OUT, len(rounds()) + 1)
    os.makedirs(d)
    return d, 1


def med(v):
    return statistics.median(v)


def spread(v, f):
    return "%s (%s-%s)" % (f % med(v), f % min(v), f % max(v))


def table(d):
    ss = load(d)
    say("\n## charsiu v0.4.1 against rkllm 1.3.1 on this board, %s" % os.path.basename(d))
    for s in ss:
        say("session %d  %-8s boot %s  kernel %s  %s  %s" % (s["k"], s["kind"], s["boot"], s["kernel"], s["when"],
            "STOPPED EARLY: " + s["end"]["stopped"] if s["end"]["stopped"] else "complete"))
    kinds = [s["kind"] for s in ss]
    for k in ("mainline", "vendor"):
        if k not in kinds:
            say("session -  %-8s NOT MEASURED in this round" % k)
    if len({tuple(s["cpu_max"]) for s in ss}) > 1:
        say("NOTE the CPU's highest clock is not the same in every boot: %s" % [s["cpu_max"] for s in ss])
    if len({s["ddr"] for s in ss if s["ddr"]}) > 1:
        say("NOTE the DRAM clock is not the same in every boot: %s" % [s["ddr"] for s in ss])

    def runs(arm, model=None, prompt=None, sess=None):
        return [r for s in ss for r in s["recs"] if r["type"] == "run" and r["arm"] == arm and "failed" not in r
                and model in (None, r["model"]) and prompt in (None, r["prompt"]) and sess in (None, s["k"])]

    say("\n### the control: CPU only, the same binary, file and prompt in every boot")
    drift, first = 0.0, None
    for s in ss:
        c = runs("control", sess=s["k"])
        bw = [r["gbs"] for r in s["recs"] if r["type"] == "membw"]
        if not c or not bw:
            say("session %d  no control" % s["k"])
            continue
        now = (med([r["tps"] for r in c]), med([r["ttft_ms"] for r in c]), med(bw))
        first = first or now
        delta = [100 * (a / b - 1) for a, b in zip(now, first)]
        drift = max([drift] + [abs(x) for x in delta])
        say("session %d  decode %s tok/s (%+.1f%%), first token %.0f ms (%+.1f%%), memory %.2f GB/s (%+.1f%%), text %s"
            % (s["k"], spread([r["tps"] for r in c], "%.2f"), delta[0], now[1], delta[1], now[2], delta[2],
               "/".join(sorted({r["text"] for r in c}))))

    chat = {}
    for s in ss:
        side = "charsiu" if s["kind"] == "mainline" else "rkllm"
        for r in s["recs"]:
            if r["type"] == "chat":
                chat.setdefault((side, r["model"]), []).append(r)

    def chat_of(arm, model):
        c = chat.get((arm.split("-")[0], model))
        if not c:
            return False, "not run"
        w = min(c, key=lambda r: (r["ok"], r["passed"]))
        return w["ok"], "%d/%d" % (w["passed"], w["total"]) if w["total"] else "incomplete"

    # charsiu against itself across the vendor boot is drift as well
    main = [s["k"] for s in ss if s["kind"] == "mainline"]
    if len(main) > 1:
        for m in MODELS:
            for p, _ in PROMPTS:
                a, b = runs("charsiu", m[0], p, main[0]), runs("charsiu", m[0], p, main[-1])
                for key in ("tps", "ttft_ms"):
                    if a and b:
                        drift = max(drift, abs(100 * (med([r[key] for r in b]) / med([r[key] for r in a]) - 1)))
    say("largest change between boots: %.1f%%%s" % (drift, "" if len(main) > 1 and "vendor" in kinds else
        "; charsiu has not been measured on both sides of the vendor boot, so this is too low"))

    say("\n### median (lowest-highest); prompt rate = prompt tokens / time to first token")
    head = "%-10s %-5s %-12s %-22s %-11s %2s %-22s %-7s %-20s %-11s %-5s %-6s %s"
    say(head % ("model", "tok", "arm", "kernel", "NPU, CPU", "n", "first token, ms", "tok/s", "decode, tok/s",
                "RSS/drop MB", "cores", "chat", "text"))
    verdicts, texts = [], []
    for m in (x[0] for x in MODELS):
        for p, _ in PROMPTS:
            got = {}
            for arm in ARMS["mainline"] + ARMS["vendor"]:
                kind = "vendor" if arm.startswith("rkllm") else "mainline"
                rr, (ok, score) = runs(arm, m, p), chat_of(arm, m)
                if not rr:
                    say("%-10s %-5s %-12s NOT MEASURED" % (m, p, arm))
                    continue
                kern = "/".join(sorted({s["kernel"] for s in ss if s["kind"] == kind}))
                mhz = [r["npu_mhz"] for r in rr if r["npu_mhz"]]
                clk = "%s,%s" % ("%.0f" % med(mhz) if mhz else "?",
                                 "/".join(sorted({r["governor"] for r in rr})).replace("performance", "perf"))
                tok = sorted({r["prompt_tok"] for r in rr})
                hashes = sorted({r["text"] for r in rr})
                ttft, tps = [r["ttft_ms"] for r in rr], [r["tps"] for r in rr]
                cores = [r["cores"] for r in rr if r["cores"] is not None]
                shown = (spread(ttft, "%.0f"), "%.0f" % (tok[0] * 1e3 / med(ttft)), spread(tps, "%.2f")) if ok else \
                    ("withheld: it fails", "the", "chat check")
                say(head % (m, "/".join(map(str, tok)), arm, kern, clk, len(rr), *shown,
                            "%d/%d" % (max(r["rss_mb"] or 0 for r in rr), max(r["drop_mb"] for r in rr)),
                            "%.2f" % med(cores) if cores else "?", score,
                            hashes[0] if len(hashes) == 1 else "NOT STABLE"))
                got[arm] = (ok, tok, ttft, tps)
                texts.append("%-10s %-5s %-12s %s" % (m, p, arm, rr[0]["says"]))
                off = [r for r in rr if abs(r["own_tps"] / r["tps"] - 1) > 0.05]
                if off and arm != "charsiu-spec":
                    say("           NOTE %s's own decode rate is %.2f, more than 5%% from this clock's" %
                        (arm, med([r["own_tps"] for r in off])))
            for arm in ARMS["vendor"]:
                if arm in got and "charsiu" in got:
                    verdicts.append(verdict(m, p, arm, got["charsiu"], got[arm], drift))
                else:
                    verdicts.append("%s %s charsiu against %s: not both measured in this round" % (m, p, arm))
    say("\n### what can be said")
    for v in verdicts:
        say(v)
    say("A side is ahead only if its worst run beats the other's best, with 3 runs or more on each\n"
        "side, by more than the change between boots. rkllm 2.0.0 is not measured: it does not load\n"
        "these model files. The weights differ (charsiu's int4 mix, rkllm w4a16), so do the texts.")
    say("\n### how the timed texts begin")
    for t in texts:
        say(t)


def verdict(m, p, arm, a, b, drift):
    head = "%s %s charsiu against %s: " % (m, p, arm)
    if not a[0] or not b[0]:
        return head + "no speed is compared, %s fails the chat check" % ("charsiu" if not a[0] else "rkllm")
    if a[1] != b[1]:
        return head + "NOT COMPARABLE, prompt tokens %s and %s" % (a[1], b[1])
    if min(len(a[2]), len(b[2])) < 3:
        return head + "too few runs"
    out = []
    for name, x, y, up in (("first token", a[2], b[2], False), ("decode", a[3], b[3], True)):
        gain = (med(x) / med(y) if up else med(y) / med(x))
        by = 100 * (max(gain, 1 / gain) - 1)
        clear = max(min(x) / max(y), min(y) / max(x)) > 1
        out.append("%s %s" % (name, "%s ahead by %.0f%%" % ("charsiu" if gain > 1 else "rkllm", by)
                              if clear and by > drift else "no clear difference (%.1f%%)" % by))
    return head + "; ".join(out)


# ------------------------------------------------------------------------ main

def session(kind):
    os.makedirs(OUT, exist_ok=True)
    lock = open(OUT + "/lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say("another session is running")
        return 2
    bad, have, missing = check(kind)
    if bad:
        say("cannot start:\n  " + "\n  ".join(bad))
        return 2
    restore()                       # what a killed session left

    def stop(sig, _):
        raise Stop("signal %d" % sig)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, stop)
    os.sched_setaffinity(0, range(min(4, os.cpu_count() or 1)))     # off the A72
    why, s, hold = None, None, None
    try:
        s = Session(kind, have, missing)
        save_clocks()
        for g in governors():
            wr(g, "performance")
        if not governors() or any(rd(g) != "performance" for g in governors()):
            raise Stop("the CPU governor cannot be set to performance")
        try:                        # both boots alike: no deep idle while it is open
            hold = os.open(SYS + "/dev/cpu_dma_latency", os.O_WRONLY)
            os.write(hold, struct.pack("i", 0))
        except OSError as e:
            raise Stop("cannot hold /dev/cpu_dma_latency: %s" % e)
        say("# %s session %d of %s: %s, kernel %s" % (kind, s.k, s.dir, ", ".join(have), os.uname().release))
        s.go()
    except Stop as e:
        why = str(e)
    except Exception as e:          # a bug must not leave the clocks changed
        why = "%s: %s" % (type(e).__name__, e)
    for x in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(x, signal.SIG_IGN)
    kill_child()
    if hold is not None:
        os.close(hold)
    restore()
    if not s:
        say("STOP: %s" % why)
        return 1
    s.rec(type="end", stopped=why, seconds=round(time.monotonic() - s.t0))
    if why:
        say("STOP: " + why)
    table(s.dir)
    vend = "vendor" in [x["kind"] for x in load(s.dir) if not x["end"]["stopped"]]
    say("\nNEXT: " + ("run boot-%s.sh again in this boot, or see why it stopped" % kind if why else
                      "boot the vendor kernel, then ./boot-vendor.sh" if not vend else
                      "boot mainline again, then ./boot-mainline.sh" if kind == "vendor" else
                      "nothing; the round is complete. The files are in " + s.dir))
    return 1 if why else 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["gate"]:
        return 0 if gate() else 1
    if a[:1] == ["restore"]:
        return restore() or 0
    if a[:1] == ["table"]:
        d = a[1:] or rounds()[-1:]
        return table(d[0]) if d else say("nothing measured yet")
    if a[:1] == ["check"] and a[1:] and a[1] in ARMS:
        bad, have, missing = check(a[1])
        for b in bad:
            say("cannot start: " + b)
        for m in missing:
            say("will not be measured, missing: " + m)
        if not bad:
            say("ready: " + ", ".join(have))
        return 2 if bad else 0
    if a and a[0] in ARMS:
        return session(a[0])
    say(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
