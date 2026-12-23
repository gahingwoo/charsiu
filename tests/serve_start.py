#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
What charsiu_serve does before its first request, held to charsiu_run.

CHARSIU_WCACHE=1 keeps the prepared weights: a server writes them, has them
whole while it is still running (it ends on a signal, not by exiting), reads
them at the next start, and reads what charsiu_run wrote and the other way
round. The int4 codes are made on the CPU here, so no NPU is needed.

The start says that there is no password, on any address but loopback.

-t sets the threads, which it did not: the script passes the config's, and
the server ran one a CPU instead, eight of them on the four that cpus names.

  serve_start.py charsiu_serve charsiu_run
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_prompt  # noqa: E402

BAD = []
W4 = dict(CHARSIU_NPU_QUANT="1", CHARSIU_NPU_W4V="1", CHARSIU_NPU_KMAX="1024",
          CHARSIU_NPU_W4_GROUP="1024", CHARSIU_ACLIP_SELFCAL="0")


def check(name, ok, why=""):
    print("  %s %s" % ("ok  " if ok else "FAIL", name))
    if not ok:
        BAD.append(name)
        print("       " + why)


def cache(serve, runner, model, tmp):
    log = os.path.join(tmp, "log")

    def server(xdg, **kw):
        """one start: its reply, its log, the files there while it runs"""
        s = serve_prompt.Server(serve, model, dict(
            W4, XDG_CACHE_HOME=xdg, CHARSIU_DIAG="1", **kw), log)
        try:
            text = s.ask([serve_prompt.user("abc def gh")])[0]
            d = os.path.join(xdg, "charsiu")
            return text, open(log).read(), sorted(os.listdir(d)) \
                if os.path.isdir(d) else []
        finally:
            s.p.terminate()
            s.p.wait()

    def run(xdg):
        e = {k: v for k, v in os.environ.items() if not k.startswith("CHARSIU_")}
        e.update(W4, CHARSIU_NPU="0", CHARSIU_WCACHE="1", XDG_CACHE_HOME=xdg,
                 CHARSIU_DIAG="1", CHARSIU_THREADS="2")
        return subprocess.run([runner, model, "-c", "512", "-n", "4"], env=e,
                              stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=120).stderr

    x = [os.path.join(tmp, "x%d" % i) for i in range(3)]
    for d in x:
        os.mkdir(d)
    name = os.path.basename(model) + ".wq"
    off = server(x[0], CHARSIU_WCACHE="0")
    check("CHARSIU_WCACHE=0 writes nothing", not off[2], repr(off[2]))
    one = server(x[1], CHARSIU_WCACHE="1")
    check("a server keeps its weights while it runs", one[2] == [name],
          "files %r" % one[2])
    two = server(x[1], CHARSIU_WCACHE="1")
    check("the next start reads them", name + ", reading" in two[1] and
          two[2] == [name], "files %r\n%s" % (two[2], two[1]))
    check("and answers the same", off[0] and off[0] == one[0] == two[0],
          "%r" % [off[0], one[0], two[0]])
    check("charsiu_run reads a server's", name + ", reading" in run(x[1]))
    run(x[2])
    three = server(x[2], CHARSIU_WCACHE="1")
    check("a server reads charsiu_run's", name + ", reading" in three[1] and
          three[0] == off[0], three[1])


def threads(serve, model, tmp):
    """-t N is N threads, the main one with them, as it is in charsiu_run"""
    def count(*args, **env):
        s = serve_prompt.Server(serve, model, env, os.path.join(tmp, "log"),
                                *args)
        try:
            s.ask([serve_prompt.user("a")])
            return int(open("/proc/%d/status" % s.p.pid).read()
                       .split("Threads:")[1].split()[0])
        finally:
            s.p.kill()
            s.p.wait()
    # CHARSIU_CPUS named, as the shipped config does: nothing else caps it
    got = [count("-t", n, CHARSIU_CPUS="0", CHARSIU_THREADS="4")
           for n in ("3", "2")]
    check("-t 3 and -t 2 are 3 and 2 threads", got == [3, 2], "%r" % got)
    got = count(CHARSIU_CPUS="0", CHARSIU_THREADS="4")
    check("CHARSIU_THREADS=4 without -t is 4", got == 4, "%r" % got)


def notice(serve, model, tmp):
    """the start says there is no password, unless only this board can ask"""
    def says(host):
        log = os.path.join(tmp, "log")
        s = serve_prompt.Server(serve, model, {}, log, "--host", host)
        try:
            s.ask([serve_prompt.user("a")])
            return "no password" in open(log).read()
        finally:
            s.p.kill()
            s.p.wait()
    got = [says("0.0.0.0"), says("127.0.0.1")]
    check("0.0.0.0 warns of no password, 127.0.0.1 does not",
          got == [True, False], "%r" % got)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    serve, runner = map(os.path.abspath, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "llama.gguf")
        serve_prompt.gguf(model, "llama")
        cache(serve, runner, model, tmp)
        threads(serve, model, tmp)
        notice(serve, model, tmp)
    if BAD:
        sys.exit("serve_start: %d FAILED" % len(BAD))
    print("serve_start: serve starts as charsiu_run does")


if __name__ == "__main__":
    main()
