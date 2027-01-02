#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
Does every conversation charsiu_run starts begin with the start-of-text token,
once? --repeat N lost it from the second pass on, and the picture of --image
with it, because both were asked of the loop counter. A pipe whose first line
was empty lost it too.

The model is the tiny random one of serve_prompt.py: its text means nothing,
but it depends on every token of the prompt, so a pass that read another
prompt writes another text. The control asks for exactly that: --bos and
--no-bos must differ.

  run_bos.py charsiu_run
"""
import os
import re
import struct
import subprocess
import sys
import tempfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mmproj_synth  # noqa: E402
import serve_prompt  # noqa: E402

BAD = []


def check(name, ok, why=""):
    print("  %s %s" % ("ok  " if ok else "FAIL", name))
    if not ok:
        BAD.append(name)
        print("       " + why)


def run(binary, model, *args, stdin=None, diag="0"):
    e = {k: v for k, v in os.environ.items() if not k.startswith("CHARSIU_")}
    e.update(CHARSIU_NPU="0", CHARSIU_THREADS="2", CHARSIU_DIAG=diag)
    r = subprocess.run([binary, model, "-c", "512", "-n", "12", *args], env=e,
                       input=stdin, capture_output=True, text=True, timeout=120)
    if r.returncode:
        sys.exit("run_bos: %s: rc %d\n%s" % (args, r.returncode, r.stderr))
    return r.stdout


def passes(out):
    """the text of every pass: up to the summary line, the marker cut off"""
    r = []
    for p in out.split("--- charsiu repeat"):
        p = p.split("---\n", 1)[1] if r else p
        r.append(p.split("\n[")[0].strip())
    return r


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    binary = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        for arch in "llama", "gemma3":
            m = os.path.join(tmp, arch + ".gguf")
            serve_prompt.gguf(m, arch)
            text = ["-p", "abc def gh"]
            one = {b: passes(run(binary, m, *text, b))[0]
                   for b in ("--bos", "--no-bos")}
            check(arch + " the token changes the text",
                  one["--bos"] != one["--no-bos"] and one["--bos"],
                  "%r" % one)
            for b in one:
                for spec in "0", "4":
                    for chat in [], ["--chat"]:
                        got = passes(run(binary, m, *text, b, "--repeat", "3",
                                         "--spec", spec, *chat))
                        check("%s --repeat 3 %s --spec %s %s" %
                              (arch, b, spec, " ".join(chat)),
                              len(got) == 3 and got[0] and len(set(got)) == 1
                              and (chat or got[0] == one[b]),
                              "passes: %r, alone: %r" % (got, one[b]))
            a = run(binary, m, "-i", "--sys", "ab", stdin="cd ef\ngh\n")
            b = run(binary, m, "-i", "--sys", "ab", stdin="\ncd ef\ngh\n")

            def said(t):
                return [x.split("\n[")[0].strip() for x in t.split("\n> ")
                        if x.split("\n[")[0].strip()]
            check(arch + " a pipe with an empty first line",
                  len(said(a)) >= 2 and said(a) == said(b),
                  "%r\n       %r" % (said(a), said(b)))

        got = run(binary, os.path.join(tmp, "llama.gguf"), "-p", "abc", "--repeat",
                  "3", diag="1")
        rates = re.findall(r"first \d+ tok (-?[\d.]+) tok/s, last \d+ tok "
                           r"(-?[\d.]+) tok/s", got)
        check("--repeat 3 times the halves of each pass", len(rates) == 3 and
              all(float(x) > 0 for r in rates for x in r), "%r" % rates)

        mmproj_synth.PROJ = serve_prompt.D
        tower = mmproj_synth.write(os.path.join(tmp, "mmproj.gguf"))
        png = os.path.join(tmp, "x.png")
        with open(png, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
            for ty, d in ((b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)),
                          (b"IDAT", zlib.compress((b"\0" + bytes(192)) * 64)),
                          (b"IEND", b"")):
                f.write(struct.pack(">I", len(d)) + ty + d +
                        struct.pack(">I", zlib.crc32(ty + d)))
        m = os.path.join(tmp, "llama.gguf")
        got = passes(run(binary, m, "-p", "abc <image> def", "--image", png,
                         "--mmproj", tower, "--repeat", "2"))
        check("--repeat 2 keeps the picture",
              len(got) == 2 and got[0] == got[1], "%r" % got)
        # the picture of a question with no marker: in the user's turn
        pic = ["--image", png, "--mmproj", tower, "--sys", "ab"]
        want = passes(run(binary, m, "--chat", *pic, "-p", "<image>\ncd ef"))[0]
        got = passes(run(binary, m, "--chat", *pic, "-p", "cd ef"))[0]
        other = passes(run(binary, m, "--chat", *pic, "-p", "cd ef<image>"))[0]
        check("--chat --image without <image>", got == want and got != other,
              "%r, with it %r, at the end %r" % (got, want, other))
        a = said(run(binary, m, "-i", *pic, stdin="cd ef\n"))
        b = said(run(binary, m, "-i", *pic, stdin="cd<image> ef\n"))
        check("-i --image through a pipe", a and b and want.endswith(a[0]) and
              a[0] != b[0], "%r, one-shot %r, elsewhere %r" % (a, want, b))
        # the RK3576 keeps a model that sees pictures at eight bits
        def mix(*args, **kw):
            e = {k: v for k, v in os.environ.items()
                 if not k.startswith("CHARSIU_")}
            e.update(CHARSIU_SOC="rk3576", CHARSIU_NPU="1", CHARSIU_NPU_QUANT="1",
                     CHARSIU_NPU_W4V="1", CHARSIU_DETAILS="1", CHARSIU_THREADS="2",
                     CHARSIU_ACCEL_DEV=os.path.join(tmp, "none"), **kw)
            r = subprocess.run([binary, m, "-c", "64", "-n", "2", "-p", "ab",
                                *args], env=e, capture_output=True, text=True,
                               timeout=120)
            return "because this model sees pictures" in r.stderr
        plain, named = mix(), mix("--image", png, "--mmproj", tower)
        beside = os.path.join(tmp, "mmproj-llama.gguf")
        open(beside, "w").close()
        check("rk3576: eight bits for a model that sees pictures",
              not plain and named and mix() and
              not mix(CHARSIU_NPU_INT8_LAYERS="none"),
              "no tower %s, --mmproj %s" % (plain, named))
    if BAD:
        sys.exit("run_bos: %d FAILED" % len(BAD))
    print("run_bos: every conversation starts with the token, once")


if __name__ == "__main__":
    main()
