#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
What speculation in charsiu_serve does on a board: first the arithmetic, then
the text, then the speed.

  board_serve_spec.py SERVE PPL TEXT REPS MODEL.gguf... [NAME=VALUE ...]

1. charsiu_ppl over 240 tokens of TEXT, the token loop against --verify at 2, 4
   and 6 rows: the four logits hashes must be one. If they are not, a pass can
   change a reply and nothing below is worth reading.
2. charsiu_serve with CHARSIU_SPEC=0, with its default and with 5 drafts a pass,
   a server start each, turned by one every repeat. The same greedy requests
   go to all; replies must be the same bytes. Decode is the server's own time.
   PPL "-" skips the first part.
"""
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time

PORT = 11511
ARMS = [("off", {"CHARSIU_SPEC": "0"}), ("auto", {"CHARSIU_SPEC": "auto"}),
        ("k5", {"CHARSIU_SPEC": "5"})]
CODE = """def total(orders):
    result = 0
    for order in orders:
        if order.status == "paid":
            result = result + order.price * order.count
    return result


def report(orders):
    for order in orders:
        print(order.name, order.price, order.count, order.status)
    print("total", total(orders))
"""


def requests(words):
    """name, messages (given the reply before), max_tokens"""
    def u(t):
        return {"role": "user", "content": t}
    code = [u("Rename the variable result to amount in this code. Answer with "
              "the whole code only.\n\n" + CODE)]
    return [
        ("chat", lambda r: [u("Explain in simple terms how a refrigerator "
                              "works.")], 160),
        ("story", lambda r: [u("Write a short story about a lighthouse "
                               "keeper.")], 160),
        ("summary", lambda r: [u("Summarise this passage in three sentences:"
                                 "\n\n" + " ".join(words[:260]))], 160),
        ("quote", lambda r: [u("Repeat this passage word for word:\n\n" +
                               " ".join(words[300:400]))], 160),
        ("code", lambda r: code, 200),
        ("code, then", lambda r: code + [
            {"role": "assistant", "content": r},
            u("Now rename order to item too. Answer with the whole code "
              "only.")], 200)]


def temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) // 1000
    except OSError:
        return 0


def cool():
    for _ in range(90):
        if temp() < 66:
            break
        time.sleep(2)


def ask(msgs, n):
    body = json.dumps(dict(messages=msgs, max_tokens=n)).encode()
    with socket.create_connection(("127.0.0.1", PORT), 900) as c:
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d"
                  b"\r\n\r\n" % len(body) + body)
        r = b"".join(iter(lambda: c.recv(65536), b""))
    return json.loads(r.partition(b"\r\n\r\n")[2])["choices"][0]["message"][
        "content"]


def main():
    env = dict(x.split("=", 1) for x in sys.argv[1:] if re.match("[A-Z0-9_]+=", x))
    a = [x for x in sys.argv[1:] if not re.match("[A-Z0-9_]+=", x)]
    if len(a) < 5:
        sys.exit(__doc__)
    serve, ppl, textf, reps, models = a[0], a[1], a[2], int(a[3]), a[4:]
    env = dict(os.environ, **env)
    with open(textf) as f:
        reqs = requests(f.read().split())
    bad = 0
    log = "serve_spec.%d.log" % os.getpid()
    for m in models:
        name = os.path.basename(m)[:-5]
        if ppl != "-":
            got = []
            for w in 0, 2, 4, 6:
                o = subprocess.run(
                    [ppl, m, textf, "-n", "240"] + (["--verify"] if w else []),
                    env=dict(env, CHARSIU_PREFILL_CHUNK=str(w or 80)),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    universal_newlines=True).stdout
                h = re.search("fnv64 ([0-9a-f]+)", o)
                got.append(h.group(1) if h else "none")
            ok = len(set(got)) == 1 and got[0] != "none"
            bad += not ok
            print("%s logits loop/2/4/6 rows: %s %s" % (
                name, " ".join(got), "SAME" if ok else "DIFFER"), flush=True)
        rate, texts = {}, {}
        for rep in range(reps):
            for arm, e in ARMS[rep % 3:] + ARMS[:rep % 3]:
                cool()
                with open(log, "w") as f:
                    p = subprocess.Popen(
                        [serve, m, "--host", "127.0.0.1", "--port", str(PORT)],
                        env=dict(env, CHARSIU_SPEC_TRACE="1", **e), stderr=f,
                        stdout=f)
                try:
                    while "ready on" not in open(log).read():
                        if p.poll() is not None:
                            sys.exit(open(log).read()[-2000:])
                        time.sleep(0.2)
                    r = ""
                    for q, mk, n in reqs:
                        r = ask(mk(r), n)
                        texts.setdefault(q, {}).setdefault(r, set()).add(arm)
                finally:
                    p.kill()
                    p.wait()
                s = open(log).read()
                lines = re.findall(r"reply (\d+) tok ([\d.]+) s, (.*)", s)
                for (q, _, _), (n, t, why) in zip(reqs, lines):
                    rate.setdefault((q, arm), []).append(
                        int(n) / max(float(t), 0.01))
                    if rep == 0:
                        print("  %s %-4s %-10s %s tok %s" % (name, arm, q, n,
                                                             why), flush=True)
                if rep == 0:
                    for x in re.findall(r"step [\d.]+ ms, pass w2.*?ms", s):
                        print("    %s %s" % (arm, x))
        for q, _, _ in reqs:
            med = {arm: sorted(rate[q, arm])[len(rate[q, arm]) // 2]
                   for arm, _ in ARMS}
            same = len(texts[q]) == 1
            bad += not same
            print("%s %-10s tok/s %s | auto %.2fx k5 %.2fx | %s" % (
                name, q, "  ".join("%s %s" % (
                    arm, "/".join("%.1f" % x for x in rate[q, arm]))
                    for arm, _ in ARMS), med["auto"] / med["off"],
                med["k5"] / med["off"],
                "same text" if same else "TEXT DIFFERS " + " ".join(
                    "%s:%s" % (hashlib.md5(t.encode()).hexdigest()[:8],
                               "+".join(sorted(v)))
                    for t, v in texts[q].items())), flush=True)
    os.unlink(log)
    print("board_serve_spec: %s" % ("%d FAILED" % bad if bad else
                                    "replies and logits the same"))
    return bad != 0


sys.exit(main())
