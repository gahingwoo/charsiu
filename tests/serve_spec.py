#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
charsiu_serve speculates: is every reply, and the next one, the plain loop's?

One server with CHARSIU_SPEC=0 and four that speculate, on tests/serve_prompt.py's
tiny random models: five drafts a pass, two (an odd width, padded), the default
policy with passes priced as a board prices them, and five junk drafts, which
must all be refused. Each request goes to every server and the streamed pieces,
the finish reason and the token counts must be the same.

A pass commits several tokens, and what can go wrong is a reply that ends in the
middle of one. So the requests end by max_tokens at every length, by a stop
string, by an end of turn, at the context limit and by a hang-up, and after each
the conversation goes on: the follow-up must keep as many cached tokens as it
does on the plain server, and get the same reply.

A TEST THAT NEVER CUT A PASS PROVES NOTHING, so the server's trace is read and
each kind of ending has to have left accepted drafts behind at least once.

  serve_spec.py charsiu_serve [NAME=VALUE ...]     NAME=VALUE goes to every server
"""
import json
import os
import re
import socket
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_prompt import CTX, Server, gguf, text, user  # noqa: E402

ARMS = {"plain": {"CHARSIU_SPEC": "0"},
        "k5": {"CHARSIU_SPEC": "5"},
        "k2": {"CHARSIU_SPEC": "2"},
        "auto": {"CHARSIU_SPEC_VERIFY_SCALE": "0.3"},
        "junk": {"CHARSIU_SPEC": "5", "CHARSIU_SPEC_JUNK": "1"}}


class Arm(Server):
    def __init__(self, name, binary, model, env, tmp):
        self.name, self.at = name, 0
        self.took, self.sent, self.cut, self.passes = 0, 0, {}, []
        super().__init__(binary, model, dict(env, CHARSIU_SPEC_TRACE="1",
                                             **ARMS[name]),
                         os.path.join(tmp, name + ".log"))
        self.new_log()

    def new_log(self):
        with open(self.log) as f:
            f.seek(self.at)
            s = f.read()
            self.at = f.tell()
        return s

    def account(self, kind):
        """what the request just answered did: (prompt, new, reply, passes),
        and how many accepted tokens its last pass had left over"""
        s = self.said = self.new_log()
        m = re.search(r"prompt (\d+) tok \((\d+) new, \d+ batched\).*"
                      r"reply (\d+) tok .*? s, (.*)", s)
        if not m:
            return None
        n, new, reply = (int(x) for x in m.group(1, 2, 3))
        ps = [tuple(map(int, x)) for x in re.findall(
            r"spec pass at (\d+), \d+ rows, (\d+) of (\d+) accepted", s)]
        self.took += sum(a for _, a, _ in ps)
        self.sent += sum(d for _, _, d in ps)
        self.passes = [(p - n + 1, a) for p, a, _ in ps]
        left = 0
        if ps:      # the pass at p committed the tokens at p + 1 .. p + 1 + a
            left = ps[-1][0] + ps[-1][1] + 2 - (n + reply) - (kind == "eog")
        self.cut[kind] = max(self.cut.get(kind, 0), left)
        return n, new, reply, len(ps)

    def stream(self, msgs, kind="", quit_after=0, path=None, **kw):
        """the pieces, the finish reason, the usage; or hang up part way"""
        head, body = self.send(msgs, stream=True, **kw)
        if path:
            head = head.replace(b"/v1/chat/completions", path)
        got, pieces, why, use = b"", [], None, None
        with socket.create_connection(("127.0.0.1", self.port), 60) as c:
            c.sendall(head + body)
            while True:
                b = c.recv(65536)
                got += b
                if quit_after and got.count(b'"content":"') > quit_after:
                    c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                 struct.pack("ii", 1, 0))
                    return None
                if not b:
                    break
        for ln in got.split(b"\n"):
            if not ln.startswith(b"data: {"):
                continue
            j = json.loads(ln[6:])
            if path:
                pieces.append(j.get("delta", {}).get("text"))
                why = j.get("delta", {}).get("stop_reason", why)
                use = j.get("usage", use)
            else:
                pieces.append(j["choices"][0]["delta"].get("content"))
                why = j["choices"][0]["finish_reason"]
                use = j.get("usage")
        return [p for p in pieces if p], why, use, self.account(kind)


class Bench:
    def __init__(self, binary, model, env, tmp, label):
        self.label, self.bad, self.n = label, 0, 0
        self.arms = [Arm(a, binary, model, env, tmp) for a in ARMS]

    def fail(self, what):
        self.bad += 1
        if self.bad <= 12:
            print("  FAIL %s: %s" % (self.label, what))

    def same(self, name, msgs, kind="", **kw):
        """the plain server's text, once the others gave the same"""
        self.n += 1
        ref = None
        for a in self.arms:
            r = a.stream(msgs, kind, **kw)
            if a.name == "plain":
                ref = r
                if not r[3] or r[3][3]:
                    self.fail("%s: the reference failed or speculated" % name)
            elif r[:3] != ref[:3]:
                self.fail("%s, %s: the reply differs\n    plain %r\n    %-5s %r"
                          % (name, a.name, ref[:3], a.name, r[:3]))
            elif r[3][:3] != ref[3][:3]:
                self.fail("%s, %s: (prompt, new, reply) %r, plain %r"
                          % (name, a.name, r[3][:3], ref[3][:3]))
            if r[3] and kind == "sampled" and r[3][3]:
                self.fail("%s, %s: a sampled reply speculated" % (name, a.name))
        return "".join(ref[0])

    def then(self, name, msgs, reply, k, **kw):
        """the conversation goes on"""
        return self.same(name + ", follow-up",
                         msgs + [{"role": "assistant", "content": reply},
                                 user(text(1 + k % 5, 40 + k))], **kw)

    def close(self, kinds):
        for a in self.arms:
            a.p.kill()
            a.p.wait()
            if a.name in ("k5", "k2", "auto"):
                # auto decides by the clock, so only a reply that loops, and
                # has it right for hundreds of tokens, must move it
                if not a.took and (a.name != "auto" or
                                   self.label.startswith("llama KV16")):
                    self.fail("%s: no draft was ever accepted" % a.name)
                for k in kinds if a.name != "auto" else ():
                    if a.cut.get(k, 0) < 1:
                        self.fail("%s: no pass was cut by: %s" % (a.name, k))
            elif a.name == "junk" and a.took * 25 > a.sent:
                self.fail("%d of %d junk drafts were accepted" %
                          (a.took, a.sent))
            if os.environ.get("SERVE_SPEC_LOG"):
                print("    %-5s accepted %d, left over %r" %
                      (a.name, a.took, a.cut))
        print("  %s %s: %d requests, %s" %
              ("FAIL" if self.bad else "ok  ", self.label, self.n,
               ", ".join("%s took %d" % (a.name, a.took)
                         for a in self.arms[1:])))
        return self.bad


def endings(binary, arch, kv16, extra, tmp):
    model = os.path.join(tmp, "m.gguf")
    gguf(model, arch)
    b = Bench(binary, model, dict(extra, CHARSIU_KV16=kv16), tmp,
              "%s KV16=%s" % (arch, kv16))
    kinds = ["length", "stop"] + ["hang-up"] * (arch == "llama")
    # what a prompt read in one batch and one read in two agree on to the bit:
    # not the half precision cache, nor an NPU
    exact = kv16 == "0" and extra.get("CHARSIU_NPU", "0") == "0"
    try:
        ask = [user(text(20, 1))]
        long = b.same("a long reply", ask, max_tokens=300)
        b.then("a long reply", ask, long, 0, max_tokens=40)
        b.same("Anthropic", ask, path=b"/v1/messages", max_tokens=90)
        # From here the prompt is in the cache but for its last token, and the
        # passes fall where they fell this time. ends: the reply tokens that
        # were the first accepted draft of a pass, so more were behind them.
        long = b.same("a long reply, again", ask, max_tokens=300)
        ends, deep = [], []     # deep: two or more behind, one in the cache
        for a in b.arms[1:3]:
            hit = [at for at, took in a.passes if took and at > 3]
            deep += [at for at, took in a.passes if took > 1 and at > 3][-1:]
            ends += hit[:1] + hit[len(hit) // 2:][:1] + hit[-1:]
        for n in [1, 2, 3] + [e + 1 for e in ends]:
            r = b.same("max_tokens %d" % n, ask, "length", max_tokens=n)
            b.then("max_tokens %d" % n, ask, r, n)
        # the history goes on past the cut with the very tokens the pass had
        # left over: they were never sent, so they are not in the cache either
        more = ask + [{"role": "assistant", "content": long}, user("and?")]
        if arch == "llama" and not deep:
            b.fail("no pass took two drafts")
        for e in deep:
            b.same("cut at %d" % e, ask, "length", max_tokens=e + 1)
            b.same("cut at %d, then the whole reply" % e, more)
        for e in ends:      # the shortest string that is first complete there
            ln = next((ln for ln in range(1, min(e + 2, 120))
                       if long.find(long[e + 1 - ln:e + 1]) == e + 1 - ln), 0)
            if not ln:
                continue
            r = b.same("stop at %d, %d bytes" % (e, ln), ask, "stop",
                       stop=[long[e + 1 - ln:e + 1], "never in it"],
                       max_tokens=300)
            b.then("stop at %d" % e, ask, r, ln)
        # the last tokens of the context, where the drafts stop fitting
        base = b.arms[0].stream([user("x")])[3][0] - 1
        for left in (9, 12, 17, 40):
            b.same("%d from the limit" % left,
                   [user(text(CTX - left - base, 5))], max_tokens=300)
        for kw in dict(seed=5), {}, {}:
            r = b.same("sampled", ask, "sampled", temperature=0.8,
                       max_tokens=60, **kw)
        b.then("sampled", ask, r, 3)

        # A client that hangs up. How far the reply got is up to the clock; the
        # tokens it got to are what the follow-up keeps, one less than were
        # sent, and with KV16=0 its reply does not depend on how many.
        ref = b.arms[0].stream(more)
        for a in b.arms:
            for t in range(40 if arch == "llama" else 3):
                a.stream(ask, quit_after=20 + t, max_tokens=300)
                r = a.stream(more)
                m = re.findall(r"prompt (\d+) tok \((\d+) new.*reply (\d+) tok",
                               a.said)
                if len(m) != 2 or "client hung up" not in a.said:
                    continue
                (n, _, sent), (full, new, _) = (map(int, x) for x in m)
                if (full - new > n + sent - 1 or
                        exact and full - new != n + sent - 1):
                    b.fail("%s: a hang-up after %d + %d tokens kept %d" %
                           (a.name, n, sent, full - new))
                if exact and r[:3] != ref[:3]:
                    b.fail("%s: after a hang-up the reply differs\n    plain "
                           "%r\n    %r" % (a.name, ref[:3], r[:3]))
                ps = re.findall(r"spec pass at (\d+), \d+ rows, (\d+) of",
                                a.said.split("client hung up")[0])
                left = sum(map(int, ps[-1])) + 2 - n - sent if ps else 0
                a.cut["hang-up"] = max(a.cut.get("hang-up", 0), left)
                if a.name in ("plain", "junk", "auto") or left > 0:
                    break
            else:
                if "hang-up" not in a.cut:
                    b.fail("%s: no reply was cut by a hang-up" % a.name)
    finally:
        bad = b.close(kinds)
    return bad


def eog(binary, arch, extra, tmp):
    """The end of a turn as an accepted draft. The model's reply depends on the
    last token alone, so a message that quotes the reply has every draft right;
    then a character of it is made the end of turn token."""
    model = os.path.join(tmp, "m.gguf")
    gguf(model, arch, attn=0.0)
    s = Arm("plain", binary, model, extra, tmp)
    r = "".join(s.stream([user("x")], max_tokens=24)[0])
    s.p.kill()
    s.p.wait()
    ks = [k for k in range(2, 9) if r[k] not in r[:k]][:4]
    bad, cut = 0, dict.fromkeys(ARMS, 0)
    for k in ks:
        gguf(model, arch, attn=0.0,
             eos=261 if r[k] == " " else 262 + ord(r[k]) - 33)
        b = Bench(binary, model, extra, tmp, "%s, turn ends at %d" % (arch, k))
        try:
            ask = [user(r)]
            t = b.same("end of turn", ask, "eog", max_tokens=60)
            if t != r[:k]:
                b.fail("the reply is %r, not %r" % (t, r[:k]))
            b.then("end of turn", ask, t, 1)
        finally:
            bad += b.close([])
        for a in b.arms:
            cut[a.name] = max(cut[a.name], a.cut.get("eog", 0))
    if not cut["k5"] or not cut["k2"]:
        print("  FAIL %s: no pass was cut by an end of turn: %r" % (arch, cut))
        bad += 1
    return bad


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    binary = os.path.abspath(sys.argv[1])
    extra = dict(x.split("=", 1) for x in sys.argv[2:])
    bad = 0
    for arch in "llama", "gemma3":
        for kv16 in "1", "0":
            with tempfile.TemporaryDirectory() as tmp:
                bad += endings(binary, arch, kv16, extra, tmp)
        with tempfile.TemporaryDirectory() as tmp:
            bad += eog(binary, arch, extra, tmp)
    if bad:
        sys.exit("serve_spec: %d FAILED" % bad)
    print("serve_spec: speculated and plain replies are the same bytes")


if __name__ == "__main__":
    main()
