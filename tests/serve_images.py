#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
Pictures sent to charsiu_serve, on the tiny random model of serve_prompt.py and
a random vision tower. A picture is read or the request is refused, never
skipped: with a tower the reply is charsiu_run --image's and depends on the
picture, in both dialects, and a follow-up keeps it in the cache; without one,
or with one that cannot be used, it is a 400 that says why.

  serve_images.py charsiu_serve [charsiu_run]
"""
import base64
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mmproj_synth  # noqa: E402
import serve_prompt  # noqa: E402
from serve_http import conn, post, rest  # noqa: E402

BAD = []
OPENAI, ANTH = "/v1/chat/completions", "/v1/messages"
TOK = 16                        # the tower's grid is 4 x 4


def check(name, ok, why=""):
    print("  %s %s" % ("ok  " if ok else "FAIL", name))
    if not ok:
        BAD.append(name)
        print("       " + str(why)[:900])


class Floats:
    """what mmproj_synth.write wants of an array, without numpy"""
    def __init__(self, n, seed, std):
        r = random.Random(seed)
        self.size = n
        self.raw = struct.pack("<%df" % n, *(r.gauss(0, std) for _ in range(n)))

    def astype(self, _):
        return self

    def tobytes(self):
        return self.raw


def tower(path, proj):
    mmproj_synth.PROJ = proj
    data = {}
    for i, (name, ne) in enumerate(mmproj_synth.tensors()):
        n = 1
        for d in ne:
            n *= d
        std = 1.0 if "ln" in name else 0.02 if "patch" in name else 0.3
        data[name] = Floats(n, i, std)
    return mmproj_synth.write(path, data=data)


def png(seed, color=2, w=20, h=20, idat=None):
    """color: 0 gray, 2 RGB, 4 gray and alpha, 6 RGBA"""
    r = random.Random(seed)
    rows = b""
    for _ in range(h if idat is None else 0):
        rows += b"\0"
        for _ in range(w):
            g = r.randrange(256)
            rows += {0: bytes([g]), 2: bytes([g] * 3), 4: bytes([g, 77]),
                     6: bytes([g] * 3 + [77])}[color]
    out = b"\x89PNG\r\n\x1a\n"
    for ty, d in ((b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)),
                  (b"IDAT", zlib.compress(rows) if idat is None else idat),
                  (b"IEND", b"")):
        out += struct.pack(">I", len(d)) + ty + d + \
            struct.pack(">I", zlib.crc32(ty + d))
    return out


def zeros(w, h, mb):
    """a 16 bit RGBA png whose pixels inflate to `mb` MB of zeros"""
    c = zlib.compressobj(1)
    z = b"".join(c.compress(bytes(1 << 20)) for _ in range(mb)) + c.flush()
    b = png(1, w=w, h=h, idat=z)
    ty = b"IHDR" + struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0)
    return b[:12] + ty + struct.pack(">I", zlib.crc32(ty)) + b[33:]


def jpeg(side, scans):
    """a gray progressive jpeg, its AC scan `scans` - 1 times"""
    def seg(m, d):
        return bytes([0xff, m]) + struct.pack(">H", len(d) + 2) + d
    n = ((side + 7) // 8) ** 2
    ac = seg(0xda, bytes([1, 1, 0, 1, 63, 0])) + \
        bytes((-(-n // 16384) * 15 + 7) // 8 + 2)
    return b"\xff\xd8" + seg(0xdb, bytes([0]) + bytes([1] * 64)) + \
        seg(0xc2, struct.pack(">BHHB", 8, side, side, 1) + bytes([1, 17, 0])) + \
        seg(0xc4, bytes([0, 1] + [0] * 16)) + \
        seg(0xc4, bytes([16, 1] + [0] * 15 + [0xe0])) + \
        seg(0xda, bytes([1, 1, 0, 0, 0, 0])) + bytes(n // 8 + 2) + \
        ac * (scans - 1) + b"\xff\xd9"


def bmp(w, h):
    """a 24 bit bmp, one gray; from the top down when h is negative"""
    d = b"\x50" * ((w * 3 + 3 & ~3) * min(abs(h), 1000))
    return b"BM" + struct.pack("<IHHI", 54 + len(d), 0, 0, 54) + struct.pack(
        "<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(d), 0, 0, 0, 0) + d


def peak_mb(s):
    with open("/proc/%d/status" % s.p.pid) as f:
        return int(f.read().split("VmHWM:")[1].split()[0]) >> 10


def b64(b):
    return base64.b64encode(b).decode()


def url(u):
    return {"type": "image_url", "image_url": {"url": u}}


def pic(b):
    return url("data:image/png;base64," + b64(b))


def apic(b):
    return {"type": "image", "source": {"type": "base64",
            "media_type": "image/png", "data": b64(b)}}


def txt(t):
    return {"type": "text", "text": t}


def user(*blocks):
    return {"role": "user", "content": list(blocks)}


def ask(s, msgs, path=OPENAI, **kw):
    """(status, text or the error's sentence, prompt tokens)"""
    st, b = post(s, dict(messages=msgs, max_tokens=12, **kw), path)
    j = json.loads(b)
    if st != 200:
        return st, j["error"]["message"], 0
    if path == ANTH:
        return st, j["content"][0]["text"], j["usage"]["input_tokens"]
    return (st, j["choices"][0]["message"]["content"],
            j["usage"]["prompt_tokens"])


def count(s, msgs):
    st, b = post(s, {"messages": msgs}, ANTH + "/count_tokens")
    return st, json.loads(b).get("input_tokens")


def health(s):
    with conn(s) as c:
        c.sendall(b"GET /health HTTP/1.1\r\n\r\n")
        return json.loads(rest(c).partition(b"\r\n\r\n")[2])


def refuses(s, why):
    """no tower: a 400 with a reason, and text still answered"""
    for name, path, b in ("OpenAI", OPENAI, pic(png(1))), \
                         ("Anthropic", ANTH, apic(png(1))):
        st, msg, _ = ask(s, [user(txt("ab"), b)], path)
        check("%s, %s: 400 that says so" % (why, name),
              st == 400 and "see pictures" in msg, (st, msg))
    check(why + ", count_tokens: 400",
          count(s, [user(txt("ab"), apic(png(1)))])[0] == 400)
    old = [user(txt("ab"), pic(png(1))), {"role": "assistant", "content": "c"},
           user(txt("de"))]
    check(why + ", in an earlier turn: 400", ask(s, old)[0] == 400)
    check(why + ", text is answered", ask(s, [user(txt("ab"))])[0] == 200)
    unset(s, why)
    check(why + ", /health", health(s)["images"] is False, health(s))


def unset(s, why):
    """a client that writes its unset fields as null"""
    for path in OPENAI, ANTH:
        x = ask(s, [user(dict(txt("ab"), image_url=None))], path)
        check("%s, text with a null image_url, %s" % (why, path),
              x == ask(s, [user(txt("ab"))], path) and x[0] == 200, x)
    x = ask(s, [user({"type": "image_url", "image_url": None}, txt("ab"))])
    check(why + ", a picture that is null: 400", x[0] == 400, x)


def sees(up, s, model, mm, runner, tmp):
    one, two = png(1), png(2)
    check("/health", health(s)["images"] is True, health(s))
    st, a, n = ask(s, [user(pic(one), txt("ab cd"))])
    plain = ask(s, [user(txt("\nab cd"))])
    # and the text after it starts a piece of its own, which this vocabulary
    # opens with a space
    check("a picture is %d tokens" % TOK, st == 200 and
          n == plain[2] + TOK + 1,
          (st, a, n, plain))
    check("and moves the reply", a != plain[1], a)
    b = ask(s, [user(pic(two), txt("ab cd"))])
    check("another picture, another reply", b[1] != a and b[2] == n, (a, b))
    check("the first again", ask(s, [user(pic(one), txt("ab cd"))])[1] == a)
    if runner:
        f = os.path.join(tmp, "one.png")
        with open(f, "wb") as o:
            o.write(one)
        e = {k: v for k, v in os.environ.items()
             if not k.startswith("CHARSIU_")}
        e.update(CHARSIU_NPU="0", CHARSIU_KV16="0", CHARSIU_ATTN_PV_FMA="0",
                 CHARSIU_THREADS="2", CHARSIU_DIAG="0")
        p = subprocess.run([runner, model, "--mmproj", mm, "--image", f, "-c",
                            "512", "-n", "12", "-q", "--chat", "--sys", "",
                            "--spec", "0", "-p", "<image>\nab cd"], env=e,
                           capture_output=True, timeout=120)
        out = p.stdout.decode(errors="replace")
        check("the reply is charsiu_run --image's", a.strip() and
              a.strip() in out, "%r\n       %r %s" % (a, out, p.stderr[-300:]))

    x = ask(s, [user(apic(one), txt("ab cd"))], ANTH)
    check("Anthropic's shape gives the same reply", x == (200, a, n), (x, a, n))
    check("count_tokens is what the prompt has",
          count(s, [user(apic(one), txt("ab cd"))]) == (200, n))
    st, r = post(s, dict(messages=[user(pic(one), txt("ab cd"))], max_tokens=12,
                         stream=True))
    got = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                  for l in r.decode().split("\n")
                  if l.startswith("data: {"))
    check("streamed too", st == 200 and got == a, (got, a))

    # the spellings a JSON writer may choose
    body = json.dumps(dict(messages=[user(pic(one), txt("ab cd"))],
                           max_tokens=12))
    data = b64(one)
    for name, d in (("\\/", data.replace("/", "\\/")),
                    ("\\u002b", data.replace("+", "\\u002B")),
                    ("line breaks", data[:40] + "\\r\\n" + data[40:])):
        st, r = post(s, body.replace(data, d).encode())
        check("base64 with " + name, st == 200 and
              json.loads(r)["choices"][0]["message"]["content"] == a, r)
    check("the data has both + and /", "+" in data and "/" in data)
    v = ask(s, [user({"type": "image_url", "image_url": pic(one)["image_url"]
                      ["url"]}, txt("ab cd"))])
    check("image_url as a bare string", v[1] == a, v)

    for name, c in ("gray", 0), ("gray and alpha", 4), ("RGBA", 6):
        check("a %s png is the RGB one" % name,
              ask(s, [user(pic(png(1, c)), txt("ab cd"))])[1] == a)

    # two pictures, and their order
    p, q = ([user(pic(x), pic(y), txt("ab"))]
            for x, y in ((one, two), (two, one)))
    x, y = ask(s, p), ask(s, q)
    check("two pictures, in their order", x[0] == y[0] == 200 and x[1] != y[1]
          and x[2] == y[2], (x, y))

    # follow-ups: the cache keeps the picture, and the reply is the one a
    # server that keeps nothing gives
    cold = up(model, "--mmproj", mm, CHARSIU_NO_KV_REUSE="1",
              CHARSIU_NO_BATCH_PREFILL="1")
    talk = [user(pic(one), txt("ab cd ef"))]
    talk += [{"role": "assistant", "content": ask(s, talk)[1]},
             user(txt("gh ij"))]
    a, b = ask(s, talk), ask(cold, talk)
    new = s.reads()[-1]
    check("a follow-up is a fresh server's", a == b and a[0] == 200, (a, b))
    check("and does not read the picture again", new[0] - new[1] >= n,
          (new, n))
    talk[0] = user(pic(two), txt("ab cd ef"))
    a, b = ask(s, talk), ask(cold, talk)
    check("the picture swapped in the history", a == b and
          s.reads()[-1][1] > TOK, (a, b, s.reads()[-1]))
    late = talk + [{"role": "assistant", "content": "k"},
                   user(txt("what"), pic(one))]
    a, b = ask(s, late), ask(cold, late)
    check("a second picture in a later turn", a == b and a[0] == 200, (a, b))
    for i in range(3, 13):      # more than the server keeps
        ask(s, [user(pic(png(i)), txt("ab"))])
    a = ask(s, talk)
    check("after ten others", a == ask(cold, talk), a)

    unset(s, "a tower")
    x, y = (ask(s, [user(pic(bmp(100, h)), txt("ab"))]) for h in (100, -100))
    check("a bmp from the top down is read", x == y and x[0] == 200, (x, y))
    x = ask(s, [user(pic(bmp(100, -2 ** 31)), txt("ab"))])
    check("one of -2^31 rows is not: 400", x[0] == 400, x)

    # a small request does not take the board's memory
    for name, b in ("7000 x 7000 at 16 bits", zeros(7000, 7000, 374)), \
                   ("20 x 20 that inflates to 600 MB", zeros(20, 20, 600)):
        x = ask(s, [user(pic(b), txt("ab"))])
        check("%s: 400" % name, x[0] == 400 and "memory to decode" in x[1], x)
        check("and the server stays small", peak_mb(s) < 400, peak_mb(s))
    x = ask(s, [user(pic(zeros(1000, 1000, 8)), txt("ab"))])
    check("1000 x 1000 at 16 bits is read", x[0] == 200, x)
    # nor its only slot
    for side, scans in (64, 5000), (4000, 60):
        x = ask(s, [user(pic(jpeg(side, scans)), txt("ab"))])
        check("a %d x %d jpeg in %d scans: 400" % (side, side, scans),
              x[0] == 400 and "%d scans" % scans in x[1], x)
    x = ask(s, [user(pic(jpeg(2000, 12)), txt("ab"))])
    check("2000 x 2000 in 12 scans is read", x[0] == 200, x)

    # what is refused, and the server is there afterwards
    big = png(1, w=9000, h=9000, idat=zlib.compress(b"\0" * 1000))
    for name, want, m in (
            ("an http address", "does not download",
             [user(url("http://127.0.0.1/x.png"), txt("ab"))]),
            ("a file address", "does not download",
             [user(url("file:///etc/passwd"), txt("ab"))]),
            ("a data URL that is not base64", "base64",
             [user(url("data:image/png,abc"), txt("ab"))]),
            ("no url", "base64", [user({"type": "image_url"}, txt("ab"))]),
            ("not base64", "not base64",
             [user(url("data:image/png;base64,ab*d"), txt("ab"))]),
            ("nothing in it", "not base64",
             [user(url("data:image/png;base64,"), txt("ab"))]),
            ("not a picture", "not a jpeg", [user(pic(b"hello, world"))]),
            ("a picture cut short", "picture 1", [user(pic(one[:60]))]),
            ("9000 x 9000", "9000 x 9000", [user(pic(big))]),
            ("nine pictures", "at most 8",
             [user(*[pic(one)] * 9)]),
            ("a picture in the system prompt", "user message",
             [{"role": "system", "content": [pic(one)]}, user(txt("ab"))])):
        x = ask(s, m)
        check("%s: 400" % name, x[0] == 400 and want in x[1], x)
    x = ask(s, [user({"type": "image", "source": {"type": "url", "url":
                                                  "http://127.0.0.1/"}})], ANTH)
    check("Anthropic's url source: 400", x[0] == 400 and
          "does not download" in x[1], x)
    x = ask(s, [user(*[pic(png(i)) for i in range(8)], txt("ab " * 200))])
    check("longer than the context: 400", x[0] == 400 and "context" in x[1], x)

    # text that looks like a marker is text
    st, r = post(s, b'{"max_tokens":4,"messages":[{"role":"user","content":'
                 b'"a\xffb <image> c"}]}')
    check("a stray 0xff is no picture", st == 200 and
          json.loads(r)["usage"]["prompt_tokens"] < TOK + 20, r)
    st, r = post(s, b'{"max_tokens":4,"messages":[{"role":"us\xffer","content":'
                 b'"ab"}]}')
    check("nor is one in a role", st == 200, r)
    check("a picture alone", ask(s, [user(pic(one))])[0] == 200)
    check("the server is there", ask(s, [user(txt("ab"))])[0] == 200)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    binary = os.path.abspath(sys.argv[1])
    runner = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None
    servers = []
    with tempfile.TemporaryDirectory() as tmp:
        def up(model, *args, **env):
            s = serve_prompt.Server(binary, model, env, os.path.join(
                tmp, "log%d" % len(servers)), *args)
            servers.append(s)
            return s
        try:
            model = os.path.join(tmp, "llama.gguf")
            serve_prompt.gguf(model, "llama")
            refuses(up(model), "no tower")
            mm = tower(os.path.join(tmp, "tower.gguf"), serve_prompt.D)
            sees(up, up(model, "--mmproj", mm), model, mm, runner, tmp)

            beside = os.path.join(tmp, "mmproj-llama.gguf")
            tower(beside, serve_prompt.D)
            check("a tower beside the model is found",
                  ask(up(model), [user(pic(png(1)), txt("ab"))])[0] == 200)
            wrong = tower(beside, serve_prompt.D // 2)
            refuses(up(model), "another model's tower")
            p = subprocess.run([binary, model, "--mmproj", wrong, "--port",
                                "1"], capture_output=True, timeout=60)
            check("and named, it ends the start", p.returncode == 1 and
                  b"belongs to another model" in p.stderr, p.stderr)
            with open(beside, "wb") as f:
                f.write(b"not a gguf")
            refuses(up(model), "a broken tower")
        finally:
            for s in servers:
                s.p.kill()
                s.p.wait()
    if BAD:
        sys.exit("serve_images: %d FAILED" % len(BAD))
    print("serve_images: every picture was read or refused")


if __name__ == "__main__":
    main()
