#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
charsiu_serve against clients that are careless, slow or hostile, on the tiny
random model of serve_prompt.py. One request is served at a time, so a client
that can hold it or end it does so to everybody.

  serve_http.py charsiu_serve [NAME ...]     only the checks so named
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_prompt  # noqa: E402
from serve_prompt import user  # noqa: E402

BAD = []
TESTS = []


def check(name, ok, why=""):
    print("  %s %s" % ("ok  " if ok else "FAIL", name))
    if not ok:
        BAD.append(name)
        print("       " + str(why)[:600])


def test(f):
    TESTS.append(f)
    return f


class Env:
    """the binary, a directory, and servers that end with the test"""
    def __init__(self, binary, tmp):
        self.binary, self.tmp, self.up = binary, tmp, []
        self.model = self.gguf()

    def gguf(self, name="llama", **kw):
        p = os.path.join(self.tmp, name + ".gguf")
        serve_prompt.gguf(p, "llama", **kw)
        return p

    def server(self, model=None, *args, **env):
        s = serve_prompt.Server(self.binary, model or self.model, env,
                                os.path.join(self.tmp, "log%d" % len(self.up)),
                                *args)
        self.up.append(s)
        return s

    def close(self):
        for s in self.up:
            s.p.kill()
            s.p.wait()
        self.up = []


def conn(s, timeout=20):
    return socket.create_connection(("127.0.0.1", s.port), timeout)


def rest(c):
    r = b""
    try:
        while True:
            b = c.recv(65536)
            if not b:
                break
            r += b
    except (ConnectionResetError, socket.timeout):
        pass
    return r


def raw(s, data, timeout=20):
    """bytes out, bytes back: (status, body)"""
    with conn(s, timeout) as c:
        c.sendall(data)
        r = rest(c)
    h, _, b = r.partition(b"\r\n\r\n")
    f = h.split(b" ")
    return (int(f[1]) if len(f) > 1 and f[1].isdigit() else 0), b


def post(s, body, path="/v1/chat/completions", head=b""):
    if not isinstance(body, bytes):
        body = json.dumps(body).encode()
    return raw(s, b"POST %s HTTP/1.1\r\nContent-Length: %d\r\n%s\r\n" %
               (path.encode(), len(body), head) + body)


def alive(s):
    return s.p.poll() is None and raw(s, b"GET /health HTTP/1.1\r\n\r\n")[0] == 200


# ---- the checks ----


@test
def start_token(e):
    n = {}
    for bos in None, True, False:
        s = e.server(e.gguf("bos%s" % bos, add_bos=bos))
        a = s.ask([user("abc")])[2]
        b = json.loads(post(s, {"messages": [user("abc")]},
                            "/v1/messages/count_tokens")[1])["input_tokens"]
        check("count_tokens is what the prompt has", a == b, (a, b))
        n[bos] = a
    check("one start token unless the file says no",
          n[None] == n[True] == n[False] + 1, n)


@test
def expect_continue(e):
    s = e.server()
    body = json.dumps({"messages": [user("abc")], "max_tokens": 2}).encode()
    with conn(s, 5) as c:
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nExpect: 100-continue"
                  b"\r\nContent-Length: %d\r\n\r\n" % len(body))
        try:
            got = c.recv(100)
        except socket.timeout:
            got = b"nothing in 5 s"
        check("100 Continue comes before the body", b" 100 " in got, got)
        c.sendall(body)
        got = rest(c)
        check("and the reply after it", b"200 OK" in got, got)


@test
def slow_clients(e):
    """a head and a body a byte at a time, each on a server of its own"""
    body = json.dumps({"messages": [user("abc")], "max_tokens": 2}).encode()
    drips = {"head": (b"POST /v1/chat/completions HTTP/1.1\r\nX: ", b"a"),
             "headers": (b"GET /health HTTP/1.1\r\n", b"X: a\r\n"),
             "body": (b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length:"
                      b" 1000\r\n\r\n", b" ")}
    took = {}

    def one(name, s):
        start, piece = drips[name]
        t0 = time.time()
        c = conn(s)
        c.sendall(start)
        done = threading.Event()

        def drip():
            while not done.wait(0.5):
                try:
                    c.sendall(piece)
                except OSError:
                    return
        threading.Thread(target=drip, daemon=True).start()
        try:
            st = raw(s, b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length:"
                     b" %d\r\n\r\n" % len(body) + body, 45)[0] \
                if name == "body" else raw(s, b"GET /health HTTP/1.1\r\n\r\n", 45)[0]
        except OSError as x:
            st = repr(x)
        took[name] = (st, time.time() - t0)
        done.set()
        c.close()

    th = [threading.Thread(target=one, args=(n, e.server())) for n in drips]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for n, (st, s) in sorted(took.items()):
        check("a slow %s does not hold the next client" % n,
              st == 200 and s < 45, "%s after %.0f s" % (st, s))


def shim(e, name, body):
    """a library whose accept() is `body`, for LD_PRELOAD"""
    src, so = (os.path.join(e.tmp, name + x) for x in (".c", ".so"))
    with open(src, "w") as f:
        f.write("""#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <sys/socket.h>
int accept(int s, struct sockaddr *a, socklen_t *l)
{
	int (*real)(int, struct sockaddr *, socklen_t *) = dlsym(RTLD_NEXT, "accept");
%s
}
""" % body)
    subprocess.check_call([os.environ.get("CC", "cc"), "-shared", "-fPIC", "-o",
                           so, src, "-ldl"])
    return so


@test
def slow_reader(e):
    """a long streamed reply taken a little at a time. Loopback would hold all
    of it in the kernel, so accept() gives the server a small send buffer."""
    s = e.server(None, "-c", "8192", LD_PRELOAD=shim(e, "sndbuf", """
	int fd = real(s, a, l), n = 4096;
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &n, sizeof(n));
	return fd;"""))
    c = socket.socket()
    c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
    c.connect(("127.0.0.1", s.port))
    body = json.dumps({"messages": [user("abc")], "max_tokens": 4096,
                       "stream": True}).encode()
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n"
              b"\r\n" % len(body) + body)
    t0 = time.time()
    done = threading.Event()

    def sip():
        while not done.wait(1):
            try:
                c.recv(1024)
            except OSError:
                return
    threading.Thread(target=sip, daemon=True).start()
    try:
        st = raw(s, b"GET /health HTTP/1.1\r\n\r\n", 110)[0]
    except OSError as x:
        st = repr(x)
    took = time.time() - t0
    done.set()
    c.close()
    log = open(s.log).read()
    check("a client that sips its reply is given up on", st == 200 and
          "client hung up" in log, "%s after %.0f s\n%s" % (st, took, log[-300:]))


@test
def accept_errors(e):
    s = e.server(None, LD_PRELOAD=shim(e, "accept", """
	static const int e[] = { ECONNABORTED, EMFILE, EPROTO };
	static int n;
	if (n < 3) { errno = e[n++]; return -1; }
	return real(s, a, l);"""))
    try:
        ok = alive(s)
    except OSError as x:
        ok, s.why = False, repr(x)
    check("a failed accept does not end the server", ok, s.p.poll())


@test
def utf8_reply(e):
    # a head that writes nothing but the bytes 0x80 to 0xff
    s = e.server(e.gguf("bytes", head=lambda r: 5 + 128 <= r < 5 + 256))
    for path in "/v1/chat/completions", "/v1/messages":
        for stream in False, True:
            st, b = post(s, {"messages": [user("abc")], "max_tokens": 40,
                             "stream": stream}, path)
            try:
                b.decode()
                why = ""
            except UnicodeDecodeError as x:
                why = repr(x)[:200]
            check("%s%s is UTF-8" % (path, " streamed" if stream else ""),
                  st == 200 and not why and len(b) > 100, "%s %s" % (st, why))
    st, b = raw(s, b"GET /\xff\xfe HTTP/1.1\r\n\r\n")
    check("an error that repeats the request is UTF-8", st == 404 and
          b.decode(errors="ignore").encode() == b, b)


@test
def json_escapes(e):
    s = e.server()

    def ask(content, extra=b""):
        st, b = post(s, b'{"max_tokens":8%s,"messages":[{"role":"user",'
                     b'"content":%s}]}' % (extra, content))
        return st, json.loads(b)
    a, b = ask(b'"abc\\u0000def"'), ask(b'"abc"')
    check("the text after \\u0000 is read", a[0] == 200 and
          a[1]["usage"]["prompt_tokens"] >= b[1]["usage"]["prompt_tokens"] + 3,
          (a, b))
    a = ask(b'[{"type":"text","text":"\\u0000"},{"type":"text","text":"abc"}]')
    check("and the blocks after one", a[0] == 200 and
          a[1]["usage"]["prompt_tokens"] > b[1]["usage"]["prompt_tokens"], a)
    for bad in b'"\\u12"', b'"\\uzzzz"', b'"\\u"', b'"abc\\u123"':
        check("%s is not JSON" % bad.decode(), ask(bad)[0] == 400, ask(bad))
    check("a NUL in a number is not JSON", ask(b'"a"', b',"n":1\0')[0] == 400)
    a = ask(b'"\\ud83d\\ude00 \\u00e9"')
    check("a surrogate pair still is", a[0] == 200, a)


@test
def content_length(e):
    s = e.server()
    body = json.dumps({"messages": [user("abc")], "max_tokens": 2}).encode()

    def st(*heads):
        return raw(s, b"POST /v1/chat/completions HTTP/1.1\r\n" +
                   b"".join(h + b"\r\n" for h in heads) + b"\r\n" + body)[0]
    n = b"Content-Length: %d" % len(body)
    for want, name, heads in (
            (200, "one", [n]), (200, "the same twice", [n, n]),
            (200, "no space, one after", [n.replace(b" ", b"") + b" "]),
            (400, "two that differ", [b"Content-Length: 2", n]),
            (400, "a negative one", [b"Content-Length: -1"]),
            (400, "a word", [b"Content-Length: ten"]),
            (400, "a list", [n + b", 5"]),
            (400, "none", []),
            (413, "2^64 and more", [b"Content-Length: 18446744073709551700"]),
            (413, "2^32", [b"Content-Length: 4294967296"]),
            (411, "chunked", [b"Transfer-Encoding: chunked"]),
            (411, "chunked and a length", [b"Transfer-Encoding: chunked", n])):
        got = st(*heads)
        check("Content-Length, %s: %d" % (name, want), got == want, got)
    check("and the server is there", alive(s))


@test
def log_bytes(e):
    s = e.server()
    raw(s, b"G\x1b[2J /\x1b]0;title\x07 HTTP/1.1\r\n\r\n")
    post(s, {"messages": []}, "/v1/chat/completions/\x1b[31m")
    log = open(s.log, "rb").read()
    check("no control byte of a request in the log", b"404" in log and
          not any(c < 32 and c != 10 for c in log), log)


@test
def seeds(e):
    s = e.server()
    talk = [user("abc def")]
    plain = s.ask(talk, temperature=0)[0]
    for seed in 1, 2**64 - 1, 2**70:
        x = [s.ask(talk, temperature=50, top_p=1, seed=seed)[0] for _ in "ab"]
        check("seed %d samples, and repeats" % seed,
              x[0] == x[1] != plain, (x, plain))


@test
def nulls(e):
    s = e.server()

    def ask(**kw):
        return json.loads(post(s, dict(messages=[user("abc")], **kw))[1])
    a = ask(max_tokens=None, max_completion_tokens=3)
    check("max_completion_tokens beside a null max_tokens",
          a["usage"]["completion_tokens"] == 3, a)
    a = ask(max_tokens=20)["choices"][0]["message"]["content"]
    b = ask(max_tokens=20, stop_sequences=None, stop=a[5:7])
    check("stop beside a null stop_sequences",
          a[5:7] not in b["choices"][0]["message"]["content"], (a, b))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as tmp:
        e = Env(os.path.abspath(sys.argv[1]), tmp)
        for f in TESTS:
            if len(sys.argv) > 2 and f.__name__ not in sys.argv[2:]:
                continue
            try:
                f(e)
            except (OSError, ValueError) as x:
                check(f.__name__, False, repr(x))
            finally:
                e.close()
    if BAD:
        sys.exit("serve_http: %d FAILED" % len(BAD))
    print("serve_http: every client got its answer and nobody waited for one")


if __name__ == "__main__":
    main()
