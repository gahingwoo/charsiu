#!/usr/bin/env python3
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
"""Check a running charsiu serve from outside, the way a client sees it.

    tools/serve_check.py HOST PORT [LABEL]

Start the server first (charsiu serve, or build/charsiu_serve MODEL --port N);
an instruct model that can count and add is enough, CPU or NPU. Prints one
PASS or FAIL line a check and a count; exits 1 if any failed. About two
minutes on a CPU, thirty seconds of it the silent-client check.

What it covers: /v1/models, a JSON 404, OpenAI and Anthropic replies streamed
and not, every server-sent event valid utf-8 JSON (Chinese and emoji), stop
sequences in both dialects, seed, malformed and empty requests, an escaped
emoji, a conversation past the context, two clients at once, a client hanging
up mid-stream, Expect: 100-continue, and a client that connects and says
nothing.
"""
import json, socket, sys, threading, time

H = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 11434
LABEL = sys.argv[3] if len(sys.argv) > 3 else "serve"
res = []


def log(name, ok, detail=""):
    res.append((name, ok))
    print(f"[{LABEL}] {'PASS' if ok else 'FAIL'} {name}  {detail}", flush=True)


def raw(req, timeout=120, read_limit=None):
    s = socket.create_connection((H, PORT), timeout=timeout)
    s.sendall(req)
    out = b""
    try:
        while True:
            d = s.recv(65536)
            if not d:
                break
            out += d
            if read_limit and len(out) >= read_limit:
                break
    except socket.timeout:
        out += b"<<TIMEOUT>>"
    s.close()
    return out


def post(path, body, extra=b""):
    if isinstance(body, (dict, list)):
        body = json.dumps(body).encode()
    req = (f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
           f"Content-Length: {len(body)}\r\n").encode() + extra + b"\r\n" + body
    return raw(req)


def split(resp):
    head, _, body = resp.partition(b"\r\n\r\n")
    if head.startswith(b"HTTP/1.1 100"):
        head, _, body = body.partition(b"\r\n\r\n")
    status = head.split(b"\r\n")[0].decode(errors="replace")
    return status, head, body


def sse(body):
    evs = []
    bad = 0
    for line in body.split(b"\n"):
        if line.startswith(b"data: "):
            d = line[6:]
            if d == b"[DONE]":
                evs.append("[DONE]")
                continue
            try:
                evs.append(json.loads(d.decode("utf-8")))
            except Exception:
                bad += 1
    return evs, bad


U = lambda t: [{"role": "user", "content": t}]

# 1. simple GETs
st, h, b = split(raw(b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n"))
log("models", "200" in st and json.loads(b)["data"][0]["id"])
st, h, b = split(raw(b"GET /v1/models/whatever HTTP/1.1\r\nHost: x\r\n\r\n"))
try:
    ok = json.loads(b).get("object") == "model"
except Exception:
    ok = False
log("models/NAME is one object", ok, b[:80])
st, h, b = split(raw(b"GET /nope HTTP/1.1\r\nHost: x\r\n\r\n"))
try:
    ok = "404" in st and "message" in json.loads(b)["error"]
except Exception:
    ok = False
log("404 has a JSON body", ok, st)

# 2. OpenAI non-stream
st, h, b = split(post("/v1/chat/completions",
                      {"messages": U("Say hello in five words."), "max_tokens": 16}))
try:
    j = json.loads(b)
    txt = j["choices"][0]["message"]["content"]
    log("openai non-stream", "200" in st and len(txt) > 0, repr(txt)[:80] + " " + j["choices"][0]["finish_reason"])
except Exception as e:
    log("openai non-stream", False, repr(b[:200]))

# 3. OpenAI stream
st, h, b = split(post("/v1/chat/completions",
                      {"messages": U("Say hello in five words."), "max_tokens": 16, "stream": True}))
evs, bad = sse(b)
txt = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e != "[DONE]")
role = any(e != "[DONE]" and e["choices"][0]["delta"].get("role") == "assistant" for e in evs)
log("openai stream parses", bad == 0 and evs and evs[-1] == "[DONE]", f"{len(evs)} events, {bad} bad, {txt!r}"[:120])
log("openai stream first chunk names the role", role)

# 4. utf-8 in a stream
st, h, b = split(post("/v1/chat/completions",
                      {"messages": U("\u7528\u4e2d\u6587\u4ecb\u7ecd\u4e00\u4e0b\u4f60\u81ea\u5df1\uff0c\u7528\u4e00\u53e5\u8bdd\u3002"), "max_tokens": 40, "stream": True}))
evs, bad = sse(b)
txt = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e != "[DONE]")
log("chinese stream: every event is valid utf-8 JSON", bad == 0, f"{bad} bad events, {txt!r}"[:120])
st, h, b = split(post("/v1/chat/completions",
                      {"messages": U("Reply with three emoji and nothing else."), "max_tokens": 24, "stream": True}))
evs, bad = sse(b)
txt = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e != "[DONE]")
log("emoji stream: every event is valid utf-8 JSON", bad == 0, f"{bad} bad events, {txt!r}"[:120])

# 5. stop sequences
q = U("Count from 1 to 10, separated by commas. Only the numbers.")
st, h, b = split(post("/v1/chat/completions", {"messages": q, "max_tokens": 40}))
full = json.loads(b)["choices"][0]["message"]["content"]
st, h, b = split(post("/v1/chat/completions", {"messages": q, "max_tokens": 40, "stop": ["5"]}))
j = json.loads(b)
t = j["choices"][0]["message"]["content"]
log("openai stop (non-stream)", "5" not in t and j["choices"][0]["finish_reason"] == "stop" and len(t) < len(full),
    f"full={full!r} cut={t!r}")
st, h, b = split(post("/v1/chat/completions", {"messages": q, "max_tokens": 40, "stop": "5", "stream": True}))
evs, bad = sse(b)
t = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e != "[DONE]")
log("openai stop (stream)", "5" not in t and bad == 0, repr(t))

# 6. Anthropic
st, h, b = split(post("/v1/messages", {"model": "x", "max_tokens": 40, "system": "Answer in French.",
                                       "messages": [{"role": "user", "content": [{"type": "text", "text": "Say good morning."}]}]}))
try:
    j = json.loads(b)
    log("anthropic non-stream", j["type"] == "message" and j["content"][0]["text"], repr(j["content"][0]["text"])[:80] + " " + j["stop_reason"])
except Exception:
    log("anthropic non-stream", False, repr(b[:200]))
st, h, b = split(post("/v1/messages", {"model": "x", "max_tokens": 8,
                                       "messages": [{"role": "user", "content": [{"type": "text", "text": "What is 2+2? Reply with the number only."}]}]}))
try:
    t = json.loads(b)["content"][0]["text"]
    log("anthropic text block is read (2+2)", "4" in t, repr(t))
except Exception:
    log("anthropic text block is read (2+2)", False, repr(b[:200]))
st, h, b = split(post("/v1/messages", {"model": "x", "max_tokens": 40, "stream": True, "messages": q,
                                       "stop_sequences": ["5"]}))
evs, bad = sse(b)
t = "".join(e["delta"].get("text", "") for e in evs if e != "[DONE]" and e.get("type") == "content_block_delta")
md = [e for e in evs if e != "[DONE]" and e.get("type") == "message_delta"]
sr = md[0]["delta"] if md else {}
log("anthropic stream stop_sequences", "5" not in t and sr.get("stop_reason") == "stop_sequence" and sr.get("stop_sequence") == "5",
    f"{t!r} {sr}")

# 7. sampling with a seed
body = {"messages": U("Write a word."), "max_tokens": 12, "temperature": 1.0, "top_p": 0.95, "seed": 7}
a = json.loads(split(post("/v1/chat/completions", body))[2])["choices"][0]["message"]["content"]
c = json.loads(split(post("/v1/chat/completions", body))[2])["choices"][0]["message"]["content"]
log("seed makes sampling repeatable", a == c, f"{a!r} vs {c!r}")

# 8. malformed JSON and other bad requests
for name, bd in [("truncated JSON", b'{"messages":[{"role":"user","content":"hi"}'),
                 ("not JSON", b"hello"),
                 ("empty body", b""),
                 ("empty messages", b'{"messages":[]}'),
                 ("no messages", b'{"prompt":"hi"}')]:
    t0 = time.time()
    st, h, b = split(post("/v1/chat/completions", bd))
    try:
        ok = "400" in st and json.loads(b)["error"]["message"]
    except Exception:
        ok = False
    log(f"bad request: {name} -> 400 JSON", ok, f"{st} {b[:100]!r} {time.time()-t0:.1f}s")

# 9. surrogate pairs in input
a = json.loads(split(post("/v1/messages/count_tokens", '{"messages":[{"role":"user","content":"\\ud83d\\ude00"}]}'.encode()))[2])
c = json.loads(split(post("/v1/messages/count_tokens", json.dumps({"messages": U("\U0001F600")}, ensure_ascii=False).encode()))[2])
log("an escaped emoji reads as the emoji", a == c, f"{a} vs {c}")

# 10. too long
big = "word " * 6000
t0 = time.time()
st, h, b = split(post("/v1/chat/completions", {"messages": U(big), "max_tokens": 4}))
try:
    j = json.loads(b)
    ok = "400" in st and "context" in j["error"]["message"]
except Exception:
    ok = False
log("longer than the context -> 400", ok, f"{st} {b[:160]!r} {time.time()-t0:.1f}s")
msgs = [{"role": "user", "content": "a" * 30000}, {"role": "assistant", "content": "b" * 30000},
        {"role": "user", "content": "c" * 30000}, {"role": "user", "content": "What is 2+2?"}]
t0 = time.time()
r = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 4})
st, h, b = split(r)
log("three 30 KB turns -> refused, server alive", "400" in st, f"{st} {b[:160]!r} {time.time()-t0:.1f}s")
st, h, b = split(raw(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n", timeout=10))
log("server alive after the long ones", "200" in st, st)

# 11. two concurrent clients
out = [None, None]


def worker(k):
    out[k] = split(post("/v1/chat/completions", {"messages": U(f"Name a colour. ({k})"), "max_tokens": 10}))


ts = [threading.Thread(target=worker, args=(k,)) for k in range(2)]
t0 = time.time()
[t.start() for t in ts]
[t.join() for t in ts]
ok = all(o and "200" in o[0] and json.loads(o[2])["choices"][0]["message"]["content"] for o in out)
log("two concurrent clients both answered", ok, f"{time.time()-t0:.1f}s")

# 12. hang up mid-stream, then time the next request
body = json.dumps({"messages": U("Write a long story about a dragon."), "max_tokens": 300, "stream": True}).encode()
req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body
s = socket.create_connection((H, PORT))
s.sendall(req)
got = b""
while got.count(b"data: ") < 4:
    got += s.recv(4096)
s.close()
t0 = time.time()
st, h, b = split(post("/v1/chat/completions", {"messages": U("Say yes."), "max_tokens": 4}))
dt = time.time() - t0
log("after a hang-up the next request is not stuck behind it", "200" in st and dt < 20, f"{dt:.1f}s")

# 13. Expect: 100-continue
pad = "x " * 1200
body = json.dumps({"messages": U("Say ok." + pad[:0]), "max_tokens": 1, "pad": pad}).encode()
t0 = time.time()
s = socket.create_connection((H, PORT), timeout=10)
s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n"
           f"Expect: 100-continue\r\n\r\n").encode())
s.settimeout(3)
try:
    first = s.recv(100)
except socket.timeout:
    first = b"<<no 100 within 3 s>>"
s.close()
log("Expect: 100-continue is answered", first.startswith(b"HTTP/1.1 100"), repr(first[:30]))

# 14. a silent client must not hold the server forever
s = socket.create_connection((H, PORT))
t0 = time.time()
r = raw(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n", timeout=45)
dt = time.time() - t0
s.close()
log("a silent client does not block the next one past 31 s", b"200" in r and dt < 31.5, f"{dt:.1f}s")

print(f"[{LABEL}] {sum(1 for _, o in res if o)}/{len(res)} passed", flush=True)
sys.exit(0 if all(o for _, o in res) else 1)
