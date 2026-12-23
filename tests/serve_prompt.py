#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
charsiu_serve reads a prompt in batches: is the reply the token loop's?

Two servers on a tiny random model made here, one as it ships and one with
CHARSIU_NO_BATCH_PREFILL=1 CHARSIU_NO_KV_REUSE=1, which reads every token of
every request alone from position 0. The same requests go to both, in the
patterns that put a batch somewhere other than the start of the cache: a new
conversation, follow-ups with every remainder mod 4, an edited history, a
prompt of several chunks, one near the context limit, a short one after it.
Every greedy reply must be the same bytes, the first server must have batched,
and the second must not.

The model is random, so its replies mean nothing; what they have to do is
depend on the whole prompt. The control asks for that: the same conversation
with another first message must be answered differently.

  serve_prompt.py charsiu_serve [NAME=VALUE ...]

NAME=VALUE goes to both servers. The simulator builds (charsiu_serve_r88sim)
take CHARSIU_SOC=rk3588 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1.
"""
import json
import os
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time

CTX = 512
D, HEADS, KV, HD, FF, LAYERS = 64, 4, 2, 16, 1024, 4


def gguf(path, arch, add_bos=None, head=lambda r: r >= 5 + 256):
    rnd = random.Random(7)
    special = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]
    toks = special + ["<0x%02X>" % i for i in range(256)] + ["\u2581"] + \
        [chr(c) for c in range(33, 127)]
    types = [2, 3, 3, 3, 3] + [6] * 256 + [1] * 95
    vocab = len(toks)

    def q8(rows, cols, std, keep=lambda r: True):
        # Q8_0: blocks of 32, an fp16 scale and 32 signed bytes, uniform
        scale = struct.pack("<e", std / 73.9)
        return cols, rows, 8, b"".join(
            scale + (rnd.randbytes(32) if keep(r) else bytes(32))
            for r in range(rows) for _ in range(cols // 32))

    def ones(n, v=1.0):
        return n, 1, 0, struct.pack("<%df" % n, *[v] * n)

    # gemma multiplies its embeddings by sqrt(D); left at 1.0 they drown what
    # the attention adds and the reply only depends on the last few tokens
    t = {"token_embd.weight": q8(vocab, D, 0.125 if arch == "gemma3" else 1.0),
         # printable replies only: every other row of the head is zero
         "output.weight": q8(vocab, D, 1.0, head),
         "output_norm.weight": ones(D)}
    for i in range(LAYERS):
        b = "blk.%d." % i
        t[b + "attn_norm.weight"] = ones(D)
        t[b + "ffn_norm.weight"] = ones(D)
        t[b + "attn_q.weight"] = q8(HEADS * HD, D, 0.2)
        t[b + "attn_k.weight"] = q8(KV * HD, D, 0.2)
        t[b + "attn_v.weight"] = q8(KV * HD, D, 1.0)
        t[b + "attn_output.weight"] = q8(D, HEADS * HD, 1.0)
        t[b + "ffn_gate.weight"] = q8(FF, D, 0.1)
        t[b + "ffn_up.weight"] = q8(FF, D, 0.1)
        t[b + "ffn_down.weight"] = q8(D, FF, 0.05)
        if arch == "gemma3":
            # 9 times the scores, or attention averages the whole context
            t[b + "attn_q_norm.weight"] = ones(HD, 3.0)
            t[b + "attn_k_norm.weight"] = ones(HD, 3.0)
            t[b + "post_attention_norm.weight"] = ones(D)
            t[b + "post_ffw_norm.weight"] = ones(D)

    def s(x):
        x = x.encode()
        return struct.pack("<Q", len(x)) + x

    def u32(k, v):
        return s(k) + struct.pack("<II", 4, v)

    def arr(k, ty, items):
        return s(k) + struct.pack("<IIQ", 9, ty, len(items)) + b"".join(items)

    kv = [s("general.architecture") + struct.pack("<I", 8) + s(arch),
          s("tokenizer.ggml.model") + struct.pack("<I", 8) + s("llama"),
          arr("tokenizer.ggml.tokens", 8, [s(x) for x in toks]),
          arr("tokenizer.ggml.scores", 6, [struct.pack("<f", 0.0)] * vocab),
          arr("tokenizer.ggml.token_type", 5,
              [struct.pack("<i", x) for x in types]),
          u32("tokenizer.ggml.unknown_token_id", 0),
          u32("tokenizer.ggml.bos_token_id", 1),
          u32("tokenizer.ggml.eos_token_id", 2)]
    for k, v in (("embedding_length", D), ("block_count", LAYERS),
                 ("attention.head_count", HEADS),
                 ("attention.head_count_kv", KV),
                 ("attention.key_length", HD), ("rope.dimension_count", HD),
                 ("feed_forward_length", FF), ("context_length", 4096)):
        kv.append(u32(arch + "." + k, v))
    if add_bos is not None:
        kv.append(s("tokenizer.ggml.add_bos_token") +
                  struct.pack("<IB", 7, add_bos))
    if arch == "gemma3":        # every other layer slides
        kv.append(u32(arch + ".attention.sliding_window", 24))
        kv.append(u32(arch + ".attention.sliding_window_pattern", 2))

    head, data = b"GGUF" + struct.pack("<IQQ", 3, len(t), len(kv)), b""
    head += b"".join(kv)
    for name, (ne0, ne1, ty, raw) in t.items():
        dims = (ne0,) if ne1 == 1 else (ne0, ne1)
        head += s(name) + struct.pack("<I", len(dims))
        head += b"".join(struct.pack("<Q", x) for x in dims)
        head += struct.pack("<IQ", ty, len(data))
        data += raw + bytes(-len(raw) % 32)
    with open(path, "wb") as f:
        f.write(head + bytes(-len(head) % 32) + data)


class Server:
    def __init__(self, binary, model, env, log, *args):
        with socket.socket() as so:
            so.bind(("127.0.0.1", 0))
            self.port = so.getsockname()[1]
        self.log = log
        e = {k: v for k, v in os.environ.items()
             if not k.startswith("CHARSIU_")}
        # the half precision KV cache is read by decode and not by a batch, so
        # with it the two paths round differently by design: named off here,
        # as in tests/pad_identity.sh
        e.update(CHARSIU_NPU="0", CHARSIU_KV16="0", CHARSIU_ATTN_PV_FMA="0",
                 CHARSIU_NPU3588_LATTN="0", CHARSIU_THREADS="2")
        e.update(env)
        with open(log, "w") as f:
            self.p = subprocess.Popen(
                [binary, model, "--host", "127.0.0.1", "--port",
                 str(self.port), "-c", str(CTX), *args], env=e, stderr=f,
                stdout=f)
        for _ in range(600):
            if "ready on" in open(log).read():
                return
            if self.p.poll() is not None:
                break
            time.sleep(0.05)
        sys.exit("serve_prompt: the server did not start:\n" + open(log).read())

    def send(self, msgs, **kw):
        body = json.dumps(dict(messages=msgs, max_tokens=16, **kw)).encode()
        return (b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d"
                b"\r\n\r\n" % len(body)), body

    def ask(self, msgs, **kw):
        head, body = self.send(msgs, **kw)
        with socket.create_connection(("127.0.0.1", self.port), 60) as c:
            c.sendall(head + body)
            r = b"".join(iter(lambda: c.recv(65536), b""))
        h, _, b = r.partition(b"\r\n\r\n")
        if b" 200 " not in h.split(b"\r\n")[0]:
            return None, r.decode(), 0
        j = json.loads(b)
        return (j["choices"][0]["message"]["content"],
                j["choices"][0]["finish_reason"], j["usage"]["prompt_tokens"])

    def reads(self):
        """(prompt, new, batched) of every request so far"""
        return [tuple(map(int, m)) for m in re.findall(
            r"prompt (\d+) tok \((\d+) new, (\d+) batched\)",
            open(self.log).read())]


def user(text):
    return {"role": "user", "content": text}


def text(n, seed):
    r = random.Random(seed)
    return "".join(r.choice("abcdefgh ijklmnop.") for _ in range(n))


def run(binary, arch, extra, tmp):
    model = os.path.join(tmp, arch + ".gguf")
    gguf(model, arch)
    a = Server(binary, model, extra, os.path.join(tmp, "batched.log"))
    b = Server(binary, model, dict(extra, CHARSIU_NO_BATCH_PREFILL="1",
                                   CHARSIU_NO_KV_REUSE="1"),
               os.path.join(tmp, "loop.log"))
    bad = []

    def both(name, msgs):
        x, y = a.ask(msgs), b.ask(msgs)
        (n, new, bat), (_, bnew, bbat) = a.reads()[-1], b.reads()[-1]
        why = ""
        if x[0] is None or x != y:
            why = "replies differ\n      batched    %r\n      token loop %r" \
                % (x, y)
        elif new > 1 and bat < new - 1:
            why = "%d of %d new tokens batched" % (bat, new)
        elif bbat or bnew != n:
            why = "the reference batched, or kept its cache"
        print("  %s %-7s %-24s %4d tokens, %4d new" %
              ("FAIL" if why else "ok  ", arch, name, n, new))
        if why:
            print("    " + why)
            bad.append(name)
        return x[0] or "", new

    try:
        talk = [user(text(20, 1))]
        first, _ = both("new conversation", talk)
        for k in range(1, 6):   # each remainder, from a position further on
            talk += [{"role": "assistant", "content": first},
                     user(text(k, 10 + k))]
            first, new = both("follow-up, %d more" % k, talk)
            if new > 60:
                bad.append("reuse")
                print("  FAIL a follow-up read %d tokens again" % new)
        edit = [dict(m) for m in talk]
        edit[0]["content"] = text(20, 2)
        other, _ = both("edited history", edit)
        if other == first:
            bad.append("control")
            print("  FAIL the reply does not depend on the first message")
        both("several chunks", [user(text(330, 3))])
        both("one chunk, rolled back", [user(text(100, 4))])

        # the longest prompt that is not refused: n + 8 < CTX
        base = a.ask([user("x")])[2] - 1
        near = [user(text(CTX - 9 - base, 5))]
        both("near the limit", near)
        n = a.reads()[-1][0]
        if n != CTX - 9:
            bad.append("limit")
            print("  FAIL the prompt near the limit is %d tokens" % n)
        if a.ask([user(near[0]["content"] + "x")])[0] is not None:
            bad.append("refusal")
            print("  FAIL a prompt one token longer was not refused")
        # the same place reached from the middle of the cache
        half = [user(text(200, 6))]
        r, _ = both("half the context", half)
        half += [{"role": "assistant", "content": r}, user("")]
        n = a.ask(half[:2] + [user("x")])[2] - 1
        half[2]["content"] = text(CTX - 9 - n, 7)
        both("follow-up to the limit", half)

        # A client that is gone before its turn: the first request holds the
        # server until its body is whole, and the second is reset meanwhile.
        head, body = a.send([user(text(20, 8))])
        one = socket.create_connection(("127.0.0.1", a.port), 60)
        one.sendall(head + body[:-1])
        two = socket.create_connection(("127.0.0.1", a.port), 60)
        two.sendall(b"".join(a.send([user(text(300, 9))])))
        two.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                       struct.pack("ii", 1, 0))
        two.close()
        one.sendall(body[-1:])
        while one.recv(65536):
            pass
        one.close()
        both("after a hang-up", [user(text(300, 9))])
        if "client hung up during the prompt, 0 of" not in open(a.log).read():
            bad.append("hang-up")
            print("  FAIL a client that was gone had its prompt read")
    finally:
        for s in a, b:
            s.p.kill()
            s.p.wait()
    log = open(a.log).read()
    if os.environ.get("SERVE_PROMPT_LOG"):
        print(log if bad else "".join(
            "  %s\n" % x for x in log.split("\n") if "NPU" in x))
    return len(bad)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    extra = dict(x.split("=", 1) for x in sys.argv[2:])
    fails = 0
    for arch in "llama", "gemma3":
        with tempfile.TemporaryDirectory() as tmp:
            fails += run(os.path.abspath(sys.argv[1]), arch, extra, tmp)
    if fails:
        sys.exit("serve_prompt: %d FAILED" % fails)
    print("serve_prompt: batched and token loop replies are the same bytes")


if __name__ == "__main__":
    main()
