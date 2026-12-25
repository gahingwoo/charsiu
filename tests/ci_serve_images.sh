#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# A real picture through charsiu_serve on a CI runner's CPU: SmolVLM-256M and
# its tower, both API shapes, against charsiu_run --image on the same bytes.
set -eu
B=${1:-build}
make -s "$B/charsiu_serve" "$B/charsiu_run"
D=$(mktemp -d); trap 'kill $P 2>/dev/null || true; rm -rf "$D"' EXIT
P=
U=https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main
M=SmolVLM-256M-Instruct-Q8_0.gguf
for f in "$M" "mmproj-$M"; do curl -fsSL --retry 3 -o "$D/$f" "$U/$f"; done
IMG=third_party/vision/grace_hopper.jpg
Q="Describe this picture."
# the half precision KV cache is read by decode and not by a batch: off, so that
# charsiu_run's token loop and the server's chunks round alike
export CHARSIU_NPU=0 CHARSIU_KV16=0 CHARSIU_ATTN_PV_FMA=0
"$B/charsiu_run" "$D/$M" --image $IMG --chat --sys "" -q -n 60 --spec 0 \
	-p "<image>
$Q" > "$D/run.txt" 2> "$D/run.err"
"$B/charsiu_serve" "$D/$M" --host 127.0.0.1 --port 18080 2> "$D/serve.err" & P=$!
for _ in $(seq 120); do grep -q "ready on" "$D/serve.err" && break; sleep 1; done
rc=0
python3 -P - "$IMG" "$Q" "$D/run.txt" <<'PY' || rc=$?
import base64, json, sys, time, urllib.request
img = base64.b64encode(open(sys.argv[1], "rb").read()).decode()
q, run = sys.argv[2], open(sys.argv[3]).read().split("\n[load")[0].strip()


def ask(path, msgs):
    t = time.time()
    r = urllib.request.Request("http://127.0.0.1:18080" + path, json.dumps(
        {"messages": msgs, "max_tokens": 60}).encode(),
        {"Content-Type": "application/json"})
    j = json.load(urllib.request.urlopen(r, timeout=600))
    x = j["content"][0]["text"] if "content" in j else \
        j["choices"][0]["message"]["content"]
    print("%s  %.1f s\n  %s\n" % (path, time.time() - t, x))
    return x.strip()


t = {"type": "text", "text": q}
o = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}
a = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                 "data": img}}
print("charsiu_run\n  %s\n" % run)
one = ask("/v1/chat/completions", [{"role": "user", "content": [o, t]}])
two = ask("/v1/messages", [{"role": "user", "content": [a, t]}])
ask("/v1/chat/completions", [
    {"role": "user", "content": [o, t]}, {"role": "assistant", "content": one},
    {"role": "user", "content": "What is the person wearing?"}])
none = ask("/v1/chat/completions", [{"role": "user", "content": q}])
ok = one == two == run and none != one
print("SAME AS charsiu_run" if ok else "NOT THE SAME")
sys.exit(not ok)
PY
cat "$D/serve.err"
exit $rc
