#!/bin/bash
# throwaway: which code made the 12-13 tables
set -u
mkdir -p w build/out; R=https://huggingface.co
curl -sfL $R/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_0.gguf -o w/gemma.gguf; md5sum w/gemma.gguf
U=https://github.com/gahingwoo/charsiu; for c in a440878 cbe16e6 953c48a 3f1f424 6c99613 429a096; do
 git init -q s-$c 2>/dev/null; (cd s-$c && F=$(git ls-remote $U | head -0); git fetch -q --depth 1 $U $(curl -s -A ci https://api.github.com/repos/gahingwoo/charsiu/commits/$c | python3 -c 'import json,sys;print(json.load(sys.stdin)["sha"])') && git checkout -q FETCH_HEAD && make -j4 build/charsiu_calibrate >/dev/null 2>&1; ls build/charsiu_calibrate) ; done
sed 's/setenv("CHARSIU_KV16", "0", 1);/&\n\tsetenv("CHARSIU_NPU_ASPLIT", "0", 1);/' tools/charsiu_calibrate.c > /tmp/c.c; mkdir -p s-headnosplit; cp -r Makefile src include tools third_party tests s-headnosplit/ 2>/dev/null; cp /tmp/c.c s-headnosplit/tools/charsiu_calibrate.c; diff tools/charsiu_calibrate.c s-headnosplit/tools/charsiu_calibrate.c; (cd s-headnosplit; make -j4 build/charsiu_calibrate >/dev/null 2>&1)
echo "target old 9d603993d6d8194bc92f625cba3a06a8 ; target new 8794c67de45b4e73572ffe511757793d"
for c in headnosplit a440878 cbe16e6 953c48a 3f1f424 6c99613 429a096; do s-$c/build/charsiu_calibrate w/gemma.gguf -o build/out/$c.aclip > l 2>&1; echo "$c rc=$? $(md5sum < build/out/$c.aclip)"; done
