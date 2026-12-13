#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# Build the wf/r76-squeeze board kit for the RK3576 (tools/rk3576_squeeze_kit.sh).
#
#   sh tools/rk3576_squeeze_build.sh [OUT]    (default ~/Desktop/charsiu-wf/r76-squeeze-kit)
#
# Static aarch64 charsiu_run, charsiu_ppl and npu_fp16_test from THIS tree, the kit script,
# tests/chat_quality.{sh,py,txt}, the three corpora the desk numbers name
# (tests/corpus/long.txt, long2.txt and heldout3.txt), and the two release
# aclip-1 step tables the arms use. Prints every md5 so the board's header can
# be checked against it.
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$HOME/Desktop/charsiu-wf/r76-squeeze-kit}
TABLES=${TABLES:-$HOME/Desktop/charsiu-wf/r76-ship-data/release-aclip-1}
HELDOUT=${HELDOUT:-$HOME/Desktop/charsiu-models-src/r76-gptq-text/heldout3.txt}

cd "$HERE"
make build/charsiu_run.aarch64 build/charsiu_ppl.aarch64 build/npu_fp16_test.aarch64 >/dev/null
mkdir -p "$OUT"
cp build/charsiu_run.aarch64 "$OUT/charsiu_run"
cp build/charsiu_ppl.aarch64 "$OUT/charsiu_ppl"
cp build/npu_fp16_test.aarch64 "$OUT/npu_fp16_test"
cp tools/rk3576_squeeze_kit.sh tests/chat_quality.sh tests/chat_quality.py \
   tests/chat_quality.txt tests/corpus/long.txt tests/corpus/long2.txt "$OUT/"
cp "$HELDOUT" "$OUT/heldout3.txt"
cp "$TABLES/Qwen3-1.7B-Q4_0.gguf.aclip" "$TABLES/Qwen3-0.6B-Q8_0.gguf.aclip" "$OUT/"
chmod +x "$OUT/rk3576_squeeze_kit.sh" "$OUT/charsiu_run" "$OUT/charsiu_ppl" "$OUT/npu_fp16_test"
echo "kit in $OUT, built from $(git describe --always --dirty)"
(cd "$OUT" && md5sum charsiu_run charsiu_ppl *.aclip long.txt long2.txt heldout3.txt | cut -c1-8,33-)
