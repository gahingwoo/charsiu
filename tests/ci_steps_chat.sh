#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Does a file need its step table to talk? On a CI runner, the CPU reference in
# the RK3576's int4 configuration: the gguf's own weights, plain int4 steps, the
# file's own table, and that table with eight-bit k and v (what a board runs).
set -u
mkdir -p build/aclip build/steps work
A="CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_A16=1 CHARSIU_NPU_ASPLIT=0 CHARSIU_NO_WCACHE=1"
KV=$(sed -n 's/^#define R76_INT8_KV[^"]*"\([^"]*\)".*/\1/p' src/*.c src/*.h | head -1); echo "k and v: $KV"
say() { # NAME FILE VAR=VALUE...
	local n=$1 f=$2 i=0 p; shift 2
	while IFS= read -r p; do
		i=$((i+1)); echo "--- $n / $p"
		env "$@" timeout 1200 build/charsiu_run "$f" --chat -q --temp 0 -n 160 -p "$p" 2> "build/steps/$n.$i.err" | tee "build/steps/$n.$i.txt"; echo
	done <<'Q'
写一个反转字符串的 Python 函数。
什么是 NPU？
What is the capital of France, and what is 17 + 25?
Q
}
while read -r repo file; do
	curl -sfL --retry 3 -A "charsiu-ci/1.0" "https://huggingface.co/$repo/resolve/main/$file" -o "work/$file" || { echo "FAIL download $file"; continue; }
	sha256sum "work/$file"; md5sum "work/$file"; T=$PWD/build/aclip/$file.aclip; t0=$(date +%s)
	build/charsiu_calibrate "work/$file" -o "$T" > work/log 2>&1 || { echo "calibration failed"; tail -5 work/log; exit 1; }
	echo "calibrated in $(($(date +%s)-t0)) s, table $(md5sum < "$T" | cut -c1-32)"
	say "$file.cpu" "work/$file" CHARSIU_NPU=0
	say "$file.plain" "work/$file" $A CHARSIU_NPU_W4_ACLIP=0
	say "$file.table" "work/$file" $A CHARSIU_NPU_W4_ACLIP="$T"
	[ -z "$KV" ] || say "$file.tablekv" "work/$file" $A CHARSIU_NPU_W4_ACLIP="$T" CHARSIU_NPU_INT8_LAYERS="$KV"
	rm -f "work/$file"
done <<'L'
Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_0.gguf
bartowski/Qwen2.5-1.5B-Instruct-GGUF Qwen2.5-1.5B-Instruct-Q4_0.gguf
L
