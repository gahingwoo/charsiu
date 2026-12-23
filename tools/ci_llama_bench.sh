#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# llama.cpp's llama-bench for the boards, built on a GitHub arm64 runner. All
# static, so the board's glibc does not matter. None has i8mm or SVE.
#   build/llama-bench.dot       armv8.2-a+dotprod+fp16 (Cortex-A55, A76)
#   build/llama-bench.dot-kai   the same with KleidiAI
#   build/llama-bench.v8        armv8-a (Cortex-A53, A72)
# LLAMA_SHA pins the commit; build/llama-commit.txt records it.
set -euo pipefail
SHA=${LLAMA_SHA:-de66854b32405bd7a174e32a4b7f6782cc960ed9}
GOMP=$(gcc -print-file-name=libgomp.a)
OUT=$PWD/build; SRC=${LLAMA_SRC:-/tmp/llama.cpp}; mkdir -p "$OUT"
if [ ! -d "$SRC/.git" ]; then
	git init -q "$SRC"
	git -C "$SRC" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$SHA"
	git -C "$SRC" checkout -q FETCH_HEAD
fi
git -C "$SRC" log -1 --format='llama.cpp %H %cI %s' | tee "$OUT/llama-commit.txt"
gcc --version | head -1 | tee -a "$OUT/llama-commit.txt"
one() { # name arch extra...
	local n=$1 a=$2; shift 2
	cmake -S "$SRC" -B "/tmp/lb-$n" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
		-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH="$a" -DGGML_LLAMAFILE=ON \
		-DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF \
		-DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
		-DCMAKE_EXE_LINKER_FLAGS=-static \
		-DOpenMP_gomp_LIBRARY="$GOMP" "$@" > "/tmp/lb-$n.log" 2>&1 || { tail -30 "/tmp/lb-$n.log"; return 1; }
	if [ -n "${LIBS_ONLY:-}" ]; then
		cmake --build "/tmp/lb-$n" -j "$(nproc)" --target ggml-cpu ggml-base > "/tmp/lb-$n.log" 2>&1; return
	fi
	cmake --build "/tmp/lb-$n" -j "$(nproc)" --target llama-bench ${EXTRA_TARGETS:-} >> "/tmp/lb-$n.log" 2>&1 || { grep -iE "error|undefined" "/tmp/lb-$n.log" | head; tail -30 "/tmp/lb-$n.log"; return 1; }
	cp "/tmp/lb-$n/bin/llama-bench" "$OUT/llama-bench.$n"; strip "$OUT/llama-bench.$n"
	echo "$n: $a $* $(objdump -d "$OUT/llama-bench.$n" | grep -cE '\s[su]dot\s') dot, $(objdump -d "$OUT/llama-bench.$n" | grep -cE '\s(smmla|usmmla|whilelo|ptrue)\s') i8mm/SVE instructions" | tee -a "$OUT/llama-commit.txt"
}
one dot armv8.2-a+dotprod+fp16
one v8 armv8-a
[ -n "${LIBS_ONLY:-}" ] || one dot-kai armv8.2-a+dotprod+fp16 -DGGML_CPU_KLEIDIAI=ON
[ -n "${LIBS_ONLY:-}" ] || ls -la "$OUT"/llama-bench.*
