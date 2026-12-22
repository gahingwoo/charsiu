#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# charsiu's CPU path against llama.cpp on a GitHub arm64 runner: the kernels
# alone on one thread, then whole decodes, interleaved, the same files and the
# same threads. i8mm and SVE are off on both sides (llama.cpp is built without
# them, charsiu has no code for them).
#
# THE RUNNER IS A NEOVERSE SERVER CORE. These numbers compare the kernels with
# each other; they are not board speeds and say nothing about a board's memory.
#
#   RUNSH=tools/cpu_ci_bench.sh ../cib build/charsiu_run.aarch64 ...
#   REPS (default 5), KERN_ONLY=1 stops after the kernels.
set -euo pipefail
cd "$(dirname "$0")/.."
O=$PWD/build; REPS=${REPS:-5}; T=$(nproc)
echo "## runner"; lscpu | grep -E "Model name|^CPU\(s\)|L[123]|Vendor" || true
LIBS_ONLY=${KERN_ONLY:-} EXTRA_TARGETS=llama-quantize bash tools/ci_llama_bench.sh
make -s build/cpukern_exact.aarch64 build/charsiu_run.aarch64 build/charsiu_ppl.aarch64 build/charsiu_membw.aarch64
"$O/cpukern_exact.aarch64"; CHARSIU_CPU_SDOT=0 "$O/cpukern_exact.aarch64"
CHARSIU_CPU_INORDER=1 "$O/cpukern_exact.aarch64"

echo "## kernels, one thread (Neoverse runner, not a board)"
INC="-Iinclude -O2 -std=c11 -DCHARSIU_BUILD=\"ci\""
SRCS="tools/cpukern_bench.c $(make -s -p -n build/cpukern_bench.aarch64 2>/dev/null | sed -n 's/^LLM := //p' | head -1)"
for v in dot v8; do
	L=$(find "/tmp/lb-$v" -name 'libggml-cpu.a' -o -name 'libggml-base.a' -o -name libggml.a | tr '\n' ' ')
	# shellcheck disable=SC2086
	gcc $INC -DBENCH_GGML -c tools/cpukern_bench.c -o "/tmp/kb-$v.o"
	# shellcheck disable=SC2086
	gcc $INC -static -Wl,--allow-multiple-definition -o "$O/cpukern_bench_ggml.$v" "/tmp/kb-$v.o" ${SRCS#tools/cpukern_bench.c} \
		-Wl,--start-group $L -Wl,--end-group -lstdc++ -lgomp -lm -lpthread -ldl
done
for t in q4_0 q8_0 q6_K; do for mb in 0.1 400; do
	taskset -c 1 "$O/cpukern_bench_ggml.dot" 1024 $mb 9 $t
	[ $mb = 400 ] || CHARSIU_CPU_INORDER=1 taskset -c 1 "$O/cpukern_bench_ggml.dot" 1024 $mb 9 $t
	CHARSIU_CPU_SDOT=0 taskset -c 1 "$O/cpukern_bench_ggml.v8" 1024 $mb 9 $t
done; done

echo "## llvm-mca on the inner loops (cycles for 100 iterations; a q6_K iteration is 48 bytes, q4_0 64, q8_0 128, an a55_q6_K one twice that)"
if sudo apt-get install -y -qq llvm >/dev/null 2>&1; then
	# shellcheck disable=SC2086
	gcc $INC -DCPUKERN_MCA -S -o - src/cpukern.c | sed -E 's/(movi\s+v[0-9]+\.16b, )0xf{14}([0-9a-f]{2})/\10x\2/; s/(movi\s+v[0-9]+\.16b, )-16/\1240/' > /tmp/k.s
	cp /tmp/k.s "$O/cpukern_mca.s"
	# each region on its own, the first of the two copies (no prefetch last)
	for n in dot_q4_0 dot_q8_0 a55_q8_0 dot_q6_K a55_q6_K mull_q4_0 mull_q8_0 mull_q6_K; do
		awk -v n=$n '/LLVM-MCA-BEGIN/ && $3 == n {on = 1; t = ""; next} /LLVM-MCA-END/ {if (on) {k = split(t, a, "\n"); if (!best || k < best) {best = k; keep = t}} on = 0} on && !/^#|^\/\// {t = t $0 "\n"} END {printf "%s", keep}' /tmp/k.s > /tmp/r.s
		for c in cortex-a55 cortex-a76 cortex-a72 cortex-a53; do
			case $n$c in dot*a72|dot*a53|a55*a72|a55*a53|mull*a55|mull*a76) continue ;; esac
			echo "$n $c: $(llvm-mca -mtriple=aarch64-linux-gnu -mcpu=$c -mattr=+dotprod -iterations=100 /tmp/r.s 2>&1 | grep -E "^Total Cycles|^Instructions|^Block RThr|error" | tr -s ' ' | tr '\n' ' ')"
		done
	done
fi
[ -z "${KERN_ONLY:-}" ] || exit 0

echo "## models"
M=/tmp/m; mkdir -p $M
curl -sfL -o $M/q8.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
Q=$(find /tmp/lb-dot/bin -name llama-quantize)
"$Q" --allow-requantize --pure $M/q8.gguf $M/q4.gguf Q4_0 > /tmp/q.log 2>&1 || tail /tmp/q.log
"$Q" --allow-requantize $M/q8.gguf $M/q4std.gguf Q4_0 > /tmp/q.log 2>&1 || tail /tmp/q.log
ls -l $M; CHARSIU_THREADS=$T CHARSIU_SECONDS=3 "$O/charsiu_membw.aarch64" 2>&1 | tail -1 || true

run() { # label env... -- model
	local l=$1; shift
	env "$@" >/tmp/txt 2>/tmp/err || echo "$l: rc $?"
	echo "$l $(cat /tmp/err /tmp/txt | grep -E 'prompt [0-9]+ tok in' | sed 's/.*| gen/gen/') text $(sed '/tok\/s/d' /tmp/txt | sha256sum | cut -c1-12)"
}
C="$O/charsiu_run.aarch64"
for n in $T 1; do for m in q4 q4std q8; do
	echo "## $m, $n threads: 128 tokens decoded, $REPS interleaved runs (Neoverse runner, not a board)"
	for ((r = 0; r < REPS; r++)); do
		A="-t $n --spec 0 --ignore-eos -n 128 -p Hello"
		# shellcheck disable=SC2086
		{
		run "charsiu new" CHARSIU_NPU=0 "$C" $M/$m.gguf $A
		run "charsiu old" CHARSIU_NPU=0 CHARSIU_CPU_REPACK=0 "$C" $M/$m.gguf $A
		run "charsiu new nodot" CHARSIU_NPU=0 CHARSIU_CPU_SDOT=0 "$C" $M/$m.gguf $A
		run "charsiu old nodot" CHARSIU_NPU=0 CHARSIU_CPU_SDOT=0 CHARSIU_CPU_REPACK=0 "$C" $M/$m.gguf $A
		}
		for v in dot dot-kai v8; do
			echo "llama $v $("$O/llama-bench.$v" -m $M/$m.gguf -t "$n" -p 0 -n 128 -r 1 2>/dev/null | grep tg128)"
		done
	done
	[ "$n" != 1 ] || REPS=3
done; done
PR=$(head -c 540 tests/corpus/long.txt)
for m in q4 q8; do
	echo "## $m, $T threads: a prompt of 127 tokens, 5 interleaved runs (Neoverse runner, not a board)"
	for r in 1 2 3 4 5; do
		for e in "new X=1" "batch0 CHARSIU_CPU_BATCH=0" "old CHARSIU_CPU_REPACK=0" "new-nodot CHARSIU_CPU_SDOT=0"; do
			env CHARSIU_NPU=0 "${e#* }" "$C" $M/$m.gguf -t "$T" --spec 0 --ignore-eos -n 24 -p "$PR" > /tmp/txt 2>/tmp/err || true
			echo "charsiu ${e%% *} $(cat /tmp/err /tmp/txt | grep -oE 'prompt [0-9]+ tok in.*' | tail -1) text $(sed '/tok\/s/d' /tmp/txt | sha256sum | cut -c1-12)"
		done
		for v in dot dot-kai v8; do
			echo "llama $v $("$O/llama-bench.$v" -m $M/$m.gguf -t "$T" -p 127 -n 0 -r 1 2>/dev/null | grep pp127)"
		done
	done
done
echo "## where a charsiu token goes"
CHARSIU_STAGES=1 CHARSIU_POOL_STATS=1 CHARSIU_NPU=0 "$C" $M/q4.gguf -t "$T" --spec 0 --ignore-eos -n 128 -p Hello 2>&1 >/dev/null | tail -60
