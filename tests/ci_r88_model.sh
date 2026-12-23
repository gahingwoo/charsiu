#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# A real model through the simulated RK3588 backend at a CPU share: Qwen3-0.6B
# Q8_0, W4A8 with its published step table, against the logits hash the board
# and the CPU reference gave (r486, r491). For a GitHub runner: it downloads
# 640 MB, and it is not in `make test`.
#   make build/charsiu_ppl_r88sim && bash tests/ci_r88_model.sh
set -eu
cd "$(dirname "$0")/.."
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
M=$D/Qwen3-0.6B-Q8_0.gguf
MD5=$(sed -n 's/.*{ "\([0-9a-f]\{32\}\)", "Qwen3-0.6B Q8_0".*/\1/p' src/llama.c)
for u in https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf \
	 https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf; do
	curl -fsSL --retry 3 -o "$M" "$u" || continue
	[ "$(md5sum < "$M" | cut -c1-32)" = "$MD5" ] && break
	echo "$u is not the validated file"; rm -f "$M"
done
[ -f "$M" ] || exit 1
curl -fsSL --retry 3 -o "$M.aclip" \
	https://github.com/gahingwoo/charsiu/releases/download/aclip-1/Qwen3-0.6B-Q8_0.gguf.aclip
W="CHARSIU_NO_WCACHE=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_KMAX=1024
 CHARSIU_NPU_W4_ACLIP=$M.aclip CHARSIU_NPU_INT8_LAYERS=0-6:ffn_down,14-27:attn
 CHARSIU_NPU_ASPLIT=0 CHARSIU_KV16=0 CHARSIU_ATTN_PV_FMA=0"
# the last three are r491's arithmetic; the fp16 cache and the fused values,
# both defaults since, round differently on their own
N="CHARSIU_SOC=rk3588 CHARSIU_ACCEL_DEV=/dev/null CHARSIU_NPU3588_W4=1"
ppl() { # LABEL N ENV...
	local l=$1 n=$2; shift 2
	env $W "$@" ./build/charsiu_ppl_r88sim "$M" tests/corpus/long.txt -n "$n" > "$D/o" 2>&1 || { tail -5 "$D/o"; exit 1; }
	H=$(grep -o 'fnv64 [0-9a-f]*' "$D/o" | tail -1 | cut -d' ' -f2)
	echo "$l -n $n: $H $(grep -o '^ppl [0-9.]*' "$D/o") | $(grep -ho 'charsiu: mode .*' "$D/o") | $(grep -ho '[0-9]* calls, [0-9]* rows, .*' "$D/o" | tail -1)"
}
ppl "CPU reference" 300 CHARSIU_NPU=0
[ "$H" = 9e8fca7176bf8426 ] || { echo "not the board's 9e8fca7176bf8426: this is not r491's arithmetic"; exit 1; }
ppl "both, all of decode on the CPU" 300 $N CHARSIU_MODE=both CHARSIU_NPU3588_CPU_FRAC=1 CHARSIU_NPU3588_CPU_FRAC_HEAD=1
[ "$H" = 9e8fca7176bf8426 ] || { echo "not the board's 9e8fca7176bf8426"; exit 1; }
ppl "CPU reference" 12 CHARSIU_NPU=0; want=$H
for f in 0.15 0.6 1; do
	ppl "both, share $f, the NPU simulated" 12 $N CHARSIU_MODE=both CHARSIU_NPU3588_CPU_FRAC=$f
	[ "$H" = "$want" ] || { echo "not the reference's $want"; exit 1; }
done
ppl "npu" 12 $N CHARSIU_MODE=npu
[ "$H" = "$want" ] || { echo "not the reference's $want"; exit 1; }
echo "model: every arm has the reference's logits"

# THE TWO WAYS TO DECODE ON THE CPU, the same binary and token loop: the W4A8
# codes by w4_dot_eo (what --mode both reaches at a share of 1), and a Q4_0 file
# by cpukern (--mode cpu). A Neoverse host, not a board.
Q=$D/q4.gguf
curl -fsSL --retry 3 -o "$Q" https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf || exit 0
T="taskset -c 0-3"
for r in 1 2 3; do
	for a in codes gguf; do
		if [ $a = codes ]; then set -- $W $N CHARSIU_MODE=both CHARSIU_NPU3588_CPU_FRAC=1 CHARSIU_NPU3588_CPU_FRAC_HEAD=1; F=$M
		else set -- CHARSIU_NPU=0 CHARSIU_CPU_REPACK=2 CHARSIU_KV16=0; F=$Q; fi
		for n in 40 296; do
			s=$(date +%s%N); env "$@" CHARSIU_THREADS=4 $T ./build/charsiu_ppl_r88sim "$F" tests/corpus/long.txt -n $n > /dev/null 2>&1
			t[$n]=$(($(date +%s%N) - s))
		done
		echo "rep $r $a: $(((t[296] - t[40]) / 256000)) us a token between 40 and 296, load and repack taken out"
	done
done
