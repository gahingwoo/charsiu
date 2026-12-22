#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Perplexity of the RK356x arms on a CI runner, through the simulator. TEXTS and
# ARMS choose; settings are picked on calib.txt only, the others are for the end.
set -u
U=https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
[ -s /tmp/m.gguf ] || curl -sSL --retry 3 -o /tmp/m.gguf "$U"
sha256sum /tmp/m.gguf | cut -c1-16
B=build/charsiu_ppl_r356sim; [ -x $B ] || make -s $B
export CHARSIU_SOC=rk356x
P="CHARSIU_NPU=1 CHARSIU_NPU356X_PIPE=1 CHARSIU_NPU356X_KVUP=1"
I="$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_CACHE=1"
for f in ${TEXTS:-calib long}; do
	while read -r name env; do
		s=$(date +%s)
		r=$(env $env $B /tmp/m.gguf tests/corpus/$f.txt --batch -n ${N:-512} 2>&1 | tr '\r' '\n' |
			grep -aE '^ppl|rows given|gathering|sim356x|calls with' | sed 's/charsiu: rk356x NPU p[a-z]*//' | tr '\n' ' ')
		echo "$f $name | $(( $(date +%s) - s )) s | $r"
	done <<A
cpu CHARSIU_NPU=0
fp16 $P
i8 $I
i8top1 $I CHARSIU_NPU356X_I8_TOP=1
i8top2 $I CHARSIU_NPU356X_I8_TOP=2
i8top4 $I CHARSIU_NPU356X_I8_TOP=4
i8top8 $I CHARSIU_NPU356X_I8_TOP=8
i8k512 $I CHARSIU_NPU356X_I8_KSLICE=512
i8k512top2 $I CHARSIU_NPU356X_I8_KSLICE=512 CHARSIU_NPU356X_I8_TOP=2
A
done
