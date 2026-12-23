#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Perplexity of the RK356x arms on a CI runner, through the simulator (its
# totals on Qwen3-0.6B long.txt: fp16 34.3798 and int8 35.7951, against 34.3753
# and 35.7712 on a TaishanPi 1M). Two stages:
#   pick   four 512-token excerpts of On the Origin of Species, which no
#          evaluation uses: the summed nll of every candidate setting
#   eval   long.txt and long2.txt for the settings named in EVAL, all rows on
#          the NPU (--batch), and a 257-token prompt decoded on (--prefix)
set -u
HF=https://huggingface.co
Q3=$HF/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
L1=$HF/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf
S3=$HF/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q8_0.gguf
# the RK3576's int8 activations broke this one outright through its outliers
SM=$HF/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_0.gguf
G3=$HF/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_0.gguf
Q4=$HF/bartowski/Qwen_Qwen3-0.6B-GGUF/resolve/main/Qwen_Qwen3-0.6B-Q4_0.gguf
[ "${1:-}" != guard ] || { MODELS="$SM $G3 $Q3"; PICK="cpu fp16 i8g0 i8g1 i8g2 i8g3 i8g4"; EVAL="i8g2"; }
[ "${1:-}" != break ] || { MODELS="$SM $G3 $Q4"; PICK=""; EVAL="cpu fp16 i8 i8top4"; }
B=build/charsiu_ppl_r356sim; [ -x $B ] || make -s $B
export CHARSIU_SOC=rk356x
# MIN: --batch scores in chunks of 80, and the default leaves those to the CPU
P="CHARSIU_NPU=1 CHARSIU_NPU356X_MIN=8 CHARSIU_NPU356X_PIPE=1 CHARSIU_NPU356X_KVUP=1"
I="$P CHARSIU_NPU356X_INT8=1 CHARSIU_NPU356X_CACHE=1"
env_of() {
	case $1 in
	cpu)    echo CHARSIU_NPU=0;;
	fp16)   echo "$P CHARSIU_NPU356X_INT8=0";;
	i8)     echo "$I CHARSIU_NPU356X_I8_TOP=0";;
	i8g*)   echo "$I CHARSIU_NPU356X_I8_TOP=4 CHARSIU_NPU356X_I8_GUARD=${1#i8g}";;
	i8top*) echo "$I CHARSIU_NPU356X_I8_TOP=${1#i8top}";;
	esac
}
score() {  # arm, model, text, arguments: the ppl line's number, and nll
	# shellcheck disable=SC2046
	env $(env_of "$1") $B "$2" "$3" "${@:4}" 2>&1 | tr '\r' '\n' > /tmp/o.txt
	grep -a sim356x: /tmp/o.txt | head -2
	V=$(awk '/^ppl /{print $2}' /tmp/o.txt); G=$(grep -ao '[0-9]* rows given back' /tmp/o.txt)
}
curl -sSL --retry 3 -o /tmp/pg.txt https://www.gutenberg.org/cache/epub/2009/pg2009.txt
for i in 1 2 3 4; do tail -c +$((i * 200000)) /tmp/pg.txt | head -c 4000 | tail -n +2 > /tmp/pick$i.txt; done
for m in ${MODELS:-$Q3 $L1 $S3}; do
	f=/tmp/$(basename $m); curl -sSL --retry 3 -o "$f" "$m"
	echo "== $(basename $m) $(sha256sum "$f" | cut -c1-16)"
	for a in ${PICK-cpu fp16 i8top2 i8top4}; do
		L=""; R=""; for i in 1 2 3 4; do score $a "$f" /tmp/pick$i.txt --batch -n 512; L="$L $V"; R="$R ${G%% *}"; done
		echo "pick $a $(echo "$L" | awk '{for(i=1;i<=NF;i++)s+=log($i); printf "geomean ppl %.4f of%s", exp(s/NF), $0}') rows back:$R"
	done
	for t in long long2; do for a in ${EVAL:-i8top4}; do
		score $a "$f" tests/corpus/$t.txt --batch -n 512; b="$V ($G)"
		score $a "$f" tests/corpus/$t.txt --prefix 257 -n 512
		echo "eval $t $a: all rows $b, prompt then CPU decode $V"
	done; done
	rm -f "$f"
done
