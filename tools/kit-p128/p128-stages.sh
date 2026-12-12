#!/bin/sh
# p128: where a 127-token Qwen3-0.6B prompt goes on the RK3588 (TaishanPi 4M), at today's defaults.
# No board log holds a stage table of a ONE-CHUNK (<=128 row) prompt: r449/r456 are 164 tokens in
# 80-row chunks on an older build. This kit takes that table, and the end-to-end arms beside it.
# Build on the desk: cd ~/Desktop/charsiu-wf/p128 && make build/charsiu_run build/charsiu_ppl
# Copy: scp -O build/charsiu_run build/charsiu_ppl tools/kit-p128/p128-stages.sh <4M>:~/kit-p128/ ; cp ~/kit-even/long.txt ~/kit-p128/
# Run on the 4M, no taskset, one job on the board at a time: sh ~/kit-p128/p128-stages.sh
# Every arm names every knob. CHARSIU_STAGES turns the pipeline off (its stages overlap), so the
# stages arm is a separate table, never a timing arm.
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them (an arm's own
# VAR=value still wins).
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
K=~/kit-p128; mkdir -p ~/p128 && cd ~/p128
M=~/r440/Qwen3-0.6B-Q4_0.gguf
P="$(head -c 540 $K/long.txt)"   # 127 tokens on Qwen3-0.6B (r476 pb540)
E="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_CORES=3 CHARSIU_NPU3588_SIZED=1 CHARSIU_PREFILL_PIPE_LAG=1"
A="def:CHARSIU_PREFILL_PIPE=1,CHARSIU_PREFILL_PIPE_ONE=96 nosplit:CHARSIU_PREFILL_PIPE=1,CHARSIU_PREFILL_PIPE_ONE=0 nopipe:CHARSIU_PREFILL_PIPE=0,CHARSIU_PREFILL_PIPE_ONE=0"
for r in 1 2 3 4; do for a in $A; do n=${a%%:*}; v=$(echo "${a#*:}" | tr ',' ' ')
 env $E $v $K/charsiu_run $M -n 32 -t 4 --spec 0 -p "$P" > o.txt 2> e-$n-$r.txt
 echo "$r $n text $(sed '/^\[load/,$d' o.txt | sha256sum | cut -c1-8) $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt)"
done; done
# the stage table of the unsplit, unpipelined chunk (2 reps; first is cold, read the second)
for r in 1 2; do
 env $E CHARSIU_PREFILL_PIPE=0 CHARSIU_PREFILL_PIPE_ONE=0 CHARSIU_STAGES=1 $K/charsiu_run $M -n 4 -t 4 --spec 0 -p "$P" > o.txt 2> st-$r.txt
 echo "stages $r $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt)"; sed -n '/batched stages/,/matmul rows/p' st-$r.txt
done
grep -h "rk3588 NPU:\|NPU rounds\|per core" st-2.txt
for a in $A; do n=${a%%:*}; v=$(echo "${a#*:}" | tr ',' ' ')
 echo "ppl $n $(env $E $v CHARSIU_PREFILL_CHUNK=128 $K/charsiu_ppl $M $K/long.txt -n 128 --batch 2>&1 | grep -oE 'fnv64 [0-9a-f]+|^ppl [0-9.]+' | tr '\n' ' ')"
done
echo P128DONE
