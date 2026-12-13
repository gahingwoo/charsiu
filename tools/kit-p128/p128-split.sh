#!/bin/sh
# p128 split + attention kit (r483 on the TaishanPi 4M): the 127-token Qwen3-0.6B prompt under
#  - CHARSIU_PREFILL_PIPE_SPLIT=p (exact): the pipeline's cut at p% of the chunk instead of 64/63
#    rows (p 60 -> 76 rows, 66 -> 84, 72 -> 92; tools/kit-p128/split_model.py, desk model);
#  - CHARSIU_PREFILL_WIDE=0 (exact, an existing knob): the pool stays on the A76s during the
#    prompt instead of the whole machine, to see whether attention loses time on the A55s;
#  - CHARSIU_ATTN_PV_FMA=1 (OPT-IN, NOT EXACT): the values half of the prompt's attention fused.
#    Its fnv64 WILL differ; its ppl, its text and the chat answers below are the check.
# Build on the desk: cd ~/Desktop/charsiu-wf/p128 && make build/charsiu_run build/charsiu_ppl
# Copy: scp -O build/charsiu_run build/charsiu_ppl tools/kit-p128/p128-split.sh tools/kit-p128/longcat.txt <4M>:~/kit-p128/
#   (long.txt is already in ~/kit-p128 from r482)
# Long arms (coordinator, after r483b): 512/1023/2049-token prompts, def / narrow / fma, 3 reps.
# Run on the 4M, no taskset, nothing else on the NPU: sh ~/kit-p128/p128-split.sh > r483.txt 2>&1
# Same model file, prompt and fixed knobs as r482 (p128-stages.sh); every arm names every knob it
# varies, and the arms interleave rep by rep in one boot. Rep 1 is cold: read reps 2-4.
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them (an arm's own
# VAR=value still wins).
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
K=~/kit-p128; mkdir -p ~/p128s && cd ~/p128s
M=~/r440/Qwen3-0.6B-Q4_0.gguf
P="$(head -c 540 $K/long.txt)"   # 127 tokens on Qwen3-0.6B (r476 pb540, r482)
LB="2220 4525 8400"            # 512, 1023, 2049 tokens of longcat.txt on Qwen3-0.6B (desk tokenizer)
E="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_CORES=3 CHARSIU_NPU3588_SIZED=1 CHARSIU_PREFILL_PIPE=1 CHARSIU_PREFILL_PIPE_ONE=96 CHARSIU_PREFILL_PIPE_LAG=1"
A="def:CHARSIU_PREFILL_PIPE_SPLIT=0,CHARSIU_PREFILL_WIDE=1,CHARSIU_ATTN_PV_FMA=0
s60:CHARSIU_PREFILL_PIPE_SPLIT=60,CHARSIU_PREFILL_WIDE=1,CHARSIU_ATTN_PV_FMA=0
s66:CHARSIU_PREFILL_PIPE_SPLIT=66,CHARSIU_PREFILL_WIDE=1,CHARSIU_ATTN_PV_FMA=0
s72:CHARSIU_PREFILL_PIPE_SPLIT=72,CHARSIU_PREFILL_WIDE=1,CHARSIU_ATTN_PV_FMA=0
narrow:CHARSIU_PREFILL_PIPE_SPLIT=0,CHARSIU_PREFILL_WIDE=0,CHARSIU_ATTN_PV_FMA=0
fma:CHARSIU_PREFILL_PIPE_SPLIT=0,CHARSIU_PREFILL_WIDE=1,CHARSIU_ATTN_PV_FMA=1
fma66:CHARSIU_PREFILL_PIPE_SPLIT=66,CHARSIU_PREFILL_WIDE=1,CHARSIU_ATTN_PV_FMA=1"
echo "fixed: $E"
echo "== end to end, prompt ms and text sha (-n 32, --spec 0, -t 4)"
for r in 1 2 3 4; do for a in $A; do n=${a%%:*}; v=$(echo "${a#*:}" | tr ',' ' ')
 env $E $v $K/charsiu_run $M -n 32 -t 4 --spec 0 -p "$P" > o.txt 2> e-$n-$r.txt
 echo "$r $n text $(sed '/^\[load/,$d' o.txt | sha256sum | cut -c1-8) $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt)"
done; done
echo "== attention in the unsplit chunk, exact against fused (CHARSIU_STAGES; 2 reps each, read rep 2)"
for r in 1 2; do for f in 0 1; do
 env $E CHARSIU_PREFILL_PIPE=0 CHARSIU_PREFILL_PIPE_ONE=0 CHARSIU_PREFILL_WIDE=1 CHARSIU_ATTN_PV_FMA=$f CHARSIU_STAGES=1 \
  $K/charsiu_run $M -n 4 -t 4 --spec 0 -p "$P" > o.txt 2> st-$f-$r.txt
 echo "stages fma=$f rep $r $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt) | $(grep -m1 'batched stages' st-$f-$r.txt | sed 's/.*chunks, //') | $(grep -m1 '  attention ' st-$f-$r.txt | tr -s ' ')"
done; done
echo "== ppl fnv64 (exact arms must print 7686f861a88c25c8, r482)"
for a in $A; do n=${a%%:*}; v=$(echo "${a#*:}" | tr ',' ' ')
 echo "ppl $n $(env $E $v CHARSIU_PREFILL_CHUNK=128 $K/charsiu_ppl $M $K/long.txt -n 128 --batch 2>&1 | grep -oE 'fnv64 [0-9a-f]+|^ppl [0-9.]+' | tr '\n' ' ')"
done
echo "== chat check, greedy, default against CHARSIU_ATTN_PV_FMA=1 (the text of any pair that differs is printed)"
i=0
for q in "What is the capital of France, and what is it famous for?" \
         "Write a short Python function that reverses a string." \
         "Explain in three sentences why the sky is blue."; do
 i=$((i + 1))
 for f in 0 1; do
  env $E CHARSIU_PREFILL_PIPE_SPLIT=0 CHARSIU_PREFILL_WIDE=1 CHARSIU_ATTN_PV_FMA=$f \
   $K/charsiu_run $M --chat --temp 0 -n 96 -t 4 --spec 0 -p "$q" > chat-$i-$f.txt 2> /dev/null
 done
 a=$(sed '/^\[load/,$d' chat-$i-0.txt | sha256sum | cut -c1-8); b=$(sed '/^\[load/,$d' chat-$i-1.txt | sha256sum | cut -c1-8)
 echo "chat $i def $a fma $b $( [ "$a" = "$b" ] && echo same || echo DIFFER)"
 [ "$a" = "$b" ] || { echo "--- def"; sed '/^\[load/,$d' chat-$i-0.txt; echo "--- fma"; sed '/^\[load/,$d' chat-$i-1.txt; }
done
echo "== long prompts (r483b: 445 tok 922 ms, 878 tok 2529 ms, 1754 tok 7969 ms; attention grows as n^2)"
# longcat.txt is tests/corpus/{long,long2,ppl,README.md} concatenated (desk-built, in the kit).
# Byte cuts give about 512 / 1024 / 2048 tokens on Qwen3-0.6B; the line prints the real count.
# -n 8: the prompt is what is timed. Exact arms (def, narrow) must print one text sha per length.
for b in $LB; do head -c $b $K/longcat.txt > long-$b.txt; done
for r in 1 2 3; do for b in $LB; do for a in def narrow fma; do
 case $a in
 def)    v="CHARSIU_PREFILL_WIDE=1 CHARSIU_ATTN_PV_FMA=0" ;;
 narrow) v="CHARSIU_PREFILL_WIDE=0 CHARSIU_ATTN_PV_FMA=0" ;;
 fma)    v="CHARSIU_PREFILL_WIDE=1 CHARSIU_ATTN_PV_FMA=1" ;;
 esac
 env $E CHARSIU_PREFILL_PIPE_SPLIT=0 $v $K/charsiu_run $M -c 2304 -n 8 -t 4 --spec 0 -f long-$b.txt > o.txt 2> el-$a-$b-$r.txt
 echo "long $r $b $a text $(sed '/^\[load/,$d' o.txt | sha256sum | cut -c1-8) $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt)"
done; done; done
echo "== stage table at the longest prompt, exact against fused (1 rep each after the timing arms)"
b=${LB##* }
for f in 0 1; do
 env $E CHARSIU_PREFILL_PIPE_SPLIT=0 CHARSIU_PREFILL_WIDE=1 CHARSIU_ATTN_PV_FMA=$f CHARSIU_STAGES=1 \
  $K/charsiu_run $M -c 2304 -n 4 -t 4 --spec 0 -f long-$b.txt > o.txt 2> stl-$f.txt
 echo "stages $b fma=$f $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt) | $(grep -m1 'batched stages' stl-$f.txt | sed 's/.*chunks, //') | $(grep -m1 '  attention ' stl-$f.txt | tr -s ' ')"
done
echo P128SPLITDONE
