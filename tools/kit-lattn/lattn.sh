#!/bin/sh
# lattn kit (TaishanPi 4M, RK3588, Qwen3-0.6B Q4_0 file, w8a8, 3 cores): a long prompt's attention
# on the NPU (CHARSIU_NPU3588_LATTN=1, OPT-IN, NOT EXACT) against the CPU arm (the default).
#
# Knobs of the arm (src/npu3588.c, "the long-prompt attention"):
#   CHARSIU_NPU3588_LATTN=0|1       off (default) | on
#   CHARSIU_NPU3588_LATTN_MIN=T     a chunk goes to the NPU when its context pos0 + m >= T (default 1024)
#   CHARSIU_NPU3588_LATTN_QK=1|2|3  q . k in fp16 (1, default, r450's) | q split | q and k split (3, ~fp32)
#   CHARSIU_NPU3588_LATTN_PIPE=0|1  the kv heads in two overlapped halves (1, default) | one round each
# Every arm below sets all four, and every fixed knob is in E.
#
# Build on the desk: cd ~/Desktop/charsiu-wf/npu-longattn && make build/charsiu_run build/charsiu_ppl
# Copy: scp -O build/charsiu_run build/charsiu_ppl tools/kit-lattn/* tools/kit-p128/longcat.txt <4M>:~/kit-lattn/
# Run on the 4M, no taskset, nothing else on the NPU: sh ~/kit-lattn/lattn.sh > r486.txt 2>&1
# Arms interleave rep by rep in one boot; rep 1 is cold, read reps 2-3.
#
# What to read:
#  1. every npu arm's "lattn" line: layer calls > 0 and 0 refused at the lengths it should take
#     (MIN 0: every chunk; MIN 1024: the chunks whose context reaches 1024).
#  2. text sha: an exact arm (cpu) prints one sha a length; an npu arm prints ITS OWN sha, the same
#     every rep (the NPU is deterministic). A sha that changes between reps is a bug.
#  3. prompt ms, npu against cpu at each length, against cpu's own spread.
#  4. ppl at 2047 and 3407 positions: npu against cpu. Desk (simulator, same file and corpus,
#     -n 2048 CHUNK=128): cpu 32.4912; any one fp16 rounding of the attention (q alone, k alone,
#     v alone, ...) moves it +1.4..2.2%, so that is the size to expect here, not 0.
#  5. chat_quality.sh, cpu and npu (MIN 0, so even these short prompts take the arm): 0 FAIL,
#     at most 2 MISS each.
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them (an arm's own
# VAR=value still wins).
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
K=${K:-$HOME/kit-lattn}; mkdir -p ${W:-$HOME/lattn} && cd ${W:-$HOME/lattn}
M=${M:-$HOME/r440/Qwen3-0.6B-Q4_0.gguf}
C=3584                          # context: the longest prompt plus room
E="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=0 CHARSIU_NPU3588_CORES=3 CHARSIU_NPU3588_SIZED=1 CHARSIU_PREFILL_PIPE=1 CHARSIU_PREFILL_PIPE_ONE=96 CHARSIU_PREFILL_PIPE_LAG=1 CHARSIU_PREFILL_PIPE_SPLIT=0 CHARSIU_PREFILL_WIDE=1 CHARSIU_ATTN_PV_FMA=0"
A="cpu:CHARSIU_NPU3588_LATTN=0,CHARSIU_NPU3588_LATTN_MIN=0,CHARSIU_NPU3588_LATTN_QK=1,CHARSIU_NPU3588_LATTN_PIPE=1
npu:CHARSIU_NPU3588_LATTN=1,CHARSIU_NPU3588_LATTN_MIN=0,CHARSIU_NPU3588_LATTN_QK=1,CHARSIU_NPU3588_LATTN_PIPE=1
npu1k:CHARSIU_NPU3588_LATTN=1,CHARSIU_NPU3588_LATTN_MIN=1024,CHARSIU_NPU3588_LATTN_QK=1,CHARSIU_NPU3588_LATTN_PIPE=1
q3:CHARSIU_NPU3588_LATTN=1,CHARSIU_NPU3588_LATTN_MIN=0,CHARSIU_NPU3588_LATTN_QK=3,CHARSIU_NPU3588_LATTN_PIPE=1
nopipe:CHARSIU_NPU3588_LATTN=1,CHARSIU_NPU3588_LATTN_MIN=0,CHARSIU_NPU3588_LATTN_QK=1,CHARSIU_NPU3588_LATTN_PIPE=0"
# byte cuts of longcat.txt (tests/corpus/{long,long2,ppl,README.md}) -> prompt tokens on Qwen3-0.6B
LB="2220:512 4525:1023 8400:2049 12513:3407"
arm() { echo "$A" | grep "^$1:" | cut -d: -f2 | tr ',' ' '; }
echo "fixed: $E -c $C"
echo "boot $(cat /proc/sys/kernel/random/boot_id | cut -c1-8) $(uname -r) governor $(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor) npu $(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null) mem $(free -m | awk '/Mem/ {print $2 " MB, " $7 " available"}')"
echo "temps $(cat /sys/class/thermal/thermal_zone*/temp | tr '\n' ' ')"
$K/charsiu_run --version 2>&1 | head -1
for b in $LB; do head -c ${b%%:*} $K/longcat.txt > long-${b%%:*}.txt; done

echo "== prompt ms, text sha (-n 16, --spec 0, -t 4), 3 reps interleaved; lattn: the arm's own summary"
for r in 1 2 3; do for b in $LB; do n=${b%%:*}
 for a in cpu npu npu1k q3 nopipe; do
  [ $a = nopipe ] && [ $n -lt 8400 ] && continue
  env $E $(arm $a) $K/charsiu_run $M -c $C -n 16 -t 4 --spec 0 -f long-$n.txt > o.txt 2> e-$a-$n-$r.txt
  echo "$r ${b#*:} $a text $(sed '/^\[load/,$d' o.txt | sha256sum | cut -c1-8) $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt) | lattn $(grep -m1 'long-prompt attention (' e-$a-$n-$r.txt | grep -oE '[0-9]+ layer calls|[0-9]+ refused|ms mirror.*' | tr '\n' ' ')"
 done
 echo "temps $(cat /sys/class/thermal/thermal_zone*/temp | tr '\n' ' ')"
done; done

echo "== stage table at 2049 tokens, cpu against npu (CHARSIU_STAGES=1 turns the prefill pipeline off)"
for a in cpu npu; do
 env $E $(arm $a) CHARSIU_STAGES=1 $K/charsiu_run $M -c $C -n 4 -t 4 --spec 0 -f long-8400.txt > o.txt 2> st-$a.txt
 echo "stages $a $(grep -o 'prompt [0-9]* tok in [0-9]* ms' o.txt) | $(grep -m1 'batched stages' st-$a.txt | sed 's/.*chunks, //') | $(grep -m1 '  attention ' st-$a.txt | tr -s ' ')"
done

echo "== ppl (charsiu_ppl longcat.txt --batch, CHARSIU_PREFILL_CHUNK=128): fnv64 and ppl"
for n in 2048 3407; do for a in cpu npu q3 npu1k; do
 env $E $(arm $a) CHARSIU_PREFILL_CHUNK=128 $K/charsiu_ppl $M $K/longcat.txt -c $C -n $n --batch > p.txt 2> pe-$a-$n.txt
 echo "ppl $n $a $(grep -oE 'fnv64 [0-9a-f]+' pe-$a-$n.txt) $(grep -oE '^ppl [0-9.]+' p.txt) | lattn $(grep -m1 'long-prompt attention (' pe-$a-$n.txt | grep -oE '[0-9]+ layer calls|[0-9]+ refused' | tr '\n' ' ')"
done; done

echo "== chat quality (tests/chat_quality.sh from wf/chat-quality be7e9c7), cpu and npu (MIN 0)"
for a in cpu npu; do
 CHARSIU_RUN=$K/charsiu_run sh $K/chat_quality.sh $M $E $(arm $a) > cq-$a.txt 2>&1
 echo "chat $a rc $? $(tail -1 cq-$a.txt)"
done
echo LATTNDONE
