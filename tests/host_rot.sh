#!/bin/sh
# CHARSIU_NPU_ROT, on the host CPU reference: the rotation must change the
# logits. It exists because the first version of the knob was null -- t->rot
# was set before npu_tensor_build's memset cleared it -- and its ppl read
# equal to the control to the last digit, which nothing flagged.
#
#   usage: tests/host_rot.sh MODEL.gguf [EVAL.txt [N]]
#
# Fails when the rotated arm's logits hash equals the unrotated arm's, i.e.
# when the rotation is off. Prints both ppl so a reader can see the size.
set -e
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
D=$(dirname "$0")
M=${1:?model} E=${2:-$D/corpus/long.txt} N=${3:-64}
B=$D/../build
[ -x "$B/charsiu_ppl" ] || B=$D
[ -x "$B/charsiu_ppl" ] || { echo "no charsiu_ppl beside $0 or in ../build"; exit 2; }
export CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 \
       CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_GROUP=1024
run() { "$B"/charsiu_ppl "$M" "$E" -n "$N" 2>&1 | tr '\r' '\n' |
        grep -E 'fnv64|^ppl' | sed 's/.*fnv64 \([0-9a-f]*\).*/fnv \1/;s/^ppl \([0-9.]*\).*/ppl \1/' | tr '\n' ' '; }
OFF=$(run)
ON=$(CHARSIU_NPU_ROT=1024 run)
echo "  rot off   $OFF"
echo "  rot 1024  $ON"
h() { echo "$1" | sed -n 's/.*fnv \([0-9a-f]*\).*/\1/p'; }
[ -n "$(h "$OFF")" ] || { echo "FAIL: no logits hash from the control"; exit 1; }
[ "$(h "$OFF")" != "$(h "$ON")" ] || { echo "FAIL: CHARSIU_NPU_ROT changed nothing (rotation is off)"; exit 1; }
echo "  host_rot: ok"
