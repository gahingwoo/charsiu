# RK3588 W4A8 accuracy: handover notes

2026-12-12, branch wf/w4a8-acc (off wf/orli-ideas c4db461). Desk only.
This was a 20-minute session cut short by a quota deadline. Only lever 1
(the rotation) was worked on.

## The rotation bug: found and fixed

The CHARSIU_NPU_ROT patch (`orli-ideas-rot-unverified.patch`) set
`t->rot = rot_block(k, grp)` next to the group-width logic in
`npu_tensor_build`. About 300 lines later, `memset(t, 0, sizeof(*t))` clears
the whole tensor before it allocates `q`, `scale` and `wsum`. So `t->rot`
was always 0 by the time `quant_rows` and `npu_matvec` read it. Neither the
weights nor the activations were rotated, and that is why the arm matched
the control to the last digit.

Fix: the patch is applied with the assignment moved to just after
`t->packed = (bits == 4);`, which is after the memset (src/npuquant.c).
Everything else in the patch is unchanged:
- weights are rotated in quant_rows after the AWQ divide;
- the activation is rotated in npu_matvec before int8 quantisation;
- the cache is off under ROT;
- the knob refuses CHARSIU_NPU=1 and A16.

Proof that it is active: `tests/host_rot.sh MODEL [EVAL [N]]` fails when the
logits fnv64 with CHARSIU_NPU_ROT=1024 equals the hash without it. It is not
in `make test` yet, because it needs a model file.

## Numbers so far (short runs, NOT comparable to the 512-token table)

Qwen3-0.6B-Q8_0 (ggml-org), long.txt, -n 128, CPU reference
(CHARSIU_NPU=0 QUANT=1 W4V=1 KMAX=1024 W4_GROUP=1024):

| arm | ppl (128 tok) | logits fnv64 |
|---|---|---|
| no rotation | 58.1099 | 6f8f83d042e3a583 |
| ROT=64 | 76.9185 | fb4ff81a807b417d |
| ROT=1024 | 57.1008 | 028cf9393dd55dc3 |

All three hashes differ, so the rotation now takes effect. At this length
it does NOT help much: ROT=1024 is -1.7% (within what one 128-token passage
can resolve), and ROT=64 is +32% worse. A plain Hadamard on top of
round-to-nearest with group-1024 scales is not the lever on its own. The
512-token, three-corpus runs decide it. If it stays flat, move to lever 2
(ACLIP/GPTQ) and lever 3 (INT8_LAYERS) and treat rotation as an add-on to
those. One more thing to check: the -8 end of the int4 grid (d = vmax/-8).
A rotated row is near-Gaussian, so CHARSIU_NPU_W4_SYM=1 (amax/7) may suit it
better.

## Still open

- **Is the rotation safe on the prefill/batched path?** The CPU reference's
  ppl goes through npu_matvec, which the patch rotates. Any other int4
  consumer that reads `t->q` with an unrotated activation would now be wrong.
  Grep `t->q` / `npu_q_get` users, and check that only the A16 loop exists
  (refused under ROT).
- **Exactness check of the rotation itself.** For an int8 tensor with ROT
  forced, the result should be close to the unrotated one (rotation is
  orthonormal). Not written.
- **The NPU path.** A rotation in blocks equal to the K slice keeps the
  slices independent. At run time, the activation-side Hadamard has to be
  folded into the previous op (RMSNorm weight then H for q/k/v and
  gate/up; for down_proj and o_proj an online Hadamard on the CPU before q1
  packing), or the weights pre-rotated with H folded into the norm.

## Next steps, in order (commands)

Common env:
`E="CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024"`
Model: M=~/Desktop/charsiu-models-src/ggml-org_Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf

1. 512-token table, group 1024/256/128, ROT in {off, 64, 128, 1024}, on long,
   long2 (tests/corpus) and heldout3 (~/Desktop/charsiu-wf/r76-ship-data):
   `env $E CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_ROT=1024 ~/bin/heavy build/charsiu_ppl $M tests/corpus/long.txt -n 512`
   ROT needs the block to divide the group: ROT=1024 with group 256 turns off.
2. Combine with CHARSIU_NPU_INT8_LAYERS=0-1 (ppl vs bytes), then with ACLIP
   (wf/r76-ship, CHARSIU_NPU_W4_ACLIP; check that its step search runs on the
   rotated row, i.e. after rot_apply) and GPTQ sidecars (CHARSIU_W4_FILE: the
   sidecar codes are in the unrotated basis, so ROT must refuse them or
   tools/gptq.py must rotate first).
3. Chat check of the best arm (tests/chat_quality.sh on wf/chat-quality).
4. Bytes per token, Qwen3-0.6B: layers int8 440 MB, int4 220 MB (plus scale
   bytes n*k/group*4); tied head int8 156 MB. INT8_LAYERS=0-1 adds 2/28 of
   220 MB = +15.7 MB.
