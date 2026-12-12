# Qwen3-4B on the RK3588: same model as open_rknpu2_lm_infer

2026-12-12, branch wf/q4b (wf/w4a8-wire 5dfef8c + origin/dev). Desk only;
nothing here has run on a board.

open_rknpu2_lm_infer (github.com/happyme531/open_rknpu2_lm_infer, AGPL)
runs on the vendor rknpu driver. Nothing was copied from it; this page only
reads its published numbers and protocol so that charsiu can be measured on
the same model and the same text.

## Their numbers and their model

README and llm_generated_docs/README_REBENCH_20261025.md, RK3588, CPU4-7 at
2.4 GHz, NPU 1 GHz, DDR 2112 MHz, 4 threads:

| test | rknn-llm 1.3.1 | open_rknpu2_lm_infer | + dual ubatch |
|---|---|---|---|
| pp512 | 105.0 tok/s | 191.1 tok/s | 222.1 tok/s |
| decode128 at 512 | 5.77 tok/s | 10.73 tok/s | 10.67 tok/s |
| decode128 at 3800 | 2.31 tok/s | 8.54 tok/s | 8.53 tok/s |
| WikiText-2 ppl (their protocol) | 12.8709 (W8A8) | 12.5913 | |

- Model: happyme531/Qwen3-4B-W4A8-Mixed-QQQ-Rot-RK3588, from **Qwen/Qwen3-4B**
  (the original hybrid-thinking release, not Instruct-2507). Offline signed
  Hadamard rotation of the residual stream (20 x 128) and of the value heads,
  folded into the weights; QQQ (GPTQ-style) per-output-channel symmetric
  W4, per-token dynamic A8. 246 W4 Linear, 7 W8: lm_head, ffn_down in
  layers 1, 6, 16, attn_v in layers 24, 30, 32. Calibration: 128 x 512
  tokens of **WikiText-2 train**, so their WikiText-2 test ppl is scored on
  text from the same corpus as their calibration.
- ppl protocol: WikiText-2 raw `wiki.test.raw`, tokenized whole with no
  BOS/EOS/template; the first 32 independent 512-token windows; state reset
  per window; targets at zero-based positions 257..511 (255 a window, 8160
  in all); `exp(sum nll / 8160)`.
- Speed protocol: pp = prefill of N random tokens (MT19937(42) % vocab), no
  head on the last row; decode128 = 128 model calls including the head, no
  sampling, after a history of 512 or 3800 tokens, context 8192.

## Our model file

unsloth/Qwen3-4B-GGUF Qwen3-4B-Q8_0.gguf (sha256 eed55523...fffa5d, md5
9ddb0775...eb32, 4280405792 bytes), the same base model (Qwen/Qwen3-4B).
charsiu loads it as qwen3, 36 layers, n_embd 2560, n_ff 9728, 32 heads
(8 KV, head_dim 128), vocab 151936, head tied to the embedding.

## A gap this model exposed: K that 1024 does not divide

n_embd 2560 and n_ff 9728 are not multiples of the 1024 group. npuquant
collapses such a tensor to ONE scale a row (`if (k % grp) grp = k`), and
the RK3588 int4 arm refuses a row-wide group that spans more than one K
slice. On Qwen3-4B that is six of the seven projections and the head: the
first step table (rowgroup/) recorded groups 1024, 2560 and 9728, and under
CHARSIU_NPU3588_W4 all of those would have run on the CPU.

`CHARSIU_NPU_W4_GROUP_TAIL=1` (new, default 0, int4 only) keeps the 1024
group and lets the last one be short (2560 = 1024 + 1024 + 512, 9728 = 9 x
1024 + 512). npu_matvec and quant_rows already handled a short last group;
the RK3588 backend already slices a ragged K with the last slice short, and
its `kg == kslice` check accepts the tensor. The RK3576 consumer cannot read
it (tensor_grouped wants k % kgroup == 0) and its existing guard sends such a
tensor to the CPU with a message. Weight cache key bit 60.
tests/npu3588_w4_host.c gains four tail tensors (640x2560, 256x9728,
384x2560, 300x1536 with uncertified rows) and a 2560 group pair: all
bit-identical to npu_matvec at M = 2, 9, 70, 1 and 3 cores, CPU share 0 and
0.35. A mutation that scales only the short slice's step by 1.0001 fails
them (and the existing K=704 case).

## W4A8 config by desk ppl

The desk CPU reference computes the RK3588 arithmetic (int4 codes per row
and 1024 group, one fp32 step a group, int8 activation one scale a token;
int8 tensors one scale a row): `CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1
CHARSIU_NPU_KMAX=1024 CHARSIU_NO_WCACHE=1`, plus for W4
`CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_W4_GROUP_TAIL=1
CHARSIU_NPU_W4_ACLIP=Qwen3-4B-Q8_0.gguf.aclip`. charsiu_ppl, 512 tokens,
tests/corpus/long.txt, long2.txt, r76-gptq-text/heldout3.txt.

Step table: the release aclip-1 recipe (statistics from
tests/corpus/calib.txt, 120 tokens, under the w4a16 g1024 desk config, here
with GROUP_TAIL; search with ACLIP_MEAN=1; sealed by tools/aclip_pack.py):
253 tensors, group 1024, 4510848 steps, md5 of the gguf in the header.
Calibration 404 s, search 304 s on the desk.

MB/tok is the weight bytes a decode token reads (int8 n*k + 4n, int4
n*k/2 + 4n*ceil(k/1024), tied head int4 unless h8). Ratio = geometric mean
of ppl / w8a8 over the three corpora.

| arm | knobs on top of W4 | long | long2 | heldout3 | fnv64 long / long2 / heldout3 | MB/tok | ratio |
|---|---|---|---|---|---|---|---|
| w8a8 | (no W4V) | 23.25 | 28.20 | 18.84 | a49e0a44051ac7d1 / 6e92154b14d476a5 / 6c62bc2df0cf630f | 4027 | 1.000 |
| **aclip** | none | 26.32 | 32.12 | 22.14 | f7c24a28a0f2fd55 / 1d9d07653714962e / 2d5490c381d8423d | 2029 | 1.149 |
| aclip-h8 | head int8 (W4_ONLY=blk.) | 26.07 | 31.88 | 22.08 | aae754139ff15cdf / f42106762eebcc9d / 0d274e383aef8214 | 2222 | 1.141 |
| aclip-down | INT8_LAYERS=0-35:ffn_down | 24.60 | 32.98 | 24.76 | f3e83c2b40f64f72 / bb37f5e9170fff6c / 5a3838d39640d70e | 2474 | 1.176 |
| aclip-mixA | 0-8:ffn_down,18-35:attn | 25.98 | 32.22 | 26.27 | bb2874e003a7624f / 428f1f73fa7c664b / 2a5e6668224c34f2 | 2375 | 1.212 |
| aclip-theirs | h8 + down 1,6,16 + attn_v 24,30,32 (their W8 set) | 26.46 | 33.78 | 23.31 | 06749744ce70fa13 / 7f2c7f1808f49944 / c5dadd399e7f7a50 | 2263 | 1.190 |

On long only: RTN with GROUP_TAIL (no table) 33.48 (aa5ec10fc90f64ca); ACLIP
on the old one-scale-a-row grouping (rowgroup/ table, groups 1024/2560/9728)
24.76 (f128e6a10becd3f5), which is better than the 1024 group on this one
passage and runs on the CPU on the RK3588; not measured on the other two.

- **Plain ACLIP is the config**, as on Qwen3-1.7B: 2029 MB a token (0.50x
  w8a8) at 1.15x w8a8 ppl. h8 buys 0.3..1% for +193 MB. On the board one
  tensor goes to int8 as well (blk.1.ffn_down, below), which the desk
  cannot tell from plain ACLIP.
- **Eight-bit projections do not help on this model, and two of three
  corpora say they hurt.** down at int8 is -6.5% on long and +2.7% / +11.8%
  on long2 / heldout3; mixA and their W8 set are worse still on heldout3.
  That is not a mixing bug: W4V with every block tensor and the head at
  int8 (`W4_ONLY=blk. INT8_LAYERS=0-35`, with and without GROUP_TAIL) gives
  the w8a8 arm's logits to the last bit (long -n 64, 5aa4c9f741c17ffb all
  three), so the int8 tensors inside a W4 model are the w8a8 arithmetic.
  It is an interaction of int4 and int8 error on these passages, and 512
  tokens a passage is a small sample; the 8160-target WikiText-2 pass below
  is the larger one.
- RTN to ACLIP on long: 33.48 -> 26.32 (-21%).

## ppl on their protocol (WikiText-2, 32 x 512, targets 257..511)

`charsiu_ppl MODEL wiki.test.raw -c 512 --prefix 257 --windows 32 --batch`,
wiki.test.raw from the wikitext-2-raw-v1 zip (sha256 173c87a5...dd08,
1290590 bytes). The whole file is 299078 tokens under charsiu's tokenizer,
which makes 584 complete windows (their count), and the first 16384 ids are
identical to the HF Qwen/Qwen3-4B tokenizer.json's (`tokenizers` 0.23.1,
add_special_tokens=False). 8160 targets. --batch scores the same rows as
the token loop; on Qwen3-0.6B (-c 64 --prefix 33 --windows 3) both give
8c6536b7f992fe00.

| | ppl | logits fnv64 | weights a token |
|---|---|---|---|
| llama.cpp Q8_0 (desk, llama-perplexity -c 512 --chunks 32, same file) | 12.0102 | | 4.3 GB (q8_0) |
| **charsiu w8a8** (desk reference) | **12.3309** | e45c6b114bab7ad3 | 4027 MB |
| **charsiu W4A8 ACLIP** (desk reference) | **12.6545** | ef11bd95efe46ef4 | 2029 MB |
| charsiu W4A8 ACLIP + blk.1.ffn_down int8 (the board config, below) | 12.6542 | c3b48a4b23a1da7d | 2042 MB |
| rknn-llm 1.3.1 W8A8 (their table) | 12.8709 | | |
| open_rknpu2_lm_infer W4A8 mixed QQQ+rotation (their table) | 12.5913 | | 2252 MB (by their tensor list) |

llama-perplexity scores exactly these targets (first = n_ctx/2, logits
256..510); its running value after window 1 and 2 (9.04, 13.30) sits under
charsiu w8a8's (9.16, 13.63) by about the int8 cost, so the protocol and the
text match.

- W4 is 2.6% over w8a8 here, against 15% over the three 512-token passages:
  this text is easy for the model (the first 32 windows; their full 584
  windows give 14.33 for BF16).
- charsiu W4 is 0.5% over their W4A8 and 1.7% under rknn-llm's W8A8, at 10%
  fewer weight bytes than theirs. Their weights were calibrated on 65536
  tokens of WikiText-2 **train**; ours on 120 tokens of tests/corpus/calib.txt
  (no WikiText).
- charsiu w8a8 is 4.2% under rknn-llm's W8A8.


## Memory on the TaishanPi 4M (7.6 GB), estimate

Desk, charsiu_ppl at 512 tokens (memwatch, peak MB): w8a8 RssAnon 4003,
RssFile 4016, VmHWM 7922; W4 aclip RssAnon 2143, RssFile 3966, VmHWM 6030.
RssAnon is the quantised copy (the desk holds it in malloc; the board holds
the same bytes in NPU buffers, one copy, which r486 confirms: 1.7B peak 3493
MB w8 = 1834 file + 1723 int8, 2693 MB w4 = 1834 + 867). RssFile is the
gguf, read once at staging; after that only embedding rows are touched, so
under pressure the kernel can drop it.

KV cache: fp32, 36 layers x 8 heads x 128 x 2 x 4 bytes = 288 KiB a
position: 1.13 GB at 3928 positions (3800 + 128).

| arm | quantised weights | KV at 3928 | other | must stay resident | printed peak (VmHWM) |
|---|---|---|---|---|---|
| W4 aclip | 2.1 GB | 1.1 GB | ~0.3 GB | ~3.5 GB | ~7.5 GB, mostly gguf pages |
| w8a8 | 4.0 GB | 1.1 GB | ~0.3 GB | ~5.4 GB | over 7.6 GB: the gguf pages must be dropped during staging |

W4 fits with room. **w8a8 should fit, but tightly and unmeasured**: about
5.4 GB that cannot be dropped plus the OS on a 7.6 GB board, with the 4.3 GB
gguf streamed through the page cache while the 4.0 GB copy is built. The kit
runs w8a8 only when MemAvailable is at least 6000 MB at the start (W8=0 /
W8=1 override), and the printed "peak" will count gguf pages, so it is not
the number to compare against the 7.6 GB.

## Predicted board speed (arithmetic, not measured)

Calibration, same board and kit family (r486, 3 cores, -t 4, NO_WCACHE,
short context): Qwen3-1.7B W4 21.35 tok/s = 46.8 ms a token for 867 MB;
w8a8 14.6 tok/s = 68.5 ms for 1723 MB. CPU decode attention, fp32 KV,
pooled 4 threads (r483 dattn_bench, 28 layers, 8 KV heads): 41.6 ms at
4000 positions, about 10.4 us a position; 1.7B has the same 28 x 8 x 128,
so about 2.0 ms of its 46.8 ms at its ~190 average positions.

- int4 weights: (46.8 - 2.0) / 867 = 51.7 us/MB. int8: (68.5 - 2.0) / 1723
  = 38.6 us/MB.
- 4B attention: 10.4 us x 36/28 = 13.4 us a position. Decode 128 after 512
  averages 576 positions: 7.7 ms. After 3800, 3864: 51.7 ms. (4B has 32 query
  heads to 1.7B's 16; the grouped kernel reads the cache once, so this
  scales by bytes; if the doubled arithmetic shows, it is higher.)

| arm | weights | decode at 512 | decode at 3800 |
|---|---|---|---|
| W4 aclip, 2029 MB | 2029 x 51.7 = 104.9 ms | 112.6 ms = **8.9 tok/s** | 156.6 ms = **6.4 tok/s** |
| w8a8, 4027 MB | 4027 x 38.6 = 155.4 ms | 163.1 ms = **6.1 tok/s** | 207.1 ms = **4.8 tok/s** |

The board arm (aclip-d1, 2042 MB: 2017 MB int4 + 25 MB int8) is 104.3 + 1.0
= 105.2 ms of weights: the same 8.9 / 6.4 tok/s. Without d1, blk.1.ffn_down
runs on the CPU (12.5 MB a token, ~1-2 ms; ~0.2-0.4 s of a 512 prompt).

Upside: if the 4B's larger shapes stream at the rate open_rknpu2_lm_infer
gets (2252 MB a token at 10.73 tok/s = 24.2 GB/s all in), W4 would be 2029 /
24.2 = 84 ms + 7.7 = 92 ms = 10.9 tok/s at 512. Expect **8.9-10.9 tok/s at
512** and **6.4-7.3 at 3800** for W4. CHARSIU_KV16=1 (lossy, off) cuts the
3800 attention by about 30% on r483's numbers (+1 tok/s there).

Prompt, 512 tokens (rougher; the prompt is compute bound and superlinear in
length): 1.7B W4 runs 127 tokens in 390 ms (r486). Split it as r482 split a
127-token chunk (projections ~75%, attention ~12%, other ~13% for 1.7B; r482
measured 63/24/13 on 0.6B). Projections scale with linear MACs (4B/1.7B =
3.633 G / 1.409 G = 2.58) and tokens: 0.75 x 390 x 2.58 x 512/127 = 3.04 s.
Attention scales with layers (36/28), query heads (32/16) and length to the
1.64 (the exponent that fits r483's 127 -> 445 tokens on 0.6B):
0.12 x 390 x 1.29 x 2 x (512/127)^1.64 = 1.19 s. Other: 0.13 x 390 x 2.58 x
4.03 = 0.53 s. Total ~4.8 s = **~110 tok/s** (call it 80-130). The 3800
prompt, by r483's 0.6B curve (480 tok/s at 445, 129 at 3407: 3.7x), would be
~30 tok/s, about two minutes a run, more if the 4B's doubled query heads
weigh on the causal attention.

## Side by side (theirs measured, ours predicted unless marked desk)

| | rknn-llm 1.3.1 W8A8 | open_rknpu2_lm_infer W4A8 | charsiu w8a8 | charsiu W4A8 |
|---|---|---|---|---|
| kernel / driver | vendor rknpu | vendor rknpu | mainline rocket | mainline rocket |
| clocks | CPU 2.4 GHz, NPU 1 GHz, DDR 2112 | same | 4M as booted (DVFS NPU), governor performance | same |
| weights a token | ~4.0 GB | 2252 MB | 4027 MB | 2042 MB |
| WikiText-2 ppl, their protocol | 12.87 | 12.59 | **12.33 (desk)** | **12.65 (desk)** |
| decode128 at 512 | 5.77 tok/s | 10.73 | ~6.1 | ~8.9 (to 10.9) |
| decode128 at 3800 | 2.31 | 8.54 | ~4.8 | ~6.4 (to 7.3) |
| pp512 | 105 tok/s | 191 (222 dual ubatch) | | ~110 (80-130) |
| memory | | 3.9 GiB peak RSS (pp4096) | ~5.4 GB resident, tight | ~3.5 GB resident |

The W4A8 column is the board config below (plain ACLIP with blk.1.ffn_down
at int8, see the next section). Where the prediction says we lose: decode at
512 by ~17% (our int4 rounds deliver ~19 GB/s on 1.7B against their ~24 GB/s
all in), at 3800 by ~25% (our decode attention is fp32 on the CPU), and the
prompt by ~40%. Where we win: ppl against rknn-llm at both widths, and the
W4 weights are 10% smaller than theirs. Protocol differences that remain:
their pp is random tokens with no head on the last row, ours real WikiText-2
train text with the head; their decode excludes sampling, ours includes
greedy argmax (negligible); their clocks are pinned.

## The one tensor the int4 arm cannot take

charsiu_ppl_r88sim (3 cores, W4 config, long.txt -n 48): blk.1.ffn_down
has 455 of 2560 channels whose int4 K slice could leave int16, more than
one in 64, so that tensor (12.5 MB a token, and 12.75 GMAC of a 512-token
prompt) stays on the CPU whole; every other tensor packs, 0 channels on the
CPU. Its logits equal the desk CPU's to the last bit, token loop and
--batch: 16fe113a0452468a.

With `CHARSIU_NPU_INT8_LAYERS=1:ffn_down` that tensor goes to the int8 arm:
0 refused, 253 tensors packed, sim = desk 59379712a2cd49d0 (-n 48). It is
also the first tensor in their W8 list. Desk ppl, same corpora:

| arm | long | long2 | heldout3 | ratio | long -n 300 | wiki (their protocol) | MB/tok |
|---|---|---|---|---|---|---|---|
| aclip | 26.32 | 32.12 | 22.14 | 1.149 | 26.0372 7cf7ebd827342ce4 | 12.6545 ef11bd95efe46ef4 | 2029 |
| aclip-d1 | 25.34 | 32.96 | 22.83 | 1.156 | 24.2818 14f0c5accdcd58f0 | 12.6542 c3b48a4b23a1da7d | 2042 |

fnv64 aclip-d1 512: 166574c6a5bb9a52 / 5c0b1c8fa913c0cc / f5418fab20a60e21.
The two are the same within one passage's noise; d1 keeps every tensor on
the NPU for +13 MB, so it is the board's W4 arm.

## Board kit (TaishanPi 4M)

`make rk3588-q4b-kit` writes ~/Desktop/charsiu-rk3588-kit-q4b
(tools/rk3588_q4b.sh as run-q4b.sh, aarch64 charsiu_run and charsiu_ppl,
the step table, p512.txt and p3800.txt cut from WikiText-2 train with the
model's tokenizer to 512 and 3800 tokens, wiki.test.raw, long.txt, the
chat-quality files, SHA256SUMS). One boot, arms interleaved, 3 reps:

- smoke: one 8-token W4 run (prints the int4 arm report line);
- per rep, per arm (w8 if MemAvailable >= 6000 MB, then w4), per prompt
  (p512, p3800): `-n 128 -c 4096 -t 4 --spec 0 --ignore-eos -f prompt`,
  text sha256, prompt ms, gen tok/s, peak MB; temps and MemAvailable after
  each rep;
- ppl per arm: long.txt -n 300 token and --batch, and wiki.test.raw -c 512
  --prefix 257 --windows 32 --batch, each fnv64 against the desk;
- tests/chat_quality.sh on the W4 arm.

W4 arm: `CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3
CHARSIU_NPU3588_W4=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_W4_GROUP=1024
CHARSIU_NPU_KMAX=1024 CHARSIU_NPU_W4_ACLIP=<kit>/Qwen3-4B-Q8_0.gguf.aclip
CHARSIU_NPU_W4_GROUP_TAIL=1 CHARSIU_NPU_INT8_LAYERS=1:ffn_down
CHARSIU_NO_WCACHE=1`. w8 arm: the same without W4/W4V/ACLIP.




Commands (the 4M is gahingwoo@192.168.2.55; the model needs 4.3 GB free in
/home/gahingwoo/r466-models):

    scp -O ~/Desktop/charsiu-models-src/unsloth_Qwen3-4B-GGUF/Qwen3-4B-Q8_0.gguf \
        gahingwoo@192.168.2.55:/home/gahingwoo/r466-models/
    scp -O -r ~/Desktop/charsiu-rk3588-kit-q4b gahingwoo@192.168.2.55:
    ssh gahingwoo@192.168.2.55
    cd ~/charsiu-rk3588-kit-q4b && sha256sum -c SHA256SUMS
    ./run-q4b.sh /home/gahingwoo/r466-models 3 2>&1 | tee q4b.txt

Desk references the kit checks (logits fnv64):

| arm | long.txt -n 300 (token and --batch) | wiki, their protocol (--batch) |
|---|---|---|
| w8 | a70da87c89aa8975 (19.7711) | e45c6b114bab7ad3 (12.3309) |
| w4 (aclip-d1) | 14f0c5accdcd58f0 (24.2818) | c3b48a4b23a1da7d (12.6542) |

Runner, logs and raw results: ~/Desktop/charsiu-wf/q4b-data (arms.sh,
phase1-4.sh, table.sh, bytes.py, memwatch.py, log/, res.txt; the
one-scale-a-row table is in rowgroup/).
