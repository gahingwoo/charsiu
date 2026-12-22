# Which RK3588 performance work carries to the RK3576

2026-12-13, branch wf/port3576 (on wf/general 3778ada). Desk only: nothing
here has run on a board yet.

The RK3576 path is src/npudev.c + src/npuquant.c + src/llama.c (int4 codes,
fp16 activations, 2 cores, 16-bit task field, no simulator); the RK3588 path is
src/npu3588.c (w8a8 / W4A8, 3 cores, src/npu3588_sim.c on the desk).

## The RK3576 numbers the table is priced against

- Decode: Qwen3-0.6B Q8_0 + table + int8 mix 27.5-27.8 tok/s (r496), 30.2 at
  24 tokens (r501); Qwen3-1.7B 14.7 (r496). ATTN_PV_FMA +8% (r500).
- Decode hardware model (r487, 1.7B): a call is 99 us + 16.5 us a task +
  112.3 us a MB on the busier core; 24% of the hardware path is dispatch,
  76% bytes at 18.5 GB/s over both cores. Stage table: gate+up 31%, down 20%,
  qkv 15%, head 12%, attention 10%, o 9%.
- Prompt (r487, 1.7B, 148 rows): 6.96 ms a row; the NPU entry is 5.09 of it:
  read 3.02 (59%), fence 1.20, pack 0.74.
- Staging (r501): 0.6B 5.9 s, Llama-1B 10.5 s, 1.7B about 11.5 s, inside a
  fresh process's time to first token.
- The CPU: four A72 + four A53, ARMv8.0: no SDOT, no fp16 arithmetic.

## Ranked

Gain is an estimate for the RK3576 unless a round is cited. "Exists" means the
RK3576 path already has the mechanism; read the code named.

| # | RK3588 work (round, what it bought) | RK3576 today | Same hardware mechanism? | Expected RK3576 gain | Cost / risk | Verdict |
|---|---|---|---|---|---|---|
| 1 | rocket keeps the IOMMU domain attached (r446: tiny job 70 -> 38 us, 0.6B decode +9%) | not charsiu: rfc-send-attach 0001/0002, written ON the RK3576 (ROCK 4D, +4% decode); the 3M's Armbian edge kernel does not carry it (r470 tiny job 44-49 us) | yes, same rocket job path | decode +3..5% (0.6B more: ~113 calls a token at ~30 us) | a module build for the 3M, mainline-shaped; | do first, on the board |
| 2 | prompt pipeline, half A on the NPU while half B's CPU stage runs (r463/r465: prompt -10..-15%) | partial: MM_PIPE (read d0 during hw d1), DEFER_READ (q/k/v, gate/up), r408 gather in the fence; no row-half pipeline | yes (async submit, two fds) | 1.7B prompt: the unhidden fence is 1.20 of 6.96 ms a row, so <= 17%, realistically 5-10% | high: async begin/end in npudev, a second output set per geometry (the whole-BO sync lesson), llama.c chunk split; exact by construction (rows do not depend on m, r471) but no RK3576 simulator, board-only | best prompt lever; next round's design work |
| 3 | CPU share of decode (r462: +3..6%; r491: 0.25 under W4) | exists: CHARSIU_NPU_CPU_FRAC (single and group paths), default 0; r371 ran it on one thread: -42% at 0.10 | the split is; the arithmetic is not (int4 x fp16 in fp32 on the CPU is not the NPU's sum, so text moves; the RK3588's int32 is exact) | A72 int4 ~0.5 GB/s a thread (r371: 16x the NPU a row), NPU 18.5 GB/s: balance near f = 0.1 on four threads, ideal +5..8% on the big calls; the RK3588 kept about a quarter of its ideal, so 0..3% | low for the pool (done here); two costs stay: a split tensor refuses the batched path (prompt a row at a time) and loses early done | RAN, DEAD (r507): no arm beat f=0 on 0.6B or 1.7B; the weights already stream at 17-18 GB/s, so CPU rows only take bandwidth. Mechanism stays, default 0 |
| 4 | staging 5.7x (r467: memcpy group packer on the pool, NEON int8 quantise, NEON row decode) | eager staging exists (rk3576_stage_all), quant_rows is pooled; where the 6-11 s goes is not printed | the RK3588 packer is its own layout; the row decode is shared gguf.c | unknown until split; it is the largest single time a one-shot `charsiu run` pays | instrument first (exact) | IMPLEMENTED: the split line; the packer port waits on it |
| 5 | KDIAG, a K > 1024 decode row as one task (r446: +4% 0.6B) | one task per K slice (nmax 8192 already covers every channel) | the CBUF/surface rules differ (5120-entry fp16 surface, 16-bit task field) | per task is 16.5 us, 7% of the 1.7B hardware path: 2..4% | board register research, no simulator | later, with a probe |
| 6 | DATA_REUSE, CNA_CBUF_CON0 bit 12 (r452: prompt -4..-6%) | not set (job.c) | same CNA block, but the RK3576 deal puts consecutive tasks on different K slices, so few tasks share an input; only same-slice group members would | <= 3% of the prompt | job.c emit + deal ordering; garbage if the bit is not honoured; board only | later |
| 7 | narrower output (RK3588 int16 out: needed for int4 x int4 exactness, not a read saving) | the RK3576 read stays 4 bytes: the WIDE8 bundle has widths 1 and 4 only, one byte ppl 125 (closed 2026-09-08) | no fp16 out width found | if an fp16 out width existed: read bytes -1/3, about 1 ms a 1.7B row | register sweep; overflow bound per tensor (tools/out16_bound.c) | research only |
| 8 | (not an RK3588 feature) K slices summed on the NPU (DPU element-wise add of the previous slice) | the CPU sums 6 slices of down, 2 of gate/up | unknown on rocket RK3576 | the read is 59% of the prompt entry; down alone is 6 surfaces | RTL research | research only |
| 9 | decode on the CPU from the gguf blocks (r464: +29% 0.6B, -12% 1.7B, text changes) | not on the RK3576 | A72 has no SDOT (r464's 2.3x came from SDOT) | likely a loss | run llama-bench Q4_0 on the 3M (performance governor) before any claim | measured, see the last section |
| 10 | STREAM decode (r443: +15..25%) | exists in effect: one task covers up to nmax 8192 channels of a K slice; decode at 18.5 GB/s | - | none | - | exists |
| 11 | grouped rounds (several tensors a submit) | exists: charsiu_npu_matvec_group, up to 8 | - | none | - | exists |
| 12 | REGCACHE | exists: one register program per slice, emitted at staging | - | none | - | exists |
| 13 | FLAG_WAIT, early done, the r88-floor levers (r491: ~1%) | exists: CHARSIU_NPU_EARLY_DONE (+EARLY_BIG), LEAN_HANDLES, USER_CLEAN | - | none | - | exists |
| 14 | HOST_POOL, FUSE_DEQ (r451: prompt -4%) | exists: POOL_READ (auto threshold) and the scale applied inside the read (first-write) | - | none | - | exists |
| 15 | LEAN_SYNC, SIZED | exists: user cleans, per-geometry output buffers | - | none | - | exists |
| 16 | LATTN, long-prompt NPU attention (r493: 1.7-2.1x past 2k) | exists: CHARSIU_ATTN_NPU fp16, exact after the r494 surface fix | - | none | - | exists |
| 17 | ATTN_PV_FMA, KV16, CPU hold, chunk 160 | ported (r500 +8%, r487 +5..16%, r471 -7..-16%) | - | none | - | exists |
| 18 | pool workers on the fast cluster (r457) | measured: no effect on the RK3576 (r458 item 7) | - | none | - | refuted |
| 19 | NPU IRQ on a big core (r446) | measured: decode -1% on the RK3576 (r470) | - | none | - | refuted |
| 20 | NEON small stages (r474), SDOT kernels, NEON int8 quantise | no gain on the RK3588 (r474); no SDOT on A72; the A16 path quantises no activation | - | none | - | not applicable |
| 21 | WEIGHT_REUSE (r453) | - | - | saved nothing on the RK3588 | - | skip |
| 22 | fp16 attention on the NPU (r450: slower and +7% ppl on the RK3588) | the RK3576's own path, exact | - | - | - | n/a |

## What this branch implements

### 3. The CPU share on the pool, priced (opt-in; bits as before)

- src/cpurows.h: charsiu_cpu_rows_w4, npudev.c's cpu_rows moved verbatim
  (the inner loop diffs empty against the old body) and given a row range.
- src/npudev.c: cpu_rows_n cuts the share's rows (every member of a group in
  one row space) across the pool in items of 8 rows.
  CHARSIU_NPU_CPU_POOL=0 is the one-thread control. CHARSIU_NPU_CPU_FRAC_HEAD
  (default: CPU_FRAC, i.e. what it did before) sets the head's fraction
  separately, as the RK3588 does. Close prints the price:
  `CPU share (...): R rows in C calls, T ms, X us a row, Y us a call`.
- Default unchanged: CHARSIU_NPU_CPU_FRAC is unset, so no tensor has a share
  and none of this runs.
- Desk: tests/cpu_rows_pool.c (in `make test`): nine shapes (odd k, odd
  groups, ragged groups, the real K of 1024..6144), random range cuts and four
  real threads, memcmp equal to one whole-range call; the whole-range call
  within 1e-5 of a double reference. Watched failing on two mutants (a row
  result depending on r0; a scale off by 1e-4).
- Board: tests/board_cpu_share_3576.sh.

What it cannot fix and the probe will show: with a share, the batched path
refuses those tensors, so the prompt runs a row at a time; only decode counts
in that probe. If the share pays, the next step is staging every row on the
NPU and running decode on a prefix (a second register program per slice), so
the prompt keeps the batched path.

### 4. The staging split (exact, timers only)

npupool.c splits its staging clock three ways (quantise = npu_tensor_build,
pack and upload = charsiu_npu_add, prewarm), and rk3576_stage_all prints under
CHARSIU_DIAG:
`charsiu: rk3576 NPU staged: T ms (quantise Q, pack and upload A, prewarm P,
the rest R)`. The RK3588's 5.7x came from its line saying the pack was the
part worth porting; this line decides whether the RK3576's 6-11 s is the
quantiser (already on the pool) or the packer. It is printed only where a
device was opened, so the desk (no NPU) never reaches it; the desk run of the
host reference path is unchanged (Qwen3-0.6B Q8_0, CHARSIU_NPU=0
CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1, text produced, staging 2373 ms).

## Also found

The wf/q4b merge into wf/general (3778ada) dropped the `test:` line, so
`make test` there did nothing and returned 0; f3bbc2b on wf/general restores
it.

## r507: the CPU share, measured dead

| tok/s | f0 | p03 | p06 | p10 | s06 (1 thread) | h06 (+head) |
|---|---|---|---|---|---|---|
| 0.6B | 27.71, 28.07 | 27.50, 27.35 | 27.24, 27.24 | 27.46, 27.55 | 26.12, 26.20 | 27.60, 27.58 |
| 1.7B | 14.65, 14.68 | 14.21, 14.22 | 14.41, 14.36 | 12.61, 12.69 | 8.84, 8.83 | 14.34, 14.28 |

The NPU's own price line: 0.6B 49 us a call + 9.1 a task + 111.2 a MB, of
2460 ms in the hardware path 489 per call, 143 per task, 1828 the weights at
17.15 GB/s; 1.7B 74 + 12.1 + 111.3, of 7618 ms 1064 / 418 / 6136 at 18.09
GB/s. Staging: 0.6B 4558 ms (quantise 1646, pack and upload 2873), 1.7B
10670 ms (quantise 5510, pack and upload 5108).

## Round 2: squeezing the 3M, ranked

What a 0.6B token is (r507, 27.9 tok/s = 35.8 ms): 19.2 ms in the hardware
path (14.3 weights, 3.8 per call, 1.1 per task) and 16.6 ms outside it (CPU:
attention, norms, the activation pack, the reads; r458's stage table had
decode attention at 20% of the token). The 1.7B is 87% hardware path. So
"decode is at the DDR wall" is true of the 1.7B and half true of the 0.6B.

| # | lever | evidence | expected gain | exact? | status |
|---|---|---|---|---|---|
| 1 | weight cache for a mixed-width model, CHARSIU_WCACHE=1 | the default 0.6B int8 mix switched the cache OFF (wcache_setup refused INT8_LAYERS), and the runner never passes --cache: every start pays quantise (r507: 1.6 s 0.6B, 5.5 s 1.7B). Desk, warm cache: staging 930 -> 139 ms, text and charsiu_ppl logits fnv64 equal | startup -1.5 s (0.6B), -5 s (1.7B) once warm | yes | IMPLEMENTED, opt-in (writes 0.36 / ~0.9 GB under ~/.cache) |
| 2 | cheaper int8 mix on the 0.6B (fewer bytes) | the mix is +55 MB/token, 80% of it 14-27 attn; r487: mix -10% decode, chat 26 -> 30/30, ppl -7..14% | up to +8% decode if attn_k+attn_v or a shorter range keeps 30/30 | no | board arms (env only) |
| 3 | rocket IOMMU attach + hardirq completion (kernel) | per call 49-74 us is 20% (0.6B) / 14% (1.7B) of the hardware path; r446 halved the tiny-job floor on the RK3588 | +3..5% decode | yes | not charsiu; the 3M kernel is |
| 4 | pack and upload, by part | 2.9 s (0.6B) / 5.1 s (1.7B), three buffer objects a slice (~300 slices) | if BO allocation dominates, a register/coef slab saves most of it | yes | instrument IMPLEMENTED; slab next round |
| 5 | prompt half-chunk pipeline | 1.7B: 1.20 ms of fence a row unhidden of 6.96 | 5-10% of the prompt | yes by construction | design; board-only (no RK3576 simulator) |
| 6 | decode attention | r458: 7.6 ms a token (20%) at ~200 positions, before FMA; r500 FMA bought +8% at 520 | unknown until a fresh stage table | - | measure (CHARSIU_STAGES=1) |
| 7 | fewer calls a token | q/k/v and gate/up already one call each; o and down depend on the CPU's norm and residual | none without a norm on the NPU | - | no lever |
| 8 | smaller int4 groups where needed | a group is a K slice here: more tasks (9-12 us each) and more partial reads | likely a loss | no | not pursued |

Not done here: an int4 head is already what the 0.6B runs (the INT8 spec
does not match output); the embedding is a row lookup, read once a token.

## Board (TaishanPi 3M), round 2

From the desk (wf/port3576):

    make build/charsiu_run.aarch64 build/charsiu_ppl.aarch64
    scp -O build/charsiu_run.aarch64 gahingwoo@<3M>:charsiu_run.port3576
    scp -O build/charsiu_ppl.aarch64 gahingwoo@<3M>:charsiu_ppl.port3576
    scp -O tests/board_squeeze_3576.sh tests/chat_quality.sh tests/chat_quality.py \
        tests/chat_quality.txt tests/corpus/long.txt gahingwoo@<3M>:sq/

On the board:

    sh ~/sq/board_squeeze_3576.sh 2>&1 | tee ~/squeeze-3576.txt

Part A (startup, 12 short runs) must show one text hash per model across
off/cold/warm; part B (0.6B, five mix specs) gives decode, ppl and chat for
each. SKIP_A=1 / SKIP_B=1 run one part.

## r514 and round 3: startup

r514 (codes cache only): text identical off / cold / warm; 0.6B staging warm
3.1-3.4 s against 4.8 s off (quantise 1864 -> 186 ms), 1.7B 7.0-7.7 s against
12.1 s (quantise 6923 -> 1837 ms). Mixes: no cheaper int8 spec kept the
default's ppl ("half": +5% decode, chat 29/30 as the default, ppl 34.61 ->
37.19); the default stays.

### The two unexplained numbers

- **0.6B: 1.4 s of "pack and upload" outside the parts.** The 0.6B's int8 mix
  tensors are refused by the int4 device and staged on its int8 device
  (`g->alt`, charsiu_npu_add recurses); that device's counters were not
  printed. The 1.7B has no mix and its parts add up (5081 of 5127 ms). The
  line now sums both devices and names the int8 device's share.
- **1.7B: 1.8 s of "quantise" on a warm cache.** The code cache was read with
  fread into freshly allocated memory: 870 MB copied, and r514's script
  alternates two models (0.6B gguf + cache, 1.7B gguf + cache, about 3.6 GB)
  on a 4 GB board, so the 1.7B's cache was read off the disk, not the page
  cache. It is now mapped: a record's codes are a pointer into the file
  (t->q_mapped), read only if something reads them.

### What a warm start does now

1. Codes cache mapped (desk, host reference path, 0.6B: warm staging 139 ->
   5 ms; text and charsiu_ppl logits fnv64 d3500f85a4043552 unchanged).
2. Packed cache `<model>.wq.pk`: per slice, the weight buffer's bytes and the
   coefficient buffer's bytes, copied straight into the new buffers; no
   unpacking, packing or coefficient build, and the codes are never touched,
   so their pages are never read. Register streams are rebuilt (they hold
   this run's addresses; 12 ms). Keyed by the code cache's header, the
   executable's size and mtime, and a hash of the CHARSIU_ environment;
   read only while the code cache is read, written whenever it is written;
   a record that does not match its slice removes the file. Not
   desk-testable (it lives inside add_slice); board part B checks it with
   charsiu_ppl fnv64 none / writing / reading.

Expected warm staging from r514's parts: 0.6B about BOs 0.27 + copy 0.3-0.4
+ the int8 device's share (its copy, not its packing) + scales, near 1 s;
1.7B BOs 0.9 + copy 1.1 + scales, about 2-2.5 s. The rest is the buffer
objects (0.4-0.6 ms each, 624 / 1626 of them).

**Slabs not done.** Coefficient buffers are listed as job handles on the
batched path, and a slab would put one handle in a job's list many times;
whether rocket accepts that (the reservation lock of the same object twice)
is a board question. Weight buffers are not listed, but each slice's weight
buffer is synced once at staging with a whole-BO prep/fini, so a slab has to
be written whole and finished once. Both are a next round once the parts
show the buffer objects are what is left.

### Never rewritten in place

A process reading the code cache holds pointers into its mapping, and a
file truncated or overwritten under a mapping kills the reader with SIGBUS.
So every cache file (.wq and .wq.pk) is written as `<name>.tmp.<pid>` in the
same directory and renamed over the real name when the writer hands it back
or exits; a reader keeps the old inode. Everything else done to a cache file
is unlink: a record that does not fit, a file a reader ran off the end of
(so the next start writes it whole), the LRU ceiling, and temporaries older
than six hours left by a writer that died. tests/wcache_remap.c: process A
maps a 1.06 MB cache, process B rewrites the path to 0.26 MB, A then reads
every page with the same checksums; with the old in-place write the same
test dies with SIGBUS (exit 135).

### Placement, size, default

- Where: `$XDG_CACHE_HOME/charsiu` or `~/.cache/charsiu`, `<model>.wq` and
  `<model>.wq.pk`. About 1.1-1.2x the gguf in all: 0.6B ~0.36 + ~0.36 GB,
  1.7B ~0.87 + ~0.87 GB.
- Ceiling: CHARSIU_WCACHE_MAX_MB (default 4096). After each load the
  directory is pruned to it, least recently used model first (mtime, touched
  on every read), never the model in use (tests/cache_prune.c). A first start
  writes the cache only if the filesystem keeps 1 GB free after it.
- Default: ON in the runner on the RK3576 (`env_default CHARSIU_WCACHE 1`),
  with one line on the start that writes it ("keeping this model's prepared
  weights in ..., about N MB, once; CHARSIU_WCACHE=0 turns this off").

Trade-off. For: every later start saves 1.5-2 s (0.6B) to 5-10 s (1.7B),
the bytes reaching the NPU are the same, and a stale file can only be
rebuilt, not used (header + per-record checks). Against: 0.7-1.7 GB of disk
a model (up to 4 GB with the ceiling), a first start that is slower (r514
cold 4.8 / 12.9-15.1 s, writing), SD card wear from those writes, and on a
board with little free space the cache simply stays off. Off by default
would leave the gain to the few who find the variable.

### Board, round 3

    make build/charsiu_run.aarch64 build/charsiu_ppl.aarch64
    scp -O build/charsiu_run.aarch64 gahingwoo@<3M>:charsiu_run.port3576
    scp -O build/charsiu_ppl.aarch64 gahingwoo@<3M>:charsiu_ppl.port3576
    scp -O tests/board_startup_3576.sh tests/corpus/long.txt gahingwoo@<3M>:sq/
    # on the board (sudo for part C, the dropped page cache):
    sh ~/sq/board_startup_3576.sh 2>&1 | tee ~/startup-3576.txt

## r517 and round 4: the 1.7B warm start is a read

r517: text and charsiu_ppl logits hashes identical everywhere. Staging: 0.6B
warm 1.03 s (off 4.6-6.2 s), after drop_caches 2.66 s; 1.7B warm 5.9 s on
the first warm start, 2.4-3.3 s on the second, 5.9 s after drop_caches.
File sizes:

| | .wq (codes) | .wq.pk (packed, format 1) |
|---|---|---|
| Qwen3-0.6B Q8_0 | 357,261,960 | 436,192,200 |
| Qwen3-1.7B Q8_0 | 869,869,704 | 1,015,952,560 |

The 1.7B's packed file is about 860 MB of int4 weights (1.41 G projection
weights and 0.31 G of head at half a byte) and about 156 MB of coefficient
buffers. A coefficient buffer is sized for what the DPU may read, not for
what is written (job.c charsiu_coef_bytes), so most of it is zero.

What changed (format 2, exact):
- A payload is stored without its trailing zero bytes. A new buffer object
  is zero already, so the warm start writes only the stored bytes and the
  buffer ends up byte for byte what the cold start left in it. This drops
  most of the coefficient bytes from the file.
- It is read with pread straight into the buffer object's mapping (one
  pread per payload), not memcpy'd out of a mapping of the file: no page
  faults over a 1 GB file mapping.
- At open the kernel is told to read the whole file ahead
  (POSIX_FADV_SEQUENTIAL + WILLNEED), so the eMMC read runs while the
  buffer objects are allocated (0.87 s on the 1.7B) instead of after.
- The code cache's mapping is marked POSIX_MADV_RANDOM when the packed cache
  is read: only record headers and scales are touched, and readahead around
  them was pulling the codes in. The .wq codes are not read on a hit.

Slabs, checked against mainline rocket and not done: rocket_job.c locks
every in/out handle with drm_gem_lock_reservations, which takes the
reservation of each listed object in turn, and the same object twice in one
acquire context is -EALREADY, so the submit fails. A slab would need the
handle lists deduplicated (five sites list a slice's weight and coefficient
handles). And the buffer object time looks like bytes, not calls: 897
objects took 0.37 s on the 0.6B and 1626 took 0.87 s on the 1.7B, a ratio
of 2.35 against 1.81 in count and about 2.4 in bytes. That is page
allocation, zeroing and IOMMU mapping, which a slab still pays. The
readahead overlap above hides it behind the read instead.

The floor for a 1.7B start with a cold page cache is now reading ~0.86 GB
of weights at the eMMC's ~220 MB/s (r517: 1016 MB in 4.6 s): about 4 s,
against 11-15 s with no cache, which also reads the 1.8 GB gguf.

Board: the same tests/board_startup_3576.sh (format 1 files are rebuilt on
the cold arm).

## The CPU path against llama.cpp (2026-12-23)

Row 9 above guessed that decode from the gguf's blocks would lose on the A72
and asked for a llama-bench first. This is that measurement, and what closed
the gap. It is the path a run without the NPU takes, and decode on an RK3566.

What was slow: gguf_matvec took one row at a time (four with SDOT on an
out-of-order core), so every 18-byte block paid a sum across lanes, a scalar
half conversion and a scalar float step, and four rows were four streams.
llama.cpp interleaves four rows (ggml-cpu/repack.cpp) and pays those once for
four. src/cpukern.c does the same with its own layout (src/cpukern.h: eight
blocks' scales in one line, the codes after them aligned to 64), for q4_0,
q8_0 and q6_K, with SDOT and without. The text does not move: the float step
is the old expression in the old order (tests/cpukern_exact.c, memcmp).

- A tensor is repacked on the pool once that pays: at a prompt of 16 tokens
  (q8_0: 24), or after 32 decoded ones (q8_0: 256), then a few tensors a
  token. Until then the file's layout and the old kernels run. The counts and
  the readings behind them are in src/cpukern.c (pay_rows). One the NPU takes
  is never asked for, and nothing is repacked when the memory plan already
  left something out.
- A prompt's rows go through the weights together, four activations a kernel;
  they went one row at a time and read every weight from memory for each.
- q, k and v (gate and up) are one pool job.
- CHARSIU_CPU_REPACK=0, CHARSIU_CPU_BATCH=0 and CHARSIU_CPU_GROUP=0 are the
  old behaviour of each.

TaishanPi 3M, four A72 (cpu4-7), 4 threads, Qwen3-0.6B, governor performance,
every arm started under 68 C, medians of 3 interleaved repeats, llama.cpp
de66854b3 built for armv8-a. Two jobs, separated by a semicolon: 128 tokens
decoded, the prompt still a row at a time; 64 tokens, the prompt batched.

| | Q4_0 decode at 127 | Q8_0 decode at 127 | Q4_0 prompt of 127 | Q8_0 prompt |
|---|---:|---:|---:|---:|
| dev 315aa75 | 15.7 | 10.1 | 23.3 | 15.3 |
| llama.cpp | 16.7; 17.4 | 9.6; 9.9 | 69.6; 70.4 | 54.7; 54.6 |
| cpukern | 18.2; 18.7 | 10.3; 10.6 | 28.9; 51.2 | 13.9; 37.8 |

All tok/s. From an empty context Q4_0 ties llama.cpp (18.95 against 18.91) and
Q8_0 is 2.7% ahead (10.55 against 10.27). The dev arm's mean clock was about 7%
under the others'. Four A72 read memory at 7.5 GB/s here and one kernel does
3.8 GB/s of q4_0 and 7.1 of q8_0 (1.7 and 3.6 before), so decode is at the
memory now and a faster kernel would not show. The prompt still loses.

THE NPU PATH DOES NOT CHANGE. A routed projection never reaches cpukern_get,
and nothing was repacked in these runs: Qwen3-0.6B Q8_0 at int4 with its step
table, 127 tokens then 128, four interleaved pairs in one boot, dev 25.7-26.6
tok/s and 509-528 ms, this branch 25.7-26.5 and 511-524, the same text.

Costs on the A72: repacking Q4_0 takes 0.26-0.31 s and Q8_0 0.63-0.88 s, once
a run. It was done at first use to begin with, and a one-token prompt went
from 0.1 to 0.75-1.0 s with Q8_0, which is why it waits until it pays. Peak
memory with everything repacked 366 -> 445 MB and 650 -> 802 MB.
The tables here were taken with everything repacked from the start
(CHARSIU_CPU_REPACK=2 is that).

Short prompts, dev 315aa75 against c02f68a, medians of three interleaved
repeats, prompt ms (Qwen3-0.6B on the CPU, 4 threads, the same text in every
pair):

| prompt | 3M Q4_0 | 3M Q8_0 | 1M Q4_0 | 1M Q8_0 |
|---|---:|---:|---:|---:|
| 1 token | 74 -> 73 | 107 -> 106 | 146 -> 146 | 191 -> 192 |
| 21 tokens | 1014 -> 627 | 1578 -> 1096 | 1933 -> 1003 | 2497 -> 1453 |
| 127 tokens | 5535 -> 2529 | 8439 -> 3454 | | |

Two larger files on the 3M's A72, the same text as dev: Llama-3.2-1B Q4_0, a
128-token prompt 11.8 -> 5.5 s and decode 8.14 -> 9.01 tok/s (three pairs);
Phi-3.5-mini Q4_0 on the 4 GB board, one pair, a 136-token prompt 62.6 -> 26.0
s with 1.89 GB repacked in 4.5 s and never less than 1.5 GB available.

## Which projections stay at eight bits

Default for the architectures llama and gemma3 (src/llama.c, R76_INT8_KV):
attn_k and attn_v at int8 in every layer, the rest int4. That is the scope of
the measurements, not a property of the architectures: qwen3 keeps its
validated settings or all int4, and qwen2, phi3, smollm3 and gemma4 were not
measured and stay all int4. `CHARSIU_NPU_INT8_LAYERS=` (empty) is all int4 on
any model.

TaishanPi 3M, 2026-12-23, evaluation texts long / heldout3 / wiki (300, 300
and 400 tokens, token loop), which chose nothing. "gguf" is the file on the
CPU; KL is to its logits.

| model | ppl gguf | ppl int4 | ppl default | KL int4 | KL default |
|---|---|---|---|---|---|
| SmolLM2-1.7B Q4_0 | 12.8 / 11.5 / 10.6 | 23.2 / 16.3 / 19.2 | 17.3 / 13.5 / 15.6 | 0.451 / 0.401 / 0.552 | 0.291 / 0.255 / 0.365 |
| gemma-3-1b Q4_0 | 43.9 / 39.2 / 47.4 | 54.6 / 51.1 / 51.8 | 52.9 / 48.7 / 50.0 | 0.462 / 0.367 / 0.485 | 0.425 / 0.342 / 0.428 |
| Llama-3.2-1B Q8_0 | 17.8 / 18.3 / 14.1 | 22.7 / 22.2 / 20.2 | 22.2 / 21.0 / 17.9 | 0.292 / 0.286 / 0.307 | 0.219 / 0.194 / 0.217 |
| Llama-3.2-1B Q4_0 | 19.8 / 20.8 / 17.4 | 22.2 / 23.3 / 22.3 | 21.0 / 22.8 / 21.5 | 0.159 / 0.177 / 0.174 | 0.114 / 0.141 / 0.137 |

The Llama Q4_0 file played no part in choosing the rule.

What it costs, same boot, interleaved, 3 or 4 runs an arm, --spec 0:

| model | weight bytes a token | decode | prompt |
|---|---|---|---|
| SmolLM2-1.7B Q4_0 | +12% | 14.77 -> 13.19 tok/s (-11%) | 4-12% slower |
| gemma-3-1b Q4_0 | +1.5% | 23.07 -> 21.95 (-5%) | 7-9% slower |
| Llama-3.2-1B Q8_0 | +2.7% | 22.10 -> 21.04 (-5%) | 4-6% slower |

Chat (tests/chat_quality.sh, 30 replies): gemma 26 -> 28 and SmolLM2 26 -> 28,
each from FAIL to PASS; Llama Q8_0 29 -> 30, PASS both ways. No broken reply
in any arm. The Llama Q4_0 file's chat was not run.

qwen3 is why the rule has a scope. k and v at eight bits, against all int4:
Qwen3-1.7B Q8_0 23.996 / 25.996 / 20.550 against 21.875 / 26.848 / 20.309, two
of three worse; Qwen3-0.6B Q8_0 42.8 / 35.7 / 29.8 against 44.2 / 37.9 / 30.3,
better, but its validated mix reads 38.8 / 34.7 / 28.6 (those three with the
outlier split on; the shipped default runs it off).

What was tried and lost. Chosen on KL over 1024 tokens of calibration text
(all int4: SmolLM2 0.464, gemma 0.410, Llama Q8_0 0.347; k and v: 0.334, 0.371,
0.240):

- Layers 0-1: worse than int4 on SmolLM2 (0.496), little on gemma (0.398),
  0.174 on Llama, where layer 1 alone gives back 0.142.
- ffn_down everywhere: worse than int4 on SmolLM2 (0.512).
- k, v and attn_output: 0.321 on gemma, but its ppl is worse than k and v
  alone on all three texts.
- k, v and ffn_down in layers 0-1: 0.142 on Llama, 0.368 on gemma, and worse
  than k and v alone on SmolLM2 (0.368).
- attn_q: nothing on gemma or Llama.
- Ranking matrices by activation-weighted output error from the calibration
  statistics, best error a byte first: it does not find the damage. Its
  correlation with the measured gain of each layer is -0.22 on Llama and 0.48
  on gemma. Only measuring each call on the NPU would; not built.

SmolLM2 can buy more with more bytes: all attention 16.0 / 13.1 / 14.8 for
about 15% less decode, every layer 15.1 / 12.7 / 12.1 (speed not measured).

## Int4 codes by error feedback on the ACLIP step: works, not enough to ship

tools/w4_solve.c keeps ACLIP's step and chooses the codes against calibration
rows (CHARSIU_CALIB_ROWS): one Cholesky factor per 1024 inputs, each code
cancelling the error already made, then coordinate descent, with the covariance
shrunk halfway to ACLIP's own model (diagonal plus means; --rho 0.5). Same
bytes, same jobs. SmolLM2-1.7B Q4_0, TaishanPi 3M, about 3800 calibration
tokens from three texts, `charsiu_ppl --batch`. Default is k and v at eight
bits with the self-made step table; "new rows" is ACLIP's own rounding with
steps from the same 3800 tokens.

| text | default | new rows | solved codes |
|---|---|---|---|
| cal-c, KL to the CPU | 0.296 | 0.240 | 0.149 |
| cal-c | 22.54 | 22.33 | 20.74 |
| long | 17.27 | 17.20 | 16.64 |
| heldout3 | 13.61 | 14.75 | 13.91 |
| wiki | 16.79 | 16.64 | 16.33 |

The rule set before the first run was a geometric mean of 0.93 or less on the
three evaluation texts with none worse. It is 0.986 with heldout3 2% worse, so
it stops here. Against rounding on the same rows the codes win on every text
(0.964). cal-c was not fitted, but it and cal-b are by one author, so its gain
overstates what other text gets. The solve took 847 s on the board. Not
measured: other models, chat, speed, more or broader calibration text.
