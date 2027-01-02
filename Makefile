# SPDX-License-Identifier: GPL-2.0-or-later
#
# make            host tools (the emitter dump, for the offline vendor diff)
# make board      the same plus charsiu_probe, cross compiled for the board
#
# CROSS was buildroot's toolchain from the linux-rk3576-npu tree. That tree was
# cleared when the project moved to a debootstrap Debian image, so the default
# is now: use it if it is still there, otherwise build NATIVELY, which works
# because the development host is itself aarch64. Override CROSS= for anything
# else.
# -Winfinite-recursion IS NOT IN -Wall OR -Wextra, and it would have caught
# the one that mattered: act_q1_timed called itself instead of charsiu_act_q1,
# which killed every NPU run on the board and was invisible in an -O2 build
# because the compiler is entitled to delete an infinite recursion. Named
# explicitly so a gcc that lacks it is not a silent downgrade; ?= means a
# caller can still override the whole line.
CFLAGS ?= -O2 -Wall -Wextra -Winfinite-recursion -std=c11 -Iinclude
#
# THE BUILD STAMPS ITSELF, because /opt/charsiu is not a git checkout and
# neither is /root/charsiu_run_<whatever>. Every board round has recorded the
# machine, the clock and the wall time and NOT the commit, so a round's numbers
# have been tied to a version by somebody remembering which binary they copied.
# That is how "the numerator and the denominator came from different builds"
# happens without anybody noticing.
#
# -dirty is part of it. A binary built from an edited tree is not the commit it
# names, and saying so is the whole point.
#
# := AND NOT =, or every compile line re-runs git.
CHARSIU_BUILD := $(shell git -C $(CURDIR) describe --tags --match 'v[0-9]*' --always --dirty --abbrev=12 2>/dev/null || cat $(CURDIR)/.charsiu-commit 2>/dev/null || echo unknown)
#
# override, NOT a plain +=. CFLAGS is `?=` above, and a value given on the
# COMMAND LINE beats both -- make then ignores every `+=` to it, the define
# never reaches the compiler, and charsiu.h's fallback makes --version answer
# "unknown". An environment CFLAGS is fine; only the command line does this.
# A stamp that silently disappears under `make CFLAGS=...` is worse than none.
#
# AND THE CONSEQUENCE, WHICH COSTS AN HOUR IF YOU MEET IT THE OTHER WAY ROUND:
# because this is `override +=`, it is appended AFTER anything the caller put
# in CFLAGS, so a caller's own -DCHARSIU_BUILD is silently overridden by the
# git describe value. To compare two builds byte for byte, pin the stamp where
# it is SET -- `make CHARSIU_BUILD=fixed` -- not through CFLAGS. Pinned through
# CFLAGS the two builds differ by a dirty-tree suffix in .rodata, that shifts
# every address after it, and .text then differs too: a comment-only change
# looks like it moved the code.
override CFLAGS += -DCHARSIU_BUILD=\"$(CHARSIU_BUILD)\"
BUILD  := build
#
# A STAMP THAT NOTHING DEPENDS ON GOES STALE. The define above changes with the
# commit, but no binary depended on it, so a commit that touched only scripts
# left every binary in build/ carrying the previous commit's name. An Armbian
# board updated in place (2026-11-01) had charsiu_run saying dc9b80f beside a
# freshly built charsiu_run_scalar saying 9efb532, and board_regress.sh rightly
# refused to compare them. So keep the stamp in a file, and when it changes,
# delete what build/ holds: those files are not this commit, and a rule cannot
# simply depend on the stamp, because most recipes link $^ and would hand the
# stamp file to the linker.
STAMP := $(BUILD)/.stamp
$(shell mkdir -p $(BUILD) && { [ "$$(cat $(STAMP) 2>/dev/null)" = '$(CHARSIU_BUILD)' ] || { find $(BUILD) -maxdepth 1 -type f -delete; printf '%s\n' '$(CHARSIU_BUILD)' > $(STAMP); }; })
BRCROSS := $(HOME)/Desktop/linux-rk3576-npu/buildroot/br-out/host/bin/aarch64-buildroot-linux-gnu-
CROSS  ?= $(if $(wildcard $(BRCROSS)gcc),$(BRCROSS),)

SRC    := src/regcmd.c src/device.c src/job.c
LLM    := src/gguf.c src/tokenizer.c src/llama.c src/npuquant.c src/aclipcal.c \
          src/npudev.c src/npupool.c src/npufp16.c src/device.c src/job.c src/regcmd.c \
          src/npu3588.c src/job_rk3588.c src/npu356x.c src/membudget.c src/prompt.c src/cpukern.c
# THE SAME LIST WITHOUT llama.c, for one test that IS a llama.c translation
# unit. tests/attn_two_thresholds.c includes src/llama.c so it can reach the
# two static threshold functions and the gate that composes them, so llama.c
# must not also arrive as an object or every symbol in it is defined twice.
# Its RULE still depends on $(LLM), llama.c included, or an edit to the file
# it tests would not rebuild it.
LLMNOLL := src/gguf.c src/tokenizer.c src/npuquant.c src/aclipcal.c \
          src/npudev.c src/npupool.c src/npufp16.c src/device.c src/job.c src/regcmd.c \
          src/npu3588.c src/job_rk3588.c src/npu356x.c src/membudget.c src/prompt.c src/cpukern.c

all: $(BUILD)/emit_dump $(BUILD)/emit_job $(BUILD)/charsiu_run \
     $(BUILD)/charsiu_check $(BUILD)/charsiu_serve $(BUILD)/bench_batch \
     $(BUILD)/npu_gemm_test $(BUILD)/npu_slice_test $(BUILD)/npu_fp16_test \
     $(BUILD)/npu_mixed_test $(BUILD)/out16_bound \
     $(BUILD)/npu_qpack_test $(BUILD)/npu_prep_cost $(BUILD)/npu_job_cost $(BUILD)/charsiu_shapes $(BUILD)/npu_out_fmt \
     $(BUILD)/charsiu_matmul $(BUILD)/npu_fence_scan \
     $(BUILD)/charsiu_vision $(BUILD)/charsiu_clip $(BUILD)/charsiu_classify \
     $(BUILD)/charsiu_whisper \
     $(BUILD)/vattn_bench $(BUILD)/dattn_bench \
     $(BUILD)/tokenizer_roundtrip $(BUILD)/acc_index_check \
     $(BUILD)/fp16_plan \
     $(BUILD)/fp16_regrow \
     $(BUILD)/charsiu_ppl $(BUILD)/charsiu_calibrate \
     $(BUILD)/charsiu_membw \
     $(BUILD)/rk3588_gemm_test $(BUILD)/rk3588_emit_dump \
     $(BUILD)/rk3588_gemm_bench

#
# AND THE STAMP HAS TO GO STALE NEVER. Nothing in a link line depends on the
# commit, so a pull that changes no source leaves the OLD commit inside a
# binary that is otherwise up to date -- and then it answers --version with a
# confident wrong number, which is worse than not answering. This file changes
# only when the commit does (cmp before write, so an unchanged commit does not
# relink the world), and the binaries that carry the stamp depend on it.
STAMP  := $(BUILD)/.commit

.PHONY: FORCE
FORCE:

$(STAMP): FORCE | $(BUILD)
	@printf '%s\n' '$(CHARSIU_BUILD)' | cmp -s - $@ 2>/dev/null \
		|| printf '%s\n' '$(CHARSIU_BUILD)' > $@

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/emit_dump: tools/emit_dump.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^

$(BUILD)/emit_job: tools/emit_job.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# AND STATICALLY, FOR THE BOARD. tools/cmp_vendor.py needs this emitter and
# the vendor's .rkllm in the same place, and the .rkllm is 1.3 GB on a board
# whose desk has 2.5 GB free -- so the diff runs there, not here.
$(BUILD)/emit_job.aarch64: tools/emit_job.c src/regcmd.c src/job.c | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

# THE OTHER m > 1 PROBE, AND IT HAD NO NATIVE TARGET AT ALL.
#
# npu_gemm_test asks the hardware for the raw int32 accumulator and reads it
# flat; this one takes the requantised int8 output and reads it as a surface,
# and it is the only thing that has ever computed more than one row correctly
# (M = 224 and M = 3136, August). Those two answers have to be comparable in one
# session on one build, and until now this could only be reached through
# `make board`, which cross compiles. A board round asking for it got
# "No such file or directory".
$(BUILD)/charsiu_matmul: tools/charsiu_matmul.c $(SRC) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# WHAT AN mmproj ACTUALLY CONTAINS, against what this reads. Every vision
# tensor name in the tree is a guess until a real file says otherwise, and a
# guess that finds nothing has cost this project a model that answered while
# missing half of itself. This prints the misses by name.
$(BUILD)/charsiu_vision: tools/charsiu_vision.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -o $@ $^ -lm -lpthread

# AN IMAGE CLASSIFIER THROUGH MESA'S TEFLON DELEGATE (charsiu vision). It
# links nothing of TensorFlow Lite or Mesa: both are dlopen()ed from the
# runtime `charsiu pull mobilenet-v1` fetches, so this builds anywhere and a
# board without them gets a sentence, not a loader error.
$(BUILD)/charsiu_classify: tools/charsiu_classify.c src/image.c | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -o $@ $^ -ldl -lm

$(BUILD)/vision_sha: tests/vision_sha.c tools/charsiu_classify.c src/image.c | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -o $@ tests/vision_sha.c src/image.c -ldl -lm

# the stand-in delegate tests/vision_cpu.sh walks the NPU path with
$(BUILD)/vision_shim.so: tests/vision_shim.c | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $^ -ldl

# THE ATTENTION IS HALF THE BOARD'S ENCODE AND 6% OF THE HOST'S, because the
# board's matmuls go to the NPU and the host's do not. Timing it through the
# whole tower on a host is reading the feed forward's noise; this drives the
# one stage, at whatever shape is asked for.
$(BUILD)/vattn_bench: tools/vattn_bench.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -o $@ $^ -lm -lpthread

$(BUILD)/vattn_bench.aarch64: tools/vattn_bench.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -Ithird_party -static -o $@ $^ -lm -lpthread

# CHARSIU_NPU_PACK2 priced on the CPU alone, old pack against new over a whole
# prompt's slices, in plain memory: runs on the desk and, static, on a board
$(BUILD)/pack2_bench: tools/pack2_bench.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/pack2_bench.aarch64: tools/pack2_bench.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm -lpthread

# CLIP IS TWO TOWERS AND ONE SPACE, and the text one is not the language
# model's: causal, pooled at the end of text token, its own BPE.
$(BUILD)/charsiu_clip: tools/charsiu_clip.c src/vision.c src/clip.c src/image.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -o $@ $^ -lm -lpthread

# WHISPER READS ITS OWN CONTAINER, not a gguf: whisper.cpp's format is what
# every model anybody has is in, and it carries the mel filterbank and the
# vocabulary as well as the weights.
$(BUILD)/charsiu_whisper: tools/charsiu_whisper.c src/whisper.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# the CPU decode loop: the oracle every NPU version is diffed against
$(BUILD)/charsiu_run: tools/charsiu_run.c tools/chatcmd.c tools/lineedit.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -o $@ $^ -lm -lpthread

# the conversation's input line and slash menu with no model behind it, for
# tests/slash_menu.py to type at on a pseudo-terminal
$(BUILD)/lineedit_drive: tests/lineedit_drive.c tools/chatcmd.c tools/lineedit.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -o $@ $^ -lm -lpthread

$(BUILD)/charsiu_ppl: tools/charsiu_ppl.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# the int4 step table for a model with none published, made once; llama_load
# runs it (src/aclipcal.c). calib.txt is compiled in, so a board without the
# source tree calibrates on the same bytes as the desk.
$(BUILD)/calib_text.h: tests/corpus/calib.txt | $(BUILD)
	od -An -v -tx1 $< | sed 's/ *\([0-9a-f][0-9a-f]\)/0x\1,/g' > $@

$(BUILD)/charsiu_calibrate: tools/charsiu_calibrate.c $(BUILD)/calib_text.h $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -I$(BUILD) -o $@ tools/charsiu_calibrate.c $(LLM) -lm -lpthread

# static, for a board kit: charsiu_run finds it beside itself
$(BUILD)/charsiu_calibrate.aarch64: tools/charsiu_calibrate.c $(BUILD)/calib_text.h $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -I$(BUILD) -static -o $@ tools/charsiu_calibrate.c $(LLM) -lm -lpthread

# its plumbing with no model, in `make test` (the exactness is host_selfcal.sh)
$(BUILD)/aclip_selfcal: tests/aclip_selfcal.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# IS ONE ROW OF THE int4 MATMUL A PURE FUNCTION OF THAT ROW? memcmp across
# batch width, row index, neighbours, core and grouping, against the m = 1
# decode path. Native for the CPU control on the desk, static for the board.
# Same source list as charsiu_ppl's.
$(BUILD)/npu_rowpure: tools/npu_rowpure.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/npu_rowpure.aarch64: tools/npu_rowpure.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm -lpthread

#
# AND IT WENT STALE THE SAME WAY, IN BOTH SCALAR RULES. The paragraph
# below this one says "a target that is never built is a target that is
# already broken" about exactly this, and then the two charsiu_run_scalar
# rules kept the pre-vision source list anyway -- so tests/neon_control.sh,
# the tree's own control for "a vector kernel that is wrong still produces
# fluent text", has not linked since vision landed and therefore has not run.
# `make test` builds it now, which is the only thing that keeps a list honest.
#
$(BUILD)/charsiu_run_scalar: tools/charsiu_run.c tools/chatcmd.c tools/lineedit.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -DCHARSIU_NO_NEON -o $@ $^ -lm -lpthread

#
# THE SOURCE LIST HAS TO TRACK charsiu_run's. This rule went stale when
# vision landed: it kept the old list, so the board's static binary stopped
# linking (undefined charsiu_vision_open and three more) and nobody noticed,
# because nothing builds it by default. A target that is never built is a
# target that is already broken.
#
$(BUILD)/charsiu_run.aarch64: tools/charsiu_run.c tools/chatcmd.c tools/lineedit.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -Ithird_party -static -o $@ $^ -lm -lpthread

# THE SHAPE PROBE, ON THE BOARD. npu_fp16_test only ever built for the host,
# and the host build is dynamically linked against a glibc the board does not
# have -- so the one tool that can price an fp16 matmul at a CHOSEN shape could
# not be run where the shapes matter. Same caveat as every rule here: this
# source list has to track npu_fp16_test's.
$(BUILD)/npu_fp16_test.aarch64: tools/npu_fp16_test.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm -lpthread

# THE QUALITY INSTRUMENT, ON THE BOARD. charsiu_ppl only ever built for the
# host, so every perplexity and every --top1 in this tree came from the CPU
# path. The board's own quantiser is the one that ships, and scoring it needed
# this target to exist. Same caveat as the rule above: this source list has to
# track charsiu_ppl's.
$(BUILD)/charsiu_ppl.aarch64: tools/charsiu_ppl.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -Ithird_party -static -o $@ $^ -lm -lpthread

# The control: same code with the NEON kernels compiled out, and slower.
#
# SINCE ROUND 372 IT NO LONGER MATCHES THE DEFAULT BUILD, and the invariant
# is written differently rather than quietly dropped. Some vector paths reorder
# arithmetic on purpose and have no scalar twin. So:
#
#   charsiu_run_scalar  ==  charsiu_run with CHARSIU_EXACT_ATTN,
#                           CHARSIU_EXACT_SILU and CHARSIU_EXACT_SOFTMAX set
#
# which is checked on the host and is still a NEON bug detector: every vector
# path that is meant to be bit identical still has to reproduce it.
#
# THIS LIST SAID TWO UNTIL ROUND 414 AND THERE WERE THREE. It was written
# when the reordering paths were the q.k dot product (four lanes) and the
# exponential (a polynomial rather than glibc's), and it did not grow when the
# softmax joined them. tests/neon_control.sh had never set ANY of them, so the
# gap was invisible; the moment it set the two named here, two models still
# differed, and adding CHARSIU_EXACT_SOFTMAX closed both:
#
#   ATTN + SILU             Llama-Q8_0 DIFFERS     Qwen3-Q4_0 DIFFERS
#   ATTN + SILU + GELU      DIFFERS                DIFFERS
#   ATTN + SILU + SOFTMAX   IDENTICAL              IDENTICAL
#
# CHARSIU_EXACT_GELU is NOT in the invariant: that path is meant to be bit
# identical and the regression checks it separately. An invariant that names a
# knob it does not need hides the regression that knob exists to catch.
$(BUILD)/charsiu_run_scalar.aarch64: tools/charsiu_run.c tools/chatcmd.c tools/lineedit.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -Ithird_party -DCHARSIU_NO_NEON -static -o $@ $^ -lm -lpthread

board: $(BUILD)/charsiu_probe.aarch64 $(BUILD)/charsiu_matmul.aarch64 \
       $(BUILD)/charsiu_bench.aarch64 $(BUILD)/charsiu_int4.aarch64 \
       $(BUILD)/charsiu_run.aarch64 $(BUILD)/charsiu_run_scalar.aarch64 \
       $(BUILD)/charsiu_wide.aarch64 $(BUILD)/charsiu_vendor.aarch64 \
       $(BUILD)/charsiu_membw.aarch64 $(BUILD)/charsiu_check.aarch64 \
       $(BUILD)/charsiu_serve.aarch64 $(BUILD)/charsiu_vision.aarch64 \
       $(BUILD)/charsiu_clip.aarch64 $(BUILD)/charsiu_whisper.aarch64 \
       $(BUILD)/vattn_bench.aarch64 $(BUILD)/npu_fp16_test.aarch64

# THE OTHER MODALITIES CROSS COMPILE TOO. `make board` is the target a board
# round reaches for, and a tool that is only in the native build is one that has
# to be rebuilt on the card before it can be asked anything.
$(BUILD)/charsiu_vision.aarch64: tools/charsiu_vision.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -Ithird_party -static -o $@ $^ -lm -lpthread

$(BUILD)/charsiu_clip.aarch64: tools/charsiu_clip.c src/vision.c src/clip.c src/image.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -Ithird_party -static -o $@ $^ -lm -lpthread

$(BUILD)/charsiu_whisper.aarch64: tools/charsiu_whisper.c src/whisper.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm -lpthread

# what the memory controller has left, which is the only question that decides
# whether splitting work across the CPU, the GPU and the NPU can pay
$(BUILD)/charsiu_membw.aarch64: tools/charsiu_membw.c | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lpthread

$(BUILD)/charsiu_membw: tools/charsiu_membw.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lpthread

$(BUILD)/charsiu_probe.aarch64: tools/charsiu_probe.c $(SRC) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^

$(BUILD)/charsiu_matmul.aarch64: tools/charsiu_matmul.c $(SRC) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

$(BUILD)/charsiu_bench.aarch64: tools/charsiu_bench.c $(SRC) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

# AND src/gguf.c, WHICH IS WHERE charsiu_env_flag LIVES. This rule is in
# `board:` and has not linked -- a third instance today of the sentence three
# rules above: a target that is never built is a target that is already broken.
# Nothing in `make test` builds it either, which is why nothing said so.
$(BUILD)/charsiu_int4.aarch64: tools/charsiu_int4.c $(SRC) src/gguf.c | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

$(BUILD)/charsiu_vendor.aarch64: tools/charsiu_vendor.c $(SRC) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -o $@ $^ -lm

$(BUILD)/charsiu_wide.aarch64: tools/charsiu_wide.c $(SRC) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

# The gate charsiu-get calls before it keeps a download. It uses the RUNTIME's
# own gguf parser, so what it accepts cannot drift from what will load.
$(BUILD)/charsiu_check: tools/charsiu_check.c src/gguf.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/charsiu_check.aarch64: tools/charsiu_check.c src/gguf.c | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

# An OpenAI compatible endpoint, so every chat front end that already exists
# works against this board without anyone writing a GUI first.
$(BUILD)/charsiu_serve: tools/charsiu_serve.c src/vision.c src/image.c $(LLM) src/peergone.h | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -o $@ $(filter %.c,$^) -lm -lpthread

$(BUILD)/bench_batch: tools/bench_batch.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/npu_gemm_test: tools/npu_gemm_test.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# The RK3588 emitter and its exactness test. Only the device shim is shared
# with the RK3576 path; job.c's register stream is not RK3588's.
$(BUILD)/rk3588_gemm_test: tools/rk3588_gemm_test.c src/job_rk3588.c src/device.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# The same, static, for the board (run-day-one.sh, steps 1 and 2).
$(BUILD)/rk3588_gemm_test.aarch64: tools/rk3588_gemm_test.c src/job_rk3588.c src/device.c | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

# One matmul job by layout, timed (tools/rk3588_gemm_bench.c). The _sim build
# puts src/npu3588_sim.c where the device was: exact, and its times mean
# nothing; tests/rk3588_gemm_bench_sim.sh runs it in `make test`.
$(BUILD)/rk3588_gemm_bench: tools/rk3588_gemm_bench.c src/job_rk3588.c src/device.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/rk3588_gemm_bench.aarch64: tools/rk3588_gemm_bench.c src/job_rk3588.c src/device.c | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

$(BUILD)/rk3588_gemm_bench_sim: tools/rk3588_gemm_bench.c src/job_rk3588.c src/npu3588_sim.c | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ $^ -lm

# The int4 arm (rk3588_mm.w4) on one matmul: exact against the CPU, and timed
# (tools/rk3588_w4_probe.c). The _sim build is in `make test`
# (tests/rk3588_w4_probe_sim.sh); the .aarch64 one is for the board.
$(BUILD)/rk3588_w4_probe: tools/rk3588_w4_probe.c src/job_rk3588.c src/device.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/rk3588_w4_probe.aarch64: tools/rk3588_w4_probe.c src/job_rk3588.c src/device.c | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

$(BUILD)/rk3588_w4_probe_sim: tools/rk3588_w4_probe.c src/job_rk3588.c src/npu3588_sim.c | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ $^ -lm

# THE RK3588 BOARD KIT: what tools/rk3588_day_one.sh runs, in one directory.
# KIT is outside the tree; the model is not copied (it is large).
KIT ?= $(HOME)/Desktop/charsiu-rk3588-kit
rk3588-kit: $(BUILD)/rk3588_gemm_test.aarch64 $(BUILD)/rk3588_gemm_bench.aarch64 $(BUILD)/charsiu_ppl.aarch64 $(BUILD)/charsiu_run.aarch64 $(BUILD)/argmax_bench.aarch64 $(BUILD)/sample_bench.aarch64
	rm -rf $(KIT) && mkdir -p $(KIT)
	cp $(BUILD)/rk3588_gemm_test.aarch64 $(KIT)/rk3588_gemm_test
	cp $(BUILD)/rk3588_gemm_bench.aarch64 $(KIT)/rk3588_gemm_bench
	cp tools/rk3588_bench_sweep.sh $(KIT)/run-bench-sweep.sh
	cp tools/rk3588_decode_ab.sh $(KIT)/run-decode-ab.sh
	cp tools/rk3588_decode_bench.sh $(KIT)/run-decode-bench.sh
	cp tools/rk3588_prompt_ab.sh $(KIT)/run-prompt-ab.sh
	cp tools/rk3588_spec_ab.sh $(KIT)/run-spec-ab.sh
	cp $(BUILD)/charsiu_ppl.aarch64 $(KIT)/charsiu_ppl
	cp $(BUILD)/charsiu_run.aarch64 $(KIT)/charsiu_run
	cp $(BUILD)/argmax_bench.aarch64 $(KIT)/argmax_bench
	cp $(BUILD)/sample_bench.aarch64 $(KIT)/sample_bench
	cp scripts/charsiu-doctor scripts/charsiu-lib.sh tests/corpus/long.txt $(KIT)/
	cp tools/rk3588_day_one.sh $(KIT)/run-day-one.sh
	chmod 755 $(KIT)/run-day-one.sh $(KIT)/run-bench-sweep.sh $(KIT)/run-decode-ab.sh \
		$(KIT)/run-decode-bench.sh $(KIT)/run-prompt-ab.sh $(KIT)/run-spec-ab.sh \
		$(KIT)/charsiu-doctor
	cd $(KIT) && sha256sum rk3588_gemm_test rk3588_gemm_bench charsiu_ppl charsiu_run argmax_bench sample_bench \
		charsiu-doctor charsiu-lib.sh long.txt run-day-one.sh \
		run-bench-sweep.sh run-decode-ab.sh run-decode-bench.sh run-prompt-ab.sh \
		run-spec-ab.sh > SHA256SUMS

# The int4 arm's first board contact (tools/rk3588_w4_probe.sh), in one
# directory: the probe, the int8 bench it is priced against, the script.
W4KIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-w4
rk3588-w4-kit: $(BUILD)/rk3588_w4_probe.aarch64 $(BUILD)/rk3588_gemm_bench.aarch64
	rm -rf $(W4KIT) && mkdir -p $(W4KIT)
	cp $(BUILD)/rk3588_w4_probe.aarch64 $(W4KIT)/rk3588_w4_probe
	cp $(BUILD)/rk3588_gemm_bench.aarch64 $(W4KIT)/rk3588_gemm_bench
	cp tools/rk3588_w4_probe.sh $(W4KIT)/run-w4-probe.sh
	chmod 755 $(W4KIT)/run-w4-probe.sh
	cd $(W4KIT) && sha256sum rk3588_w4_probe rk3588_gemm_bench run-w4-probe.sh > SHA256SUMS

# W4A8 decode (CHARSIU_NPU3588_W4) against w8a8 on the TaishanPi 4M
# (tools/rk3588_w4_ab.sh), in one directory: the two binaries, the script,
# long.txt, the chat-quality check and the two Qwen3 Q8_0 step tables. The
# models are not copied.
W4ABKIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-w4ab
ACLIP_DIR ?= $(HOME)/Desktop/charsiu-wf/r76-ship-data/release-aclip-1
rk3588-w4ab-kit: $(BUILD)/charsiu_run.aarch64 $(BUILD)/charsiu_ppl.aarch64
	rm -rf $(W4ABKIT) && mkdir -p $(W4ABKIT)
	cp $(BUILD)/charsiu_run.aarch64 $(W4ABKIT)/charsiu_run
	cp $(BUILD)/charsiu_ppl.aarch64 $(W4ABKIT)/charsiu_ppl
	cp tools/rk3588_w4_ab.sh $(W4ABKIT)/run-w4-ab.sh
	cp tests/corpus/long.txt tests/chat_quality.sh tests/chat_quality.py tests/chat_quality.txt $(W4ABKIT)/
	cp $(ACLIP_DIR)/Qwen3-0.6B-Q8_0.gguf.aclip $(ACLIP_DIR)/Qwen3-1.7B-Q8_0.gguf.aclip $(W4ABKIT)/
	chmod 755 $(W4ABKIT)/run-w4-ab.sh
	cd $(W4ABKIT) && sha256sum charsiu_run charsiu_ppl run-w4-ab.sh long.txt chat_quality.sh \
		chat_quality.py chat_quality.txt Qwen3-0.6B-Q8_0.gguf.aclip Qwen3-1.7B-Q8_0.gguf.aclip \
		> SHA256SUMS

# THE ZOO SWEEP, for either board: the installed charsiu's defaults on every
# family in the zoo, download included (tools/zoo_sweep.sh says what it
# measures). No binaries: it measures what is installed.
ZOOKIT ?= $(BUILD)/zoo-kit
zoo-kit:
	rm -rf $(ZOOKIT) && mkdir -p $(ZOOKIT)
	cp tools/zoo_sweep.sh $(ZOOKIT)/run-zoo-sweep.sh
	cp tests/chat_quality.sh tests/chat_quality.py tests/chat_quality.txt tests/corpus/long.txt $(ZOOKIT)/
	chmod 755 $(ZOOKIT)/run-zoo-sweep.sh $(ZOOKIT)/chat_quality.sh
	cd $(ZOOKIT) && sha256sum run-zoo-sweep.sh chat_quality.sh chat_quality.py chat_quality.txt long.txt > SHA256SUMS

# Qwen3-4B W4A8 (and w8a8 if it fits) on the TaishanPi 4M, for the
# same-model table against open_rknpu2_lm_infer (docs/rk3588-notes.md#qwen3-4b-against-open_rknpu2_lm_infer).
# The table, the two prompts and wiki.test.raw come from Q4B_DATA / WIKITEXT,
# not from git.
Q4BKIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-q4b
Q4B_DATA ?= $(HOME)/Desktop/charsiu-wf/q4b-data
WIKITEXT ?= $(HOME)/Desktop/charsiu-models-src/wikitext-2-raw/wikitext-2-raw/wiki.test.raw
rk3588-q4b-kit: $(BUILD)/charsiu_run.aarch64 $(BUILD)/charsiu_ppl.aarch64
	rm -rf $(Q4BKIT) && mkdir -p $(Q4BKIT)
	cp $(BUILD)/charsiu_run.aarch64 $(Q4BKIT)/charsiu_run
	cp $(BUILD)/charsiu_ppl.aarch64 $(Q4BKIT)/charsiu_ppl
	cp tools/rk3588_q4b.sh $(Q4BKIT)/run-q4b.sh
	cp tests/corpus/long.txt tests/chat_quality.sh tests/chat_quality.py tests/chat_quality.txt $(Q4BKIT)/
	cp $(Q4B_DATA)/Qwen3-4B-Q8_0.gguf.aclip $(Q4B_DATA)/prompts/p512.txt $(Q4B_DATA)/prompts/p3800.txt $(WIKITEXT) $(Q4BKIT)/
	chmod 755 $(Q4BKIT)/run-q4b.sh
	cd $(Q4BKIT) && sha256sum charsiu_run charsiu_ppl run-q4b.sh long.txt chat_quality.sh \
		chat_quality.py chat_quality.txt Qwen3-4B-Q8_0.gguf.aclip p512.txt p3800.txt wiki.test.raw \
		> SHA256SUMS

# Qwen3-4B decode budget on the TaishanPi 4M (tools/rk3588_decode4b_probe.sh):
# the new charsiu_run, the decode attention bench and the CPU read bandwidth;
# the prompts and the step table come from the r503 kit on the board.
D4BKIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-decode4b
rk3588-decode4b-kit: $(BUILD)/charsiu_run.aarch64 $(BUILD)/dattn_bench.aarch64 $(BUILD)/charsiu_membw.aarch64
	rm -rf $(D4BKIT) && mkdir -p $(D4BKIT)
	cp $(BUILD)/charsiu_run.aarch64 $(D4BKIT)/charsiu_run
	cp $(BUILD)/dattn_bench.aarch64 $(D4BKIT)/dattn_bench
	cp $(BUILD)/charsiu_membw.aarch64 $(D4BKIT)/charsiu_membw
	cp tools/rk3588_decode4b_probe.sh $(D4BKIT)/run-decode4b.sh
	chmod 755 $(D4BKIT)/run-decode4b.sh
	cd $(D4BKIT) && sha256sum charsiu_run dattn_bench charsiu_membw run-decode4b.sh > SHA256SUMS

# the second probe (tools/rk3588_decode4b_probe2.sh): the split decode
# attention and the pooled decode sums; only charsiu_run and the script
# confirm the NPU decode attention default (tools/rk3588_dattn_confirm.sh)
CONFKIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-dattnconfirm
rk3588-dattnconfirm-kit: $(BUILD)/charsiu_run.aarch64
	rm -rf $(CONFKIT) && mkdir -p $(CONFKIT)
	cp $(BUILD)/charsiu_run.aarch64 $(CONFKIT)/charsiu_run
	cp tools/rk3588_dattn_confirm.sh $(CONFKIT)/run-dattn-confirm.sh
	chmod 755 $(CONFKIT)/run-dattn-confirm.sh
	cd $(CONFKIT) && sha256sum charsiu_run run-dattn-confirm.sh > SHA256SUMS

# where a prompt's projection time goes (tools/rk3588_prompt_split.sh)
SPLITKIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-promptsplit
rk3588-promptsplit-kit: $(BUILD)/charsiu_run.aarch64
	rm -rf $(SPLITKIT) && mkdir -p $(SPLITKIT)
	cp $(BUILD)/charsiu_run.aarch64 $(SPLITKIT)/charsiu_run
	cp tools/rk3588_prompt_split.sh $(SPLITKIT)/run-prompt-split.sh
	chmod 755 $(SPLITKIT)/run-prompt-split.sh
	cd $(SPLITKIT) && sha256sum charsiu_run run-prompt-split.sh > SHA256SUMS

# the gate for all-NPU decode attention (tools/rk3588_dattn_gate.sh): decode
# against context, ppl past a prompt and chat quality on three Qwen3 sizes
GATEKIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-dattngate
W4AB_KIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-w4ab
rk3588-dattngate-kit: $(BUILD)/charsiu_run.aarch64 $(BUILD)/charsiu_ppl.aarch64
	rm -rf $(GATEKIT) && mkdir -p $(GATEKIT)
	cp $(BUILD)/charsiu_run.aarch64 $(GATEKIT)/charsiu_run
	cp $(BUILD)/charsiu_ppl.aarch64 $(GATEKIT)/charsiu_ppl
	cp tests/chat_quality.sh tests/chat_quality.py tests/chat_quality.txt $(GATEKIT)/
	cp $(W4AB_KIT)/Qwen3-0.6B-Q8_0.gguf.aclip $(W4AB_KIT)/Qwen3-1.7B-Q8_0.gguf.aclip $(GATEKIT)/
	cp tools/rk3588_dattn_gate.sh $(GATEKIT)/run-dattn-gate.sh
	chmod 755 $(GATEKIT)/run-dattn-gate.sh
	cd $(GATEKIT) && sha256sum charsiu_run charsiu_ppl chat_quality.sh chat_quality.py \
		chat_quality.txt Qwen3-0.6B-Q8_0.gguf.aclip Qwen3-1.7B-Q8_0.gguf.aclip \
		run-dattn-gate.sh > SHA256SUMS

# all-NPU decode attention with 1024-position blocks and the cache-line mirror
# append (tools/rk3588_dattn_kb_probe.sh); only charsiu_run and the script
DKBKIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-dattnkb
rk3588-dattnkb-kit: $(BUILD)/charsiu_run.aarch64
	rm -rf $(DKBKIT) && mkdir -p $(DKBKIT)
	cp $(BUILD)/charsiu_run.aarch64 $(DKBKIT)/charsiu_run
	cp tools/rk3588_dattn_kb_probe.sh $(DKBKIT)/run-dattn-kb.sh
	chmod 755 $(DKBKIT)/run-dattn-kb.sh
	cd $(DKBKIT) && sha256sum charsiu_run run-dattn-kb.sh > SHA256SUMS

# the Qwen3-4B prompt probe (tools/rk3588_prompt4b_probe.sh): int4 jobs past
# 128 rows on the silicon, then the prompt at 128 tokens a job and with the
# long-prompt NPU attention from 512 and 256 positions
P4BKIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-prompt4b
rk3588-prompt4b-kit: $(BUILD)/charsiu_run.aarch64 $(BUILD)/charsiu_ppl.aarch64 $(BUILD)/rk3588_w4_probe.aarch64
	rm -rf $(P4BKIT) && mkdir -p $(P4BKIT)
	cp $(BUILD)/charsiu_run.aarch64 $(P4BKIT)/charsiu_run
	cp $(BUILD)/charsiu_ppl.aarch64 $(P4BKIT)/charsiu_ppl
	cp $(BUILD)/rk3588_w4_probe.aarch64 $(P4BKIT)/rk3588_w4_probe
	cp tools/rk3588_prompt4b_probe.sh $(P4BKIT)/run-prompt4b.sh
	chmod 755 $(P4BKIT)/run-prompt4b.sh
	cd $(P4BKIT) && sha256sum charsiu_run charsiu_ppl rk3588_w4_probe run-prompt4b.sh > SHA256SUMS

D4B2KIT ?= $(HOME)/Desktop/charsiu-rk3588-kit-decode4b2
rk3588-decode4b2-kit: $(BUILD)/charsiu_run.aarch64
	rm -rf $(D4B2KIT) && mkdir -p $(D4B2KIT)
	cp $(BUILD)/charsiu_run.aarch64 $(D4B2KIT)/charsiu_run
	cp tools/rk3588_decode4b_probe2.sh $(D4B2KIT)/run-decode4b2.sh
	chmod 755 $(D4B2KIT)/run-decode4b2.sh
	cd $(D4B2KIT) && sha256sum charsiu_run run-decode4b2.sh > SHA256SUMS

# THE ACCURACY KIT: tests/eval_suite.sh, its corpora and a static
# charsiu_ppl, for either board. The reference is made on the desk
# (tests/eval_suite.sh ref ...) and REFDIR is copied in beside them, so the
# board scores itself against the same files; the model is not copied.
EVALKIT ?= $(HOME)/Desktop/charsiu-eval-kit
REFDIR ?=
eval-kit: $(BUILD)/charsiu_ppl.aarch64
	rm -rf $(EVALKIT) && mkdir -p $(EVALKIT)/build $(EVALKIT)/tests/corpus
	cp $(BUILD)/charsiu_ppl.aarch64 $(EVALKIT)/build/charsiu_ppl
	cp tests/eval_suite.sh $(EVALKIT)/tests/
	cp tests/corpus/long.txt tests/corpus/long2.txt tests/corpus/eval-manual.txt \
		tests/corpus/eval-code.txt tests/corpus/eval-zh.txt tests/corpus/eval-qa.txt \
		$(EVALKIT)/tests/corpus/
	if [ -n "$(REFDIR)" ]; then mkdir -p $(EVALKIT)/ref && \
		cp $(REFDIR)/MANIFEST $(REFDIR)/*.ref $(REFDIR)/qa.txt $(EVALKIT)/ref/; fi
	cd $(EVALKIT) && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS

# The RK3588 stream as text, one write a line, for diffing against another
# encoder (tools/rk3588_rku_diff.sh). Links no device.
$(BUILD)/rk3588_emit_dump: tools/rk3588_emit_dump.c src/job_rk3588.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# The SoC guard on fake sysfs trees: charsiu_open only on an rk3576,
# charsiu_open_rk3588 only on an rk3588.
# the memory budget's arithmetic and knobs (src/membudget.c), no model
$(BUILD)/mem_budget: tests/mem_budget.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/sched_unit: tests/sched_unit.c src/sched.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/sched_unit.c -lm

$(BUILD)/sched_pool: tests/sched_pool.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/sched_r88: tests/sched_r88.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ $^ -lm -lpthread

$(BUILD)/soc_guard: tests/soc_guard.c src/device.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^

$(BUILD)/npu_lock: tests/npu_lock.c src/device.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^

# the device layer's own counters (CHARSIU_DEV_STATS), against /dev/null
$(BUILD)/dev_stats: tests/dev_stats.c src/device.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^

# The int32 arm's host half: its layouts against rocket-userspace's, and a
# simulated NPU through the tiles, exact against the CPU.
$(BUILD)/rk3588_i32_host: tests/rk3588_i32_host.c src/job_rk3588.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# The int8 arm at the board test's shapes: CNA_DMA_CON2 against Mesa's, and
# the CNA's read modelled from the stream, exact against the CPU.
$(BUILD)/rk3588_int8_host: tests/rk3588_int8_host.c src/job_rk3588.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# ent_pack's group packer against the reference weight packer, byte for byte
$(BUILD)/rk3588_pack_group: tests/rk3588_pack_group.c src/job_rk3588.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/rk3588_f16_host: tests/rk3588_f16_host.c src/job_rk3588.c src/npu3588_sim.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# charsiu_act_q1's vector form against the scalar loop it replaced
$(BUILD)/act_q1_neon: tests/act_q1_neon.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# gguf_open refuses shapes and offsets whose sizes wrap 64 bits
$(BUILD)/gguf_bounds: tests/gguf_bounds.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# llama_load refuses tensors that disagree with the file's shape keys
$(BUILD)/llama_shapes: tests/llama_shapes.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# gguf_row_f32's NEON Q8_0 / Q4_0 rows against the scalar arithmetic
$(BUILD)/row_f32_neon: tests/row_f32_neon.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# npu_tensor_build's int8 vector quantiser against its scalar loop
$(BUILD)/quant8_neon: tests/quant8_neon.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# charsiu_act_blocks (the CPU path's blocks of 32) against its scalar loop.
$(BUILD)/act_blocks_neon: tests/act_blocks_neon.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# The SDOT q4_0/q8_0 matvec against the scalar expression, bit for bit; also
# `--bench R K N` for the kernel A/B (CHARSIU_CPU_SDOT=0 and =1).
$(BUILD)/sdot_exact: tests/sdot_exact.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/sdot_exact.aarch64: tests/sdot_exact.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm -lpthread

# THE REPACKED CPU KERNELS (src/cpukern.c) against the scalar reference, both
# layouts, odd row counts, ragged ranges and widths of a partial header.
$(BUILD)/cpukern_exact: tests/cpukern_exact.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/cpukern_exact.aarch64: tests/cpukern_exact.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm -lpthread

# ...and their speed, one thread, in the cache and out of it. -DBENCH_GGML adds
# llama.cpp's gemv kernels beside them (tools/cpu_ci_bench.sh links that).
$(BUILD)/cpukern_bench.aarch64: tools/cpukern_bench.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm -lpthread

# THE RK3588 BACKEND ON THE DESK. Both are built with CHARSIU_RK3588_SIM, which
# puts src/npu3588_sim.c behind the backend in place of the device: the emitted
# register stream is executed against the buffer contents. The production
# binaries have no simulator in them. npu3588_host is the per-projection proof
# (in `make test`); charsiu_ppl_r88sim is the end to end one, run by hand:
#   CHARSIU_SOC=rk3588 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 build/charsiu_ppl_r88sim M T -n 64
# against the same binary with CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1.
$(BUILD)/npu3588_host: tests/npu3588_host.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ $^ -lm -lpthread

# the int4 arm (CHARSIU_NPU3588_W4) against the CPU W4A8 reference, in `make test`
$(BUILD)/r88_w4_pick: tests/r88_w4_pick.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# the outlier split's codes recomputed from the gguf once the memory budget
# has freed t->q: every code of every column equal to the build's
$(BUILD)/osplit_release: tests/osplit_release.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/npu3588_w4_host: tests/npu3588_w4_host.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ $^ -lm -lpthread

# the CPU share's int4 row kernels alone; includes src/npu3588.c, so the list
# without it, and the simulator's define because that file's sim half is static
$(BUILD)/w4_rows: tests/w4_rows.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Wno-unused-function -DCHARSIU_RK3588_SIM -o $@ tests/w4_rows.c \
		src/npu3588_sim.c $(filter-out src/npu3588.c,$(LLM)) -lm -lpthread

$(BUILD)/charsiu_ppl_r88sim: tools/charsiu_ppl.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ $^ -lm -lpthread

# the long-prompt attention (CHARSIU_NPU3588_LATTN) against a double reference
$(BUILD)/lattn_host: tests/lattn_host.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ $^ -lm -lpthread

# the softmax and the sum alone, r503's against r504's, by hand
$(BUILD)/lattn_soft_bench: tools/lattn_soft_bench.c src/npu3588.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ tools/lattn_soft_bench.c src/npu3588_sim.c \
		$(filter-out src/npu3588.c,$(LLM)) -lm -lpthread

# the same arm timed by stage at a model's shape, by hand (tools/lattn_bench.c)
$(BUILD)/lattn_bench: tools/lattn_bench.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK3588_SIM -o $@ $^ -lm -lpthread

# charsiu_run on the simulator, by hand: the text of a run (speculation on the
# rk3588 backend, CHARSIU_NPU3588_SPEC) against the same binary's plain run.
$(BUILD)/charsiu_run_r88sim: tools/charsiu_run.c tools/chatcmd.c tools/lineedit.c src/vision.c src/image.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -DCHARSIU_RK3588_SIM -o $@ $^ -lm -lpthread

# charsiu_serve on either simulator, by hand, for tests/serve_prompt.py
$(BUILD)/charsiu_serve_r88sim: tools/charsiu_serve.c src/vision.c src/image.c src/npu3588_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -DCHARSIU_RK3588_SIM -o $@ $^ -lm -lpthread
$(BUILD)/charsiu_serve_r356sim: tools/charsiu_serve.c src/vision.c src/image.c src/npu356x_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -Ithird_party -DCHARSIU_RK356X_SIM -o $@ $^ -lm -lpthread

# NO $(LLM). This one links nothing: it is the two arms of one loop lifted
# out of npudev.c so a rewrite of them can be proved identical without a
# model, a device, or a board that has to boot first.
$(BUILD)/npu_qpack_test: tools/npu_qpack_test.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< -lm

$(BUILD)/npu_prep_cost: tools/npu_prep_cost.c src/device.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/npu_job_cost: tools/npu_job_cost.c src/device.c src/job.c src/regcmd.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/charsiu_shapes: tools/charsiu_shapes.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/npu_out_fmt: tools/npu_out_fmt.c src/device.c src/job.c src/regcmd.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/npu_fence_scan: tools/npu_fence_scan.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/npu_slice_test: tools/npu_slice_test.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/npu_fp16_test: tools/npu_fp16_test.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/npu_mixed_test: tools/npu_mixed_test.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/out16_bound: tools/out16_bound.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/acc_index_check: tools/acc_index_check.c $(SRC) | $(BUILD)
	$(CROSS)$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/bench_gather: tools/bench_gather.c $(SRC) | $(BUILD)
	$(CROSS)$(CC) $(CFLAGS) -o $@ $^ -lm

# AND THE BOARD BUILD, because this tool's OWN HEADER says the host cannot
# answer its question -- "the host is aarch64 with caches that dwarf the
# board's ... the ratio is the thing to carry". It had a host rule only, and
# no board log mentions it, so the one instrument written for the largest line
# in the prefill had never been run where the argument lives.
$(BUILD)/bench_gather.aarch64: tools/bench_gather.c $(SRC) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm

$(BUILD)/tokenizer_roundtrip: tools/tokenizer_roundtrip.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/charsiu_serve.aarch64: tools/charsiu_serve.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -Ithird_party -static -o $@ $^ -lm -lpthread

$(BUILD)/path_names: tests/path_names.c src/pathname.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $<

$(BUILD)/path_names_win: tests/path_names.c src/pathname.h | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_BACKSLASH_PATHS -o $@ $<

test: $(BUILD)/path_names $(BUILD)/path_names_win $(BUILD)/charsiu_classify $(BUILD)/vision_shim.so $(BUILD)/vision_sha $(BUILD)/pack_int4 $(BUILD)/reuse_key $(BUILD)/argmax_fused $(BUILD)/sample_fast $(BUILD)/spec_sample $(BUILD)/overlap_guard $(BUILD)/cpu_hold $(BUILD)/pack_stride $(BUILD)/even_ks $(BUILD)/pack_f16w $(BUILD)/pack_w8 $(BUILD)/patch_waddr $(BUILD)/softmax_half $(BUILD)/pack_f16run $(BUILD)/sentinel $(BUILD)/coef_scales $(BUILD)/fp16_plan $(BUILD)/fp16_regrow $(BUILD)/fp16_regrow_fuzz $(BUILD)/pack_groups $(BUILD)/pack2 $(BUILD)/axpy8 $(BUILD)/attn_two_thresholds $(BUILD)/dattn_exact $(BUILD)/attn_tile $(BUILD)/acc_index_check $(BUILD)/vattn_bench $(BUILD)/charsiu_run_scalar $(BUILD)/soc_guard $(BUILD)/rk3588_i32_host $(BUILD)/rk3588_int8_host $(BUILD)/rk3588_pack_group $(BUILD)/rk3588_f16_host $(BUILD)/npu3588_host $(BUILD)/lattn_host $(BUILD)/npu3588_w4_host $(BUILD)/w4_rows $(BUILD)/r88_w4_pick $(BUILD)/rk3588_gemm_bench_sim $(BUILD)/rk3588_w4_probe_sim $(BUILD)/act_q1_neon $(BUILD)/quant8_neon $(BUILD)/row_f32_neon $(BUILD)/gguf_bounds $(BUILD)/llama_shapes $(BUILD)/sdot_exact $(BUILD)/act_blocks_neon $(BUILD)/lineedit_drive $(BUILD)/charsiu_run $(BUILD)/charsiu_serve $(BUILD)/peer_gone $(BUILD)/npu_lock $(BUILD)/dev_stats $(BUILD)/aclip_selfcal $(BUILD)/charsiu_calibrate $(BUILD)/mem_budget $(BUILD)/osplit_release $(BUILD)/cpu_rows_pool $(BUILD)/cache_prune $(BUILD)/wcache_remap $(BUILD)/tower_int8 $(BUILD)/pk_cache $(BUILD)/sched_unit $(BUILD)/sched_pool $(BUILD)/sched_r88 $(BUILD)/exact8_tiles $(BUILD)/npu356x_host $(BUILD)/cpukern_exact $(BUILD)/k_quants $(BUILD)/vision_rows
#
# THE WIDTH LAW, WHICH NOTHING RAN. tools/acc_index_check.c says of itself
# that it ASSERTS the law rather than only printing it, and that it is the
# check that should have existed before the first board round -- and it was
# built by `all` and invoked by no target, so four rounds' worth of proof sat
# in a binary nobody executed. 0.14 s.
#
	./$(BUILD)/acc_index_check >/dev/null
	./$(BUILD)/pack_int4
	./$(BUILD)/reuse_key
	./$(BUILD)/argmax_fused
	./$(BUILD)/sample_fast
	./$(BUILD)/spec_sample
	./$(BUILD)/overlap_guard
	./$(BUILD)/cpu_hold
	./$(BUILD)/pack_stride
	CHARSIU_NPU_PLAIN=1 ./$(BUILD)/pack_stride
	./$(BUILD)/even_ks
	./$(BUILD)/pack_f16w
	./$(BUILD)/pack_w8
	./$(BUILD)/patch_waddr
	./$(BUILD)/softmax_half
	./$(BUILD)/pack_f16run
	./$(BUILD)/sentinel
	./$(BUILD)/cpu_rows_pool
	./$(BUILD)/cache_prune
	./$(BUILD)/wcache_remap
	./$(BUILD)/tower_int8
	./$(BUILD)/k_quants
	CHARSIU_THREADS=1 ./$(BUILD)/vision_rows
	CHARSIU_THREADS=4 ./$(BUILD)/vision_rows
	CHARSIU_THREADS=4 CHARSIU_CPU_SDOT=0 ./$(BUILD)/vision_rows
	CHARSIU_THREADS=4 CHARSIU_CPU_REPACK=0 ./$(BUILD)/vision_rows
	CHARSIU_THREADS=4 CHARSIU_NO_QACT=1 ./$(BUILD)/vision_rows
	./$(BUILD)/pk_cache
	./$(BUILD)/peer_gone
	./$(BUILD)/coef_scales
	./$(BUILD)/fp16_plan
	./$(BUILD)/fp16_regrow
	./$(BUILD)/fp16_regrow_fuzz
	./$(BUILD)/pack_groups
	./$(BUILD)/exact8_tiles
	CHARSIU_NPU_MTILE=1 ./$(BUILD)/exact8_tiles
	CHARSIU_NPU_NSPLIT=0 ./$(BUILD)/exact8_tiles
	CHARSIU_NPU_ASPLIT=0 ./$(BUILD)/exact8_tiles
	CHARSIU_NPU_EX8_FAST=1 ./$(BUILD)/exact8_tiles
	CHARSIU_NPU_EX8_FAST=1 CHARSIU_NPU_MTILE=1 ./$(BUILD)/exact8_tiles
	CHARSIU_NPU_BIN_CLEAN=1 ./$(BUILD)/exact8_tiles
	CHARSIU_NPU_EX8_TAIL=0 ./$(BUILD)/exact8_tiles
	CHARSIU_NPU_EX8_FAST=0 ./$(BUILD)/exact8_tiles
	CHARSIU_NPU_EX8_FAST=1 CHARSIU_NPU_EX8_TAIL=1 CHARSIU_NPU_BIN_CLEAN=1 ./$(BUILD)/exact8_tiles
	./$(BUILD)/pack2
	./$(BUILD)/axpy8
	./$(BUILD)/attn_two_thresholds
	./$(BUILD)/dattn_exact
	./$(BUILD)/attn_tile
	./$(BUILD)/soc_guard
	./$(BUILD)/npu_lock
	./$(BUILD)/dev_stats
	./$(BUILD)/aclip_selfcal
	./$(BUILD)/mem_budget
	CHARSIU_MEM_AVAIL_MB=1 ./$(BUILD)/mem_budget
#
# CHARSIU_SCHED (src/sched.h): the topology from fake sysfs trees, the chunk
# rule on a simulated big.LITTLE pool, the CPU share controller against
# synthetic cores; the real pool's coverage under the fixed and the adaptive
# split with three CPUs emulated three times slower; and the RK3588 CPU share
# searched and frozen over 640 simulated decode calls on three emulated
# boards, every output held to the CPU reference bit for bit. Then the pool
# at twelve threads on the desk's six CPUs, with the entered fan in and
# without (every item once, as threads get descheduled mid-job), and the
# thread count capped at the fast cluster on a fake big.LITTLE sysfs.
#
	./$(BUILD)/sched_unit
	CHARSIU_SCHED_SLOW=0-2:3 ./$(BUILD)/sched_pool 4 100
	CHARSIU_SCHED=1 CHARSIU_SCHED_SLOW=0-2:3 ./$(BUILD)/sched_pool 4 100
	./$(BUILD)/sched_pool 12 50
	CHARSIU_POOL_JOIN=0 ./$(BUILD)/sched_pool 12 50
	./tests/sched_cap.sh $(BUILD)/sched_pool
	./$(BUILD)/sched_r88
	./$(BUILD)/charsiu_calibrate --print-text | cmp - tests/corpus/calib.txt
	./$(BUILD)/rk3588_i32_host
	./$(BUILD)/rk3588_int8_host
	./$(BUILD)/rk3588_pack_group
	./$(BUILD)/rk3588_f16_host
	./$(BUILD)/act_q1_neon
	./$(BUILD)/quant8_neon
	./$(BUILD)/row_f32_neon
	./$(BUILD)/gguf_bounds
	./$(BUILD)/llama_shapes 2>/dev/null
	./$(BUILD)/act_blocks_neon
	./$(BUILD)/sdot_exact
	CHARSIU_CPU_SDOT=0 ./$(BUILD)/sdot_exact
	./$(BUILD)/cpukern_exact
	CHARSIU_CPU_SDOT=0 ./$(BUILD)/cpukern_exact
	CHARSIU_CPU_INORDER=1 ./$(BUILD)/cpukern_exact
	./$(BUILD)/npu3588_host
	./$(BUILD)/npu356x_host 2>/dev/null
	CHARSIU_NPU3588_NEON=0 ./$(BUILD)/npu3588_host
	./$(BUILD)/lattn_host
	CHARSIU_NPU3588_FUSE_DEQ=0 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_DATA_REUSE=0 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_SIZED=0 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_CPU_FRAC=0 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_CPU_FRAC=0.5 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_CPU_EARLY=0 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_CPU_EARLY=1 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_CPU_EARLY=1 CHARSIU_NPU3588_CPU_FRAC=0.8 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_CORE_SUMS=0 ./$(BUILD)/npu3588_host
	CHARSIU_NPU3588_CPU_FRAC=0.3 CHARSIU_NPU3588_CPU_FRAC_HEAD=1 CHARSIU_NPU3588_CPU_SDOT=0 ./$(BUILD)/npu3588_host
	./$(BUILD)/osplit_release
	./$(BUILD)/w4_rows
	./$(BUILD)/path_names
	./$(BUILD)/path_names_win
	./$(BUILD)/npu3588_w4_host
	@# an item at a time, the control of W4_PAIR
	CHARSIU_NPU3588_W4_PAIR=0 ./$(BUILD)/npu3588_w4_host
	CHARSIU_NPU3588_CHAIN=0 ./$(BUILD)/npu3588_w4_host
	CHARSIU_NPU3588_CHAIN=2 CHARSIU_NPU3588_CHAIN_MAX=4 ./$(BUILD)/npu3588_w4_host
	CHARSIU_NPU3588_CORE_SUMS=0 ./$(BUILD)/npu3588_w4_host
	CHARSIU_NPU3588_FUSE=0 ./$(BUILD)/npu3588_w4_host
	./$(BUILD)/r88_w4_pick
	CHARSIU_NPU3588_PACK_REF=1 CHARSIU_NPU3588_CPU_SDOT=0 CHARSIU_NPU3588_NEON=0 ./$(BUILD)/npu3588_w4_host
	./tests/rk3588_gemm_bench_sim.sh ./$(BUILD)/rk3588_gemm_bench_sim
	./tests/rk3588_w4_probe_sim.sh ./$(BUILD)/rk3588_w4_probe_sim
	./tests/corpus_fixed.sh
	./tests/probe_list.sh
	./tests/arch_list.sh
#
# TWO MORE CHECKERS THAT NEEDED NEITHER A BOARD NOR A MODEL AND THAT NOTHING
# RAN. verify_selftest.sh asks whether every phase of board_verify.sh can run
# alone, and whether anything still pins the K slice width that the product
# now chooses -- the second of those already shipped a wrong answer once, a
# round reporting nine of nine models correct in a configuration that had
# stopped being the one that ships. vattn_edges.sh puts the fused vision
# attention against the exact one at the ragged shapes vision_cross never
# reaches. Both were installed to the board and invoked by no target: 1.1 s
# and 0.2 s. Watched failing, the second on a stub that reports 3.10e-02.
#
	./tests/verify_selftest.sh
	./tests/vattn_edges.sh $(BUILD)/vattn_bench
	./tests/version_all.sh $(BUILD)
	./$(BUILD)/vision_sha
	./tests/vision_cpu.sh $(BUILD)
	sh ./tests/get_models.sh
	sh ./tests/get_mirror.sh
	./tests/tui_plain.sh
	python3 -P tests/slash_menu.py $(BUILD)
	./tests/update_check.sh
	./tests/update_channels.sh
	./tests/host_checks.sh
	sh ./tests/serve_writes.sh
	python3 -P tests/serve_prompt.py $(BUILD)/charsiu_serve
	python3 -P tests/run_bos.py $(BUILD)/charsiu_run
	python3 -P tests/serve_start.py $(BUILD)/charsiu_serve $(BUILD)/charsiu_run
	python3 -P tests/serve_http.py $(BUILD)/charsiu_serve
	python3 -P tests/serve_images.py $(BUILD)/charsiu_serve $(BUILD)/charsiu_run
	./tests/doctor_fake_root.sh
	./tests/rk356x_user.sh
	./tests/serve_env.sh
	sh ./tests/installed_config.sh
	./tests/profile_hint.sh
#
# A HOMOGLYPH IN AN IDENTIFIER IS ALWAYS A BUG. npuquant.c declared
# `double best<CYRILLIC IE> = -1.0` and used it three more times with the same
# spelling, so it built, ran, was correct, and `grep beste` found nothing. The
# checker parses comments and strings rather than grepping around them,
# because a non-ASCII character in either of those is usually data that has to
# stay -- the SentencePiece meta-space, a model's own garbled output.
#
	python3 -P tools/check_ascii.py --self-test
	python3 -P tools/check_ascii.py
#
# THE PACK CHECKED AGAINST ITS OWN RULES. the old provenance notes (git history)
# specified "every perplexity must name a file whose md5 appears in the
# reproduction section" on 09-11 and nobody implemented it. Run for the first
# time on 09-12 it failed at once: both corpora were scored by every
# perplexity in the pack and NEITHER md5 was recorded. A rule nothing runs is
# a sentence.
#
	python3 -P tools/check_consistency.py --self-test
	python3 -P tools/check_consistency.py docs/paper-evidence.md
	python3 -P tools/ttft_compare.py --self-test

$(BUILD)/pack_int4: tests/pack_int4.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# an odd batch width on the RK3576's int8 device (npudev.c over no device)
$(BUILD)/exact8_odd: tests/exact8_odd.c src/npudev.c $(filter-out src/npudev.c,$(LLM)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $(filter-out src/npudev.c,$^) -lm -lpthread

.PHONY: test-exact8-odd
test-exact8-odd: $(BUILD)/exact8_odd
	./$(BUILD)/exact8_odd
test: test-exact8-odd

$(BUILD)/pack_stride: tests/pack_stride.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

$(BUILD)/pack_f16w: tests/pack_f16w.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# charsiu_w8_offset against charsiu_pack_weights, cell by cell. Two pieces of
# code describing one permutation is the arrangement that lets a KV surface be
# written in place, and a disagreement between them prints nothing
$(BUILD)/pack_w8: tests/pack_w8.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# the weight address patched into a stream against emitting it that way. The
# patch is only safe while exactly one word depends on that address, and
# nothing but this holds the emitter there
$(BUILD)/patch_waddr: tests/patch_waddr.c src/job.c src/regcmd.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# the fused softmax against the separate one, to the last bit of the half. Two
# copies of one piece of arithmetic is the hazard; that they AGREE is what is
# held, and a tolerance would not hold it
$(BUILD)/softmax_half: tests/softmax_half.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# the vector fp16 conversion against the per element definition, over all 2^32
# floats. It is header only, so this links nothing: the run and the definition
# both live in charsiu.h precisely so they cannot drift into two conversions
$(BUILD)/pack_f16run: tests/pack_f16run.c include/charsiu.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $<

# the output sentinel, driven through all three verdicts. It is a header rule
# for the same reason overlap.h and reusekey.h are: a check that has never
# been seen to fire is not a check, and the hardware will not fire this one
# charsiu serve's hang-up check on loopback sockets: a half-closed client
# (nc -N) is still waiting for its answer, a reset one is gone
$(BUILD)/peer_gone: tests/peer_gone.c src/peergone.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $@ $<

$(BUILD)/sentinel: tests/sentinel.c src/sentinel.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $@ $<

# the RK3576 CPU share (CHARSIU_NPU_CPU_FRAC) cut across the pool against one
# call over all its rows, and both against a double reference: the pool may
# only move WHERE a row is summed, never what it sums to
$(BUILD)/cpu_rows_pool: tests/cpu_rows_pool.c src/cpurows.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $@ $< -lm -lpthread

# the weight cache directory's ceiling (charsiu_cache_prune) on fake models
$(BUILD)/cache_prune: tests/cache_prune.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# a mapped code cache read whole after another process rewrote the file
$(BUILD)/wcache_remap: tests/wcache_remap.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/tower_int8: tests/tower_int8.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

$(BUILD)/k_quants: tests/k_quants.c tests/k_quants.h $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $(filter %.c,$^) -lm -lpthread

# the tower's batched CPU matmul against the one-thread loop it replaces; it
# includes src/vision.c for the static rows_mul, so vision.c is not linked
$(BUILD)/vision_rows: tests/vision_rows.c src/vision.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $(filter-out src/vision.c,$^) -lm -lpthread

# the packed cache beside a code cache that is read or written; it includes
# src/npudev.c to reach the static functions, so that is not linked again
$(BUILD)/pk_cache: tests/pk_cache.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/pk_cache.c $(filter-out src/npudev.c,$(LLM)) -lm -lpthread

# the per-output-channel scale table, read back entry by entry. A table off by
# one channel gives every output a plausible wrong magnitude, and this tree's
# own history says a plausible wrong number survives a text check
$(BUILD)/coef_scales: tests/coef_scales.c src/job.c src/regcmd.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# the packer split by groups against the whole buffer it replaces: a byte
# wrong here is a slightly wrong sentence and not a fault
$(BUILD)/axpy8: tests/axpy8.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^

# npudev.c's batched calls on the eight bit device against the row loop, the
# device replaced by a loop inside the test (r528, r533)
$(BUILD)/exact8_tiles: tests/exact8_tiles.c src/npudev.c $(filter-out src/npudev.c,$(LLM)) | $(BUILD)
	$(CC) $(CFLAGS) -ftrivial-auto-var-init=pattern -o $@ $(filter-out src/npudev.c,$^) -lm -lpthread

$(BUILD)/pack_groups: tests/pack_groups.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# CHARSIU_NPU_PACK2's rows split, direct read and device copy against the pack
# they replace, both devices' whole objects, rows 1..160, the real K
$(BUILD)/pack2: tests/pack2.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# the group's four buffers are addressed by arithmetic, and arithmetic that
# overlaps two regions returns another op's answer rather than an error
$(BUILD)/fp16_plan: tests/fp16_plan.c src/fp16plan.h src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/fp16_plan.c src/regcmd.c src/job.c -lm

$(BUILD)/fp16_regrow: tests/fp16_regrow.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/fp16_regrow.c src/regcmd.c src/job.c -lm

# AND THE ADVERSARIAL ARM. fp16_regrow above sweeps a FIXED table into
# freshly zeroed destinations, one step at a time; this one randomises the
# shape, climbs the ladder IN ONE BUFFER with positions appended between
# rungs, poisons the destination tail, puts PROT_NONE pages on both ends, and
# holds nine deliberate mutations of the walk to the same comparison so that
# "all ok" means the comparison can see a bug. CHARSIU_FUZZ_SEED changes the
# draw; the default seed is fixed so a failure reproduces.
$(BUILD)/fp16_regrow_fuzz: tests/fp16_regrow_fuzz.c src/regcmd.c src/job.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/fp16_regrow_fuzz.c src/regcmd.c src/job.c -lm

# THE TWO ATTENTION THRESHOLDS, WHICH WERE WRONG TWICE IN ONE DAY AND HAD NO
# TEST. attn_npu_min_for picks 320 or 448 from the model's head counts, and the
# gate that uses it also has to refuse a caller that never said how long the
# prompt is. Neither needs an NPU: the inputs are two head counts and an
# integer. The test includes src/llama.c rather than asking for a shim, so the
# link line is $(LLMNOLL) and the dependency is $(LLM).
# ONE FORK PER CASE. Every knob it moves is cached in a function static on
# first read, so a second case in the same process would read the first one's
# environment.
$(BUILD)/attn_two_thresholds: tests/attn_two_thresholds.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/attn_two_thresholds.c $(LLMNOLL) -lm -lpthread

# THE GROUPED DECODE ATTENTION, BIT FOR BIT AGAINST THE KERNELS IT REPLACES.
# A llama.c translation unit for the same reason as the one above: the kernels
# are static and the test has to call the shipped ones.
$(BUILD)/dattn_exact: tests/dattn_exact.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/dattn_exact.c $(LLMNOLL) -lm -lpthread

# THE BATCHED PROMPT'S TILED ATTENTION, BIT FOR BIT AGAINST THE KERNEL IT
# REPLACED, which the test carries a copy of. The same translation unit trick;
# `attn_tile --bench` times the two at the Qwen3-0.6B shape.
$(BUILD)/attn_tile: tests/attn_tile.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tests/attn_tile.c $(LLMNOLL) -lm -lpthread

# AND ITS TIMING, at the Qwen3-0.6B decode shape: old kernel against new,
# float cache against half, one row and a verify pass. The same translation
# unit trick, so it times the shipped kernels.
$(BUILD)/dattn_bench: tools/dattn_bench.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ tools/dattn_bench.c $(LLMNOLL) -lm -lpthread

$(BUILD)/dattn_bench.aarch64: tools/dattn_bench.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ tools/dattn_bench.c $(LLMNOLL) -lm -lpthread

# the guard is its own unit for exactly this reason: the table is testable on a
# desk without linking the hardware path behind it
$(BUILD)/overlap_guard: tests/overlap_guard.c src/overlap.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $<

$(BUILD)/cpu_hold: tests/cpu_hold.c src/cpuhold.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $<

$(BUILD)/reuse_key: tests/reuse_key.c src/reusekey.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $<

$(BUILD)/argmax_fused: tests/argmax_fused.c src/argmaxrow.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< -lm

# The greedy argmax timed, old loop against the vector one; run it on the board.
$(BUILD)/argmax_bench: tools/argmax_bench.c src/argmaxrow.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< -lm

$(BUILD)/argmax_bench.aarch64: tools/argmax_bench.c src/argmaxrow.h | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $< -lm

# A sampled token, the nucleus sort against the whole-row sort it replaced.
$(BUILD)/sample_fast: tests/sample_fast.c src/samplerow.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< -lm

# Speculative sampling against plain sampling: the distributions, and the
# match rule against the plain loop seed for seed.
$(BUILD)/spec_sample: tests/spec_sample.c src/samplerow.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< -lm

# ... timed; run it on the board.
$(BUILD)/sample_bench: tools/sample_bench.c src/samplerow.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< -lm

$(BUILD)/sample_bench.aarch64: tools/sample_bench.c src/samplerow.h | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $< -lm

$(BUILD)/even_ks: tests/even_ks.c src/kslice.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -rf $(BUILD)

.PHONY: all board test clean rk3588-kit rk3588-w4-kit rk3588-w4ab-kit zoo-kit rk3588-q4b-kit \
	rk3588-decode4b-kit rk3588-decode4b2-kit rk3588-prompt4b-kit \
	rk3588-dattnkb-kit rk3588-dattngate-kit rk3588-promptsplit-kit \
	rk3588-dattnconfirm-kit eval-kit

# THE POOL'S OWN PRICE, a dispatch with nothing in it. Named charsiu_run_pool*
# on the board so the shared board's lock check sees it.
$(BUILD)/pool_bench.aarch64: tools/pool_bench.c src/vision.c src/image.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -Ithird_party -static -o $@ $^ -lm -lpthread

# The RK356x prompt backend with src/npu356x_sim.c in place of the device: the
# per-tensor proof, in `make test`.
$(BUILD)/npu356x_host: tests/npu356x_host.c src/npu356x_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK356X_SIM -o $@ $^ -lm -lpthread

# The same end to end, run by hand: CHARSIU_SOC=rk356x CHARSIU_NPU=1. Its int8
# arithmetic is the board's; its fp16 sums are fp32 rounded once.
$(BUILD)/charsiu_ppl_r356sim: tools/charsiu_ppl.c src/npu356x_sim.c $(LLM) | $(BUILD)
	$(CC) $(CFLAGS) -DCHARSIU_RK356X_SIM -o $@ $^ -lm -lpthread

# The RK356x prompt backend against the CPU, one tensor at a time, on the
# board (tools/npu356x_check.c).
$(BUILD)/npu356x_check.aarch64: tools/npu356x_check.c $(LLM) | $(BUILD)
	$(CROSS)gcc $(CFLAGS) -static -o $@ $^ -lm -lpthread
