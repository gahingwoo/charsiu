charsiu against Rockchip's rkllm on an ArmSoM CM5 (RK3576)
==========================================================

Two boots, because each runtime needs its own kernel driver:

  script              kernel                             measures
  boot-mainline.sh    mainline with rocket (RK3576)      charsiu
  boot-vendor.sh      Rockchip's 6.1 with rknpu          rkllm, the opponent

Neither script reboots or touches /boot. Changing the kernel is done by hand
between them. charsiu itself never needs the vendor kernel.

  arm           kernel    NPU clock              CPU governor
  charsiu       mainline  the DT's (594 MHz)     performance   --spec 0
  charsiu-spec  mainline  the same               performance   as shipped
  rkllm-near    vendor    the OPP nearest 594    performance
  rkllm-max     vendor    its highest OPP        performance
  control       both      not used               performance

control is charsiu_run on the CPU (CHARSIU_NPU=0) and charsiu_membw: the same
binary, file and prompt in every boot. What it moves by is the drift, and no
difference smaller than that is called a difference. The deep CPU idle state
is held off in both boots (/dev/cpu_dma_latency).

Files
-----
Beside kit.py: charsiu_run (from the v0.4.1 .deb), charsiu_membw, rkllm_ask,
chat_quality.sh/.py/.txt, long.txt, and librkllmrt.so of rknn-llm
release-v1.3.1, which is Rockchip's and is not shipped here. 2.0.0 does not
load the published 1.2.4 model files.

In models/, or in the directories of MODELS=dir:dir (kit.py has the sha256s):
  Qwen3-0.6B-Q8_0.gguf + .aclip   ggml-org/Qwen3-0.6B-GGUF, release aclip-1
  Qwen3-0.6B-w4a16-2-1024         RKNNAI/RK3576-LLM-Qwen3-0.6B, any file name
  Qwen3-1.7B-Q8_0.gguf + .aclip   unsloth/Qwen3-1.7B-GGUF, release aclip-1
  Qwen3-1.7B-w4a16-2-1024         RKNNAI/RK3576-LLM-Qwen3-1.7B, any file name
Without the 1.7B files the 0.6B is measured alone, and the table says so. The
board needs python3, libgomp1, and about 3 GB of free disk for the weight cache
of both models (1 GB for the 0.6B).

Run, as root
------------
  1. on mainline     ./boot-mainline.sh     wait for the table in the log
  2. boot the vendor kernel
  3. on vendor       ./boot-vendor.sh       wait
  4. boot mainline again
  5. on mainline     ./boot-mainline.sh     the final table, with the drift

./boot-X.sh checks the files first and says what is missing. A session stops at
85 C, at an NPU error or after LIMIT seconds (5400), puts the governors back,
and prints what it has. A number that was not measured in this round is shown
as NOT MEASURED. python3 kit.py table prints the table again.

How it is measured
------------------
Both runtimes write their tokens to a pipe and one program (kit.py) holds the
clock: time to first token is from the start of the request to the first text,
decode is the tokens after the first over the time from the first to the last.
Each run is a new process that answers twice; the second answer counts. Memory
is the process's peak RSS, and beside it the drop of MemAvailable, which also
sees buffers a driver keeps outside the process. Busy cores is the process's CPU
time over the decode's wall time. Prompts are the first 580 and 2240 bytes of
long.txt without a chat template; the token counts must agree.

Chat: tests/chat_quality.sh for charsiu, the same questions, passes and judge
for rkllm. A runtime that fails it for a model gets no speed in the table.
