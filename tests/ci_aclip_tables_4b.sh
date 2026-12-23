#!/bin/bash
# The zoo's four largest files, for ci_aclip_tables.sh. A run needs the gguf mapping, one 4-bit copy of the weights
# and a float KV cache of 512 positions: under 6 GB for each. Prints the largest resident size and the table headers.
set -u
free -m; df -m .
export LIST="bartowski/Phi-3.5-mini-instruct-GGUF Phi-3.5-mini-instruct-Q4_0.gguf
unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_0.gguf
unsloth/gemma-3-4b-it-GGUF gemma-3-4b-it-Q4_0.gguf
ggml-org/gemma-4-E2B-it-GGUF gemma-4-E2B-it-Q4_0.gguf"
python3 -c 'import resource, subprocess, sys
r = subprocess.call(["bash", "tests/ci_aclip_tables.sh"])
print("largest process resident", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024, "MB")
sys.exit(r)'
r=$?
for f in build/aclip/*.aclip; do
	echo "$(basename "$f") header: $(head -c $((12 + $(od -An -tu4 -j8 -N4 "$f"))) "$f" | tail -c +13)"
done
exit $r
