#!/bin/bash
# On a CI runner: is this program's recipe the one release aclip-1 was made with? The steps (all after the header) of
# the Qwen3-0.6B Q4_0 table must be the published one, byte for byte (not the Q8_0 one: it was published with the Q4_0
# file's statistics, docs/rk3588-notes.md). And two tables a TaishanPi 3M made on
# 2026-12-13, before the outlier channels were counted twice, must come out whole.
set -u
mkdir -p w build/aclip; bad=0; H=https://huggingface.co; A=https://github.com/gahingwoo/charsiu/releases/download/aclip-1
# putting the fault in changes the build stamp, and the Makefile then empties build/: keep the first one
v=$(cat build/.stamp 2>/dev/null || git describe --always); mk() { make -s CHARSIU_BUILD="$v" "$@"; }
mk build/charsiu_calibrate build/osplit_release && ./build/osplit_release || bad=1
# and that test must fail on the fault itself
cp src/npuquant.c w/keep.c; sed -i 's/if (aq == a->q1 && !a16)/if (aq == a->q1)/' src/npuquant.c
cmp -s src/npuquant.c w/keep.c && { echo "the fault was not put in"; bad=1; }
mk build/osplit_release && ./build/osplit_release | grep a16 -i; ./build/osplit_release > /dev/null && { echo "the test missed the fault"; bad=1; }
cp w/keep.c src/npuquant.c
body() { python3 -I -c 'import struct,sys,hashlib
b=open(sys.argv[1],"rb").read(); print(hashlib.md5(b[12+struct.unpack("<I",b[8:12])[0]:]).hexdigest())' "$1"; }
while read -r repo file want; do
	curl -sfL --retry 3 "$H/$repo/resolve/main/$file" -o "w/$file" || { echo "no $file"; bad=1; continue; }
	./build/charsiu_calibrate "w/$file" -o "build/aclip/$file.aclip" > w/log 2>&1 || { tail -3 w/log; bad=1; }
	if [ "$want" = release ]; then
		curl -sfL "$A/$file.aclip" -o w/pub; a=$(body "build/aclip/$file.aclip"); b=$(body w/pub)
	else
		a=$(md5sum < "build/aclip/$file.aclip" | cut -c1-32); b=$want
	fi
	[ "$a" = "$b" ] && r=SAME || { r=DIFFERENT; bad=1; }
	echo "$file ours $a wanted $b $r"; rm -f "w/$file"
done <<'L'
ggml-org/Qwen3-0.6B-GGUF Qwen3-0.6B-Q4_0.gguf release
unsloth/gemma-3-1b-it-GGUF gemma-3-1b-it-Q4_0.gguf 9d603993d6d8194bc92f625cba3a06a8
bartowski/SmolLM2-1.7B-Instruct-GGUF SmolLM2-1.7B-Instruct-Q4_0.gguf 4b8b408c4a30552130a7b4feb123da56
L
exit $bad
