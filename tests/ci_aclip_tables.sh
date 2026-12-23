#!/bin/bash
# Step tables for the zoo's files on a CI runner: LIST names lines of "repo file". Each table is what a board makes
# on the model's first run (src/aclipcal.c): same program, same text, same bytes. Output in build/aclip/.
set -u
mkdir -p build/aclip work; B=$PWD/build/charsiu_calibrate; nproc; free -g | sed -n 2p
while read -r repo file; do
	[ -n "$repo" ] || continue
	t0=$(date +%s); curl -sfL --retry 3 -A "charsiu-ci/1.0" "https://huggingface.co/$repo/resolve/main/$file" -o "work/$file" || { echo "FAIL download $file"; continue; }
	t1=$(date +%s); timeout 2400 "$B" "work/$file" -o "build/aclip/$file.aclip" > work/log 2>&1; r=$?
	echo "$file rc=$r download $((t1-t0))s calibrate $(( $(date +%s)-t1 ))s size $(stat -c %s "work/$file") md5 $(md5sum < "work/$file" | cut -c1-32) table $(md5sum < "build/aclip/$file.aclip" 2>/dev/null | cut -c1-32)"
	[ $r = 0 ] || tail -3 work/log
	rm -f "work/$file"
done <<< "${LIST:-$(cat tests/aclip_list.txt)}"
ls -la build/aclip
