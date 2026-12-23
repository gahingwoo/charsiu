#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# The mainline boot of the charsiu / rkllm comparison: README.txt. Checks the
# files, then goes on in the background; it changes no boot setting.
cd "$(dirname "$0")" || exit 2
if [ "${FG:-0}" = 1 ]; then
	python3 kit.py mainline; rc=$?
	python3 kit.py restore		# does something only if kit.py was killed
	exit $rc
fi
python3 kit.py check mainline || exit
mkdir -p out
FG=1 setsid nohup sh ./boot-mainline.sh > out/mainline.log 2>&1 < /dev/null &
echo "started. It is finished when the log ends in a table:  tail -f $PWD/out/mainline.log"
