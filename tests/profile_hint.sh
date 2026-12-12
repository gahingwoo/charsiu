#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# etc/profile.d/charsiu.sh on a login shell with a terminal (script(1) gives
# it one): the "not set up yet" hint shows on a bare machine, and stops once
# a model is configured even though nothing wrote .setup-done -- the
# installer and `charsiu pull` write [model] path, and a bare charsiu then
# goes to the home screen, which never writes the stamp.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PROF="$HERE/../etc/profile.d/charsiu.sh"
SH=${PROFSH:-sh}
command -v script >/dev/null 2>&1 || { echo "profile_hint: skipped (no script(1))"; exit 0; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FAIL=0
mkdir -p "$T/bin" "$T/home"
printf '#!/bin/sh\nexit 0\n' > "$T/bin/charsiu-config"; chmod +x "$T/bin/charsiu-config"
login() { HOME="$T/home" CHARSIU_HOME="$T/home/.charsiu" PATH="$T/bin:$PATH" \
	script -qec "$SH -ic '. $PROF; exit 0'" /dev/null 2>&1 </dev/null || true; }

o=$(login)
printf '%s\n' "$o" | grep -q "not set up yet" || { echo "FAIL: no hint on a bare machine"; FAIL=1; }
mkdir -p "$T/home/.charsiu"
printf '[npu]\nenable = auto\n[model]\npath = /models/qwen3-0.6b-q8_0.gguf\n' > "$T/home/.charsiu/config.ini"
o=$(login)
printf '%s\n' "$o" | grep -q "not set up yet" && { echo "FAIL: hint with a model configured and no stamp"; FAIL=1; }
printf '[model]\npath =\n' > "$T/home/.charsiu/config.ini"
o=$(login)
printf '%s\n' "$o" | grep -q "not set up yet" || { echo "FAIL: no hint with an empty model path"; FAIL=1; }
[ "$FAIL" = 0 ] && echo "profile_hint: ok"
exit "$FAIL"
