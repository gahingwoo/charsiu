#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# charsiu-update-check, with the API answered from a file:// URL so nothing
# leaves the machine: the notice appears when the channel's head differs from
# the installed commit and only then; it is silent offline, on a dirty or
# unknown install, with [update] check = no, and for a caller without a
# terminal; --kick refreshes a stale answer in the background and leaves a
# fresh one alone; the home screen shows the line.
set -u

HERE=$(dirname "$0")
SCR=$(cd "$HERE/../scripts" && pwd)
command -v curl >/dev/null 2>&1 || { echo "update_check: no curl here, skipped"; exit 0; }
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail=0
ok()  { printf '  ok   %s\n' "$*"; }
bad() { printf '  FAIL %s\n' "$*"; fail=$((fail + 1)); }

HEAD=98b403af8de0aaaaaaaaaaaaaaaaaaaaaaaaaaaa
NEW=1234567890abcdef1234567890abcdef12345678
mkdir -p "$T/api/commits" "$T/home/.charsiu"
printf '[update]\nchannel = stable\n' > "$T/home/.charsiu/config.ini"
echo "v0.2.0-119-g98b403af8de0" > "$T/COMMIT"

uc() {
	env -i PATH="$PATH" HOME="$T/home" CHARSIU_HOME="$T/home/.charsiu" \
		CHARSIU_COMMIT_FILE="$T/COMMIT" CHARSIU_UPDATE_API="file://$T/api" \
		CHARSIU_NOW="${NOW:-1000000}" sh "$SCR/charsiu-update-check" "$@"
}

o=$(uc --notice); [ -z "$o" ] && ok "no answer yet, no notice" || bad "notice with no cache: $o"

echo "$HEAD" > "$T/api/commits/stable"
uc --refresh
o=$(uc --notice); [ -z "$o" ] && ok "the installed commit is the head: silent" || bad "said: $o"

echo "$NEW" > "$T/api/commits/stable"
uc --refresh
o=$(uc --notice)
case "$o" in "a newer charsiu is available (stable): charsiu update") ok "a newer head: one line naming the command" ;;
*) bad "newer head said: '$o'" ;; esac

# offline: the old answer stands, nothing printed, exit 0
rm -f "$T/api/commits/stable"
o=$(uc --refresh 2>&1); rc=$?
[ "$rc" = 0 ] && [ -z "$o" ] && ok "offline is silent" || bad "offline rc=$rc out=$o"
grep -q "$NEW" "$T/home/.charsiu/update-check" && ok "and keeps the last answer" || bad "offline lost the cache"
# ... and records that it asked, so the next run does not ask again: a
# failure that cached nothing forked a 15 s request on every run (the cache
# is put back afterwards, for the checks below)
cp "$T/home/.charsiu/update-check" "$T/cache.keep"
NOW=1100000 uc --refresh
grep -q "^checked 1100000" "$T/home/.charsiu/update-check" && grep -q "$NEW" "$T/home/.charsiu/update-check" \
	&& ok "a failed check records its time and keeps the answer" || bad "failed check: $(cat "$T/home/.charsiu/update-check")"
o=$(NOW=1100100 uc --kick 2>&1; sleep 1; cat "$T/home/.charsiu/update-check")
case "$o" in *"checked 1100000"*) ok "and is not asked again the same day" ;; *) bad "asked again: $o" ;; esac

# the dev channel asks for CHARSIU_DEV_REF, as charsiu update takes it
printf '[update]\nchannel = dev\n' > "$T/home/.charsiu/config.ini"
echo "$HEAD" > "$T/api/commits/dev"; echo "$NEW" > "$T/api/commits/ux"
env -i PATH="$PATH" HOME="$T/home" CHARSIU_HOME="$T/home/.charsiu" \
	CHARSIU_COMMIT_FILE="$T/COMMIT" CHARSIU_UPDATE_API="file://$T/api" \
	CHARSIU_NOW=1200000 CHARSIU_DEV_REF=ux sh "$SCR/charsiu-update-check" --refresh
grep -q "$NEW" "$T/home/.charsiu/update-check" && ok "dev honours CHARSIU_DEV_REF" \
	|| bad "dev ref ignored: $(cat "$T/home/.charsiu/update-check")"
rm -f "$T/api/commits/dev" "$T/api/commits/ux"
printf '[update]\nchannel = stable\n' > "$T/home/.charsiu/config.ini"
cp "$T/cache.keep" "$T/home/.charsiu/update-check"

# a dirty install is not asked about, and not told
echo "v0.2.0-119-g98b403af8de0-dirty" > "$T/COMMIT"
o=$(uc --notice); [ -z "$o" ] && ok "a dirty tree gets no notice" || bad "dirty said: $o"
echo "unknown" > "$T/COMMIT"
o=$(uc --notice); [ -z "$o" ] && ok "an unknown commit gets no notice" || bad "unknown said: $o"
echo "98b403af8de0" > "$T/COMMIT"
o=$(uc --notice); [ -n "$o" ] && ok "a tarball install's 12 characters compare" || bad "tarball form not read"

# [update] check = no
printf '[update]\nchannel = stable\ncheck = no\n' > "$T/home/.charsiu/config.ini"
o=$(uc --notice); [ -z "$o" ] && ok "check = no turns it off" || bad "check = no said: $o"
printf '[update]\nchannel = stable\n' > "$T/home/.charsiu/config.ini"

# another channel's answer is not this channel's
printf '[update]\nchannel = dev\n' > "$T/home/.charsiu/config.ini"
o=$(uc --notice); [ -z "$o" ] && ok "a stable answer is not shown on dev" || bad "channel mixed: $o"
printf '[update]\nchannel = stable\n' > "$T/home/.charsiu/config.ini"

# --kick: fresh leaves it, stale refreshes it in the background
echo "$HEAD" > "$T/api/commits/stable"
NOW=1000100 uc --kick
sleep 1
grep -q "$NEW" "$T/home/.charsiu/update-check" && ok "--kick leaves a fresh answer alone" || bad "--kick refreshed early"
start=$(date +%s)
NOW=1100000 uc --kick
took=$(( $(date +%s) - start ))
[ "$took" -le 1 ] && ok "--kick returns at once" || bad "--kick took ${took}s"
i=0; while [ $i -lt 20 ] && ! grep -q "$HEAD" "$T/home/.charsiu/update-check"; do sleep 0.2; i=$((i + 1)); done
grep -q "$HEAD" "$T/home/.charsiu/update-check" && ok "--kick refreshed a stale answer" || bad "--kick did not refresh"

# the front door and the home screen
echo "$NEW" > "$T/api/commits/stable"
NOW=1300000 uc --refresh
LIB="$T/lib"; mkdir -p "$LIB"
for f in charsiu charsiu-config charsiu-lib.sh charsiu-tui.sh charsiu-update-check; do ln -s "$SCR/$f" "$LIB/$f"; done
printf '#!/bin/sh\necho RUNNER\n' > "$LIB/charsiu-runner"; chmod +x "$LIB/charsiu-runner"
fd() {
	env -i PATH="$PATH" HOME="$T/home" CHARSIU_HOME="$T/home/.charsiu" CHARSIU_LIB="$LIB" \
		CHARSIU_COMMIT_FILE="$T/COMMIT" CHARSIU_UPDATE_API="file://$T/api" CHARSIU_NOW=1300001 \
		CHARSIU_PLAIN=1 TERM=dumb sh "$LIB/$@"
}
o=$(fd charsiu chat </dev/null 2>&1)
[ "$o" = RUNNER ] && ok "no terminal, no notice" || bad "charsiu chat without a terminal said: $o"
o=$(printf 'q\n' | fd charsiu-config 2>&1)
case "$o" in *"New: a newer charsiu is available (stable)"*) ok "the home screen shows it" ;;
*) bad "home did not show it" ;; esac

# THE RELEASE CHANNEL: the tag list, the highest vX.Y.Z, compared as a version
printf '[update]\nchannel = release\n' > "$T/home/.charsiu/config.ini"
rm -f "$T/home/.charsiu/update-check"
# GitHub's answer is one line of compact JSON; v0.10.0 is newer than v0.9.0,
# whatever order the list is in, and an -rc is not a release
echo '[{"name":"v0.9.0","zipball_url":"x"},{"name":"v0.10.0","commit":{"sha":"a"}},{"name":"v1.0.0-rc1"}]' > "$T/api/tags"
echo "v0.10.0" > "$T/COMMIT"
uc --refresh
grep -q '^remote v0.10.0$' "$T/home/.charsiu/update-check" && ok "release: the highest vX.Y.Z is the answer" \
	|| bad "release cache: $(cat "$T/home/.charsiu/update-check" 2>/dev/null)"
o=$(uc --notice); [ -z "$o" ] && ok "release: the installed release is the newest: silent" || bad "release said: $o"
echo "v0.10.0-7-g98b403af8de0" > "$T/COMMIT"
o=$(uc --notice); [ -z "$o" ] && ok "release: a tree past the newest tag is not told to go back" || bad "said: $o"
echo "v0.9.0" > "$T/COMMIT"
o=$(uc --notice)
case "$o" in "a newer charsiu is available (v0.10.0, installed v0.9.0): charsiu update") ok "release: a newer release, named" ;;
*) bad "release notice: '$o'" ;; esac
echo "v0.9.0-dirty" > "$T/COMMIT"
o=$(uc --notice); [ -z "$o" ] && ok "release: a dirty tree gets no notice" || bad "dirty said: $o"
echo "98b403af8de0" > "$T/COMMIT"
o=$(uc --notice); [ -z "$o" ] && ok "release: a branch install has no release to compare" || bad "hash said: $o"
# offline keeps the last answer, silently
echo "v0.9.0" > "$T/COMMIT"
rm -f "$T/api/tags"
o=$(uc --refresh 2>&1); rc=$?
[ "$rc" = 0 ] && [ -z "$o" ] && grep -q '^remote v0.10.0$' "$T/home/.charsiu/update-check" \
	&& ok "release: offline is silent and keeps the answer" || bad "release offline rc=$rc out=$o"
# a branch's cached commit is not a release's answer
printf 'checked 1000000\nchannel stable\nremote %s\n' "$NEW" > "$T/home/.charsiu/update-check"
o=$(uc --notice); [ -z "$o" ] && ok "release: a stable answer is not shown on release" || bad "mixed: $o"
printf '[update]\nchannel = stable\n' > "$T/home/.charsiu/config.ini"

[ "$fail" = 0 ] && { echo "update_check: all passed"; exit 0; }
echo "update_check: $fail failed"
exit 1
