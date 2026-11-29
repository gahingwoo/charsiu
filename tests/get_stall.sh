#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# get_stall.sh: a download that stops delivering is resumed, not waited on.
#
# A server that holds the socket open and sends nothing (tests/
# get_stall_server.py) stands in for a network blip. charsiu-get's get_url
# and charsiu-install.sh's fetch, with curl and with every wget there is,
# have to give up on the stalled attempt, resume with a range request, and
# end with the file's exact bytes; a server that never sends anything has to
# be given up on after CHARSIU_GET_TRIES attempts, and a 404 at once.
# Then one real `charsiu-get URL` through the same server.
#
#   sh tests/get_stall.sh
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d)
SRV=""
cleanup() { [ -n "$SRV" ] && kill "$SRV" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT INT TERM
fail() { echo "GET_STALL FAIL: $*" >&2; exit 1; }

mkdir -p "$T/www" "$T/bin"
head -c 3000000 /dev/urandom > "$T/www/f.bin"
WANT=$(sha256sum "$T/www/f.bin" | cut -d' ' -f1)
python3 "$HERE/tests/get_stall_server.py" "$T/www" "$T/port" &
SRV=$!
for _ in $(seq 50); do [ -f "$T/port" ] && break; sleep 0.1; done
[ -f "$T/port" ] || fail "the server did not start"
U="http://127.0.0.1:$(cat "$T/port")"
export CHARSIU_STALL_SECS=3 CHARSIU_GET_TRIES=3

# The two functions, cut out of the scripts they live in, with what they
# call around them. FETCHER picks the tool, so a machine with curl still
# tests the wget branch.
fn() { awk -v n="$2" '$0 ~ "^"n"\\(\\) \\{" {p=1} p {print} p && /^}/ {exit}' "$1"; }
{
	echo 'say() { echo "[charsiu-get] $*"; }'
	echo 'die() { echo "die: $*" >&2; exit 1; }'
	fn "$HERE/scripts/charsiu-lib.sh" file_bytes
	fn "$HERE/scripts/charsiu-get" get_url
	fn "$HERE/scripts/charsiu-install.sh" fetch_size
	fn "$HERE/scripts/charsiu-install.sh" fetch
	echo 'fetcher() { echo "$FETCHER"; }'
	echo 'fetch_tool() { echo "$FETCHER"; }'
} > "$T/fns.sh"
grep -q '^get_url() {' "$T/fns.sh" && grep -q '^fetch() {' "$T/fns.sh" && grep -q '_ft=$(fetch_tool)' "$T/fns.sh" || fail "could not cut out the functions"

# wget comes in two kinds with different timeout options; test both that
# are here, by putting each first on PATH as "wget".
tools="curl"
command -v wget >/dev/null 2>&1 && wget --version 2>/dev/null | grep -q 'GNU Wget' \
	&& { mkdir -p "$T/gnu"; ln -s "$(command -v wget)" "$T/gnu/wget"; tools="$tools wget:$T/gnu"; }
command -v busybox >/dev/null 2>&1 && busybox wget --help 2>&1 | grep -q -- '-T' \
	&& { mkdir -p "$T/bb"; ln -s "$(command -v busybox)" "$T/bb/wget"; tools="$tools wget:$T/bb"; }
echo "tools: $tools"

run() {  # run TOOL FUNC URL OUT LOG
	_t=${1%%:*}; _p=${1#*:}; [ "$_p" = "$1" ] && _p=""
	( [ -n "$_p" ] && PATH="$_p:$PATH"; FETCHER=$_t; export FETCHER
	  . "$T/fns.sh"; "$2" "$3" "$4" ) > "$5" 2>&1
}

n=0
for tool in $tools; do
	for f in get_url fetch; do
		n=$((n + 1)); out="$T/o$n"; log="$T/l$n"
		label="$f with ${tool%%:*} ($( [ "${tool#*:}" = "$tool" ] && echo curl || basename "${tool#*:}" ))"
		# two stalls, then the rest: the file has to come out whole
		s=$(date +%s)
		run "$tool" "$f" "$U/stall2/f.bin?$n" "$out" "$log" || { cat "$log"; fail "$label: a stalled download did not finish"; }
		[ "$(sha256sum "$out" | cut -d' ' -f1)" = "$WANT" ] || { cat "$log"; fail "$label: the bytes are wrong"; }
		[ "$(grep -c 'resuming at' "$log")" = 2 ] || { cat "$log"; fail "$label: expected two resumes"; }
		grep -q 'connection stalled, resuming at 0 MB (attempt 2)' "$log" || { cat "$log"; fail "$label: the retry line"; }
		echo "ok  $label: two stalls resumed, sha256 right, $(( $(date +%s) - s )) s"

		# nothing ever arrives: given up on after CHARSIU_GET_TRIES attempts
		rm -f "$out"
		run "$tool" "$f" "$U/dead/f.bin?$n" "$out" "$log" && { cat "$log"; fail "$label: a dead server succeeded"; }
		[ "$(grep -c 'resuming at' "$log")" = 2 ] || { cat "$log"; fail "$label: expected 3 attempts on a dead server"; }
		echo "ok  $label: a dead server given up on after 3 attempts"

		# a 404 is not retried (busybox wget says 1 for everything, so it is)
		if [ "$tool" = curl ] || [ "${tool#*:}" = "$T/gnu" ]; then
			run "$tool" "$f" "$U/ok/nothing.bin" "$out" "$log" && fail "$label: a 404 succeeded"
			grep -q 'resuming at' "$log" && { cat "$log"; fail "$label: a 404 was retried"; }
			echo "ok  $label: a 404 is not retried"
		fi
	done
done

# ---- the real command, end to end, with a gate that passes anything
printf '#!/bin/sh\nexit 0\n' > "$T/bin/check"; chmod +x "$T/bin/check"
mkdir -p "$T/home"
HOME="$T/home" CHARSIU_HOME="$T/home/.charsiu" CHARSIU_MODELS_DIR="$T/models" CHARSIU_CHECK="$T/bin/check" \
	sh "$HERE/scripts/charsiu-get" "$U/stall1/f.bin" > "$T/cli.log" 2>&1 \
	|| { cat "$T/cli.log"; fail "charsiu-get URL"; }
[ "$(sha256sum "$T/models/f.bin" | cut -d' ' -f1)" = "$WANT" ] || { cat "$T/cli.log"; fail "charsiu-get: the bytes are wrong"; }
grep -q 'connection stalled, resuming at 0 MB (attempt 2)' "$T/cli.log" || { cat "$T/cli.log"; fail "charsiu-get: no retry line"; }
[ ! -f "$T/models/f.bin.part" ] || fail "charsiu-get left the .part"
echo "ok  charsiu-get URL: stalled once, resumed, kept with the right sha256"
echo "GET_STALL PASS"
