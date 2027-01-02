#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# get_mirror.sh: charsiu-get when Hugging Face cannot be reached.
#
# A copy of charsiu-get with its two servers replaced by
# tests/get_mirror_server.py (or by a port where nothing listens) and the
# listed sha256 of smollm2-135m-q4 by the test file's. Hugging Face answering,
# not answering, answering 404 and stalling part way; ModelScope with other
# bytes than it publishes; both gone; the choice by variable, by config and by
# HF_ENDPOINT; any other repository. With curl, and the first cases with wget.
#
#   sh tests/get_mirror.sh
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d)
SRV=""
cleanup() { [ -n "$SRV" ] && kill "$SRV" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT INT TERM
fail() { echo "GET_MIRROR FAIL: $*" >&2; [ -f "$T/l" ] && cat "$T/l" >&2; exit 1; }

F=SmolLM2-135M-Instruct-Q4_0.gguf
R=bartowski/SmolLM2-135M-Instruct-GGUF
mkdir -p "$T/www" "$T/bin"
head -c 3000000 /dev/urandom > "$T/www/$F"
cp "$T/www/$F" "$T/www/other.gguf"
SHA=$(sha256sum "$T/www/$F" | cut -d' ' -f1)
# a file in a directory, another of that name at the root, and one only there
mkdir "$T/www/sub"; mv "$T/www/other.gguf" "$T/www/sub/twin.gguf"
cp "$T/www/$F" "$T/www/other.gguf"; head -c 5000 /dev/urandom > "$T/www/twin.gguf"
python3 -I "$HERE/tests/get_mirror_server.py" "$T/www" "$T/port" "$T/log" &
SRV=$!
for _ in $(seq 50); do [ -f "$T/port" ] && break; sleep 0.1; done
[ -f "$T/port" ] || fail "the server did not start"
U="http://127.0.0.1:$(cat "$T/port")"
NO=http://127.0.0.1:1

printf '#!/bin/sh\nexit 0\n' > "$T/bin/charsiu_check"; chmod +x "$T/bin/charsiu_check"
export CHARSIU_HOME="$T/home" CHARSIU_MODELS_DIR="$T/home/models" CHARSIU_MODELS="$T/home/models"
export CHARSIU_CHECK="$T/bin/charsiu_check" CHARSIU_LIB="$HERE/scripts" CHARSIU_PLAIN=1
export CHARSIU_SOC=other CHARSIU_RAM_MB=16000 CHARSIU_ACLIP_URL="$NO"
unset HF_ENDPOINT CHARSIU_MODEL_SOURCE
M="$T/home/models"

# get HF MS ARGS...: charsiu-get with those two servers, from a clean home
# (KEEP=1: from the home as it is)
get() {
	sed -e "s|https://huggingface.co}|$1}|" -e "s|^MS=.*|MS=$2|" \
		-e "s#^\($R|$F|\)[0-9]*|[0-9a-f]*#\13000000|$SHA#" "$HERE/scripts/charsiu-get" > "$T/bin/get"
	shift 2
	[ -n "${KEEP:-}" ] || rm -rf "$M"
	mkdir -p "$M"; : > "$T/log"
	sh "$T/bin/get" "$@" > "$T/l" 2>&1
}
same() { [ "$(sha256sum "$M/$1" 2>/dev/null | cut -d' ' -f1)" = "$SHA" ]; }
has() { grep -qF "$1" "$T/l" || fail "$2: no line '$1'"; }

basics() {
	get "$U/hf" "$U/ms" smollm2-135m-q4 || fail "$1: Hugging Face there"
	same "$F" || fail "$1: Hugging Face there: the bytes"
	has "source: Hugging Face" "$1"
	grep -q ' /ms' "$T/log" && fail "$1: ModelScope was asked with Hugging Face there"
	get "$NO" "$U/ms" smollm2-135m-q4 || fail "$1: Hugging Face gone"
	same "$F" || fail "$1: Hugging Face gone: the bytes"
	has "source: ModelScope (modelscope.cn), because Hugging Face does not answer" "$1"
	has "sha256 matches what ModelScope publishes" "$1"
	get "$U/hf" "$U/ms" gone/x other.gguf && fail "$1: a 404 succeeded"
	grep -q ' /ms' "$T/log" && fail "$1: a 404 went to ModelScope"
	get "$NO" "$NO" smollm2-135m-q4 && fail "$1: no source succeeded"
	has "no model source can be reached" "$1"
	echo "ok  $1: Hugging Face first, ModelScope when it does not answer, not on a 404, both gone said at once"
}
basics curl
grep -q 'sha256 matches' "$T/l" && fail "a stale log"

# the part that is here goes on from ModelScope
KEEP=1; rm -rf "$M"; mkdir -p "$M"; head -c 1200000 "$T/www/$F" > "$M/$F.part"
get "$NO" "$U/ms" smollm2-135m-q4 || fail "resume from ModelScope"
same "$F" || fail "resume from ModelScope: the bytes"
grep -q 'GET /ms/models/.* bytes=1200000-' "$T/log" || fail "resume from ModelScope: no range request"
# and a finished one is not fetched again (ModelScope answers such a range with 416)
rm -rf "$M"; mkdir -p "$M"; cp "$T/www/$F" "$M/$F.part"
get "$NO" "$U/ms" smollm2-135m-q4 || fail "a finished part"
grep -q 'GET /ms/models/' "$T/log" && fail "a finished part was fetched again"
KEEP=""
echo "ok  a part resumes from ModelScope, a finished one is only checked"

CHARSIU_STALL_SECS=2 CHARSIU_GET_GIVEUP_SECS=4 get "$U/stall" "$U/ms" smollm2-135m-q4 || fail "a stalled Hugging Face"
same "$F" || fail "a stalled Hugging Face: the bytes"
has "because Hugging Face stopped sending" "a stalled Hugging Face"
grep -q 'GET /ms/models/.* bytes=1000000-' "$T/log" || fail "a stalled Hugging Face: ModelScope did not go on at the same byte"
echo "ok  Hugging Face stalls at 1 MB: ModelScope goes on from there"

get "$NO" "$U/badms" smollm2-135m-q4 && fail "wrong bytes were kept"
has "The download was deleted" "wrong bytes"
[ -z "$(ls "$M")" ] || fail "wrong bytes left a file"
sed "s/3000000|$SHA/3000000|$(echo x | sha256sum | cut -d' ' -f1)/" "$T/bin/get" > "$T/bin/get2"
sed -i "s|^MS=.*|MS=$U/ms|" "$T/bin/get2"
sh "$T/bin/get2" smollm2-135m-q4 > "$T/l" 2>&1 && fail "a changed ModelScope file was used"
has "is not the file charsiu lists" "a changed ModelScope file"
echo "ok  wrong bytes are deleted; a ModelScope file that is not the listed one is not fetched"

CHARSIU_MODEL_SOURCE=modelscope get "$U/hf" "$U/ms" smollm2-135m-q4 || fail "CHARSIU_MODEL_SOURCE=modelscope"
grep -q ' /hf' "$T/log" && fail "CHARSIU_MODEL_SOURCE=modelscope asked Hugging Face"
printf '[pull]\nsource = modelscope\n' > "$T/home/config.ini"
get "$U/hf" "$U/ms" smollm2-135m-q4 || fail "[pull] source"
grep -q ' /hf' "$T/log" && fail "[pull] source = modelscope asked Hugging Face"
HF_ENDPOINT="$U/hf/" get "$NO" "$U/ms" smollm2-135m-q4 || fail "HF_ENDPOINT"
grep -q ' /ms' "$T/log" && fail "HF_ENDPOINT did not win over [pull] source"
rm -f "$T/home/config.ini"
CHARSIU_GET_GIVEUP_SECS=2 CHARSIU_MODEL_SOURCE=huggingface get "$NO" "$U/ms" smollm2-135m-q4 && fail "huggingface only, gone, succeeded"
grep -q ' /ms' "$T/log" && fail "CHARSIU_MODEL_SOURCE=huggingface asked ModelScope"
CHARSIU_MODEL_SOURCE=nonsense get "$U/hf" "$U/ms" smollm2-135m-q4 && fail "a wrong source was accepted"
has "it takes auto, huggingface or modelscope" "a wrong source"
echo "ok  the choice: variable, config, and HF_ENDPOINT over both"

get "$NO" "$U/ms" some/repo other.gguf || fail "another repository"
same other.gguf || fail "another repository: the bytes"
has "source: ModelScope" "another repository"
get "$NO" "$U/ms" gone/x other.gguf && fail "a repository ModelScope does not have"
has "ModelScope has no gone/x/other.gguf" "a repository ModelScope does not have"
get "$NO" "$U/ms" some/repo || fail "a list"
has "listing some/repo on ModelScope" "a list"; has "  other.gguf" "a list"
get "$U/hf" "$U/ms" some/repo || fail "a Hugging Face list"
has "  other.gguf" "a Hugging Face list"
get "$NO" "$NO" some/repo && fail "a list from nowhere"
has "no model source can be reached" "a list from nowhere"
echo "ok  any other repository: only what ModelScope has, and it says so"

L=some/repo/resolve/main
get "$NO" "$U/ms" "$NO/$L/sub/twin.gguf" || fail "a file in a directory"
same twin.gguf || fail "a file in a directory: another file's bytes"
get "$NO" "$U/ms" some/repo sub/twin.gguf || fail "a file in a directory, by repository"
same twin.gguf || fail "a file in a directory, by repository: the bytes"
get "$NO" "$U/ms" "$NO/$L/sub/other.gguf" && fail "the root's file was taken for the directory's"
has "ModelScope has no some/repo/sub/other.gguf" "a file only at the root"
get "$NO" "$U/ms" "$NO/$L/other.gguf?download=true" || fail "a copied link"
same other.gguf || fail "a copied link: the bytes or the name"
get "$U/hf" "$U/ms" "$U/hf/$L/other.gguf?download=true" || fail "a copied link, Hugging Face there"
same other.gguf || fail "a copied link, Hugging Face there: the bytes or the name"
CHARSIU_STALL_SECS=2 CHARSIU_GET_GIVEUP_SECS=4 get "$U/stall" "$U/ms" "$U/stall/$L/sub/twin.gguf" || fail "a stall in a directory"
same twin.gguf || fail "a stall in a directory: the bytes"
echo "ok  ModelScope is asked for the same path, and a copied link's ?download=true is not part of the name"

# without curl: every tool but curl on PATH
if command -v wget >/dev/null 2>&1; then
	mkdir -p "$T/path"
	for d in /usr/bin /bin; do for p in "$d"/*; do
		n=${p##*/}; [ "$n" = curl ] || [ -e "$T/path/$n" ] || ln -s "$p" "$T/path/$n"
	done; done
	OLD=$PATH; PATH="$T/path"
	basics wget
	PATH=$OLD
fi
echo "GET_MIRROR PASS"
