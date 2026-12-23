#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# get_models.sh: model management as a user meets it, on the desk.
#
# charsiu-get against a local server (tests/get_models_server.py): the size
# comes from a HEAD request, a finished .part is not downloaded again, an
# oversized one starts over, the free-space check counts what is already
# here, a full disk says so instead of "run it again", a second download of
# the same file is refused, a 404 fails before anything is written, and a
# config with no [model] path gets one. Then what the wizard and the zoo
# recommend by SoC and RAM, and charsiu list / rm on a config that names
# the model by a bare file name. The gate is a stub; the bytes are checked.
#
#   sh tests/get_models.sh
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d)
SRV=""; HOLD=""
cleanup() {
	[ -n "$SRV" ] && kill "$SRV" 2>/dev/null
	[ -n "$HOLD" ] && kill "$HOLD" 2>/dev/null
	rm -rf "$T"
}
trap cleanup EXIT INT TERM
fail() { echo "GET_MODELS FAIL: $*" >&2; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "GET_MODELS SKIP: no curl"; exit 0; }

mkdir -p "$T/www" "$T/bin" "$T/stub"
head -c 3000000 /dev/urandom > "$T/www/m.gguf"
WANT=$(sha256sum "$T/www/m.gguf" | cut -d' ' -f1)
python3 -I "$HERE/tests/get_models_server.py" "$T/www" "$T/port" &
SRV=$!
for _ in $(seq 50); do [ -f "$T/port" ] && break; sleep 0.1; done
[ -f "$T/port" ] || fail "the server did not start"
U="http://127.0.0.1:$(cat "$T/port")"

printf '#!/bin/sh\nexit 0\n' > "$T/bin/charsiu_check"; chmod +x "$T/bin/charsiu_check"
export CHARSIU_HOME="$T/home" CHARSIU_MODELS_DIR="$T/home/models" CHARSIU_MODELS="$T/home/models"
export CHARSIU_CHECK="$T/bin/charsiu_check" CHARSIU_LIB="$T/bin" CHARSIU_PLAIN=1
export CHARSIU_SOC=other CHARSIU_RAM_MB=16000
G="$HERE/scripts/charsiu-get"
M="$T/home/models"
fresh() { rm -rf "$T/home" "$T/gets.log"; mkdir -p "$M"; }
gets() { [ -f "$T/gets.log" ] && wc -l < "$T/gets.log" || echo 0; }
same() { [ "$(sha256sum "$M/m.gguf" | cut -d' ' -f1)" = "$WANT" ]; }

# ---- a URL: the size from HEAD, the bytes right, the config claimed
fresh
sh "$G" "$U/m.gguf" > "$T/l" 2>&1 || { cat "$T/l"; fail "a plain download"; }
same || fail "a plain download: the bytes are wrong"
grep -q 'fetching m.gguf (3 MB)' "$T/l" || { cat "$T/l"; fail "the size from HEAD was not used"; }
grep -q "^path = $M/m.gguf" "$T/home/config.ini" || fail "the config was not claimed"
[ ! -e "$M/m.gguf.lock" ] || fail "the lock was left behind"
echo "ok  a URL: size from HEAD, sha256 right, config claimed, lock released"

# ---- a finished .part (interrupted during the gate) is not fetched again
fresh
cp "$T/www/m.gguf" "$M/m.gguf.part"
sh "$G" "$U/m.gguf" > "$T/l" 2>&1 || { cat "$T/l"; fail "a finished .part"; }
same || fail "a finished .part: the bytes are wrong"
[ "$(gets)" = 0 ] || { cat "$T/gets.log"; fail "a finished .part was downloaded again"; }
grep -q 'the whole file is already here' "$T/l" || { cat "$T/l"; fail "no 'already here' line"; }
echo "ok  a finished .part: no GET, kept"

# ---- a half .part resumes with a range; a .part longer than the file restarts
fresh
head -c 1000000 "$T/www/m.gguf" > "$M/m.gguf.part"
sh "$G" "$U/m.gguf" > "$T/l" 2>&1 || { cat "$T/l"; fail "a half .part"; }
same || fail "a half .part: the bytes are wrong"
grep -q 'bytes=1000000-' "$T/gets.log" || { cat "$T/gets.log"; fail "a half .part was not resumed"; }
grep -q 'resuming: 0 MB of 3 MB already here' "$T/l" || { cat "$T/l"; fail "no resume line"; }
fresh
cat "$T/www/m.gguf" "$T/www/m.gguf" > "$M/m.gguf.part"
sh "$G" "$U/m.gguf" > "$T/l" 2>&1 || { cat "$T/l"; fail "an oversized .part"; }
same || fail "an oversized .part: the bytes are wrong"
grep -q 'bigger than the server' "$T/l" || { cat "$T/l"; fail "an oversized .part was not named"; }
echo "ok  a half .part resumed by range; an oversized one started over"

# ---- free space: what is still needed, not the whole file
# A stub df reporting 66 MB free: 3 MB + the 64 MB margin does not fit, but
# with 2 MB already here, 1 MB + 64 does.
cat > "$T/stub/df" <<'EOF'
#!/bin/sh
printf 'Filesystem 1M-blocks Used Available Capacity Mounted\nx 100 34 66 34%% /\n'
EOF
chmod +x "$T/stub/df"
fresh
PATH="$T/stub:$PATH" sh "$G" "$U/m.gguf" > "$T/l" 2>&1 && fail "a download that does not fit was started"
grep -q 'has 66 MB free and this needs 3 MB more' "$T/l" || { cat "$T/l"; fail "the space message"; }
[ "$(gets)" = 0 ] || fail "a download that does not fit sent a GET"
head -c 2200000 "$T/www/m.gguf" > "$M/m.gguf.part"
PATH="$T/stub:$PATH" sh "$G" "$U/m.gguf" > "$T/l" 2>&1 || { cat "$T/l"; fail "a resume that fits was refused"; }
same || fail "a resume that fits: the bytes are wrong"
echo "ok  free space: refused when it does not fit, a resume counts what is here"

# ---- a full disk says so, and keeps the part
cat > "$T/stub/curl" <<EOF
#!/bin/sh
case " \$* " in *" -sIL "*) exec $(command -v curl) "\$@" ;; esac
echo "curl: (23) Failure writing output to destination" >&2
exit 23
EOF
chmod +x "$T/stub/curl"
rm -f "$T/stub/df"
fresh
head -c 1000000 "$T/www/m.gguf" > "$M/m.gguf.part"
PATH="$T/stub:$PATH" sh "$G" "$U/m.gguf" > "$T/l" 2>&1 && fail "a full disk succeeded"
grep -q 'the disk filled up after 0 MB of 3 MB' "$T/l" || { cat "$T/l"; fail "the full-disk message"; }
grep -q 'picks up where it stopped' "$T/l" && fail "a full disk was told to just run it again"
[ -f "$M/m.gguf.part" ] || fail "a full disk deleted the part"
rm -f "$T/stub/curl"
echo "ok  a full disk: named as such, the part kept"

# ---- one download per file
fresh
sleep 60 & HOLD=$!
mkdir "$M/m.gguf.lock"; echo "$HOLD" > "$M/m.gguf.lock/pid"
sh "$G" "$U/m.gguf" > "$T/l" 2>&1 && fail "a second download of the same file ran"
grep -q "another charsiu-get (pid $HOLD) is already fetching m.gguf" "$T/l" || { cat "$T/l"; fail "the lock message"; }
kill "$HOLD"; wait "$HOLD" 2>/dev/null || true; HOLD=""
sh "$G" "$U/m.gguf" > "$T/l" 2>&1 || { cat "$T/l"; fail "a stale lock was not taken over"; }
same || fail "after a stale lock: the bytes are wrong"
echo "ok  a live lock refuses, a stale one is taken over"

# ---- a 404 fails before anything is written
fresh
sh "$G" "$U/nothing.gguf" > "$T/l" 2>&1 && fail "a 404 succeeded"
grep -q 'HTTP 404' "$T/l" || { cat "$T/l"; fail "the 404 message"; }
[ -z "$(ls -A "$M")" ] || { ls -la "$M"; fail "a 404 left something behind"; }
echo "ok  a 404: refused, nothing written"

# ---- a config with no [model] path gets one; one naming a present model is kept
fresh
printf '[run]\nthreads = 4\n' > "$T/home/config.ini"
sh "$G" "$U/m.gguf" > "$T/l" 2>&1 || { cat "$T/l"; fail "no [model] section"; }
grep -q "^path = $M/m.gguf" "$T/home/config.ini" || { cat "$T/home/config.ini"; fail "no [model] path was written"; }
: > "$M/other.gguf"
printf '[model]\npath = other.gguf\n' > "$T/home/config.ini"
rm -f "$M/m.gguf"
sh "$G" "$U/m.gguf" > "$T/l" 2>&1 || { cat "$T/l"; fail "with a present model"; }
grep -q '^path = other.gguf' "$T/home/config.ini" || fail "a present choice was overwritten"
grep -q 'charsiu still runs other.gguf; for this one: charsiu run m.gguf' "$T/l" || { cat "$T/l"; fail "no 'still runs' line"; }
echo "ok  config: a missing path is written, a present bare-name choice kept and named"

# ---- charsiu list and rm on that bare-name config
head -c 500000 "$T/www/m.gguf" > "$M/big.gguf.part"
sh "$HERE/scripts/charsiu-list" > "$T/l" 2>&1 || { cat "$T/l"; fail "charsiu list"; }
grep -q '^other.gguf .* \*$' "$T/l" || { cat "$T/l"; fail "list did not mark the bare-name model"; }
grep -q '^\* charsiu runs other.gguf' "$T/l" || { cat "$T/l"; fail "list: no footer"; }
grep -q '^big.gguf.part .*partial' "$T/l" || { cat "$T/l"; fail "list: the partial is not shown"; }
sh "$HERE/scripts/charsiu-rm" other > "$T/l" 2>&1 && fail "rm removed the model in use"
[ -f "$M/other.gguf" ] || fail "rm removed the model in use"
sh "$HERE/scripts/charsiu-rm" big.gguf.part > "$T/l" 2>&1 || { cat "$T/l"; fail "rm of a partial"; }
[ ! -f "$M/big.gguf.part" ] || fail "rm left the partial"
echo "ok  list marks the bare-name model and shows partials; rm keeps the one in use"

# ---- a model that is a symlink is listed at its target's size, not the link's
mkdir -p "$T/store"; head -c 3145728 /dev/zero > "$T/store/linked.gguf"
ln -s "$T/store/linked.gguf" "$M/linked.gguf"
sh "$HERE/scripts/charsiu-list" > "$T/l" 2>&1 || { cat "$T/l"; fail "charsiu list with a link"; }
grep -q '^linked.gguf  *3M ' "$T/l" || { cat "$T/l"; fail "a symlinked model was not sized by its target"; }
# and from inside the models directory a bare-name config still marks it
( cd "$M" && sh "$HERE/scripts/charsiu-list" ) > "$T/l" 2>&1
grep -q '^other.gguf .* \*$' "$T/l" || { cat "$T/l"; fail "list from inside the models directory lost the mark"; }
rm -f "$M/linked.gguf"
echo "ok  a symlinked model has its target's size; the mark holds from inside the models directory"

# ---- what is recommended, by SoC and RAM
rec() { CHARSIU_SOC=$1 CHARSIU_RAM_MB=$2 sh "$G" | grep '\[recommended\]' | awk '{print $1}' | tr '\n' ' '; }
r=$(rec rk3588 7800); [ "$r" = "llama3.2-1b-q8 qwen3-0.6b-q8 qwen3-1.7b-q8 " ] || fail "rk3588 8 GB: $r"
# the 1.7B q8 runs int4 (W4A8) there with its step table: 2693 MB peak (r486),
# so it fits a 4 GB board (it was the q4 there at w8a8)
r=$(rec rk3588 3900); [ "$r" = "llama3.2-1b-q8 qwen3-0.6b-q8 qwen3-1.7b-q8 " ] || fail "rk3588 4 GB: $r"
r=$(rec rk3576 3900); [ "$r" = "llama3.2-1b-q8 qwen3-0.6b-q8 qwen3-1.7b-q8 " ] || fail "rk3576 4 GB: $r"
r=$(rec rk3576 2800); [ "$r" = "llama3.2-1b-q8 qwen3-0.6b-q8 qwen3-1.7b-q4 " ] || fail "rk3576 3 GB: $r"
r=$(rec rk3576 1900); [ "$r" = "qwen3-0.6b-q8 " ] || fail "rk3576 2 GB: $r"
# THE 0.6B Q4_0 DOES NOT CHAT ON AN RK3576: never recommended there, even when
# the q8 does not fit, and marked in the list
r=$(rec rk3576 1500); [ "$r" = "" ] || fail "rk3576 1.5 GB recommended: $r"
CHARSIU_SOC=rk3576 CHARSIU_RAM_MB=7800 sh "$G" | grep -q '^  qwen3-0.6b-q4 .*\[not here\]' \
	|| fail "qwen3-0.6b-q4 was not marked on an rk3576"
CHARSIU_SOC=rk3588 CHARSIU_RAM_MB=7800 sh "$G" | grep -q '^  qwen3-0.6b-q4 .*\[not here\]' \
	&& fail "qwen3-0.6b-q4 was marked on an rk3588"
r=$(rec other 16000); [ -z "$r" ] || fail "no NPU: $r"
CHARSIU_SOC=rk3576 CHARSIU_RAM_MB=1900 sh "$G" | grep -q '^  qwen3-1.7b-q8 .*\[may not fit: ~2.6G RAM\]' || fail "a row too big was not marked"
# the RK3588 makes int8 from an int4 file, twice its size: about 2.7x (r446)
CHARSIU_SOC=rk3588 CHARSIU_RAM_MB=3000 sh "$G" | grep -q '^  qwen3-1.7b-q4 .*\[may not fit: ~2.7G RAM\]' \
	|| fail "an rk3588 q4 row was not sized at 2.75x"
first=$(echo "" | CHARSIU_SOC=rk3588 CHARSIU_RAM_MB=7800 sh "$G" --wizard 2>&1 | sed -n 's/^ *1) \([^ ]*\) .*/\1/p')
[ "$first" = qwen3-0.6b-q8 ] || fail "the wizard's first row on an rk3588 is $first"
# THE WIZARD'S TOP ROW ON AN RK3576 IS THE 1.7B: it is the one that passed the
# chat check there (r481); the 0.6B comes second
w=$(printf 'q\n' | CHARSIU_PLAIN=1 CHARSIU_SOC=rk3576 CHARSIU_RAM_MB=3900 \
	CHARSIU_MODELS="$T/nomodels" timeout 10 sh "$G" --wizard 2>&1 | grep '^   1) ')
case "$w" in *qwen3-1.7b-q8*) ;; *) fail "rk3576 wizard top row: $w" ;; esac
w=$(printf 'q\n' | CHARSIU_PLAIN=1 CHARSIU_SOC=rk3576 CHARSIU_RAM_MB=2800 \
	CHARSIU_MODELS="$T/nomodels" timeout 10 sh "$G" --wizard 2>&1 | grep '^   1) ')
case "$w" in *qwen3-1.7b-q4*) ;; *) fail "rk3576 3 GB wizard top row: $w" ;; esac
# THE RK3566/RK3568: Qwen3-0.6B q8 is the validated one and the top row; the
# 1.7B q8 joins it on 4 GB and is never offered as its q4; a 1 GB board gets
# the 0.6B q4, the one thing that fits, and nothing is marked "not here"
r=$(rec rk356x 3800); [ "$r" = "qwen3-0.6b-q8 qwen3-1.7b-q8 " ] || fail "rk356x 4 GB: $r"
r=$(rec rk356x 1900); [ "$r" = "qwen3-0.6b-q8 " ] || fail "rk356x 2 GB: $r"
r=$(rec rk356x 970);  [ "$r" = "qwen3-0.6b-q4 " ] || fail "rk356x 1 GB: $r"
CHARSIU_SOC=rk356x CHARSIU_RAM_MB=1900 sh "$G" | grep -q '\[not here\]' \
	&& fail "a row was marked not here on an rk356x"
CHARSIU_SOC=rk356x CHARSIU_RAM_MB=1900 sh "$G" | grep -q '^  qwen3-1.7b-q8 .*\[may not fit: ~2.1G RAM\]' \
	|| fail "an rk356x row was not sized at 1.25x"
w=$(printf 'q\n' | CHARSIU_PLAIN=1 CHARSIU_SOC=rk356x CHARSIU_RAM_MB=3800 \
	CHARSIU_MODELS="$T/nomodels" timeout 10 sh "$G" --wizard 2>&1)
case "$(printf '%s\n' "$w" | grep '^   1) ')" in *qwen3-0.6b-q8*) ;; *) fail "rk356x wizard top row: $w" ;; esac
case "$w" in *"RK3566/RK3568, "*"the NPU runs the prompts of q8 files and the CPU the rest"*) ;;
	*) fail "rk356x wizard header: $w" ;; esac
echo "ok  recommendations: q8 on rk3588, q8 on rk3576 too (with its step table), q4 when RAM is short, never the 0.6B q4 on rk3576; the 0.6B q8 first on rk356x"

echo "GET_MODELS PASS"
