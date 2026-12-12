#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# IS A SELF-MADE STEP TABLE THE DESK'S TABLE?
#
#   sh tests/host_selfcal.sh MODEL.gguf [DESK.aclip]
#
# Runs build/charsiu_calibrate on MODEL (what llama_load runs on a board that
# has no table for it), then:
#   - with DESK.aclip (a table made on the desk by the aclip_pack.py recipe,
#     e.g. release aclip-1's): the steps after the header must be the same
#     bytes. The header differs only in its free-text note.
#   - always: charsiu_ppl on long.txt -n 64, the RK3576 int4 reference (A16,
#     group 1024), with the self-made table and, if given, with DESK.aclip:
#     the logits fnv64 must be equal. Without DESK.aclip it prints the hash
#     with the table and without one, so a second machine can be compared.
#
# Exit 0 when everything that could be compared was equal. Takes a model
# file and minutes of CPU: run it through ~/bin/heavy on the desk.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
M=${1:?usage: host_selfcal.sh MODEL.gguf [DESK.aclip]}
DESK=${2:-}
CAL=${CHARSIU_CALIBRATE:-$ROOT/build/charsiu_calibrate}
PPL=${CHARSIU_PPL:-$ROOT/build/charsiu_ppl}
T=$(mktemp -d) || exit 2
trap 'rm -rf "$T"' EXIT
rc=0

t0=$(date +%s)
env -u CHARSIU_ACLIP_DIR "$CAL" "$M" -o "$T/self.aclip" || { echo "host_selfcal: calibrate failed"; exit 1; }
echo "host_selfcal: calibrated in $(( $(date +%s) - t0 )) s wall"

if [ -n "$DESK" ]; then
	python3 -I - "$T/self.aclip" "$DESK" <<'EOF' || rc=1
import struct, sys, hashlib
def body(p):
    b = open(p, "rb").read()
    assert b[:8] == b"CSACLIP2", p
    tl, = struct.unpack_from("<I", b, 8)
    return b[12:12 + tl].decode(), b[12 + tl:]
(hs, bs), (hd, bd) = body(sys.argv[1]), body(sys.argv[2])
print("  self  %s  %s" % (hashlib.md5(bs).hexdigest(), hs))
print("  desk  %s  %s" % (hashlib.md5(bd).hexdigest(), hd))
if bs == bd:
    print("host_selfcal: steps IDENTICAL to the desk table (%d bytes)" % len(bs))
    sys.exit(0)
print("host_selfcal: steps DIFFER from the desk table (%d vs %d bytes)" % (len(bs), len(bd)))
sys.exit(1)
EOF
fi

hash() { # TABLE-or-0
	env -i PATH="$PATH" HOME="$T" CHARSIU_NO_WCACHE=1 CHARSIU_NPU=0 \
		CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024 \
		CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_A16=1 CHARSIU_THREADS=3 \
		CHARSIU_NPU_W4_ACLIP="$1" \
		"$PPL" "$M" "$ROOT/tests/corpus/long.txt" -n 64 2>&1 \
		| sed -n 's/.*fnv64 \([0-9a-f]*\).*/\1/p' | head -1
}
hs=$(hash "$T/self.aclip")
echo "  ppl fnv64 with the self-made table: ${hs:-NONE}"
if [ -n "$DESK" ]; then
	hd=$(hash "$DESK")
	echo "  ppl fnv64 with the desk table:      ${hd:-NONE}"
	if [ -n "$hs" ] && [ "$hs" = "$hd" ]; then
		echo "host_selfcal: logits IDENTICAL"
	else
		echo "host_selfcal: logits DIFFER"; rc=1
	fi
else
	h0=$(hash 0)
	echo "  ppl fnv64 with plain steps:         ${h0:-NONE}"
	[ -n "$hs" ] && [ "$hs" != "$h0" ] || { echo "host_selfcal: the table changed nothing"; rc=1; }
fi
exit $rc
