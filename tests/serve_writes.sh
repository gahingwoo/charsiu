#!/bin/sh
# serve_writes.sh: charsiu_serve writes to a connection through out_printf,
# fputs, fputc and fwrite, never fprintf.
#
# On Windows the connection is a Winsock socket behind a CRT descriptor, and
# the UCRT's fprintf fails on that stream: the status line and every
# formatted body went missing, clients saw HTTP/0.9, and the error flag made
# the server stop as if the client had gone (Charsiu Desktop on the
# TaishanPi 4M and the RK3576 boards, 2026-12-19). Linux does not show it,
# so this checks the source.
#
# SPDX-License-Identifier: GPL-2.0-only
set -eu
src=${1:-tools/charsiu_serve.c}
bad=$(grep -nE '\bv?fprintf[[:space:]]*\([[:space:]]*(f|e->f|c->f|out)[[:space:]]*,' "$src" || true)
if [ -n "$bad" ]; then
	echo "serve_writes: FAIL, fprintf to the connection in $src:"
	printf '%s\n' "$bad"
	exit 1
fi
grep -q 'static int out_printf(FILE \*f' "$src" || { echo "serve_writes: FAIL, no out_printf in $src"; exit 1; }
echo "serve_writes: ok, no fprintf to the connection"
# and the connection is a binary stream (the CRT's text mode broke CR LF)
grep -q 'fdopen(fd, "r+b")' "$src" || { echo "serve_writes: FAIL, the connection is not opened \"r+b\" in $src"; exit 1; }
echo "serve_writes: ok, the connection is a binary stream"
