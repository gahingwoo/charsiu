#!/bin/sh
# serve_writes.sh: charsiu_serve writes to a connection with send() (CONN),
# never through the CRT's stream, and never with fprintf.
#
# On Windows the connection is a Winsock socket behind a CRT descriptor, and
# the UCRT's stdio on it lost writes: fprintf sent nothing (no status line,
# no body, HTTP/0.9 to the client), and fwrite/fputs dropped single bytes
# (the LF of a CR LF). Charsiu Desktop on the TaishanPi 4M, 2026-12-19; the
# RK3576 boards the same. Linux does not show it, so this checks the source.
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
# the stream calls go to CONN, which sends with send()
for m in 'define fputs(s, f)' 'define fputc(c, f)' 'define fwrite(p, s, n, f)' 'define fflush(f)' 'define fclose(f)' 'define ferror(f)'; do
	grep -qF "#$m" "$src" || { echo "serve_writes: FAIL, no #$m in $src"; exit 1; }
done
grep -q 'send(fileno(f), CONN.buf' "$src" || { echo "serve_writes: FAIL, CONN does not send() in $src"; exit 1; }
echo "serve_writes: ok, connection writes go through send()"
