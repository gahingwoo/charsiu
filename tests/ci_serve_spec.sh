#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# tests/serve_spec.py on a CI runner: the CPU, the RK3588 and RK356x
# simulators, and faults put in on purpose, each of which it has to report.
set -eu
export SERVE_SPEC_LOG=1
make -s build/charsiu_serve build/charsiu_serve_r88sim build/charsiu_serve_r356sim
rc=0
time python3 -P tests/serve_spec.py build/charsiu_serve || rc=1
echo "=== RK3588 simulator"
time python3 -P tests/serve_spec.py build/charsiu_serve_r88sim \
	CHARSIU_SOC=rk3588 CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU3588_CORES=3 || rc=1
echo "=== RK356x simulator"
time python3 -P tests/serve_spec.py build/charsiu_serve_r356sim \
	CHARSIU_SOC=rk356x CHARSIU_NPU=1 || rc=1
[ $rc = 0 ] || { echo "the clean tree fails"; exit 1; }
unset SERVE_SPEC_LOG
echo "=== the test against faults"
fault() {	# WHAT FILE SED-EXPRESSION
	cp "$2" /tmp/clean.c
	sed -i "$3" "$2"
	cmp -s "$2" /tmp/clean.c && { echo "the fault did not apply: $1"; exit 1; }
	# the clean tree's stamp, or make empties build/ for a dirty one
	make -s CHARSIU_BUILD="$(cat build/.stamp)" build/charsiu_serve
	cp /tmp/clean.c "$2"
	if python3 -P tests/serve_spec.py build/charsiu_serve > /tmp/fault.txt 2>&1; then
		echo "NOT CAUGHT: $1"; rc=1; return
	fi
	echo "caught: $1"; grep -A3 -m2 FAIL /tmp/fault.txt | cut -c1-240
}
fault "the first draft is taken unread" src/llama.c \
	's/^\t\tif (x != drafts\[i\])$/\t\tif (i \&\& x != drafts[i])/'
fault "a refused draft stays in the cache" src/llama.c \
	's/llama_cache_truncate(s, pos0 + 1 + a);/llama_cache_truncate(s, pos0 + 2 + a);/'
fault "the last token of a reply never enters the cache" src/specrun.c \
	's/else if (st->pos + 1 == want/else if (0 \&\& st->pos + 1 == want/'
fault "the kept list takes tokens the client never got" tools/charsiu_serve.c \
	's/^\tif (spec_on) {$/\twhile (ipend < npend \&\& CACHED_N < ST->pos) CACHED[CACHED_N++] = pend[ipend++];\n&/'
fault "a pass's leftovers are sent after a stop string" tools/charsiu_serve.c \
	's/^\t\tif (e.hit) break;$/\t\tif (e.hit \&\& ipend == npend) break;/; s/\&\& !e.hit; i++/\&\& (!e.hit || ipend < npend); i++/'
fault "max_tokens is asked between passes only" tools/charsiu_serve.c \
	's/i < n_gen \&\& !e.gone/(i < n_gen || ipend < npend) \&\& !e.gone/'
fault "an end of turn inside a pass is not one" tools/charsiu_serve.c \
	's/if (tokenizer_is_eog(M.tk, tok)) {/if (ipend == npend \&\& tokenizer_is_eog(M.tk, tok)) {/'
fault "the window of a verify row starts one position late" src/llama.c \
	'/^static void attn_gqa_rows/,/^}/s/? pos + 1 - j->n_swa : 0;/? pos + 2 - j->n_swa : 0;/'
exit $rc
