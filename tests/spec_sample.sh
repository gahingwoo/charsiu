#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Speculative SAMPLING end to end, on a real model: the text a sampled run
# commits under CHARSIU_SPEC_SAMPLE against the plain sampled loop's.
#
# tests/spec_sample.c proves the rule's distribution with no model; this asks
# whether the runner wires it the way that proof assumes -- the same seed
# stream, the same temperature and nucleus, the plain loop's first token, the
# cache rolled back. The match rule (CHARSIU_SPEC_SAMPLE=1) draws one number
# per committed token in order, so for a fixed seed its text IS the plain
# loop's, and that is an oracle as sharp as greedy's:
#
#   greedy      CHARSIU_SPEC=0, greedy                     the limit's reference
#   limit       --temp 1e-4, both rules, --spec 3          must match greedy
#   plain       CHARSIU_SPEC=0 --temp 0.7 --top-p 0.8      the reference
#   match       CHARSIU_SPEC_SAMPLE=1 --spec 3             must match, AND must
#                                                          have accepted
#   junk        match with CHARSIU_SPEC_JUNK=1             must match, and
#                                                          accept (almost)
#                                                          nothing
#   auto x0.3   match under the cost policy, passes priced must match
#               at 0.3 so its resume and widths run
#   residual    CHARSIU_SPEC_SAMPLE=2 --spec 3, twice      the two must agree
#                                                          (same seed, same
#                                                          widths); its text is
#                                                          not the plain loop's
#   unasked     --spec 3 --temp, no CHARSIU_SPEC_SAMPLE    must not speculate
#
#   tests/spec_sample.sh MODEL.gguf [N_TOKENS [SEEDS]]
#
# CHARSIU_RUN_BIN picks the binary (build/charsiu_run by default; the rk3588
# simulator build runs the NPU path on the desk). Needs a model, so it is
# exempt from make test (host_checks.sh), like spec_identity.sh.

set -u
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"
MDL="${1:-}"
[ -f "$MDL" ] || { echo "usage: spec_sample.sh MODEL.gguf [N [SEEDS]]" >&2; exit 2; }
N="${2:-48}"
SEEDS="${3:-7 11}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN=${CHARSIU_RUN_BIN:-$ROOT/build/charsiu_run}
[ -x "$RUN" ] || { echo "no charsiu_run at $RUN" >&2; exit 2; }
PROMPT="Repeat this sentence exactly three times, word for word: the quick brown fox jumps over the lazy dog."
OUT=${TMPDIR:-/tmp}/charsiu-specsample.$$
trap 'rm -f "$OUT".*' EXIT

# every run leaves its stdout in $OUT.o and its stderr in $OUT.e
text() { sed '/^\[load /,$d' "$OUT.o"; }
specline() { grep '^\[spec ' "$OUT.o" | head -1; }
accepted() { specline | sed -n 's/.*accepted \([0-9]*\).*/\1/p'; }

bad=0
say() { echo "  $*"; }
fail() { echo "  FAIL: $*"; bad=$((bad + 1)); }

CHARSIU_SPEC=0 "$RUN" "$MDL" -p "$PROMPT" -n "$N" -q >"$OUT.o" 2>"$OUT.e"
tg=$(text)
CHARSIU_SPEC=0 "$RUN" "$MDL" -p "$PROMPT" -n "$N" -q --temp 1e-4 --top-p 0.8 >"$OUT.o" 2>"$OUT.e"
tl=$(text)
if [ "$tg" != "$tl" ]; then
	say "plain sampling at temp 1e-4 is not greedy here (a near tie); the limit arms are skipped"
else
	for r in 1 2; do
		CHARSIU_SPEC_SAMPLE=$r "$RUN" "$MDL" -p "$PROMPT" -n "$N" -q \
			--temp 1e-4 --top-p 0.8 --spec 3 >"$OUT.o" 2>"$OUT.e"
		if [ "$(text)" != "$tg" ]; then
			fail "rule $r at temp 1e-4 differs from greedy"
		else
			say "limit rule $r: greedy text   $(specline | sed 's/^\[spec k=3: //; s/; sampled.*//')"
		fi
	done
fi

acc_total=0
for s in $SEEDS; do
	T="--temp 0.7 --top-p 0.8 --seed $s"
	CHARSIU_SPEC=0 "$RUN" "$MDL" -p "$PROMPT" -n "$N" -q $T >"$OUT.o" 2>"$OUT.e"
	tp=$(text)
	[ -n "$tp" ] || fail "seed $s: the plain sampled arm printed nothing"

	CHARSIU_SPEC_SAMPLE=1 "$RUN" "$MDL" -p "$PROMPT" -n "$N" -q $T --spec 3 >"$OUT.o" 2>"$OUT.e"
	a=$(accepted); a=${a:-0}; l=$(specline)
	if [ "$(text)" != "$tp" ]; then
		fail "seed $s: match text differs from plain sampling"
		printf '     plain: %.100s\n     match: %.100s\n' "$tp" "$(text)"
	elif [ -z "$l" ]; then
		fail "seed $s: match printed no [spec ...] line -- it ran plain"
	else
		say "seed $s match: identical   $(echo "$l" | sed 's/^\[spec k=3: //; s/; sampled.*//')"
	fi
	acc_total=$((acc_total + a))

	CHARSIU_SPEC_SAMPLE=1 CHARSIU_SPEC_JUNK=1 "$RUN" "$MDL" -p "$PROMPT" -n "$N" -q $T --spec 3 >"$OUT.o" 2>"$OUT.e"
	a=$(accepted); a=${a:-0}
	[ "$(text)" = "$tp" ] || fail "seed $s: text moved under JUNK drafts"
	[ "$a" -le 1 ] || fail "seed $s: junk drafts accepted $a times"

	CHARSIU_SPEC_SAMPLE=1 CHARSIU_SPEC=auto CHARSIU_SPEC_VERIFY_SCALE=0.3 \
		"$RUN" "$MDL" -p "$PROMPT" -n "$N" -q $T >"$OUT.o" 2>"$OUT.e"
	l=$(grep '^\[spec k=auto' "$OUT.o" | head -1)
	if [ "$(text)" != "$tp" ]; then
		fail "seed $s: match under auto x0.3 differs from plain sampling"
	elif [ -z "$l" ]; then
		fail "seed $s: auto printed no [spec k=auto ...] line"
	else
		say "seed $s auto x0.3: identical   $(echo "$l" | sed 's/.*; policy: //; s/; step.*//')"
	fi

	CHARSIU_SPEC_SAMPLE=2 "$RUN" "$MDL" -p "$PROMPT" -n "$N" -q $T --spec 3 >"$OUT.o" 2>"$OUT.e"
	r1=$(text); l=$(specline)
	CHARSIU_SPEC_SAMPLE=2 "$RUN" "$MDL" -p "$PROMPT" -n "$N" -q $T --spec 3 >"$OUT.o" 2>"$OUT.e"
	if [ "$(text)" != "$r1" ]; then
		fail "seed $s: residual does not reproduce"
	elif [ -z "$l" ]; then
		fail "seed $s: residual printed no [spec ...] line"
	else
		say "seed $s residual: reproduces   $(echo "$l" | sed 's/^\[spec k=3: //; s/; sampled.*//')"
	fi

	"$RUN" "$MDL" -p "$PROMPT" -n "$N" -q $T --spec 3 >"$OUT.o" 2>"$OUT.e"
	if [ -n "$(specline)" ] || [ "$(text)" != "$tp" ]; then
		fail "seed $s: --spec under --temp speculated without CHARSIU_SPEC_SAMPLE"
	fi
done
[ "$acc_total" -ge 1 ] || fail "match accepted ZERO drafts over every seed -- this proved nothing"

echo
[ "$bad" = 0 ] && echo "spec_sample.sh: ok" || echo "spec_sample.sh: $bad FAILED"
exit "$bad"
