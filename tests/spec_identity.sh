#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Is speculative decoding bit-identical to the plain greedy loop, and did it
# actually speculate?
#
# THREE ARMS, AND THE THIRD ONE IS THE POINT. A verifier that accepts
# everything produces fluent text at a wonderful rate; a verifier that runs
# plain produces the right text at the old rate and a report line that reads
# as "speculation gained nothing". Neither is visible from the text alone.
#
#   plain       charsiu_run, greedy                          the reference
#   spec        --spec 3, prompt-lookup drafts               must match, AND
#                                                            must have accepted
#                                                            something
#   junk        --spec 3 with CHARSIU_SPEC_JUNK=1            must match, AND
#                                                            must have accepted
#                                                            (almost) nothing
#   auto        CHARSIU_SPEC=auto: the cost policy           must match, and
#                                                            must say what it
#                                                            did
#   auto x0.3   CHARSIU_SPEC=auto, passes priced at 0.3     must match, AND
#                                                            must have accepted
#                                                            something
#
# THE PLAIN ARM IS CHARSIU_SPEC=0 BY NAME, because unset is auto: it is
# the arm the whole test is measured against. Every arm must match it, on
# the desk and on the board: a verify row computes the same bits as a
# single step (charsiu_ppl's logits hash, token loop against --batch), so a
# mismatch anywhere is a broken verifier, not a near tie.
#
# WHY auto x0.3. With no NPU a pass runs its rows one at a time and costs
# w plain steps, so on the desk the policy correctly stops after its first
# probes and the unscaled auto arm is nearly plain. Pricing the passes at 0.3
# (CHARSIU_SPEC_VERIFY_SCALE) makes them look like the board's, so the paths
# that resume, choose a width and back off are the ones running, and their
# text still has to match. On the board the scale is not needed for that, and
# is harmless.
#
# The prompt asks for repetition so that prompt lookup has something to find:
# on open prose it mostly proposes nothing and this test could pass with an
# acceptance of zero, which would say nothing about the verifier.
#
# THIS NEEDS NO HARDWARE. On a machine with no NPU the batched forward runs a
# row at a time on the CPU, so the ORDER of the speculative pass is exercised
# and the batched MATMUL is not -- which is the same blind spot phase 2 has, and
# why the board round still has to run it. What this can prove is that the
# verification and the roll back are right; what it cannot is that the
# hardware batch at m = 4 is.
#
#   tests/spec_identity.sh MODEL_DIR [N_TOKENS]
#
# A model the batched forward refuses is reported and skipped: that is a fact
# about the model, and the runner says so on stderr.

set -u
# KV16, ATTN_PV_FMA (RK3588) AND NPU3588_LATTN (RK3588, from 1024 tokens) ARE
# ON BY DEFAULT since wf/w4-default and move the logits; every reference and
# equality here was taken without them, so the arms name them. Set any of
# them in the environment to measure it.
export CHARSIU_KV16="${CHARSIU_KV16-0}" CHARSIU_ATTN_PV_FMA="${CHARSIU_ATTN_PV_FMA-0}" \
	CHARSIU_NPU3588_LATTN="${CHARSIU_NPU3588_LATTN-0}"

# SOURCED HERE AND NOT FURTHER DOWN: board_clk.sh is what makes
# CHARSIU_RUN and CHARSIU_RUN_BIN two names for one knob, and this
# script picks its binary below. Sourcing it after that point set the
# alias too late to be read -- which is how round 414 measured the
# INSTALLED binary for twenty minutes while believing otherwise.
. "$(dirname "$0")/board_clk.sh"
# THE ENVIRONMENT IS THE SECOND WAY IN. The board's regress.sh calls
# this with no argument, having exported CHARSIU_BOARD_DIR, and a hard ${1:?}
# turned that into a usage line inside a pipeline -- so the section printed
# its heading and nothing else, and the regression carried on green. Same
# hole arch_sanity.sh had; censused by the property rather than the name.
DIR="${1:-${CHARSIU_BOARD_DIR:-}}"
if [ -z "$DIR" ]; then
	echo "spec_identity.sh: no model directory." >&2
	echo "  give one as \$1, or set CHARSIU_BOARD_DIR." >&2
	exit 2
fi
if [ ! -d "$DIR" ]; then
	echo "spec_identity.sh: $DIR is not a directory" >&2
	exit 2
fi
N="${2:-48}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROMPT="Repeat this sentence exactly three times, word for word: the quick brown fox jumps over the lazy dog."
# ON THE BOARD THERE IS NO MAKEFILE AND NO build/: the binaries sit beside
# this script in /opt/charsiu. The first board run of this died on
# "No rule to make target build/charsiu_run" before measuring anything.
RUN=${CHARSIU_RUN_BIN:-}
for c in "$ROOT/build/charsiu_run" "$ROOT/charsiu_run" "$(dirname "$0")/charsiu_run"; do
	[ -n "$RUN" ] && break
	[ -x "$c" ] && RUN=$c
done
if [ -z "$RUN" ] && [ -f "$ROOT/Makefile" ]; then
	make -C "$ROOT" build/charsiu_run >/dev/null && RUN="$ROOT/build/charsiu_run"
fi
[ -x "${RUN:-/nonexistent}" ] || { echo "no charsiu_run to test with"; exit 2; }
# NOT UNDER $ROOT/build. On the board ROOT is /opt and there is no build/,
# and a redirection that cannot open its file stops the whole command: phase
# 20's first board run ran the spec arm of ten models ZERO times and reported
# all ten as differing from plain.
ERR=${TMPDIR:-/tmp}/charsiu-spec.$$.err
trap 'rm -f "$ERR"' EXIT

# the generated text only: everything before the runner's own report
text() { sed '/^\[load /,$d'; }
# the [spec ...] line, and the accepted count out of it
specline() { grep '^\[spec ' | head -1; }
accepted() { sed -n 's/.*accepted \([0-9]*\).*/\1/p'; }

bad=0; n=0; skipped=0
for mdl in "$DIR"/*.gguf; do
	[ -e "$mdl" ] || continue
	# a vision projector is not a language model: the runner has nothing to
	# decode, and the board read it as "the arm ran plain and said nothing"
	case "$(basename "$mdl")" in mmproj-*) continue;; esac
	n=$((n + 1))
	name=$(basename "$mdl")
	# A MODEL THAT STOPS AT ONCE VERIFIES NOTHING. gemma-3-1b answers a
	# bare prompt with its end-of-turn token as the very first token, so
	# every arm commits one token and the identity is vacuous. Push it past
	# its own end: the text is then a continuation of a finished turn, which
	# is a poor answer and a perfectly good oracle -- the three arms still
	# have to agree on every token of it.
	# DECIDED ON THE PASS COUNT, NOT ON THE TEXT: the runner echoes the
	# prompt, so a word count of the output is never small.
	EXTRA=""
	spec=$("$RUN" "$mdl" -p "$PROMPT" -n "$N" --spec 3 2>"$ERR")
	np=$(printf '%s' "$spec" | specline | sed -n 's/.*: \([0-9]*\) passes.*/\1/p')
	if [ "${np:-0}" -le 2 ] && ! grep -q "refuses this model\|speculation is off" "$ERR"; then
		EXTRA="--ignore-eos"
		spec=$("$RUN" "$mdl" -p "$PROMPT" -n "$N" --spec 3 $EXTRA 2>"$ERR")
	fi
	plain=$(CHARSIU_SPEC=0 "$RUN" "$mdl" -p "$PROMPT" -n "$N" $EXTRA 2>/dev/null)
	if grep -q "refuses this model\|speculation is off" "$ERR"; then
		printf '  -- %-40s refused: %s\n' "$name" \
		    "$(sed -n 's/.*(\(.*\)).*/\1/p' "$ERR" | head -1)"
		skipped=$((skipped + 1))
		continue
	fi
	junk=$(CHARSIU_SPEC_JUNK=1 "$RUN" "$mdl" -p "$PROMPT" -n "$N" --spec 3 $EXTRA 2>/dev/null)
	auto=$(CHARSIU_SPEC=auto "$RUN" "$mdl" -p "$PROMPT" -n "$N" $EXTRA 2>/dev/null)
	autos=$(CHARSIU_SPEC=auto CHARSIU_SPEC_VERIFY_SCALE=0.3 "$RUN" "$mdl" -p "$PROMPT" -n "$N" $EXTRA 2>/dev/null)

	tp=$(printf '%s' "$plain" | text)
	ts=$(printf '%s' "$spec" | text)
	tj=$(printf '%s' "$junk" | text)
	ls=$(printf '%s' "$spec" | specline)
	lj=$(printf '%s' "$junk" | specline)
	as=$(printf '%s' "$ls" | accepted); as=${as:-0}
	aj=$(printf '%s' "$lj" | accepted); aj=${aj:-0}
	ta=$(printf '%s' "$auto" | text)
	tq=$(printf '%s' "$autos" | text)
	la=$(printf '%s' "$auto" | grep '^\[spec k=auto.*; policy: ' | head -1)
	lq=$(printf '%s' "$autos" | grep '^\[spec k=auto.*; policy: ' | head -1)
	aq=$(printf '%s' "$autos" | specline | accepted); aq=${aq:-0}

	ok=1
	if [ "$tp" != "$ts" ]; then
		echo "  $name: speculative text DIFFERS from plain greedy"
		printf '     plain: %.100s\n     spec:  %.100s\n' "$tp" "$ts"
		ok=0
	fi
	if [ "$tp" != "$tj" ]; then
		echo "  $name: text moved under JUNK drafts -- the verifier is not verifying"
		ok=0
	fi
	if [ -z "$ls" ]; then
		echo "  $name: no [spec ...] line -- the arm ran plain and said nothing"
		ok=0
	elif [ "$as" -lt 1 ]; then
		echo "  $name: identical text but ZERO drafts accepted -- this proved nothing"
		echo "     $ls"
		ok=0
	fi
	if [ "$aj" -gt 1 ]; then
		echo "  $name: junk drafts were accepted $aj times"
		ok=0
	fi
	if [ "$tp" != "$ta" ]; then
		echo "  $name: text under the DEFAULT (auto) DIFFERS from plain"
		printf '     plain: %.100s\n     auto:  %.100s\n' "$tp" "$ta"
		ok=0
	fi
	if [ "$tp" != "$tq" ]; then
		echo "  $name: text under auto x0.3 DIFFERS from plain"
		printf '     plain: %.100s\n     auto:  %.100s\n' "$tp" "$tq"
		ok=0
	fi
	if [ -z "$la" ] || [ -z "$lq" ]; then
		echo "  $name: an auto arm printed no [spec k=auto ...; policy: ...] line"
		ok=0
	elif [ "$aq" -lt 1 ]; then
		echo "  $name: auto x0.3 accepted ZERO drafts -- its resume path never ran"
		echo "     $lq"
		ok=0
	fi
	if [ $ok = 1 ]; then
		printf '  %-40s identical x5   %s%s\n' "$name" \
		    "$(printf '%s' "$ls" | sed 's/^\[spec k=3: //; s/\]$//')" \
		    "${EXTRA:+   (past its own end)}"
		printf '     auto:      %s\n     auto x0.3: %s\n' \
		    "$(printf '%s' "$la" | sed 's/.*; policy: //; s/; step.*//')" \
		    "$(printf '%s' "$lq" | sed 's/.*; policy: //; s/; step.*//')"
	else
		bad=$((bad + 1))
	fi
done
echo
echo "$n models, $skipped refused, $bad wrong"
exit "$bad"
