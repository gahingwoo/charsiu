#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The accuracy yardstick, on the desk and on a board: several corpora,
# longer contexts, top-1 agreement and KL against a reference run, and a set
# of greedy answer checks. Two steps:
#
#   tests/eval_suite.sh ref REF_MODEL REFDIR
#       the reference: run once, on the desk, with whatever arithmetic is
#       the yardstick (the plain CPU path on the best source file there is,
#       f16 where it exists). Writes REFDIR/<corpus>.ref (about 0.5 MB each),
#       REFDIR/qa.txt and REFDIR/MANIFEST (md5 of model, corpora, binary).
#
#   tests/eval_suite.sh run MODEL REFDIR [LABEL]
#       one ARM: its environment is the caller's CHARSIU_* variables and
#       nothing else. Prints one line a corpus (ppl, top-1 agreement with the
#       reference, KL) and the qa score, and appends them to
#       REFDIR/results.txt under LABEL.
#
# Copy REFDIR, the corpora and the binary to a board and the same run line
# scores the hardware. The reference files carry their token streams, so a
# reference from another tokenizer, corpus or length is refused, not scored.
#
# Environment for the script itself (not the arm):
#   PPL     the charsiu_ppl binary          (default build/charsiu_ppl)
#   HEAVY   a prefix for every model run    (the desk: HEAVY=~/bin/heavy)
#   N       tokens a corpus                 (default 1024; long.txt has ~500)
#   BATCH   --batch to score the batched path (default: the token loop)
#   CORPORA corpus files                    (default: the five below)
#   QA      the qa file, or "" to skip      (default tests/corpus/eval-qa.txt)
#
# A ppl belongs to its model FILE, corpus and length: the MANIFEST and every
# results line carry all three.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
C=$HERE/corpus
[ -d "$C" ] || C=$HERE		# a board kit keeps the corpora beside the script
PPL=${PPL:-$ROOT/build/charsiu_ppl}
HEAVY=${HEAVY:-}
N=${N:-1024}
BATCH=${BATCH:-}
CORPORA=${CORPORA:-"$C/long.txt $C/long2.txt $C/eval-manual.txt $C/eval-code.txt $C/eval-zh.txt"}
QA=${QA-$C/eval-qa.txt}

mode=${1:-}
model=${2:-}
refdir=${3:-}
label=${4:-arm}
[ -n "$mode" ] && [ -r "$model" ] && [ -n "$refdir" ] || {
	sed -n '5,30p' "$0" >&2
	exit 2
}
[ -x "$PPL" ] || { echo "no charsiu_ppl at $PPL" >&2; exit 2; }

md5() { md5sum "$1" | cut -c1-12; }
envs=$(env | grep '^CHARSIU_' | sort | tr '\n' ' ')

case "$mode" in
ref)
	mkdir -p "$refdir" || exit 2
	{
		echo "reference model $(basename "$model") md5 $(md5 "$model")"
		echo "binary $("$PPL" --version)  N $N  ${BATCH:-token loop}"
		echo "env $envs"
		for f in $CORPORA $QA; do echo "corpus $(basename "$f") md5 $(md5 "$f")"; done
	} > "$refdir/MANIFEST"
	for f in $CORPORA; do
		b=$(basename "$f" .txt)
		$HEAVY "$PPL" "$model" "$f" -n "$N" -c "$N" $BATCH \
			--ref-out "$refdir/$b.ref" > "$refdir/$b.ref.log" 2> "$refdir/$b.ref.err" ||
			{ echo "ref $b failed (see $refdir/$b.ref.err)" >&2; exit 1; }
		echo "ref $b: $(grep '^ppl' "$refdir/$b.ref.log")"
	done
	if [ -n "$QA" ]; then
		$HEAVY "$PPL" "$model" "$QA" --qa -c 256 > "$refdir/qa.txt" 2> "$refdir/qa.err" ||
			{ echo "qa failed (see $refdir/qa.err)" >&2; exit 1; }
		tail -1 "$refdir/qa.txt"
	fi
	;;
run)
	[ -r "$refdir/MANIFEST" ] || { echo "no reference in $refdir" >&2; exit 2; }
	# the corpora must be the files the reference was made on
	for f in $CORPORA $QA; do
		grep -q "^corpus $(basename "$f") md5 $(md5 "$f")\$" "$refdir/MANIFEST" ||
			{ echo "$f is not the file in $refdir/MANIFEST" >&2; exit 1; }
	done
	out=$refdir/run-$label
	mkdir -p "$out" || exit 2
	head="$label  $(basename "$model") md5 $(md5 "$model")  N $N ${BATCH:-loop}  env: $envs"
	echo "== $head" | tee -a "$refdir/results.txt"
	for f in $CORPORA; do
		b=$(basename "$f" .txt)
		$HEAVY "$PPL" "$model" "$f" -n "$N" -c "$N" $BATCH \
			--ref-in "$refdir/$b.ref" > "$out/$b.log" 2> "$out/$b.err" ||
			{ echo "  $b FAILED (see $out/$b.err)" | tee -a "$refdir/results.txt"; continue; }
		p=$(sed -n 's/^ppl \([0-9.]*\)  over \([0-9]*\).*/\1 \2/p' "$out/$b.log")
		set -- $p
		r=$(sed -n 's/^ref  top1 \([0-9.]*\) .* kl mean \([0-9.]*\)  p50 [0-9.]*  p99 \([0-9.]*\)  max \([0-9.]*\)  ref tail mass \([0-9.]*\).*/\1 \2 \3 \4 \5/p' "$out/$b.log")
		set -- $p $r
		printf '  %-12s ppl %9.4f  pos %4s  top1 %.4f  kl %.5f  p99 %.4f  max %.3f  tail %.4f  fnv %s\n' \
			"$b" "$1" "$2" "$3" "$4" "$5" "$6" "$7" \
			"$(grep -o 'fnv64 [0-9a-f]*' "$out/$b.err" | cut -d' ' -f2)" |
			tee -a "$refdir/results.txt"
	done
	if [ -n "$QA" ]; then
		$HEAVY "$PPL" "$model" "$QA" --qa -c 256 > "$out/qa.txt" 2> "$out/qa.err" ||
			echo "  qa FAILED (see $out/qa.err)" | tee -a "$refdir/results.txt"
		# a qa item counts only where the reference itself answers it
		awk 'FNR == NR { if ($1 == "qa" && $2 == "PASS") ok[$6] = 1; next }
		     $1 == "qa" && ($2 == "PASS" || $2 == "FAIL") && ($6 in ok) {
			n++; p += $2 == "PASS"; lp += $4 }
		     END { printf "  %-12s %d/%d of the items the reference answers, mean answer logp %.4f\n",
			   "qa", p, n, n ? lp / n : 0 }' "$refdir/qa.txt" "$out/qa.txt" |
			tee -a "$refdir/results.txt"
	fi
	;;
*)
	sed -n '5,30p' "$0" >&2
	exit 2
	;;
esac
