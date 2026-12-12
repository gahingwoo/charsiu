#!/usr/bin/env python3
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# The judge for tests/chat_quality.sh: reads ONE charsiu_run stdout and says
# whether the reply is the reply of a model that still talks.
#
#   chat_quality.py OUT_FILE EXPECT N_GEN
#
# Prints one line, "ok" or "FAIL: reason; reason ...", and exits 0 or 1. Plain python3
# with no imports outside the standard library, because the board has python3
# and nothing else.
#
# WHY NOT PERPLEXITY. On 2026-12-12 Qwen3-0.6B from the Q4_0 file, on the
# RK3576 int4 path (one scale per 1024 inputs, A16), answered "Hi" with
# "introducing the user introducing the user ..." and the capital of France
# with "cooperative cooperative ...". Its long.txt perplexity was 81 against
# llama.cpp's 44: worse, not alarming. A model that has stopped talking and a
# model that is a little worse read as the same kind of number there. Here
# they cannot: the checks below are about the TEXT, and a degenerate loop
# fails three of them at once.
#
# The thresholds were calibrated on the plain gguf path (CHARSIU_NPU=0, no
# quantiser) of Qwen3-0.6B Q8_0, Llama-3.2-1B Q4_0 and Qwen3-1.7B Q4_0,
# greedy and sampled, 90 replies: none broken, one missed answer (the 0.6B
# itself says 7 x 8 = 28 at full precision). Measured against them, the
# distinct-3-gram share never fell below 0.89 and no word passed 13% of a
# reply.
import re
import sys
from collections import Counter

# Distinct 3-grams as a share of all 3-grams, once there are D3_WORDS words.
# A loop says the same three words again and again: "cooperative" x22 is
# 0.10. A healthy reply that keeps returning to its subject is not a loop --
# Qwen3 thinking says "7 times 8" five times on its way to 56 -- and it stays
# at 0.89 or above on every healthy reply measured. A plain repeat COUNT could not
# tell those two apart; this can.
D3_MIN, D3_WORDS = 0.50, 12
# One word as a share of all words, once there are at least WORD_MIN words.
# Healthy: 13% at most.
WORD_SHARE, WORD_MIN = 0.30, 10
# One non-space character as a share of all of them: catches a loop that has
# no spaces in it ("，，，，" or a CJK syllable repeated), which the word
# checks cannot see.
CHAR_SHARE, CHAR_MIN = 0.35, 20
# A reply that ran to the token limit: its last TAIL words must not be mostly
# repeats of each other.
TAIL, TAIL_DISTINCT = 24, 0.40


def reply_of(raw):
    """The reply, without charsiu_run's summary lines after it."""
    cut = raw.rfind("\n\n[load ")
    text = raw[:cut] if cut >= 0 else raw
    m = re.search(r"\| gen (\d+) tok", raw[cut:] if cut >= 0 else "")
    return text, (int(m.group(1)) if m else -1)


def found(alt, low):
    """alt in the reply as a word of its own: "hi" is not in "think", "4" is
    not in "24"; "help*" is a prefix. CJK has no spaces to bound a word with, so it is a plain
    substring there."""
    if alt.isascii():
        tail = r"\w*" if alt.endswith("*") else r"(?!\w)"
        pat = r"(?<!\w)" + re.escape(alt.rstrip("*")) + tail
        return re.search(pat, low) is not None
    return alt in low


def words_of(text):
    return re.findall(r"\w+", text.lower())


def check(text, gen, expect, n_gen):
    """(broken, miss): every reason the reply is BROKEN -- empty, looping,
    a fragment -- and the missed answer, if it missed one."""
    bad = []
    miss = None
    body = text.strip()
    # A think block is a normal opening for Qwen3; judge what follows it.
    visible = re.sub(r"^<think>\s*", "", body)
    plain = re.sub(r"</?think>", " ", body)

    if not body:
        return ["empty reply"], None
    if not re.search(r"\w", plain):
        return ["no words at all, only %r" % body[:24]], None

    # A healthy reply opens a sentence: a capital, a digit, CJK, markdown or
    # punctuation. "introducing the user ..." opens with a lowercase fragment.
    first = visible[:1]
    if "a" <= first <= "z":
        bad.append("starts with a lowercase fragment %r" % visible[:24])

    if expect != "-":
        need, alts = expect.split(":", 1)
        alts = [a.lower() for a in alts.split("|")]
        low = plain.lower()
        hit = [a for a in alts if found(a, low)]
        want = 1 if need == "any" else int(need)
        if len(hit) < want:
            miss = "no answer (wanted %d of %s, found %d)" % (
                want, "|".join(alts), len(hit))

    w = words_of(plain)
    if len(w) >= D3_WORDS:
        g3 = Counter(tuple(w[i:i + 3]) for i in range(len(w) - 2))
        d3 = len(g3) / (len(w) - 2)
        if d3 < D3_MIN:
            g, c = g3.most_common(1)[0]
            bad.append("looping: %d%% of its 3-grams are distinct, %r x%d"
                       % (100 * d3, " ".join(g), c))
    if len(w) >= WORD_MIN:
        g, c = Counter(w).most_common(1)[0]
        if c > WORD_SHARE * len(w):
            bad.append("%r is %d%% of the words" % (g, 100 * c // len(w)))
    chars = [ch for ch in plain if not ch.isspace()]
    if len(chars) >= CHAR_MIN:
        g, c = Counter(chars).most_common(1)[0]
        if c > CHAR_SHARE * len(chars):
            bad.append("%r is %d%% of the characters" % (
                g, 100 * c // len(chars)))

    if gen >= n_gen and len(w) >= TAIL:
        tail = w[-TAIL:]
        if len(set(tail)) < TAIL_DISTINCT * TAIL:
            bad.append("ran to the %d-token limit looping (%d distinct "
                       "in the last %d words)" % (n_gen, len(set(tail)), TAIL))
    return bad, miss


def main():
    if len(sys.argv) != 4:
        sys.stderr.write("usage: chat_quality.py OUT_FILE EXPECT N_GEN\n")
        return 2
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        raw = f.read()
    text, gen = reply_of(raw)
    if gen < 0:
        print("FAIL: no summary line, charsiu_run did not finish")
        return 1
    bad, miss = check(text, gen, sys.argv[2], int(sys.argv[3]))
    if bad:
        print("FAIL: " + "; ".join(bad + ([miss] if miss else [])))
        return 1
    if miss:
        print("MISS: " + miss)
        return 3
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
