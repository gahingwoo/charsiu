#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
Desk model of the prompt pipeline (src/llama.c pipe_layers, LAG 1) for one
chunk of n rows split at h, to pick CHARSIU_PREFILL_PIPE_SPLIT.

Inputs are MEASURED on the board (r482, TaishanPi 4M, Qwen3-0.6B Q4_0, w8a8,
3 cores, 127-token prompt): the stage table of the unsplit, unpipelined chunk
(209.5 ms over 28 layers) and the end to end prompt of the default (even split,
203-205 ms) and of the unsplit chunk (218-220 ms).

What the table cannot say, and the model therefore carries as parameters:
  phi  the fixed part of a device round (a half of 64 rows costs
       phi + (1 - phi) * 64/128 of the full round)
  eta  the part of a round that is host work outside the overlap (quantising
       the input before the submit, slice sums and dequant after the wait)
Two unknowns and one calibration point (the default's 204 ms) cannot
determine both (memory: a fit can describe without determining). So the
model is run over a grid of (phi, eta) and only the pairs that reproduce the
default within 1 ms are kept; the answer is the h each of those pairs picks,
and the spread of that answer is the honest output.

The attention of rows [r0, r1) is split by keys (causal: row r reads r + 1
positions) plus a per-row part alpha. alpha = 0.07 is from one desk run of
tests/attn_tile.c --bench (64 rows at 0 against 63 at 64, one thread: 27% of
the total where keys alone give 25.6%).

    python3 tools/kit-p128/split_model.py [n]
"""
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 127
L = 28
FULL = 128          # the rows the stage table was taken at
TOTAL = 209.5       # ms, r482 stage table
OUTSIDE = 9.0       # ms, unsplit prompt (218.5) minus its layers (209.5)
DEF_MEASURED = 204.0
ALPHA = 0.07

pct = dict(norm1=1.1, qkv=15.35, rope=4.25, attn=24.15, o=12.25, res1=1.5,
           gu=20.3, silu=4.9, down=15.45, res2=0.75)
per_layer = {k: v / 100.0 * TOTAL / L for k, v in pct.items()}
ROUND = ['qkv', 'o', 'gu', 'down']


def keys(r0, r1):
    return sum(r + 1 for r in range(r0, r1))


def attn(r0, r1):
    a = per_layer['attn']
    return a * (ALPHA * (r1 - r0) / FULL + (1 - ALPHA) * keys(r0, r1) / keys(0, FULL))


def stage(c, op, rows, r0):
    f = rows / FULL
    if op == 0:
        return per_layer['rope'] * f + attn(r0, r0 + rows)
    if op == 1:
        return per_layer['res1'] * f
    if op == 2:
        return per_layer['silu'] * f
    return (per_layer['res2'] + per_layer['norm1']) * f


def rnd(op, rows, phi):
    return per_layer[ROUND[op]] * (phi + (1 - phi) * rows / FULL)


def pipeline(h, phi, eta, lag=1):
    rows = [h, N - h]
    r0 = [0, h]
    tot = 4 * L
    last = 2 * (tot - 1 + lag) + 2
    t = per_layer['norm1'] * N / FULL
    pc, pi = -1, 0
    for st in range(last + 1):
        c = st & 1
        i = (st - 1) // 2 - lag if c else st // 2
        dev = 0 <= i < tot
        d = rnd(i % 4, rows[c], phi) if dev else 0.0
        s = stage(pc, pi % 4, rows[pc], r0[pc]) if pc >= 0 else 0.0
        t += eta * d + max((1 - eta) * d, s)
        pc = c if dev else -1
        pi = i
    return t + OUTSIDE


def main():
    keep = []
    for phi10 in range(0, 19):
        for eta10 in range(0, 19):
            phi, eta = phi10 / 20, eta10 / 20
            d = pipeline(((N // 2) + 3) & ~3, phi, eta)
            if abs(d - DEF_MEASURED) <= 1.0:
                keep.append((phi, eta))
    print(f"n={N}: (phi, eta) pairs that reproduce the default's "
          f"{DEF_MEASURED:.0f} ms within 1 ms: {len(keep)}")
    hs = list(range(56, N - 23, 4))
    print("  phi  eta  " + " ".join(f"{h:6d}" for h in hs) + "   best")
    best = []
    for phi, eta in keep:
        row = [pipeline(h, phi, eta) for h in hs]
        b = hs[row.index(min(row))]
        best.append((b, row[hs.index(((N // 2) + 3) & ~3)] - min(row)))
        print(f"  {phi:.2f} {eta:.2f}  " + " ".join(f"{x:6.1f}" for x in row)
              + f"   h={b} (-{best[-1][1]:.1f} ms)")
    if best:
        bs = sorted(b for b, _ in best)
        gains = sorted(g for _, g in best)
        print(f"best h over the kept pairs: {bs[0]}..{bs[-1]} "
              f"(median {bs[len(bs) // 2]}); saving against the even split "
              f"{gains[0]:.1f}..{gains[-1]:.1f} ms")


if __name__ == '__main__':
    main()
