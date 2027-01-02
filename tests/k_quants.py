#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Write tests/k_quants.h: random blocks and ggml's own decoding of them.

Needs `pip install gguf` (and numpy). The header is checked in, so the test
does not. The scales are kept small, or the largest values would overflow a
half in no way that a real file does."""
import sys
import numpy as np
from gguf import GGMLQuantizationType as T, quants

HALVES = {"Q5_0": [(0, 22)], "Q5_1": [(0, 24), (2, 24)], "Q2_K": [(80, 84), (82, 84)],
          "Q3_K": [(108, 110)], "Q4_K": [(0, 144), (2, 144)], "Q5_K": [(0, 176), (2, 176)]}
SIZE = {"Q5_0": 22, "Q5_1": 24, "Q2_K": 84, "Q3_K": 110, "Q4_K": 144, "Q5_K": 176}
rng = np.random.default_rng(7)
out = ["/* made by tests/k_quants.py; do not edit */",
       "struct kcase { unsigned type; const unsigned char *raw; const float *val; };"]
rows = []
for n, size in SIZE.items():
    per = 32 if n.startswith("Q5_") and n != "Q5_K" else 256
    blocks = 512 // per
    raw = rng.integers(0, 256, blocks * size, dtype=np.uint8)
    for off, _ in HALVES[n]:
        for b in range(blocks):
            raw[b * size + off:b * size + off + 2] = np.frombuffer(
                np.float16(rng.uniform(-0.05, 0.05)).tobytes(), np.uint8)
    val = quants.dequantize(raw.reshape(2, -1), T[n]).astype(np.float32).ravel()
    assert val.size == 512
    out.append(f"static const unsigned char raw_{n}[] __attribute__((aligned(8))) = {{" +
               ",".join(map(str, raw)) + "};")
    out.append(f"static const float val_{n}[] = {{" + ",".join(float(v).hex() + "f" for v in val) + "};")
    rows.append(f"\t{{ {int(T[n])}, raw_{n}, val_{n} }},")
out += ["static const struct kcase cases[] = {"] + rows + ["};"]
open(sys.argv[1], "w").write("\n".join(out) + "\n")
