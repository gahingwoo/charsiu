#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""llama.cpp's old imatrix file (.imatrix, .dat) to charsiu's <calib>.sq.

    imatrix_sq.py IN OUT [FROM.sq]

An imatrix holds the sum of x*x per input channel; a .sq holds E[x*x] and E[x].
E[x] is written as 0, so the search has to run without
CHARSIU_NPU_W4_ACLIP_MEAN. llama.cpp leaves the output head out: tensors
FROM.sq has and IN lacks are copied from it."""
import struct
import sys


def imatrix(b):
    n, = struct.unpack_from("<i", b, 0)
    o, out = 4, {}
    if not 0 < n < 100000:
        raise SystemExit("not an old-format imatrix")
    for _ in range(n):
        ln, = struct.unpack_from("<i", b, o)
        name = b[o + 4:o + 4 + ln].decode()
        o += 4 + ln
        call, k = struct.unpack_from("<ii", b, o)
        v = struct.unpack_from("<%df" % k, b, o + 8)
        o += 8 + 4 * k
        out[name] = [x / max(call, 1) for x in v]
    return out


def sq(b):
    o, out = 0, {}
    while o + 88 <= len(b):
        k, = struct.unpack_from("<Q", b, o + 80)
        out[b[o:o + 80].rstrip(b"\0").decode()] = b[o + 88:o + 88 + 16 * k]
        o += 88 + 16 * k
    return out


def main():
    im = imatrix(open(sys.argv[1], "rb").read())
    rest = sq(open(sys.argv[3], "rb").read()) if len(sys.argv) > 3 else {}
    with open(sys.argv[2], "wb") as f:
        for name, v in im.items():
            f.write(struct.pack("<80sQ", name.encode(), len(v)))
            f.write(struct.pack("<%dd" % (2 * len(v)), *v, *([0.0] * len(v))))
        for name, raw in rest.items():
            if name not in im:
                f.write(struct.pack("<80sQ", name.encode(), len(raw) // 16) + raw)
                print("from the other file:", name)
        print(len(im), "tensors from the imatrix")


main()
