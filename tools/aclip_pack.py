#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
Seal a CHARSIU_NPU_W4_ACLIP step table to the model file it was recorded on.

A table (npuquant.c, ACLIP_TABLE_MAGIC "CSACLIP2") is the step the ACLIP search
chose for every row and group of every int4 tensor. charsiu reads it beside the
model, as <model>.gguf.aclip, and uses it only when the text in its header
names the md5 and size of the gguf on disk; a table for another file would put
one model's steps on another's weights. CHARSIU_NPU_W4_ACLIP_DUMP writes the
table with an empty text; this fills the text in and checks the records.

Usage:
    # 1. statistics from calibration text that is not an evaluation text
    CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024 \\
      CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_A16=1 CHARSIU_CALIB=cal \\
      charsiu_ppl MODEL.gguf calib.txt -n 400          # writes cal.sq
    # 2. the search, once, on the desk, in the board's configuration
    ... CHARSIU_NPU_W4_ACLIP=cal.sq CHARSIU_NPU_W4_ACLIP_MEAN=1 \\
      CHARSIU_NPU_W4_ACLIP_DUMP=raw.aclip charsiu_ppl MODEL.gguf x.txt -n 2
    # 3. seal
    aclip_pack.py MODEL.gguf raw.aclip MODEL.gguf.aclip --note "calib=..."
"""
import argparse
import hashlib
import os
import struct
import sys

MAGIC = b"CSACLIP2"


def records(buf, off):
    """yield (name, n, k, grp, nsteps) and check every record is whole"""
    while off < len(buf):
        if off + 80 + 24 > len(buf):
            raise SystemExit("a record is cut short at byte %d" % off)
        name = buf[off:off + 80].split(b"\0", 1)[0].decode()
        n, k, grp = struct.unpack_from("<QQQ", buf, off + 80)
        ngrp = (k + grp - 1) // grp if grp else 1
        off += 104 + 4 * n * ngrp
        if off > len(buf):
            raise SystemExit("%s: its steps are cut short" % name)
        yield name, n, k, grp, n * ngrp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("raw", help="what CHARSIU_NPU_W4_ACLIP_DUMP wrote")
    ap.add_argument("out")
    ap.add_argument("--note", default="", help="free text for the header")
    a = ap.parse_args()

    buf = open(a.raw, "rb").read()
    if buf[:8] != MAGIC:
        raise SystemExit("%s is not a step table" % a.raw)
    tl, = struct.unpack_from("<I", buf, 8)
    body = 12 + tl
    recs = list(records(buf, body))
    if not recs:
        raise SystemExit("%s holds no tensors" % a.raw)

    h = hashlib.md5()
    with open(a.model, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    text = "md5=%s size=%d model=%s tensors=%d %s" % (
        h.hexdigest(), os.path.getsize(a.model), os.path.basename(a.model),
        len(recs), a.note)
    text = text.strip().encode()
    with open(a.out, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(text)) + text + buf[body:])
    grps = sorted({r[3] for r in recs})
    print("%s: %d tensors, group %s, %d steps; %s" % (
        a.out, len(recs), ",".join(map(str, grps)),
        sum(r[4] for r in recs), text.decode()), file=sys.stderr)


if __name__ == "__main__":
    main()
