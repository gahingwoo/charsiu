#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
GPTQ for the RK3576 int4 path, in the format the board already runs.

The NPU path's int4 weights are codes in [-8, 7] and one fp32 scale per row per
group of K (the group is CHARSIU_NPU_W4_GROUP, which the board pins to 1024).
The built-in quantiser picks the scale as (signed value of largest magnitude)
/ -8 and rounds every weight to nearest. This tool keeps EXACTLY that scale
layout -- same group, same number of scales, same dispatch on the board -- and
changes only which code each weight gets: GPTQ rounds one input column at a
time and pushes the error onto the columns it has not reached yet, through the
inverse Hessian of calibration activations. Nothing changes at run time.

It writes the v2 CHARSIU_W4_FILE format (npuquant.c): magic "CHW4GQ02", a u32
length of free text, then per tensor name[80], n, k, grp (u64), n*k int8 codes
and n*(k/grp) fp32 scales, scale[row*ngrp+g].

THE CONTROL COMES FIRST. --rtn writes the built-in quantiser's own codes and
scales (same float32 arithmetic, same tie rule); loaded through the file, the
ppl and the logits hash must be bit-identical to the run without the file. A
GPTQ number is only believed after that control held on the same binary.

Usage:
    # 1. vectors: the CPU reference records what each NPU tensor sees
    CHARSIU_NPU=0 CHARSIU_NPU_QUANT=1 CHARSIU_CALIB=cal CHARSIU_CALIB_X=1 \\
      CHARSIU_CALIB_N=1024 charsiu_ppl MODEL.gguf calib.txt -c 1024 -n 1024
    # 2. quantise
    gptq_w4g.py cal.x[,cal2.x...] MODEL.gguf out.w4g [--src SRC.gguf] [--group 1024]
                [--damp 0.01] [--actorder] [--rtn] [--only SUBSTR]
                [--clip] [--noerr] [--nx N] [--holdout F]
                [--resume PARTIAL.w4g]  (same settings; copies its whole records)
    # 3. run, with the board's own settings plus
    CHARSIU_W4_FILE=out.w4g

CALIBRATE ON SEVERAL TEXTS AND MORE TOKENS THAN THE WIDEST k CAN USE. Measured
on Qwen3-1.7B-Q4_0 (ffn_down k = 6144), desk board config, -n 300: 512 tokens
of one book gave long.txt 37.80 -> 30.23 but a held-out text 52.09 -> 106.06,
twice as bad as no GPTQ at all; 2044 tokens from four books (four dumps of
512, summed here) gave 37.80 -> 27.46 and 52.09 -> 29.45. With fewer vectors
than k, H is singular beyond the 1% damping and GPTQ fits the null space.

--src takes the weights to quantise from another file of the same model (a
Q8_0 or f16 gguf); the codes are still written for MODEL.gguf's tensor names
and shapes, and every other weight still comes from MODEL.gguf at run time.
"""
import hashlib
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Desktop/llama.cpp-ref/gguf-py"))
from gguf import GGUFReader            # noqa: E402
from gguf.quants import dequantize     # noqa: E402

MAGIC = b"CHW4GQ02"


def read_vectors(path):
    """{name: (n, k, offset, cnt)}; the vectors are memory mapped on demand."""
    out = {}
    with open(path, "rb") as f:
        while True:
            nm = f.read(80)
            if len(nm) < 80:
                break
            n, k, cnt = struct.unpack("<QQI", f.read(20))
            off = f.tell()
            out[nm.split(b"\0")[0].decode()] = (n, k, off, cnt)
            f.seek(cnt * k * 4, 1)
    return out


def load_x(path, off, cnt, k):
    return np.memmap(path, dtype="<f4", mode="r", offset=off,
                     shape=(cnt, k))


def charsiu_group(k, want):
    """The group npu_tensor_build picks for a four bit tensor (FIT off)."""
    g = want if want else k
    if g == 0 or g > k:
        g = k
    if k % g:
        g = k
    return g


def charsiu_scales(W, grp, shrink=None):
    """d = (signed value of largest |w|, first one) / -8, per row per group,
    in float32 exactly as quant_rows computes it. shrink (n, ngrp) optional."""
    n, k = W.shape
    ng = k // grp
    Wg = W.reshape(n, ng, grp)
    idx = np.abs(Wg).argmax(axis=2)      # first occurrence, like the C loop
    vmax = np.take_along_axis(Wg, idx[:, :, None], axis=2)[:, :, 0]
    d = (vmax.astype(np.float32) / np.float32(-8.0)).astype(np.float32)
    if shrink is not None:
        d = (d * shrink).astype(np.float32)
    return d


def inv_scale(d):
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0))
    return idv.astype(np.float32)


def rtn(W, d, grp):
    """The built-in quantiser: lrintf(row[i] * id) in float32, clamp."""
    n, k = W.shape
    idv = np.repeat(inv_scale(d), grp, axis=1)
    q = np.rint(W.astype(np.float32) * idv)
    return np.clip(q, -8, 7).astype(np.int8)


def dequant(Q, d, grp):
    return Q.astype(np.float64) * np.repeat(d.astype(np.float64), grp, axis=1)


def gptq_prep(H, damp, actorder):
    """The column order and U, upper triangular with U^T U = H^-1 (the
    reference implementation's cholesky -> cholesky_inverse -> cholesky
    upper). Shared by every row: GPTQ treats output rows independently."""
    k = H.shape[0]
    H = H.copy()
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    perm = np.argsort(-np.diag(H), kind="stable") if actorder \
        else np.arange(k)
    H = H[np.ix_(perm, perm)]
    H[np.diag_indices(k)] += damp * np.mean(np.diag(H))
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    return perm, dead, U


def gptq(W, prep, d, grp, block=128, rows=8192):
    """GPTQ with fixed (static) scales d (n, ngrp). Returns int8 codes.
    Rows are independent given H, so they go in chunks to bound memory
    (the output head is 151936 rows)."""
    perm, dead, U = prep
    n, k = W.shape
    gidx = perm // grp                    # group of each processed column
    idv32 = inv_scale(d)
    dd = d.astype(np.float64)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(k)
    Qall = np.empty((n, k), dtype=np.int8)
    for r0 in range(0, n, rows):
        r1 = min(r0 + rows, n)
        Wc = W[r0:r1].astype(np.float64)
        Wc[:, dead] = 0.0
        Wc = Wc[:, perm]
        Q = np.empty((r1 - r0, k), dtype=np.int8)
        for i1 in range(0, k, block):
            i2 = min(i1 + block, k)
            W1 = Wc[:, i1:i2].copy()
            E1 = np.zeros_like(W1)
            U1 = U[i1:i2, i1:i2]
            for j in range(i2 - i1):
                g = gidx[i1 + j]
                w = W1[:, j]
                # float32 product and rounding, like the built-in quantiser
                q = np.clip(np.rint(w.astype(np.float32)
                                    * idv32[r0:r1, g]), -8, 7)
                Q[:, i1 + j] = q.astype(np.int8)
                e = (w - q * dd[r0:r1, g]) / U1[j, j]
                W1[:, j:] -= np.outer(e, U1[j, j:])
                E1[:, j] = e
            Wc[:, i2:] -= E1 @ U[i1:i2, i2:]
        Qall[r0:r1] = Q[:, inv]
    return Qall


def out_err(W, Q, d, grp, H, rows=8192):
    """sqrt(tr(E H E^T) / tr(W H W^T)): output weighted relative error of
    the codes Q at scales d, dequantised a chunk at a time."""
    a = b = 0.0
    for r0 in range(0, W.shape[0], rows):
        Wc = np.asarray(W[r0:r0 + rows], dtype=np.float64)
        E = Wc - dequant(Q[r0:r0 + rows], d[r0:r0 + rows], grp)
        a += float(np.sum((E @ H) * E))
        b += float(np.sum((Wc @ H) * Wc))
    return float(np.sqrt(a / max(b, 1e-30)))


def clip_search(W, H, grp, grid):
    """Per row, per group: the shrink of the built-in scale that minimises the
    OUTPUT error of RTN under H's diagonal block -- not the weight error,
    which is the objective that measured worse (npuquant.c, W4_CLIP)."""
    n, k = W.shape
    ng = k // grp
    best = np.ones((n, ng), dtype=np.float32)
    bestv = np.full((n, ng), np.inf)
    for s in grid:
        sh = np.full((n, ng), s, dtype=np.float32)
        d = charsiu_scales(W, grp, sh)
        E = W - dequant(rtn(W, d, grp), d, grp)
        for g in range(ng):
            sl = slice(g * grp, (g + 1) * grp)
            Eg = E[:, sl]
            v = np.einsum("ij,jk,ik->i", Eg, H[sl, sl], Eg)
            m = v < bestv[:, g]
            bestv[m, g] = v[m]
            best[m, g] = s
    return best


def read_done(path):
    """Complete records of a w4g file an interrupted run left: {name: bytes}.
    A record cut short at the end is dropped, so it is redone."""
    done = {}
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            return done
        (ln,) = struct.unpack("<I", f.read(4))
        f.read(ln)
        while True:
            hdr = f.read(80 + 24)
            if len(hdr) < 104:
                break
            n, k, grp = struct.unpack("<QQQ", hdr[80:])
            body = f.read(n * k + n * (k // grp) * 4)
            if len(body) < n * k + n * (k // grp) * 4:
                break
            done[hdr[:80].split(b"\0")[0].decode()] = hdr + body
    return done


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 1
    xpath, mpath, opath = sys.argv[1:4]
    group = arg("--group", 1024, int)
    damp = arg("--damp", 0.01, float)
    only = arg("--only")
    src = arg("--src")
    nmax = arg("--nx", 0, int)
    holdout = arg("--holdout", 0.0, float)
    actorder = "--actorder" in sys.argv
    do_rtn = "--rtn" in sys.argv
    do_clip = "--clip" in sys.argv
    noerr = "--noerr" in sys.argv
    resume = arg("--resume")
    done = read_done(resume) if resume else {}

    # several calibration dumps, comma separated: H is built from all of
    # them, a file at a time, so no more than one tensor's vectors are in
    # memory at once
    xpaths = xpath.split(",")
    xall = [read_vectors(p) for p in xpaths]
    xs = xall[0]
    rm = GGUFReader(mpath)
    rs = GGUFReader(src) if src else rm
    by_m = {t.name: t for t in rm.tensors}
    by_s = {t.name: t for t in rs.tensors}

    text = (f"gptq_w4g model={os.path.basename(mpath)} md5={md5(mpath)} "
            f"src={os.path.basename(src) if src else 'model'} "
            f"calib={os.path.basename(xpath)} group={group} damp={damp} "
            f"actorder={int(actorder)} rtn={int(do_rtn)} "
            f"clip={int(do_clip)} nx={nmax} holdout={holdout}").encode()
    print(text.decode())
    sum_r = sum_g = 0.0
    cnt = 0
    t0 = time.time()
    with open(opath, "wb") as out:
        out.write(MAGIC)
        out.write(struct.pack("<I", len(text)))
        out.write(text)
        for name, (n, k, off, nx) in xs.items():
            if only and only not in name:
                continue
            if name in done:
                out.write(done[name])
                print(f"  {name:<28} taken from {os.path.basename(resume)}")
                continue
            tm, ts = by_m.get(name), by_s.get(name)
            if tm is None or ts is None:
                print(f"  {name}: not in the gguf, skipped")
                continue
            W = dequantize(ts.data, ts.tensor_type).astype(np.float32)
            W = W.reshape(-1, W.shape[-1])
            if W.shape != (n, k):
                print(f"  {name}: gguf is {W.shape}, calibration says "
                      f"{(n, k)}, skipped")
                continue
            grp = charsiu_group(k, group)
            if len(xpaths) > 1:
                H = np.zeros((k, k))
                nxs = 0
                for p, xd in zip(xpaths, xall):
                    if name not in xd:
                        continue
                    _, _, o2, c2 = xd[name]
                    X = np.asarray(load_x(p, o2, c2, k), dtype=np.float64)
                    H += X.T @ X
                    nxs += len(X)
                H /= max(nxs, 1)
                Hh = H
                Xf, Xh = range(nxs), ()
            else:
                X = np.asarray(load_x(xpath, off, nx, k), dtype=np.float64)
                if nmax:
                    X = X[:nmax]
                nh = len(X) - int(len(X) * holdout)
                Xf, Xh = X[:nh], X[nh:]
                H = (Xf.T @ Xf) / max(len(Xf), 1)
                Hh = (Xh.T @ Xh) / max(len(Xh), 1) if len(Xh) else H

            shrink = clip_search(W, H, grp, [1.0, 0.95, 0.9, 0.85, 0.8]) \
                if do_clip else None
            d0 = charsiu_scales(W, grp)
            d = charsiu_scales(W, grp, shrink)
            # the RTN codes are only needed as the control or for the error
            # report; on the output head they are a second copy of W
            Qr = rtn(W, d0, grp) if (do_rtn or not noerr) else None
            if do_rtn:
                Q, d = Qr, d0
            else:
                Q = gptq(W, gptq_prep(H, damp, actorder), d, grp)
            if noerr:
                er = eg = 0.0
            else:
                er = out_err(W, Qr, d0, grp, Hh)
                eg = out_err(W, Q, d, grp, Hh)
            sum_r += er
            sum_g += eg
            cnt += 1
            print(f"  {name:<28} n={n:<6} k={k:<5} grp={grp:<5} x={len(Xf)}"
                  f"/{len(Xh)}  rel err rtn {er:.4f} -> {eg:.4f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
            out.write(name.encode().ljust(80, b"\0"))
            out.write(struct.pack("<QQQ", n, k, grp))
            out.write(np.ascontiguousarray(Q, dtype=np.int8).tobytes())
            out.write(np.ascontiguousarray(d, dtype="<f4").tobytes())
    if cnt:
        print(f"mean rel err rtn {sum_r / cnt:.4f} -> {sum_g / cnt:.4f} "
              f"over {cnt} tensors ({'held out' if holdout else 'in sample'})")
    print(f"wrote {opath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
