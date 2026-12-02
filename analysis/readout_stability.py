"""Sample size needed by the tone readout A, and transfer across backbones.
Same procedure as analysis.color_subspace (per-chunk ridge regression of the tone change on the whitened deviation y, per layer and head, fit on even-numbered and tested on odd-numbered videos), but:
  1. fitting videos are added one by one in a fixed random order and A is solved at each count in --ns; reports the held-out head-mean R^2 and the overlap of Q with the full-data Q (||Q_n^T Q_all||^2_F / r, 1 = identical);
  2. with --xfer_calib / --xfer_basis of another backbone, its W and A predict this backbone's tone directly; reports the same R^2.
Usage: python -m analysis.readout_stability --calib runs/calib/sf_60s.anchor.b0.kap.calib.pt --root runs/dev/sf \
        --methods tc06_240s tc_kalcal_t05_pk_240s --ns 8 16 32 64 --xfer_calib runs/calib/cf_60s.anchor.b0.kap.calib.pt \
        --xfer_basis runs/calib/cf_dev.color.pt --out runs/analysis/readout_stability_sf.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from analysis.color_subspace import ANCHOR, chunk_tone, load
from ltavg.editors import gev_decomp


def tone_of(args):
    p, n = args
    t, ok = chunk_tone(p[:-9] + ".mp4", n)
    return t - t[ANCHOR].mean(0), ok


def sel_of(ok):
    s = torch.from_numpy(ok).clone()
    s[:ANCHOR.stop] = False
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ns", nargs="+", type=int, default=[8, 16, 32, 64])
    ap.add_argument("--ridge", type=float, default=0.1)
    ap.add_argument("--shrink", type=float, default=0.05)
    ap.add_argument("--xfer_calib", default=None)
    ap.add_argument("--xfer_basis", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    W = gev_decomp(torch.load(a.calib, map_location="cpu", weights_only=False)["sigma_d"]["v"],
                   torch.load(a.calib, map_location="cpu", weights_only=False)["sigma_c"]["v"], a.shrink)[0].double()
    Wx = Ax = None
    if a.xfer_calib:
        cx = torch.load(a.xfer_calib, map_location="cpu", weights_only=False)
        Wx = gev_decomp(cx["sigma_d"]["v"], cx["sigma_c"]["v"], a.shrink)[0].double()
        Ax = torch.load(a.xfer_basis, map_location="cpu", weights_only=False)["A"]["v"].double()
    items = [p for m in a.methods for p in sorted(glob.glob(os.path.join(a.root, m, "*.stats.pt"))) if os.path.exists(p[:-9] + ".mp4")]
    fit = [p for p in items if int(os.path.basename(p)[:4]) % 2 == 0]
    val = [p for p in items if int(os.path.basename(p)[:4]) % 2 == 1]
    order = np.random.default_rng(0).permutation(len(fit))
    fit = [fit[i] for i in order]
    ns = sorted({n for n in a.ns if n < len(fit)} | {len(fit)})
    lens = {p: load(p, W)[1] for p in items}
    with Pool(a.workers) as pool:
        tones = dict(zip(items, pool.map(tone_of, [(p, lens[p]) for p in items], chunksize=2)))
    print("decoded", len(items), flush=True)
    XtX = XtY = None
    As = {}
    for i, p in enumerate(fit, 1):
        y, _ = load(p, W)
        t, ok = tones[p]
        s = sel_of(ok)
        ys, ts = y[s], torch.from_numpy(t[s.numpy()])
        xx, xy = torch.einsum("clhi,clhj->lhij", ys, ys), torch.einsum("clhi,ck->lhik", ys, ts)
        XtX = xx if XtX is None else XtX + xx
        XtY = xy if XtY is None else XtY + xy
        if i in ns:
            lam = a.ridge * XtX.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
            As[i] = torch.linalg.solve(XtX + lam * torch.eye(XtX.shape[-1], dtype=XtX.dtype), XtY)
    Qall = torch.linalg.qr(As[len(fit)])[0]
    overlap = {n: float((torch.einsum("lhdr,lhds->lhrs", torch.linalg.qr(A)[0], Qall) ** 2).sum((-1, -2)).mean() / Qall.shape[-1]) for n, A in As.items()}
    sse = {n: torch.zeros(5, dtype=torch.float64) for n in As}
    sse_x = torch.zeros(5, dtype=torch.float64)
    sst = torch.zeros(5, dtype=torch.float64)
    for p in val:
        y, _ = load(p, W)
        t, ok = tones[p]
        s = sel_of(ok)
        ts = torch.from_numpy(t[s.numpy()])
        for n, A in As.items():
            sse[n] += ((torch.einsum("clhi,lhik->clhk", y[s], A).mean((1, 2)) - ts) ** 2).sum(0)
        if Wx is not None:
            yx, _ = load(p, Wx)
            sse_x += ((torch.einsum("clhi,lhik->clhk", yx[s], Ax).mean((1, 2)) - ts) ** 2).sum(0)
        sst += (ts ** 2).sum(0)
    res = dict(targets=["L", "a", "b", "C", "sdL"], n_fit_total=len(fit), n_val=len(val),
               by_n={str(n): dict(r2_avg_all_heads=(1 - sse[n] / sst).tolist(), subspace_overlap=overlap[n]) for n in As})
    if Wx is not None:
        res["xfer"] = dict(calib=a.xfer_calib, basis=a.xfer_basis, r2_avg_all_heads=(1 - sse_x / sst).tolist())
    print(json.dumps(res, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
