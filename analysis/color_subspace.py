"""Tone subspace: which directions of the whitened deviation of written V means from the anchor predict the global tone of the decoded frames, and how much motion-onset / drift energy falls into them.

Per chunk: y_c = W^T (mu_c - mu_anchor) (Sigma_c'-whitened generalized eigencoordinates, anchor = chunks 1-6),
t_c = change of the tone statistics of the decoded frames relative to the anchor [L*, a*, b*, mean chroma C*, std of L*] (CIELAB).
Ridge regression t ~ A^T y per layer and head (fit on even-numbered videos, test on odd-numbered ones); the column space of A is orthonormalized into Q ([L, H, D, r], r = 5).
A second pass gives, per video and 5 s segment, the total / in-Q energy of the segment-mean deviation (level) and of its change from the previous segment (change), and the mean tone.
Outputs: --out_basis ({"Q": {"v": Q}, "A": ..., "r2": ...}, used as KalmanEditor's color_basis) and --out (per-segment JSON).
Usage: python -m analysis.color_subspace --calib runs/calib/sf_60s.anchor.b0.kap.calib.pt --root runs/dev/sf \
        --methods tc06_240s tc_kalcal_t05_pk_240s --out runs/analysis/color_subspace_sf_dev.json \
        --out_basis runs/calib/sf_dev.color.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import av
import numpy as np
import torch

from eval.late_fidelity import srgb_to_lab
from ltavg.editors import gev_decomp

SEG_CHUNKS = 80 / 12          # one 5 s segment = 80 video frames ~ 6.67 chunks
ANCHOR = slice(1, 7)


def chunk_tone(path, n_chunks):
    """Per-chunk tone statistics [C, 5]: chunk 0 = video frames 0-8, chunk c >= 1 = frames 12c-3 ... 12c+8 (WAN VAE: 1 + 4(T-1) frames)."""
    acc = np.zeros((n_chunks, 5))
    cnt = np.zeros(n_chunks)
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i % 2:
                continue
            ch = 0 if i < 9 else (i + 3) // 12
            if ch >= n_chunks:
                break
            lab = srgb_to_lab(f.to_ndarray(format="rgb24")[::8, ::8]).reshape(-1, 3)
            acc[ch] += [*lab.mean(0), np.hypot(lab[:, 1], lab[:, 2]).mean(), lab[:, 0].std()]
            cnt[ch] += 1
    return acc / np.maximum(cnt, 1)[:, None], cnt > 0


def load(stats_path, W):
    st = torch.load(stats_path, map_location="cpu", weights_only=False)
    mu = st["mu_v"].double()                                                    # [C, L, H, D]
    ok = ~torch.isnan(mu).flatten(1).any(1)
    mu = mu[ok]
    return torch.einsum("lhdi,clhd->clhi", W, mu - mu[ANCHOR].mean(0)), int(ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ridge", type=float, default=0.1, help="ridge coefficient (relative to the mean diagonal of X^T X)")
    ap.add_argument("--shrink", type=float, default=0.05, help="shrinkage of Sigma_c (same as cfg.shrink at deployment)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out_basis", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    calib = torch.load(a.calib, map_location="cpu", weights_only=False)
    W, _, _ = gev_decomp(calib["sigma_d"]["v"], calib["sigma_c"]["v"], a.shrink)
    W = W.double()                                                              # [L, H, D, D]
    items = [(m, p) for m in a.methods for p in sorted(glob.glob(os.path.join(a.root, m, "*.stats.pt")))
             if os.path.exists(p[:-9] + ".mp4")]
    tone = {}
    XtX = XtY = None
    for m, p in items:
        y, n = load(p, W)
        t, ok = chunk_tone(p[:-9] + ".mp4", n)
        t = t - t[ANCHOR].mean(0)
        tone[p] = (t, ok)
        if int(os.path.basename(p)[:4]) % 2:
            continue
        sel = torch.from_numpy(ok).clone()
        sel[:ANCHOR.stop] = False
        ys, ts = y[sel], torch.from_numpy(t[sel.numpy()])
        xx = torch.einsum("clhi,clhj->lhij", ys, ys)
        xy = torch.einsum("clhi,ck->lhik", ys, ts)
        XtX = xx if XtX is None else XtX + xx
        XtY = xy if XtY is None else XtY + xy
        print("fit", m, os.path.basename(p), flush=True)
    D = XtX.shape[-1]
    lam = a.ridge * XtX.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    A = torch.linalg.solve(XtX + lam * torch.eye(D, dtype=XtX.dtype), XtY)         # [L, H, D, 5]
    Q, _ = torch.linalg.qr(A)                                                       # orthonormal basis of the column space [L, H, D, 5]
    # held-out check: per-head R^2 on odd-numbered videos (per target), and R^2 of the prediction averaged over all heads
    sse = torch.zeros(A.shape[:2] + (5,), dtype=torch.float64)
    sse_avg = torch.zeros(5, dtype=torch.float64)
    sst = torch.zeros(5, dtype=torch.float64)
    res = {}
    for m, p in items:
        y, n = load(p, W)
        t, ok = tone[p]
        if int(os.path.basename(p)[:4]) % 2:
            sel = torch.from_numpy(ok).clone()
            sel[:ANCHOR.stop] = False
            ts = torch.from_numpy(t[sel.numpy()])
            pr = torch.einsum("clhi,lhik->clhk", y[sel], A)
            sse += ((pr - ts[:, None, None]) ** 2).sum(0)
            sse_avg += ((pr.mean((1, 2)) - ts) ** 2).sum(0)
            sst += (ts ** 2).sum(0)
        nseg = int(n / SEG_CHUNKS)
        r = dict(e_tot=[], e_col=[], c_tot=[], c_col=[], tone=[])
        prev = None
        for s in range(nseg):
            lo, hi = int(round(s * SEG_CHUNKS)), int(round((s + 1) * SEG_CHUNKS))
            ys = y[lo:hi].mean(0)                                                   # [L, H, D]
            pc = torch.einsum("lhdr,lhd->lhr", Q, ys)
            r["e_tot"].append(float((ys * ys).sum(-1).mean()))
            r["e_col"].append(float((pc * pc).sum(-1).mean()))
            if prev is not None:
                dy = ys - prev
                dc = torch.einsum("lhdr,lhd->lhr", Q, dy)
                r["c_tot"].append(float((dy * dy).sum(-1).mean()))
                r["c_col"].append(float((dc * dc).sum(-1).mean()))
            prev = ys
            r["tone"].append([round(float(x), 3) for x in t[lo:hi][ok[lo:hi]].mean(0)] if ok[lo:hi].any() else None)
        res[f"{m}/{os.path.basename(p)[:-9]}"] = r
    r2 = 1 - sse / sst
    r2_avg = (1 - sse_avg / sst).tolist()
    summ = dict(r2_avg_all_heads=r2_avg, r2_best_head=r2.flatten(0, 1).max(0).values.tolist(),
                r2_layer_median=r2.median(1).values.tolist(), targets=["L", "a", "b", "C", "sdL"])
    print(json.dumps(summ, indent=1))
    os.makedirs(os.path.dirname(a.out_basis), exist_ok=True)
    torch.save({"Q": {"v": Q.float()}, "A": {"v": A.float()}, "r2": r2.float(), "summary": summ}, a.out_basis)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(summary=summ, videos=res), open(a.out, "w"))


if __name__ == "__main__":
    main()
