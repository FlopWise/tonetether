"""Calibration: estimate the second moments of drift and content from calibration rollouts and write the file read by the editors.

Same quantities the editor sees: delta = mu_x - mu_ref, with mu_ref the anchor (mean of chunks early0..early1; --ref sink uses chunk 0).
  Sigma_c = E[delta delta^T] over chunks inside the training window (early0..early1): legitimate content change;
        optionally plus beta times the scene variation across prompts (--across_beta), for scenes that legitimately change over long horizons;
  Sigma_d = PSD(E[delta delta^T]_late - E[delta delta^T]_early), late = the last late_frac of the chunks: the part beyond normal change.
Usage: python -m analysis.calibrate --stats $RUNS/calib/sf_sink_60s --out $RUNS/calib/sf_60s.anchor.b0.calib.pt
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .common import list_stats, load_field, second_moment
from .drift_structure import psd, reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--early", default="1,6")
    ap.add_argument("--late_frac", type=float, default=0.5)
    ap.add_argument("--across_beta", type=float, default=0.0)
    ap.add_argument("--max_files", type=int, default=0)
    ap.add_argument("--first", type=int, default=0, help="index of the first file (sorted by name); with --max_files selects a subset")
    ap.add_argument("--ref", default="anchor", choices=["sink", "anchor"])
    args = ap.parse_args()
    files = list_stats(args.stats)
    files = files[args.first:]
    if args.max_files:
        files = files[:args.max_files]
    e0, e1 = (int(x) for x in args.early.split(","))
    L = torch.load(files[0], map_location="cpu", weights_only=False)["mu_k"].shape[1]
    out = {"sigma_d": {}, "sigma_c": {}, "mean_drift": {}}
    for kind in ("k", "v"):
        sds, scs, mds = [], [], []
        for l in range(L):
            mu = load_field(files, f"mu_{kind}", layer=l)         # [V, C, H, D]
            V, C, H, D = mu.shape
            delta = mu - reference(mu, args.ref, (e0, e1))
            late0 = int(C * (1 - args.late_frac))
            m_e = second_moment(delta[:, e0:e1 + 1].reshape(-1, H, D))
            m_l = second_moment(delta[:, late0:].reshape(-1, H, D))
            sc = m_e
            if args.across_beta > 0:
                acr = np.nanmean(mu[:, e0:e1 + 1], axis=1)
                acr = acr - acr.mean(0, keepdims=True)
                sc = sc + args.across_beta * second_moment(acr)
            sds.append(psd(m_l - m_e))
            scs.append(sc)
            mds.append(np.nanmean(delta[:, late0:], axis=(0, 1)))
            print(kind, l, f"tr Σd/tr Σc = {np.trace(sds[-1], axis1=-2, axis2=-1).sum() / np.trace(sc, axis1=-2, axis2=-1).sum():.3f}", flush=True)
        out["sigma_d"][kind] = torch.from_numpy(np.stack(sds)).float()
        out["sigma_c"][kind] = torch.from_numpy(np.stack(scs)).float()
        out["mean_drift"][kind] = torch.from_numpy(np.stack(mds)).float()
    # second moments: deviation of per-channel log sigma (per chunk) from its mean over the anchor window
    for kind in ("k", "v"):
        sds, scs = [], []
        for l in range(L):
            ls = np.log(np.clip(load_field(files, f"sd_{kind}", layer=l), 1e-6, None))
            V, C, H, D = ls.shape
            delta = ls - np.nanmean(ls[:, e0:e1 + 1], axis=1, keepdims=True)
            late0 = int(C * (1 - args.late_frac))
            m_e = second_moment(delta[:, e0:e1 + 1].reshape(-1, H, D))
            m_l = second_moment(delta[:, late0:].reshape(-1, H, D))
            sds.append(psd(m_l - m_e))
            scs.append(m_e)
        out.setdefault("sigma_d_ls", {})[kind] = torch.from_numpy(np.stack(sds)).float()
        out.setdefault("sigma_c_ls", {})[kind] = torch.from_numpy(np.stack(scs)).float()
        print(kind, "log-σ done", flush=True)
    out["meta"] = dict(stats=args.stats, files=len(files), first=args.first, early=[e0, e1], late_frac=args.late_frac, ref=args.ref,
                       across_beta=args.across_beta)
    torch.save(out, args.out)
    print("WROTE", args.out, json.dumps(out["meta"]))


if __name__ == "__main__":
    main()
