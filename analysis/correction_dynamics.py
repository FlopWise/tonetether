"""Temporal dynamics of correction laws: replay the laws offline on the same delta sequences and compare the corrections they inject into the cache.

delta_n = mu(chunk n) - mu_ref (anchor reference, mean of chunks 1..6 inside the training window), steady state (chunk >= 7).
Correction laws u_n:
  iso(τ)      u = τ δ_n
  wiener(β)   u = G_β δ_n
  kalman(q)   u = d_hat_n (the recursion of editors.KalmanEditor, one update per chunk)
Metrics (mean over heads and layers):
  mag  = E||u_n||^2 / E||delta_n||^2                  correction magnitude
  hf   = E||u_n - u_{n-1}||^2 / E||delta_n - delta_{n-1}||^2   share of frame-to-frame (high-frequency) content: static laws inject the fluctuation of delta as is
  late_res = E||delta_n - u_n||^2 (second half) / E||delta_n||^2 (second half)  residual deviation in the second half
Usage: python -m analysis.correction_dynamics --stats <sink run directory> --calib <file> --out <json>
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from ltavg.editors import gev_decomp

from .common import list_stats, load_field


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0,5,10,15,20,25,29")
    ap.add_argument("--q", default="0.3,1,3")
    ap.add_argument("--nref", type=float, default=100.0)
    ap.add_argument("--shrink", type=float, default=0.05)
    args = ap.parse_args()
    files = list_stats(args.stats)
    calib = torch.load(args.calib, map_location="cpu", weights_only=False)
    qs = [float(x) for x in args.q.split(",")]
    res = {}
    for kind in ("k", "v"):
        Sd_all = calib["sigma_d"][kind].double().numpy()
        Sc_all = calib["sigma_c"][kind].double().numpy()
        D = Sd_all.shape[-1]
        for l in [int(x) for x in args.layers.split(",")]:
            mu = load_field(files, f"mu_{kind}", layer=l).astype(np.float64)       # [V, C, H, D]
            ref = mu[:, 1:7].mean(1, keepdims=True)
            delta = (mu - ref)[:, 7:]                                              # [V, N, H, D]
            V, N, H, D = delta.shape
            W, WiT, lam = (t.numpy() for t in gev_decomp(torch.from_numpy(Sd_all[l]), torch.from_numpy(Sc_all[l]), args.shrink))
            laws = {f"iso_{t}": np.broadcast_to(t * np.eye(D), (H, D, D)) for t in (0.3, 0.6, 1.0)}
            for b in (0.1, 1.0, 10.0):
                laws[f"wiener_{b}"] = np.einsum("hdi,hi,hei->hde", WiT, lam / (lam + b), W)
            out = {}
            for name, G in laws.items():
                out[name] = np.einsum("hde,vnhe->vnhd", G, delta)
            yw = np.einsum("hdi,vnhd->vnhi", W, delta)                     # W^T δ
            for q in qs:
                z = np.zeros((V, H, D))
                p = np.zeros((H, D))
                us = []
                for n in range(N):
                    pm = p + q * lam / args.nref
                    k = pm / (pm + 1.0)
                    z = z + k * (yw[:, n] - z)
                    p = (1 - k) * pm
                    us.append(np.einsum("hdi,vhi->vhd", WiT, z))
                out[f"kalman_{q}"] = np.stack(us, 1)
            dd = np.diff(delta, axis=1)
            half = N // 2
            r = {}
            for name, u in out.items():
                du = np.diff(u, axis=1)
                r[name] = dict(
                    mag=float((u ** 2).sum(-1).mean() / (delta ** 2).sum(-1).mean()),
                    hf=float((du ** 2).sum(-1).mean() / (dd ** 2).sum(-1).mean()),
                    late_res=float(((delta[:, half:] - u[:, half:]) ** 2).sum(-1).mean() / (delta[:, half:] ** 2).sum(-1).mean()),
                )
            res[f"L{l:02d}_{kind}"] = r
            print(f"L{l:02d}_{kind}", json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r.items()}), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
