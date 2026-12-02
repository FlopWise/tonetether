"""Data calibration of the content walk rate: inside the training window the model does not drift, so in whitened coordinates y = W^T (mu_t - r) the growth of chunk-to-chunk change with lag h (variogram)
  g(h) = 1/2 E[(y_{t+h} - y_t)^2] ~ s + 1/2 b h
gives the white-noise part s and the walk rate per chunk b (Sigma_c' units). Compared with the drift rate this estimates kappa = qc/q:
in the model the drift increment per admission has variance q lambda_i / n_ref and content qc / n_ref; in the data drift accumulates to lambda_i (the definition of Sigma_d) in the second half of sink rollouts,
on average after t_bar = 0.75 C chunks, so the drift rate per chunk is lambda_i / t_bar. Their ratio is kappa = b t_bar (independent of q, n_ref and admissions per chunk).
The variogram slope in the second half (including drift) is reported for comparison.
Usage: python -m analysis.content_rate --stats runs/calib/sf_sink_60s --calib runs/calib/sf_60s.anchor.b0.calib.pt --out runs/analysis/content_rate_sf.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from ltavg.editors import gev_decomp

from .common import list_stats, load_field
from .drift_structure import reference


def variogram(y, lags):
    """y: [V, T, H, D] -> [len(lags), H, D], 1/2 E[(y_{t+h} - y_t)^2] (mean over videos and t)."""
    return np.stack([0.5 * np.nanmean((y[:, h:] - y[:, :-h]) ** 2, axis=(0, 1)) for h in lags])


def fit(g, lags):
    """Per-direction least squares g(h) = s + 1/2 b h -> (s, b), each [H, D]."""
    A = np.stack([np.ones(len(lags)), 0.5 * np.asarray(lags, float)], 1)          # [n, 2]
    coef, *_ = np.linalg.lstsq(A, g.reshape(len(lags), -1), rcond=None)
    s, b = coef.reshape(2, *g.shape[1:])
    return s, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--early", default="1,6")
    ap.add_argument("--late_frac", type=float, default=0.5)
    ap.add_argument("--shrink", type=float, default=0.05)
    ap.add_argument("--max_files", type=int, default=0)
    ap.add_argument("--first", type=int, default=0, help="index of the first file (sorted by name); with --max_files selects a subset")
    ap.add_argument("--write_calib", default="", help="write a copy of the calibration file with per-layer kappa (key kappa), used by kalman_qc<0")
    args = ap.parse_args()
    torch.set_num_threads(4)
    files = list_stats(args.stats)
    files = files[args.first:]
    if args.max_files:
        files = files[:args.max_files]
    e0, e1 = (int(x) for x in args.early.split(","))
    calib = torch.load(args.calib, map_location="cpu", weights_only=False)
    out = {"layers": {}}
    kappas = {"k": [], "v": []}
    for kind in ("k", "v"):
        W, _, lam = gev_decomp(calib["sigma_d"][kind], calib["sigma_c"][kind], args.shrink)
        W, lam = W.numpy(), lam.numpy()
        for l in range(W.shape[0]):
            mu = load_field(files, f"mu_{kind}", layer=l).astype(np.float64)          # [V, C, H, D]
            V, C, H, D = mu.shape
            y = np.einsum("hdi,vchd->vchi", W[l], mu - reference(mu, "anchor", (e0, e1)))
            early = y[:, e0:e1 + 1]
            lags_e = list(range(1, e1 - e0 + 1))
            s_e, b_e = fit(variogram(early, lags_e), lags_e)
            late0 = int(C * (1 - args.late_frac))
            lags_l = list(range(1, 11))
            s_l, b_l = fit(variogram(y[:, late0:], lags_l), lags_l)
            tbar = 0.75 * C
            # mean weighted by the content variance of each direction (about 1 after whitening, i.e. a plain mean)
            b_mean = float(np.mean(b_e))
            kap = b_mean * tbar
            kappas[kind].append(kap)
            out["layers"][f"L{l:02d}_{kind}"] = dict(
                b_early=b_mean, s_early=float(np.mean(s_e)), b_early_median=float(np.median(b_e)),
                b_late=float(np.mean(b_l)), s_late=float(np.mean(s_l)), chunks=C, kappa=kap,
                lam_median=float(np.median(lam[l])))
            print(f"{kind} L{l:02d}: b_early {b_mean:.4f} (median {np.median(b_e):.4f}), s_early {np.mean(s_e):.3f}, "
                  f"b_late {np.mean(b_l):.4f}, κ = b·t̄ = {kap:.2f}", flush=True)
    out["kappa_median"] = {k: float(np.median(v)) for k, v in kappas.items()}
    out["kappa_mean"] = {k: float(np.mean(v)) for k, v in kappas.items()}
    print("κ median over layers:", out["kappa_median"], "mean:", out["kappa_mean"])
    json.dump(out, open(args.out, "w"), indent=1)
    if args.write_calib:
        calib["kappa"] = {k: torch.tensor(v, dtype=torch.float32) for k, v in kappas.items()}
        torch.save(calib, args.write_calib)
        print("WROTE", args.write_calib)


if __name__ == "__main__":
    main()
