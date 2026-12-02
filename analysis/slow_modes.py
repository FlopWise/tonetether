"""F4: fit linear dynamics to the trajectories of chunk statistics and test whether perturbations accumulate along slow modes.

For every (layer, K/V, head): x_c = mu(c) - mu(0), least-squares fit x_{c+1} = A x_c + b on the steady state (c >= c0) (DMD-style).
In a linear-Gaussian toy model the bias b accumulates along directions where A has eigenvalues near 1, with fixed point x* = (I - A)^{-1} b.
Tests: cosine between x* and the leading drift direction (top eigenvector of Sigma_d), and the share of Sigma_d energy in the slow-mode subspace (|lambda| > thr).
Baselines: r2_persist = R^2 of persistence x_{c+1} = x_c on levels; r2_inc = R^2 of the fitted model on increments x_{c+1} - x_c
(persistence has R^2 0 on increments); r2_inc_ho = increment R^2 fitted on even-numbered and evaluated on odd-numbered videos. --boot B: refit on B bootstrap resamples of the videos
and report the distribution of the median over layers of rho_max (the spectral radius reported in the paper) under boot.
Usage: python -m analysis.slow_modes --stats <dir> --out <dir>/slow_modes.json [--boot 200]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .common import list_stats, load_field, second_moment
from .drift_structure import frac_in, psd, top_eig


def pairs(x, c0):
    """x: [V, C, H, D] -> (X, Y): pairs of adjacent chunks [V, C-c0-1, H, D] (float64)."""
    return x[:, c0:-1].astype(np.float64), x[:, c0 + 1:].astype(np.float64)


def suff(X, Y):
    """Per-video sufficient statistics (with an intercept column): X^T X [V, H, D+1, D+1], X^T Y [V, H, D+1, D]. Chunk pairs with NaN are dropped."""
    ok = ~(np.isnan(X).any((-1, -2)) | np.isnan(Y).any((-1, -2)))                 # [V, T]
    Xa = np.concatenate([X, np.ones(X.shape[:-1] + (1,))], -1)
    Xa = np.where(ok[..., None, None], Xa, 0.0).transpose(0, 2, 1, 3)            # [V, H, T, D+1]
    Y = np.where(ok[..., None, None], Y, 0.0).transpose(0, 2, 1, 3)
    Xt = Xa.transpose(0, 1, 3, 2)
    return Xt @ Xa, Xt @ Y


def solve(XtX, XtY):
    """XtX [H, D+1, D+1], XtY [H, D+1, D] -> A [H, D, D], b [H, D], with ridge regularization."""
    D = XtY.shape[-1]
    lam = 1e-4 * np.trace(XtX, axis1=1, axis2=2)[:, None, None] / (D + 1)
    W = np.linalg.solve(XtX + lam * np.eye(D + 1), XtY)                          # [H, D+1, D]
    return np.swapaxes(W[:, :D], 1, 2), W[:, D]


def r2s(A, b, X, Y):
    """R^2 on levels, R^2 of persistence on levels, R^2 on increments (heads pooled)."""
    H, D = X.shape[-2:]
    X, Y = X.reshape(-1, H, D), Y.reshape(-1, H, D)
    ok = ~(np.isnan(X).any((-1, -2)) | np.isnan(Y).any((-1, -2)))
    X, Y = X[ok], Y[ok]
    resid = Y - np.einsum("hij,nhj->nhi", A, X) - b
    ss_y = ((Y - Y.mean(0)) ** 2).sum()
    dY = Y - X
    return (float(1 - (resid ** 2).sum() / ss_y), float(1 - (dY ** 2).sum() / ss_y),
            float(1 - (resid ** 2).sum() / ((dY - dY.mean(0)) ** 2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--c0", type=int, default=7)
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--late_frac", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=0)
    args = ap.parse_args()
    files = list_stats(args.stats)
    L = torch.load(files[0], map_location="cpu", weights_only=False)["mu_k"].shape[1]
    res = {}
    V = len(files)
    rng = np.random.default_rng(0)
    boot_idx = [rng.integers(0, V, V) for _ in range(args.boot)]
    boot_rho = {"k": np.zeros((args.boot, L)), "v": np.zeros((args.boot, L))}
    for l in range(L):
        for kind in ("k", "v"):
            mu = load_field(files, f"mu_{kind}", layer=l)
            V, C, H, D = mu.shape
            x = mu - mu[:, :1]
            X, Y = pairs(x, args.c0)
            XtX, XtY = suff(X, Y)
            A, b = solve(XtX.sum(0), XtY.sum(0))
            r2, r2_persist, r2_inc = r2s(A, b, X, Y)
            Ah, bh = solve(XtX[0::2].sum(0), XtY[0::2].sum(0))
            r2_inc_ho = r2s(Ah, bh, X[1::2], Y[1::2])[2]
            for i, ix in enumerate(boot_idx):                                      # resampling videos = weighting the sufficient statistics by counts
                w = np.bincount(ix, minlength=V).astype(np.float64)
                Ab, _ = solve(np.tensordot(w, XtX, 1), np.tensordot(w, XtY, 1))
                boot_rho[kind][i, l] = np.abs(np.linalg.eigvals(Ab)).max()
            ev, evec = np.linalg.eig(A)                                # complex eigenvalues
            rho = np.abs(ev)
            I = np.eye(D)
            xstar = np.linalg.solve(I - A + 1e-6 * I, b[..., None])[..., 0]
            late0 = int(C * (1 - args.late_frac))
            m_l = second_moment(x[:, late0:].reshape(-1, H, D))
            m_e = second_moment(x[:, 1:7].reshape(-1, H, D))
            sd = psd(m_l - m_e)
            _, u1 = top_eig(sd, 1)
            cos_xstar = np.abs((u1[..., 0] * xstar).sum(-1)) / (np.linalg.norm(xstar, axis=-1) + 1e-12)
            mean_late = np.nanmean(x[:, late0:], axis=(0, 1))
            cos_mean = np.abs((mean_late * xstar).sum(-1)) / (np.linalg.norm(mean_late, axis=-1) * np.linalg.norm(xstar, axis=-1) + 1e-12)
            cover, n_slow = [], []
            for h in range(H):
                sl = rho[h] > args.thr
                n_slow.append(int(sl.sum()))
                if sl.sum() == 0:
                    cover.append(0.0)
                    continue
                q, _ = np.linalg.qr(np.concatenate([evec[h][:, sl].real, evec[h][:, sl].imag], 1))
                q = q[:, :min(q.shape[1], 2 * int(sl.sum()))]
                rank = np.linalg.matrix_rank(q)
                q = q[:, :rank]
                cover.append(float(frac_in(q[None], sd[h:h + 1])[0]) / max(rank / D, 1e-9))
            key = f"L{l:02d}_{kind}"
            res[key] = dict(r2=r2, r2_persist=r2_persist, r2_inc=r2_inc, r2_inc_ho=r2_inc_ho,
                            rho_max=float(rho.max()), n_slow=float(np.mean(n_slow)),
                            cos_xstar_drift=float(np.mean(cos_xstar)), cos_xstar_meanlate=float(np.mean(cos_mean)),
                            slow_cover_ratio=float(np.mean(cover)))
            print(key, json.dumps(res[key]), flush=True)
    if args.boot:
        res["boot"] = {}
        for kind in ("k", "v"):
            med = np.median(boot_rho[kind], axis=1)
            res["boot"][kind] = dict(rho_median=float(np.median([res[f"L{l:02d}_{kind}"]["rho_max"] for l in range(L)])),
                                     ci=[float(np.quantile(med, 0.025)), float(np.quantile(med, 0.975))],
                                     frac_le1=float((med <= 1).mean()), n=args.boot)
        print("boot", json.dumps(res["boot"]), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
