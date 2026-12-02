"""Structure of drift in KV statistics (F1-F3), plus oracle Pareto curves of corrections under the linear-Gaussian model.

Input: a set of .stats.pt files from generate.py --record (method=sink, S=3, so chunk 0 is the sink).
For every (layer, K/V, head), with the sink statistics as reference: delta_v(c) = mu_v(c) - mu_v(0).
  early = chunks 1..6 (inside the 21-frame training window, legitimate content change), late = chunks of the second half.
Output (--out directory): summary.json (per-layer summary + global findings), curves.npz (growth and Pareto curves), several png files.

Usage: python -m analysis.drift_structure --stats $RUNS/calib/sf_sink_60s --out $RUNS/analysis/drift_sf
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .common import list_stats, load_field, second_moment

KS = (1, 2, 4, 8, 16, 32)


def psd(m):
    w, v = np.linalg.eigh(m)
    return (v * w.clip(min=0)[..., None, :]) @ np.swapaxes(v, -1, -2)


def top_eig(m, k):
    w, v = np.linalg.eigh(m)
    return w[..., ::-1], v[..., ::-1][..., :k]


def gev(a, b, reg=1e-3):
    """a v = lambda b v: returns lambda in descending order and b-orthonormal eigenvectors W ([.., D, D])."""
    d = b.shape[-1]
    sc = np.trace(b, axis1=-2, axis2=-1)[..., None, None] / d
    b = b + reg * sc * np.eye(d)
    wb, vb = np.linalg.eigh(b)
    bi = (vb * (1 / np.sqrt(wb))[..., None, :]) @ np.swapaxes(vb, -1, -2)
    w, v = np.linalg.eigh(bi @ a @ bi)
    return w[..., ::-1], bi @ v[..., ::-1]


def subspace_overlap(ua, ub):
    """Mean squared cosine of the principal angles = ||U_a^T U_b||_F^2 / k; about k / D for random k-dimensional subspaces."""
    k = ua.shape[-1]
    return (np.einsum("...dk,...dl->...kl", ua, ub) ** 2).sum((-1, -2)) / k


def frac_in(u, m):
    """tr(U^T M U) / tr(M): share of the energy of M inside the span of U (U orthonormal)."""
    return np.einsum("...dk,...de,...ek->...", u, m, u) / np.trace(m, axis1=-2, axis2=-1).clip(min=1e-20)


def pareto(sd, sc, n=25):
    """Linear-Gaussian model: delta = d + c, d ~ (0, Sigma_d) drift, c ~ (0, Sigma_c) content. Correction x' = x - G delta.
    Residual drift R = tr((I-G) Sigma_d (I-G)^T) / tr Sigma_d, content loss L = tr(G Sigma_c G^T) / tr Sigma_c. Returns curves for three families of G."""
    d = sd.shape[-1]
    I = np.eye(d)
    tsd = np.trace(sd, axis1=-2, axis2=-1).sum()
    tsc = np.trace(sc, axis1=-2, axis2=-1).sum()

    def rl(G):
        IG = I - G
        r = np.trace(IG @ sd @ np.swapaxes(IG, -1, -2), axis1=-2, axis2=-1).sum() / tsd
        l = np.trace(G @ sc @ np.swapaxes(G, -1, -2), axis1=-2, axis2=-1).sum() / tsc
        return float(r), float(l)

    iso = [rl(t * I) for t in np.linspace(0, 1, n)]
    wie = []
    for beta in np.logspace(-3, 3, n):
        A = sd + beta * sc + 1e-9 * I
        G = np.swapaxes(np.linalg.solve(np.swapaxes(A, -1, -2), np.swapaxes(sd, -1, -2)), -1, -2)
        wie.append(rl(G))
    _, W = gev(sd, sc)
    sub = []
    for k in range(0, d + 1, max(1, d // 32)):
        if k == 0:
            sub.append(rl(np.zeros_like(sd)))
            continue
        q, _ = np.linalg.qr(W[..., :k])
        sub.append(rl(q @ np.swapaxes(q, -1, -2)))
    return dict(isotropic=iso, wiener=wie, subspace=sub)


def reference(mu, ref, early):
    """sink: chunk 0; anchor: mean of chunks early0..early1 inside the training window (as the engine's trusted=anchor)."""
    if ref == "sink":
        return mu[:, :1]
    return np.nanmean(mu[:, early[0]:early[1] + 1], axis=1, keepdims=True)


def analyse(files, layer, kind, early, late_frac, ref="anchor"):
    mu = load_field(files, f"mu_{kind}", layer=layer)            # [V, C, H, D]
    V, C, H, D = mu.shape
    delta = mu - reference(mu, ref, early)
    e0, e1 = early
    late0 = int(C * (1 - late_frac))
    d_early = delta[:, e0:e1 + 1].reshape(-1, H, D)
    d_late = delta[:, late0:].reshape(-1, H, D)
    m_early = second_moment(d_early)                             # [H, D, D]
    m_late = second_moment(d_late)
    sd = psd(m_late - m_early)                                   # excess second moment of drift
    # growth curves and systematic share
    e2 = (delta ** 2).sum(-1)                                    # [V, C, H]
    base = e2[:, e0:e1 + 1].mean((0, 1)).clip(min=1e-20)         # [H]
    growth = (e2.mean(0) / base).mean(-1)                        # [C]
    sys_frac = ((delta.mean(0) ** 2).sum(-1) / e2.mean(0).clip(min=1e-20)).mean(-1)   # [C]
    # low rank: cumulative explained variance
    w_late, _ = top_eig(m_late, D)
    w_early, _ = top_eig(m_early, D)
    w_sd, _ = top_eig(sd, D)
    cev = lambda w: {k: float((w[..., :k].sum(-1) / w.sum(-1).clip(min=1e-20)).mean()) for k in KS}
    # consistency across prompts: drift subspaces estimated on two halves of the videos
    half = np.arange(V) % 2 == 0
    def sub_of(sel, k):
        dl = delta[sel, late0:].reshape(-1, H, D)
        de = delta[sel, e0:e1 + 1].reshape(-1, H, D)
        return top_eig(psd(second_moment(dl) - second_moment(de)), k)[1]
    cons = {}
    for k in (1, 4, 8, 16):
        ua, ub = sub_of(half, k), sub_of(~half, k)
        cons[k] = dict(overlap=float(subspace_overlap(ua, ub).mean()), random=k / D)
    # share of content energy inside the drift subspace
    across = np.nanmean(mu[:, e0:e1 + 1], axis=1)                # [V, H, D] per-video mean inside the training window
    across = across - across.mean(0, keepdims=True)
    m_across = second_moment(across)
    h2 = {}
    for k in (1, 4, 8, 16):
        u = top_eig(sd, k)[1]
        h2[k] = dict(late=float(frac_in(u, m_late).mean()), early=float(frac_in(u, m_early).mean()),
                     across=float(frac_in(u, m_across).mean()), random=k / D)
    lam, _ = gev(sd, m_early)
    # null control: difference of late second moments between random halves (sampling noise only), to see whether the PSD projection itself creates 'low rank' and energy
    rng = np.random.default_rng(0)
    perm = rng.permutation(V)
    ha, hb = perm[: V // 2], perm[V // 2:]
    m_la = second_moment(delta[ha, late0:].reshape(-1, H, D))
    m_lb = second_moment(delta[hb, late0:].reshape(-1, H, D))
    s_null = psd(m_la - m_lb)
    w_null, _ = top_eig(s_null, D)
    null = dict(energy_ratio=float(np.trace(s_null, axis1=-2, axis2=-1).sum() / np.trace(sd, axis1=-2, axis2=-1).sum()),
                cev=cev(w_null))
    # drift energy per head
    head_energy = np.trace(sd, axis1=-2, axis2=-1)
    return dict(
        V=V, C=C, H=H, D=D,
        drift_to_content=float(np.trace(sd, axis1=-2, axis2=-1).sum() / np.trace(m_early, axis1=-2, axis2=-1).sum()),
        growth=growth, sys_frac=sys_frac,
        cev_late=cev(w_late), cev_early=cev(w_early), cev_drift=cev(w_sd),
        consistency=cons, h2=h2, null=null,
        gev_top=[float(x) for x in np.median(lam[..., :8], axis=0)],
        head_energy=head_energy, pareto=pareto(sd, m_early),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--early", default="1,6")
    ap.add_argument("--late_frac", type=float, default=0.5)
    ap.add_argument("--ref", default="anchor", choices=["sink", "anchor"])
    args = ap.parse_args()
    files = list_stats(args.stats)
    assert files, f"no .stats.pt under {args.stats}"
    os.makedirs(args.out, exist_ok=True)
    early = tuple(int(x) for x in args.early.split(","))
    import torch
    L = torch.load(files[0], map_location="cpu", weights_only=False)["mu_k"].shape[1]
    layers = range(L) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    summary, curves = {}, {}
    for l in layers:
        for kind in ("k", "v"):
            r = analyse(files, l, kind, early, args.late_frac, args.ref)
            key = f"L{l:02d}_{kind}"
            curves[key + "_growth"] = r.pop("growth")
            curves[key + "_sys"] = r.pop("sys_frac")
            curves[key + "_head_energy"] = r.pop("head_energy")
            for fam, pts in r.pop("pareto").items():
                curves[key + "_pareto_" + fam] = np.array(pts)
            summary[key] = r
            print(key, json.dumps({k: r[k] for k in ("drift_to_content", "cev_drift", "consistency", "h2", "null")}), flush=True)
    np.savez_compressed(os.path.join(args.out, "curves.npz"), **curves)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(dict(files=len(files), early=early, late_frac=args.late_frac, ref=args.ref, layers=summary), f, indent=1)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
