"""Control subspaces for ToneTether: same shape as the basis of analysis/color_subspace.py (orthonormal [L, H, D, r] in W coordinates), for KalmanEditor's color_basis.

rand: a random r-dimensional orthonormal basis per layer and head (an intervention of the same size, unrelated to tone);
top: the top-r generalized eigendirections (largest lambda = highest drift / change ratio; the unit vectors e_1 ... e_r in W coordinates);
cols: the span of a subset of the tone regression columns of A (e.g. 0,1,2 = L*, a*, b*).
Usage: python -m analysis.color_controls --basis runs/calib/sf_dev.color.pt --kind rand --out runs/calib/sf_dev.rand5.pt [--r 5] [--seed 0]
      python -m analysis.color_controls --basis runs/calib/sf_dev.color.pt --kind cols --cols 0,1,2 --out runs/calib/sf_dev.lab3.pt
"""
from __future__ import annotations

import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", required=True, help="output of color_subspace (for the shape and A)")
    ap.add_argument("--kind", required=True, choices=["rand", "top", "cols"])
    ap.add_argument("--r", type=int, default=5)
    ap.add_argument("--cols", default="0,1,2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = torch.load(a.basis, map_location="cpu", weights_only=False)
    L, H, D, _ = src["Q"]["v"].shape
    if a.kind == "rand":
        g = torch.Generator().manual_seed(a.seed)
        Q, _ = torch.linalg.qr(torch.randn(L, H, D, a.r, generator=g, dtype=torch.float64))
    elif a.kind == "top":
        Q = torch.zeros(L, H, D, a.r, dtype=torch.float64)
        Q[..., torch.arange(a.r), torch.arange(a.r)] = 1.0
    else:
        Q, _ = torch.linalg.qr(src["A"]["v"].double()[..., [int(c) for c in a.cols.split(",")]])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"Q": {"v": Q.float()}, "kind": a.kind, "source": a.basis}, a.out)
    print(a.kind, tuple(Q.shape), "->", a.out)


if __name__ == "__main__":
    main()
