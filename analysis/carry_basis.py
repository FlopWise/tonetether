"""Carry the tone readout (the same linear map from cached values to tone) into the whitened coordinates of another calibration, and report how much the corrected subspace overlaps the original one.

The readout t_hat = A^T W_old^T delta depends only on B = W_old A in raw coordinates; under the new calibration A' = W_new^{-1} B with W_new^{-1} = (Sigma_c' W_new)^T (W_new^T Sigma_c' W_new = I),
and Q' = orthonormal basis of the column space of A'. ToneTether's edit lies in the raw-coordinate span of W^{-T} Q (Proposition 5.3);
overlap = ||U_old^T U_new||_F^2 / r (U: orthonormal basis of that span; 1 = same subspace, about r/D at random).
Usage: python -m analysis.carry_basis --calib_old runs/calib/sf_60s.anchor.b0.kap.calib.pt --basis_old runs/calib/sf_dev.color.pt \
        --calib_new runs/calib/e29_n16.kap.calib.pt --out runs/calib/e29_n16.color.pt [--check]
"""
from __future__ import annotations

import argparse
import json

import torch

from ltavg.editors import gev_decomp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib_old", required=True)
    ap.add_argument("--basis_old", required=True)
    ap.add_argument("--calib_new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shrink", type=float, default=0.05)
    ap.add_argument("--check", action="store_true", help="for identical calibrations: fail unless the basis equals the original and the overlap is 1")
    a = ap.parse_args()
    old = torch.load(a.calib_old, map_location="cpu", weights_only=False)
    new = torch.load(a.calib_new, map_location="cpu", weights_only=False)
    basis = torch.load(a.basis_old, map_location="cpu", weights_only=False)
    Wo, WoiT, _ = gev_decomp(old["sigma_d"]["v"], old["sigma_c"]["v"], a.shrink)
    Wn, WniT, _ = gev_decomp(new["sigma_d"]["v"], new["sigma_c"]["v"], a.shrink)
    A = basis["A"]["v"].double()                                                    # [L, H, D, r]
    An = WniT.transpose(-1, -2) @ Wo @ A
    Q, _ = torch.linalg.qr(An)
    Uo, _ = torch.linalg.qr(WoiT @ basis["Q"]["v"].double())
    Un, _ = torch.linalg.qr(WniT @ Q)
    r, D = Q.shape[-1], Q.shape[-2]
    ov = (Uo.transpose(-1, -2) @ Un).pow(2).sum((-1, -2)) / r                       # [L, H]
    summ = dict(overlap_median=float(ov.median()), overlap_q10=float(ov.flatten().quantile(0.1)),
                overlap_min=float(ov.min()), overlap_layer_median=ov.median(1).values.tolist(), random=r / D,
                calib_new=a.calib_new)
    print(json.dumps(summ))
    if a.check:
        dq = float((Q - basis["Q"]["v"].double()).abs().max())
        assert dq < 1e-4 and summ["overlap_min"] > 1 - 1e-6, (dq, summ["overlap_min"])
        print("check ok, max |ΔQ| =", dq)
    torch.save({"Q": {"v": Q.float()}, "A": {"v": An.float()}, "summary": summ}, a.out)
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
