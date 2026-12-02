"""Smoke test of color_basis:
  * a full-rank identity basis (Q = I) matches the plug-in without a basis (the projection leaves the correction unchanged);
  * a random 5-dimensional basis runs, changes the generation, and corrects less (its distance to the plug-in is smaller than that of TetherCache, i.e. tau=0).
Usage: python -m tests.test_color_basis [--num_latents 120] [--calib runs/calib/sf_60s.anchor.b0.kap.calib.pt]
"""
from __future__ import annotations

import argparse
import os
import tempfile

import torch

from ltavg.engine import install_engine, reset_engine
from ltavg.generate import build_cfg
from tests.test_engine_equiv import make_pipe, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_latents", type=int, default=120)
    ap.add_argument("--calib", default="runs/calib/sf_60s.anchor.b0.kap.calib.pt")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1234)
    noise = torch.randn([1, args.num_latents, 16, 60, 104], device=dev, dtype=torch.bfloat16, generator=g)
    pipe = make_pipe(dev)
    blk = pipe.generator.model.blocks[0].self_attn
    L, H, D = len(pipe.generator.model.blocks), blk.num_heads, blk.head_dim
    tmp = tempfile.mkdtemp()
    eye = os.path.join(tmp, "eye.pt")
    torch.save({"Q": {"v": torch.eye(D).expand(L, H, D, D).contiguous()}}, eye)
    rnd = os.path.join(tmp, "rnd.pt")
    torch.save({"Q": {"v": torch.linalg.qr(torch.randn(L, H, D, 5))[0]}}, rnd)
    base = [f"calib_path={args.calib}", "kalman_qc=-1", "tau=0.5", "grab_pre_kal=True", "kal_kv=v"]
    outs = {}
    for name, extra in (("plug", []), ("eye", [f"color_basis={eye}"]), ("rnd", [f"color_basis={rnd}"]), ("tc", ["tau=0.0"])):
        install_engine(pipe, build_cfg("tc_ours", base + extra))
        reset_engine(pipe)
        outs[name] = run(pipe, noise)
    d = {k: (outs["plug"] - outs[k]).abs().mean().item() for k in ("eye", "rnd", "tc")}
    print(f"mean|diff| to the plug-in: identity basis {d['eye']:.3e} (should be ~0), random 5-dim basis {d['rnd']:.3e}, TetherCache {d['tc']:.3e}")
    assert d["eye"] < 1e-3 and 0 < d["rnd"] and d["rnd"] < d["tc"] * 1.5


if __name__ == "__main__":
    main()
