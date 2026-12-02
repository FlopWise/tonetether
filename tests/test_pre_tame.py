"""Plug-in consistency: tc_ours with Kalman strength tau=0 must be bit-identical to TetherCache (exact GRAB).
Usage: python -m tests.test_pre_tame [--num_latents 33] [--calib runs/calib/sf_60s.anchor.b0.kap.calib.pt]
Under LongLive's budget (12 frames, absolute RoPE): --tc ll_tc --plug ll_ours:pre_tame=0.6 (preset:overrides, colon-separated).
"""
from __future__ import annotations

import argparse

import torch

from ltavg.engine import install_engine, reset_engine
from ltavg.generate import build_cfg
from tests.test_engine_equiv import make_pipe, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_latents", type=int, default=33)
    ap.add_argument("--calib", default="runs/calib/sf_60s.anchor.b0.kap.calib.pt")
    ap.add_argument("--tc", default="tethercache:grab_fast=True")
    ap.add_argument("--plug", default="tc_ours")
    args = ap.parse_args()
    tc, *tc_sets = args.tc.split(":")
    plug, *plug_sets = args.plug.split(":")
    plug_sets += [f"calib_path={args.calib}", "kalman_qc=-1"]
    torch.set_grad_enabled(False)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1234)
    noise = torch.randn([1, args.num_latents, 16, 60, 104], device=dev, dtype=torch.bfloat16, generator=g)
    pipe = make_pipe(dev)
    outs = {}
    for name, preset, sets in (("tc", tc, tc_sets), ("plug_tau0", plug, plug_sets + ["tau=0.0"]), ("plug", plug, plug_sets)):
        install_engine(pipe, build_cfg(preset, sets))
        reset_engine(pipe)
        outs[name] = run(pipe, noise)
    d0 = (outs["tc"] - outs["plug_tau0"]).abs().max().item()
    d1 = (outs["tc"] - outs["plug"]).abs().mean().item()
    print(f"TetherCache vs plug-in(tau=0): max|diff| = {d0:.3e} (should be 0); vs plug-in(tau=1): mean|diff| = {d1:.3e} (should be > 0)")
    assert d0 == 0.0


if __name__ == "__main__":
    main()
