"""Exact statistics-space GRAB vs the original: (1) numerical difference of the attention mass on random tensors; (2) end-to-end latents; (3) generation time for 60 s.
Usage: python -m tests.test_fast_grab [--num_latents 33] [--latency 240]
"""
from __future__ import annotations

import argparse
import time

import torch

from ltavg.engine import fast_attention_mass, install_engine, reset_engine
from ltavg.generate import build_cfg
from tests.test_engine_equiv import make_pipe, run
from tethercache.grab import attention_mass_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_latents", type=int, default=33)
    ap.add_argument("--latency", type=int, default=240)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device("cuda")
    q = torch.randn(1, 4680, 12, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 17 * 1560, 12, 128, device=dev, dtype=torch.bfloat16) + 0.3
    a, b = attention_mass_score(q, k, 1560), fast_attention_mass(q, k, 1560)
    print(f"attention mass max|Δ| = {(a - b).abs().max().item():.3e} (values ~{a.mean().item():.3e})")

    g = torch.Generator(device=dev).manual_seed(1234)
    noise = torch.randn([1, args.num_latents, 16, 60, 104], device=dev, dtype=torch.bfloat16, generator=g)
    pipe = make_pipe(dev)
    outs, times = {}, {}
    for fast in (False, True):
        install_engine(pipe, build_cfg("tethercache", [f"grab_fast={fast}"]))
        reset_engine(pipe)
        outs[fast] = run(pipe, noise)
    d = (outs[False] - outs[True]).abs()
    print(f"end-to-end {args.num_latents} latents: max|Δ| = {d.max().item():.3e}, mean|Δ| = {d.mean().item():.3e}")
    if args.latency:
        noise = torch.randn([1, args.latency, 16, 60, 104], device=dev, dtype=torch.bfloat16, generator=g)
        for name, sets in (("sink", None), ("tethercache", ["grab_fast=False"]), ("tethercache_fast", ["grab_fast=True"])):
            install_engine(pipe, build_cfg("sink" if sets is None else "tethercache", sets or []))
            reset_engine(pipe)
            torch.cuda.synchronize()
            t0 = time.time()
            run(pipe, noise)
            torch.cuda.synchronize()
            times[name] = time.time() - t0
        print("latency (s, %d latents):" % args.latency, {k: round(v, 1) for k, v in times.items()})


if __name__ == "__main__":
    main()
