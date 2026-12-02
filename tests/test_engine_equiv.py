"""Equivalence of the unified engine with the upstream implementations (GPU): same noise and prompt, compare the output latents.

  vanilla preset     vs upstream CausalWanSelfAttention.forward (local_attn_size=21, sink=0, absolute RoPE)
  sink_abs preset    vs upstream forward (sink=3)
  tethercache preset vs tethercache.install_tethercache (official GRAB + TAME, tau=0.6)
Usage: python -m tests.test_engine_equiv [--num_latents 42]
"""
from __future__ import annotations

import argparse
import copy

import torch
from omegaconf import OmegaConf

from ltavg.backbones import BACKBONES, load_generator
from ltavg.engine import install_engine, reset_engine
from ltavg.generate import build_cfg
from ltavg.rollout import rollout

PROMPT = "A red fox trotting through a snowy pine forest at dawn, cinematic, soft light."


def make_pipe(device):
    from pipeline import CausalInferencePipeline
    conf = OmegaConf.merge(OmegaConf.load("configs/default_config.yaml"), OmegaConf.load(BACKBONES["self_forcing"]["config"]))
    pipe = CausalInferencePipeline(conf, device=device)
    load_generator(pipe, "self_forcing")
    pipe = pipe.to(dtype=torch.bfloat16)
    pipe.text_encoder.to(device)
    pipe.generator.to(device)
    pipe.vae.to(device)
    return pipe


def upstream_local(pipe, win, sink):
    m = pipe.generator.model
    for blk in m.blocks:
        blk.self_attn.local_attn_size = win
        blk.self_attn.sink_size = sink
        blk.self_attn.max_attention_size = win * pipe.frame_seq_length
    m.local_attn_size = win
    pipe.local_attn_size = win
    pipe.kv_cache1 = None


def _infer_latents(pipe, noise, prompt):
    """Upstream pipe.inference, without decoding the whole video."""
    dec = pipe.vae.decode_to_pixel
    pipe.vae.decode_to_pixel = lambda latent, use_cache=False: latent[:, :1].float()
    try:
        _, lat = pipe.inference(noise=noise, text_prompts=[prompt], return_latents=True)
    finally:
        pipe.vae.decode_to_pixel = dec
    return lat


def run(pipe, noise):
    torch.manual_seed(0)
    return _infer_latents(pipe, noise.clone(), PROMPT).float()


def run_rollout(pipe, noise):
    emb = pipe.text_encoder(text_prompts=[PROMPT])["prompt_embeds"]
    torch.manual_seed(0)
    return rollout(pipe, noise.clone(), [(0, emb)]).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_latents", type=int, default=42)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1234)
    noise = torch.randn([1, args.num_latents, 16, 60, 104], device=dev, dtype=torch.bfloat16, generator=g)
    results = {}

    for preset, sink in (("vanilla", 0), ("sink_abs", 3)):
        pipe = make_pipe(dev)
        upstream_local(pipe, 21, sink)
        ref = run(pipe, noise)
        install_engine(pipe, build_cfg(preset, []))
        reset_engine(pipe)
        ours = run(pipe, noise)
        results[preset] = (ref - ours).abs().max().item(), ref.abs().mean().item()
        del pipe
        torch.cuda.empty_cache()

    from tethercache import TetherCacheConfig, install_tethercache, reset_tethercache_state
    pipe = make_pipe(dev)
    upstream_local(pipe, 21, 3)
    install_tethercache(pipe, TetherCacheConfig(budget_size=21, sink_size=3, recent_size=4, tau=0.6))
    reset_tethercache_state(pipe)
    ref = run(pipe, noise)
    del pipe
    torch.cuda.empty_cache()
    pipe = make_pipe(dev)
    install_engine(pipe, build_cfg("tethercache", []))
    reset_engine(pipe)
    ours = run(pipe, noise)
    results["tethercache"] = (ref - ours).abs().max().item(), ref.abs().mean().item()

    # this repository's rollout loop vs upstream pipe.inference (both with the engine's sink preset)
    del pipe
    torch.cuda.empty_cache()
    pipe = make_pipe(dev)
    install_engine(pipe, build_cfg("sink", []))
    reset_engine(pipe)
    a = run(pipe, noise)
    reset_engine(pipe)
    b = run_rollout(pipe, noise)
    results["rollout"] = (a - b).abs().max().item(), a.abs().mean().item()

    for k, (dmax, scale) in results.items():
        print(f"{k:12s} max|Δ| = {dmax:.3e}   mean|x| = {scale:.3e}   {'OK' if dmax < 1e-2 * scale + 1e-6 else 'MISMATCH'}")


if __name__ == "__main__":
    main()
