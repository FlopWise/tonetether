"""Autoregressive inference loop (same numerical path as inference in pipeline/causal_inference.py) with two hooks:

* latent_fn(chunk_latent, chunk_idx) -> chunk_latent: called after a chunk is denoised and before it is output and written by the context pass,
  for latent-space correction baselines (e.g. aligning per-channel mean / variance to the first chunk).
* prompt switches: segments = [(start chunk, prompt_embeds), ...]; the cross-attention cache is reset at a switch,
  and with recache=True the cached frames are re-run through the context pass with the new prompt (LongLive's KV re-cache).
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch


@torch.no_grad()
def rollout(pipe, noise: torch.Tensor, segments: List[Tuple[int, torch.Tensor]],
            latent_fn: Optional[Callable] = None, recache: bool = False, on_switch: Optional[Callable] = None):
    b, n_frames = noise.shape[:2]
    fpb = pipe.num_frame_per_block
    assert n_frames % fpb == 0
    n_blocks = n_frames // fpb
    dev, dt = noise.device, noise.dtype
    out = torch.zeros_like(noise)
    if pipe.kv_cache1 is None:
        pipe._initialize_kv_cache(batch_size=b, dtype=dt, device=dev)
        pipe._initialize_crossattn_cache(batch_size=b, dtype=dt, device=dev)
    else:
        for blk in range(pipe.num_transformer_blocks):
            pipe.crossattn_cache[blk]["is_init"] = False
        for kv in pipe.kv_cache1:
            kv["global_end_index"] = torch.tensor([0], dtype=torch.long, device=dev)
            kv["local_end_index"] = torch.tensor([0], dtype=torch.long, device=dev)
    seg_starts = [s for s, _ in segments]
    cond = {"prompt_embeds": segments[0][1].to(dev)}
    fsl = pipe.frame_seq_length
    for blk_i in range(n_blocks):
        if blk_i in seg_starts and blk_i > 0:
            cond = {"prompt_embeds": segments[seg_starts.index(blk_i)][1].to(dev)}
            for c in range(pipe.num_transformer_blocks):
                pipe.crossattn_cache[c]["is_init"] = False
            if on_switch is not None:
                on_switch(blk_i)
            if recache:
                _recache(pipe, out, blk_i * fpb, cond)
        f0 = blk_i * fpb
        x = noise[:, f0:f0 + fpb]
        for i, t in enumerate(pipe.denoising_step_list):
            ts = torch.ones([b, fpb], device=dev, dtype=torch.int64) * t
            _, pred = pipe.generator(noisy_image_or_video=x, conditional_dict=cond, timestep=ts,
                                     kv_cache=pipe.kv_cache1, crossattn_cache=pipe.crossattn_cache,
                                     current_start=f0 * fsl)
            if i < len(pipe.denoising_step_list) - 1:
                nt = pipe.denoising_step_list[i + 1]
                x = pipe.scheduler.add_noise(pred.flatten(0, 1), torch.randn_like(pred.flatten(0, 1)),
                                             nt * torch.ones([b * fpb], device=dev, dtype=torch.long)).unflatten(0, pred.shape[:2])
        if latent_fn is not None:
            pred = latent_fn(pred, blk_i)
        out[:, f0:f0 + fpb] = pred
        ctx_t = torch.ones_like(ts) * pipe.args.context_noise
        pipe.generator(noisy_image_or_video=pred, conditional_dict=cond, timestep=ctx_t,
                       kv_cache=pipe.kv_cache1, crossattn_cache=pipe.crossattn_cache, current_start=f0 * fsl)
    return out


def _recache(pipe, out, f_end, cond):
    """LongLive-style KV re-cache: re-run the context pass on the latest frames in the window with the new prompt.
    Only for the sink + sliding-window (fifo) layout: clear the cache, then write back the sink frames and the latest (budget - sink) frames in time order."""
    fpb = pipe.num_frame_per_block
    fsl = pipe.frame_seq_length
    attn0 = pipe.generator.model.blocks[0].self_attn
    S, K = attn0.ltavg_cfg.sink, attn0.ltavg_cfg.budget
    from .engine import reset_engine
    reset_engine(pipe)
    for kv in pipe.kv_cache1:
        kv["global_end_index"].zero_()
        kv["local_end_index"].zero_()
    keep = list(range(0, S)) + list(range(max(S, f_end - (K - S)), f_end))
    # replay chunk by chunk (frames within a chunk are contiguous); the engine handles positions according to the RoPE mode
    chunks = sorted({f // fpb for f in keep})
    b = out.shape[0]
    for c in chunks:
        f0 = c * fpb
        ts = torch.ones([b, fpb], device=out.device, dtype=torch.int64) * pipe.args.context_noise
        pipe.generator(noisy_image_or_video=out[:, f0:f0 + fpb], conditional_dict=cond, timestep=ts,
                       kv_cache=pipe.kv_cache1, crossattn_cache=pipe.crossattn_cache, current_start=f0 * fsl)


def latent_adain(ref_chunks: int = 1, tau: float = 1.0):
    """Latent-space baseline: pull each chunk's per-channel mean / std by tau towards the statistics of the first ref_chunks chunks."""
    state = {}

    def fn(pred, blk_i):
        x = pred.float()                                  # [B, F, C, H, W]
        mu = x.mean(dim=(1, 3, 4), keepdim=True)
        sd = x.std(dim=(1, 3, 4), keepdim=True).clamp_min(1e-6)
        if blk_i < ref_chunks:
            state.setdefault("mu", []).append(mu)
            state.setdefault("sd", []).append(sd)
            return pred
        rmu = torch.stack(state["mu"]).mean(0)
        rsd = torch.stack(state["sd"]).mean(0)
        y = (x - mu) / sd * rsd + rmu
        return ((1 - tau) * x + tau * y).to(pred.dtype)
    return fn
