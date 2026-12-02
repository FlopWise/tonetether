"""Backbone registry: config file, weight path and which state dict to read.

Weights live in $LTAVG_MODELS (default ./models).
The Wan base model is read from ./wan_models (a relative path hard-coded in the upstream code).
"""
from __future__ import annotations

import os
from collections import OrderedDict

import torch

MODELS = os.environ.get("LTAVG_MODELS", "models")

BACKBONES = {
    "self_forcing": dict(config="configs/self_forcing_dmd.yaml",
                         ckpt="checkpoints/self_forcing_dmd.pt", key="generator_ema"),
    "causal_forcing": dict(config="configs/causal_forcing_dmd_chunkwise.yaml",
                           ckpt="checkpoints/causal_forcing/chunkwise/causal_forcing.pt", key="generator_ema"),
    "rolling_forcing": dict(config="configs/rolling_forcing_dmd.yaml",
                            ckpt="checkpoints/rolling_forcing_dmd.pt", key="generator_ema"),
    # LongLive: base + rank-256 LoRA (merged into the weights); its native cache is a 12-frame window (3 sink frames) with absolute RoPE
    "longlive": dict(config="configs/longlive_inference.yaml", ckpt="checkpoints/longlive/models/longlive_base.pt",
                     key="generator", lora="checkpoints/longlive/models/lora.pt", lora_scale=1.0),
    # Krea Realtime 14B: the safetensors file holds the generator state dict (keys start with model.); the base directory only holds config.json
    "krea": dict(config="configs/krea_14b.yaml", ckpt="krea/krea-realtime-video-14b.safetensors", key="safetensors"),
}


def load_generator(pipeline, name: str):
    spec = BACKBONES[name]
    if spec["ckpt"].endswith(".safetensors"):
        from safetensors.torch import load_file
        key, gen = spec["key"], load_file(os.path.join(MODELS, spec["ckpt"]))
    else:
        sd = torch.load(os.path.join(MODELS, spec["ckpt"]), map_location="cpu", weights_only=False)
        key = spec["key"] if spec["key"] in sd else "generator"
        gen = OrderedDict((k.replace("_fsdp_wrapped_module.", ""), v) for k, v in sd[key].items())
    missing, unexpected = pipeline.generator.load_state_dict(gen, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{name}: missing={missing[:5]}… ({len(missing)}) unexpected={unexpected[:5]}… ({len(unexpected)})")
    if "lora" in spec:
        _merge_lora(pipeline.generator.model, os.path.join(MODELS, spec["lora"]), spec.get("lora_scale", 1.0))
    return key


@torch.no_grad()
def _merge_lora(model, path, scale):
    """Merge a peft-format LoRA (base_model.model.<module>.lora_A/B.weight) into the Linear weights: W += scale * B @ A."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("generator_lora", sd)
    mods = dict(model.named_modules())
    n = 0
    for k, a in sd.items():
        if not k.endswith("lora_A.weight"):
            continue
        name = k[len("base_model.model."):-len(".lora_A.weight")]
        b = sd[k.replace("lora_A", "lora_B")]
        lin = mods[name]
        lin.weight += (scale * (b.float() @ a.float())).to(lin.weight.dtype)
        n += 1
    print(f"merged {n} LoRA layers from {os.path.basename(path)}", flush=True)
