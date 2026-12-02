"""Main entry for long-video generation (one GPU; shard prompts across jobs for several GPUs).

Usage (from the repository root)::

    python -m ltavg.generate --backbone self_forcing --method sink --num_latents 240 \
        --prompts prompts/MovieGenVideoBench.txt --ext_prompts prompts/MovieGenVideoBench_extended.txt \
        --idx 0-127 --shard 0/4 --out $RUNS/gen/sf_sink_60s [--save_latents] [--record] [--set tau=0.5 ...]

Every video is written as <idx>_s<seed>.mp4 (16 fps, libx264 defaults, as upstream torchvision.write_video),
optionally with .latent.pt (fp16) and .stats.pt (recorded K/V statistics), plus run.json (full configuration).
Existing mp4 files are skipped, so a job can simply be rerun to resume.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import av
import numpy as np
import torch
from omegaconf import OmegaConf

from .backbones import BACKBONES, load_generator
from .config import EngineConfig
from .engine import collect_records, install_engine, refresh_anchor, reset_engine
from .presets import PRESETS, parse_value
from .rollout import latent_adain, rollout


def parse_idx(spec: str, n: int):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return [i for i in out if i < n]


def shadow_delta(d, i, k, nseg):
    """Shadow reference: difference of V means [L, H, D] between shadow clip k and shadow clip 1 (chunks 1-6, same noise, fresh cache; see analysis.shadow_target)."""
    mean = lambda j: torch.load(os.path.join(d, f"{nseg * i + j:04d}_s0.stats.pt"), map_location="cpu", weights_only=False)["mu_v"][1:7].float().mean(0)
    return mean(k) - mean(0)


def build_cfg(method: str, sets) -> EngineConfig:
    kw = dict(PRESETS[method])
    for kv in sets or []:
        key, _, val = kv.partition("=")
        kw[key] = parse_value(val)
    known = EngineConfig.__dataclass_fields__.keys()
    extra = {k: kw.pop(k) for k in list(kw) if k not in known}
    cfg = EngineConfig(**kw)
    cfg.extra.update(extra)
    return cfg


class StreamWriter:
    """Write the mp4 chunk by chunk so that the whole video never sits in memory as pixels."""

    def __init__(self, path, fps=16):
        self.path = path
        self.tmp = path + ".part"
        self.c = av.open(self.tmp, mode="w", format="mp4")
        self.s = None
        self.fps = fps

    def write(self, frames: np.ndarray):          # [T, H, W, 3] uint8
        if self.s is None:
            self.s = self.c.add_stream("libx264", rate=self.fps)
            self.s.width, self.s.height = frames.shape[2], frames.shape[1]
            self.s.pix_fmt = "yuv420p"
        for f in frames:
            for p in self.s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                self.c.mux(p)

    def close(self):
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()
        os.replace(self.tmp, self.path)


@torch.no_grad()
def decode_stream(vae, latents: torch.Tensor, writer: StreamWriter, chunk: int = 24):
    """The WAN VAE's cached_decode keeps its feature cache across calls: chunk-wise decoding equals decoding the whole video."""
    m = vae.model
    dev, dt = latents.device, latents.dtype
    scale = [vae.mean.to(device=dev, dtype=dt), 1.0 / vae.std.to(device=dev, dtype=dt)]
    z = latents.permute(0, 2, 1, 3, 4)            # [1, C, T, H, W]
    m.clear_cache()
    for s in range(0, z.shape[2], chunk):
        x = m.cached_decode(z[:, :, s:s + chunk].contiguous(), scale).float().clamp_(-1, 1)
        x = ((x[0].permute(1, 2, 3, 0) * 0.5 + 0.5) * 255.0).round().clamp(0, 255).to(torch.uint8)
        writer.write(x.cpu().numpy())
    m.clear_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="self_forcing", choices=list(BACKBONES))
    ap.add_argument("--method", default="sink", choices=list(PRESETS))
    ap.add_argument("--set", nargs="*", default=[], help="override EngineConfig fields, e.g. tau=0.5 calib_path=...")
    ap.add_argument("--num_latents", type=int, default=240, help="latent frames; 240 ~ 60 s, 960 ~ 240 s")
    ap.add_argument("--prompts", default="prompts/MovieGenVideoBench.txt")
    ap.add_argument("--ext_prompts", default="prompts/MovieGenVideoBench_extended.txt")
    ap.add_argument("--idx", default="0-127")
    ap.add_argument("--shard", default="0/1", help="i/n: process only part i")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_latents", action="store_true")
    ap.add_argument("--record", action="store_true", help="record K/V statistics (for calibration / analysis)")
    ap.add_argument("--no_video", action="store_true", help="only latents / statistics, no decoding")
    ap.add_argument("--switch_file", default=None, help="multi-segment prompt scripts (jsonl, one {id, segments:[...]} per line); --idx then indexes script ids")
    ap.add_argument("--switch_every", type=int, default=27, help="chunks per segment (27 chunks ~ 20 s)")
    ap.add_argument("--recache", action="store_true", help="recompute the cache with the new prompt at a switch (LongLive's KV re-cache)")
    ap.add_argument("--refresh_delay", type=int, default=-1, help=">=0: reference refresh, rebuild the anchor from 18 frames starting d chunks after a switch")
    ap.add_argument("--ref_delta_dir", default=None, help="shadow-clip directory; at a switch, shift ToneTether's reference to the target of the new prompt")
    ap.add_argument("--latent_tether", type=float, default=0.0,
                    help=">0: latent-space baseline, pull each chunk's per-channel mean/variance towards the first chunk with this strength")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    cfg = build_cfg(args.method, args.set)
    cfg.record = cfg.record or args.record
    spec = BACKBONES[args.backbone]

    conf = OmegaConf.merge(OmegaConf.load("configs/default_config.yaml"), OmegaConf.load(spec["config"]))
    from pipeline import CausalInferencePipeline  # upstream code; expects wan_models under cwd
    pipe = CausalInferencePipeline(conf, device=device)
    key = load_generator(pipe, args.backbone)
    pipe = pipe.to(dtype=torch.bfloat16)
    pipe.text_encoder.to(device)

    if args.switch_file:
        with open(args.switch_file, encoding="utf-8") as f:
            rows = list(map(json.loads, f))
        scripts = {d["id"]: d["segments"] for d in rows}
        noise_id = {d["id"]: d.get("noise_id", d["id"]) for d in rows}      # shadow clips: the segments of one script share the initial noise
        texts = {i: scripts[i] for i in scripts}
        n_items = max(scripts) + 1
    else:
        with open(args.prompts, encoding="utf-8") as f:
            short = [l.rstrip("\n") for l in f]
        ext = short
        if args.ext_prompts:
            with open(args.ext_prompts, encoding="utf-8") as f:
                ext = [l.rstrip("\n") for l in f]
        texts = {i: [ext[i]] for i in range(len(short))}
        noise_id = {}
        n_items = len(short)
    idxs = [i for i in parse_idx(args.idx, n_items) if i in texts]
    si, sn = map(int, args.shard.split("/"))
    idxs = idxs[si::sn]
    seeds = [int(s) for s in args.seeds.split(",")]

    # encode all prompts of this shard first, then free T5 (~11 GB), so that 24 GB cards suffice
    emb = {i: [pipe.text_encoder(text_prompts=[t])["prompt_embeds"].cpu() for t in texts[i]] for i in idxs}
    del pipe.text_encoder
    torch.cuda.empty_cache()
    pipe.generator.to(device)
    pipe.vae.to(device)
    install_engine(pipe, cfg, max_chunks=args.num_latents // pipe.num_frame_per_block + 1)

    os.makedirs(args.out, exist_ok=True)
    meta = dict(backbone=args.backbone, ckpt_key=key, method=args.method, engine=cfg.to_dict(),
                latent_tether=args.latent_tether, switch_file=args.switch_file, switch_every=args.switch_every,
                recache=args.recache, refresh_delay=args.refresh_delay, ref_delta_dir=args.ref_delta_dir,
                num_latents=args.num_latents, prompts=args.prompts, ext_prompts=args.ext_prompts,
                gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                git=os.environ.get("LTAVG_GIT", ""), job=os.environ.get("SLURM_JOB_ID", os.environ.get("JOB_ID", "")))
    with open(os.path.join(args.out, f"run.{si}.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)

    for i in idxs:
        for seed in seeds:
            stem = os.path.join(args.out, f"{i:04d}_s{seed}")
            done = stem + (".latent.pt" if args.no_video else ".mp4")
            if os.path.exists(done):
                continue
            reset_engine(pipe)
            nid = noise_id.get(i, i)
            g = torch.Generator(device=device).manual_seed(seed * 100003 + nid)
            noise = torch.randn([1, args.num_latents, 16, 60, 104], device=device, dtype=torch.bfloat16, generator=g)
            # the upstream pipeline re-noises between denoising steps with the global RNG: reset it per video so that methods are paired on the same (prompt, seed)
            torch.manual_seed(seed * 100003 + nid)
            torch.cuda.synchronize()
            t0 = time.time()
            lfn = latent_adain(tau=args.latent_tether) if args.latent_tether > 0 else None
            segs = [(k * args.switch_every, e) for k, e in enumerate(emb[i])]
            fpb = pipe.num_frame_per_block

            def on_switch(blk_i):
                if args.refresh_delay >= 0:
                    lo = (blk_i + args.refresh_delay) * fpb
                    refresh_anchor(pipe, lo, lo + 17)
                if args.ref_delta_dir:
                    d = shadow_delta(args.ref_delta_dir, i, blk_i // args.switch_every, len(emb[i])).to(device)
                    for L, blk in enumerate(pipe.generator.model.blocks):
                        blk.self_attn.ltavg_state.ref_delta = d[L]
            lat = rollout(pipe, noise, segs, latent_fn=lfn, recache=args.recache, on_switch=on_switch)
            torch.cuda.synchronize()
            t_gen = time.time() - t0
            if args.save_latents or args.no_video:
                torch.save(lat[0].half().cpu(), stem + ".latent.pt")
            if cfg.record:
                recs = collect_records(pipe)
                torch.save(recs, stem + ".stats.pt")
                if "attn" in recs:          # diagnostics go to a separate small file
                    torch.save({k: recs[k] for k in ("attn", "slot")}, stem + ".attn.pt")
            if cfg.static_gate:             # per-chunk values of the static gate
                with open(stem + ".gate.json", "w") as f:
                    json.dump(pipe.generator.model.blocks[0].self_attn.ltavg_global.static_hist, f)
            t1 = time.time()
            if not args.no_video:
                w = StreamWriter(stem + ".mp4")
                decode_stream(pipe.vae, lat, w)
                w.close()
            print(json.dumps(dict(idx=i, seed=seed, gen_s=round(t_gen, 1), dec_s=round(time.time() - t1, 1),
                                  fps=round(args.num_latents * 4 / t_gen, 2),
                                  mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)
            del lat, noise
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
