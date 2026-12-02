"""Late fidelity: dynamic degree and anchoring count any change as progression, including drift (duplicated objects, colour casts).
Here two things are measured per video, identically for all methods:
  * VLM prompt match: Qwen2.5-VL answers whether each of 3 five-second clips (4 frames each) in the first and last 20% matches the prompt;
    the probabilities of Yes p_first / p_last and their difference fid_drop (lower is better);
  * colour drift: CIELAB distance between the mean colours of the first and last 20%, dE76 (color_drift, lower is better), and the chroma difference (chroma_drift).
Writes late_fidelity[.<shard>].jsonl; eval.aggregate merges it into the row of the same video.
Usage: python -m eval.late_fidelity --videos $RUNS/eval/sf/tethercache_240s [--prompts prompts/MovieGenVideoBench.txt] [--shard 0/1]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import av
import numpy as np
import torch

from .metrics import FPS
from .vlm_follow import Judge


def sample_frames(path, want):
    """Decode only the needed frames: want is a set of frame indices -> {index: [H, W, 3] uint8}, plus the total frame count."""
    out, n = {}, 0
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in want:
                out[i] = f.to_ndarray(format="rgb24")
            n = i + 1
    return out, n


def n_frames(path):
    with av.open(path) as c:
        s = c.streams.video[0]
        return s.frames or sum(1 for _ in c.decode(video=0))


def srgb_to_lab(x):
    """x: [..., 3] uint8 -> CIELAB (D65)."""
    c = x.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--prompts", default="prompts/MovieGenVideoBench.txt")
    ap.add_argument("--clip_s", type=float, default=5.0)
    ap.add_argument("--n_clips", type=int, default=3)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    prompts = [l.rstrip("\n") for l in open(args.prompts, encoding="utf-8")]
    vids = sorted(v for v in glob.glob(os.path.join(args.videos, "*.mp4")) if ".part" not in v)
    si, sn = map(int, args.shard.split("/"))
    vids = vids[si::sn]
    out = os.path.join(args.videos, "late_fidelity.jsonl" if sn == 1 else f"late_fidelity.{si}.jsonl")
    # videos already evaluated: look at the outputs of all shards (a different shard count does not re-evaluate)
    done = {json.loads(l)["video"] for fn in glob.glob(os.path.join(args.videos, "late_fidelity*.jsonl"))
            for l in open(fn) if l.strip()}
    judge = Judge(torch.device("cuda"))
    seg = int(args.clip_s * FPS)
    with open(out, "a") as fo:
        for v in vids:
            name = os.path.basename(v)
            if name in done:
                continue
            T = n_frames(v)
            nseg = T // seg
            k = max(args.n_clips, int(round(0.2 * nseg)))
            first = np.linspace(0, k - 1, args.n_clips).round().astype(int)
            last = np.linspace(nseg - k, nseg - 1, args.n_clips).round().astype(int)
            clip_idx = {c: (c * seg + np.linspace(0, seg - 1, 4).round().astype(int)).tolist() for c in [*first, *last]}
            color_idx = list(range(0, k * seg, 8)) + list(range((nseg - k) * seg, nseg * seg, 8))
            want = {i for ids in clip_idx.values() for i in ids} | set(color_idx)
            fr, _ = sample_frames(v, want)
            desc = prompts[int(name.split("_")[0])]
            pm = {c: judge.match(np.stack([fr[i] for i in ids]), desc) for c, ids in clip_idx.items()}
            p_first = float(np.mean([pm[c] for c in first]))
            p_last = float(np.mean([pm[c] for c in last]))
            half = len(color_idx) // 2
            lab_a = srgb_to_lab(np.stack([fr[i][::4, ::4] for i in color_idx[:half]])).reshape(-1, 3).mean(0)
            lab_b = srgb_to_lab(np.stack([fr[i][::4, ::4] for i in color_idx[half:]])).reshape(-1, 3).mean(0)
            rec = dict(video=name, p_first=p_first, p_last=p_last, fid_drop=p_first - p_last,
                       color_drift=float(np.linalg.norm(lab_a - lab_b)),
                       chroma_drift=float(abs(np.hypot(*lab_a[1:]) - np.hypot(*lab_b[1:]))))
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(name, {k2: round(x, 3) for k2, x in rec.items() if k2 != "video"}, flush=True)


if __name__ == "__main__":
    main()
