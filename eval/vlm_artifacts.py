"""Structural artifacts (duplicated objects, collapsing texture and other structural drift).
For 3 five-second clips (4 frames each, sampled as in eval.late_fidelity) in the first and last 20% of every video, Qwen2.5-VL is asked
'ignoring colour and brightness, does the clip show duplicated / deformed / merged objects or smeared texture'; the probability of Yes gives
  p_art_first / p_art_last and their difference art_rise = p_art_last - p_art_first (lower is better).
A colour shift of the decoded frames leaves the structure unchanged, so it should not differ from TetherCache (checks that the question ignores colour); the sink baseline, with the worst structural collapse, should score higher (validity check).
Writes artifacts[.<shard>].jsonl; eval.aggregate merges it into the row of the same video.
Usage: python -m eval.vlm_artifacts --videos $RUNS/eval/sf/tethercache_240s [--shard 0/1]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch

from .late_fidelity import n_frames, sample_frames
from .metrics import FPS
from .vlm_follow import Judge

QUESTION = ("These are frames from one video clip, in temporal order. Ignore colour, brightness and lighting. "
            "Does the clip contain visual artifacts, such as duplicated or multiplied objects, deformed or merged bodies, "
            "or smeared, collapsed texture?\nAnswer Yes or No.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--clip_s", type=float, default=5.0)
    ap.add_argument("--n_clips", type=int, default=3)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    vids = sorted(v for v in glob.glob(os.path.join(args.videos, "*.mp4")) if ".part" not in v)
    si, sn = map(int, args.shard.split("/"))
    vids = vids[si::sn]
    out = os.path.join(args.videos, "artifacts.jsonl" if sn == 1 else f"artifacts.{si}.jsonl")
    done = {json.loads(l)["video"] for fn in glob.glob(os.path.join(args.videos, "artifacts*.jsonl"))
            for l in open(fn) if l.strip()}
    judge = Judge(torch.device("cuda"))
    seg = int(args.clip_s * FPS)
    with open(out, "a") as fo:
        for v in vids:
            name = os.path.basename(v)
            if name in done:
                continue
            nseg = n_frames(v) // seg
            k = max(args.n_clips, int(round(0.2 * nseg)))
            first = np.linspace(0, k - 1, args.n_clips).round().astype(int)
            last = np.linspace(nseg - k, nseg - 1, args.n_clips).round().astype(int)
            clip_idx = {c: (c * seg + np.linspace(0, seg - 1, 4).round().astype(int)).tolist() for c in [*first, *last]}
            fr, _ = sample_frames(v, {i for ids in clip_idx.values() for i in ids})
            pa = {c: judge.yes(np.stack([fr[i] for i in ids]), QUESTION) for c, ids in clip_idx.items()}
            p_first = float(np.mean([pa[c] for c in first]))
            p_last = float(np.mean([pa[c] for c in last]))
            rec = dict(video=name, p_art_first=p_first, p_art_last=p_last, art_rise=p_last - p_first)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(name, {k2: round(x, 3) for k2, x in rec.items() if k2 != "video"}, flush=True)


if __name__ == "__main__":
    main()
