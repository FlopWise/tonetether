"""Colour drift only (no VLM, CPU only): CIELAB distance between the mean colours of the first and last 20%, dE76 (color_drift), and the chroma difference (chroma_drift),
with exactly the frame sampling of eval/late_fidelity.py; writes color[.<shard>].jsonl, merged by eval.aggregate into the row of the same video.
--de2000: CIEDE2000 between the same two mean colours (de2000, closer to perception), written to color2k[.<shard>].jsonl.
Usage: python -m eval.color_drift --videos $RUNS/dev/cf/tethercache_60s [<more dirs> ...] [--shard 0/1] [--de2000] [--workers 8]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from functools import partial
from multiprocessing import Pool

import numpy as np

from .late_fidelity import n_frames, sample_frames, srgb_to_lab
from .metrics import FPS


def de2000(lab1, lab2):
    """CIEDE2000 (Sharma, Wu & Dalal 2005), kL = kC = kH = 1."""
    (L1, a1, b1), (L2, a2, b2) = lab1, lab2
    cbar = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(cbar ** 7 / (cbar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360 if c1p else 0.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360 if c2p else 0.0
    dh = h2p - h1p
    dhp = 0.0 if c1p * c2p == 0 else (dh if abs(dh) <= 180 else dh - 360 if dh > 180 else dh + 360)
    dHp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dhp / 2))
    lbar, cbarp = (L1 + L2) / 2, (c1p + c2p) / 2
    if c1p * c2p == 0:
        hbar = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbar = (h1p + h2p) / 2
    else:
        hbar = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))
    rt = -np.sin(np.radians(2 * 30 * np.exp(-(((hbar - 275) / 25) ** 2)))) * 2 * np.sqrt(cbarp ** 7 / (cbarp ** 7 + 25.0 ** 7))
    sl = 1 + 0.015 * (lbar - 50) ** 2 / np.sqrt(20 + (lbar - 50) ** 2)
    sc, sh = 1 + 0.045 * cbarp, 1 + 0.015 * cbarp * t
    dl, dc, dhh = (L2 - L1) / sl, (c2p - c1p) / sc, dHp / sh
    return float(np.sqrt(dl ** 2 + dc ** 2 + dhh ** 2 + rt * dc * dhh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, nargs="+", help="one or more video directories")
    ap.add_argument("--clip_s", type=float, default=5.0)
    ap.add_argument("--n_clips", type=int, default=3)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--de2000", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    with Pool(args.workers) as pool:
        for d in args.videos:
            run_dir(d, args, pool)


def one(v, args):
    seg = int(args.clip_s * FPS)
    nseg = n_frames(v) // seg
    k = max(args.n_clips, int(round(0.2 * nseg)))
    color_idx = list(range(0, k * seg, 8)) + list(range((nseg - k) * seg, nseg * seg, 8))
    fr, _ = sample_frames(v, set(color_idx))
    half = len(color_idx) // 2
    lab_a = srgb_to_lab(np.stack([fr[i][::4, ::4] for i in color_idx[:half]])).reshape(-1, 3).mean(0)
    lab_b = srgb_to_lab(np.stack([fr[i][::4, ::4] for i in color_idx[half:]])).reshape(-1, 3).mean(0)
    if args.de2000:
        return dict(video=os.path.basename(v), de2000=de2000(lab_a, lab_b))
    return dict(video=os.path.basename(v), color_drift=float(np.linalg.norm(lab_a - lab_b)),
                chroma_drift=float(abs(np.hypot(*lab_a[1:]) - np.hypot(*lab_b[1:]))))


def run_dir(d, args, pool):
    vids = sorted(v for v in glob.glob(os.path.join(d, "*.mp4")) if ".part" not in v)
    si, sn = map(int, args.shard.split("/"))
    vids = vids[si::sn]
    base = "color2k" if args.de2000 else "color"
    out = os.path.join(d, f"{base}.jsonl" if sn == 1 else f"{base}.{si}.jsonl")
    done = {json.loads(l)["video"] for fn in glob.glob(os.path.join(d, f"{base}.*jsonl")) for l in open(fn) if l.strip()}
    todo = [v for v in vids if os.path.basename(v) not in done]
    with open(out, "a") as fo:
        for rec in pool.imap(partial(one, args=args), todo):
            fo.write(json.dumps(rec) + "\n")
            fo.flush()


if __name__ == "__main__":
    main()
