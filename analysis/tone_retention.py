"""How much legitimate tone change is kept: in the three-segment scripts (e.g. prompts/tone_switch96.jsonl) the subject stays and only light / season / tone change by script,
and each segment lists the expected direction of change (expect[k] = {L/a/b/C: +-1}, relative to the previous segment). Per video, take the mean L*, a*, b*, chroma C* of the last 5 s of each segment,
the difference Delta between consecutive segments, and for every expectation sign*Delta (change along the expected direction; larger = more kept) and whether the sign agrees.
Output --out: one line {"video", "segs": [[L, a, b, C], ...], "items": [[segment, statistic, expected sign, Delta], ...]} per video.
Usage: python -m analysis.tone_retention --videos runs/tone/sf/tc06 --script prompts/tone_switch96.jsonl --out runs/analysis/tone_ret96/tc06.jsonl
      Several --videos/--out pairs are allowed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from functools import partial
from multiprocessing import Pool

import av
import numpy as np

from eval.late_fidelity import srgb_to_lab

FPS, TAIL_S, NSEG = 16, 5.0, 3
IDX = {"L": 0, "a": 1, "b": 2, "C": 3}


def seg_tone(path):
    with av.open(path) as c:
        fr = [f.to_ndarray(format="rgb24")[::4, ::4] for i, f in enumerate(c.decode(video=0)) if i % 4 == 0]
    n = len(fr) * 4                                   # original frame count (approximate)
    out = []
    for k in range(NSEG):
        end = (k + 1) * n // NSEG
        lo = max(k * n // NSEG, end - int(TAIL_S * FPS))
        lab = srgb_to_lab(np.stack(fr[lo // 4:end // 4])).reshape(-1, 3)
        m = lab.mean(0)
        out.append([float(m[0]), float(m[1]), float(m[2]), float(np.hypot(lab[:, 1], lab[:, 2]).mean())])
    return out


def one(path, scripts):
    sid = int(os.path.basename(path).split("_")[0])
    segs = seg_tone(path)
    items = [[k, s, sign, segs[k][IDX[s]] - segs[k - 1][IDX[s]]]
             for k, exp in enumerate(scripts[sid]["expect"]) if k > 0 for s, sign in exp.items()]
    return dict(video=os.path.basename(path), segs=segs, items=items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", nargs="+", required=True)
    ap.add_argument("--script", default="prompts/tone_switch32.jsonl")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NTHREADS", "8")))
    a = ap.parse_args()
    scripts = {r["id"]: r for r in map(json.loads, open(a.script))}
    with Pool(a.workers) as pool:
        for d, o in zip(a.videos, a.out):
            paths = sorted(p for p in glob.glob(os.path.join(d, "*.mp4")) if ".part" not in p)
            os.makedirs(os.path.dirname(o) or ".", exist_ok=True)
            with open(o, "w") as f:
                for r in pool.imap(partial(one, scripts=scripts), paths):
                    f.write(json.dumps(r) + "\n")
            print("done", d, len(paths), "->", o, flush=True)


if __name__ == "__main__":
    main()
