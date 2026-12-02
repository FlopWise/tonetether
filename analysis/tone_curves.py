"""Per-video tone curves per 5 s segment [L*, a*, b*, C*, std of L*], one npz per directory, for analyses such as how systematic drift is (decoding only, CPU).
Frame sampling: one frame in 8, spatial ::4; colours differ from eval.color_drift only in sampling density.
Usage: python -m analysis.tone_curves --root runs --dirs eval/sf/sink_240s eval/sf/tethercache_240s ... --out runs/analysis/tone_curves --workers 16
Output: <out>/<directory with / replaced by __>.npz with keys videos (file names) and curves ([N, T, 5], T = segments of the shortest video in the directory).
"""
from __future__ import annotations

import argparse
import glob
import os
from multiprocessing import Pool

import av
import numpy as np

from eval.late_fidelity import srgb_to_lab

SEG = 80        # one segment = 5 s = 80 frames


def curve(path):
    acc, cnt = {}, {}
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i % 8:
                continue
            lab = srgb_to_lab(f.to_ndarray(format="rgb24")[::4, ::4]).reshape(-1, 3)
            s = i // SEG
            acc[s] = acc.get(s, 0) + np.array([*lab.mean(0), np.hypot(lab[:, 1], lab[:, 2]).mean(), lab[:, 0].std()])
            cnt[s] = cnt.get(s, 0) + 1
    return np.array([acc[s] / cnt[s] for s in sorted(acc)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as pool:
        for d in a.dirs:
            out = os.path.join(a.out, d.replace("/", "__") + ".npz")
            if os.path.exists(out):
                continue
            vids = sorted(v for v in glob.glob(os.path.join(a.root, d, "*.mp4")) if ".part" not in v)
            cs = pool.map(curve, vids, chunksize=2)
            t = min(len(c) for c in cs)
            np.savez(out, videos=np.array([os.path.basename(v) for v in vids]), curves=np.stack([c[:t] for c in cs]))
            print("done", d, len(vids), t, flush=True)


if __name__ == "__main__":
    main()
