"""Per-5 s-segment frame statistics: mean L*, std of L* (contrast), mean chroma C*, sharpness (log Laplacian variance of L*), high-frequency energy share.
Used to tell whether a late drop of the imaging score is real blur / texture collapse or only tone and contrast that no longer drift (the quality model favours high contrast and saturation).
Frames sampled as the quality metrics of eval/metrics.py (4 fps, 5 s segments), spatial ::2.
Output --out: one line {"video", "segments": [[L, sdL, C, logsharp, hf], ...]} per video.
Usage: python -m analysis.tone_stats --videos runs/eval/sf/tethercache_240s --out runs/analysis/tone_stats_tc.jsonl [--workers 8]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from multiprocessing import Pool

import av
import numpy as np

from eval.late_fidelity import srgb_to_lab

FPS, SEG_S = 16, 5.0


def frame_stats(rgb):
    lab = srgb_to_lab(rgb[::2, ::2])
    L = lab[..., 0]
    lap = L[1:-1, 1:-1] * 4 - L[:-2, 1:-1] - L[2:, 1:-1] - L[1:-1, :-2] - L[1:-1, 2:]
    g = np.abs(np.fft.rfft2(L - L.mean()))
    fy = np.abs(np.fft.fftfreq(L.shape[0]))[:, None]
    fx = np.fft.rfftfreq(L.shape[1])[None, :]
    hf = float((g * (np.hypot(fx, fy) > 0.25)).sum() / max(g.sum(), 1e-9))
    return [float(L.mean()), float(L.std()), float(np.hypot(lab[..., 1], lab[..., 2]).mean()),
            float(np.log(lap.var() + 1e-6)), hf]


def video_stats(path):
    seg_frames = int(FPS * SEG_S)
    acc = {}
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i % 4:
                continue
            acc.setdefault(i // seg_frames, []).append(frame_stats(f.to_ndarray(format="rgb24")))
    segs = [np.mean(acc[k], 0).round(4).tolist() for k in sorted(acc)]
    return dict(video=os.path.basename(path), segments=segs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.videos, "*.mp4")))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with Pool(a.workers) as p, open(a.out, "w") as f:
        for r in p.imap(video_stats, paths):
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("done", len(paths), "->", a.out)


if __name__ == "__main__":
    main()
