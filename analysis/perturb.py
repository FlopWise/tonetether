"""Controlled checks of novelty: perturbations of TetherCache videos fixed in advance, evaluated as usual, to see how every metric responds.
  tone : L*a*b* offset of the whole video ramping linearly from 0 to (-6, +4, +8) (dE76 10.8);
  swap : from second --t0 on, the frames of the next video (sorted by name, another prompt) at the same time;
  blur : from second --t0 on, Gaussian blur with sigma ramping linearly from 0 to 3 px;
  dup  : from second --t0 on, the central 1/3 x 1/3 of the frame (feathered ellipse) blended onto the right, alpha ramping from 0 to 1 over 60 s, then held;
  copy : no change, only re-encoded once (control for the re-encoding itself).
Same encoding as analysis.posthoc_color; only the first --n videos after sorting. --src, --out and --mode come in pairs.
Usage: python -m analysis.perturb --src runs/eval/sf/tethercache_240s --out runs/eval/sf/pert_tone_240s --mode tone [--n 64] [--workers 16]
"""
from __future__ import annotations

import argparse
import glob
import os
from multiprocessing import Pool

import av
import numpy as np
from PIL import Image, ImageFilter

from analysis.posthoc_color import StreamWriter, frames, lab_to_srgb
from eval.late_fidelity import srgb_to_lab

FPS = 16
TONE = np.array([-6.0, 4.0, 8.0])
SIGMA = 3.0
DUP_RAMP_S = 60.0


def count(path):
    with av.open(path) as c:
        n = c.streams.video[0].frames
    return n or sum(1 for _ in frames(path))


def ramp(i, a, b):
    return float(np.clip((i - a) / max(b - a, 1), 0.0, 1.0))


def ellipse(h, w):
    y, x = np.mgrid[:h, :w]
    r = np.hypot((y + 0.5) / h * 2 - 1, (x + 0.5) / w * 2 - 1)
    return np.clip((1 - r) / 0.25, 0, 1)[..., None].astype(np.float32)     # feather the outer quarter of the radius


def make(job):
    src, out, mode, partner, t0 = job
    if os.path.exists(out):
        return out
    n, i0 = count(src), int(t0 * FPS)
    other = frames(partner) if mode == "swap" else None
    w, buf, mask = StreamWriter(out), [], None
    for i, f in enumerate(frames(src)):
        g = next(other, None) if other is not None else None             # advance every frame to stay at the same time
        if mode == "tone":
            f = lab_to_srgb((srgb_to_lab(f) + ramp(i, 0, n - 1) * TONE).astype(np.float32))
        elif i >= i0 and mode == "swap" and g is not None:
            f = g
        elif i >= i0 and mode == "blur":
            s = SIGMA * ramp(i, i0, n - 1)
            if s > 0.05:
                f = np.asarray(Image.fromarray(f).filter(ImageFilter.GaussianBlur(s)))
        elif i >= i0 and mode == "dup":
            h, wd = f.shape[0] // 3, f.shape[1] // 3
            if mask is None:
                mask = ellipse(h, wd)
            a = ramp(i, i0, i0 + DUP_RAMP_S * FPS) * mask
            f = f.copy()
            dst = f[h:2 * h, 2 * wd:3 * wd].astype(np.float32)
            f[h:2 * h, 2 * wd:3 * wd] = np.round(dst * (1 - a) + f[h:2 * h, wd:2 * wd].astype(np.float32) * a).astype(np.uint8)
        buf.append(f)
        if len(buf) == 240:
            w.write(np.stack(buf))
            buf = []
    if buf:
        w.write(np.stack(buf))
    w.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", nargs="+", required=True)
    ap.add_argument("--mode", nargs="+", required=True, choices=["tone", "swap", "blur", "dup", "copy"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--t0", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    assert len(a.src) == len(a.out) == len(a.mode)
    jobs = []
    for src, out, mode in zip(a.src, a.out, a.mode):
        os.makedirs(out, exist_ok=True)
        vids = sorted(v for v in glob.glob(os.path.join(src, "*.mp4")) if ".part" not in v)
        jobs += [(v, os.path.join(out, os.path.basename(v)), mode, vids[(k + 1) % len(vids)], a.t0) for k, v in enumerate(vids[:a.n])]
    with Pool(a.workers) as pool:
        for i, o in enumerate(pool.imap_unordered(make, jobs, chunksize=1)):
            if i % 16 == 0:
                print(i, len(jobs), o, flush=True)
    print("done", len(jobs))


if __name__ == "__main__":
    main()
