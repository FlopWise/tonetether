"""Post-hoc colour correction baselines in pixel space: causal CIELAB correction of the decoded video block by block (12 frames = one generated chunk), written back to mp4
with the generator's encoding (libx264 defaults, yuv420p, 16 fps) and evaluated as usual. Reference = the frames after the first chunk within the first 5 s (the same span as the cache anchor).

  full: align the mean and std of every L*a*b* channel of each block to the reference (Reinhard); removes all global tone change, including legitimate change;
  ema : shift the mean only; the deviation is first filtered by a causal EMA (gain --alpha), then a share --gamma of it is removed: a partial, smooth correction like the tether in the cache,
        with gamma tuned on development prompts to match ToneTether's colour-drift reduction.
Usage: python -m analysis.posthoc_color --src runs/eval/sf/tethercache_240s --out runs/eval/sf/posthoc_full_240s --mode full [--workers 16]
      Several --src/--out pairs are allowed; --gamma may be a list as long as --out (repeat the same --src to sweep gamma).
"""
from __future__ import annotations

import argparse
import glob
import os
from multiprocessing import Pool

import av
import numpy as np

from eval.late_fidelity import srgb_to_lab

CHUNK, REF = 12, (12, 80)          # frames: one chunk; reference span [12, 80) (skip the first chunk, up to 5 s)
SEG_FRAMES = 27 * CHUNK            # frames per script segment (for --shadow)
WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)
M_INV = np.linalg.inv(np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                                [0.0193339, 0.1191920, 0.9503041]])).astype(np.float32)


def lab_to_srgb(lab):
    """[..., 3] CIELAB (D65) -> uint8 sRGB (inverse of srgb_to_lab)."""
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    d = 6 / 29
    xyz = np.where(f > d, f ** 3, 3 * d * d * (f - 4 / 29)) * WHITE
    c = np.clip(xyz @ M_INV.T, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.clip(np.round(c * 255), 0, 255).astype(np.uint8)


class StreamWriter:
    """Same encoding as ltavg.generate.StreamWriter (libx264 defaults, yuv420p, 16 fps); importing that module initializes CUDA, which CPU nodes lack."""

    def __init__(self, path, fps=16):
        self.path, self.tmp, self.fps, self.s = path, path + ".part", fps, None
        self.c = av.open(self.tmp, mode="w", format="mp4")

    def write(self, frames):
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


def frames(path):
    with av.open(path) as c:
        for f in c.decode(video=0):
            yield f.to_ndarray(format="rgb24")


def correct(job):
    src, out, mode, alpha, gamma, tgt = job                             # tgt: per-segment target L*a*b* offset from the opening [segments, 3] (shadow target), None = no offset
    if os.path.exists(out):
        return out
    w, buf, ref, ema = StreamWriter(out), [], None, None
    ref_frames = []
    start = 0

    def flush(block):
        nonlocal ref, ema, start
        off = 0.0 if tgt is None else tgt[min(start // SEG_FRAMES, len(tgt) - 1)]
        start += len(block)
        lab = srgb_to_lab(np.stack(block)).astype(np.float32)          # [T, H, W, 3]
        if ref is None:                                                 # unchanged up to and including the reference span
            return np.stack(block)
        m = lab.reshape(-1, 3).mean(0)
        if mode == "full":
            s = lab.reshape(-1, 3).std(0)
            lab = (lab - m) * (ref[1] / np.maximum(s, 1e-3)) + ref[0] + off
        else:
            ema = m if ema is None else ema + alpha * (m - ema)
            lab = lab - gamma * (ema - ref[0] - off)
        return lab_to_srgb(lab)

    for i, fr in enumerate(frames(src)):
        if REF[0] <= i < REF[1]:
            ref_frames.append(fr[::4, ::4])
        if i == REF[1]:
            lr = srgb_to_lab(np.stack(ref_frames)).reshape(-1, 3)
            ref = (lr.mean(0).astype(np.float32), lr.std(0).astype(np.float32))
        buf.append(fr)
        if len(buf) == CHUNK:
            w.write(flush(buf))
            buf = []
    if buf:
        w.write(flush(buf))
    w.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", nargs="+", required=True)
    ap.add_argument("--mode", choices=["full", "ema"], default="full")
    ap.add_argument("--alpha", type=float, default=0.1, help="ema: causal EMA gain of the mean deviation (per block)")
    ap.add_argument("--gamma", type=float, nargs="+", default=[0.3], help="ema: share removed (one value, or one per --out for a sweep)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NTHREADS", "8")))
    ap.add_argument("--shadow", default=None, help="shadow-clip directory; target tone = opening + [shadow(k) - shadow(1)] (for script videos, --nseg segments each)")
    ap.add_argument("--nseg", type=int, default=3)
    a = ap.parse_args()
    assert len(a.src) == len(a.out) and len(a.gamma) in (1, len(a.out))
    jobs = []
    targets = {}
    if a.shadow:
        from analysis.shadow_target import tone
        ids = sorted({int(os.path.basename(p)[:4]) for s in a.src for p in glob.glob(os.path.join(s, "*.mp4")) if ".part" not in p})
        with Pool(a.workers) as pool:
            t = pool.map(tone, [os.path.join(a.shadow, f"{a.nseg * i + k:04d}_s0.mp4") for i in ids for k in range(a.nseg)])
        t = np.array(t, np.float32)[:, :3].reshape(len(ids), a.nseg, 3)
        targets = {i: t[n] - t[n, 0] for n, i in enumerate(ids)}
    for s, o, g in zip(a.src, a.out, a.gamma * len(a.out) if len(a.gamma) == 1 else a.gamma):
        os.makedirs(o, exist_ok=True)
        jobs += [(p, os.path.join(o, os.path.basename(p)), a.mode, a.alpha, g, targets.get(int(os.path.basename(p)[:4])))
                 for p in sorted(glob.glob(os.path.join(s, "*.mp4"))) if ".part" not in p]
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(correct, jobs)):
            if i % 32 == 0:
                print(i, r, flush=True)
    print("done", len(jobs))


if __name__ == "__main__":
    main()
