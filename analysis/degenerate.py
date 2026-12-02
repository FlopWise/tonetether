"""Degenerate baselines: videos without any new content, evaluated as usual, to check whether long-video metrics rank 'nothing happens' best.
  loop : the first --clip seconds (after the first chunk) played forward and backward to the original length;
  still: the frame at second --clip repeated to the original length.
Same encoding as analysis.posthoc_color. --src and --out come in pairs, one --mode per --out.
Usage: python -m analysis.degenerate --src runs/eval/sf/tethercache_240s --out runs/eval/sf/degen_loop5_240s --mode loop --clip 5 [--workers 16]
"""
from __future__ import annotations

import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np

from analysis.posthoc_color import CHUNK, StreamWriter, frames

FPS = 16


def make(job):
    src, out, mode, clip = job
    if os.path.exists(out):
        return out
    n, buf = 0, []
    stop = CHUNK + int(clip * FPS)
    for f in frames(src):
        if CHUNK <= n < stop:
            buf.append(f)
        n += 1
    w = StreamWriter(out)
    if mode == "still":
        block = np.repeat(buf[-1][None], 240, axis=0)       # write in blocks: expanding the whole video at once takes 4.6 GB
        for s in range(0, n, 240):
            w.write(block[:n - s])
    else:
        # ping-pong loop (... a b c b a ...), so the seam is not counted as motion
        cyc = np.stack(buf + buf[-2:0:-1])
        idx = np.arange(n) % len(cyc)
        for s in range(0, n, 240):
            w.write(cyc[idx[s:s + 240]])
    w.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", nargs="+", required=True)
    ap.add_argument("--mode", nargs="+", required=True, choices=["loop", "still"])
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    assert len(a.src) == len(a.out) == len(a.mode)
    jobs = []
    for src, out, mode in zip(a.src, a.out, a.mode):
        os.makedirs(out, exist_ok=True)
        jobs += [(v, os.path.join(out, os.path.basename(v)), mode, a.clip) for v in sorted(glob.glob(os.path.join(src, "*.mp4"))) if ".part" not in v]
    with Pool(a.workers) as pool:
        for i, o in enumerate(pool.imap_unordered(make, jobs, chunksize=1)):
            if i % 32 == 0:
                print(i, len(jobs), o, flush=True)
    print("done", len(jobs))


if __name__ == "__main__":
    main()
