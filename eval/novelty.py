"""Novelty: does a video produce content not shown before (complements flow-based dynamic degree and first-last anchoring, which cannot see loops).
DINO ViT-B/16 CLS features f_t of one frame per second, m_t = max_{s <= t - Delta} cos(f_t, f_s) (Delta = 10 s), novelty = mean of (1 - m_t) over the second half x100;
recur = share of the second half with m_t >= 0.9, x100. Novelty is near 0 when a video returns to earlier content (loops, still frames, returning to the sink).
Features are also saved as <stem>.dino1s.npy (fp16), so a changed definition needs no recomputation.
Usage: python -m eval.novelty --root runs --dirs eval/sf/sink_240s ... --shard 0/4 --workers 4
Output: <dir>/novelty[.<shard>].jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from multiprocessing import Pool

import av
import numpy as np
import torch
import torch.nn.functional as F

from .metrics import FPS, IMNET_MEAN, IMNET_STD, _norm, _short

GAP = 10


def read(path):
    with av.open(path) as c:
        c.streams.video[0].thread_type = "AUTO"
        return np.stack([f.to_ndarray(format="rgb24")[::2, ::2] for i, f in enumerate(c.decode(video=0)) if i % FPS == 0])


def score(f):
    S = f @ f.T
    T = len(f)
    m = np.array([S[t, :t - GAP + 1].max() for t in range(GAP, T)])
    last = m[len(m) // 2:]
    return dict(novelty=float(100 * (1 - last).mean()), recur=float(100 * (last >= 0.9).mean()), n_s=int(T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from transformers import ViTModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ViTModel.from_pretrained("facebook/dino-vitb16", add_pooling_layer=False).to(dev).eval().half()
    si, sn = map(int, a.shard.split("/"))
    with Pool(a.workers) as pool:
        for d in a.dirs:
            d = os.path.join(a.root, d)
            vids = sorted(v for v in glob.glob(os.path.join(d, "*.mp4")) if ".part" not in v)[si::sn]
            out = os.path.join(d, "novelty.jsonl" if sn == 1 else f"novelty.{si}.jsonl")
            done = {json.loads(l)["video"] for fn in glob.glob(os.path.join(d, "novelty*.jsonl")) for l in open(fn) if l.strip()}
            vids = [v for v in vids if os.path.basename(v) not in done]
            with open(out, "a") as fo:
                for v, fr in zip(vids, pool.imap(read, vids)):
                    x = torch.from_numpy(fr).to(dev).permute(0, 3, 1, 2).float() / 255.0
                    x = F.interpolate(x, size=_short(x, 224), mode="bilinear", antialias=False, align_corners=False)
                    x = _norm(x, IMNET_MEAN, IMNET_STD).half()
                    with torch.no_grad():
                        f = torch.cat([model(pixel_values=b, interpolate_pos_encoding=True).last_hidden_state[:, 0] for b in x.split(64)])
                    f = F.normalize(f.float(), dim=-1).cpu().numpy()
                    np.save(v[:-4] + ".dino1s.npy", f.astype(np.float16))
                    fo.write(json.dumps(dict(video=os.path.basename(v), **score(f))) + "\n")
                    fo.flush()
            print("done", d, len(vids), flush=True)


if __name__ == "__main__":
    main()
