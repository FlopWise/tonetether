"""VLM pairwise preference: for the videos of two methods on the same prompt, 4 frames from the last 20% of each; Qwen2.5-VL picks the one that matches the description better with fewer artifacts.
Absolute scores (late_fidelity) are noisy; pairwise comparison is more sensitive. Both orders are asked and averaged to cancel position bias:
  pref = 1/2 [P(choose A | A first) + P(choose A | A second)], 0.5 = no preference.
Writes $A/pairwise_vs_<name of dir B>.jsonl (per video: video, pref, the two raw probabilities).
Usage: python -m eval.vlm_pairwise --a $RUNS/eval/sf/tc_kalcal_col_t1_240s --b $RUNS/eval/sf/tethercache_240s [--prompts ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image

from .late_fidelity import n_frames, sample_frames
from .vlm_follow import Judge

Q = ("Two videos were generated from the same description:\n\"{desc}\"\n"
     "The first {n} images are frames from the end of Video 1, the next {n} images are frames from the end of Video 2, "
     "in temporal order. Which video still matches the description better, with fewer artifacts such as duplicated or "
     "deformed objects, unnatural colour shifts, blur or texture collapse? Answer with a single digit, 1 or 2.")
# --question color: the general question covers colour casts only as one item; here each video shows its first k and last k frames and the question asks only whether colour stays consistent
Q_COLOR = ("Two videos were generated from the same description:\n\"{desc}\"\n"
           "Images 1-{n2} are from Video 1: its first {k} images are from the beginning of the video and the next {k} from its end. "
           "Images {n2p}-{n4} are from Video 2 in the same way. Which video keeps the colours at its end more consistent with its "
           "beginning, without an unnatural colour cast, fading or oversaturation? Answer with a single digit, 1 or 2.")


class PairJudge(Judge):
    def __init__(self, device):
        super().__init__(device)
        tok = self.proc.tokenizer
        self.ids.update({c: tok.encode(c, add_special_tokens=False)[0] for c in ("1", "2")})

    @torch.no_grad()
    def prefer_first(self, fa, fb, desc, color=False):
        imgs = [Image.fromarray(f).resize((448, 252)) for f in [*fa, *fb]]
        n = len(fa)
        text = (Q_COLOR.format(desc=desc, k=n // 2, n2=n, n2p=n + 1, n4=2 * n) if color else Q.format(desc=desc, n=n))
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]
        prompt = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        inp = self.proc(text=[prompt], images=imgs, return_tensors="pt").to(self.dev)
        lg = self.model(**inp).logits[0, -1].float()
        return float(torch.softmax(torch.stack([lg[self.ids["1"]], lg[self.ids["2"]]]), 0)[0])


def late_frames(path, n=4, frac=0.2):
    T = n_frames(path)
    idx = np.linspace(int(T * (1 - frac)), T - 1, n).round().astype(int).tolist()
    fr, _ = sample_frames(path, set(idx))
    return [fr[i] for i in idx]


def begin_end_frames(path, k=2, frac=0.2):
    """First k frames (2-5 s, inside the training window) + last k frames (last frac)."""
    T = n_frames(path)
    idx = np.linspace(32, 80, k).round().astype(int).tolist() + np.linspace(int(T * (1 - frac)), T - 1, k).round().astype(int).tolist()
    fr, _ = sample_frames(path, set(idx))
    return [fr[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--prompts", default="prompts/MovieGenVideoBench.txt")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--question", choices=["quality", "color"], default="quality")
    args = ap.parse_args()
    color = args.question == "color"
    prompts = [l.rstrip("\n") for l in open(args.prompts, encoding="utf-8")]
    names = sorted(os.path.basename(v) for v in glob.glob(os.path.join(args.a, "*.mp4")) if ".part" not in v)
    names = [n for n in names if os.path.exists(os.path.join(args.b, n))]
    tag = "pairwise_color" if color else "pairwise"
    out = os.path.join(args.a, f"{tag}_vs_{os.path.basename(os.path.normpath(args.b))}.jsonl")
    done = {json.loads(l)["video"] for l in open(out)} if os.path.exists(out) else set()
    judge = PairJudge(torch.device("cuda"))
    with open(out, "a") as fo:
        for name in names:
            if name in done:
                continue
            desc = prompts[int(name.split("_")[0])]
            get = (lambda v: begin_end_frames(v, args.n // 2)) if color else (lambda v: late_frames(v, args.n))
            fa, fb = get(os.path.join(args.a, name)), get(os.path.join(args.b, name))
            p_ab = judge.prefer_first(fa, fb, desc, color)          # choose A with A first
            p_ba = 1.0 - judge.prefer_first(fb, fa, desc, color)    # choose A with A second
            rec = dict(video=name, pref=0.5 * (p_ab + p_ba), p_ab=p_ab, p_ba=p_ba)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(name, round(rec["pref"], 3), round(p_ab, 3), round(p_ba, 3), flush=True)


if __name__ == "__main__":
    main()
