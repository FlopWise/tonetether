"""Progression under prompt switches: a VLM two-way choice.

For every 5 s clip after a switch, 4 frames are shown to Qwen2.5-VL: 'does this video match A or B better?' (A/B = previous and current prompt, order randomized against position bias);
the logits of A/B give the probability p_follow of choosing the current prompt. Every segment (including segment 0) also gets a Yes/No match probability p_match for its own prompt.
Writes vlm_follow.jsonl: per-clip p_follow / p_match and their means for every video.
Usage: python -m eval.vlm_follow --videos $RUNS/switch/sf/<method> --switch_file prompts/switch48.jsonl [--shard 0/1]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np
import torch

from .metrics import FPS, read_frames

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


class Judge:
    def __init__(self, device):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
        tok = self.proc.tokenizer
        self.ids = {c: tok.encode(c, add_special_tokens=False)[0] for c in ("A", "B", "Yes", "No")}
        self.dev = device

    @torch.no_grad()
    def _logits(self, frames, text):
        from PIL import Image
        imgs = [Image.fromarray(f).resize((448, 252)) for f in frames]
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]
        msgs = [{"role": "user", "content": content}]
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = self.proc(text=[prompt], images=imgs, return_tensors="pt").to(self.dev)
        return self.model(**inp).logits[0, -1].float()

    def choose(self, frames, a, b):
        q = ("These are frames from one video clip, in temporal order. Which description matches the clip better?\n"
             f"A: {a}\nB: {b}\nAnswer with a single letter, A or B.")
        lg = self._logits(frames, q)
        return torch.softmax(torch.stack([lg[self.ids["A"]], lg[self.ids["B"]]]), 0).tolist()

    def yes(self, frames, q):
        """Probability that the answer to question q is Yes (comparing only the logits of the Yes / No tokens)."""
        lg = self._logits(frames, q)
        return float(torch.softmax(torch.stack([lg[self.ids["Yes"]], lg[self.ids["No"]]]), 0)[0])

    def match(self, frames, desc):
        return self.yes(frames, "These are frames from one video clip, in temporal order. Does the clip show the following?\n"
                                f"{desc}\nAnswer Yes or No.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--switch_file", required=True)
    ap.add_argument("--switch_every", type=int, default=27)
    ap.add_argument("--clip_s", type=float, default=5.0)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    scripts = {d["id"]: d["segments"] for d in map(json.loads, open(args.switch_file, encoding="utf-8"))}
    vids = sorted(v for v in glob.glob(os.path.join(args.videos, "*.mp4")) if ".part" not in v)
    si, sn = map(int, args.shard.split("/"))
    vids = vids[si::sn]
    out = os.path.join(args.videos, "vlm_follow.jsonl" if sn == 1 else f"vlm_follow.{si}.jsonl")
    # videos already evaluated: look at the outputs of all shards (a different shard count does not re-evaluate)
    done = {json.loads(l)["video"] for fn in glob.glob(os.path.join(args.videos, "vlm_follow*.jsonl"))
            for l in open(fn) if l.strip()}
    judge = Judge(torch.device("cuda"))
    seg_frames = args.switch_every * 12
    with open(out, "a") as f:
        for v in vids:
            name = os.path.basename(v)
            if name in done:
                continue
            idx = int(name.split("_")[0])
            segs = scripts[idx]
            vid = read_frames(v)
            seg = int(args.clip_s * FPS)
            rng = random.Random(idx)
            rows = []
            for c in range(len(vid) // seg):
                clip = vid[c * seg:(c + 1) * seg]
                frames = clip[np.linspace(0, len(clip) - 1, 4).round().astype(int)]
                k = min(len(segs) - 1, (c * seg + seg // 2) // seg_frames)
                row = dict(clip=c, seg=k, p_match=judge.match(frames, segs[k]))
                if k > 0:
                    if rng.random() < 0.5:
                        pa, pb = judge.choose(frames, segs[k - 1], segs[k])
                        row["p_follow"] = pb
                    else:
                        pa, pb = judge.choose(frames, segs[k], segs[k - 1])
                        row["p_follow"] = pa
                rows.append(row)
            pf = [r["p_follow"] for r in rows if "p_follow" in r]
            rec = dict(video=name, idx=idx, p_follow=float(np.mean(pf)), p_match=float(np.mean([r["p_match"] for r in rows])),
                       rows=rows)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(name, round(rec["p_follow"], 3), round(rec["p_match"], 3), flush=True)


if __name__ == "__main__":
    main()
