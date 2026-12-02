"""Long-video evaluation: VBench quality dimensions computed the same way (per 5 s clip, then averaged, as in VBench-Long) + drift axis + progression axis.

Per clip (default 5 s = 80 frames):
  imaging      MUSIQ-SPAQ (pyiqa), long side resized to 512, /100            <- VBench imaging_quality
  aesthetic    LAION linear head on CLIP ViT-L/14, /10                       <- VBench aesthetic_quality
  subject      DINO ViT-B/16 CLS, (cos(f_t,f_0)+cos(f_t,f_{t-1}))/2           <- VBench subject_consistency
  background   CLIP ViT-B/32, same formula                                    <- VBench background_consistency
  dynamic      RAFT (chairs+things), frame pairs at 8 fps; dynamic if the number of pairs whose top-5% mean flow exceeds the threshold is >= count_num <- VBench dynamic_degree
  flow         top-5% mean flow of the same RAFT (continuous, progression axis)
  clip_t       CLIP ViT-L/14 text-frame cosine (semantic persistence over time)
  sat / lum    mean HSV saturation and value (colour drift)
Per video:
  quality_drift   = 100 (imaging[first clip] - imaging[last clip])              (TetherCache's Delta Quality Drift)
  musiq_drift     = MUSIQ(first 20%) - MUSIQ(whole video)                         (Clean Forcing's Delta-drift, raw MUSIQ)
  anchoring       = cos(mean DINO [first 1/5], mean DINO [last 1/5])          (Clean Forcing; higher = more anchored)
  motion_persist  = flow[last 1/5] / flow[first 1/5]
Frame sampling: 8 fps for consistency metrics, 4 fps for quality metrics (VBench uses all frames; long videos are subsampled the same way for every method).

Usage: python -m eval.metrics --videos $RUNS/eval/sf/sink_60s --prompts prompts/MovieGenVideoBench.txt --out <dir>/metrics.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import av
import numpy as np
import torch
import torch.nn.functional as F

FPS = 16
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def read_frames(path):
    with av.open(path) as c:
        fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return np.stack(fr)                                # [T, H, W, 3] uint8


class Models:
    def __init__(self, device, aesthetic_head):
        from transformers import CLIPModel, CLIPTokenizer, ViTModel
        import pyiqa
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.dev = device
        self.dino = ViTModel.from_pretrained("facebook/dino-vitb16", add_pooling_layer=False).to(device).eval().half()
        self.clip_b = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval().half()
        self.clip_l = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval().half()
        self.tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        self.musiq = pyiqa.create_metric("musiq-spaq", device=device, as_loss=False)
        self.raft = raft_large(weights=Raft_Large_Weights.C_T_V2).to(device).eval()
        head = torch.nn.Linear(768, 1)
        head.load_state_dict(torch.load(aesthetic_head, map_location="cpu"))
        self.aes = head.to(device).eval()

    # ---- features ----
    @torch.no_grad()
    def dino_feat(self, x):                            # x: [N,3,H,W] float 0-1
        x = F.interpolate(x, size=_short(x, 224), mode="bilinear", antialias=False, align_corners=False)
        x = _norm(x, IMNET_MEAN, IMNET_STD).half()
        out = self.dino(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        return F.normalize(out.float(), dim=-1)

    @torch.no_grad()
    def clip_feat(self, model, x):
        x = F.interpolate(x, size=_short(x, 224), mode="bicubic", antialias=True, align_corners=False)
        x = _center(x, 224)
        x = _norm(x, CLIP_MEAN, CLIP_STD).half()
        out = model.get_image_features(pixel_values=x)
        out = out.pooler_output if hasattr(out, "pooler_output") else out
        return F.normalize(out.float(), dim=-1)

    @torch.no_grad()
    def text_feat(self, text):
        t = self.tok([text], padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(self.dev)
        out = self.clip_l.get_text_features(**t)
        out = out.pooler_output if hasattr(out, "pooler_output") else out
        return F.normalize(out.float(), dim=-1)

    @torch.no_grad()
    def musiq_score(self, x):                          # [N,3,H,W] 0-1, long side resized to 512
        h, w = x.shape[-2:]
        s = 512 / max(h, w)
        if s < 1:
            x = F.interpolate(x, size=(round(h * s), round(w * s)), mode="bilinear", antialias=True, align_corners=False)
        return torch.cat([self.musiq(x[i:i + 8].float()).flatten() for i in range(0, len(x), 8)])

    @torch.no_grad()
    def flow_top5(self, a, b):                         # a,b: [N,3,H,W] 0-255
        from torchvision.models.optical_flow import Raft_Large_Weights
        tf = Raft_Large_Weights.C_T_V2.transforms()
        out = []
        for i in range(0, len(a), 4):
            x1, x2 = tf(a[i:i + 4] / 255.0, b[i:i + 4] / 255.0)
            h, w = x1.shape[-2:]
            ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
            x1 = F.pad(x1, (0, pw, 0, ph), mode="replicate")
            x2 = F.pad(x2, (0, pw, 0, ph), mode="replicate")
            fl = self.raft(x1, x2, num_flow_updates=20)[-1][..., :h, :w]
            rad = fl.norm(dim=1).flatten(1)
            k = max(1, int(rad.shape[1] * 0.05))
            out.append(rad.topk(k, dim=1).values.mean(1))
        return torch.cat(out)


def _short(x, n):
    h, w = x.shape[-2:]
    return (n, round(w * n / h)) if h <= w else (round(h * n / w), n)


def _center(x, n):
    h, w = x.shape[-2:]
    t, l = (h - n) // 2, (w - n) // 2
    return x[..., t:t + n, l:l + n]


def _norm(x, m, s):
    return (x - torch.tensor(m, device=x.device).view(1, 3, 1, 1)) / torch.tensor(s, device=x.device).view(1, 3, 1, 1)


def consistency(f):
    """VBench formula: (cos(f_t, f_{t-1}) + cos(f_t, f_0)) / 2 averaged over t >= 1 (negative values clipped to 0)."""
    pre = (f[1:] * f[:-1]).sum(-1).clamp(min=0)
    fir = (f[1:] * f[:1]).sum(-1).clamp(min=0)
    return float(((pre + fir) / 2).mean())


def hsv_stats(x):                                     # [N,3,H,W] 0-1
    mx, _ = x.max(1)
    mn, _ = x.min(1)
    sat = ((mx - mn) / mx.clamp(min=1e-6)).mean((1, 2))
    return sat, mx.mean((1, 2))


@torch.no_grad()
def eval_video(m: Models, path, prompt, clip_s=5.0, segments=None, seg_frames=None):
    vid = read_frames(path)
    T, H, W, _ = vid.shape
    dev = m.dev
    tfeat = m.text_feat(prompt)
    seg = int(clip_s * FPS)
    n_seg = max(1, T // seg)
    rows = []
    dino_all = []
    flow_all = []
    for s in range(n_seg):
        c = vid[s * seg:(s + 1) * seg]
        x8 = torch.from_numpy(c[::2]).to(dev).permute(0, 3, 1, 2).float()        # 8 fps, 0-255
        x4 = x8[::2] / 255.0                                                       # 4 fps, 0-1
        fd = m.dino_feat(x8 / 255.0)
        fb = m.clip_feat(m.clip_b, x8 / 255.0)
        fl_img = m.clip_feat(m.clip_l, x4)
        fl = m.flow_top5(x8[:-1], x8[1:])
        thres = 6.0 * (min(H, W) / 256.0)
        count_num = round(4 * (len(x8) / 16.0))
        sat, lum = hsv_stats(x4)
        rows.append(dict(
            imaging=float(m.musiq_score(x4).mean()) / 100.0,
            aesthetic=float(m.aes(fl_img.half() if m.aes.weight.dtype == torch.half else fl_img).mean()) / 10.0,
            subject=consistency(fd), background=consistency(fb),
            dynamic=float((fl > thres).sum() >= count_num), flow=float(fl.mean()),
            clip_t=float((fl_img @ tfeat.T).mean()), sat=float(sat.mean()), lum=float(lum.mean()),
        ))
        dino_all.append(fd)
        flow_all.append(fl)
    dino_all = torch.cat(dino_all)
    flow_all = torch.cat(flow_all)
    n5 = max(1, len(dino_all) // 5)
    a = F.normalize(dino_all[:n5].mean(0), dim=-1)
    b = F.normalize(dino_all[-n5:].mean(0), dim=-1)
    f5 = max(1, len(flow_all) // 5)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    mus = np.array([r["imaging"] for r in rows]) * 100
    k20 = max(1, math.ceil(0.2 * n_seg))
    if segments:
        # each 5 s clip takes the prompt of the segment containing its centre frame; following = similarity to this segment's prompt - similarity to the previous one
        tf = [m.text_feat(t) for t in segments]
        follow, own_all = [], []
        for si in range(n_seg):
            c = vid[si * seg:(si + 1) * seg]
            x4 = torch.from_numpy(c[::4]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            fi = m.clip_feat(m.clip_l, x4)
            center = si * seg + seg // 2
            k = min(len(segments) - 1, center // seg_frames)
            own = float((fi @ tf[k].T).mean())
            rows[si]["seg"] = k
            rows[si]["clip_own"] = own
            if k > 0:
                prev = float((fi @ tf[k - 1].T).mean())
                rows[si]["clip_prev"] = prev
                follow.append(own - prev)
            own_all.append(own)
        agg["follow"] = float(np.mean(follow)) if follow else float("nan")
        agg["clip_own"] = float(np.mean(own_all))
    agg.update(
        quality_drift=100.0 * (rows[0]["imaging"] - rows[-1]["imaging"]),
        musiq_drift=float(mus[:k20].mean() - mus.mean()),
        anchoring=float((a * b).sum()),
        motion_persist=float(flow_all[-f5:].mean() / flow_all[:f5].mean().clamp(min=1e-6)),
        n_frames=int(T), n_seg=n_seg,
    )
    return agg, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--prompts", default="prompts/MovieGenVideoBench.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--aesthetic_head", default=os.path.join(os.environ.get("LTAVG_MODELS", "models"), "eval/sa_0_4_vit_l_14_linear.pth"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--clip_s", type=float, default=5.0)
    ap.add_argument("--switch_file", default=None)
    ap.add_argument("--switch_every", type=int, default=27, help="chunks per segment; 1 chunk = 12 frames")
    args = ap.parse_args()
    with open(args.prompts, encoding="utf-8") as f:
        prompts = [l.rstrip("\n") for l in f]
    scripts = None
    if args.switch_file:
        with open(args.switch_file, encoding="utf-8") as f:
            scripts = {d["id"]: d["segments"] for d in map(json.loads, f)}
    vids = sorted(v for v in glob.glob(os.path.join(args.videos, "*.mp4")) if ".part" not in v)
    si, sn = map(int, args.shard.split("/"))
    vids = vids[si::sn]
    out = args.out if sn == 1 else args.out.replace(".jsonl", f".{si}.jsonl")
    # videos already evaluated: look at the outputs of all shards in the directory (a different shard count does not re-evaluate)
    stem = os.path.basename(args.out).replace(".jsonl", "")
    done = {json.loads(l)["video"] for fn in glob.glob(os.path.join(os.path.dirname(args.out), f"{stem}*.jsonl"))
            for l in open(fn) if l.strip()}
    m = Models(torch.device("cuda"), args.aesthetic_head)
    with open(out, "a") as f:
        for v in vids:
            name = os.path.basename(v)
            if name in done:
                continue
            idx = int(name.split("_")[0])
            if scripts is not None:
                agg, rows = eval_video(m, v, scripts[idx][0], args.clip_s, segments=scripts[idx],
                                       seg_frames=args.switch_every * 12)
            else:
                agg, rows = eval_video(m, v, prompts[idx], args.clip_s)
            f.write(json.dumps(dict(video=name, idx=idx, **agg, segments=rows)) + "\n")
            f.flush()
            print(name, json.dumps({k: round(agg[k], 4) for k in ("imaging", "aesthetic", "subject", "dynamic", "quality_drift", "anchoring")}), flush=True)


if __name__ == "__main__":
    main()
