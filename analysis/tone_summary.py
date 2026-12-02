"""Summarize the output of analysis.tone_retention: per method, the mean change along the scripted direction sign*Delta, the share with the right sign,
and the share kept relative to a reference method (default TetherCache) with a bootstrap 95% CI paired over (video, expectation).
Usage: python -m analysis.tone_summary --dir runs/analysis/tone_ret --methods sink tc06 tc_kalcal_col_t1 ... --ref tc06
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        for seg, stat, sign, d in r["items"]:
            out[(r["video"], seg, stat)] = sign * d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ref", default="tc06")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data = {m: load(os.path.join(a.dir, f"{m}.jsonl")) for m in a.methods if os.path.exists(os.path.join(a.dir, f"{m}.jsonl"))}
    keys = sorted(set.intersection(*[set(v) for v in data.values()]))
    rng = np.random.default_rng(0)
    ref = np.array([data[a.ref][k] for k in keys])
    vids = sorted({k[0] for k in keys})
    vi = {v: i for i, v in enumerate(vids)}
    grp = np.array([vi[k[0]] for k in keys])
    boot = rng.integers(0, len(vids), size=(5000, len(vids)))            # resample videos (all expectations of a video together)
    res = {}
    lines = [f"common expectations n = {len(keys)} ({len(vids)} videos)", "",
             "| method | change along expected direction | right sign | kept relative to " + a.ref + " [95% CI] | L | a | b | C |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, d in data.items():
        x = np.array([d[k] for k in keys])
        per = {s: float(np.mean([d[k] for k in keys if k[2] == s])) for s in ("L", "a", "b", "C") if any(k[2] == s for k in keys)}
        vx, vr = np.bincount(grp, x, len(vids)), np.bincount(grp, ref, len(vids))     # sum over the expectations of each video
        ratio = vx[boot].sum(1) / vr[boot].sum(1)
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        res[m] = dict(mean=float(x.mean()), frac_correct=float((x > 0).mean()), retention=float(x.sum() / ref.sum()),
                      ci=[float(lo), float(hi)], per_stat=per)
        lines.append(f"| {m} | {x.mean():.2f} | {100 * (x > 0).mean():.0f}% | {res[m]['retention']:.2f} [{lo:.2f}, {hi:.2f}] | "
                     + " | ".join(f"{per.get(s, float('nan')):.2f}" for s in ("L", "a", "b", "C")) + " |")
    print("\n".join(lines))
    if a.out:
        open(a.out + ".md", "w").write("\n".join(lines) + "\n")
        json.dump(dict(n=len(keys), n_videos=len(vids), ref=a.ref, summary=res), open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
