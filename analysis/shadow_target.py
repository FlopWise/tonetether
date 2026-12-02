"""Shadow target per prompt. The shadow clips share the noise of the tone scripts, one per prompt segment (fresh cache, entirely inside the training window); their tone difference is the change the prompt calls for, without drift.
Gate: share of expectations for which the shadow difference has the expected sign (threshold fixed before the runs).
Tone tracking error: target of segment k = opening tone + [shadow(k) - shadow(1)]; error = L*a*b* distance of the last 5 s of the segment to its target, averaged over segments 2 and 3. Both drift and lost intended change increase it.
The opening tone uses frames 12-80 of the TetherCache video (identical across methods inside the training window). Segment tones come from analysis.tone_retention. CIs bootstrap over scripts.
Usage: python -m analysis.shadow_target --shadow runs/tone_shadow/sf --open runs/tone/sf/tc06 --ret runs/analysis/tone_ret96 \
        --script prompts/tone_switch96.jsonl --methods sink tc06 ... --base tc06 --ours tc_kalcal_col_t1 --out runs/analysis/shadow_sf.json
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import av
import numpy as np

from eval.late_fidelity import srgb_to_lab

IDX = {"L": 0, "a": 1, "b": 2, "C": 3}
REF = (12, 80)


def tone(path):
    fr = []
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if REF[0] <= i < REF[1]:
                fr.append(f.to_ndarray(format="rgb24")[::4, ::4])
    lab = srgb_to_lab(np.stack(fr)).reshape(-1, 3)
    return [*lab.mean(0).tolist(), float(np.hypot(lab[:, 1], lab[:, 2]).mean())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shadow", required=True)
    ap.add_argument("--open", required=True)
    ap.add_argument("--ret", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--base", default="tc06")
    ap.add_argument("--ours", default="tc_kalcal_col_t1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scripts = [json.loads(l) for l in open(a.script, encoding="utf-8")]
    ids = [s["id"] for s in scripts]
    nseg = len(scripts[0]["segments"])
    with Pool(a.workers) as pool:
        sh = np.array(pool.map(tone, [os.path.join(a.shadow, f"{nseg * i + k:04d}_s0.mp4") for i in ids for k in range(nseg)])).reshape(len(ids), nseg, 4)
        op = np.array(pool.map(tone, [os.path.join(a.open, f"{i:04d}_s0.mp4") for i in ids]))
    # gate: share with the right sign, and magnitude along the expected direction
    hits, mags, per = [], [], {k: [] for k in IDX}
    for n, s in enumerate(scripts):
        for k, exp in enumerate(s["expect"]):
            for stat, sign in exp.items():
                d = sign * (sh[n, k, IDX[stat]] - sh[n, k - 1, IDX[stat]])
                hits.append(d > 0)
                mags.append(d)
                per[stat].append(d > 0)
    res = dict(n_scripts=len(ids), n_expect=len(hits), dir_correct=float(np.mean(hits)), along=float(np.mean(mags)),
               dir_by_stat={k: float(np.mean(v)) for k, v in per.items() if v})
    delta = (sh - sh[:, :1])[:, 1:, :3]                               # [N, segments-1, 3]
    target = op[:, None, :3] + delta
    res["target_change_norm"] = float(np.linalg.norm(delta, axis=-1).mean())
    err, seen = {}, {}
    for m in a.methods:
        p = os.path.join(a.ret, f"{m}.jsonl")
        if not os.path.exists(p):
            continue
        rows = {json.loads(l)["video"]: json.loads(l) for l in open(p)}
        e = []
        for n, i in enumerate(ids):
            r = rows.get(f"{i:04d}_s0.mp4")
            e.append(np.nan if r is None else np.linalg.norm(np.array(r["segs"])[1:, :3] - target[n], axis=-1).mean())
        err[m] = np.array(e)
        seen[m] = int(np.isfinite(err[m]).sum())
    idx = np.random.default_rng(0).integers(0, len(ids), size=(a.boot, len(ids)))
    ci = lambda x: [float(v) for v in np.percentile(x[idx].mean(1), [2.5, 97.5])]
    res["tracking"] = {m: dict(n=seen[m], err=float(np.nanmean(e)), ci=ci(e) if seen[m] == len(ids) else None) for m, e in err.items()}
    for name, ref in (("vs_base", a.base), ("vs_ours", a.ours)):
        if ref in err:
            res[name] = {m: dict(diff=float(np.mean(e - err[ref])), ci=ci(e - err[ref])) for m, e in err.items() if m != ref and seen[m] == len(ids) and seen[ref] == len(ids)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
