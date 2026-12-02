"""Does colour drift lead to later structural drift (can a correction in the cache reduce structural drift)?
Per video: early colour drift (mean L*a*b* distance between segment 0 and the 55-60 s and 115-120 s segments, from analysis.tone_curves) against the structural decline after two minutes
(difference between the 20% of segments after 120 s and the last 20%: imaging, subject consistency, x100); reports Pearson r with a bootstrap 95% interval over videos.
Only changes after two minutes are used, so they do not overlap in time with the early colour drift. If early colour drift does not predict later structural decline, removing it (in the cache or in pixels) cannot reduce that decline either.
Usage: python -m analysis.structural_drift --runs $RUNS --sets eval/sf eval/cf --methods tethercache_240s sink_240s \
        --curves $RUNS/analysis/tone_curves --out $RUNS/analysis/structural_drift.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from eval.aggregate import load


def boot_r(x, y, rng, n=10000):
    idx = rng.integers(0, len(x), (n, len(x)))
    r = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])
    return float(np.corrcoef(x, y)[0, 1]), [float(v) for v in np.percentile(r, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--curves", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for s in a.sets:
        for m in a.methods:
            z = np.load(os.path.join(a.curves, f"{s.replace('/', '__')}__{m}.npz"))
            rows = load(os.path.join(a.runs, s, m))
            vids = [str(v) for v in z["videos"] if str(v) in rows]
            c = z["curves"][[list(map(str, z["videos"])).index(v) for v in vids]][..., :3]
            early = {"dE_60s": np.linalg.norm(c[:, 11] - c[:, 0], axis=1), "dE_120s": np.linalg.norm(c[:, 23] - c[:, 0], axis=1)}
            late = {"img_decline": [], "subject_decline": []}
            for v in vids:
                seg = rows[v]["segments"]
                n = len(seg)
                k = max(1, round(0.2 * n))
                for key, name in (("imaging", "img_decline"), ("subject", "subject_decline")):
                    x = np.array([g[key] for g in seg]) * 100
                    late[name].append(x[n // 2:n // 2 + k].mean() - x[-k:].mean())
            out = {"n": len(vids)}
            for en, e in early.items():
                for ln, l in late.items():
                    r, ci = boot_r(e, np.array(l), rng)
                    out[f"{en}_vs_{ln}"] = dict(r=r, ci=ci)
                    print(f"{s} {m} {en} vs {ln}: r={r:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] n={len(vids)}", flush=True)
            res[f"{s}/{m}"] = out
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
