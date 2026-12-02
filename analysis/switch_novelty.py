"""Does change that a prompt asks for count as novelty?
Segments 2 and 3 of the switching scripts (60 s, three segments): mean per-second novelty of each segment (1 - max DINO cosine to all frames at least 10 s earlier, features from eval.novelty's
<stem>.dino1s.npy) against the segment's mean VLM following probability (p_follow of eval.vlm_follow; 5 s clip c covers seconds 5c..5c+5).
Pearson r pooled after removing each method's mean, with a bootstrap 95% interval over scripts; also r per method.
Usage: python -m analysis.switch_novelty --root $RUNS/switch/sf --methods tc06 tc_kalcal_col_t1 freqforcing sink --out $RUNS/analysis/switch_novelty_sf.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from eval.novelty import GAP

CLIP_S = 5


def units(d):
    rows = {r["video"]: r for fn in glob.glob(os.path.join(d, "vlm_follow*.jsonl")) for r in map(json.loads, open(fn)) if r}
    out = {}
    for v, r in rows.items():
        p = os.path.join(d, v[:-4] + ".dino1s.npy")
        if not os.path.exists(p):
            continue
        f = np.load(p).astype(np.float32)
        S = f @ f.T
        nov = {t: 1 - S[t, :t - GAP + 1].max() for t in range(GAP, len(f))}
        for k in (1, 2):
            cl = [c for c in r["rows"] if c["seg"] == k and "p_follow" in c]
            ts = [t for c in cl for t in range(CLIP_S * c["clip"], CLIP_S * (c["clip"] + 1)) if t in nov]
            if cl and ts:
                out[(r["idx"], k)] = (100 * float(np.mean([nov[t] for t in ts])), 100 * float(np.mean([c["p_follow"] for c in cl])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    U = {m: units(os.path.join(a.root, m)) for m in a.methods}
    keys = sorted(set.intersection(*(set(u) for u in U.values())))
    scripts = sorted({s for s, _ in keys})
    X = {m: np.array([U[m][k] for k in keys]) for m in a.methods}       # [units, (novelty, follow)]
    sid = np.array([scripts.index(s) for s, _ in keys])

    def pooled(sel):
        z = np.concatenate([X[m][sel] - X[m][sel].mean(0) for m in a.methods])
        return float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])

    rng = np.random.default_rng(0)
    full = np.arange(len(keys))
    boot = []
    for _ in range(10000):
        pick = rng.integers(0, len(scripts), len(scripts))
        boot.append(pooled(np.concatenate([full[sid == s] for s in pick])))
    res = dict(n_scripts=len(scripts), n_units=len(keys), r=pooled(full), ci=[float(v) for v in np.nanpercentile(boot, [2.5, 97.5])],
               per_method={m: dict(r=float(np.corrcoef(X[m][:, 0], X[m][:, 1])[0, 1]), novelty=float(X[m][:, 0].mean()), follow=float(X[m][:, 1].mean()))
                           for m in a.methods})
    print(json.dumps(res, indent=1), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
