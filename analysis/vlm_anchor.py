"""Late VLM prompt match (p_last) against anchoring: how much of the VLM lead of FreqForcing and Deep Forcing over ours is explained by endings that resemble openings.
Correlation between method means; within-prompt slope (two-way fixed effects for method and prompt, so differences between methods do not enter the estimate); VLM gap after removing the anchoring difference with this slope.
CIs are paired bootstrap over prompts. The readings were fixed before the runs.
Usage: python -m analysis.vlm_anchor --runs runs --out runs/analysis/vlm_anchor.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from eval.aggregate import load

SITES = {"SF": "eval/sf", "CF": "eval/cf"}
METHODS = ("sink_240s", "grab_240s", "tethercache_240s", "freqforcing_240s", "deepforcing_fresh_240s",
           "fgrab_kal1_qccal_240s", "tc_kalcal_t05_240s", "tc_kalcal_col_t1_240s")
OURS = "tc_kalcal_col_t1_240s"


def slope(x, y):
    return float((x * y).sum() / (x * x).sum())


def demean2(z):
    """Remove the main effects of method and prompt from a methods x prompts matrix."""
    return z - z.mean(0, keepdims=True) - z.mean(1, keepdims=True) + z.mean()


def stats(A, P, names):
    """A: anchoring, P: p_last (%), methods x prompts."""
    a, p = A.mean(1), P.mean(1)
    o = names.index(OURS)
    fe = slope(demean2(A), demean2(P))
    within = slope(A - a[:, None], P - p[:, None])
    r = dict(r=float(np.corrcoef(a, p)[0, 1]), between=float(np.polyfit(a, p, 1)[0]), fe=fe, within=within)
    keep = [i for i, m in enumerate(names) if not m.startswith("sink")]
    r["r_no_sink"] = float(np.corrcoef(a[keep], p[keep])[0, 1])
    r["gap"] = {m: float(p[i] - p[o]) for i, m in enumerate(names) if i != o}
    r["adj"] = {m: float(p[i] - p[o] - fe * (a[i] - a[o])) for i, m in enumerate(names) if i != o}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    res = {}
    for name, site in SITES.items():
        rows = {m: load(os.path.join(a.runs, site, m)) for m in METHODS}
        rows = {m: {v: r for v, r in d.items() if "p_last" in r and "anchoring" in r} for m, d in rows.items()}
        names = [m for m in METHODS if len(rows[m]) >= 100]
        vids = sorted(set.intersection(*[set(rows[m]) for m in names]))
        A = np.array([[rows[m][v]["anchoring"] for v in vids] for m in names])
        P = np.array([[rows[m][v]["p_last"] for v in vids] for m in names]) * 100
        est = stats(A, P, names)
        idx = np.random.default_rng(0).integers(0, len(vids), size=(a.boot, len(vids)))
        bs = [stats(A[:, s], P[:, s], names) for s in idx]
        ci = lambda f: [float(x) for x in np.percentile([f(b) for b in bs], [2.5, 97.5])]
        res[name] = dict(n=len(vids), methods={m: dict(anchoring=float(A[i].mean()), p_last=float(P[i].mean())) for i, m in enumerate(names)},
                         r=est["r"], r_no_sink=est["r_no_sink"], slope_between=est["between"], slope_between_ci=ci(lambda b: b["between"]),
                         slope_fe=est["fe"], slope_fe_ci=ci(lambda b: b["fe"]), slope_within=est["within"], slope_within_ci=ci(lambda b: b["within"]),
                         vs_ours={m: dict(gap=est["gap"][m], gap_ci=ci(lambda b, k=m: b["gap"][k]),
                                          adjusted=est["adj"][m], adjusted_ci=ci(lambda b, k=m: b["adj"][k])) for m in est["gap"]})
    print(json.dumps(res, ensure_ascii=False, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
