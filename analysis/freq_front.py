"""FreqForcing strength curve: interpolate the lambda sweep to the anchoring of TetherCache and ToneTether (alternatively dynamic degree) and compare colour drift, image-quality drop, motion and VLM at equal similarity.
All methods run on the same prompts and CIs are paired bootstrap over prompts; the curve is sorted by the resampled means and interpolated linearly, clamped to its end points (in_range=false) outside its range.
The comparison (equal anchoring, nearest point otherwise) was fixed before the runs.
Usage: python -m analysis.freq_front --runs runs --site dev/sf --out runs/analysis/freq_front_sf.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from eval.aggregate import SCALE, load

CURVE = ((0.0, "ff_l000_240s"), (0.15, "ff_l015_240s"), (0.3, "ff_l030_240s"), (0.45, "ff_l045_240s"), (0.6, "ff_l060_240s"))
TARGETS = ("tc06_240s", "tc_kalcal_col_t1_240s")
KEYS = ("anchoring", "dynamic", "flow", "color_drift", "de2000", "img_drop", "aes_drop", "imaging", "p_last")
MATCH = ("anchoring", "dynamic")


def at(curve, match, value):
    """curve: keys x curve points, match: index of the matching key. Returns every key interpolated at value (clamped to the end points)."""
    o = np.argsort(curve[match])
    return np.array([np.interp(value, curve[match][o], c[o]) for c in curve])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    names = [c[1] for c in CURVE] + list(TARGETS)
    rows = {m: load(os.path.join(a.runs, a.site, m)) for m in names}
    keys = [k for k in KEYS if all(k in r for d in rows.values() for r in d.values())]
    vids = sorted(set.intersection(*[set(d) for d in rows.values()]))
    X = np.array([[[rows[m][v][k] * SCALE.get(k, 1) for v in vids] for m in names] for k in keys])   # keys x methods x prompts
    nc = len(CURVE)
    mean = X.mean(2)
    res = dict(site=a.site, n=len(vids), keys=keys,
               curve=[dict(lam=CURVE[i][0], **{k: float(mean[j, i]) for j, k in enumerate(keys)}) for i in range(nc)], targets={})
    idx = np.random.default_rng(0).integers(0, len(vids), size=(a.boot, len(vids)))
    Bm = X[:, :, idx].mean(3)                                                       # keys x methods x resamples
    for t, target in enumerate(TARGETS, nc):
        res["targets"][target] = {k: float(mean[j, t]) for j, k in enumerate(keys)}
        for mk in MATCH:
            if mk not in keys:
                continue
            m = keys.index(mk)
            val = at(mean[:, :nc], m, mean[m, t])
            diff = np.array([Bm[:, t, s] - at(Bm[:, :nc, s], m, Bm[m, t, s]) for s in range(a.boot)])
            lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
            lams = np.array([c[0] for c in CURVE])
            res["targets"][target][f"match_{mk}"] = dict(
                in_range=bool(mean[m, :nc].min() <= mean[m, t] <= mean[m, :nc].max()),
                lam_nearest=float(lams[np.argmin(np.abs(mean[m, :nc] - mean[m, t]))]),
                ff={k: float(val[j]) for j, k in enumerate(keys)},
                target_minus_ff={k: dict(diff=float(mean[j, t] - val[j]), ci=[float(lo[j]), float(hi[j])]) for j, k in enumerate(keys) if j != m})
    print(json.dumps(res, ensure_ascii=False, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
