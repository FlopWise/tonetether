"""Trade-off curves of ToneTether against the partial post-hoc shift: scripted tone change kept at equal colour drift, and colour drift left at equal kept change.
The shift's curve comes from a gamma sweep, interpolated linearly in the means (extrapolated along the last segment outside its range). dE comes from the 128 evaluation prompts at 240 s, kept change from the 96 scripts;
the two data sets are independent and every bootstrap draw resamples both, so the CI includes the uncertainty of matching the curves.
Usage: python -m analysis.tone_tradeoff --runs runs --tone runs/analysis/tone_ret96 --out runs/analysis/tone_tradeoff.json
      other backbone: --site eval/cf --tone runs/analysis/tone_ret96_cf --tethers tc_kalcal_col_t1
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from analysis.tone_summary import load as load_tone
from eval.aggregate import load

CURVE = ((0.0, "tethercache_240s", "tc06"), (0.15, "posthoc_ema_g015_240s", "tc06_posthoc_ema_g015"),
         (0.3, "posthoc_ema_240s", "tc06_posthoc_ema"), (0.45, "posthoc_ema_g045_240s", "tc06_posthoc_ema_g045"),
         (0.6, "posthoc_ema_g06_240s", "tc06_posthoc_ema_g06"))
TETHERS = (("tc_kalcal_col_t05_240s", "tc_kalcal_col_t05"), ("tc_kalcal_col_t1_240s", "tc_kalcal_col_t1"),
           ("tc_kalcal_col_t1_ema_240s", "tc_kalcal_col_t1_ema"))


def interp(xs, ys, x):
    """xs monotonic (increasing or decreasing): linear interpolation at x, extrapolated along the last segment outside the range."""
    s = 1 if xs[-1] > xs[0] else -1
    i = int(np.clip(np.searchsorted(s * xs, s * x) - 1, 0, len(xs) - 2))
    w = (x - xs[i]) / (xs[i + 1] - xs[i])
    return (1 - w) * ys[i] + w * ys[i + 1]


def compare(de_c, kept_c, de_t, kept_t):
    """Partial-shift curve (de_c, kept_c; kept already divided by TetherCache's) against one ToneTether point: ratio at equal dE and dE difference at equal kept change."""
    kept_at_de = interp(de_c, kept_c, de_t)
    de_at_kept = interp(kept_c, de_c, kept_t)
    return kept_t / kept_at_de, de_t - de_at_kept, kept_at_de, de_at_kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tone", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--site", default="eval/sf")
    ap.add_argument("--tethers", nargs="+", default=[t[1] for t in TETHERS])
    a = ap.parse_args()
    tethers = [t for t in TETHERS if t[1] in a.tethers]
    names = [c[1] for c in CURVE] + [t[0] for t in tethers]
    de = {m: load(os.path.join(a.runs, a.site, m)) for m in names}
    vids = sorted(set.intersection(*[set(v) for v in de.values()]))
    D = np.array([[de[m][v]["color_drift"] for v in vids] for m in names])       # methods x prompts
    tone_names = [c[2] for c in CURVE] + [t[1] for t in tethers]
    tone = {m: load_tone(os.path.join(a.tone, f"{m}.jsonl")) for m in tone_names}
    keys = sorted(set.intersection(*[set(v) for v in tone.values()]))
    scripts = sorted({k[0] for k in keys})
    si = {v: i for i, v in enumerate(scripts)}
    grp = np.array([si[k[0]] for k in keys])
    R = np.array([np.bincount(grp, np.array([tone[m][k] for k in keys]), len(scripts)) for m in tone_names])   # methods x scripts
    nc = len(CURVE)
    rng = np.random.default_rng(0)
    bd = rng.integers(0, len(vids), size=(a.boot, len(vids)))
    br = rng.integers(0, len(scripts), size=(a.boot, len(scripts)))
    Dm, Rm = D[:, bd].mean(2), R[:, br].sum(2)                                     # methods x resamples
    de0, r0 = D.mean(1), R.sum(1)
    res = dict(n_prompts=len(vids), n_scripts=len(scripts), n_expect=len(keys), boot=a.boot,
               curve=[dict(gamma=CURVE[i][0], de=float(de0[i]), kept=float(r0[i] / r0[0])) for i in range(nc)], tethers={})
    for j, (m, t) in enumerate(tethers, nc):
        ratio, dde, kde, dek = compare(de0[:nc], r0[:nc] / r0[0], de0[j], r0[j] / r0[0])
        b = np.array([compare(Dm[:nc, s], Rm[:nc, s] / Rm[0, s], Dm[j, s], Rm[j, s] / Rm[0, s])[:2] for s in range(a.boot)])
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        res["tethers"][t] = dict(de=float(de0[j]), kept=float(r0[j] / r0[0]), kept_shift_same_de=float(kde), ratio=float(ratio), ratio_ci=[float(lo[0]), float(hi[0])],
                                 de_shift_same_kept=float(dek), de_diff=float(dde), de_diff_ci=[float(lo[1]), float(hi[1])])
    print(json.dumps(res, ensure_ascii=False, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
