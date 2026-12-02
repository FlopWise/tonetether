"""Summarize VLM pairwise preferences: mean, bootstrap 95% CI, win rate (share with pref > 0.5) and sign-test p-value.
Usage: python -m eval.pairwise_summary <dir/pairwise_vs_X.jsonl> [...] [--json out.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def summarize(path, n_boot=10000, seed=0):
    p = np.array([json.loads(l)["pref"] for l in open(path)])
    rng = np.random.default_rng(seed)
    bs = p[rng.integers(0, len(p), (n_boot, len(p)))].mean(1)
    wins, losses = int((p > 0.5).sum()), int((p < 0.5).sum())
    from scipy.stats import binomtest
    pv = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    return dict(n=len(p), pref=float(p.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                win=wins, loss=losses, sign_p=float(pv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    res = {}
    for f in args.files:
        r = summarize(f)
        res[f] = r
        print(f"{f}: pref {r['pref']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] win {r['win']}/{r['win'] + r['loss']} sign p={r['sign_p']:.3g} (n={r['n']})")
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
