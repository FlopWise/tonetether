"""Aggregate metrics*.jsonl over method directories: means + bootstrap 95% CI paired over prompts (difference to the baseline) + Wilcoxon signed-rank tests.

Usage: python -m eval.aggregate --root $RUNS/eval/sf --methods sink_60s tethercache_60s ... --base sink_60s --out table.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

KEYS = ["imaging", "aesthetic", "subject", "background", "dynamic", "flow", "clip_t",
        "quality_drift", "musiq_drift", "anchoring", "motion_persist", "sat", "lum"]
HIGHER_EXTRA = {"img_last": 1, "img_drop": -1, "img_slope": -1, "aes_drop": -1, "clip_drop": -1, "follow": 1,
                "p_follow": 1, "p_match": 1, "p_first": 1, "p_last": 1, "fid_drop": -1, "color_drift": -1,
                "chroma_drift": -1, "pref": 1, "pref_color": 1, "de2000": -1, "novelty": 1, "recur": -1,
                "p_art_first": -1, "p_art_last": -1, "art_rise": -1}
HIGHER = {"imaging": 1, "aesthetic": 1, "subject": 1, "background": 1, "dynamic": 1, "flow": 1, "clip_t": 1,
          "quality_drift": -1, "musiq_drift": -1, "anchoring": -1, "motion_persist": 1, "sat": 0, "lum": 0}
SCALE = {"imaging": 100, "aesthetic": 100, "subject": 100, "background": 100, "dynamic": 100, "clip_t": 100,
         "p_follow": 100, "p_match": 100, "follow": 100, "p_first": 100, "p_last": 100, "fid_drop": 100,
         "pref": 100, "pref_color": 100, "p_art_first": 100, "p_art_last": 100, "art_rise": 100}


def derive(r):
    """Drift metrics derived from the per-segment data (more robust than first-vs-last differences)."""
    seg = r.get("segments") or []
    if len(seg) < 2:
        return r
    n = len(seg)
    k = max(1, int(round(0.2 * n)))
    img = np.array([s["imaging"] for s in seg]) * 100
    aes = np.array([s["aesthetic"] for s in seg]) * 100
    clp = np.array([s["clip_t"] for s in seg]) * 100
    t = np.arange(n) * 5.0 / 60.0                        # minutes
    r["img_last"] = float(img[-k:].mean())
    r["img_drop"] = float(img[:k].mean() - img[-k:].mean())
    r["img_slope"] = float(-np.polyfit(t, img, 1)[0])     # image-quality loss per minute (lower is better)
    r["aes_drop"] = float(aes[:k].mean() - aes[-k:].mean())
    r["clip_drop"] = float(clp[:k].mean() - clp[-k:].mean())
    return r


def load(d):
    rows = {}
    for f in sorted(glob.glob(os.path.join(d, "metrics*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                rows[r["video"]] = derive(r)
    # VLM two-way choice of the switching experiments (eval/vlm_follow.py): merged into the row of the same video
    for f in sorted(glob.glob(os.path.join(d, "vlm_follow*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                rows.setdefault(r["video"], {}).update(p_follow=r["p_follow"], p_match=r["p_match"])
    # late fidelity (eval/late_fidelity.py): VLM prompt match first vs last and colour drift; structural artifacts (eval/vlm_artifacts.py)
    for f in sorted(glob.glob(os.path.join(d, "late_fidelity*.jsonl")) + glob.glob(os.path.join(d, "color*.jsonl")) + glob.glob(os.path.join(d, "novelty*.jsonl"))
                    + glob.glob(os.path.join(d, "artifacts*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                rows.setdefault(r["video"], {}).update({k: v for k, v in r.items() if k != "video"})
    return rows


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--keys", nargs="*", default=KEYS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pairwise", action="store_true", help="intersect each method only with the baseline (for partially evaluated runs)")
    args = ap.parse_args()
    from scipy.stats import wilcoxon
    data = {m: load(os.path.join(args.root, m)) for m in args.methods}
    # VLM pairwise preference (eval/vlm_pairwise.py): merge only the file against this table's baseline; the baseline against itself is 0.5
    if args.base:
        for m in args.methods:
            for tag, key in (("pairwise", "pref"), ("pairwise_color", "pref_color")):
                f = os.path.join(args.root, m, f"{tag}_vs_{args.base}.jsonl")
                for line in (open(f) if os.path.exists(f) else []):
                    r = json.loads(line)
                    data[m].setdefault(r["video"], {})[key] = r["pref"]
        for r in data[args.base].values():
            r["pref"] = r["pref_color"] = 0.5
    common = set.intersection(*[set(v) for v in data.values()])
    vids = sorted(common)
    lines = [f"common videos n = {len(vids)} (per method: " + ", ".join(f"{m} {len(data[m])}" for m in args.methods) + ")", ""]
    hdr = "| method | " + " | ".join(args.keys) + " |"
    lines += [hdr, "|" + " --- |" * (len(args.keys) + 1)]
    summary = {}
    for m in args.methods:
        cells = []
        summary[m] = {}
        if args.pairwise and args.base:
            vids = sorted(set(data[m]) & set(data[args.base]))
        for k in args.keys:
            # videos missing a key (e.g. VLM not finished) count as NaN; means and paired differences use videos present on both sides
            x = np.array([data[m][v].get(k, np.nan) for v in vids], dtype=float) * SCALE.get(k, 1)
            if np.isnan(x).all():
                cells.append("--")
                continue
            cell = f"{np.nanmean(x):.2f}"
            summary[m][k] = dict(mean=float(np.nanmean(x)), n=int((~np.isnan(x)).sum()))
            if args.base and m != args.base:
                y = np.array([data[args.base][v].get(k, np.nan) for v in vids], dtype=float) * SCALE.get(k, 1)
                both = ~np.isnan(x) & ~np.isnan(y)
                d = (x - y)[both]
                if len(d) == 0:
                    cells.append(cell)
                    continue
                lo, hi = boot_ci(d)
                try:
                    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                except ValueError:
                    p = 1.0
                star = "*" if (lo > 0 or hi < 0) else ""
                cell += f" ({d.mean():+.2f} [{lo:+.2f},{hi:+.2f}]{star})"
                summary[m][k].update(diff=float(d.mean()), ci=[float(lo), float(hi)], p=float(p))
            cells.append(cell)
        lines.append(f"| {m}{f' (n={len(vids)})' if args.pairwise else ''} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    print(txt)
    if args.out:
        with open(args.out, "w") as f:
            f.write(txt + "\n")
        with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
            json.dump(dict(n=len(vids), base=args.base, summary=summary), f, indent=1)


if __name__ == "__main__":
    main()
