"""Multiple comparisons: treat the main claim as one family of tests and apply Holm-Bonferroni to the paired Wilcoxon signed-rank p-values.
Family = the --keys of 'ToneTether vs TetherCache' on {SF, CF} x {60 s, 240 s} (per-key p-values are in the *_vs_tc.json files of eval.aggregate).
All other significance marks in the tables use the uncorrected paired bootstrap 95% CI.
Usage: python -m analysis.holm --data <dir with *_vs_tc.json> [--keys color_drift de2000 dynamic img_drop] [--out <dir>/holm]
"""
from __future__ import annotations

import argparse
import json
import os

FAMILY = [("SF 60 s", "main_sf_60s_vs_tc.json", "tc_kalcal_col_t1_60s"),
          ("SF 240 s", "main_sf_240s_vs_tc.json", "tc_kalcal_col_t1_240s"),
          ("CF 60 s", "main_cf_60s_vs_tc.json", "tc_kalcal_col_t1_60s"),
          ("CF 240 s", "main_cf_240s_vs_tc.json", "tc_kalcal_col_t1_240s")]


def holm(ps):
    """Holm step-down adjusted p-values (in input order)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="paper/tables/data")
    ap.add_argument("--keys", nargs="+", default=["color_drift", "de2000", "dynamic", "img_drop"])
    ap.add_argument("--out", default="paper/tables/data/holm")
    ap.add_argument("--tex", default=None, help="also write a LaTeX table")
    a = ap.parse_args()
    rows = []
    for name, f, m in FAMILY:
        s = json.load(open(os.path.join(a.data, f)))["summary"].get(m, {})
        for k in a.keys:
            if "p" in s.get(k, {}):
                rows.append(dict(setting=name, key=k, diff=s[k]["diff"], ci=s[k]["ci"], p=s[k]["p"], n=s[k]["n"]))
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = q
    lines = [f"Holm family size m = {len(rows)}", "", "| setting | metric | diff [95% CI] | p | p_Holm |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {r['setting']} | {r['key']} | {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']:.2g} | {r['p_holm']:.2g} |"
              for r in rows]
    print("\n".join(lines))
    with open(a.out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    json.dump(rows, open(a.out + ".json", "w"), indent=1)
    if a.tex:
        name = {"color_drift": "$\\Delta E$", "de2000": "$\\Delta E_{00}$", "dynamic": "Dynamic degree", "img_drop": "Image-quality drop"}
        sci = lambda p: f"{p:.2f}" if p >= 0.01 else f"${p:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}$"
        L = ["\\begin{table}[t]", "\\centering", "\\small",
             f"\\caption{{Multiple comparisons for the main claim: ToneTether minus TetherCache (128 prompts per setting, H100), "
             f"paired bootstrap 95\\% interval, Wilcoxon signed-rank $p$, and Holm-corrected $p$ over all {len(rows)} tests.}}",
             "\\label{tab:holm}", "\\setlength{\\tabcolsep}{3pt}", "\\begin{adjustbox}{max width=\\columnwidth}", "\\begin{tabular}{llccc}", "\\toprule",
             "Setting & Metric & Difference [95\\% CI] & $p$ & $p_{\\text{Holm}}$ \\\\", "\\midrule"]
        for i, r in enumerate(rows):
            if i and r["setting"] != rows[i - 1]["setting"]:
                L.append("\\midrule")
            st = r["setting"].replace(" s", "\\,s")
            L.append(f"{st} & {name.get(r['key'], r['key'])} & ${r['diff']:+.2f}$ [${r['ci'][0]:+.2f}$, ${r['ci'][1]:+.2f}$] "
                     f"& {sci(r['p'])} & {sci(r['p_holm'])} \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}"]
        open(a.tex, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
