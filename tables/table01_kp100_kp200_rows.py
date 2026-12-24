"""Table 1 (Section 7), rows "Knapsack n = 100, PMOCO" and "Knapsack n = 200, PMOCO", with footnotes c and d.

Columns: worst r1 / r2 (%) of the exact weighted-sum sweep; the best fix and its view; its worst r1 / r2; the number of
seeds on which it beats the sweep in both directions.
  n = 100: budgets over the front's range, sel view, 10k steps, PMOCO's 101 uniform conditions (Table 13).
           Footnote c: "The control wins 0/3 with PMOCO's 101 conditions and 3/3 with 201."
  n = 200: budgets over the front's range, sel view, 30k steps, scored with 101 conditions packed near the ends
           (Table 14). Footnote d: "at most 1/3 with uniform ones. With uniform conditions the same model's archive
           wins 3/3 (6.3 / 5.5), and so does the control with 201 conditions (8.9 / 9.1)."
"Best fix" is checked as the loss of ours with the most sel wins in the cited table.

Reads the per-seed `summary` blocks (means over the 40 instances) of
    results/knapsack_100_200/round08/ev8_pm{100,200}_orig.json         exact sweep (`oracle_ws`)
    results/knapsack_100_200/round08/ev8_pm100_ft_t10000.json          n = 100: the fixes and the control, 101 conditions
    results/knapsack_100_200/round09/ev9_r8_{100,200}_u201.json        the control of Table 13 scored with 201 conditions
    results/knapsack_100_200/round09/ev9_p9_200_t30000_a101.json       n = 200: 30k-step models, end-packed conditions
    results/knapsack_100_200/round09/ev9_p9_200_t30000_u101.json       n = 200: the same models, uniform conditions
A cell is the mean over seeds; Python's '{:.1f}'.

    python tables/table01_kp100_kp200_rows.py [--results DIR] [--json FILE]
"""
import os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, load

EXP = "knapsack_100_200"


def cell(s): return dict(r1=100 * s["r1_anc_max"], r2=100 * s["r2_anc_max"])
def beats(v, sw): return v["r1"] < sw["r1"] and v["r2"] < sw["r2"]


def group(summary, grp, view, sw):
    """One model group in one view: (mean r1, mean r2), 'wins/seeds'."""
    pat = re.compile(rf"{re.escape(grp)}-t\d+_s\d+_{view}$")
    vs = [cell(v) for k, v in summary.items() if pat.match(k)]
    return (float(np.mean([v["r1"] for v in vs])), float(np.mean([v["r2"] for v in vs]))), f"{sum(beats(v, sw) for v in vs)}/{len(vs)}"


def most_wins(summary, groups, sw):
    wins = {g: int(group(summary, g, "sel", sw)[1].split("/")[0]) for g in groups}
    return max(wins, key=wins.get)


c = Check("Table 1, rows Knapsack n = 100 and n = 200 (PMOCO)")

# ---------------------------------------------------------------- n = 100 (Table 13)
sw = cell(load(EXP, "round08", "ev8_pm100_orig.json")["summary"]["oracle_ws"]); ft = load(EXP, "round08", "ev8_pm100_ft_t10000.json")["summary"]
c.add("n=100: exact sweep", "13.9 / 12.2", (sw["r1"], sw["r2"]))
c.add("n=100: best fix (most sel wins among tchI and bud)", "bud, sel", {"budR-ft": "bud, sel", "tchI-ft": "tchI, sel"}[most_wins(ft, ("tchI-ft", "budR-ft"), sw)])
r, w = group(ft, "budR-ft", "sel", sw)
c.add("n=100: bud, sel", "12.3 / 9.5", r); c.add("n=100: bud, sel, wins", "5/5", w)
c.add("n=100, footnote c: control, sel, PMOCO's 101 conditions, wins", "0/3", group(ft, "tch-ft", "sel", sw)[1])
c.add("n=100, footnote c: control, sel, 201 conditions, wins", "3/3", group(load(EXP, "round09", "ev9_r8_100_u201.json")["summary"], "tch-ft", "sel", sw)[1])

# ---------------------------------------------------------------- n = 200 (Table 14)
sw = cell(load(EXP, "round08", "ev8_pm200_orig.json")["summary"]["oracle_ws"])
a = load(EXP, "round09", "ev9_p9_200_t30000_a101.json")["summary"]; u = load(EXP, "round09", "ev9_p9_200_t30000_u101.json")["summary"]
FIX = ("tchI-ftL", "tchIe-ftL", "budR-ftL", "budRe-ftL")
c.add("n=200: exact sweep", "9.8 / 9.7", (sw["r1"], sw["r2"]))
c.add("n=200: best fix (most sel wins with end-packed conditions)", "bud, sel",
      {"budR-ftL": "bud, sel", "tchI-ftL": "tchI, sel", "tchIe-ftL": "tchI (end-packed training), sel", "budRe-ftL": "bud (end-packed training), sel"}[most_wins(a, FIX, sw)])
r, w = group(a, "budR-ftL", "sel", sw)
c.add("n=200: bud, sel, end-packed conditions", "8.3 / 6.7", r); c.add("n=200: bud, sel, end-packed conditions, wins", "3/3", w)
best = max(int(group(u, g, "sel", sw)[1].split("/")[0]) for g in FIX)
c.add("n=200, footnote d: most wins of a fix in the sel view with uniform conditions", "1/3", f"{best}/3",
      note="bud itself: " + group(u, "budR-ftL", "sel", sw)[1])
r, w = group(u, "budR-ftL", "arch", sw)
c.add("n=200, footnote d: bud, arch, uniform conditions", "6.3 / 5.5", r); c.add("n=200, footnote d: bud, arch, uniform conditions, wins", "3/3", w)
r, w = group(load(EXP, "round09", "ev9_r8_200_u201.json")["summary"], "tch-ft", "sel", sw)
c.add("n=200, footnote d: control, sel, 201 conditions", "8.9 / 9.1", r); c.add("n=200, footnote d: control, sel, 201 conditions, wins", "3/3", w)
sys.exit(c.done())
