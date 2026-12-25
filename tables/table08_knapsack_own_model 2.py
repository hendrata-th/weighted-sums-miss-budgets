"""Table 8: bi-objective knapsack, our model (Section 7.3, "Our model").

Our pointer-network model on the instance law of Charkhgard et al. (n = 25..50, 60 test instances with exact
fronts), five seeds per mode, anchored scoring. Every row of the table comes from one evaluation:

    results/knapsack_own_model/round02/ev_kp_{25,30,35,40,45,50}.json     (10 instances per size)

Scores, as in the summary of that round (results/summaries/round02_summary.txt, block 'kp'):
unsupported recall is pooled over the 60 instances (hits / unsupported points); the worst regret r1 / r2 is the
anchored worst per-budget regret of each instance, averaged over instances; both are then averaged over the
five seeds. A seed beats the oracle in a direction if its worst regret there is below the exact sweep's.
Percentages are rounded as Python formats them ('{:.1f}', '{:.0f}').

    python tables/table08_knapsack_own_model.py [--results DIR] [--json FILE]
"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, options

RES = options()[0]


def pool(rows, k):
    """One method over the instances: recall from the summed hit counts, the other scores averaged over instances."""
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1), sup=sum(r[k]["hit_sup"] for r in rows) / max(n - nu, 1))
    for m in ("hv_ratio", "r1_anc_max", "r2_anc_max"): out[m] = float(np.mean([r[k][m] for r in rows]))
    return out


def load_sizes(*parts):
    """Files with one instance size each: concatenate their rows, then pool every method."""
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, *parts))): rows += json.load(open(f))["rows"]
    return {k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)}


def seeds(res, name, view):
    return [res[k] for k in sorted(res) if re.fullmatch(re.escape(name) + r"_s\d+_" + view, k)]


def mean(vs, m): return 100 * float(np.mean([v[m] for v in vs]))


res = load_sizes("knapsack_own_model", "round02", "ev_kp_*.json")
o = res["oracle_ws"]
c = Check("Table 8 (bi-objective knapsack, our model)")
c.add("exact sweep: unsupported recall (sel column)", "0%", 100 * o["uns"], "{:.0f}%")
c.add("exact sweep: worst r1 / r2", "17.4 / 16.7", (100 * o["r1_anc_max"], 100 * o["r2_anc_max"]))
c.add("exact sweep: unsupported recall (arch column)", "0%", 100 * o["uns"], "{:.0f}%")

PAPER = {  # mode: sel recall, sel worst r1 / r2, seeds beating the oracle (r1, r2), arch recall, arch worst r1 / r2
    "ws":   ("9.7%", "21.5 / 26.9", "0/5, 0/5", "53%", "10.2 / 12.0"),
    "tch":  ("12.3%", "19.0 / 16.3", "0/5, 4/5", "59%", "8.3 / 8.4"),
    "tchI": ("37.1%", "10.3 / 17.7", "5/5, 2/5", "68%", "7.0 / 7.3"),
    "bud":  ("25.3%", "13.5 / 9.9", "5/5, 5/5", "69%", "7.4 / 5.6"),
    "pen":  ("23.7%", "14.6 / 10.2", "5/5, 5/5", "67%", "8.3 / 6.7"),
}
for mode, (p_uns, p_reg, p_beat, p_auns, p_areg) in PAPER.items():
    s, a = seeds(res, mode, "sel"), seeds(res, mode, "arch"); n = len(s)
    b1 = sum(v["r1_anc_max"] < o["r1_anc_max"] for v in s); b2 = sum(v["r2_anc_max"] < o["r2_anc_max"] for v in s)
    c.add(f"{mode}, sel: unsupported recall", p_uns, mean(s, "uns"), "{:.1f}%")
    c.add(f"{mode}, sel: worst r1 / r2", p_reg, (mean(s, "r1_anc_max"), mean(s, "r2_anc_max")))
    c.add(f"{mode}, sel: seeds beating the oracle (r1, r2)", p_beat, f"{b1}/{n}, {b2}/{n}")
    c.add(f"{mode}, arch: unsupported recall", p_auns, mean(a, "uns"), "{:.0f}%")
    c.add(f"{mode}, arch: worst r1 / r2", p_areg, (mean(a, "r1_anc_max"), mean(a, "r2_anc_max")))
sys.exit(c.done())
