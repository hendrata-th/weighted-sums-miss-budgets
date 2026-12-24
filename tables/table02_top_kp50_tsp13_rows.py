"""Table 2 (top), the entries for PMOCO's KP50 benchmark and for TSP with n = 13.

    Bi-objective knapsack, n = 50 (PMOCO's benchmark)     46 per instance     78%
    Bi-objective TSP, n = 10, 11, 13                      ..., 36             ..., 75%     (the n = 13 entries)

(The other rows of the table, and the entries for n = 100, 200 and for TSP with n = 10, 11, have their own scripts.)

The counts are taken from the exact fronts, data/kp/kp50_fronts.json and data/tsp/tsp13_fronts.json (40 instances
each: the Pareto values and a flag 'supported' for each), and once more from the evaluation files, which store
the number of Pareto values and of unsupported ones that each instance was scored against:
    results/knapsack_pmoco_kp50/round06/ev_pm6_parity.json, results/tsp13/round06/ev_tsp6_orig.json
Also checked here, because it restates the first row: Section 6, "its test instances have 46 Pareto values on
average, 44 of them interior" (interior = all but the two ends of the front).

    python tables/table02_top_kp50_tsp13_rows.py [--results DIR] [--json FILE]
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, options, DATA

RES = options()[0]


def from_fronts(*parts):
    """(mean number of Pareto values per instance, unsupported share in %) from a file of exact fronts."""
    F = json.load(open(os.path.join(DATA, *parts)))
    n = sum(len(h["pareto"]) for h in F); nu = sum(sum(1 for s in h["supported"] if not s) for h in F)
    return n / len(F), 100 * nu / n


def from_eval(*parts):
    rows = json.load(open(os.path.join(RES, *parts)))["rows"]
    n = sum(r["oracle_ws"]["n"] for r in rows); nu = sum(r["oracle_ws"]["n_uns"] for r in rows)
    return n / len(rows), 100 * nu / n


c = Check("Table 2 (top), KP50 and TSP13 entries")
for name, fronts, ev, p_pts, p_uns in (
        ("knapsack n = 50 (PMOCO's benchmark)", ("kp", "kp50_fronts.json"), ("knapsack_pmoco_kp50", "round06", "ev_pm6_parity.json"), "46 per instance", "78%"),
        ("TSP n = 13", ("tsp", "tsp13_fronts.json"), ("tsp13", "round06", "ev_tsp6_orig.json"), "36", "75%")):
    pts, uns = from_fronts(*fronts); pts_e, uns_e = from_eval(*ev)
    suffix = " per instance" if "per instance" in p_pts else ""
    c.add(f"{name}: Pareto points, exact fronts", p_pts, f"{pts:.0f}{suffix}", note=f"{pts:.3f}")
    c.add(f"{name}: unsupported share, exact fronts", p_uns, uns, "{:.0f}%")
    c.add(f"{name}: Pareto points, as scored in the evaluation file", p_pts, f"{pts_e:.0f}{suffix}", note=f"{pts_e:.3f}")
    c.add(f"{name}: unsupported share, as scored in the evaluation file", p_uns, uns_e, "{:.0f}%")
pts, _ = from_fronts("kp", "kp50_fronts.json")
c.add("Section 6: KP50 Pareto values per instance", "46", pts, "{:.0f}")
c.add("Section 6: of them interior", "44", pts - 2, "{:.0f}")
sys.exit(c.done())
