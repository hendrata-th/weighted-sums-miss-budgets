"""Table 4 (Section 7.1): published solvers at the larger knapsack sizes, against exact fronts: the first 40
instances of NHDE's KP100 and KP200 test sets. Also the caption's "145 and 334 Pareto values per instance".

Columns: unsupported recall, the ratio of supported to unsupported recall ("Sup./unsup."), hypervolume ratio, worst
regret r1 / r2 (anchored, in % of the front's range, averaged over instances). Files read, with N = 100 or 200
(experiment/round/file, key of the per-instance rows):

  Exact sweep (oracle)            published_solvers/round08/pub8_emnh_kpN.json          oracle_ws
  PMOCO, its protocol (greedy)    knapsack_100_200/round08/ev8_pmN_orig.json            orig_greedy
  PMOCO, sel                      knapsack_100_200/round08/ev8_pmN_orig.json            orig_sel
  EMNH, returned set              published_solvers/round08/pub8_emnh_kpN.json          EMNH_sel
  NHDE-P, returned set            published_solvers/round08/pub8_nhde_kpN.json          NHDE-P_sel
  PMOCO, every rollout            knapsack_100_200/round08/ev8_pmN_orig.json            orig_arch
  EMNH, every rollout             published_solvers/round08/pub8_emnh_kpN.json          EMNH_arch
  NSGA-II, 200 x 5000             published_solvers/round08/nsga8_kpN_p200g5000.json    NSGA2

Each method runs its published model of that size in its own protocol; EMNH's and NHDE-P's float32 values are matched
to the exact front (Appendix F.2). NSGA-II was also run with 100 x 400 and 200 x 1000 (nsga8_kpN_p100g400.json,
nsga8_kpN_p200g1000.json); the table shows the longest run.

Pooling, as in the evaluation scripts: recall = points found / points on the 40 fronts together; hypervolume ratio
and worst regrets are means over instances; the ratio column is pooled supported recall / pooled unsupported recall.
Formatting with Python's '{:.1f}' / '{:.3f}', as the summaries were.

    python tables/table04_published_kp100_kp200.py [--results DIR] [--json FILE]
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, load


def pooled(rows, key):
    """One method over all instances: pooled recall, instance means of everything else."""
    n = sum(r[key]["n"] for r in rows); nu = sum(r[key]["n_uns"] for r in rows)
    return dict(sup=sum(r[key]["hit_sup"] for r in rows) / (n - nu), uns=sum(r[key]["hit_uns"] for r in rows) / nu,
                hv=float(np.mean([r[key]["hv_ratio"] for r in rows])),
                r1=float(np.mean([r[key]["r1_anc_max"] for r in rows])), r2=float(np.mean([r[key]["r2_anc_max"] for r in rows])))


# (unsupported recall, sup./unsup., HV ratio, worst r1 / r2) as printed in the paper
PAPER = {
    100: {"Exact sweep (oracle)": ("0%", None, "0.984", "13.9 / 12.2"),
          "PMOCO, its protocol (greedy)": ("3.1%", "6.3", "0.966", "16.1 / 18.2"),
          "PMOCO, sel": ("4.3%", "6.4", "0.971", "14.9 / 15.9"),
          "EMNH, returned set": ("8.0%", "9.1", "0.986", "11.5 / 11.9"),
          "NHDE-P, returned set": ("17.7%", "3.9", "0.992", "8.1 / 7.6"),
          "PMOCO, every rollout": ("12.4%", "3.8", "0.988", "10.7 / 10.5"),
          "EMNH, every rollout": ("34.5%", "2.3", "0.997", "4.9 / 5.7"),
          "NSGA-II, 200 x 5000": ("81.4%", "1.0", "0.996", "8.1 / 10.7")},
    200: {"Exact sweep (oracle)": ("0%", None, "0.988", "9.8 / 9.7"),
          "PMOCO, its protocol (greedy)": ("1.3%", "9.4", "0.970", "14.6 / 13.9"),
          "PMOCO, sel": ("2.0%", "8.9", "0.974", "13.0 / 12.0"),
          "EMNH, returned set": ("5.8%", "10.6", "0.990", "9.2 / 9.2"),
          "NHDE-P, returned set": ("22.3%", "3.5", "0.997", "3.7 / 4.3"),
          "PMOCO, every rollout": ("10.8%", "3.9", "0.993", "6.6 / 7.0"),
          "EMNH, every rollout": ("24.0%", "2.9", "0.998", "4.3 / 4.2"),
          "NSGA-II, 200 x 5000": ("42.1%", "1.3", "0.983", "26.0 / 25.5")}}
PER_INSTANCE = {100: "145", 200: "334"}


def main():
    c = Check("Table 4")
    for n in (100, 200):
        pm = load("knapsack_100_200", "round08", f"ev8_pm{n}_orig.json")["rows"]
        em = load("published_solvers", "round08", f"pub8_emnh_kp{n}.json")["rows"]
        nh = load("published_solvers", "round08", f"pub8_nhde_kp{n}.json")["rows"]
        ns = load("published_solvers", "round08", f"nsga8_kp{n}_p200g5000.json")["rows"]
        o = [r["oracle_ws"] for r in em]
        for other in (pm, nh):
            if [r["oracle_ws"] for r in other] != o: print(f"note: the exact-sweep rows differ between the files of KP{n}")
        c.add(f"KP{n}: Pareto values per instance (caption)", PER_INSTANCE[n], sum(r["oracle_ws"]["n"] for r in em) / len(em), "{:.0f}")
        rows = [("Exact sweep (oracle)", em, "oracle_ws"), ("PMOCO, its protocol (greedy)", pm, "orig_greedy"), ("PMOCO, sel", pm, "orig_sel"),
                ("EMNH, returned set", em, "EMNH_sel"), ("NHDE-P, returned set", nh, "NHDE-P_sel"), ("PMOCO, every rollout", pm, "orig_arch"),
                ("EMNH, every rollout", em, "EMNH_arch"), ("NSGA-II, 200 x 5000", ns, "NSGA2")]
        for name, R, key in rows:
            p_uns, p_ratio, p_hv, p_r = PAPER[n][name]; v = pooled(R, key)
            c.add(f"KP{n}: {name}, unsupported recall", p_uns, 100 * v["uns"], "{:.0f}%" if key == "oracle_ws" else "{:.1f}%")
            if p_ratio is not None: c.add(f"KP{n}: {name}, sup./unsup.", p_ratio, v["sup"] / v["uns"], "{:.1f}")
            c.add(f"KP{n}: {name}, HV ratio", p_hv, v["hv"], "{:.3f}")
            c.add(f"KP{n}: {name}, worst r1 / r2", p_r, (100 * v["r1"], 100 * v["r2"]), "{:.1f}")
    return c.done()


if __name__ == "__main__":
    sys.exit(main())
