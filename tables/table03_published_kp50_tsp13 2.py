"""Table 3 (Section 7.1): published solvers scored by per-budget regret against exact fronts, on PMOCO's 40 KP50
test instances and on 40 TSP13 instances; and the small table "Published checkpoints in three views" of Appendix G.2,
which shows the same evaluation of PMOCO's published checkpoints in the greedy, sel and arch views.

Columns: unsupported recall, hypervolume ratio, worst regret r1 / r2 (anchored, in % of the front's range, averaged
over instances). Files read (experiment/round/file, key of the per-instance rows):

  row                            key          knapsack, n = 50                                        TSP, n = 13
  Exact sweep (oracle)           oracle_ws    published_solvers/round08/pub8_emnh_kp50.json           published_solvers/round08/pub8_emnh_tsp.json
  PMOCO, its protocol (greedy)   orig_greedy  knapsack_pmoco_kp50/round04/ev_pm4_sc_tch_t40000.json   tsp13/round06/ev_tsp6_orig.json
  EMNH, returned set             EMNH_sel     published_solvers/round08/pub8_emnh_kp50.json           published_solvers/round08/pub8_emnh_tsp.json
  NHDE-P, returned set           NHDE-P_sel   published_solvers/round08/pub8_nhde_kp50.json           published_solvers/round08/pub8_nhde_tsp.json
  EMNH, every rollout            EMNH_arch    published_solvers/round08/pub8_emnh_kp50.json           published_solvers/round08/pub8_emnh_tsp.json
  PMOCO, every rollout           orig_arch    knapsack_pmoco_kp50/round04/ev_pm4_sc_tch_t40000.json   tsp13/round06/ev_tsp6_orig.json
  NSGA-II, 40,000 evaluations    NSGA2        published_solvers/round08/nsga8_kp50_p100g400.json      published_solvers/*/nsga8_tsp13_p100g400.json
  App. G.2, three views          orig_greedy, orig_sel, orig_arch and oracle_ws of the two PMOCO files above

Notes.
- The round08 files hold EMNH's and NHDE-P's scores after their float32 values were matched to the exact front
  (Appendix F.2); the round07 files hold the same solvers scored without the matching and are not used here.
- The published PMOCO KP50 checkpoint was evaluated several times with different rollout samples (rounds 3 to 6 and
  11). Its greedy view is deterministic and identical in all of them; its sel and arch views differ by under one
  point. The evaluation in round04/ev_pm4_sc_tch_t40000.json (keys orig_*) is the one behind this table and
  Appendix G.2.
- NSGA-II on TSP13 (population 100 x 400 generations, src/baselines/nsga8.py --problem tsp --pop 100 --gen 400) is the
  only row without a file among the original result files; the script looks for nsga8_tsp13_p100g400.json in any
  subfolder of results/published_solvers/ and reports the three cells as missing if it is not there.

Pooling, as in the evaluation scripts: recall = points found / points on the 40 fronts together; hypervolume ratio
and worst regrets are means over instances. Formatting with Python's '{:.1f}' / '{:.3f}', as the summaries were.

    python tables/table03_published_kp50_tsp13.py [--results DIR] [--json FILE]
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, options, load


def pooled(rows, key):
    """One method over all instances: pooled recall, instance means of everything else."""
    n = sum(r[key]["n"] for r in rows); nu = sum(r[key]["n_uns"] for r in rows)
    return dict(sup=sum(r[key]["hit_sup"] for r in rows) / (n - nu), uns=sum(r[key]["hit_uns"] for r in rows) / nu,
                hv=float(np.mean([r[key]["hv_ratio"] for r in rows])),
                r1=float(np.mean([r[key]["r1_anc_max"] for r in rows])), r2=float(np.mean([r[key]["r2_anc_max"] for r in rows])))


def main():
    res = options()[0]
    c = Check("Table 3 and Appendix G.2 (published checkpoints in three views)")
    pm = {"KP50": load("knapsack_pmoco_kp50", "round04", "ev_pm4_sc_tch_t40000.json")["rows"],
          "TSP13": load("tsp13", "round06", "ev_tsp6_orig.json")["rows"]}
    em = {"KP50": load("published_solvers", "round08", "pub8_emnh_kp50.json")["rows"],
          "TSP13": load("published_solvers", "round08", "pub8_emnh_tsp.json")["rows"]}
    nh = {"KP50": load("published_solvers", "round08", "pub8_nhde_kp50.json")["rows"],
          "TSP13": load("published_solvers", "round08", "pub8_nhde_tsp.json")["rows"]}
    ns = {"KP50": load("published_solvers", "round08", "nsga8_kp50_p100g400.json")["rows"], "TSP13": None}
    found = sorted(glob.glob(os.path.join(res, "published_solvers", "*", "nsga8_tsp13_p100g400.json")))
    if found:
        with open(found[0]) as f: ns["TSP13"] = json.load(f)["rows"]

    # (unsupported recall, HV ratio, worst r1 / r2) as printed in the paper
    paper = {
        "KP50": {"Exact sweep (oracle)": ("0%", "0.973", "18.5 / 20.1"),
                 "PMOCO, its protocol (greedy)": ("6.3%", "0.949", "24.3 / 22.7"),
                 "EMNH, returned set": ("13.4%", "0.981", "16.0 / 16.4"),
                 "NHDE-P, returned set": ("24.7%", "0.985", "14.2 / 11.8"),
                 "EMNH, every rollout": ("50.3%", "0.995", "8.3 / 7.6"),
                 "PMOCO, every rollout": ("21.1%", "0.978", "17.4 / 14.2"),
                 "NSGA-II, 40,000 evaluations": ("72.6%", "0.993", "10.1 / 8.8")},
        "TSP13": {"Exact sweep (oracle)": ("0%", "0.959", "24.6 / 22.8"),
                  "PMOCO, its protocol (greedy)": ("20.4%", "0.978", "16.0 / 15.4"),
                  "EMNH, returned set": ("16.9%", "0.969", "21.0 / 19.6"),
                  "NHDE-P, returned set": ("60.8%", "0.993", "7.8 / 7.9"),
                  "EMNH, every rollout": ("60.9%", "0.995", "7.5 / 7.2"),
                  "PMOCO, every rollout": ("59.0%", "0.995", "8.2 / 7.0"),
                  "NSGA-II, 40,000 evaluations": ("95.5%", "1.000", "1.0 / 1.1")}}
    for prob in ("KP50", "TSP13"):
        # the sweep's rows must be the same in every file scored on this benchmark
        o = [r["oracle_ws"] for r in em[prob]]
        for other in (pm[prob], nh[prob]):
            if [r["oracle_ws"] for r in other] != o: print(f"note: the exact-sweep rows differ between the files of {prob}")
        rows = [("Exact sweep (oracle)", em[prob], "oracle_ws"), ("PMOCO, its protocol (greedy)", pm[prob], "orig_greedy"),
                ("EMNH, returned set", em[prob], "EMNH_sel"), ("NHDE-P, returned set", nh[prob], "NHDE-P_sel"),
                ("EMNH, every rollout", em[prob], "EMNH_arch"), ("PMOCO, every rollout", pm[prob], "orig_arch"),
                ("NSGA-II, 40,000 evaluations", ns[prob], "NSGA2")]
        for name, R, key in rows:
            p_uns, p_hv, p_r = paper[prob][name]
            if R is None:
                for what, p in (("unsupported recall", p_uns), ("HV ratio", p_hv), ("worst r1 / r2", p_r)):
                    c.add(f"{prob}: {name}, {what}", p, "no result file", note="nsga8_tsp13_p100g400.json is not under results/published_solvers/")
                continue
            v = pooled(R, key)
            c.add(f"{prob}: {name}, unsupported recall", p_uns, 100 * v["uns"], "{:.0f}%" if key == "oracle_ws" else "{:.1f}%")
            c.add(f"{prob}: {name}, HV ratio", p_hv, v["hv"], "{:.3f}")
            c.add(f"{prob}: {name}, worst r1 / r2", p_r, (100 * v["r1"], 100 * v["r2"]), "{:.1f}")

    # ---- Appendix G.2, "Published checkpoints in three views": HV ratio and worst r1 / r2 of PMOCO's checkpoints
    g2 = {"KP50": {"greedy": ("0.949", "24.3 / 22.7"), "sel": ("0.964", "21.2 / 19.1"), "arch": ("0.978", "17.4 / 14.2"),
                   "sweep": ("18.5 / 20.1", "0.973")},
          "TSP13": {"greedy": ("0.978", "16.0 / 15.4"), "sel": ("0.986", "11.7 / 11.8"), "arch": ("0.995", "8.2 / 7.0"),
                    "sweep": ("24.6 / 22.8", "0.959")}}
    for prob in ("KP50", "TSP13"):
        for view in ("greedy", "sel", "arch"):
            v = pooled(pm[prob], "orig_" + view)
            c.add(f"App. G.2, {prob}, PMOCO published, {view}: HV ratio", g2[prob][view][0], v["hv"], "{:.3f}")
            c.add(f"App. G.2, {prob}, PMOCO published, {view}: worst r1 / r2", g2[prob][view][1], (100 * v["r1"], 100 * v["r2"]), "{:.1f}")
        v = pooled(pm[prob], "oracle_ws")
        c.add(f"App. G.2, {prob}, exact sweep: worst r1 / r2", g2[prob]["sweep"][0], (100 * v["r1"], 100 * v["r2"]), "{:.1f}")
        c.add(f"App. G.2, {prob}, exact sweep: HV ratio", g2[prob]["sweep"][1], v["hv"], "{:.3f}")
    return c.done()


if __name__ == "__main__":
    sys.exit(main())
