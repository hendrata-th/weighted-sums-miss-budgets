"""Shared by the scripts of the two-objective matched controls (Section 7.3, Appendix F.5, 'Two objectives'): PMOCO's
published KP50 model fine-tuned for 30k steps with four losses, 5 seeds each, scored on PMOCO's 40 KP50 instances with
exact fronts at its 101 preferences.

  tch   PMOCO's loss from the origin (the control)         tchU  PMOCO's loss from the LP-estimated ideal point
  tchS  our loss from the origin                           tchI  our loss from the LP-estimated ideal point

Source: results/matched_controls/round11/ev11m2_t<step>.json, key 'summary'. Each entry '<loss>-ft-t<step>_s<seed>_<view>'
holds one model's scores over the 40 instances: 'uns_recall' (unsupported Pareto points found, pooled over instances),
'hv_ratio', and 'r1_anc_max' / 'r2_anc_max' (worst per-budget regret in each direction, as a share of the front's
range, mean over instances, with the front's two endpoints added to the answers). 'oracle_ws' is the exact weighted-sum
sweep and 'orig_<view>' the published model. A seed 'beats' the sweep if both its regrets are below the sweep's.
"""
import numpy as np
from _check import load

LOSSES = ("tch", "tchS", "tchU", "tchI")
SEEDS = range(5)


def arms(step=30000, results=None):
    """(sweep, published, rows): rows[(loss, view)] = dict of per-seed lists (uns, hv, r1, r2 in percent) and 'beats'."""
    s = load("matched_controls", "round11", f"ev11m2_t{step}.json", results=results)["summary"]
    sw = s["oracle_ws"]; rows = {}
    for loss in LOSSES:
        for view in ("greedy", "sel", "arch"):
            vs = [s[f"{loss}-ft-t{step}_s{k}_{view}"] for k in SEEDS]
            rows[loss, view] = dict(uns=[v["uns_recall"] for v in vs], hv=[v["hv_ratio"] for v in vs],
                                    r1=[100 * v["r1_anc_max"] for v in vs], r2=[100 * v["r2_anc_max"] for v in vs],
                                    beats=sum(v["r1_anc_max"] < sw["r1_anc_max"] and v["r2_anc_max"] < sw["r2_anc_max"] for v in vs))
    pub = {view: dict(uns=s[f"orig_{view}"]["uns_recall"], hv=s[f"orig_{view}"]["hv_ratio"],
                      r1=100 * s[f"orig_{view}"]["r1_anc_max"], r2=100 * s[f"orig_{view}"]["r2_anc_max"]) for view in ("greedy", "sel")}
    return dict(r1=100 * sw["r1_anc_max"], r2=100 * sw["r2_anc_max"], hv=sw["hv_ratio"]), pub, rows


def mean(row, key):
    return float(np.mean(row[key]))
