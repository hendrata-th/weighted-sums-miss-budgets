"""Table 11: bi-objective TSP, n = 13, exact fronts (Section 7.5).

PMOCO's bi-objective TSP on 40 instances whose fronts were computed by enumerating every tour. Reads

    results/tsp13/round06/ev_tsp6_orig.json                    published TSP20 model, zero-shot
    results/tsp13/round06/ev_tsp6_ft_<loss>_t30000.json        30k-step fine-tunes, loss = ws, tch, tchI, bud, pen
    results/tsp13/round06/ev_tsp6_sc_<loss>_t100000.json       from scratch, 100k steps, loss = tchI, ws

(the summary of that round is results/summaries/round06_summary6.txt, item 2). Scores: unsupported recall pooled
over the 40 instances; HV ratio and the anchored worst regret r1 / r2 averaged over instances; all averaged over the
five seeds. 'Beat both directions' counts the seeds whose worst regret is below the exact sweep's in r1 and in r2;
the single published model is reported as 'beats'. For 'ws, from scratch' the table adds '(by < 1 point)': the
script prints it when the seed means are below the sweep's by less than one point in both directions (the note of
that line gives the margins of the means and of the winning seeds). Rounding as Python formats.

    python tables/table11_tsp13.py [--results DIR] [--json FILE]
"""
import json, os, re, sys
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


def load_eval(name):
    rows = json.load(open(os.path.join(RES, "tsp13", "round06", name)))["rows"]
    return {k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)}


def seeds(res, name, view):
    """Every seed of one arm in one view: keys '<name>_s<seed>_<view>', or '<name>_<view>' for a single model."""
    return [res[k] for k in sorted(res) if re.fullmatch(re.escape(name) + r"(_s\d+)?_" + view, k)]


def mean(vs, m, scale=100.0): return scale * float(np.mean([v[m] for v in vs]))


ROWS = [  # label, file, arm, view, paper: recall, HV, worst r1 / r2, beat both
    ("PMOCO, published TSP20, zero-shot", "ev_tsp6_orig.json", "orig", "greedy", "20.4%", "0.978", "16.0 / 15.4", "beats"),
    ("PMOCO, published TSP20, zero-shot", "ev_tsp6_orig.json", "orig", "sel", "29.2%", "0.986", "11.7 / 11.8", "beats"),
    ("ws, fine-tuned", "ev_tsp6_ft_ws_t30000.json", "ws-ft-t30000", "greedy", "7.8%", "0.954", "26.2 / 24.7", "0/5"),
    ("ws, fine-tuned", "ev_tsp6_ft_ws_t30000.json", "ws-ft-t30000", "sel", "7.1%", "0.957", "24.7 / 24.2", "0/5"),
    ("tch, fine-tuned", "ev_tsp6_ft_tch_t30000.json", "tch-ft-t30000", "sel", "30.9%", "0.987", "12.5 / 11.9", "5/5"),
    ("tchI, fine-tuned", "ev_tsp6_ft_tchI_t30000.json", "tchI-ft-t30000", "sel", "36.7%", "0.988", "12.8 / 12.1", "5/5"),
    ("bud, fine-tuned", "ev_tsp6_ft_bud_t30000.json", "bud-ft-t30000", "sel", "27.2%", "0.980", "16.4 / 13.4", "5/5"),
    ("pen, fine-tuned", "ev_tsp6_ft_pen_t30000.json", "pen-ft-t30000", "sel", "29.9%", "0.984", "15.3 / 11.8", "5/5"),
    ("ws, fine-tuned", "ev_tsp6_ft_ws_t30000.json", "ws-ft-t30000", "arch", "59.9%", "0.995", "8.7 / 8.0", "5/5"),
    ("tchI, from scratch 100k", "ev_tsp6_sc_tchI_t100000.json", "tchI-sc-t100000", "sel", "34.6%", "0.978", "15.1 / 14.4", "5/5"),
    ("ws, from scratch 100k", "ev_tsp6_sc_ws_t100000.json", "ws-sc-t100000", "sel", "7.2%", "0.959", "23.8 / 22.5", "4/5 (by < 1 point)"),
]
c = Check("Table 11 (bi-objective TSP, n = 13)")
o = load_eval("ev_tsp6_orig.json")["oracle_ws"]
c.add("exact sweep: unsupported recall", "0%", 100 * o["uns"], "{:.0f}%")
c.add("exact sweep: HV ratio", "0.959", o["hv_ratio"], "{:.3f}")
c.add("exact sweep: worst r1 / r2", "24.6 / 22.8", (100 * o["r1_anc_max"], 100 * o["r2_anc_max"]))
for label, name, arm, view, p_uns, p_hv, p_reg, p_beat in ROWS:
    res = load_eval(name); vs = seeds(res, arm, view); o = res["oracle_ws"]; n = len(vs); lab = f"{label}, {view}"
    c.add(f"{lab}: unsupported recall", p_uns, mean(vs, "uns"), "{:.1f}%")
    c.add(f"{lab}: HV ratio", p_hv, mean(vs, "hv_ratio", 1.0), "{:.3f}")
    c.add(f"{lab}: worst r1 / r2", p_reg, (mean(vs, "r1_anc_max"), mean(vs, "r2_anc_max")))
    win = [v for v in vs if v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"]]
    got = ("beats" if win else "does not beat") if n == 1 else f"{len(win)}/{n}"; note = ""
    if "point" in p_beat:
        m1 = 100 * o["r1_anc_max"] - mean(vs, "r1_anc_max"); m2 = 100 * o["r2_anc_max"] - mean(vs, "r2_anc_max")
        if 0 < max(m1, m2) < 1: got += " (by < 1 point)"
        s1 = [100 * (o["r1_anc_max"] - v["r1_anc_max"]) for v in win]; s2 = [100 * (o["r2_anc_max"] - v["r2_anc_max"]) for v in win]
        note = (f"margins of the seed means {m1:.1f} / {m2:.1f}; winning seeds: r1 by {min(s1):.1f}-{max(s1):.1f}, "
                f"r2 by {min(s2):.1f}-{max(s2):.1f} points")
    c.add(f"{lab}: beat both directions", p_beat, got, note=note)
sys.exit(c.done())
