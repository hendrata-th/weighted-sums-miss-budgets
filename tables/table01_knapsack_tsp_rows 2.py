"""Table 1, rows "Knapsack, our model", "Knapsack n = 50, PMOCO" and "TSP n = 13, PMOCO", with footnotes b and e.

(The graph rows, the rows for n = 100 and n = 200 and the footnotes a, c, d, f have their own scripts.)

Each row repeats numbers of the table it cites, in the sel view (one answer per condition):
    Knapsack, our model      Table 8    results/knapsack_own_model/round02/ev_kp_*.json
    Knapsack n = 50, PMOCO   Table 9    results/knapsack_pmoco_kp50/round06/ev_pm6_parity.json
    TSP n = 13, PMOCO        Table 11   results/tsp13/round06/ev_tsp6_orig.json, ev_tsp6_ft_<loss>_t30000.json,
                                        ev_tsp6_sc_tchI_t100000.json

"Best fix" is defined in the caption as a change of ours to the loss or the conditions with the most wins, not
beaten in both regrets by another change of ours in the same view. The script applies this rule to the arms of
the cited table in the sel view (our model: tchI, bud, pen; KP50: PMOCO's tchI, bud and pen over the front range
from scratch; TSP: tchI, bud, pen fine-tuned and tchI from scratch) and prints the paper's choice if the rule
admits it; the note lists every arm the rule admits. Wins: seeds that beat the exact sweep in both directions.
Rounding as Python formats.

    python tables/table01_knapsack_tsp_rows.py [--results DIR] [--json FILE]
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
    """Files with one instance size each (our instance law): concatenate their rows, then pool every method."""
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, *parts))): rows += json.load(open(f))["rows"]
    return {k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)}


def load_merged(*parts):
    """Files on the same instances: pool each file, merge the methods."""
    res = {}
    for f in sorted(glob.glob(os.path.join(RES, *parts))):
        rows = json.load(open(f))["rows"]
        res.update({k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)})
    return res


def seeds(res, name, view):
    return [res[k] for k in sorted(res) if re.fullmatch(re.escape(name) + r"(_s\d+)?_" + view, k)]


def reg(vs): return (100 * float(np.mean([v["r1_anc_max"] for v in vs])), 100 * float(np.mean([v["r2_anc_max"] for v in vs])))


def wins(vs, o): return sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in vs)


def admitted(res, arms):
    """The caption's rule: among the arms with the largest share of winning seeds, those not beaten in both regrets."""
    o = res["oracle_ws"]; sc = {lab: (wins(seeds(res, a, "sel"), o) / len(seeds(res, a, "sel")), reg(seeds(res, a, "sel"))) for lab, a in arms.items()}
    top = max(w for w, _ in sc.values()); best = {lab: r for lab, (w, r) in sc.items() if w == top}
    return [lab for lab, r in best.items() if not any(q[0] < r[0] and q[1] < r[1] for other, (_, q) in sc.items() if other != lab)]


def row(c, name, res, fix_arm, arms, p_sweep, p_best, p_fix, p_wins):
    o = res["oracle_ws"]; s = seeds(res, fix_arm, "sel"); ok = admitted(res, arms); mode = p_best.split(",")[0]
    c.add(f"{name}: exact sweep r1 / r2", p_sweep, (100 * o["r1_anc_max"], 100 * o["r2_anc_max"]))
    c.add(f"{name}: best fix", p_best, p_best if mode in ok else "not admitted by the rule", note="the rule admits: " + ", ".join(ok))
    c.add(f"{name}: fix r1 / r2", p_fix, reg(s))
    c.add(f"{name}: wins", p_wins, f"{wins(s, o)}/{len(s)}")


c = Check("Table 1, knapsack (n <= 50) and TSP rows")

own = load_sizes("knapsack_own_model", "round02", "ev_kp_*.json")
row(c, "Knapsack, our model", own, "bud", {"tchI": "tchI", "bud": "bud", "pen": "pen"}, "17.4 / 16.7", "bud, sel", "13.5 / 9.9", "5/5")

kp = load_merged("knapsack_pmoco_kp50", "round06", "ev_pm6_parity.json"); o = kp["oracle_ws"]
row(c, "Knapsack n = 50, PMOCO", kp, "tchI-sc-t160000",
    {"tchI": "tchI-sc-t160000", "bud (front range)": "budR-sc-t160000", "pen (front range)": "penR-sc-t160000"}, "18.5 / 20.1", "tchI, sel", "13.3 / 13.9", "5/5")
ctl_s, ctl_g, tchI_g = seeds(kp, "tch-sc-t160000", "sel"), seeds(kp, "tch-sc-t160000", "greedy"), seeds(kp, "tchI-sc-t160000", "greedy")
c.add("footnote b: the control (tch from scratch) wins, sel", "4/5", f"{wins(ctl_s, o)}/{len(ctl_s)}")
c.add("footnote b: the control's margin in r1 (points)", "0.1", 100 * o["r1_anc_max"] - reg(ctl_s)[0], "{:.1f}",
      note="the difference of the two rounded values, 18.5 - 18.4, is 0.1")
c.add("footnote b: the control's r1 / r2, sel", "18.4 / 17.6", reg(ctl_s))
c.add("footnote b: the control wins, PMOCO's greedy view", "0/5", f"{wins(ctl_g, o)}/{len(ctl_g)}")
c.add("footnote b: tchI wins, PMOCO's greedy view", "5/5", f"{wins(tchI_g, o)}/{len(tchI_g)}")

tsp = load_merged("tsp13", "round06", "ev_tsp6_*.json"); o = tsp["oracle_ws"]
row(c, "TSP n = 13, PMOCO", tsp, "tchI-ft-t30000",
    {"tchI": "tchI-ft-t30000", "bud": "bud-ft-t30000", "pen": "pen-ft-t30000", "tchI (from scratch)": "tchI-sc-t100000"}, "24.6 / 22.8", "tchI, sel", "12.8 / 12.1", "5/5")
z = seeds(tsp, "orig", "sel"); ctl = seeds(tsp, "tch-ft-t30000", "sel")
c.add("footnote e: the published model, zero-shot, sel", "wins", "wins" if wins(z, o) else "does not win")
c.add("footnote e: the published model's r1 / r2, zero-shot, sel", "11.7 / 11.8", reg(z))
c.add("footnote e: the control (tch fine-tuned) wins, sel", "5/5", f"{wins(ctl, o)}/{len(ctl)}")
c.add("footnote e: the control's r1 / r2, sel", "12.5 / 11.9", reg(ctl))
ft = {loss: seeds(tsp, f"{loss}-ft-t30000", "sel") for loss in ("ws", "tch", "tchI", "bud", "pen")}
losers = [loss for loss, s in ft.items() if 2 * wins(s, o) <= len(s)]
c.add("footnote e: fine-tuned losses that lose to the sweep, sel", "only the weighted-sum loss", "only the weighted-sum loss" if losers == ["ws"] else ", ".join(losers) or "none",
      note=", ".join(f"{loss} {wins(s, o)}/{len(s)}" for loss, s in ft.items()))
c.add("footnote e: the weighted-sum loss wins, fine-tuned, sel", "0/5", f"{wins(ft['ws'], o)}/{len(ft['ws'])}")
sys.exit(c.done())
