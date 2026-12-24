"""Table 9: PMOCO on its own knapsack benchmark (KP50, 40 instances with exact fronts), Section 7.3.

Rows and the files they come from (all under results/knapsack_pmoco_kp50/):
    published model; tch (control), tchI, bud and pen over the front range, from scratch, 5 seeds each
        round06/ev_pm6_parity.json                 the joint evaluation named in the caption
    bud with budgets on [0, U2], from scratch, 3 seeds
        round04/ev_pm4_sc_bud_t160000.json         (this arm is not in the joint evaluation; the same three
                                                    checkpoints were scored again in round05/ev_pm5_A_sc_bud.json,
                                                    with other samples: 12.8%, 0.969, 21.3 / 16.9)
    bud and pen over the front range, 30k-step fine-tunes of the published model (the two rows marked with a dagger)
        round05/ev_pm5_B_pRft_bud_t30000.json, round05/ev_pm5_B_pRft_pen_t30000.json
    caption, "the published model's sel view scored 9.8%, 0.964 and 21.3 / 18.1%" in that earlier evaluation
        round05/ev_pm5_orig.json
    our knapsack model trained on PMOCO's instance law (float32 answers matched to the exact front)
        round08/ev8_kpm_r4.json                    tchI, and bud with budgets on [0, U2]
        round08/ev8_kpm_r5.json                    bud over the front range

Scores: unsupported recall pooled over the 40 instances; HV ratio and the anchored worst regret r1 / r2 averaged
over instances; all averaged over seeds. 'Beat both directions' counts the seeds whose worst regret is below the
exact sweep's in r1 and in r2. Rounding as Python formats ('{:.1f}', '{:.3f}').

    python tables/table09_pmoco_kp50.py [--results DIR] [--json FILE]
"""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, options

RES = options()[0]
EXP = "knapsack_pmoco_kp50"


def pool(rows, k):
    """One method over the instances: recall from the summed hit counts, the other scores averaged over instances."""
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1), sup=sum(r[k]["hit_sup"] for r in rows) / max(n - nu, 1))
    for m in ("hv_ratio", "r1_anc_max", "r2_anc_max"): out[m] = float(np.mean([r[k][m] for r in rows]))
    return out


def load_eval(rnd, name):
    rows = json.load(open(os.path.join(RES, EXP, rnd, name)))["rows"]
    return {k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)}


def seeds(res, name, view):
    """Every seed of one arm in one view: keys '<name>_s<seed>_<view>', or '<name>_<view>' for a single model."""
    return [res[k] for k in sorted(res) if re.fullmatch(re.escape(name) + r"(_s\d+)?_" + view, k)]


def mean(vs, m, scale=100.0): return scale * float(np.mean([v[m] for v in vs]))


def beat(vs, o, with_r2=False):
    n = len(vs); b2 = sum(v["r2_anc_max"] < o["r2_anc_max"] for v in vs)
    bb = sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in vs)
    return f"{bb}/{n} (r2: {b2}/{n})" if with_r2 else f"{bb}/{n}"


joint = load_eval("round06", "ev_pm6_parity.json")
unit = load_eval("round04", "ev_pm4_sc_bud_t160000.json")
ft_bud = load_eval("round05", "ev_pm5_B_pRft_bud_t30000.json")
ft_pen = load_eval("round05", "ev_pm5_B_pRft_pen_t30000.json")
early = load_eval("round05", "ev_pm5_orig.json")
ours4 = load_eval("round08", "ev8_kpm_r4.json")      # keys with '~raw' are the unmatched float32 scores: not used here
ours5 = load_eval("round08", "ev8_kpm_r5.json")

ROWS = [  # label, evaluation, arm, view, paper: recall, HV, worst r1 / r2, beat both (None = '-')
    ("PMOCO, published", joint, "orig", "greedy", "6.3%", "0.949", "24.3 / 22.7", None),
    ("PMOCO, published", joint, "orig", "sel", "9.7%", "0.965", "21.1 / 18.5", None),
    ("PMOCO tch, from scratch (control)", joint, "tch-sc-t160000", "greedy", "7.9%", "0.956", "22.7 / 21.5", "0/5"),
    ("PMOCO tch, from scratch (control)", joint, "tch-sc-t160000", "sel", "11.1%", "0.969", "18.4 / 17.6", "4/5"),
    ("PMOCO tchI, from scratch", joint, "tchI-sc-t160000", "greedy", "16.0%", "0.978", "16.9 / 16.9", "5/5"),
    ("PMOCO tchI, from scratch", joint, "tchI-sc-t160000", "sel", "24.9%", "0.987", "13.3 / 13.9", "5/5"),
    ("PMOCO bud, budgets on [0, U2]", unit, "bud-sc-t160000", "sel", "12.7%", "0.969", "21.0 / 17.0", "0/3 (r2: 3/3)"),
    ("PMOCO bud, front range", joint, "budR-sc-t160000", "greedy", "13.1%", "0.973", "19.5 / 16.1", "1/5"),
    ("PMOCO bud, front range", joint, "budR-sc-t160000", "sel", "20.2%", "0.982", "16.5 / 13.3", "5/5"),
    ("PMOCO pen, front range", joint, "penR-sc-t160000", "sel", "20.6%", "0.982", "16.0 / 13.3", "5/5"),
    ("PMOCO bud, front range, 30k-step fine-tune", ft_bud, "budR-ft-t30000", "sel", "18.8%", "0.979", "17.7 / 14.6", "4/5"),
    ("PMOCO pen, front range, 30k-step fine-tune", ft_pen, "penR-ft-t30000", "sel", "19.2%", "0.981", "16.9 / 14.1", "5/5"),
    ("Ours tchI, PMOCO's law", ours4, "pm-tchI-t15000", "sel", "30.3%", "0.990", "11.6 / 11.0", "5/5"),
    ("Ours bud, PMOCO's law, budgets on [0, U2]", ours4, "pm-bud-t15000", "sel", "13.9%", "0.974", "20.5 / 13.9", "1/5 (r2: 5/5)"),
    ("Ours bud, PMOCO's law, front range", ours5, "pm-budR-t15000", "sel", "24.3%", "0.986", "14.8 / 11.0", "5/5"),
]
c = Check("Table 9 (PMOCO on its own knapsack benchmark)")
for label, res, arm, view, p_uns, p_hv, p_reg, p_beat in ROWS:
    vs = seeds(res, arm, view); o = res["oracle_ws"]; lab = f"{label}, {view}"
    c.add(f"{lab}: unsupported recall", p_uns, mean(vs, "uns"), "{:.1f}%")
    c.add(f"{lab}: HV ratio", p_hv, mean(vs, "hv_ratio", 1.0), "{:.3f}")
    c.add(f"{lab}: worst r1 / r2", p_reg, (mean(vs, "r1_anc_max"), mean(vs, "r2_anc_max")))
    if p_beat is not None: c.add(f"{lab}: beat both directions", p_beat, beat(vs, o, with_r2="r2" in p_beat))

vs = seeds(early, "orig", "sel")
c.add("caption: published model, sel, earlier evaluation: unsupported recall", "9.8%", mean(vs, "uns"), "{:.1f}%")
c.add("caption: published model, sel, earlier evaluation: HV ratio", "0.964", mean(vs, "hv_ratio", 1.0), "{:.3f}")
c.add("caption: published model, sel, earlier evaluation: worst r1 / r2", "21.3 / 18.1", (mean(vs, "r1_anc_max"), mean(vs, "r2_anc_max")))
sys.exit(c.done())
