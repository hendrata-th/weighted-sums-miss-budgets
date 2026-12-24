"""In-text numbers of Section 7.3, paragraphs "Our model." and "A published solver: PMOCO.".

The sentences on the matched control ("Is it the reference point or the rescaling? ...", the 30k-step fine-tunes
with PMOCO's loss and ours from the two reference points) are checked with Appendix F.5, and "only 23% of those
conditions land on the front" with Lemma 20 (Section 6); neither is repeated here. The 62.7% hypervolume gap is a
number of Charkhgard et al. [2025], not of this paper.

Reads
    results/knapsack_own_model/round02/ev_kp_*.json                   our model on our instance law (Table 8)
    results/knapsack_pmoco_kp50/round06/ev_pm6_parity.json            PMOCO from scratch, 5 seeds per arm (Table 9)
    results/knapsack_pmoco_kp50/round04/ev_pm4_sc_bud_t160000.json    PMOCO bud, budgets on [0, U2], 3 seeds
    results/knapsack_pmoco_kp50/round05/ev_pm5_B_pRft_{bud,pen}_t30000.json   30k-step fine-tunes over the front range
    results/knapsack_pmoco_kp50/round08/ev8_kpm_r4.json               our model on PMOCO's law, budgets on [0, U2]

Statements made in words are compared as words: 'every seed' is printed when the count equals the number of seeds,
'triples' when the ratio rounds to 3, 'more than doubles' when the ratio exceeds 2 in both views, and so on (the
note of each line gives the number behind it). Rounding as Python formats.

    python tables/text_sec7_3_knapsack.py [--results DIR] [--json FILE]
"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, options

RES = options()[0]


def pool(rows, k):
    """One method over the instances: recall from the summed hit counts, the other scores averaged over instances."""
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1), sup=sum(r[k]["hit_sup"] for r in rows) / max(n - nu, 1), n=n, n_uns=nu)
    for m in ("hv_ratio", "r1_anc_max", "r2_anc_max"): out[m] = float(np.mean([r[k][m] for r in rows]))
    return out


def load_eval(*parts):
    """Pool every method of one evaluation; a pattern matching several files (one instance size each) is concatenated."""
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, *parts))): rows += json.load(open(f))["rows"]
    return {k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)}


def seeds(res, name, view):
    return [res[k] for k in sorted(res) if re.fullmatch(re.escape(name) + r"(_s\d+)?_" + view, k)]


def mean(vs, m, scale=100.0): return scale * float(np.mean([v[m] for v in vs]))


def wins(vs, o, d="both"):
    if d == "both": return sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in vs)
    return sum(v[d + "_anc_max"] < o[d + "_anc_max"] for v in vs)


def every(k, n, what="seed"): return f"every {what}" if k == n else f"{k} of {n}"


c = Check("Section 7.3 in-text numbers (knapsack: our model, and PMOCO on KP50)")

# ---------------------------------------------------------------- "Our model."
own = load_eval("knapsack_own_model", "round02", "ev_kp_*.json"); o = own["oracle_ws"]
for mode in ("bud", "pen"):
    s = seeds(own, mode, "sel")
    c.add(f"our model: {mode} per condition beats the sweep in both directions", "every seed", every(wins(s, o), len(s)))
s = seeds(own, "ws", "sel")
c.add("our model: ws per condition loses in r1", "every seed", every(len(s) - wins(s, o, "r1"), len(s)))
c.add("our model: ws per condition loses in r2", "every seed", every(len(s) - wins(s, o, "r2"), len(s)))
arch = [v for mode in ("ws", "tch", "tchI", "bud", "pen") for v in seeds(own, mode, "arch")]
c.add("our model: archives beating the sweep in both directions", "every archive", every(wins(arch, o), len(arch), "archive"),
      note=f"{wins(arch, o)} of {len(arch)} (mode, seed) archives")
ratio = mean(seeds(own, "tchI", "sel"), "uns") / mean(seeds(own, "tch", "sel"), "uns")
c.add("our model: tchI against tch, per-condition unsupported recall", "triples", "triples" if round(ratio) == 3 else f"x{ratio:.1f}",
      note=f"ratio {ratio:.2f}")
c.add("our model: ws archive, unsupported recall", "53%", mean(seeds(own, "ws", "arch"), "uns"), "{:.0f}%")
ba = sorted(mean(seeds(own, mode, "arch"), "uns") for mode in ("bud", "pen"))
c.add("our model: budget archives (pen, bud), unsupported recall", "67–69%", f"{ba[0]:.0f}–{ba[1]:.0f}%")

# ---------------------------------------------------------------- "A published solver: PMOCO."
pm = load_eval("knapsack_pmoco_kp50", "round06", "ev_pm6_parity.json"); o = pm["oracle_ws"]
c.add("KP50: share of unsupported Pareto points", "78%", 100 * o["n_uns"] / o["n"], "{:.0f}%")
c.add("KP50: exact sweep r1/r2", "18.5/20.1%", f"{100 * o['r1_anc_max']:.1f}/{100 * o['r2_anc_max']:.1f}%")
c.add("KP50: exact sweep HV", "0.973", o["hv_ratio"], "{:.3f}")
tch_s, tch_g = seeds(pm, "tch-sc-t160000", "sel"), seeds(pm, "tch-sc-t160000", "greedy")
tchI_s, tchI_g = seeds(pm, "tchI-sc-t160000", "sel"), seeds(pm, "tchI-sc-t160000", "greedy")
bud_s, bud_g = seeds(pm, "budR-sc-t160000", "sel"), seeds(pm, "budR-sc-t160000", "greedy")
c.add("control (tch from scratch), sel: seeds beating the sweep in both directions", "4 of 5", f"{wins(tch_s, o)} of {len(tch_s)}")
c.add("control, sel: worst r1/r2", "18.4/17.6%", f"{mean(tch_s, 'r1_anc_max'):.1f}/{mean(tch_s, 'r2_anc_max'):.1f}%")
c.add("control, sel: margin to the sweep in r1 (points)", "0.1", 100 * o["r1_anc_max"] - mean(tch_s, "r1_anc_max"), "{:.1f}",
      note="the difference of the two rounded values, 18.5 - 18.4, is 0.1")
c.add("control, greedy: seeds beating the sweep in both directions", "0 of 5", f"{wins(tch_g, o)} of {len(tch_g)}")
rg = mean(tchI_g, "uns") / mean(tch_g, "uns"); rs = mean(tchI_s, "uns") / mean(tch_s, "uns")
c.add("tchI against the control: unsupported recall", "more than doubles", "more than doubles" if min(rg, rs) > 2 else f"x{min(rg, rs):.2f}",
      note=f"ratio {rg:.2f} greedy, {rs:.2f} sel")
hg = mean(tchI_g, "hv_ratio", 1.0)
c.add("tchI: hypervolume against the exact sweep's", "above", "above" if hg > o["hv_ratio"] else "not above",
      note=f"greedy {hg:.3f}, sel {mean(tchI_s, 'hv_ratio', 1.0):.3f}, sweep {o['hv_ratio']:.3f}")
c.add("tchI, greedy: seeds beating the sweep in both directions", "5 of 5", f"{wins(tchI_g, o)} of {len(tchI_g)}")
c.add("tchI, sel: worst r1/r2", "13.3/13.9%", f"{mean(tchI_s, 'r1_anc_max'):.1f}/{mean(tchI_s, 'r2_anc_max'):.1f}%")

unit = load_eval("knapsack_pmoco_kp50", "round04", "ev_pm4_sc_bud_t160000.json")
ours = load_eval("knapsack_pmoco_kp50", "round08", "ev8_kpm_r4.json")
u_pm, u_own = seeds(unit, "bud-sc-t160000", "sel"), seeds(ours, "pm-bud-t15000", "sel")
r2w = wins(u_pm, unit["oracle_ws"], "r2") + wins(u_own, ours["oracle_ws"], "r2")
both = wins(u_pm, unit["oracle_ws"]) + wins(u_own, ours["oracle_ws"]); runs = len(u_pm) + len(u_own)
c.add("budgets on [0, U2] (PMOCO 3 seeds + our model 5 seeds), sel: runs beating the sweep in r2", "every run", every(r2w, runs, "run"))
c.add("budgets on [0, U2], sel: runs beating the sweep in both directions", "1 of 8", f"{both} of {runs}",
      note=f"PMOCO {wins(u_pm, unit['oracle_ws'])}/{len(u_pm)}, our model {wins(u_own, ours['oracle_ws'])}/{len(u_own)}")
c.add("budgets over the front range, from scratch, sel: seeds beating the sweep in both directions", "5 of 5", f"{wins(bud_s, o)} of {len(bud_s)}")
c.add("budgets on [0, U2], from scratch, sel: the same count before the change", "0 of 3", f"{wins(u_pm, unit['oracle_ws'])} of {len(u_pm)}")
for mode, paper in (("bud", "4 of 5"), ("pen", "5 of 5")):
    ft = load_eval("knapsack_pmoco_kp50", "round05", f"ev_pm5_B_pRft_{mode}_t30000.json"); s = seeds(ft, f"{mode}R-ft-t30000", "sel")
    c.add(f"30k-step fine-tune of the published model, {mode} over the front range, sel: seeds beating both", paper, f"{wins(s, ft['oracle_ws'])} of {len(s)}")
c.add("tchI against budgets (front range), sel: difference in r1 (points; 'about 3')", "3", mean(bud_s, "r1_anc_max") - mean(tchI_s, "r1_anc_max"), "{:.0f}")
c.add("greedy protocol: tchI seeds beating the sweep in both directions", "5 of 5", f"{wins(tchI_g, o)} of {len(tchI_g)}")
pen_g = seeds(pm, "penR-sc-t160000", "greedy")
c.add("greedy protocol: budget (bud, front range) seeds beating the sweep in both directions", "1 of 5", f"{wins(bud_g, o)} of {len(bud_g)}",
      note=f"pen over the front range: {wins(pen_g, o)} of {len(pen_g)}")
sys.exit(c.done())
