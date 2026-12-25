"""Appendix G.1, first part: the 10k-step (n = 100) and 5k-step (n = 200) fine-tunes and zero-shot transfer.

In-text numbers regenerated (the paragraphs before "Longer fine-tunes, denser conditions, and capacity"):
  - n = 100, sel view: "the budget loss beats the exact sweep in both directions on 5 of 5 seeds and tchI on 3 of 5,
    while the control beats it on none. Unsupported recall rises from 3.8% for the control to 11-15%"
  - n = 200: "no fine-tuned model beats the sweep ... unsupported recall in the sel view again rises over the
    control's 1.9%, about fourfold for tchI (7.4%) and 2.7-fold for budgets (5.2%)"
  - "they return only 5 to 10 answers within 5% of an end of the front, where 12% of the Pareto values lie. PMOCO's
    own loss returns 46 there"
  - "The fine-tuned models' worst budget lies at 97-98% of the range, the sweep's at 90%"
  - the diagnostic computed after the run: "tchI's sel view at n = 200 ... scores 5.3/5.7%, against 8.6/8.5% for the
    sweep and 11.9/11.9% for the control" (worst regret over budgets in the first 95% of each range)
  - "(tchI, sel: 18.5/18.6% after 2k steps, 14.4/12.4% after 5k)"
  - zero-shot: the KP50-trained tchI models "beat PMOCO's published KP100 model in its own greedy protocol in both
    directions on all 5 seeds. At n = 200 ... they collapse (HV ratio 0.65-0.84)"

Reads
    results/knapsack_100_200/round08/ev8_pm100_ft_t10000.json, ev8_pm200_ft_t{2000,5000}.json   fine-tunes
    results/knapsack_100_200/round08/ev8_pm{100,200}_orig.json    PMOCO's published models; exact sweep (`oracle_ws`)
    results/knapsack_100_200/round08/ev8_pm{100,200}_zs.json      KP50-trained models applied zero-shot
    data/kp/kp200_fronts.json                                     the exact fronts
Recall, worst regrets, hypervolume ratios and seed counts come from the per-seed `summary` blocks of the files (means
over the 40 instances), as in Table 13. The end diagnostics are computed here from the stored sel answers of the
5k-step models at n = 200 (101 answers per instance, repeats counted), means over instances and seeds:
  answers within 5% of an end = answers whose z1 (z1 end) or z2 (z2 end) lies in the top 5% of the front's range;
  position of the worst budget = where on the budget axis, as a fraction of the front's range, the largest regret sits;
  first 95% = worst regret over the budgets below 95% of the range (function `diag` of tables/summarise/summarise09.py).

    python tables/text_appG1_kp100_kp200.py [--results DIR] [--json FILE]
Needs torch to be installed, because summarise09.py imports src/kp/kp_learn.py.
"""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "summarise")]
from _check import Check, options, load
import summarise09 as S9
S9.RES = options()[0]
EXP, RND = "knapsack_100_200", "round08"


def cell(s): return dict(uns=100 * s["uns_recall"], r1=100 * s["r1_anc_max"], r2=100 * s["r2_anc_max"], hv=s["hv_ratio"])
def beats(v, sw): return v["r1"] < sw["r1"] and v["r2"] < sw["r2"]
def mean(vs, k): return float(np.mean([v[k] for v in vs]))


def per_seed(summary, group, view):
    pat = re.compile(rf"{re.escape(group)}-t\d+_s\d+_{view}$")
    return [cell(v) for k, v in summary.items() if pat.match(k)]


def end_stats(P, F):
    """One instance: position of the budget with the worst r1 / r2 (fraction of the range), and the number of
    answers (repeats counted) within 5% of the z1 end / z2 end."""
    lo, hi = P.min(0), P.max(0); rg = hi - lo; F = np.array(F, float).reshape(-1, 2)
    E = np.vstack([F, P[P[:, 0].argmax()][None], P[P[:, 1].argmax()][None]])              # anchored, as everywhere
    r1 = (P[:, 0] - S9.best_given(E, P, 0, 1)) / rg[0]; r2 = (P[:, 1] - S9.best_given(E, P, 1, 0)) / rg[1]
    pos = (F - lo) / rg
    return [(P[r1.argmax(), 1] - lo[1]) / rg[1], (P[r2.argmax(), 0] - lo[0]) / rg[0], (pos[:, 0] >= 0.95).sum(), (pos[:, 1] >= 0.95).sum()]


c = Check("Appendix G.1: fine-tunes at 100 and 200 items (10k / 5k steps) and zero-shot transfer")

# ---------------------------------------------------------------- n = 100, sel view
o100 = load(EXP, RND, "ev8_pm100_orig.json")["summary"]; f100 = load(EXP, RND, "ev8_pm100_ft_t10000.json")["summary"]; sw = cell(o100["oracle_ws"])
S = {g: per_seed(f100, g, "sel") for g in ("tch-ft", "tchI-ft", "budR-ft")}
nb = {g: sum(beats(v, sw) for v in S[g]) for g in S}
c.add("n=100, sel: budget loss, seeds beating the sweep", "5 of 5", f"{nb['budR-ft']} of {len(S['budR-ft'])}")
c.add("n=100, sel: tchI, seeds beating the sweep", "3 of 5", f"{nb['tchI-ft']} of {len(S['tchI-ft'])}")
c.add("n=100, sel: control, seeds beating the sweep", "none", "none" if nb["tch-ft"] == 0 else str(nb["tch-ft"]))
c.add("n=100, sel: unsupported recall, control", "3.8%", mean(S["tch-ft"], "uns"), "{:.1f}%")
u = sorted([mean(S["budR-ft"], "uns"), mean(S["tchI-ft"], "uns")])
c.add("n=100, sel: unsupported recall, budgets to tchI", "11–15%", f"{u[0]:.0f}–{u[1]:.0f}%", note=f"unrounded {u[0]:.4g} and {u[1]:.4g}")

# ---------------------------------------------------------------- n = 200, sel view
o200 = load(EXP, RND, "ev8_pm200_orig.json")["summary"]; f200 = load(EXP, RND, "ev8_pm200_ft_t5000.json"); sw = cell(o200["oracle_ws"])
S = {g: per_seed(f200["summary"], g, "sel") for g in ("tch-ft", "tchI-ft", "budR-ft")}
arch = [beats(v, sw) for v in per_seed(f200["summary"], "tch-ft", "arch")]
c.add("n=200, sel: fine-tuned models (control, tchI, budgets) with a seed that beats the sweep", "no",
      "no" if sum(beats(v, sw) for g in S for v in S[g]) == 0 else "some", note=f"the control's archive beats it on {sum(arch)}/{len(arch)} seeds (Table 13)")
uc, ut, ub = (mean(S[g], "uns") for g in ("tch-ft", "tchI-ft", "budR-ft"))
c.add("n=200, sel: unsupported recall, control", "1.9%", uc, "{:.1f}%")
c.add("n=200, sel: unsupported recall, tchI", "7.4%", ut, "{:.1f}%")
c.add("n=200, sel: unsupported recall, tchI / control", "fourfold", {4: "fourfold"}.get(round(ut / uc), f"{ut / uc:.1f}-fold"), note=f"ratio {ut / uc:.2f}")
c.add("n=200, sel: unsupported recall, budgets", "5.2%", ub, "{:.1f}%")
c.add("n=200, sel: unsupported recall, budgets / control", "2.7-fold", ub / uc, "{:.1f}-fold", note=f"{ub:.3f}% / {uc:.3f}%")

# ---------------------------------------------------------------- where the 5k-step models lose: the ends of the front
P, SUP = S9.fronts("200"); fs = S9.sweep("200")
E = {}
for name, A in f200["answers"].items():
    E.setdefault(name.split("-ft")[0], []).append(np.mean([end_stats(p, f) for p, f in zip(P, A["sel"])], 0))
E = {g: np.mean(v, 0) for g, v in E.items()}                                             # means over seeds
ES = np.mean([end_stats(p, p[s]) for p, s in zip(P, SUP)], 0)                            # the exact sweep
cnt = [E[g][k] for g in ("tchI", "budR") for k in (2, 3)]
c.add("n=200, tchI and budgets: answers within 5% of an end (range over the two losses and the two ends)", "5 to 10", f"{min(cnt):.0f} to {max(cnt):.0f}",
      note=f"z1 end / z2 end: tchI {E['tchI'][2]:.1f} / {E['tchI'][3]:.1f}, budgets {E['budR'][2]:.1f} / {E['budR'][3]:.1f}; "
           f"without the budgets' z1 end: {min(cnt[0], cnt[1], cnt[3]):.0f} to {max(cnt[0], cnt[1], cnt[3]):.0f}")
for k, end in ((0, "z1"), (1, "z2")):
    c.add(f"n=200: share of the Pareto values within 5% of the {end} end", "12%", 100 * fs[f"e{k + 1}"] / fs["npar"], "{:.0f}%")
    c.add(f"n=200, control: answers within 5% of the {end} end", "46", E["tch"][2 + k], "{:.0f}")
pos = [100 * E[g][k] for g in ("tchI", "budR") for k in (0, 1)]
c.add("n=200, tchI and budgets: position of the worst budget (% of the range)", "97–98%", f"{min(pos):.0f}–{max(pos):.0f}%",
      note=f"r1 / r2: tchI {pos[0]:.1f} / {pos[1]:.1f}, budgets {pos[2]:.1f} / {pos[3]:.1f}")
ps = sorted(f"{100 * ES[k]:.0f}" for k in (0, 1))
c.add("n=200, exact sweep: position of the worst budget (% of the range)", "90%", ps[0] + "%" if ps[0] == ps[1] else f"{ps[0]}–{ps[1]}%",
      note=f"r1 / r2: {100 * ES[0]:.2f} / {100 * ES[1]:.2f}, mean {50 * (ES[0] + ES[1]):.2f}")

# ---------------------------------------------------------------- first 95% of the range, on the same answers
G = S9.load_eval("ev8_pm200_ft_t5000.json", "200", views=("sel",), rnd=RND)
I = {k[0]: S9.agg(vs, fs) for k, vs in G.items()}
c.add("n=200, first 95% of the range: tchI, sel", "5.3/5.7", f"{I['tchI-ft']['i1']:.1f}/{I['tchI-ft']['i2']:.1f}",
      note=f"unrounded {I['tchI-ft']['i1']:.4g}/{I['tchI-ft']['i2']:.4g}")
c.add("n=200, first 95% of the range: exact sweep", "8.6/8.5", f"{fs['i1']:.1f}/{fs['i2']:.1f}", note=f"unrounded {fs['i1']:.4g}/{fs['i2']:.4g}")
c.add("n=200, first 95% of the range: control, sel", "11.9/11.9", f"{I['tch-ft']['i1']:.1f}/{I['tch-ft']['i2']:.1f}",
      note=f"unrounded {I['tch-ft']['i1']:.4g}/{I['tch-ft']['i2']:.4g}")

# ---------------------------------------------------------------- the end losses shrink with training
for t, paper in ((2000, "18.5/18.6"), (5000, "14.4/12.4")):
    vs = per_seed(load(EXP, RND, f"ev8_pm200_ft_t{t}.json")["summary"], "tchI-ft", "sel")
    c.add(f"n=200, tchI sel: worst r1 / r2 after {t // 1000}k steps", paper, f"{mean(vs, 'r1'):.1f}/{mean(vs, 'r2'):.1f}",
          note=f"unrounded {mean(vs, 'r1'):.4g}/{mean(vs, 'r2'):.4g}")

# ---------------------------------------------------------------- zero-shot transfer of the KP50-trained tchI models
pg = cell(o100["orig_greedy"]); zs = per_seed(load(EXP, RND, "ev8_pm100_zs.json")["summary"], "tchI-sc", "greedy")
c.add("n=100, zero-shot tchI (greedy): seeds beating PMOCO's published KP100 model (greedy) in both directions", "all 5",
      ("all " if sum(beats(v, pg) for v in zs) == len(zs) else f"{sum(beats(v, pg) for v in zs)} of ") + str(len(zs)))
hv = [v["hv"] for v in per_seed(load(EXP, RND, "ev8_pm200_zs.json")["summary"], "tchI-sc", "greedy")]
c.add("n=200, zero-shot tchI (greedy): hypervolume ratio, range over seeds", "0.65–0.84", f"{min(hv):.2f}–{max(hv):.2f}",
      note="per seed " + " ".join(f"{h:.3f}" for h in hv))
sys.exit(c.done())
