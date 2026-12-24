"""Appendix G.1, the end test and the pooled answers (computed after the run from the stored answers).

In-text numbers regenerated, sel view:
  "The end is the limit at n = 200" paragraph:
    - "For the 5k-step budget models this jump is the worst r1 on 84-88% of instances" (the three condition sets)
    - "the worst regret ranks with the shortfall at the end (Spearman 0.74 and 0.73 ...)"
    - "After 30k steps tchI's worst r1 falls from 14.3 to 9.9% ... 1 of 3 seeds, and the budget loss on none"
    - "The budget models now reach the end (shortfall 0.1% of the range), but on 93% of instances their worst budget
      still lies in the last 5% of the range"
    - "The same re-scoring changed the 5k-step models by under 2 points"
    - "Scored with end-packed conditions, the same 30k-step models beat the sweep on 3 of 3 seeds (budgets) and 2 of 3
      (tchI)"; "Over the first 95% of the range, tchI's 30k-step regret is 4.2/3.7%, against 8.6/8.5% for the sweep"
    - "NHDE-P's returned set (3.7/4.3%) ...; our best archive is the budget loss's (6.3/5.5%), ... 3 of 3 seeds"
    - "At n = 100, after 30k steps, tchI beats the sweep on 4 of 5 seeds, its end-packed variant on 5 of 5, and the
      control on none"
  "More conditions rescue a far reference" paragraph:
    - "the front covers a Tchebycheff window of 12% of the weights at n = 100 and 14% at n = 200. So only about 12 to
      14 of 101 conditions land inside it, and about twice as many of 201"
    - "we also pooled the sel answers of the 30k-step tchI and control models, 202 answers from two models. The pool
      scores 7.8/7.3% at n = 200 and 8.3/9.2% at n = 100 and beats the sweep on 3 of 3 pairs at both sizes. Its r1 is
      the lowest of any sel result we have at either size; at n = 200 the budget loss scored with end-packed
      conditions is lower in r2 (6.7%)"

Definitions (one instance, one model; P = exact front, both objectives maximised; the answers are anchored with the
front's two end points, as everywhere):
  jump J1   = if the answers stop short of the z2 end, every budget beyond the last answer is served only by the
              anchor, so the worst r1 is at least the largest (z1 - z1 of the anchor) / range over the Pareto values
              beyond the last answer; "the jump is the worst r1" when the two are equal
  shortfall = distance between the largest z2 among the answers and the z2 end, as a fraction of the z2 range
  position  = where the worst budget sits; "in the last 5%" = within 5% of the range from the z2 end
  window    = with reference point 0 the Tchebycheff optimum for weight l lies where l z1 = (1 - l) z2, i.e. at
              l = z2 / (z1 + z2); the front's two end points give the interval of weights that land inside the front
  pool      = union of the sel answers of seed s of tchI and seed s of the control (seeds paired in order)

Reads
    results/knapsack_100_200/round09/ev9_r8_{200,100}_{u101,a101,u201}.json    round-8 models (5k / 10k steps) re-scored
    results/knapsack_100_200/round09/ev9_p9_{200,100}_t30000_{u101,a101}.json  30k-step models
    results/knapsack_100_200/round09/ev9_p9_200_t{5000,10000,20000}_u101.json  earlier checkpoints (Spearman; "lowest r1")
    results/knapsack_100_200/round09/ev9_p9_{200,100}_t*_a101.json             earlier checkpoints ("lowest r1" only)
    results/published_solvers/round08/pub8_nhde_kp200.json                     NHDE-P's returned set (its `summary`)
    data/kp/kp{100,200}_fronts.json                                            the exact fronts
The stored answers are float64 objective values recomputed from the chosen items, so they need no matching to the
front. Per-seed regrets, shortfalls and seed counts use the functions of tables/summarise/summarise09.py.

    python tables/text_appG1_end_test.py [--results DIR] [--json FILE] [--full]
--full also prints the complete tables behind these numbers (every model group and condition set, both directions,
and all pooled combinations), and the same statistics on round 8's own evaluation files
(results/knapsack_100_200/round08/ev8_pm{200,100}_ft_t*.json).
Needs scipy (Spearman) and torch (summarise09.py imports src/kp/kp_learn.py).
"""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "summarise")]
from _check import Check, options, load
import summarise09 as S9
S9.RES = options()[0]
FULL = "--full" in sys.argv


def profile(P, A):
    """Worst r1, r2 and where each worst budget sits (fraction of the range from the end that the budget approaches)."""
    lo = P.min(0); hi = P.max(0); rg = hi - lo
    E = np.vstack([A.reshape(-1, 2), P[P[:, 0].argmax()][None], P[P[:, 1].argmax()][None]])
    st = np.minimum(1, (P[:, 0] - S9.best_given(E, P, 0, 1)) / rg[0]); dm = np.minimum(1, (P[:, 1] - S9.best_given(E, P, 1, 0)) / rg[1])
    i1 = st.argmax(); i2 = dm.argmax()
    pos1 = (hi[1] - P[i1, 1]) / rg[1]   # 0 = at the z2 end
    pos2 = (hi[0] - P[i2, 0]) / rg[0]   # 0 = at the z1 end
    return st.max(), dm.max(), pos1, pos2


def endbound(P, A):
    """Shortfall of the answers at the z2 end / z1 end, and the jump from the anchor beyond the last answer."""
    lo = P.min(0); hi = P.max(0); rg = hi - lo
    A = A.reshape(-1, 2)
    m2 = A[:, 1].max(); m1 = A[:, 0].max()
    s1 = max(0.0, (hi[1] - m2) / rg[1]); s2 = max(0.0, (hi[0] - m1) / rg[0])
    a1 = P[P[:, 1].argmax(), 0]; a2 = P[P[:, 0].argmax(), 1]
    sel = P[:, 1] > m2 + 1e-9; J1 = ((P[sel, 0] - a1) / rg[0]).max() if sel.any() else 0.0
    sel = P[:, 0] > m1 + 1e-9; J2 = ((P[sel, 1] - a2) / rg[1]).max() if sel.any() else 0.0
    return s1, s2, min(1, J1), min(1, J2)


def score(n, answers_list):
    """Per instance: worst r1, r2, shortfalls s1, s2, jumps J1, J2, positions of the worst budgets."""
    P = S9.fronts(n)[0]; out = []
    for i in range(len(P)):
        A = np.array(answers_list[i], float).reshape(-1, 2)
        R1, R2, p1, p2 = profile(P[i], A); s1, s2, J1, J2 = endbound(P[i], A)
        assert J1 <= R1 + 1e-9 and J2 <= R2 + 1e-9
        out.append((R1, R2, s1, s2, J1, J2, p1, p2))
    return np.array(out)


def group_stats(O):
    """Pooled over seeds x instances, in %: means, share of runs with worst = jump, share with the worst in the last 5%."""
    m = 100 * O.mean(0)
    return dict(r1=m[0], r2=m[1], s1=m[2], s2=m[3], J1=m[4], J2=m[5], n=len(O),
                eq1=100 * np.mean(np.abs(O[:, 0] - O[:, 4]) < 1e-9), eq2=100 * np.mean(np.abs(O[:, 1] - O[:, 5]) < 1e-9),
                end1=100 * np.mean(O[:, 6] < 0.05), end2=100 * np.mean(O[:, 7] < 0.05))


c = Check("Appendix G.1: the end test, the weight window and the pooled answers")
EXP, RND = "knapsack_100_200", "round09"
FILES = {("200", "r8 5k", "u101"): "ev9_r8_200_u101.json", ("200", "r8 5k", "u201"): "ev9_r8_200_u201.json", ("200", "r8 5k", "a101"): "ev9_r8_200_a101.json",
         ("200", "30k", "u101"): "ev9_p9_200_t30000_u101.json", ("200", "30k", "a101"): "ev9_p9_200_t30000_a101.json",
         ("100", "r8 10k", "u101"): "ev9_r8_100_u101.json", ("100", "r8 10k", "u201"): "ev9_r8_100_u201.json",
         ("100", "30k", "u101"): "ev9_p9_100_t30000_u101.json", ("100", "30k", "a101"): "ev9_p9_100_t30000_a101.json"}
D = {k: load(EXP, RND, f)["answers"] for k, f in FILES.items()}

# ---------------------------------------------------------------- 1. the weight window from reference 0
WIN = {}
for n in ("100", "200"):
    w = []
    for P in S9.fronts(n)[0]:
        e2 = P[P[:, 0].argmax()]; e1 = P[P[:, 1].argmax()]
        w.append(abs(e1[1] / e1.sum() - e2[1] / e2.sum()))
    WIN[n] = np.array(w)
    c.add(f"n={n}: share of the weights inside the front (reference 0)", {"100": "12%", "200": "14%"}[n], 100 * WIN[n].mean(), "{:.0f}%")
c.add("conditions inside the window, of 101 (n = 100 to n = 200)", "12 to 14", f"{101 * WIN['100'].mean():.0f} to {101 * WIN['200'].mean():.0f}")
ratio = [201 * WIN[n].mean() / (101 * WIN[n].mean()) for n in ("100", "200")]
c.add("conditions inside the window, of 201, as a multiple of those of 101", "twice", "twice" if all(round(r) == 2 for r in ratio) else f"{ratio[0]:.1f} times",
      note=f"{201 * WIN['100'].mean():.0f} and {201 * WIN['200'].mean():.0f} of 201")

# ---------------------------------------------------------------- 2. the end test, per model group
groups = {}
for (n, t, sp), ans in D.items():
    for name, Av in ans.items():
        groups.setdefault((n, t, sp, name.split("-ft")[0]), []).append(score(n, Av["sel"]))
GS = {k: group_stats(np.vstack(v)) for k, v in groups.items()}
eq = [GS[("200", "r8 5k", sp, "budR")]["eq1"] for sp in ("u101", "a101", "u201")]
c.add("n=200, 5k-step budget models: instances where the jump is the worst r1 (three condition sets)", "84–88%",
      f"{min(eq):.0f}–{max(eq):.0f}%", note="u101 / a101 / u201: " + " / ".join(f"{x:.1f}%" for x in eq))
g = GS[("200", "30k", "u101", "budR")]
c.add("n=200, 30k-step budget models: shortfall at the end (% of the range)", "0.1%", g["s1"], "{:.1f}%")
c.add("n=200, 30k-step budget models: instances with the worst budget in the last 5% of the range", "93%", g["end1"], "{:.0f}%")

# Spearman over every tchI / tchIe / budR / budRe seed and checkpoint at n = 200 (sel, 101 uniform conditions), as the summariser
sw = S9.sweep("200"); per = []; CURVE = {}
for t in (5000, 10000, 20000, 30000):
    for key, vs in S9.load_eval(f"ev9_p9_200_t{t}_u101.json", "200", views=("sel",)).items():
        CURVE[(key[0], t)] = S9.agg(vs, sw)
        if not key[0].startswith("tch-"): per += vs
R8 = S9.load_eval("ev9_r8_200_u101.json", "200", views=("sel",))
per += [v for key, vs in R8.items() if key[0] in ("tchI-ft", "budR-ft") for v in vs]
from scipy.stats import spearmanr
rho1 = spearmanr([v["r1"] for v in per], [v["s2"] for v in per])[0]; rho2 = spearmanr([v["r2"] for v in per], [v["s1"] for v in per])[0]
c.add("Spearman(worst r1, shortfall at the z2 end) / (worst r2, shortfall at the z1 end)", "0.74 and 0.73", f"{rho1:.2f} and {rho2:.2f}",
      note=f"{len(per)} seed-checkpoints")
c.add("n=200, tchI sel, 101 uniform: worst r1 after 5k -> 30k steps", "14.3 to 9.9", f"{CURVE[('tchI-ftL', 5000)]['r1']:.1f} to {CURVE[('tchI-ftL', 30000)]['r1']:.1f}")
c.add("n=200, 30k steps, sel, 101 uniform: seeds beating the sweep, tchI", "1 of 3", f"{CURVE[('tchI-ftL', 30000)]['nb']} of {CURVE[('tchI-ftL', 30000)]['ns']}")
c.add("n=200, 30k steps, sel, 101 uniform: seeds beating the sweep, budgets", "none", "none" if CURVE[("budR-ftL", 30000)]["nb"] == 0 else str(CURVE[("budR-ftL", 30000)]["nb"]))
RA = S9.load_eval("ev9_r8_200_a101.json", "200", views=("sel",))
ch = max(abs(S9.agg(R8[k], sw)[r] - S9.agg(RA[k], sw)[r]) for k in R8 if k[0] in ("tchI-ft", "budR-ft") for r in ("r1", "r2"))
c.add("n=200, 5k-step tchI and budget models: change under end-packed scoring (points)", "under 2", "under 2" if ch < 2 else f"{ch:.2f}",
      note=f"largest change {ch:.2f}")
EP = {k[0]: S9.agg(vs, sw) for k, vs in S9.load_eval("ev9_p9_200_t30000_a101.json", "200", views=("sel",)).items()}
c.add("n=200, 30k steps, sel, end-packed conditions: seeds beating the sweep, budgets", "3 of 3", f"{EP['budR-ftL']['nb']} of {EP['budR-ftL']['ns']}")
c.add("n=200, 30k steps, sel, end-packed conditions: seeds beating the sweep, tchI", "2 of 3", f"{EP['tchI-ftL']['nb']} of {EP['tchI-ftL']['ns']}")
t = CURVE[("tchI-ftL", 30000)]
c.add("n=200, first 95% of the range: tchI (30k steps, sel)", "4.2/3.7", f"{t['i1']:.1f}/{t['i2']:.1f}", note=f"unrounded {t['i1']:.4g}/{t['i2']:.4g}")
c.add("n=200, first 95% of the range: exact sweep", "8.6/8.5", f"{sw['i1']:.1f}/{sw['i2']:.1f}", note=f"unrounded {sw['i1']:.4g}/{sw['i2']:.4g}")
nh = load("published_solvers", "round08", "pub8_nhde_kp200.json")["summary"]["NHDE-P_sel"]
c.add("n=200, NHDE-P's returned set: worst r1 / r2", "3.7/4.3", f"{100 * nh['r1_anc_max']:.1f}/{100 * nh['r2_anc_max']:.1f}",
      note=f"unrounded {100 * nh['r1_anc_max']:.4g}/{100 * nh['r2_anc_max']:.4g}")
AR = {k[0]: S9.agg(vs, sw) for k, vs in S9.load_eval("ev9_p9_200_t30000_u101.json", "200", views=("arch",)).items()}
best = min((g_ for g_ in AR if not g_.startswith("tch-")), key=lambda g_: AR[g_]["r1"] + AR[g_]["r2"])
c.add("n=200, our best 30k-step archive (101 uniform): which loss", "budget", {"budR-ftL": "budget"}.get(best, best))
c.add("n=200, budget loss, arch, 101 uniform: worst r1 / r2", "6.3/5.5", f"{AR['budR-ftL']['r1']:.1f}/{AR['budR-ftL']['r2']:.1f}")
c.add("n=200, budget loss, arch, 101 uniform: seeds beating the sweep", "3 of 3", f"{AR['budR-ftL']['nb']} of {AR['budR-ftL']['ns']}")

H = {k[0]: S9.agg(vs, S9.sweep("100")) for k, vs in S9.load_eval("ev9_p9_100_t30000_u101.json", "100", views=("sel",)).items()}
c.add("n=100, 30k steps, sel, 101 uniform: seeds beating the sweep, tchI", "4 of 5", f"{H['tchI-ftL']['nb']} of {H['tchI-ftL']['ns']}")
c.add("n=100, 30k steps, sel, 101 uniform: seeds beating the sweep, tchI trained on end-packed conditions", "5 of 5", f"{H['tchIe-ftL']['nb']} of {H['tchIe-ftL']['ns']}")
c.add("n=100, 30k steps, sel, 101 uniform: seeds beating the sweep, control", "none", "none" if H["tch-ftL"]["nb"] == 0 else str(H["tch-ftL"]["nb"]))

# ---------------------------------------------------------------- 3. pooled sel answers of two models
def pooled(n, t, armA, armB, spA="u101", spB="u101"):
    """Per pair of seeds: worst r1 / r2 (%) of the union of the sel answers of armA (set spA) and armB (set spB)."""
    a_, b_ = D[(n, t, spA)], D[(n, t, spB)]
    As = sorted(x for x in a_ if x.startswith(armA + "-")); Bs = sorted(x for x in b_ if x.startswith(armB + "-"))
    res = []
    for a, b in zip(As, Bs):
        o = score(n, [list(a_[a]["sel"][i]) + list(b_[b]["sel"][i]) for i in range(len(S9.fronts(n)[0]))])
        res.append((100 * o[:, 0].mean(), 100 * o[:, 1].mean()))
    return np.array(res)


POOL = {}
for n, paper, paper_b in (("200", "7.8/7.3", "3 of 3"), ("100", "8.3/9.2", "3 of 3")):
    res = POOL[n] = pooled(n, "30k", "tchI", "tch"); s_ = S9.sweep(n)
    c.add(f"n={n}: pooled sel answers of tchI and the control (30k steps), worst r1 / r2", paper, f"{res[:, 0].mean():.1f}/{res[:, 1].mean():.1f}",
          note=f"unrounded {res[:, 0].mean():.4g}/{res[:, 1].mean():.4g}")
    c.add(f"n={n}: pairs whose pool beats the sweep in both directions", paper_b,
          f"{sum(r[0] < s_['r1'] and r[1] < s_['r2'] for r in res)} of {len(res)}")

# "Its r1 is the lowest of any sel result we have at either size": every single-model sel result in the round-9 files
SEL = {}                                       # (n, group, step, conditions) -> (r1, r2), means over seeds
for n in ("200", "100"):
    s_ = S9.sweep(n)
    for lab in ("u101", "a101", "u201"):
        G = S9.load_eval(f"ev9_r8_{n}_{lab}.json", n, views=("sel",))
        for k, vs in G.items(): SEL[(n, k[0], k[1], lab)] = (S9.agg(vs, s_)["r1"], S9.agg(vs, s_)["r2"])
    for f in S9.find(f"ev9_p9_{n}_t*_*.json"):
        t, lab = re.findall(r"_t(\d+)_(\w+)\.json", os.path.basename(f))[0]
        for k, vs in S9.load_eval(os.path.basename(f), n, views=("sel",)).items(): SEL[(n, k[0], int(t), lab)] = (S9.agg(vs, s_)["r1"], S9.agg(vs, s_)["r2"])
for n in ("200", "100"):
    last = {k: v for k, v in SEL.items() if k[0] == n and (k[2] == 30000 or "ftL" not in k[1])}       # the checkpoints the paper reports
    kb = min(last, key=lambda k: last[k][0]); ka = min((k for k in SEL if k[0] == n), key=lambda k: SEL[k][0]); p1 = POOL[n][:, 0].mean()
    c.add(f"n={n}: pool's r1 against the lowest sel r1 of a single model, final checkpoints", "lowest", "lowest" if p1 < last[kb][0] else "not lowest",
          note=f"pool {p1:.2f}; best single model {last[kb][0]:.2f} ({kb[1]} t{kb[2]}, {kb[3]})")
    c.add(f"n={n}: pool's r1 against the lowest sel r1 of a single model, every stored checkpoint", "lowest", "lowest" if p1 < SEL[ka][0] else "not lowest",
          note=f"pool {p1:.2f}; best single model {SEL[ka][0]:.2f} ({ka[1]} t{ka[2]}, {ka[3]})")
b = SEL[("200", "budR-ftL", 30000, "a101")]
c.add("n=200: budget loss, end-packed conditions, sel: r2, lower than the pool's", "6.7%", f"{b[1]:.1f}%" if b[1] < POOL["200"][:, 1].mean() else "not lower",
      note=f"pool r2 {POOL['200'][:, 1].mean():.2f}")

# ---------------------------------------------------------------- the complete tables
if FULL:
    print("1. Reference-0 Tchebycheff (control): share of the weight interval [0,1] that lands inside the front")
    for n in ("100", "200"):
        w = WIN[n]; P_ = S9.fronts(n)[0]; lo = np.array([P.min(0) for P in P_]); rg = np.array([P.max(0) - P.min(0) for P in P_]); t = (lo / rg).mean(0)
        print(f"  n={n}: window width mean {w.mean():.3f} (min {w.min():.3f}, max {w.max():.3f}) -> about {101*w.mean():.0f} of 101 uniform conditions, "
              f"{201*w.mean():.0f} of 201; distance of the reference from the front in range units t = {t[0]:.2f}/{t[1]:.2f}, S_max = 2+t1+t2 = {2+t.sum():.1f}")
    print("\n2. sel view, pooled over seeds x 40 instances (%): worst r1 | end bound J1 | runs with r1 = J1 | shortfall s1 | "
          "runs whose worst r1 sits in the last 5% of the range || same for r2")
    for k in sorted(GS, key=lambda k: (int(k[0]), k[1], k[2], k[3])):
        g = GS[k]
        print(f"  n={k[0]} {k[1]:7s} {k[2]} {k[3][:18]:18s} runs {g['n']:3d}  r1 {g['r1']:5.1f} J1 {g['J1']:5.1f} eq {g['eq1']:3.0f}% s1 {g['s1']:4.2f} end {g['end1']:3.0f}% "
              f"|| r2 {g['r2']:5.1f} J2 {g['J2']:5.1f} eq {g['eq2']:3.0f}% s2 {g['s2']:4.2f} end {g['end2']:3.0f}%")
    print("\n3. Offline unions of sel answer sets (worst regret per instance, mean over 40 instances and seeds, as in the summary, %, r1/r2; "
          "beats = seeds beating the sweep both ways)")
    for n, t in (("200", "r8 5k"), ("200", "30k"), ("100", "30k")):
        s_ = S9.sweep(n); names = list(D[(n, t, "u101")])
        rows = [(f"{a}+tch", pooled(n, t, a, "tch")) for a in ("tchI", "budR", "tchIe") if any(x.startswith(a + "-") for x in names)]
        if (n, t, "a101") in D:
            rows += [(f"{a} u101+a101", pooled(n, t, a, a, "u101", "a101")) for a in ("tchI", "budR", "tchIe") if any(x.startswith(a + "-") for x in names)]
        for lab, res in rows:
            bt = sum(1 for r in res if r[0] < s_["r1"] and r[1] < s_["r2"])
            print(f"  n={n} {t:6s} {lab} (202 answers): {res[:,0].mean():5.1f}/{res[:,1].mean():5.1f}  beats {bt}/{len(res)}")
    print("\n4. The same statistics on round 8's own evaluation (per model, means over 40 instances, %; sel and arch views)")
    for n, f in (("200", "ev8_pm200_ft_t5000.json"), ("200", "ev8_pm200_ft_t2000.json"), ("100", "ev8_pm100_ft_t10000.json"), ("100", "ev8_pm100_ft_t5000.json")):
        for name, Av in load(EXP, "round08", f)["answers"].items():
            for v in ("sel", "arch"):
                g = group_stats(score(n, S9.view_answers(Av[v], v)))
                print(f"  n={n} {name[:22]:22s} {v:4s}  r1 {g['r1']:5.1f} J1 {g['J1']:5.1f} eq {g['eq1']:3.0f}% s1 {g['s1']:4.2f} || "
                      f"r2 {g['r2']:5.1f} J2 {g['J2']:5.1f} eq {g['eq2']:3.0f}% s2 {g['s2']:4.2f}")
    print()
sys.exit(c.done())
