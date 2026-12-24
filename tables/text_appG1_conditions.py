"""Appendix G.1 (and one sentence of Appendix F.2): the models of Table 13 re-scored with other evaluation conditions.

In-text numbers regenerated:
  - App. F.2: end-packed conditions c_j = sin^2(pi j / 200) put "13 of the 101 conditions in the first 4% of the range,
    and 13 in the last, against 5 each for uniform spacing"
  - "These evaluations draw fresh samples, so their 101-condition numbers below differ from Table 13 by under half a point"
  - "Re-scored with 201 conditions, the control's sel view improves from 13.4/13.3% to 8.9/9.1% at n = 200 and from
    16.0/15.6% to 11.4/11.7% at n = 100, and beats the sweep on 3 of 3 seeds at both sizes. PMOCO's published KP200
    model improves from 13.0/12.0% to 8.8/9.0% and beats it too. tchI and the budget loss already use every
    condition, and change by under 2 points. In PMOCO's own greedy protocol the published models still lose with
    201 conditions (11.2/11.1% at n = 200, 14.7/16.6% at n = 100)."
  - "With 201 conditions the control reaches both ends exactly, but it is weaker over the first 95% of the range
    (7.0/7.2% against 4.7/4.8% for tchI at the same 5k steps, both with 201 conditions)"
(The weight window of the same paragraph, 12% / 14%, and the pooled answers are in text_appG1_end_test.py.)

Reads
    results/knapsack_100_200/round09/ev9_r8_{200,100}_{u101,u201}.json   the models of Table 13 (5k steps at n = 200,
                                                                         10k at n = 100) with 101 / 201 uniform conditions
    results/knapsack_100_200/round08/ev8_pm{100,200}_orig.json, ev8_pm100_ft_t10000.json, ev8_pm200_ft_t5000.json
                                                                         the evaluation behind Table 13 (`summary` blocks)
    data/kp/kp{100,200}_fronts.json                                      the exact fronts
Worst regrets, first-95% regrets, shortfalls and seed counts are recomputed from the stored answers with the functions
of tables/summarise/summarise09.py; means over the 40 instances, then over seeds; Python's '{:.1f}'.

    python tables/text_appG1_conditions.py [--results DIR] [--json FILE]
Needs torch to be installed, because summarise09.py imports src/kp/kp_learn.py.
"""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "summarise")]
from _check import Check, options, load
import summarise09 as S9
S9.RES = options()[0]

c = Check("Appendix G.1 / F.2: evaluation conditions (101 uniform, 101 end-packed, 201 uniform)")

# ---------------------------------------------------------------- App. F.2: where the end-packed conditions sit
j = np.arange(101); packed = np.sin(np.pi * j / 200) ** 2; uniform = j / 100
c.add("end-packed: conditions in the first 4% of the range, of 101", "13", str(int((packed <= 0.04).sum())))
c.add("end-packed: conditions in the last 4% of the range", "13", str(int((packed >= 0.96).sum())))
c.add("uniform: conditions in the first 4% of the range", "5", str(int((uniform <= 0.04 + 1e-12).sum())))
c.add("uniform: conditions in the last 4% of the range", "5", str(int((uniform >= 0.96 - 1e-12).sum())))

# ---------------------------------------------------------------- the re-scoring against Table 13's evaluation
I1 = {}
for n in ("200", "100"):
    sw = S9.sweep(n)
    for lab in ("u101", "u201"):
        for key, vs in S9.load_eval(f"ev9_r8_{n}_{lab}.json", n, views=("greedy", "sel", "arch")).items():
            I1[(n, lab, key[0], key[2])] = S9.agg(vs, sw)

diff = 0.0; where = ""
for n, ft in (("200", "ev8_pm200_ft_t5000.json"), ("100", "ev8_pm100_ft_t10000.json")):
    old = dict(load("knapsack_100_200", "round08", ft)["summary"]); old.update(load("knapsack_100_200", "round08", f"ev8_pm{n}_orig.json")["summary"])
    for (n_, lab, grp, view), v in I1.items():
        if n_ != n or lab != "u101": continue
        pat = re.compile(r"orig_" + view + "$" if grp == "orig" else rf"{re.escape(grp)}-t\d+_s\d+_{view}$")
        for r in ("r1", "r2"):
            d = abs(v[r] - 100 * float(np.mean([s[r + "_anc_max"] for k, s in old.items() if pat.match(k)])))
            if d > diff: diff, where = d, f"n={n} {grp} {view} {r}"
c.add("101 uniform conditions, fresh samples: largest difference from Table 13 (points)", "under half", "under half" if diff < 0.5 else f"{diff:.2f}",
      note=f"largest {diff:.2f} ({where})")

g = lambda n, lab, grp, view: I1[(n, lab, grp, view)]
r = lambda v: f"{v['r1']:.1f}/{v['r2']:.1f}"
for n, p101, p201 in (("200", "13.4/13.3", "8.9/9.1"), ("100", "16.0/15.6", "11.4/11.7")):
    a, b = g(n, "u101", "tch-ft", "sel"), g(n, "u201", "tch-ft", "sel")
    c.add(f"n={n}, control, sel: 101 conditions", p101, r(a), note=f"unrounded {a['r1']:.4g}/{a['r2']:.4g}")
    c.add(f"n={n}, control, sel: 201 conditions", p201, r(b), note=f"unrounded {b['r1']:.4g}/{b['r2']:.4g}")
    c.add(f"n={n}, control, sel, 201 conditions: seeds beating the sweep", "3 of 3", f"{b['nb']} of {b['ns']}")
a, b = g("200", "u101", "orig", "sel"), g("200", "u201", "orig", "sel")
c.add("n=200, PMOCO's published model, sel: 101 conditions", "13.0/12.0", r(a), note=f"unrounded {a['r1']:.4g}/{a['r2']:.4g}")
c.add("n=200, PMOCO's published model, sel: 201 conditions", "8.8/9.0", r(b), note=f"unrounded {b['r1']:.4g}/{b['r2']:.4g}")
c.add("n=200, PMOCO's published model, sel, 201 conditions: beats the sweep", "beats", "beats" if b["nb"] == 1 else "does not beat")
ch = [(abs(g(n, "u101", m, "sel")[k] - g(n, "u201", m, "sel")[k]), f"n={n} {m} {k}") for n in ("200", "100") for m in ("tchI-ft", "budR-ft") for k in ("r1", "r2")]
c.add("tchI and budget loss, sel: change from 101 to 201 conditions (points)", "under 2", "under 2" if max(ch)[0] < 2 else f"{max(ch)[0]:.2f}",
      note=f"largest {max(ch)[0]:.2f} ({max(ch)[1]})")
for n, paper in (("200", "11.2/11.1"), ("100", "14.7/16.6")):
    v = g(n, "u201", "orig", "greedy")
    c.add(f"n={n}, PMOCO's published model, greedy, 201 conditions", paper, r(v), note=f"unrounded {v['r1']:.4g}/{v['r2']:.4g}")
    c.add(f"n={n}, PMOCO's published model, greedy, 201 conditions: against the sweep", "lose", "lose" if v["nb"] == 0 else "beats")

# ---------------------------------------------------------------- the two references fail in different places (n = 200, 201 conditions)
a, b = g("200", "u201", "tch-ft", "sel"), g("200", "u201", "tchI-ft", "sel")
exact = all(v["s1"] < 1e-12 and v["s2"] < 1e-12 for v in a["per"])                       # a mean shortfall of 0 = every instance reaches the end
c.add("n=200, control, sel, 201 conditions: reaches both ends of the front", "exactly", "exactly" if exact else f"{a['s1']:.2f}% / {a['s2']:.2f}% short",
      note="mean shortfall at the z1 / z2 end in % of the range; 0.0 / 0.0 at one decimal")
c.add("n=200, control, sel, 201 conditions: first 95% of the range", "7.0/7.2", f"{a['i1']:.1f}/{a['i2']:.1f}", note=f"unrounded {a['i1']:.4g}/{a['i2']:.4g}")
c.add("n=200, tchI (5k steps), sel, 201 conditions: first 95% of the range", "4.7/4.8", f"{b['i1']:.1f}/{b['i2']:.1f}", note=f"unrounded {b['i1']:.4g}/{b['i2']:.4g}")
sys.exit(c.done())
