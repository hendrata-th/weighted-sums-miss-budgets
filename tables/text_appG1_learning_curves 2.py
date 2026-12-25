"""Appendix G.1, "30k-step fine-tunes at 100 and 200 items: learning curves".

In-text numbers regenerated: worst r1 / r2 (%, sel view, 101 uniform conditions) after 5k, 10k, 20k and 30k steps,
  n = 200: tchI 14.3/12.3, 15.7/11.6, 14.0/10.0, 9.9/8.9; its end-packed variant 9.9/11.2, 12.5/10.3, 9.6/9.6,
           13.5/9.9; budgets 18.7/8.4, 13.5/7.6, 13.3/6.8, 11.2/6.5; their end-packed variant 13.2/8.4, 11.6/8.0,
           12.0/7.7, 12.4/7.2; "the control between 13.4 and 14.1 throughout"
  n = 100: tchI 12.7/14.7, 11.6/10.9, 11.5/12.5, 10.8/11.1; its end-packed variant 11.0/10.8, 10.9/11.6, 10.6/11.6,
           10.5/11.1
  "it moves by up to 4 points between checkpoints"
  "over the first 95% of the range tchI's r1 at n = 200 falls steadily (5.3, 4.9, 4.6, 4.2%)"

Reads
    results/knapsack_100_200/round09/ev9_p9_{200,100}_t{5000,10000,20000,30000}_u101.json   the four checkpoints
    data/kp/kp{100,200}_fronts.json                                                           the exact fronts
Regrets are recomputed from the stored sel answers with the functions of tables/summarise/summarise09.py (they agree
with the files' `summary` blocks; the first-95% regret exists only as this computation); means over the 40 instances,
then over seeds; Python's '{:.1f}'.

    python tables/text_appG1_learning_curves.py [--results DIR] [--json FILE]
Needs torch to be installed, because summarise09.py imports src/kp/kp_learn.py.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "summarise")]
from _check import Check, options
import summarise09 as S9
S9.RES = options()[0]
STEPS = (5000, 10000, 20000, 30000)

PAPER = {
    "200": {"tchI-ftL": "14.3/12.3, 15.7/11.6, 14.0/10.0, 9.9/8.9", "tchIe-ftL": "9.9/11.2, 12.5/10.3, 9.6/9.6, 13.5/9.9",
            "budR-ftL": "18.7/8.4, 13.5/7.6, 13.3/6.8, 11.2/6.5", "budRe-ftL": "13.2/8.4, 11.6/8.0, 12.0/7.7, 12.4/7.2"},
    "100": {"tchI-ftL": "12.7/14.7, 11.6/10.9, 11.5/12.5, 10.8/11.1", "tchIe-ftL": "11.0/10.8, 10.9/11.6, 10.6/11.6, 10.5/11.1"},
}
NAMES = {"tchI-ftL": "tchI", "tchIe-ftL": "tchI, end-packed training", "budR-ftL": "budgets", "budRe-ftL": "budgets, end-packed training"}

c = Check("Appendix G.1: learning curves of the 30k-step fine-tunes (sel, 101 uniform conditions)")
CUR = {}
for n in ("200", "100"):
    sw = S9.sweep(n)
    for t in STEPS:
        for key, vs in S9.load_eval(f"ev9_p9_{n}_t{t}_u101.json", n, views=("sel",)).items(): CUR[(n, key[0], t)] = S9.agg(vs, sw)
    for grp, paper in PAPER[n].items():
        c.add(f"n={n}, {NAMES[grp]}: worst r1/r2 after 5k, 10k, 20k, 30k steps", paper,
              ", ".join(f"{CUR[(n, grp, t)]['r1']:.1f}/{CUR[(n, grp, t)]['r2']:.1f}" for t in STEPS),
              note="unrounded " + ", ".join(f"{CUR[(n, grp, t)]['r1']:.2f}/{CUR[(n, grp, t)]['r2']:.2f}" for t in STEPS))
ctl = [CUR[("200", "tch-ftL", t)][r] for t in STEPS for r in ("r1", "r2")]
c.add("n=200, control: lowest and highest worst regret over the four checkpoints", "13.4 and 14.1", f"{min(ctl):.1f} and {max(ctl):.1f}",
      note=f"unrounded {min(ctl):.2f} and {max(ctl):.2f}")
moves = [(CUR[(n, g, STEPS[i + 1])][r] - CUR[(n, g, STEPS[i])][r], f"n={n} {NAMES[g]} {r} {STEPS[i] // 1000}k->{STEPS[i + 1] // 1000}k")
         for n in PAPER for g in PAPER[n] for r in ("r1", "r2") for i in range(3)]
big = max(moves, key=lambda m: abs(m[0])); up = max(moves)
c.add("largest move of a worst regret between consecutive checkpoints (points)", "4", abs(big[0]), "{:.0f}",
      note=f"{big[0]:+.2f} ({big[1]}); largest rise {up[0]:+.2f} ({up[1]})")
c.add("n=200, tchI: r1 over the first 95% of the range after 5k, 10k, 20k, 30k steps", "5.3, 4.9, 4.6, 4.2%",
      ", ".join(f"{CUR[('200', 'tchI-ftL', t)]['i1']:.1f}" for t in STEPS) + "%",
      note="unrounded " + ", ".join(f"{CUR[('200', 'tchI-ftL', t)]['i1']:.2f}" for t in STEPS))
sys.exit(c.done())
