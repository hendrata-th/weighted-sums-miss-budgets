"""Table 14 (Appendix G.1): PMOCO's published KP200 and KP100 models fine-tuned for 30k steps.

Regenerates every cell of the table: worst r1 / r2 (%) with the number of seeds that beat the exact weighted-sum sweep
in both directions, scored with 101 uniform conditions and with 101 conditions packed near the ends
(c_j = sin^2(pi j / 200)), and the worst regret over budgets in the first 95% of each range (101 uniform conditions),
for the control (tch), tchI, tchI trained on end-packed conditions, budgets over the front's range and their
end-packed variant in the sel view, and for tchI and the budget loss in the arch view.

Reads
    results/knapsack_100_200/round09/ev9_p9_{200,100}_t30000_u101.json    30k-step models, 101 uniform conditions
    results/knapsack_100_200/round09/ev9_p9_{200,100}_t30000_a101.json    the same models, 101 end-packed conditions
    data/kp/kp{200,100}_fronts.json                                       the exact fronts (sweep row, and the scoring)
The files store every answer of every model on every instance. The worst regrets are recomputed from these answers with
the functions of the round's own summariser, tables/summarise/summarise09.py (`load_eval`, `agg`, `sweep`); they agree
with the `summary` blocks stored in the files, and the "first 95%" columns exist only as this computation. A cell is
the mean over the 40 instances and then over seeds; formatted with Python's '{:.1f}'.

    python tables/table14_kp100_kp200_30k.py [--results DIR] [--json FILE]
Needs torch to be installed, because summarise09.py imports src/kp/kp_learn.py.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "summarise")]
from _check import Check, options
import summarise09 as S9
S9.RES = options()[0]

# the paper's cells: (101 uniform, beats), (101 end-packed, beats), first 95%
PAPER = {
    "200": {"sweep": ("9.8 / 9.7", "8.6 / 8.5"),
            ("tch-ftL", "sel"): (("13.9 / 13.5", "0/3"), ("18.8 / 18.6", "0/3"), "12.0 / 12.2"),
            ("tchI-ftL", "sel"): (("9.9 / 8.9", "1/3"), ("8.7 / 6.9", "2/3"), "4.2 / 3.7"),
            ("tchIe-ftL", "sel"): (("13.5 / 9.9", "0/3"), ("12.3 / 7.9", "2/3"), "4.8 / 4.5"),
            ("budR-ftL", "sel"): (("11.2 / 6.5", "0/3"), ("8.3 / 6.7", "3/3"), "6.4 / 4.0"),
            ("budRe-ftL", "sel"): (("12.4 / 7.2", "0/3"), ("9.4 / 7.7", "2/3"), "6.7 / 4.5"),
            ("tchI-ftL", "arch"): (("8.5 / 5.8", "2/3"), ("7.7 / 5.5", "2/3"), "2.5 / 2.5"),
            ("budR-ftL", "arch"): (("6.3 / 5.5", "3/3"), ("5.7 / 5.7", "3/3"), "2.9 / 2.7")},
    "100": {"sweep": ("13.9 / 12.2", "11.2 / 11.0"),
            ("tch-ftL", "sel"): (("15.8 / 15.0", "0/3"), ("20.5 / 20.7", "0/3"), "14.3 / 13.6"),
            ("tchI-ftL", "sel"): (("10.8 / 11.1", "4/5"), ("9.8 / 10.1", "5/5"), "6.0 / 5.9"),
            ("tchIe-ftL", "sel"): (("10.5 / 11.1", "5/5"), ("9.1 / 10.1", "5/5"), "6.0 / 5.8"),
            ("tchI-ftL", "arch"): (("9.0 / 8.6", "5/5"), ("8.3 / 8.1", "5/5"), "4.8 / 4.5")},
}
NAMES = {"tch-ftL": "tch (control)", "tchI-ftL": "tchI", "tchIe-ftL": "tchI, end-packed training", "budR-ftL": "bud, front range",
         "budRe-ftL": "bud, end-packed training"}

c = Check("Table 14: 30k-step fine-tunes of PMOCO's published KP200 / KP100 models")
for n in ("200", "100"):
    sw = S9.sweep(n); pre = f"n={n}, "
    c.add(pre + "exact sweep: 101 uniform (worst r1 / r2)", PAPER[n]["sweep"][0], (sw["r1"], sw["r2"]))
    c.add(pre + "exact sweep: first 95%", PAPER[n]["sweep"][1], (sw["i1"], sw["i2"]))
    G = {lab: S9.load_eval(f"ev9_p9_{n}_t30000_{lab}.json", n, views=("sel", "arch")) for lab in ("u101", "a101")}
    for (grp, view), (p_u, p_a, p_95) in [(k, v) for k, v in PAPER[n].items() if k != "sweep"]:
        u = S9.agg(G["u101"][(grp, 30000, view)], sw); a = S9.agg(G["a101"][(grp, 30000, view)], sw); lab = f"{pre}{NAMES[grp]}, {view}: "
        c.add(lab + "101 uniform", p_u[0], (u["r1"], u["r2"])); c.add(lab + "101 uniform, beats", p_u[1], f"{u['nb']}/{u['ns']}")
        c.add(lab + "101 end-packed", p_a[0], (a["r1"], a["r2"])); c.add(lab + "101 end-packed, beats", p_a[1], f"{a['nb']}/{a['ns']}")
        c.add(lab + "first 95%", p_95, (u["i1"], u["i2"]))
sys.exit(c.done())
