"""Appendix F.5, table 'Two objectives' (the matched controls on PMOCO's two-objective KP50 benchmark), and the exact
sweep's regrets in the sentence above it ("the exact sweep: 18.5/20.1%").

Rows: the published model; PMOCO's loss and ours, each from the origin and from the LP-estimated ideal point (30k-step
fine-tunes of the published model, means over 5 seeds). Columns, for the greedy and the sel view: unsupported recall,
worst regret r1 / r2 (% of the front's range), and the number of seeds that beat the exact sweep in both directions.

Reads: results/matched_controls/round11/ev11m2_t30000.json (see _mc2.py for the fields).
Run:   python tables/tableF5_two_objectives.py
"""
import sys
from _check import Check
from _kp3 import add
from _mc2 import arms, mean

c = Check("Appendix F.5, table 'Two objectives' (30k steps, means over 5 seeds)")
sweep, pub, rows = arms(30000)
add(c, "exact sweep, worst r1 / r2", "18.5/20.1%", (sweep["r1"], sweep["r2"]), 1, "%", sep="/")

paper = {   # loss: (greedy: recall, worst r1 / r2, beats), (sel: the same)
    "published": (("6.3%", "24.3 / 22.7", "–"), ("9.8%", "20.9 / 19.2", "–")),
    "tch":       (("7.2%", "23.9 / 22.1", "0/5"), ("10.3%", "18.5 / 18.7", "3/5")),
    "tchS":      (("7.0%", "24.4 / 23.2", "0/5"), ("10.6%", "18.9 / 18.1", "2/5")),
    "tchU":      (("13.6%", "18.7 / 19.5", "1/5"), ("22.4%", "14.9 / 16.3", "5/5")),
    "tchI":      (("13.0%", "19.3 / 18.5", "1/5"), ("22.2%", "14.9 / 14.7", "5/5")),
}
names = {"published": "PMOCO, published (origin)", "tch": "PMOCO's (control), origin", "tchS": "Ours, origin",
         "tchU": "PMOCO's, LP ideal", "tchI": "Ours (tchI), LP ideal"}
for loss, cells in paper.items():
    for view, (uns, worst, beats) in zip(("greedy", "sel"), cells):
        tag = f"{names[loss]}, {view}"
        if loss == "published":
            add(c, f"{tag}: uns. recall", uns, pub[view]["uns"], 1, "%", 100)
            add(c, f"{tag}: worst r1 / r2", worst, (pub[view]["r1"], pub[view]["r2"]), 1)
            c.add(f"{tag}: beats", beats, "–")
        else:
            r = rows[loss, view]
            add(c, f"{tag}: uns. recall", uns, mean(r, "uns"), 1, "%", 100)
            add(c, f"{tag}: worst r1 / r2", worst, (mean(r, "r1"), mean(r, "r2")), 1)
            c.add(f"{tag}: beats", beats, f"{r['beats']}/{len(r['uns'])}")
sys.exit(c.done())
