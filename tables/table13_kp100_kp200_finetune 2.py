"""Table 13 (Appendix G.1): PMOCO's published KP100 and KP200 models and their fine-tunes.

Regenerates every cell of the table: unsupported recall, worst r1 / r2 (%), and the number of seeds that beat the
exact weighted-sum sweep in both directions, for the exact sweep, PMOCO's published model, and the fine-tunes with
PMOCO's own loss (tch, control), with tchI and with budgets over the front's range, each in the greedy, sel and arch
views; 10k steps at n = 100 (5 seeds, 3 for the control) and 5k steps at n = 200 (3 seeds).

Reads the per-seed `summary` blocks (means over the 40 instances) of
    results/knapsack_100_200/round08/ev8_pm{100,200}_orig.json        published model, and the exact sweep (`oracle_ws`)
    results/knapsack_100_200/round08/ev8_pm100_ft_t10000.json         fine-tunes at n = 100 after 10k steps
    results/knapsack_100_200/round08/ev8_pm200_ft_t5000.json          fine-tunes at n = 200 after 5k steps
A cell is the mean over seeds; a seed "beats" when both of its worst regrets are below the sweep's. Percentages are
formatted with Python's '{:.1f}' (the summariser tables/summarise/summarise08.py prints the same values).

    python tables/table13_kp100_kp200_finetune.py [--results DIR] [--json FILE]
"""
import os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, load

EXP, RND = "knapsack_100_200", "round08"
VIEWS = ("greedy", "sel", "arch")


def cell(s):
    """One entry of a file's `summary` -> unsupported recall and anchored worst regrets, in %."""
    return dict(uns=100 * s["uns_recall"], r1=100 * s["r1_anc_max"], r2=100 * s["r2_anc_max"])


def beats(v, sw): return v["r1"] < sw["r1"] and v["r2"] < sw["r2"]


def per_seed(summary, group, view):
    """Per-seed cells of one fine-tune group ('tch-ft', 'tchI-ft', 'budR-ft') in one view."""
    pat = re.compile(rf"{re.escape(group)}-t\d+_s\d+_{view}$")
    return [cell(v) for k, v in summary.items() if pat.match(k)]


# the paper's cells: (unsupported recall, worst r1 / r2, beat both), per view, for n = 100 and n = 200
PAPER = {
    "100": {"sweep": ("0%", "13.9 / 12.2"),
            "orig": {"greedy": ("3.1%", "16.1 / 18.2", "–"), "sel": ("4.3%", "14.9 / 15.9", "–"), "arch": ("12.4%", "10.7 / 10.5", "beats")},
            "tch-ft": {"greedy": ("3.1%", "19.4 / 18.6", "0/3"), "sel": ("3.8%", "16.0 / 15.9", "0/3"), "arch": ("15.4%", "9.2 / 10.0", "3/3")},
            "tchI-ft": {"greedy": ("7.1%", "15.2 / 16.2", "0/5"), "sel": ("15.1%", "11.6 / 11.0", "3/5"), "arch": ("25.7%", "9.2 / 9.0", "5/5")},
            "budR-ft": {"greedy": ("6.3%", "15.6 / 12.5", "0/5"), "sel": ("10.9%", "12.3 / 9.5", "5/5"), "arch": ("21.0%", "9.3 / 8.8", "5/5")}},
    "200": {"sweep": ("0%", "9.8 / 9.7"),
            "orig": {"greedy": ("1.3%", "14.6 / 13.9", "–"), "sel": ("2.0%", "13.0 / 12.0", "–"), "arch": ("10.8%", "6.6 / 7.0", "beats")},
            "tch-ft": {"greedy": ("1.1%", "15.6 / 16.1", "0/3"), "sel": ("1.9%", "13.4 / 13.4", "0/3"), "arch": ("12.1%", "6.7 / 7.5", "3/3")},
            "tchI-ft": {"greedy": ("2.3%", "24.5 / 17.7", "0/3"), "sel": ("7.4%", "14.4 / 12.4", "0/3"), "arch": ("23.1%", "12.8 / 8.7", "0/3")},
            "budR-ft": {"greedy": ("2.4%", "27.2 / 10.8", "0/3"), "sel": ("5.2%", "18.7 / 8.4", "0/3"), "arch": ("15.4%", "18.1 / 7.0", "0/3")}},
}
NAMES = {"orig": "PMOCO, published", "tch-ft": "tch, fine-tuned (control)", "tchI-ft": "tchI, fine-tuned", "budR-ft": "bud, front range, fine-tuned"}
FT = {"100": "ev8_pm100_ft_t10000.json", "200": "ev8_pm200_ft_t5000.json"}

c = Check("Table 13: PMOCO's published KP100 / KP200 models, fine-tuned")
for n in ("100", "200"):
    orig = load(EXP, RND, f"ev8_pm{n}_orig.json")["summary"]; ft = load(EXP, RND, FT[n])["summary"]
    sw = cell(orig["oracle_ws"]); pre = f"n={n}, "
    c.add(pre + "exact sweep: unsupported recall", PAPER[n]["sweep"][0], sw["uns"], "{:.0f}%")
    c.add(pre + "exact sweep: worst r1 / r2", PAPER[n]["sweep"][1], (sw["r1"], sw["r2"]))
    for grp in ("orig", "tch-ft", "tchI-ft", "budR-ft"):
        for view in VIEWS:
            p_uns, p_r, p_beat = PAPER[n][grp][view]; lab = f"{pre}{NAMES[grp]}, {view}: "
            if grp == "orig":
                vs = [cell(orig[f"orig_{view}"])]; beat = "beats" if beats(vs[0], sw) else "–"
            else:
                vs = per_seed(ft, grp, view); beat = f"{sum(beats(v, sw) for v in vs)}/{len(vs)}"
            c.add(lab + "unsupported recall", p_uns, float(np.mean([v["uns"] for v in vs])), "{:.1f}%")
            c.add(lab + "worst r1 / r2", p_r, (float(np.mean([v["r1"] for v in vs])), float(np.mean([v["r2"] for v in vs]))))
            c.add(lab + "beat both", p_beat, beat)
sys.exit(c.done())
