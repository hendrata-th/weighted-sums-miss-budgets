"""Appendix G.1, "Capacity, not size, breaks zero-shot transfer": the capacity test.

In-text numbers regenerated:
  - the KP50-trained models "collapse on KP100 instances with the capacity halved to 12.5 (greedy HV ratio 0.73-0.87
    for tchI, below 0.9 on all 5 seeds) and transfer to KP200 instances with the capacity doubled to 50
    (0.975-0.983)"
  - PMOCO's "KP200 model, trained at a quarter, scores 0.888 at capacity 50"

Reads the per-seed `summary` blocks (hypervolume ratio, mean over the 40 instances, greedy view) of
    results/knapsack_100_200/round09/ev9_cap100_12.5.json   KP100 instances at capacity 12.5 (exact fronts recomputed)
    results/knapsack_100_200/round09/ev9_cap200_50.json     KP200 instances at capacity 50
Each file holds the five KP50-trained tchI models ('tchI-sc', 160k steps from scratch), the five budget models
('budR-sc') and PMOCO's published model of that size ('orig'). The ranges run over the five tchI seeds.

    python tables/text_appG1_capacity.py [--results DIR] [--json FILE]
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, load


def hv(summary, group, view="greedy"):
    pat = re.compile(rf"{re.escape(group)}-t\d+_s\d+_{view}$")
    return [v["hv_ratio"] for k, v in summary.items() if pat.match(k)]


c = Check("Appendix G.1: capacity test (zero-shot transfer of the KP50-trained models)")
s100 = load("knapsack_100_200", "round09", "ev9_cap100_12.5.json")["summary"]; s200 = load("knapsack_100_200", "round09", "ev9_cap200_50.json")["summary"]
h = hv(s100, "tchI-sc")
c.add("KP100 at capacity 12.5, tchI greedy: hypervolume ratio, range over seeds", "0.73–0.87", f"{min(h):.2f}–{max(h):.2f}",
      note="per seed " + " ".join(f"{x:.3f}" for x in h))
c.add("KP100 at capacity 12.5, tchI greedy: seeds below 0.9", "all 5", ("all " if all(x < 0.9 for x in h) else f"{sum(x < 0.9 for x in h)} of ") + str(len(h)))
h = hv(s200, "tchI-sc")
c.add("KP200 at capacity 50, tchI greedy: hypervolume ratio, range over seeds", "0.975–0.983", f"{min(h):.3f}–{max(h):.3f}",
      note="per seed " + " ".join(f"{x:.4f}" for x in h))
c.add("KP200 at capacity 50, PMOCO's published KP200 model, greedy: hypervolume ratio", "0.888", s200["orig_greedy"]["hv_ratio"], "{:.3f}")
sys.exit(c.done())
