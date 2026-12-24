# The karate-club certificate

Proposition 24 (Section 7.6, proof in Appendix A.3): on Zachary's karate club with f(k) = k, the generous
weighted-sum sweep loses at least (465 − 336)/561 = 129/561 = 23.0% of all pairs at the budget Susp ≤ 10.

The host is the edge list `karate` of `data/graph/hosts7.json` (34 vertices, 78 edges, labelled 0–33; the same edge
set as `networkx.karate_club_graph()`, which `karate_onesolve.py` checks when networkx is installed). The
mixed-integer model is `build` of `exact/grid_exact.py`. Every solve uses HiGHS through `scipy.optimize.milp` with
relative gap 0.

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Proposition 24, fact (W): the attacks u, v, w have (PC, Susp) = (465, 2), (272, 11), (336, 10), with the blue components and red degrees of the table in Appendix A.3; "the two blocks of v are the club's two recorded factions with members 8 and 9 exchanged" | `karate_onesolve.py` | `python exact/karate/karate_onesolve.py` | the three values, ℓ(u) = ℓ(v) = 4571, components and red degrees, the faction check | with the solve below |
| Proposition 24, fact (M): "561 binary and 528 continuous variables and 18,481 rows"; "proves the optimum 4571 in about 90 seconds, with dual bound 4571.00000000002 > 4570" | `karate_onesolve.py` | as above | `rows 18480 (plus the budget row)`, `status 0`, `optimum 4571.000000`, `dual bound 4571.000000000021`, the optimal attack re-evaluated on the host as (465, 2), and `certificate: OK ... 129/561 = 23.0%` | about 1 minute, one core (48–53 s on our machine) |
| Appendix A.3: "The exact walk of all Pareto values with Susp ≤ 11 (20 further solves) agrees: the optimum within Susp ≤ 10 is 336"; Section 7.6: "exact MIP pieces for Susp ≤ 11 ..." | `karate_low.py` | `python exact/karate/karate_low.py --full` | the ten Pareto values (272, 11), (336, 10), (352, 9), (379, 7), (406, 6), (407, 5), (435, 4), (465, 2), (496, 1), (528, 0), all proved, and `agrees with karate_low.json: True` | 26 minutes when we re-ran it for this release (the paper lists 35 minutes) |
| the same walk, quick check from Susp ≤ 2 | `karate_low.py` | `python exact/karate/karate_low.py` | (465, 2), (496, 1), (528, 0), all proved; `agrees with karate_low.json: True` | 1.5 minutes |
| Section 7.6: "... and Susp ≥ 56"; Appendix G.2: "The sweep's regret on the karate club is already 15% at Susp ≤ 7 and 20% at Susp ≤ 9"; Table 12: 23.0% | `karate_cert.py` | `python exact/karate/karate_cert.py` | certified lower bound on the sweep's stealth regret at every budget Susp ≤ 11: 86/561 = 15.3% at Susp ≤ 7, 113/561 = 20.1% at Susp ≤ 9, 129/561 = 23.0% at Susp ≤ 10 | under a second |

Files:

- `karate_low.json`: the stored output of `karate_low.py --full` (ten Pareto values, each with its `proved` flag).
  Re-running the walk with `--out` reproduces this file exactly.
- `karate_high.json`: the 99 Pareto values with Susp ≥ 56 and their partitions, from the walk of
  `exact/grid_exact.py` on the karate club, which was stopped by its time limit at Susp ≤ 55 (99 solve pairs, every
  one proved optimal). The same values are part of `results/graph_real_networks/round06/grid_exact_karate.json`.
  `karate_cert.py` re-evaluates every stored partition on the host before using it.
- `expected_output/`: the output of each command above (`karate_low.full.txt` is the full walk). The times in
  brackets depend on the machine.

Scripts write nothing unless `--out` is given. They need numpy and scipy; networkx is optional
(`karate_onesolve.py` uses it for two extra comparisons).

The proof needs only `karate_onesolve.py`: the walk and `karate_cert.py` are a longer second route to the same 23.0%.
Appendix A.3 mentions that the bound (M) was confirmed with two independently written models. This directory
contains one model (`exact/grid_exact.py`, used by all three scripts).
