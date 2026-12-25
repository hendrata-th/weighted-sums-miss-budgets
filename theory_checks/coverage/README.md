# Coverage: the Tchebycheff window (Section 6.2, Appendix E)

Checks of Lemma 20, Proposition 21, Corollary 22, Proposition 62 and of the numbers quoted with them. Each script
runs from any directory, prints to standard output and writes nothing. Seeds are fixed, so the Monte Carlo numbers
repeat. Requirements: numpy; `check_lemmas.py` also needs scipy (quasi-Monte Carlo). The two scripts that read data
need the exact fronts in `data/kp/` and `data/tsp/`; they compute the LP bound and the budget range themselves, by
the rule of `src/kp/kp_learn.py` (`lp_bound`, `budget_range`), so they need neither torch nor that module.

Commands are given from the repository root; `COV` stands for `theory_checks/coverage`. The output of every command
is saved in `expected_output/<script>.txt`.

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Section 6.2, after Lemma 20, and Remark 58: "the front spans about [0.77, 1] of the LP bound in each objective"; "t = 0.77, Δ_i = 0.23, and only 13% of weights (the window [0.435, 0.565]) can reach the interior; budgets on [0, U] reach 23%" | `kp50_geometry.py` | `python COV/kp50_geometry.py` | a/U = 0.774, 0.771 and b/U = 0.997, 0.996 (means over PMOCO's 40 KP50 instances); W(t) = 0.1299, window [0.4350, 0.5650]; unit-range budget share 0.226 | under 1 s |
| Section 6.2, "The rule": budgets on the front's range raise "the share from 23% to 81% on PMOCO's instances" | `kp50_geometry.py` | as above | share 0.807 (worst instance 0.495) | |
| After Corollary 22: "at most about 14 distinct interior points"; "46 Pareto values on average, 44 of them interior"; "at least about 330 preferences" | `kp50_geometry.py` | as above | 46.4 Pareto values per instance, 44.4 interior; W (G − 1) + 1 = 14.0 at G = 101; 1 + (k − 1)/W = 331.9 at k = 44 | |
| Proposition 21: "a share of 13%, 1.5%, 0.17% and 0.018% for m = 2, 3, 4, 5"; Pr(W) = (m!/m^m) ε^(m−1) (1 + O(ε)) | `window_m.py` | `python COV/window_m.py` | Monte Carlo share 0.1296, 0.0151, 0.0016, 0.0002; share / ε^(m−1) approaching 0.5, 0.222, 0.094 | 2 s |
| Appendix E.2, "Numbers.": "the exact share is 0.1299, 0.0150, 0.00165 and 0.00018 for m = 2, 3, 4, 5, and the first-order term overestimates it (0.0198 at m = 3). Both were recomputed by Monte Carlo over the definition of W" | `window_exact.py` | `python COV/window_exact.py` | for m = 3, 4, 5: Monte Carlo 0.01506, 0.00164, 0.00018; integral of Lemma 60: 0.01504, 0.00165, 0.00018; first order 0.01983, 0.00250, 0.00031 | 4 s |
| the same numbers by a second implementation (quasi-Monte Carlo), with m = 2 and the two-sided bounds of Lemma 60 on 300 random geometries | `check_lemmas.py` | `python COV/check_lemmas.py` | formula 0.12994, 0.01504, 0.00165, 0.00018; MC 0.13018, 0.01507, 0.00167, 0.00018; `0 violations` | 3 minutes for the whole script |
| Lemma 59(1), (2) and Lemma 61 (inside the window every front point is the unique optimum at its own weight; outside it every optimum lies on the boundary), random fronts with 2, 3 and 4 objectives; this is Lemma 20(1), (2) for m = 2 | `check_lemmas.py` | as above | 17681 weights outside W, 17219 outside W*; violations all 0; the set identity of Lemma 61 `True` on 2000 cases | |
| Proposition 62 (augmented Tchebycheff, m = 2) | `check_lemmas.py` | as above | 14561 weights below the window, 14682 above; violations all 0 | |
| Lemma 53 (stability of fronts) at L = 1.6, ℓ = 0.4, and Lemma 18 (upper transfer) for g(q) = (1 − q)² | `check_lemmas.py` | as above | largest ratio to the bound: 0.115 (Lemma 53), 0.165 / 0.074 (Lemma 18, stealth / damage) | |
| Section 7.5: "Seen from the origin, the TSP front covers a Tchebycheff window of 34% on average, against 13% on knapsack" | `window_on_instances.py` | `python COV/window_on_instances.py` | mean window 0.338 (TSP, n = 13) and 0.128 (knapsack, n = 50) | under 1 s |
| Appendix G.1: "a Tchebycheff window of 12% of the weights at n = 100 and 14% at n = 200. So only about 12 to 14 of 101 conditions land inside it, and about twice as many of 201" | `window_on_instances.py` | as above | 0.123 and 0.142; 12.4 and 14.2 of 101 grid weights, 24.6 and 28.3 of 201 | |
| Appendix F.5, "Exact solvers": "the window of Lemma 20 holds 12.6% of the preferences from the origin with raw values and 12.7% with rescaled ones, and 95.6% from the ideal point either way" | `window_on_instances.py` | as above | 12.6%, 12.7%, 95.6%, 95.6% | |

Notes.

- `window_m.py`, `window_exact.py` and the first block of `check_lemmas.py` compute the same share three ways (plain
  Monte Carlo over the definition; the integral of Lemma 60 by Monte Carlo on the boxes; the same integral by
  quasi-Monte Carlo). They agree to the Monte Carlo error (2 to 3 parts in 10,000 at m = 2, less beyond).
- `kp50_geometry.py` measures the geometry on the exact fronts and then evaluates the closed forms of Lemma 20 and
  Corollary 22 at the rounded values t = 0.77, Δ = 0.23 that the paper uses. `window_on_instances.py` computes the
  window instance by instance from the two ends of each exact front; its mean on KP50 is 0.128.
- The remaining numbers of the "Exact solvers" paragraph of Appendix F.5 (the answers of exactly solved
  scalarisations, their recall and regret) are not computed here; see `tables/`.
- The last two blocks of `check_lemmas.py` (Lemma 53, Lemma 18) are kept in this script because all blocks share
  one random stream; `theory_checks/hosts/check_stability.py` checks Lemma 53 with general slopes.
