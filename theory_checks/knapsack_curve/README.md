# Knapsack fronts against a strongly convex curve (Section 5, after Lemma 18)

Lemma 18 bounds the sweep's regret near a strongly convex limit curve by O(√d), d being the distance of the front
to the curve. The paper reports two measurements on the exact knapsack fronts (n = 50, 100, 200) that fit this rate:
the distance to a fitted strongly convex curve and the exact sweep's regret, both on the middle of the front
(10–90% of the range).

Each script runs from any directory, prints to standard output and writes nothing. Data: `data/kp/kp50_fronts.json`,
`kp100_fronts.json`, `kp200_fronts.json` (40 instances each). Requirements: numpy; scipy for the two fits.
Commands are given from the repository root; `KC` stands for `theory_checks/knapsack_curve`. The output of every
command is saved in `expected_output/<script>.txt`.

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| "the distance to a fitted strongly convex curve is consistent with decay like 1/n (d n ≈ 2.6–2.9 at n = 50, 100 and 200)" | `kp_fit_middle.py` | `python KC/kp_fit_middle.py` | d = 5.84%, 2.57%, 1.45% of the range; d × n = 2.92, 2.57, 2.89 (first 10 instances of each size) | 15 s |
| "the exact sweep's worst regret there with decay like 1/√n (15.3, 10.1 and 7.4% in r1; times √n it stays between 1.0 and 1.15 in both directions)" | `kp_sweep_middle.py` | `python KC/kp_sweep_middle.py` | middle regret r1/r2: 15.3/16.2, 10.1/9.8, 7.4/7.3; × √n: 1.08/1.15, 1.01/0.98, 1.05/1.03 (40 instances of each size); also the overall worst regrets 18.5/20.1, 13.9/12.2, 9.8/9.7 of Tables 3 and 4 | under 1 s |
| "The lemma's constants are not informative at these sizes" | `kp_fit_middle.py`, `kp_fit_whole.py` | `python KC/kp_fit_whole.py` | the smallest stealth bound of Lemma 18 over the fitted curves: 506%, 289%, 266% of the range (fit on the middle) and 290%, 247%, 200% (fit on the whole front), against a measured 15.3, 10.1, 7.4% | 15 s each |

`convex_fit.py` is the fitting routine (a linear program for a piecewise-linear, decreasing, µ-strongly convex
curve, then the Hausdorff distance to the front); it is imported by the two fits and prints nothing itself.

Notes.

- The six products regret × √n range from 0.98 (r2 at n = 100) to 1.15 (r2 at n = 50); the paper quotes this range
  as 1.0 to 1.15.
- `kp_fit_whole.py` fits the curve to the whole front and reads the slopes on the middle. Its distances are larger
  (d × n = 4.6, 6.1, 8.2), because the ends of a knapsack front are steep; the paper quotes the fit on the middle.
- The fit is crude: the linear program minimises the vertical deviation and d is measured afterwards, so d is an
  upper bound on the distance to the best µ-strongly convex curve.
