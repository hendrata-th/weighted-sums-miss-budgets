# Checks on the complete host K_N (Sections 2 and 4, Appendices A.1, B and C)

One script per check. Each runs from any directory, prints to standard output and writes a file only when
`--out` is given. All fronts are recomputed by the block-size dynamic program `exact/kn_dp.py`; the only
files read are `data/kp/kp50_fronts.json` (one script) and `data/kn/kn_dp_stats.json` (one script, for a
comparison). `thm7_balanced_optimality.py` takes its partition generator from `exact/partitions/kn_frontier.py`.
The detector is f(k) = k throughout, p = PC / C(N,2), eta = Susp / S_max.

The output of every script with its default arguments is saved in `expected_output/<script>.txt`
(`expected_output/<script>.N1000.txt` for the two runs with N = 1000 as argument), so a run can be compared
with `diff`. Two outputs may differ in the last printed digit on another machine or library version:
`thm12_minimiser.py` (a numerical minimisation) and the 40-digit residuals of `thm14_hv_constant.py`.

Requirements: numpy and numba for everything that calls the dynamic program; scipy for five scripts; sympy
(and mpmath for one) for the symbolic checks. Runtimes are for one CPU core. The whole folder runs in about
four minutes; `kn_front_counts.py` with its default sizes needs 4 GB of memory, everything else 1 GB or less.

Commands are given from the repository root; `CG` stands for `theory_checks/complete_graph`.

## Section 2: hard budgets and per-budget regret

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Proposition 2: HV(F) − HV(A) = ∫ r_1 = ∫ r_2 | `prop2_hv_identity_exact.py` | `python CG/prop2_hv_identity_exact.py [N ...]` | For N = 10, 20, 40, 100 and A = the supported set of K_N: the three quantities as exact rationals, `equal=True` on every line | 7 s |
| Proposition 2 with the box [0, ρ]², ρ = 1 and 1.1 (Appendix A.1), and Lemma 23 (the worst budget is a Pareto budget) | `prop2_hv_identity_knapsack.py` | `python CG/prop2_hv_identity_knapsack.py` | `40 instances, 880 (instance, set, rho) cases ...: identity exact in every case (max \|diff\| = 0); worst regret over all budgets = max over Pareto budgets in every case` | 7 s |
| Appendix A.1: at N = 200 the mean regret is 0.0249 in both directions, a hypervolume loss of 3.87% of HV(F), worst stealth regret 16.7%. Table 6, generous sweep: worst 16.7 / 19.3, Pareto mean 2.28 / 3.09; caption: interval mean 2.49% | `prop2_mean_vs_worst_regret.py` | `python CG/prop2_mean_vs_worst_regret.py [N]` | `N=200 pts=7013 int r_st=0.02493 int r_dm=0.02493 HV(F)=0.6437 HV-loss ratio=0.0387 Pareto means 0.0228/0.0309 worst 0.1674/0.1926` | 1 s |
| "a hypervolume loss of 3.83% of HV(F) (an absolute loss of 0.0247)" | `thm14_hv_constant.py` | see Section 4.3 | loss 0.0246649, ratio 0.0382824 | 1 s |
| Remark 4: additive ε-indicator about 0.088 on the limiting front, attained inside the first scallop, about half of 1/6; factors 3/2 and 16/9 | `remark4_other_indicators.py` | `python CG/remark4_other_indicators.py` | `additive eps-indicator of the limiting supported set = 0.08785 at q = 0.41215 ... inside (1/3, 1/2)`; `eps / (1/6) = 0.527`; per gap `k=2: 3/2  16/9`; the same factors on K_50 … K_400 | 3 s |

## Section 4.1: which attacks are supported

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Lemma 28 (Susp = S_max − 2(N−2) PC + 3T) and Lemma 29 (two-block line) | `lemma28_29_identities.py` | `python CG/lemma28_29_identities.py` | `Lemma 28 violations 0  Lemma 29 violations 0` (all partitions, N = 3..30) | 0.1 s |
| Lemma 31 (pair line), the map m(λ) and the prices λ_t = 1/(2N − 1 − 3t/2) of Theorem 7 | `lemma31_pair_line.py` | `python CG/lemma31_pair_line.py` | The symbolic identities; the chord B3–B2 has an exceptional slope only for N = 4, 5, 7 and the multiples of 18 | 0.4 s |
| Theorem 7 (balanced optimality) | `thm7_balanced_optimality.py` | `python CG/thm7_balanced_optimality.py` | `optimal partitions checked: 13217 violations: 0` (N = 3..32, exact rational prices outside Λ) | 40 s |
| Lemma 33 (structure at an exceptional price) | `lemma33_structure.py` | `python CG/lemma33_structure.py` | `violations: 0`, and the only unbalanced minimisers with three or more blocks: (1, 3, …, 3) for N ≡ 1 mod 3 | 0.2 s |
| Table in the proof of Theorem 8 (b ≥ 4 never minimises) | `thm8_type_c_table.py` | `python CG/thm8_type_c_table.py` | `c**2*(c - 1)/2`, `c**3/2`, `c**2*(c + 1)/2`, and the values for b = 3..12 (0 at b = 3) | 0.3 s |
| Theorem 8: the supported set, and the count N + ⌊N/2⌋ − 1 + [N ≡ 1 mod 3, N ≥ 7] | `thm8_supported_count.py` | `python CG/thm8_supported_count.py [N_lo N_hi]` | `checked 5 to 200 exceptions: [] 0` | 6 s |
| Theorem 8, size by size, and the number of extreme points | `thm8_supported_set.py` | `python CG/thm8_supported_set.py [N,N,...]` | e.g. `200 sup 299 pred 299 ... extra 0 missing 0 \| extreme 33 all balanced: True`; with argument `1000`: `1000 sup 1500 pred 1499 ... extra 1 missing 0 \| extreme 81 all balanced: True` | 3 s (N = 1000: 1–3 min, 4 GB) |
| Theorem 8 by brute force over all integer partitions of one N | `thm8_enumeration.py` | `python CG/thm8_enumeration.py [N]` | N = 24: `Pareto 123 supported 35 extreme 9`, the supported points by family, and the partitions behind them | 0.2 s |
| Proposition 37 (extreme points = endpoints of runs) | `prop37_extreme_points.py` | `python CG/prop37_extreme_points.py [N_max]` | `extreme = run endpoints, exceptions: 0` (N = 5..120) | 2 s |
| "at N = 1000 the exact front has 158,546 Pareto points, of which 1,500 are supported, as Theorem 8 predicts, and 81 extreme"; Section 1 and Table 2: 99.1% unsupported on K_1000; Figure 1: 7,013 points on K_200 | `kn_front_counts.py` | `python CG/kn_front_counts.py [N ...] [--out file.json]` | `1000   158546     1500 (Thm 8: 1500)     81     99.05%   3.8386%`; `200     7013      299 (Thm 8:  299)     33     95.74%   3.8722%`; `agrees with data/kn/kn_dp_stats.json on 15 of 15 sizes computed: True` | 2 min, 4 GB (default sizes 10 … 1000; `python CG/kn_front_counts.py 200` takes 1 s) |

## Section 4.2: the worst budget

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Theorem 9: R_st(N) = (PC(B2) − PC(B3) − 1)/M and R_dm(N) = (Susp(B3) − Susp(B2⁻))/S_max; damage formula "computed for 8 ≤ N ≤ 59 (also to N = 200)"; R_st(8) = 4/28; 16.7% and 19.3% at N = 200; "between 16.7% and 17.1% … for 15 ≤ N ≤ 200" (after Proposition 15); formula fails at N = 7, holds at 5 and 6 | `thm9_worst_regret.py` | `python CG/thm9_worst_regret.py` | `8 0.14286 0.14286 ... OK   R_st = 4/28`; `200 0.16744 0.16744 0.19257 0.19257 ... OK`; `mismatches 0` (N = 8..200 and 300); `R_st(N), 15 <= N <= 200: min 0.16667 (N = 16), max 0.17143 (N = 15)`; `N = 7: ... different` | 9 s |
| Theorem 9, Step 3 of the proof at small N (N = 8: gap N − 3 = 5 between PC = 7 and 12) | `thm9_small_gaps.py` | `python CG/thm9_small_gaps.py` | The supported PC values and the widest gaps for N = 8..13 | 0.5 s |
| Theorem 9: the stealth formula by residue of N mod 6; limit 1/6 | `thm9_residue_table.py` | `python CG/thm9_residue_table.py` | Six residues, each with `ratio->1/6` | 0.8 s |
| Theorem 9, damage side, "Explicit range. For every N ≥ 60 …"; R_st as fractions | `thm9_damage_explicit_range.py` | `python CG/thm9_damage_explicit_range.py` | `R_st formula at N = 8, 25, 50, 200: 1/7, 17/100, 207/1225, 833/4975`; `explicit-range inequality fails at N in (8, 54) -> holds for all N >= 55 (checked to N = 5000)` | 0.1 s |
| Table 6, row "Generous sweep (oracle, Theorem 9)": worst 16.7 / 19.3, Pareto mean 2.28 / 3.09 | `generous_sweep_regret.py` | `python CG/generous_sweep_regret.py [N,N,...] [--out file.json]` | `{'N': 200, 'n': 7013, 'st_mean': 0.0228, 'st_max': 0.1674, ..., 'dm_mean': 0.0309, 'dm_max': 0.1926, ...}` | 5 s (with N = 1000: 1–3 min, 4 GB) |
| Remark 10: height at most 1/243 ≈ 0.41%; 17/1080 of area, about half (17/35 ≈ 49%) of the gap's rectangle and 34 times the area between the front and the hull edge | `remark10_depth_vs_width.py` | `python CG/remark10_depth_vs_width.py` | `max at x = 4/9: 1/243 = 0.4115% of S_max`; `rectangle 7/216, hypervolume loss in the gap 17/1080 = 17/35 = 48.6% of the rectangle`; `area between front and chord 1/2160 ..., ratio loss / area = 34` | 0.5 s |
| Lemma 54 (the k-th scallop; heights 1/243, 1/486, 1/900, 4/6075) | `lemma54_scallop_height.py` | `python CG/lemma54_scallop_height.py` | `identity holds for general k: True`; `k=2: ... min 1/2 (= (k-1)/2? True), scallop height 1/243`, and so on to k = 10 | 1.5 s |

## Section 4.3: the continuum limit and the hypervolume constant

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Proposition 11: η = 1 − 2p + τ, and the red-triangle count | `prop11_identity.py` | `python CG/prop11_identity.py` | `Proposition 11 + red-triangle count on 2000 random partitions: True` | 0.1 s |
| Theorem 12(1): the minimiser defining h(q) | `thm12_minimiser.py` | `python CG/thm12_minimiser.py` | `max \|numerical min - formula\| over 8 values of q: 2.5e-14` | 4 s |
| Theorem 12(3), "Computed: N(η − η*(p)) … lies in [−0.385, 0.488] at N = 30 and [−0.376, 0.673] at N = 300" | `thm12_distance_to_limit.py` | `python CG/thm12_distance_to_limit.py [N ...]` | `N=30: N*(eta - eta*(p)) in [-0.385, 0.488]`; `N=300: N*(eta - eta*(p)) in [-0.376, 0.673]` (also N = 60) | 1.5 s |
| Theorem 12(3), second check against a tabulated limit curve | `thm12_curve_check.py` | `python CG/thm12_curve_check.py` | N · max\|η − η*\| = 0.58, 0.64, 0.67, 0.70 at N = 60, 150, 300, 600 | 10 s, 1 GB |
| Corollary 13: 1/6 and 7/36 for k = 2, then 1/12 and 17/144 | `cor13_every_gap.py` | `python CG/cor13_every_gap.py` | The limits for k = 2..6 as fractions, next to the same regrets on the exact fronts of K_60, K_120, K_300, K_600 (e.g. k = 2: 0.16694 and 0.19382 at N = 600) | 11 s, 1 GB |
| Theorem 14: Δ = ζ(2) − ζ(3) ≈ 0.4428772; HV(front) = 3/5 + Δ/10; HV(supported) = 17/16 − Δ; ratio 0.038282…; the scallop B3–B2 carries 17/1080, about 64% of the loss; Appendix B.6: total loss ≈ 0.0246649, ratio 0.038282399975… | `thm14_hv_constant.py` | `python CG/thm14_hv_constant.py` | `Delta = 0.442877163689`; `loss (L) : 0.0246648800574953...`; `HV(supported) : 0.61962283631...`; `HV(front) : 0.64428771636...`; `ratio : 0.0382823999757499...`; `scallop k=2 (B3 to B2): 17/1080 = 0.0157407, share of the total loss 0.6382` | 0.6 s |
| Theorem 14 by numerical integration; height 1/243 | `thm14_numerical_integration.py` | `python CG/thm14_numerical_integration.py` | `max height above chord 0.004115226...`; `HV loss limit (supported staircase vs front): 0.03828240368501469` | 2 s |
| Proposition 15, "Computed: N\|L_N − L\| ≤ 0.09 for N ≤ 200; for 15 ≤ N ≤ 200, L_N lies between 3.77% and 3.96%"; Appendix C.2, "Computed": 0.373, 0.195, 0.200, 0.089 | `prop15_finite_N.py` | `python CG/prop15_finite_N.py` | `L_N for 15 <= N <= 200: min 3.7687% (N = 16), max 3.9619% (N = 33)`; `max N\|L_N - L\|: 0.0890 over 16 <= N <= 200 (N = 195) ...`; `N\|L_N - L\| <= 0.09 for every 11 <= N <= 200; larger at N = [5, 6, 7, 10]`; `max (g(p)-eta)(N-2) = 0.373 (N = 200), max N\|S_N-S\| = 0.195 (N = 17), max N\|F_N-F\| = 0.200 (N = 16), max N\|L_N-L\| = 0.089 (N = 200)` | 7 s |

Proposition 15 is stated for N ≥ 16, and there the bound 0.09 holds (largest value 0.0890, at N = 195). Below
its range, at N = 5, 6, 7 and 10, N|L_N − L| is between 0.094 and 0.189.

## Section 4.4 and Appendix C: one answer per price

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Theorem 16 and Remark 49: "both lower bounds are equalities for 9 ≤ N ≤ 60 and N ∈ {80, 100, 150, 200}; at N = 200 the values are 50.2% and 24.6%"; Table 6, row "Practical sweep" | `thm16_practical_sweep.py` | `python CG/thm16_practical_sweep.py` | `200 practical st 0.5025 (formula 0.5025)  dm 0.2463 (formula 0.2463)`; `mismatches: [(8, 0.5357, 0.5357, 0.2143, 0.1607)]` (only N = 8); `N = 200 in percent: stealth 50.246%, damage 24.626%` | 1 s |
| Constants quoted inside the proofs: Appendix B.4, Step 3; Lemma 44 (8.767, 8.964, 8.901, 8.97); proof of Proposition 15 (0.9618, N ≥ 76, 134); Σ J_k = 3/4; proof of Theorem 16(b) (N ≥ 57,603; 0.2389; 0.2445) | `appendix_proof_constants.py` | `python CG/appendix_proof_constants.py` | Each constant next to the paper's value, each inequality with `True` | 1 s |

## Appendix D (hosts close to ρ·K_N)

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Lemma 50 (spectral comparison of suspicion) on four random hosts with N = 9, 10, all set partitions; Lemma 39 (slope of the limit curve in [−2, −1/2]); Lemma 54 for k = 2 | `lemma50_spectral_comparison.py` | `python CG/lemma50_spectral_comparison.py` | e.g. `N=9 rho=0.5 parts=21147 \|\|M\|\|=2.68 max\|Susp-rho2SuspK\|=27.5 EN=387.2 \|Smax-rho2SK\|=15.0`; `slope range of g: [-1.9925, -0.5000]` | 2 s |

## Figure 1

`figures/fig1_kn200_front_scallop.py` draws Figure 1 and prints the numbers of its caption
(`7013 points, 95.7% unsupported, regret 16.74%, height 0.57%`). See `figures/README.md`.
