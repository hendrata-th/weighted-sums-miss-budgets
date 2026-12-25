# Hosts beyond K_N: block models and Chung–Lu hosts (computed)

The paper's statements about community structure (Section 5) and about degree heterogeneity (Section 9,
Limitations) are computations in the expected-objective model: suspicion is replaced by its expectation over the
random host, and the front of (PC, E Susp) is found exactly by a dynamic program over block compositions. They are
not theorems about realised hosts. Everything is recomputed here; no data file is read.

Each script runs from any directory, prints to standard output and writes a file only when `--out` is given.
Requirements: numpy and numba (`check_stability.py`: numpy only). `kn_practical.py` and the self-check of
`sbm_front.py` import `exact/kn_dp.py`. Runtimes are for one CPU core and include numba's compilation.
Commands are given from the repository root; `H` stands for `theory_checks/hosts`. The output of every command
below is saved in `expected_output/` under the name in the last column. The times in brackets inside those files
depend on the machine.

## Section 5, "Community structure (computed)"

| Paper statement | Script | Command | What it prints | Runtime | Output file |
|---|---|---|---|---|---|
| "The generous sweep's worst stealth regret is 1/6 for r ≥ 1, rises to 28–50% for weak communities (0.55 ≤ r < 1) [...] and falls to about 4% for strong communities (r ≤ 0.2)" (also quoted in Section 7.2) | `ratio_scan.py` | `python H/ratio_scan.py` | one line per contrast r (39 values, n = 60 and 80), then the ranges. n = 60: r ≥ 1: 16.9; 0.55 ≤ r < 1: 28.2–50.3; r ≤ 0.2: 4.2. n = 80: 16.8; 27.6–50.1; 4.2–5.0 (4.2 for r ≤ 0.15) | 1 min | `ratio_scan.txt` |
| "a block-type dynamic program gives the limiting front of the expected objectives"; "the community split is a cheap hull vertex and the partial splits below it are unsupported" | `sbm_front.py` | `python H/sbm_front.py` (`--full` adds n = 120) | `K_N check passed` (all probabilities 1 reproduce the exact K_N front), then seven named structures at n = 40 and 80 with the optimal and the sweep's partitions at the worst budget; e.g. at n = 80, weak communities (0.6, 0.4): 35.3% against the split (40, 40) | 10 s (`--full`: 1.5 min) | `sbm_front.txt`, `sbm_front.full.txt` |
| "The 1/6 of K_N relies on an exact tie" (and Theorem 16: "at N = 200 the values are 50.2% and 24.6%") | `kn_practical.py` | `python H/kn_practical.py` | generous against practical sweep on K_N, N = 40 … 320; at N = 200: 16.7 / 19.3 against 50.2 / 24.6 | 2 s | `kn_practical.txt` |
| Lemma 53 (stability of fronts, used for Theorem 17), general slopes | `check_stability.py` | `python H/check_stability.py` | `272 instances ...; ratio d_H(F(Y),Gamma) / bound: max 0.349, median 0.105` | 8 s | `check_stability.txt` |

The ranges depend a little on the size. `python H/ratio_scan.py 20 50 60` runs the same scan at n = 40, 100 and 120
(9 minutes; output in `expected_output/ratio_scan.n40_n100_n120.txt`):

| n | r ≥ 1 | 0.55 ≤ r < 1 | r ≤ 0.2 | r ≤ 0.15 |
|---|---|---|---|---|
| 40 | 16.8–16.9 | 26.2–50.8 | 4.1–5.0 | 4.1 |
| 60 | 16.9 | 28.2–50.3 | 4.2 | 4.2 |
| 80 | 16.8 | 27.6–50.1 | 4.2–5.0 | 4.2 |
| 100 | 16.8 | 27.2–50.0 | 4.2 | 4.2 |
| 120 | 16.8 | 28.0–49.9 | 4.2–5.0 | 4.2 |

At the contrast r = 0.2 itself the worst stealth regret is 5.0% at n = 40, 80, 120 and 4.2% at n = 60, 100; for
r ≤ 0.15 it is 4.1–4.2% at every size.

## Section 9, Limitations: dense Chung–Lu hosts

"Preliminary computations on dense Chung–Lu hosts suggest that degree heterogeneity shrinks the sweep's worst regret
to a few percent while most of the front stays unsupported. These computations use the expected-objective model
[...] and with continuous degree weights they also assume that optimal attacks split the vertices into intervals of
the degree order, a conjecture we have checked only by brute force on small hosts."

| What is computed | Script | Command | What it prints (generous sweep, worst regret st / dm in %) | Runtime | Output file |
|---|---|---|---|---|---|
| two degree classes, hub fraction φ, degree ratio κ, n = 60 | `cl2.py` | `python H/cl2.py` | st falls from 16.9 (κ = 1) to 2.0 (φ = 0.1, κ = 4) and 2.5 (φ = 0.3, κ = 4); unsupported 86–93% | 2 s | `cl2.txt` |
| the same at n = 120 | `cl2.py` | `python H/cl2.py 120 0.1,0.3 1.1,1.5,3` | 16.4, 14.3, 8.2 (φ = 0.1) and 15.6, 11.1, 2.4 (φ = 0.3); unsupported 92–96% | 35 s | `cl2.n120.txt` |
| three classes with weights x^(−γ), n = 60 | `clm.py` | `python H/clm.py` | γ = 0: 16.9 / 18.7; 0.1: 11.8 / 13.1; 0.25: 1.9 / 5.3; 0.5: 2.5 / 7.9; 1: 2.8 / 12.5; unsupported 85–94% | 1.5 min | `clm.txt` |
| four classes, n = 40 | `clm.py` | `python H/clm.py 4 10 0,0.1,0.25,0.5,1` | 16.9 / 18.2; 9.9 / 10.7; 2.9 / 3.3; 3.1 / 5.5; 4.4 / 9.8; unsupported 77–91% | 1 min | `clm.m4.txt` |
| five classes, n = 40 | `clm.py` | `python H/clm.py 5 8 0.25,0.5,1` | 2.3 / 2.8; 3.8 / 4.4; 4.5 / 9.2; unsupported 80–92% | 6 min | `clm.m5.txt` |
| continuous weights, interval partitions only, n = 50, 100, 200 | `ivdp.py` | `python H/ivdp.py` | at n = 200: γ = 0: 16.74 / 19.26; 0.25: 0.55 / 0.58; 0.5: 0.66 / 0.62; 1: 0.81 / 0.93; unsupported 94–99% | 3 s | `ivdp.txt` |
| the same for small exponents and n = 400 | `ivdp.py` | `python H/ivdp.py 0.1 0.02,0.05,0.1,0.25,1 50,100,200,400` | at n = 400: γ = 0.02: 16.39; 0.05: 14.92; 0.1: 7.02; 0.25: 0.29; 1: 0.41 (st) | 20 s | `ivdp.n400.txt` |
| the interval program against the exact m-class program on m-class hosts | `ivdp.py` | `python H/ivdp.py --check` | five cases, the same number of Pareto values and the same regrets from both programs | 3 s | `ivdp.check.txt` |
| the interval conjecture by brute force: all set partitions of n = 7, …, 11 vertices, 46 hosts with distinct weights | `sorting_check.py` | `python H/sorting_check.py` | per host, the largest difference between the minimum over all partitions and over interval partitions at each PC value; `46 hosts, worst relative difference 1.21e-15` | 1 min | `sorting_check.txt` |

Every script checks itself where it can: `sbm_front.py` against `exact/kn_dp.py` (all probabilities equal to 1),
`clm.py` against `sbm_front.py` (two classes) and against K_N (equal weights), `ivdp.py --check` against `clm.py`.

`sbm_front.py` is also the module the other scripts import (`dp`, `partition_at`, `pareto`, `hull`, `sweep_regret`,
`hv_loss`, `run`). "Generous" is the sweep that returns every supported point, ties included; "practical" returns
the extreme points only. Regrets are worst per-budget regrets with budgets at every Pareto value, stealth in units
of C(n, 2) and damage in units of the largest expected suspicion.

With `--out FILE` the scripts `sbm_front.py`, `ratio_scan.py`, `clm.py`, `cl2.py` and `ivdp.py` write their full
records as JSON (for the block models these include the optimal partitions at the worst budget). No such file is
stored in the repository, since each is regenerated by the command in the table.
