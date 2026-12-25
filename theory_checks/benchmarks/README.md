# Benchmark fronts: unsupported shares and the exact sweep on the small hosts

Checks of the entries of Table 2 (top) that rest on exact fronts, and of the exact-sweep row of Table 5. The fronts
are read from `data/`; only the TSP fronts with 10 and 11 cities are made here.

Each script runs from any directory, prints to standard output and writes a file only when `--out` is given.
Requirements: numpy; numba for `tsp_small_fronts.py`. Commands are given from the repository root; `B` stands for
`theory_checks/benchmarks`. The output of every command is saved in `expected_output/<script>.txt`.

| Paper statement | Script | Command | What it prints | Runtime |
|---|---|---|---|---|
| Table 2 (top): "Bi-objective TSP, n = 10, 11, 13", 20, 25, 36 Pareto points per instance, 64, 70, 75% unsupported (the entries for n = 10 and 11); Section 1: "64–75% on small bi-objective TSP instances" | `tsp_small_fronts.py` | `python B/tsp_small_fronts.py` | n = 10: 19.85 points per instance, 63.5% unsupported; n = 11: 25.25 points, 69.9%; `fronts agree with exact/tsp_exact.py: True` | 25 s |
| Table 2 (top), every row with exact data: graph test hosts 38%; knapsack n = 50: 46 points, 78%; n = 100, 200: 145, 334 points, 87, 91%; TSP n = 10, 11, 13: 20, 25, 36 points, 64, 70, 75%. Appendix G: 37% with f(k) = k² | `unsupported_share.py` | `python B/unsupported_share.py` | pooled shares 37.7% (f(k) = k), 37.4% (k²); 77.8%, 87.0%, 91.4% with 46.4, 145.5, 334.4 points; 63.5%, 69.9%, 74.6% with 19.9, 25.2, 36.1 points | under 1 s |
| Table 5, "Exact sweep (oracle)": 15.5% / 8.1%; Table 1, "Small hosts, N = 10–13": 15.5 / 8.1; Section 7.1: "Unsupported points are 38% of the front on our small graph hosts" | `small_hosts_sweep.py` | `python B/small_hosts_sweep.py` | one line per cell (N, ρ), then `all: st mean 0.155 max 0.509 \| dm mean 0.081 max 0.132` and `unsupported share: 37.7% of all Pareto points (36.5% as a mean over hosts)` | under 1 s |

Notes.

- The shares in the paper are pooled over instances: the unsupported Pareto points of all instances divided by all
  Pareto points. `unsupported_share.py` prints the mean of the per-instance shares next to it (36.5%, 76.0%, 86.3%,
  91.2%, 60.9%, 67.6%, 73.8% in the order of the table above); it is up to 3 points lower.
- TSP instances with 10 and 11 cities: 20 instances per size from PMOCO's instance law (two independent sets of city
  coordinates, uniform in the unit square), drawn as `numpy.random.default_rng(seed).random((20, n, 4))` in single
  precision with seed 0 for n = 10 and seed 1 for n = 11. These are the instance sets behind the numbers in the
  paper. Every tour is enumerated. `data/tsp/tsp10_fronts.json` and `data/tsp/tsp11_fronts.json` hold the instances
  and their fronts in the format of `data/tsp/tsp13_fronts.json` and were written by
  `python B/tsp_small_fronts.py --out data/tsp`. With seed 0 at n = 11 (`python B/tsp_small_fronts.py 11 --seed 0`)
  the front has 26.40 points per instance, 71.6% of them unsupported.
- `small_hosts_sweep.py` uses the 48 hosts and exact fronts of `data/graph/testset.json` (G(N, ρ) with
  N = 10, …, 13 and ρ = 0.5, 0.75, six hosts per cell). The sweep is the generous one.
