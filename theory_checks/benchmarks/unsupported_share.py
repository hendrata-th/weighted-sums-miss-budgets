"""Share of unsupported points on the exact fronts in the repository: the rows of Table 2 (top) that have exact data.

Paper: Table 2 (top) and Section 1 ("78-91% of the front on the standard bi-objective knapsack benchmarks with 50 to
200 items, 64-75% on small bi-objective TSP instances"); Section 7.1 ("Unsupported points are 38% of the front on our
small graph hosts"); Appendix G ("There 37% of the Pareto points are unsupported, as with f(k) = k (38%)").

  Graph test hosts (48 hosts G(N, rho), N = 10-13)               38%        data/graph/testset.json (f(k) = k: "lin")
  Bi-objective knapsack, n = 50 (PMOCO's benchmark)   46 points, 78%        data/kp/kp50_fronts.json
  Bi-objective knapsack, n = 100, 200            145, 334 points, 87, 91%   data/kp/kp100_fronts.json, kp200_fronts.json
  Bi-objective TSP, n = 10, 11, 13              20, 25, 36 points, 64, 70, 75%   data/tsp/tsp10_fronts.json, tsp11_, tsp13_

The share is pooled: unsupported Pareto points of all instances over all Pareto points (the mean of the per-instance
shares is printed next to it). The supported flags are those stored with the fronts (a point is supported if it
optimises some weighted sum over the front, ties included). The other two rows of the table (K_N at N = 1000, and the
large random and SBM hosts) come from exact/kn_dp.py and from the reference fronts of the large-host experiment.

  python unsupported_share.py          # under a second, nothing is written

Expected output: pooled shares 37.7% (graph hosts), 77.8%, 87.0%, 91.4% (knapsack), 63.5%, 69.9%, 74.6% (TSP), with
46.4, 145.5, 334.4 and 19.9, 25.2, 36.1 Pareto points per instance.
"""
import os, json, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA = os.path.join(ROOT, "data")


def line(name, fronts):
    """fronts: list of (number of Pareto points, number of supported points) per instance."""
    tot = sum(n for n, _ in fronts); uns = sum(n - s for n, s in fronts)
    print(f"{name:42s} instances {len(fronts):3d}  Pareto points per instance {tot / len(fronts):6.2f}  "
          f"unsupported {100 * uns / tot:5.1f}% (pooled), {100 * np.mean([1 - s / n for n, s in fronts]):5.1f}% (mean over instances)")


T = json.load(open(os.path.join(DATA, "graph", "testset.json")))
for f, name in (("lin", "Graph test hosts, f(k) = k"), ("sq", "Graph test hosts, f(k) = k^2")):
    line(name, [(len(h["fr"][f]["pareto"]), int(sum(h["fr"][f]["supported"]))) for h in T])
for n in (50, 100, 200):
    D = json.load(open(os.path.join(DATA, "kp", f"kp{n}_fronts.json")))[:40]
    line(f"Bi-objective knapsack, n = {n}", [(len(h["pareto"]), int(sum(h["supported"]))) for h in D])
for n in (10, 11, 13):
    D = json.load(open(os.path.join(DATA, "tsp", f"tsp{n}_fronts.json")))
    line(f"Bi-objective TSP, n = {n}", [(len(h["pareto"]), int(sum(h["supported"]))) for h in D])
