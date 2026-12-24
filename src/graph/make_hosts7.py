"""Round 7 (design7A.md), item 2: hosts7.json = hosts6.json (five power grids, karate, lesmis) plus ten sparse random
diagnostic hosts, two per grid: G(N, M), uniform over graphs with the grid's N and exactly its number of edges M
(so the same mean degree; seeded; edge lists stored).
  python make_hosts7.py [out.json]     # reads data/graph/hosts6.json; writes hosts7.json in the current folder by default"""
import json, os, numpy as np
import sys
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "graph")
H = json.load(open(os.path.join(HERE, "hosts6.json")))
out = dict(H)
for j, g in enumerate(["case30", "case39", "case57", "case118", "case300"]):
    N = H[g]["N"]; d = 2 * len(H[g]["edges"]) / N
    for r in range(2):
        rng = np.random.default_rng(7000 + 10 * j + r)
        iu = np.array(np.triu_indices(N, 1)).T; pick = rng.choice(len(iu), len(H[g]["edges"]), replace=False)
        E = sorted((int(u), int(v)) for u, v in iu[pick])
        out[f"er_{g}_{r}"] = dict(N=N, edges=E, source=f"G(N, M) with N, M of {g}; seed {7000 + 10 * j + r}")
        print(f"er_{g}_{r}", N, len(E), f"mean degree {2 * len(E) / N:.2f} (grid {d:.2f})")
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "hosts7.json", "w"))
