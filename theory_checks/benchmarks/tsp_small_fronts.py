"""Exact fronts of small bi-objective TSP instances (n = 10 and 11) and their share of unsupported points.

Paper: Table 2 (top), row "Bi-objective TSP, n = 10, 11, 13: 20, 25, 36 Pareto points; 64, 70, 75% unsupported", and
Section 1 ("64-75% on small bi-objective TSP instances"). The n = 13 instances are the 40 instances of
data/tsp/tsp13_fronts.json (see unsupported_share.py); this script makes the n = 10 and n = 11 rows.

Instances: PMOCO's bi-objective TSP law (two independent sets of city coordinates, uniform in the unit square; the
two objectives are the two tour lengths), 20 instances per size, drawn as
numpy.random.default_rng(seed).random((20, n, 4)) and stored in single precision, with seed 0 at n = 10 and seed 1 at
n = 11 (the instance sets behind the numbers in the paper). Fronts: every tour is enumerated (city 0 fixed, Heap's
algorithm, each undirected tour once). A point is supported if it minimises some weighted sum over the front (ties
count as supported).
The fronts are cross-checked against the independent enumeration of exact/tsp_exact.py.

  python tsp_small_fronts.py           # n = 10 and 11: about 25 seconds (1.8 million tours per instance at n = 11)
  python tsp_small_fronts.py --out DIR # also write DIR/tsp10_fronts.json and DIR/tsp11_fronts.json
                                         (the copies in data/tsp/ were written this way)
  python tsp_small_fronts.py 11 --seed 0   # another instance set (seed 0 at n = 11 gives 26.40 points, 71.6%)

Expected output:
  TSP n=10: 20 instances (seed 0), Pareto points per instance 19.85, unsupported 63.5%
  TSP n=11: 20 instances (seed 1), Pareto points per instance 25.25, unsupported 69.9%
"""
import os, sys, json, argparse, numpy as np
from numba import njit

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))


@njit(cache=True)
def tsp_all(D1, D2):
    n = D1.shape[0]; perm = np.arange(1, n)       # city 0 fixed; enumerate permutations of the rest (Heap's algorithm)
    m = n - 1; c = np.zeros(m, np.int64)
    out = []
    def cost(perm):
        a = D1[0, perm[0]] + D1[perm[-1], 0]; b = D2[0, perm[0]] + D2[perm[-1], 0]
        for i in range(m - 1): a += D1[perm[i], perm[i + 1]]; b += D2[perm[i], perm[i + 1]]
        return a, b
    res = np.empty((1, 2)); best = []
    a, b = cost(perm); xs = [a]; ys = [b]
    i = 0
    while i < m:
        if c[i] < i:
            if i % 2 == 0: perm[0], perm[i] = perm[i], perm[0]
            else: perm[c[i]], perm[i] = perm[i], perm[c[i]]
            a, b = cost(perm)
            if perm[0] < perm[-1]: xs.append(a); ys.append(b)   # each undirected tour once
            c[i] += 1; i = 0
        else:
            c[i] = 0; i += 1
    return np.array(xs), np.array(ys)


def pareto(xs, ys):
    o = np.lexsort((ys, xs)); P = []; best = np.inf
    for k in o:
        if ys[k] < best - 1e-12: P.append((float(xs[k]), float(ys[k]))); best = ys[k]
    return P                                   # sorted by x ascending, y descending


def supported(P, tol=1e-9):
    """Point i is supported iff it lies on the lower-left convex hull of P (ties within tol count as supported)."""
    n = len(P); ok = []
    for i in range(n):
        lo, hi, good = 0.0, np.inf, True       # weights (1, t), t >= 0: need x_i + t y_i <= x_j + t y_j for all j
        for j in range(n):
            if j == i: continue
            a = P[i][1] - P[j][1]; b = P[i][0] - P[j][0]          # need b + t a <= 0
            if abs(a) < 1e-15:
                if b > tol: good = False; break
                continue
            bd = -b / a
            if a > 0: hi = min(hi, bd + tol)
            else: lo = max(lo, bd - tol)
        ok.append(good and lo <= hi)
    return np.array(ok)


SEEDS = {10: 0, 11: 1}                      # the instance sets of Table 2


def instances(n, inst=20, seed=0):
    """The instances and their exact fronts."""
    rng = np.random.default_rng(seed)
    X = rng.random((inst, n, 4)).astype(np.float32); fronts = []
    for b in range(inst):
        D1 = np.linalg.norm(X[b, :, None, :2] - X[b, None, :, :2], axis=-1).astype(float)
        D2 = np.linalg.norm(X[b, :, None, 2:] - X[b, None, :, 2:], axis=-1).astype(float)
        fronts.append(pareto(*tsp_all(D1, D2)))
    return X, fronts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", type=int, nargs="*", help="numbers of cities; default 10 11")
    ap.add_argument("--seed", type=int, default=None, help="instance seed (default: 0 at n = 10, 1 at n = 11, else 0)")
    ap.add_argument("--out", default=None, help="directory for tsp<n>_fronts.json")
    a = ap.parse_args()
    from tsp_exact import tsp_front
    for n in a.sizes or [10, 11]:
        seed = SEEDS.get(n, 0) if a.seed is None else a.seed
        X, fronts = instances(n, seed=seed); rows = []; agree = True
        for b, P in enumerate(fronts):
            sup = supported(P); rows.append(dict(X=X[b].astype(float).tolist(), pareto=[list(p) for p in P], supported=[bool(s) for s in sup]))
            Q = tsp_front(X[b])                # independent enumeration, distances in double precision
            agree &= len(Q) == len(P) and bool(np.allclose(np.array(Q), np.array(P), atol=1e-5))
        tot = sum(len(r["pareto"]) for r in rows); uns = sum(len(r["supported"]) - sum(r["supported"]) for r in rows)
        print(f"TSP n={n}: {len(rows)} instances (seed {seed}), Pareto points per instance {tot / len(rows):.2f}, unsupported {100 * uns / tot:.1f}%"
              f"  (fronts agree with exact/tsp_exact.py: {agree})", flush=True)
        if a.out: json.dump(rows, open(os.path.join(a.out, f"tsp{n}_fronts.json"), "w"))
