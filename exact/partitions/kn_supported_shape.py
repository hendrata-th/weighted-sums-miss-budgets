"""How many distinct block sizes do the supported Pareto partitions of K_N use?

Integer-partition enumeration as in kn_frontier.py, keeping every minimising partition at each PC (ties). For
each detector ("lin": f(k) = k, "sq": k^2, "c3": C(k,3)) and each even N up to N_max, the script prints the
largest number of distinct block sizes needed by a supported Pareto point (for each point, the minimum over
its minimising partitions). For f(k) = k the answer is 2, as Theorem 8 requires: near-balanced partitions,
two-block partitions and (1, 3, ..., 3) all use at most two sizes. For k^2 and C(k,3), which the paper does
not treat on K_N, it is 3. data/kn/kn_supported_shape.json is the output for N_max = 40.

Run:
    python exact/partitions/kn_supported_shape.py [N_max] [--out file.json]      (default N_max = 40; about 5 s)
Expected output (last line for each detector):
    lin 40 max distinct sizes among supported: 2
    sq 40 max distinct sizes among supported: 3
    c3 40 max distinct sizes among supported: 3
"""
import sys, json, numpy as np
import os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "graph")]
from kn_frontier import partitions, fval
from common import pareto_from_best, supported_mask
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("N_max", type=int, nargs="?", default=40); ap.add_argument("--out", default=None)
a = ap.parse_args()
res = {}
for kind in ["lin", "sq", "c3"]:
    for N in range(6, a.N_max + 1, 2):
        M = N * (N - 1) // 2; f = [fval(kind, k) for k in range(N + 1)]; best = {}
        for P in partitions(N):
            pc = sum(s * (s - 1) // 2 for s in P)
            sus = sum(s * (s - 1) // 2 * f[N - s] for s in P) + sum(P[i] * P[j] * f[N - P[i] - P[j]] for i in range(len(P)) for j in range(i + 1, len(P)))
            if pc not in best or sus < best[pc][0]: best[pc] = (sus, [P])
            elif sus == best[pc][0]: best[pc][1].append(P)
        arr = np.full(M + 1, np.inf)
        for pc, (s, _) in best.items(): arr[pc] = s
        par = pareto_from_best(arr); sup = supported_mask(par)
        mx = max(min(len(set(P)) for P in best[pc][1]) for (pc, s), ok in zip(par, sup) if ok)
        res[f"{kind}_{N}"] = mx; print(kind, N, "max distinct sizes among supported:", mx, flush=True)
if a.out: json.dump(res, open(a.out, "w"))
