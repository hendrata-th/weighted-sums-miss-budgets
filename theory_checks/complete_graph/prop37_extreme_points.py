"""Proposition 37 (extreme points; Appendix B.3): the extreme supported points are the endpoints of runs.

A run is a maximal set of near-balanced partitions nb(k) whose block sizes all lie in {q, q+1} for one q.
For every N from 5 to N_max the script compares the extreme points of the exact front of K_N (vertices of
the lower convex hull, exact integer test) with the values of nb(k) for k the first or the last of a run
(k = 1 and k = N are run endpoints too).

Run:
    python theory_checks/complete_graph/prop37_extreme_points.py [N_max]      (default 120; about 2 s)
Expected output:
    extreme = run endpoints, exceptions: 0
"""
import os, sys
import numpy as np
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify
def nb(N, k): q, r = divmod(N, k); return [q+1]*r + [q]*(k-r)
def val(N, sizes): return (sum(comb(s,2) for s in sizes), sum(s*comb(N-s,2) for s in sizes))
bad = []
for N in range(5, (int(sys.argv[1]) if len(sys.argv) > 1 else 120) + 1):
    par = pareto(kn_best_dp(N)); sup, ext = classify(par)
    E = {tuple(p) for p, e in zip(par, ext) if e}
    ks = set()
    for q in range(1, N + 1):
        run = [k for k in range(1, N + 1) if any(s in (q, q + 1) for s in nb(N, k)) and set(nb(N, k)) <= {q, q + 1}]
        if run: ks |= {min(run), max(run)}
    Ep = {val(N, nb(N, k)) for k in ks}
    if E != Ep: bad.append((N, len(E), len(Ep), sorted(k for k in range(1,N+1) if val(N, nb(N,k)) in E)[:20], sorted(ks)[:20]))
print("extreme = run endpoints, exceptions:", len(bad)); [print(b) for b in bad[:6]]
