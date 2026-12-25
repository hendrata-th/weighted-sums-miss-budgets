"""Theorem 8 (the supported set) and Proposition 37 (extreme points), size by size; Section 4.1, Appendix B.3.

For each N: the supported points of the exact front of K_N (f(k) = k) against the two main families of
Theorem 8 (near-balanced partitions and two-block partitions; "pred" counts their distinct values, which is
N + floor(N/2) - 1). "extra" is 1 exactly when N = 1 mod 3: the value of (1, 3, ..., 3), which has PC = N - 1
and is printed for N <= 200. "missing" must be 0. The second half of each line counts the extreme supported
points and checks that all of them are near-balanced partitions nb(k) (for N <= 60 the k are listed).

Run:
    python theory_checks/complete_graph/thm8_supported_set.py [N,N,...]     (default 10,13,40,100,200,400; about 3 s)
    python theory_checks/complete_graph/thm8_supported_set.py 1000          (1 to 3 minutes and 4 GB of memory)
Expected output (N = 200 and N = 1000):
    200 sup 299 pred 299 N+floor(N/2)-1 = 299 extra 0 missing 0 | extreme 33 all balanced: True k: 33
    1000 sup 1500 pred 1499 N+floor(N/2)-1 = 1499 extra 1 missing 0 | extreme 81 all balanced: True k: 81
"""
import os, sys
import numpy as np
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify
def val(N, sizes): return (sum(comb(s,2) for s in sizes), sum(s*comb(N-s,2) for s in sizes))
for N in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "10,13,40,100,200,400").split(",")]:
    par = pareto(kn_best_dp(N)); sup, ext = classify(par)
    S = {tuple(p) for p, s in zip(par, sup) if s}; E = {tuple(p) for p, e in zip(par, ext) if e}
    pred = {}
    for k in range(1, N + 1):
        q, r = divmod(N, k); pred[val(N, [q+1]*r + [q]*(k-r))] = f"bal{k}"
    for s in range(1, N // 2 + 1): pred.setdefault(val(N, [s, N - s]), f"two{s}")
    P = set(pred)
    extra = S - P; missing = P - S
    exk = sorted(int(pred[e][3:]) for e in E if e in pred and pred[e].startswith("bal"))
    print(N, "sup", len(S), "pred", len(P), "N+floor(N/2)-1 =", N + N//2 - 1, "extra", len(extra), "missing", len(missing),
          "| extreme", len(E), "all balanced:", all(e in pred and pred[e].startswith("bal") for e in E), "k:", exk if N <= 60 else len(exk), flush=True)
    if extra and N <= 200: print("   extra:", sorted(extra)[:5])
