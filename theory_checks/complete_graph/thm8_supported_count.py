"""Theorem 8 (the supported set; Section 4.1, proof in Appendix B.3): scan over N.

For every N in a range, compute the exact front of K_N (f(k) = k) by the block-size dynamic program, mark
the supported points by the exact integer hull test, and compare with the theorem:
  * every near-balanced partition nb(1..N) and every two-block partition (s, N-s) is supported;
  * the only other supported point is (1, 3, ..., 3), present exactly when N = 1 mod 3 (N >= 7);
  * the count is N + floor(N/2) - 1 + [N = 1 mod 3, N >= 7].

Run:
    python theory_checks/complete_graph/thm8_supported_count.py [N_lo N_hi]      (default 5 200; about 6 s)
Expected output:
    checked 5 to 200 exceptions: [] 0
"""
import os, sys
import numpy as np
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify
def val(N, sizes): return (sum(comb(s,2) for s in sizes), sum(s*comb(N-s,2) for s in sizes))
lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (5, 200)
bad = []
for N in range(lo, hi + 1):
    par = pareto(kn_best_dp(N)); sup, ext = classify(par)
    S = {tuple(p) for p, s in zip(par, sup) if s}
    pred = {val(N, [N//k+1]*(N%k) + [N//k]*(k-N%k)) for k in range(1, N+1)} | {val(N, [s, N-s]) for s in range(1, N//2+1)}
    extra = S - pred; missing = pred - S
    k3 = val(N, [3]*((N-1)//3) + [1]) if N % 3 == 1 else None
    formula = N + N//2 - 1 + (N % 3 == 1)
    if missing or len(S) != formula or (extra and extra != {k3}): bad.append((N, len(S), formula, sorted(extra), sorted(missing)))
print("checked", lo, "to", hi, "exceptions:", bad[:10], len(bad))
