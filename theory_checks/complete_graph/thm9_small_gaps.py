"""Theorem 9, small N (Section 4.2; Step 3 of the proof in Appendix B.4): the gaps of the supported set.

For N = 8..13 the script lists the PC values of the supported points of K_N, the largest gap between
consecutive supported points as (width, from, to), the gap from B3 to B2, and the second largest gap.
For N <= 11 the widest gap is the last one, from (N-1, 1) to the one-block partition, which carries no
regret; among the others the gap from B3 to B2 is the widest (at N = 8, B3 = (3,3,2) and B2 = (4,4) have
PC = 7 and 12, a gap of N - 3 = 5, which ties with the two-block gaps). From N = 12 on the gap from B3 to
B2 is the widest of all.

Run:
    python theory_checks/complete_graph/thm9_small_gaps.py        (about 1 s)
Expected output (first line):
    8 M 28 supported PCs [0, 1, 2, 3, 4, 7, 12, 13, 16, 21, 28] | largest gap (7, 21, 28) B3->B2 (7, 12) | 2nd largest (5, 16, 21)
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify
from math import comb
def nb(N, k): q, r = divmod(N, k); return [q+1]*r + [q]*(k-r)
for N in range(8, 14):
    par = pareto(kn_best_dp(N)); sup, ext = classify(par)
    S = [p for p, s in zip(par, sup) if s]
    gaps = [(S[i+1][0] - S[i][0], S[i][0], S[i+1][0]) for i in range(len(S) - 1)]
    g = max(gaps); pB2 = sum(comb(s,2) for s in nb(N,2)); pB3 = sum(comb(s,2) for s in nb(N,3))
    second = sorted(gaps)[-2]
    print(N, "M", comb(N,2), "supported PCs", [p for p, _ in S], "| largest gap", g, "B3->B2", (pB3, pB2), "| 2nd largest", second)
