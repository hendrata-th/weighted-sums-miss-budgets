"""Theorem 7 (balanced optimality; Section 4.1, proof in Appendix B.2).

On K_N with f(k) = k: for every price lambda outside the finite set Lambda = {1/(2N-1-3t/2): t = 2..N},
every optimal partition of Pen_lambda = lambda*Susp + PC is near-balanced (all block sizes in {q, q+1}).
For N = 3..32 the script enumerates every integer partition of N and, on a grid of exact rational prices
that avoids Lambda, lists all minimisers and tests that each is near-balanced. It also checks, for every pair
total t, the quadratic coefficient kappa(t) = 1 + lambda*(3t/2 + 1 - 2N) of psi(u) = c(u) + c(t-u), where
c(s) = lambda*g(s) + C(s,2) is the cost of a block of size s (the pair rules of Lemma 32).

Run:
    python theory_checks/complete_graph/thm7_balanced_optimality.py       (about 35 s)
Expected output:
    optimal partitions checked: 13217 violations: 0
"""
import os, sys
from fractions import Fraction as Fr
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact", "partitions"))
from kn_frontier import partitions

def g(N, s): return s * comb(N - s, 2)
def h(s): return comb(s, 2)
def kind(P):
    if max(P) - min(P) <= 1: return "balanced"
    return "OTHER"

bad = 0; checked = 0
for N in range(3, 33):
    parts = list(partitions(N)); S = [sum(g(N, s) for s in P) for P in parts]; C = [sum(h(s) for s in P) for P in parts]
    exc = {Fr(1) / (Fr(2 * N - 1) - Fr(3 * t, 2)) for t in range(2, N + 1) if Fr(2 * N - 1) - Fr(3 * t, 2) > 0}
    # psi check
    for t in range(2, N + 1):
        for lam in [Fr(1, 7), Fr(3, 100)]:
            c = lambda s: lam * g(N, s) + h(s)
            psi = [c(u) + c(t - u) for u in range(1, t)]
            if len(psi) >= 3:
                d2 = psi[2] - 2 * psi[1] + psi[0]          # second difference = 2 * quadratic coefficient
                assert d2 == 2 * (1 + lam * (Fr(3 * t, 2) + 1 - 2 * N)), (N, t)
    # optimum structure on a grid of lambdas (exact rationals), avoiding exceptional values
    lams = sorted(set([Fr(k, 4000) for k in range(1, 400)] + [Fr(1, k) for k in range(1, 3 * N)]))
    for lam in lams:
        if lam in exc: continue
        vals = [lam * s + c for s, c in zip(S, C)]; m = min(vals)
        for P, v in zip(parts, vals):
            if v == m:
                checked += 1
                if kind(P) == "OTHER": bad += 1; print("counterexample", N, lam, P)
print("optimal partitions checked:", checked, "violations:", bad)
