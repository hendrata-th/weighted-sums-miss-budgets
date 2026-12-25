"""Lemma 33 (structure at an exceptional price); Appendix B.2.

At every exceptional slope m0 = (t0 - 2)/2, 2 <= t0 <= N, list all minimisers of T - m0*PC over ALL integer
partitions of N (N = 4..22, exact rationals) and confirm that each is (a) near-balanced, (b) a two-block
partition with t0 = N, or (c) of the form (1, b, ..., b) with b = t0 - 1. The second printed line lists the
unbalanced minimisers with at least three blocks that occur: only (1, 3, ..., 3) for N = 1 mod 3, the third
family of Theorem 8.

Run:
    python theory_checks/complete_graph/lemma33_structure.py        (about 0.2 s)
Expected output:
    violations: 0
    unbalanced >=3-block minimisers at exceptional slopes: {7: [(4, (3, 3, 1))], 10: [(4, (3, 3, 3, 1))], ...}
"""
from math import comb
from fractions import Fraction as F
def parts(n, m=None):
    if m is None: m = n
    if n == 0: yield (); return
    for k in range(min(n, m), 0, -1):
        for p in parts(n - k, k): yield (k,) + p
def balanced(p): return max(p) - min(p) <= 1
bad = 0; extra = {}
for N in range(4, 23):
    P = list(parts(N)); PC = [sum(comb(s,2) for s in p) for p in P]; T = [sum(comb(s,3) for s in p) for p in P]
    for t0 in range(2, N + 1):
        m0 = F(t0 - 2, 2); vals = [T[i] - m0 * PC[i] for i in range(len(P))]; v = min(vals)
        for i, p in enumerate(P):
            if vals[i] != v: continue
            ok = balanced(p) or (len(p) == 2 and t0 == N) or (len(p) >= 3 and min(p) == 1 and set(p) - {1} == {t0 - 1} and p.count(1) == 1)
            if not ok: bad += 1; print("VIOLATION", N, t0, p)
            if not balanced(p) and len(p) >= 3: extra.setdefault(N, set()).add((t0, p))
print("violations:", bad); print("unbalanced >=3-block minimisers at exceptional slopes:", {N: sorted(v) for N, v in extra.items()})
