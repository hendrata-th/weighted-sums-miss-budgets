"""Lemma 28 (triangle identity) and Lemma 29 (two-block line); Appendix B.1.

Lemma 28: Susp = S_max - 2(N-2) PC + 3T for every partition of K_N, with T = sum_i C(s_i, 3).
Lemma 29: Susp >= (N-2)/2 (M - PC), with equality if and only if the partition has at most two blocks.
Both are checked in integers over every integer partition of N for N = 3..30.

Run:
    python theory_checks/complete_graph/lemma28_29_identities.py        (about 0.1 s)
Expected output:
    Lemma 28 violations 0  Lemma 29 violations 0
"""
from math import comb
def parts(n, m=None):
    if m is None: m = n
    if n == 0: yield (); return
    for k in range(min(n, m), 0, -1):
        for p in parts(n - k, k): yield (k,) + p
b1 = b2 = 0
for N in range(3, 31):
    M = comb(N, 2); Smax = N * comb(N - 1, 2)
    for p in parts(N):
        pc = sum(comb(s, 2) for s in p); su = sum(s * comb(N - s, 2) for s in p); T = sum(comb(s, 3) for s in p)
        b1 += su != Smax - 2 * (N - 2) * pc + 3 * T
        d = 2 * su - (N - 2) * (M - pc); b2 += d < 0 or (d == 0) != (len(p) <= 2)
print("Lemma 28 violations", b1, " Lemma 29 violations", b2)
