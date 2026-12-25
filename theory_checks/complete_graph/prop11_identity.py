"""Proposition 11 (an exact identity; Section 4.3, proof in Appendix B.5).

For every partition of K_N: eta = 1 - 2p + tau, with p = PC / C(N,2), eta = Susp / S_max, tau = T / C(N,3),
S_max = 3 C(N,3); and the number of red triangles (vertex triples meeting three blocks) is
C(N,3) - (N-2) PC + 2T, so that eta is the average of the edge density and the triangle density of the red
graph. Checked in exact rationals on 2000 random partitions with 3 <= N <= 40 (fixed seed).

Run:
    python theory_checks/complete_graph/prop11_identity.py        (about 0.5 s)
Expected output:
    Proposition 11 + red-triangle count on 2000 random partitions: True
"""
import random
from fractions import Fraction as F
from math import comb

random.seed(1)
ok = True
for _ in range(2000):
    N = random.randint(3, 40); parts = []; r = N
    while r: s_ = random.randint(1, r); parts.append(s_); r -= s_
    PC = sum(comb(s_, 2) for s_ in parts); T = sum(comb(s_, 3) for s_ in parts)
    Susp = sum(s_*comb(N - s_, 2) for s_ in parts); M = comb(N, 2)
    eta = F(Susp, 3*comb(N, 3)); p = F(PC, M); tau = F(T, comb(N, 3))
    tri = sum(parts[i]*parts[j]*parts[l] for i in range(len(parts)) for j in range(i+1, len(parts)) for l in range(j+1, len(parts)))
    ok &= (eta == 1 - 2*p + tau) and (tri == comb(N, 3) - (N-2)*PC + 2*T)
print("Proposition 11 + red-triangle count on 2000 random partitions:", ok)
