"""Lemma 31 (pair line), the (PC, T) picture and the exceptional prices lambda_t; Appendix B.1 and B.2.

Symbolic checks (sympy):
  * Lemma 31: for two blocks of total size t split as (u, t-u), T_pair - (t-2)/2 * P_pair = -t(t-1)(t-2)/12,
    independent of u, so every re-split moves along a line of slope (t-2)/2 in the (PC, T) plane;
  * the price-slope map m(lambda) = 2(N-2)/3 - 1/(3 lambda) and its inverse at m = (t-2)/2, which is
    lambda_t = 1/(2N - 1 - 3t/2) (the set Lambda of Theorem 7);
  * the second difference of g(s) = s*C(N-s, 2), used in Step 2 of the proof of Theorem 9;
  * the hull edge from B3 to B2 when 18 divides N (N = 18n): its (PC, T) slope is 5n - 1, an exceptional slope
    (t = 10n), and the three-block partition Q* = (8n, 8n, 2n), which has a pair of total t, is strictly worse
    than B3 there (by 4n^3), so no extra supported point appears on that edge.
Brute force: for which N <= 3000 the slope of the chord B3-B2 is exceptional (t = 2 m_T + 2 an integer in
[2, N]). Besides N = 4, 5, 7 this happens exactly for the multiples of 18. (At N = 7 the point (3,3,1) is
supported and lies strictly between B3 and B2, so the stealth formula of Theorem 9 fails there.)

Run:
    python theory_checks/complete_graph/lemma31_pair_line.py        (about 0.5 s; needs sympy)
Expected output (first and last lines):
    V(B2)-V(B3) = 0
    ties (N, t) up to 3000: [(4, 2), (5, 3), (7, 4), (18, 10), (36, 20), (54, 30)] ... 169 True
"""
import sympy as sp
from math import comb
n = sp.symbols('n', positive=True, integer=True)   # N = 18 n
C2 = lambda s: s*(s-1)/2; C3 = lambda s: s*(s-1)*(s-2)/6
N = 18*n; t = 10*n; mT = 5*n - 1
V = lambda sizes: sp.expand(sum(C3(s) for s in sizes) - mT*sum(C2(s) for s in sizes))
B3 = [6*n]*3; B2 = [9*n]*2; Q = [8*n, 8*n, 2*n]
print("V(B2)-V(B3) =", sp.factor(V(B2) - V(B3)))
print("V(Q*)-V(B3) =", sp.factor(V(Q) - V(B3)))
print("PC(Q*) =", sp.factor(sum(C2(s) for s in Q)), " PC(B3) =", sp.factor(sum(C2(s) for s in B3)), " PC(B2) =", sp.factor(sum(C2(s) for s in B2)))
# Delta^2 of g(s)=s*C(N-s,2) symbolic
s, NN = sp.symbols('s N')
g = lambda x: x*(NN-x)*(NN-x-1)/2
print("Delta^2 g =", sp.factor(sp.expand(g(s+1)+g(s-1)-2*g(s))))
# pair re-split slope in (PC,T): T_pair affine in P_pair with slope (t-2)/2
u, tt = sp.symbols('u t')
P = C2(u) + C2(tt-u); TT = C3(u) + C3(tt-u)
print("T_pair - (t-2)/2 * P_pair =", sp.factor(sp.expand(TT - (tt-2)/2*P)), "(independent of u?)", sp.diff(sp.expand(TT - (tt-2)/2*P), u) == 0)
# lambda <-> slope map: Pen = lam*Susp + PC = lam*Smax + (1-2 lam (N-2)) PC + 3 lam T
lam = sp.symbols('lambda', positive=True); mm = sp.symbols('m')
print("m(lambda) =", sp.simplify((2*lam*(NN-2)-1)/(3*lam)), " ; lambda_t:", sp.solve(sp.Eq((2*lam*(NN-2)-1)/(3*lam), (tt-2)/2), lam))
# brute-force check: the chord B3-B2 has an exceptional slope only for N = 4, 5, 7 and 18 | N
from fractions import Fraction as F
def nbs(N,k): q,r=divmod(N,k); return [q+1]*r+[q]*(k-r)
bad=[]
for N in range(4, 3001):
    B2_, B3_ = nbs(N,2), nbs(N,3)
    dP = sum(comb(x,2) for x in B2_) - sum(comb(x,2) for x in B3_); dT = sum(comb(x,3) for x in B2_) - sum(comb(x,3) for x in B3_)
    t_ = 2*F(dT, dP) + 2
    if t_.denominator == 1 and 2 <= t_ <= N: bad.append((N, int(t_)))
print("ties (N, t) up to 3000:", bad[:6], "...", len(bad), all(N % 18 == 0 for N, _ in bad if N >= 8))
