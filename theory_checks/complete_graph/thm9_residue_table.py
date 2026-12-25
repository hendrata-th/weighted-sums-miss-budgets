"""Theorem 9, the stealth formula by residue of N modulo 6 (Section 4.2), symbolically.

With N = 6m + j, j = 0..5, the script writes down B2 = nb(2) and B3 = nb(3), and prints
  * PC(B2) - PC(B3) - 1 (the numerator of R_st) and M = C(N,2) as polynomials in m, and the limit of their
    ratio, which is 1/6 for every residue;
  * the slope m_T of the chord from B3 to B2 in the (PC, T) plane and the pair total t = 2 m_T + 2 that
    would make this slope exceptional (Appendix B.2): t is an integer only for special m (see
    lemma31_pair_line.py).

Run:
    python theory_checks/complete_graph/thm9_residue_table.py        (about 0.5 s; needs sympy)
Expected output (second and third lines):
    j=0: B2=[3*m, 3*m] B3=[2*m, 2*m, 2*m]
       PC(B2)-PC(B3)-1 = 3*m**2 - 1 ; M = 3*m*(6*m - 1) ; ratio->1/6
"""
import sympy as sp
from math import comb
m = sp.symbols('m', positive=True, integer=True)
C2 = lambda s: s*(s-1)/2; C3 = lambda s: s*(s-1)*(s-2)/6
print("residue table: N = 6m+j")
for j in range(6):
    N = 6*m + j
    # B2 sizes
    B2 = [3*m + j//2 + (j % 2), 3*m + j//2]
    # B3 sizes: N = 3*(2m) + j ; j = 0..5 -> q = 2m + j//3, r = j % 3
    q3 = 2*m + j//3; r3 = j % 3
    B3 = [q3+1]*r3 + [q3]*(3-r3)
    assert sp.simplify(sum(B2) - N) == 0 and sp.simplify(sum(B3) - N) == 0
    PC2 = sum(C2(s) for s in B2); PC3 = sum(C2(s) for s in B3)
    T2 = sum(C3(s) for s in B2); T3 = sum(C3(s) for s in B3)
    dPC = sp.expand(PC2 - PC3); dT = sp.expand(T2 - T3)
    mT = sp.simplify(dT / dPC); t = sp.simplify(2*mT + 2)
    M = sp.expand(N*(N-1)/2)
    print(f"j={j}: B2={B2} B3={B3}")
    print(f"   PC(B2)-PC(B3)-1 = {sp.factor(dPC-1)} ; M = {sp.factor(M)} ; ratio->{sp.limit((dPC-1)/M, m, sp.oo)}")
    print(f"   (PC,T)-slope m_T = {sp.factor(mT)} ; t = 2 m_T + 2 = {sp.factor(t)} = {sp.apart(t, m)}")
