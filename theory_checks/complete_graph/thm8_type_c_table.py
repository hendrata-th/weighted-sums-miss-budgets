"""The table in the proof of Theorem 8 (Appendix B.3): partitions (1, b, ..., b) with b >= 4 never minimise.

Replace three blocks (1, b, b) by the near-balanced three-block split of 2b + 1. With m0 = (b - 1)/2 the drop
in T - m0*PC is, by residue of b modulo 3 (b = 3c + r),
    c^2 (c - 1)/2,   c^3/2,   c^2 (c + 1)/2,
positive for every b >= 4 and zero at b = 3. Symbolic check (sympy) of the three polynomials, then the exact
values for b = 3..12.

Run:
    python theory_checks/complete_graph/thm8_type_c_table.py        (about 0.3 s; needs sympy)
Expected output (first four lines):
    b=3c+0: V(1,b,b) - V(nb3(2b+1)) = c**2*(c - 1)/2
    b=3c+1: V(1,b,b) - V(nb3(2b+1)) = c**3/2
    b=3c+2: V(1,b,b) - V(nb3(2b+1)) = c**2*(c + 1)/2
    3 0
"""
import sympy as sp
from fractions import Fraction as F
from math import comb
c = sp.symbols('c', integer=True, positive=True)
C2 = lambda s: s*(s-1)/2; C3 = lambda s: s*(s-1)*(s-2)/6
for r in range(3):
    b = 3*c + r; m0 = (b - 1)/2
    h = lambda s: C3(s) - m0*C2(s)
    tot = 2*b + 1                                  # (1, b, b) -> balanced 3 blocks of 2b+1
    q, rr = divmod(2*r + 1, 3)                     # 2b+1 = 6c + 2r + 1 = 3(2c+q) + rr
    sizes = [2*c + q + 1]*rr + [2*c + q]*(3 - rr)
    assert sp.simplify(sum(sizes) - tot) == 0
    d = sp.factor(sp.expand(2*h(b) + h(1) - sum(h(s) for s in sizes)))
    print(f"b=3c+{r}: V(1,b,b) - V(nb3(2b+1)) = {d}")
# numeric: b = 3..12
for b in range(3, 13):
    m0 = F(b-1, 2); h = lambda s: comb(s,3) - m0*comb(s,2)
    q, rr = divmod(2*b+1, 3); sizes = [q+1]*rr + [q]*(3-rr)
    print(b, 2*h(b) + h(1) - sum(h(s) for s in sizes))
