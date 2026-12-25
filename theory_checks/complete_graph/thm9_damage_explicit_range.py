"""Theorem 9: values of the stealth formula, and the explicit range of the damage formula (Appendix B.4).

  * R_st(N) = (PC(B2) - PC(B3) - 1) / M as an exact fraction at N = 8, 25, 50, 200 (Section 4.2 quotes
    R_st(8) = 4/28 = 1/7 and 16.7% at N = 200; 833/4975 = 0.16744).
  * "Explicit range" in the proof of the damage side: for every N >= 60,
        Susp(B3) - Susp(Q^-) > max{ 2(N-2)(N^2/24 + N/8), (N-2)(N-1)/2 },
    with Q^- = (ceil(N/2), floor(N/2) - 1, 1). The script evaluates the inequality for 8 <= N <= 5000 and
    prints the smallest and largest N at which it fails. It fails only up to N = 54, so it holds on
    55 <= N <= 5000, which contains the range N >= 60 used in the paper (below 60 the paper relies on the
    computed check, thm9_worst_regret.py).

Run:
    python theory_checks/complete_graph/thm9_damage_explicit_range.py        (about 0.1 s)
Expected output:
    R_st formula at N = 8, 25, 50, 200: 1/7, 17/100, 207/1225, 833/4975
    explicit-range inequality fails at N in (8, 54) -> holds for all N >= 55 (checked to N = 5000)
"""
from fractions import Fraction as F
from math import comb

def susp(parts, N): return sum(s_*comb(N - s_, 2) for s_ in parts)
def nb(kk, N): return [N//kk + (1 if i < N % kk else 0) for i in range(kk)]
def pc(parts): return sum(comb(s_, 2) for s_ in parts)
print("R_st formula at N = 8, 25, 50, 200:", ", ".join(str(F(pc(nb(2,N)) - pc(nb(3,N)) - 1, comb(N,2))) for N in (8, 25, 50, 200)))
fails = [N for N in range(8, 5001) if not susp(nb(3,N),N) - susp([-(-N//2), N//2 - 1, 1],N) > max(2*(N-2)*(N*N/24 + N/8), (N-2)*(N-1)/2)]
print("explicit-range inequality fails at N in", (min(fails), max(fails)) if fails else "none", "-> holds for all N >=", max(fails)+1 if fails else 8, "(checked to N = 5000)")
