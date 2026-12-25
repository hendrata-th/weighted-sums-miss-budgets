"""Theorem 16 (the practical sweep: one answer per price; Section 4.4, proof in Appendix C.3, Remark 49).

The practical sweep returns only the extreme supported points of K_N (f(k) = k). For N = 8..60 and
N in {80, 100, 150, 200} the script computes its worst stealth-budget and damage-target regrets on the exact
front and compares them with the two lower bounds of the theorem,
    1 - PC(s', N - s') / M   with s' = floor(N/2) - 1,        eta(B2) - 1/N,
written in the code as (M - PC(ceil(N/2)+1, floor(N/2)-1)) / M and (Susp(B2) - C(N-1, 2)) / S_max.

Paper statements covered: "both lower bounds are equalities for 9 <= N <= 60 and N in {80, 100, 150, 200};
at N = 200 the values are 50.2% and 24.6%" (also Table 6, row "Practical sweep (Theorem 16)": 50.2 / 24.6).
The list printed at the end holds every N at which a bound is not attained: only N = 8, where the damage
regret (0.2143) exceeds the bound (0.1607).

Run:
    python theory_checks/complete_graph/thm16_practical_sweep.py        (about 1 s)
Expected output (last three lines):
    200 practical st 0.5025 (formula 0.5025)  dm 0.2463 (formula 0.2463)
    mismatches: [(8, 0.5357, 0.5357, 0.2143, 0.1607)]
    N = 200 in percent: stealth 50.246%, damage 24.626%
"""
import os, sys, math
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify
def worst(par, ans, M, S):
    # par, ans: lists of (PC, Susp) ints; st: budget Susp<=sigma minimise PC; dm: PC<=phi minimise Susp
    st = dm = 0.0
    for pc, s in par:
        best = min([a for a, b in ans if b <= s] + [M]); st = max(st, (best - pc) / M)
        best = min([b for a, b in ans if a <= pc] + [S]); dm = max(dm, (best - s) / S)
    return st, dm
def PC(parts): return sum(x*(x-1)//2 for x in parts)
def SU(parts, N): return sum(x*math.comb(N-x, 2) for x in parts)
bad = []
for N in list(range(8, 61)) + [80, 100, 150, 200]:
    par = pareto(kn_best_dp(N)); sup, ext = classify(par); M = N*(N-1)//2; S = par[0][1]
    E = [p for p, e in zip(par, ext) if e]
    st, dm = worst(par, E, M, S)
    fst = (M - PC([math.ceil(N/2)+1, N//2-1])) / M
    B2 = [math.ceil(N/2), N//2]; fdm = (SU(B2, N) - math.comb(N-1, 2)) / S
    ok = abs(st - fst) < 1e-12 and abs(dm - fdm) < 1e-12
    if not ok: bad.append((N, round(st,4), round(fst,4), round(dm,4), round(fdm,4)))
    if N in (8, 20, 60, 100, 200): print(N, "practical st %.4f (formula %.4f)  dm %.4f (formula %.4f)" % (st, fst, dm, fdm))
print("mismatches:", bad)
print("N = %d in percent: stealth %.3f%%, damage %.3f%%" % (N, 100 * st, 100 * dm))
