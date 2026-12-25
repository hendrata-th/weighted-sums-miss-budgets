"""Theorem 9 (worst-case regret of the generous sweep; Section 4.2, proof in Appendix B.4).

For every N in the range, the worst stealth-budget regret and the worst damage-target regret of the generous
sweep (all supported points) are computed from the exact front of K_N (f(k) = k) and compared with
    R_st(N) = (PC(B2) - PC(B3) - 1) / M,        R_dm(N) = (Susp(B3) - Susp(B2^-)) / S_max,
where B2^- is the Pareto point with the largest PC below PC(B2). The comparison is exact up to 1e-12.

Paper statements covered: the two formulas "for every N >= 8" (the damage formula is proved for N >= 60 and
computed for 8 <= N <= 59, "also to N = 200"); R_st(8) = 4/28; at N = 200 the values 16.7% and 19.3%;
after Proposition 15, "between 16.7% and 17.1% of all pairs ... for 15 <= N <= 200"; and the remark after
the proof that the stealth formula fails at N = 7 and holds at N = 5 and 6.

Columns of the printed lines: N, R_st from the front, R_st from the formula, R_dm from the front, R_dm from
the formula; then PC of the successor of B3 minus PC(B3) (always 1: Step 2 of the proof) and PC(B2) minus
PC of its predecessor B2^-.

Run:
    python theory_checks/complete_graph/thm9_worst_regret.py        (N = 8..200 and 300; about 10 s)
Expected output (first and fifth lines, then lines 7 to 9, then the last line):
    8 0.14286 0.14286 0.14286 0.14286 succ(B3) PC-PC(B3) = 1 PC(B2)-pred PC = 1 OK   R_st = 4/28
    200 0.16744 0.16744 0.19257 0.19257 succ(B3) PC-PC(B3) = 1 PC(B2)-pred PC = 9 OK   R_st = 3332/19900
    mismatches 0
    R_st(N), 15 <= N <= 200: min 0.16667 (N = 16), max 0.17143 (N = 15)
    R_dm(N), 15 <= N <= 200: min 0.16176 (N = 17), max 0.19264 (N = 186)
    N = 7: M * R_st from the front = 2, PC(B2) - PC(B3) - 1 = 3: different
"""
import os, sys
import numpy as np
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify
def nb(N, k): q, r = divmod(N, k); return [q+1]*r + [q]*(k-r)
def val(N, sizes): return (sum(comb(s,2) for s in sizes), sum(s*comb(N-s,2) for s in sizes))
bad = 0; R = {}
for N in list(range(8, 201)) + [300]:
    par = pareto(kn_best_dp(N)); sup, ext = classify(par); P = np.array(par, float); M = comb(N, 2); Smax = P[:, 1].max()
    supP = P[np.array(sup)]
    # stealth-budget regret at each Pareto point's suspicion, and damage-target regret at each Pareto point's PC
    st = max(supP[supP[:, 1] <= s, 0].min() - p for p, s in P) / M
    dm = max(supP[supP[:, 0] <= p, 1].min() - s for p, s in P) / Smax
    pB2, sB2 = val(N, nb(N, 2)); pB3, sB3 = val(N, nb(N, 3))
    i3 = [i for i, (p, s) in enumerate(par) if p == pB3][0]; i2 = [i for i, (p, s) in enumerate(par) if p == pB2][0]
    st_f = (pB2 - par[i3 + 1][0]) / M; dm_f = (sB3 - par[i2 - 1][1]) / Smax
    ok = abs(st - st_f) < 1e-12 and abs(dm - dm_f) < 1e-12
    bad += not ok; R[N] = (st, dm)
    if not ok or N in (8, 12, 60, 120, 200, 300): print(N, round(st, 5), round(st_f, 5), round(dm, 5), round(dm_f, 5), "succ(B3) PC-PC(B3) =", par[i3+1][0] - pB3, "PC(B2)-pred PC =", pB2 - par[i2-1][0], "OK" if ok else "MISMATCH", f"  R_st = {pB2 - pB3 - 1}/{M}", flush=True)
print("mismatches", bad)
# the range quoted after Proposition 15 (values of the exact fronts, equal to the formulas when there is no mismatch)
for j, name in ((0, "R_st"), (1, "R_dm")):
    v = {N: R[N][j] for N in range(15, 201)}; lo = min(v, key=v.get); hi = max(v, key=v.get)
    print(f"{name}(N), 15 <= N <= 200: min {v[lo]:.5f} (N = {lo}), max {v[hi]:.5f} (N = {hi})")
# below the range of the theorem (remark after the proof of the stealth side): the stealth formula holds at
# N = 5 and 6 and fails at N = 7, where (3, 3, 1) is supported and lies strictly between B3 and B2
for N in (5, 6, 7):
    par = pareto(kn_best_dp(N)); sup, ext = classify(par); P = np.array(par, float); M = comb(N, 2)
    supP = P[np.array(sup)]
    st = int(max(supP[supP[:, 1] <= s, 0].min() - p for p, s in P))
    f = val(N, nb(N, 2))[0] - val(N, nb(N, 3))[0] - 1
    print(f"N = {N}: M * R_st from the front = {st}, PC(B2) - PC(B3) - 1 = {f}: {'equal' if st == f else 'different'}")
