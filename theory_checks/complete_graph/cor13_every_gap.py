"""Corollary 13 (every gap; Section 4.3): the generous sweep's worst regrets gap by gap.

In the limit, between the consecutive supported points q = 1/(k+1) and q = 1/k (k >= 2), the worst stealth
regret is 1/(k(k+1)) and the worst damage regret is (2k^2 - 1)/(k^2 (k+1)^2): 1/6 and 7/36 for k = 2, then
1/12 and 17/144. The script prints these fractions (the damage value is checked against
(k/(k+1))^2 - ((k-1)/k)^2) and, next to them, the same two regrets measured on the exact fronts of K_N
(f(k) = k) for N = 60, 120, 300, 600: the largest regret of the supported set over the budgets placed at the
Pareto points with PC(nb(k+1)) <= PC < PC(nb(k)). The finite values approach the limits at rate O(1/N).

This check was written for this repository; it recomputes the values from the definitions.

Run:
    python theory_checks/complete_graph/cor13_every_gap.py        (about 10 s, 1 GB of memory; almost all of it N = 600)
Expected output (first two lines after the header):
    k=2  stealth: limit 1/6 = 0.16667 | 0.16893 0.16793 0.16720 0.16694   damage: limit 7/36 = 0.19444 | 0.18667 0.19156 0.19316 0.19382
    k=3  stealth: limit 1/12 = 0.08333 | 0.08418 0.08389 0.08359 0.08347   damage: limit 17/144 = 0.11806 | 0.11650 0.11742 0.11778 0.11795
"""
import os, sys
import numpy as np
from fractions import Fraction as Fr
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify

def nb(N, k): q, r = divmod(N, k); return [q + 1] * r + [q] * (k - r)
def PC(sizes): return sum(comb(s, 2) for s in sizes)

NS = [60, 120, 300, 600]; KS = range(2, 7)
res = {}
for N in NS:
    par = pareto(kn_best_dp(N)); sup, ext = classify(par); P = np.array(par, float); M = comb(N, 2); Smax = P[:, 1].max()
    S = P[np.array(sup)]                                   # supported points, PC ascending, Susp descending
    # regret of the supported set at each Pareto point: stealth budget = its Susp, damage target = its PC
    j = np.searchsorted(-S[:, 1], -P[:, 1], side="left"); st = (S[j, 0] - P[:, 0]) / M        # first supported with Susp <= budget
    i = np.searchsorted(S[:, 0], P[:, 0], side="right") - 1; dm = (S[i, 1] - P[:, 1]) / Smax  # last supported with PC <= target
    for k in KS:
        m = (P[:, 0] >= PC(nb(N, k + 1))) & (P[:, 0] < PC(nb(N, k)))
        res[N, k] = (st[m].max(), dm[m].max())
print("gap k between nb(k+1) and nb(k): limit value | values on the exact fronts of K_N, N =", ", ".join(map(str, NS)))
for k in KS:
    ls, ld = Fr(1, k * (k + 1)), Fr(2 * k * k - 1, k * k * (k + 1) ** 2)
    assert ld == Fr(k, k + 1) ** 2 - Fr(k - 1, k) ** 2
    print(f"k={k}  stealth: limit {ls} = {float(ls):.5f} | " + " ".join(f"{res[N, k][0]:.5f}" for N in NS)
          + f"   damage: limit {ld} = {float(ld):.5f} | " + " ".join(f"{res[N, k][1]:.5f}" for N in NS))
