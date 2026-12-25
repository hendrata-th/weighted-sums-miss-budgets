"""Proposition 2 (Section 2.2; proof in Appendix A.1): hypervolume loss = mean per-budget regret, in both directions.

Exact check in rational arithmetic on the exact front F of K_N (f(k) = k), with A = S, the supported set
(the generous sweep). Normalised coordinates: x = PC / C(N,2), y = Susp / S_max, both minimised, reference
point (1,1); a budget that nothing meets is charged 1 (Definition 1). For each N the script prints
HV(F) - HV(S), the integral of the stealth regret r_st over budgets, the integral of the damage regret r_dm,
and whether the three are equal as rationals. It also prints the loss as a share of HV(F), and the "Pareto
means" (regret averaged over budgets placed at the Pareto values, the column of that name in Table 6).

Run:
    python theory_checks/complete_graph/prop2_hv_identity_exact.py [N ...]     (default: 10 20 40 100; about 7 s)
Expected output: one line per N, each with "equal=True", e.g.
    N=20: HV(F)-HV(S)=0.024714  int r_st=0.024714  int r_dm=0.024714  equal=True  HV loss ratio=0.0389 ...
"""
import os, sys
import numpy as np
from fractions import Fraction as Fr
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify

def t(B, b):      # min x over B with y <= b, else 1
    v = [x for x, y in B if y <= b]; return min(v) if v else Fr(1)
def s(B, a):      # min y over B with x <= a, else 1
    v = [y for x, y in B if x <= a]; return min(v) if v else Fr(1)
def integral(f, B, X, coord):
    # step functions change only at the coordinates of points; integrate exactly over [0,1]
    cuts = sorted(set([Fr(0), Fr(1)] + [p[coord] for p in X if p[coord] <= 1]))
    tot = Fr(0)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        tot += (f(B, lo) - f(X, lo)) * (hi - lo)     # right-continuous steps: value on [lo, hi) equals value at lo
    return tot
def hv(B):        # area weakly dominated within [0,1]^2
    cuts = sorted(set([Fr(0), Fr(1)] + [x for x, y in B]))
    return sum((1 - s(B, lo)) * (hi - lo) for lo, hi in zip(cuts[:-1], cuts[1:]))

for N in [int(a) for a in sys.argv[1:]] or [10, 20, 40, 100]:
    M = N * (N - 1) // 2; best = kn_best_dp(N); par = pareto(best); sup, ext = classify(par)
    smax = max(y for x, y in par)
    P = [(Fr(int(x), M), Fr(int(y), int(smax))) for x, y in par]; S = [p for p, k in zip(P, sup) if k]
    i1 = integral(t, S, P, 1); i2 = integral(s, S, P, 0); d = hv(P) - hv(S)
    # Pareto means: budgets placed at each Pareto value
    st_bp = np.mean([float(t(S, y) - x) for x, y in P]); dm_bp = np.mean([float(s(S, x) - y) for x, y in P])
    print(f"N={N}: HV(F)-HV(S)={float(d):.6f}  int r_st={float(i1):.6f}  int r_dm={float(i2):.6f}  equal={d == i1 == i2}  "
          f"HV loss ratio={float(d / hv(P)):.4f}  HV(F)={float(hv(P)):.4f}  Pareto means st/dm={st_bp:.4f}/{dm_bp:.4f}", flush=True)
