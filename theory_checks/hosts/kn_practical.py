"""K_N, f(k) = k: worst per-budget regret of the generous sweep (every supported point, ties included) against the
practical sweep (one answer per price = extreme points only).

Paper: Section 5, "Community structure (computed)" ("The 1/6 of K_N relies on an exact tie"), and Theorem 16 in
Section 4.4 ("at N = 200 the values are 50.2% and 24.6%"; the generous sweep has 16.7% / 19.3% at N = 200).
The front is the exact K_N front of exact/kn_dp.py; hull and regrets are those of sbm_front.py, so that the numbers
are computed exactly as for the block models.

  python kn_practical.py               # N = 40, 80, 160, 200, 320 (a few seconds)
  python kn_practical.py 200

Expected output at N = 200: generous st 16.7% dm 19.3% | practical st 50.2% dm 24.6%.
"""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp
from sbm_front import pareto, hull, sweep_regret
for N in [int(x) for x in (sys.argv[1:] or ["40", "80", "160", "200", "320"])]:
    b = kn_best_dp(N).astype(float); b[b >= (1 << 61)] = 1e300
    par = pareto(b); sup, ext = hull(par); M = N * (N - 1) // 2; smax = par[0][1]
    g = sweep_regret(par, sup, M, smax); x = sweep_regret(par, ext, M, smax)
    P = np.array(par)
    print(f"N={N:4d} generous st {100*g[0]:5.1f}% dm {100*g[1]:5.1f}% | practical st {100*x[0]:5.1f}% dm {100*x[1]:5.1f}%"
          f"  (practical worst budget Susp/Smax {P[x[2],1]/smax:.3f}, PC/M {P[x[2],0]/M:.3f})", flush=True)
