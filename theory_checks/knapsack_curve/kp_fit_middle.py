"""Distance from the middle of the exact knapsack fronts to a fitted strongly convex curve (n = 50, 100, 200).

Paper: Section 5, after Lemma 18: "On the middle of the exact fronts (10-90% of the range), the distance to a fitted
strongly convex curve is consistent with decay like 1/n (d n ~ 2.6-2.9 at n = 50, 100 and 200) [...] The lemma's
constants are not informative at these sizes."

Each front is put in minimisation form on [0,1]^2 in units of its range (x = (max - z)/range). The fit uses only the
stretch q in [0.1, 0.9] and d is measured there. For each mu on a grid, convex_fit.fit gives a mu-strongly convex
decreasing curve, its Hausdorff distance d to the front and its slopes L, l; the reported fit is the one with the
smallest stealth bound of Lemma 18, 2 tau + 2 d (1 + 1/l) with tau = 2 sqrt((1 + L) d / mu). Also printed: the largest
gap between consecutive front points on the stretch (d is about half of it). Means over the first 10 instances of
data/kp/kp<n>_fronts.json.

  python kp_fit_middle.py              # about 15 seconds (750 small linear programs), nothing is written

Expected output:
  n= 50: middle stretch: d 5.84% (largest point gap 11.19%), best bound 505.6% (...); d x n = 2.92, d x sqrt(n) = 0.41
  n=100: middle stretch: d 2.57% (largest point gap 4.98%), best bound 289.3% (...); d x n = 2.57, d x sqrt(n) = 0.26
  n=200: middle stretch: d 1.45% (largest point gap 2.81%), best bound 266.3% (...); d x n = 2.89, d x sqrt(n) = 0.20
"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from convex_fit import fit
PK = os.path.join(ROOT, "data", "kp")
mus = np.geomspace(0.05, 50, 25)
for n in (50, 100, 200):
    F = json.load(open(os.path.join(PK, f'kp{n}_fronts.json')))[:10]
    out = []
    for h in F:
        Z = np.array(h['pareto'], float); rg = Z.max(0) - Z.min(0)
        X = (Z.max(0) - Z) / rg
        P = sorted(tuple(x) for x in X if 0.1 <= x[0] <= 0.9)
        q = np.array([p[0] for p in P]); s = np.array([p[1] for p in P])
        gap = np.sqrt(np.diff(q) ** 2 + np.diff(s) ** 2).max()
        best = None
        for mu in mus:
            f = fit(P, mu, K=300)
            if f is None: continue
            nodes, g, sl, d = f
            L, l = -sl.min(), -sl.max()
            if l <= 0: continue
            tau = 2 * np.sqrt((1 + L) * d / mu); b = 2 * tau + 2 * d * (1 + 1 / l)
            if best is None or b < best[0]: best = (b, d, mu, L, l, tau, gap)
        out.append(best)
    o = np.array(out)
    print(f'n={n:3d}: middle stretch: d {100*o[:,1].mean():.2f}% (largest point gap {100*o[:,6].mean():.2f}%), best bound {100*o[:,0].mean():5.1f}% '
          f'(mu {o[:,2].mean():.2f}, L {o[:,3].mean():.2f}, l {o[:,4].mean():.3f}, tau {100*o[:,5].mean():.1f}%); d x n = {o[:,1].mean()*n:.2f}, d x sqrt(n) = {o[:,1].mean()*np.sqrt(n):.2f}', flush=True)
