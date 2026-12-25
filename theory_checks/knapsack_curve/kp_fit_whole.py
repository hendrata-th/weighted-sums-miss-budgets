"""Whole-front variant of kp_fit_middle.py: the strongly convex curve is fitted to the whole exact knapsack front and
the slopes L, l are read on the middle (10-90% of the range).

Paper: Section 5, after Lemma 18: "The lemma's constants are not informative at these sizes" (the best stealth bound
of Lemma 18 is 200-290% of the range here, against a measured middle regret of 15.3 / 10.1 / 7.4%, see
kp_sweep_middle.py). The distance quoted in the paper (d n ~ 2.6-2.9) is the one of kp_fit_middle.py, fitted on the
middle stretch only; fitted to the whole front, as here, d is larger (d n = 4.6, 6.1, 8.2) because of the steep ends.

Fronts in minimisation form on [0,1]^2 in units of the range; for each mu on a grid, convex_fit.fit gives the curve, its
Hausdorff distance d and its slopes; reported is the fit with the smallest bound 2 tau + 2 d (1 + 1/l),
tau = 2 sqrt((1 + L) d / mu). Means over the first 10 instances of data/kp/kp<n>_fronts.json.

  python kp_fit_whole.py               # about 15 seconds, nothing is written

Expected output:
  n= 50: best stealth bound of Lemma 18, mean 289.8%  (d 9.29%, ...); d x n = 4.64, bound x sqrt(n) = 20.49
  n=100: best stealth bound of Lemma 18, mean 247.4%  (d 6.08%, ...); d x n = 6.08, bound x sqrt(n) = 24.74
  n=200: best stealth bound of Lemma 18, mean 199.8%  (d 4.09%, ...); d x n = 8.19, bound x sqrt(n) = 28.26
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
        Z = np.array(h['pareto'], float); lo = Z.min(0); rg = Z.max(0) - lo
        X = (Z.max(0) - Z) / rg                          # min form, [0,1]^2, x1 = 1 - normalised z1
        P = sorted(map(tuple, X))
        best = None
        for mu in mus:
            f = fit(P, mu, K=300)
            if f is None: continue
            nodes, g, sl, d = f
            mid = (nodes[:-1] >= 0.1) & (nodes[1:] <= 0.9)
            L, l = -sl[mid].min(), -sl[mid].max()
            if l <= 0: continue
            tau = 2 * np.sqrt((1 + L) * d / mu); b = 2 * tau + 2 * d * (1 + 1 / l)
            if best is None or b < best[0]: best = (b, d, mu, L, l, tau)
        out.append(best)
    o = np.array(out)
    print(f'n={n:3d}: best stealth bound of Lemma 18, mean {100*o[:,0].mean():5.1f}%  (d {100*o[:,1].mean():.2f}%, mu {o[:,2].mean():.2f}, L {o[:,3].mean():.2f}, l {o[:,4].mean():.3f}, tau {100*o[:,5].mean():.1f}%); '
          f'd x n = {o[:,1].mean()*n:.2f}, bound x sqrt(n) = {o[:,0].mean()*np.sqrt(n):.2f}', flush=True)
