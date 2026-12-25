"""Theorem 12, part 1 (the limiting front; Section 4.3): the minimiser that defines h(q).

h(q) = min{ sum x_i^3 : x >= 0, sum x_i = 1, sum x_i^2 = q }. The theorem says that, with k = floor(1/q), the
minimiser has k parts u = (k + sqrt(k((k+1)q - 1))) / (k(k+1)) and one part 1 - ku. The script compares
h(q) = k u^3 + (1 - ku)^3 with a direct numerical minimisation (SLSQP from 60 random starts, 9 coordinates)
at eight values of q.

Run:
    python theory_checks/complete_graph/thm12_minimiser.py        (about 3 s; needs scipy)
Expected output (the difference is at rounding level; the exact figure depends on the scipy version):
    Theorem 12(1): max |numerical min - formula| over 8 values of q: 2.5e-14
"""
import numpy as np
from scipy.optimize import minimize
def h_formula(qq):
    kk = int(np.floor(1/qq + 1e-12)); uu = (kk + np.sqrt(kk*((kk+1)*qq - 1)))/(kk*(kk+1)); return kk*uu**3 + (1-kk*uu)**3
rng = np.random.default_rng(1); worst = 0
for qq in [0.13, 0.2, 0.27, 0.34, 0.41, 0.48, 0.55, 0.8]:
    best = 9
    for _ in range(60):
        z0 = rng.dirichlet(np.ones(9))
        r = minimize(lambda z: np.sum(z**3), z0, method='SLSQP', bounds=[(0, 1)]*9,
                     constraints=[{'type': 'eq', 'fun': lambda z: z.sum() - 1}, {'type': 'eq', 'fun': lambda z: (z**2).sum() - qq}], options={'ftol': 1e-14, 'maxiter': 500})
        if r.success and abs(r.x.sum()-1) < 1e-8 and abs((r.x**2).sum()-qq) < 1e-8: best = min(best, r.fun)
    worst = max(worst, abs(best - h_formula(qq)))
print("Theorem 12(1): max |numerical min - formula| over 8 values of q:", f"{worst:.1e}")
