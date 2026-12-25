"""Theorem 12, part 3, a second check: the Pareto points of K_N against a tabulated limit curve.

The limit curve eta* is tabulated from its parametrisation (k parts a and one part b <= a, k = 1..2999; on
[1/2, 1] the line (1 - q)/2) and interpolated linearly. For N = 60, 150, 300, 600 the script prints the
largest |eta - eta*(p)| over the Pareto points of the exact front and N times it. The product stays below
1 (0.58 to 0.70), in line with the O(1/N) distance of Theorem 12(3) (proved constant 6 for this vertical
distance, 20 for the Hausdorff distance).

Run:
    python theory_checks/complete_graph/thm12_curve_check.py        (about 10 s, 1 GB of memory)
Expected output:
    60 Pareto points vs continuum curve: max |diff| 0.0096  N*max|diff| 0.58
    150 Pareto points vs continuum curve: max |diff| 0.0043  N*max|diff| 0.64
    300 Pareto points vs continuum curve: max |diff| 0.0022  N*max|diff| 0.67
    600 Pareto points vs continuum curve: max |diff| 0.0012  N*max|diff| 0.7
"""
import os, sys
import numpy as np
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto
def front_curve():
    Q, S = [np.linspace(0.5, 1, 2001)], [(1 - np.linspace(0.5, 1, 2001))/2]
    for k in range(2, 3000):
        b = np.linspace(0, 1/(k+1), 400); a = (1 - b)/k; q = k*a**2 + b**2; t = k*a**3 + b**3; Q.append(q); S.append(1 - 2*q + t)
    Q = np.concatenate(Q); S = np.concatenate(S); o = np.argsort(Q); return Q[o], S[o]
Qc, Sc = front_curve()
for N in [60, 150, 300, 600]:
    P = np.array(pareto(kn_best_dp(N)), float); M = comb(N, 2); Smax = N*comb(N-1, 2)
    q = P[:, 0]/M; s = P[:, 1]/Smax; d = s - np.interp(q, Qc, Sc)
    print(N, "Pareto points vs continuum curve: max |diff|", round(np.abs(d).max(), 4), " N*max|diff|", round(N*np.abs(d).max(), 2), flush=True)
