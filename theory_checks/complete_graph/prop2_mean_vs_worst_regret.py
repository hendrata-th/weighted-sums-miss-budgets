"""Proposition 2 at N = 200: mean regret versus worst regret of the generous sweep on K_N (f(k) = k).

Paper statements covered:
  * Appendix A.1: "at N = 200 the supported set of K_N has mean regret 0.0249, a hypervolume loss of 3.87% of
    HV(F), while its worst stealth regret is 16.7%";
  * Table 6, row "Generous sweep (oracle, Theorem 9)": worst 16.7 / 19.3 and Pareto mean 2.28 / 3.09 (in %),
    and the caption's interval mean 2.49% in both directions.

Floating-point, vectorised version of prop2_hv_identity_exact.py for large N. Prints the integral of the
regret over the whole budget interval in both directions (the mean regret of Definition 1), HV(F), the loss
as a share of HV(F), the Pareto means (budgets placed at the Pareto values) and the worst regrets.

Run:
    python theory_checks/complete_graph/prop2_mean_vs_worst_regret.py [N]      (default N = 200; about 1 s)
Expected output:
    N=200 pts=7013 int r_st=0.02493 int r_dm=0.02493 HV(F)=0.6437 HV-loss ratio=0.0387 Pareto means 0.0228/0.0309 worst 0.1674/0.1926
"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
M = N*(N-1)//2; par = pareto(kn_best_dp(N)); sup, ext = classify(par)
P = np.array(par, float); smax = P[:, 1].max(); X = P[:, 0] / M; Y = P[:, 1] / smax
S = sup.astype(bool)
def tmin(xs, ys, b):  # min x with y <= b, vectorised over b
    if len(xs) == 0: return np.ones_like(b)
    o = np.argsort(ys); ys_s = ys[o]; cm = np.minimum.accumulate(xs[o]); k = np.searchsorted(ys_s, b, side="right")
    return np.where(k > 0, cm[np.maximum(k - 1, 0)], 1.0)
def integ(xs, ys, Sx, Sy):
    cuts = np.unique(np.concatenate([[0.0, 1.0], ys[ys <= 1]])); lo = cuts[:-1]; w = np.diff(cuts)
    return float(((tmin(Sx, Sy, lo) - tmin(xs, ys, lo)) * w).sum())
ist = integ(X, Y, X[S], Y[S]); idm = integ(Y, X, Y[S], X[S])
hvF = integ(X, Y, np.array([]), np.array([]))  # = int (1 - t_X(b)) db = HV(F), since t of the empty set is 1
bp_st = np.mean(tmin(X[S], Y[S], Y) - X); bp_dm = np.mean(tmin(Y[S], X[S], X) - Y)
print(f"N={N} pts={len(P)} int r_st={ist:.5f} int r_dm={idm:.5f} HV(F)={hvF:.4f} HV-loss ratio={ist/hvF:.4f} Pareto means {bp_st:.4f}/{bp_dm:.4f} worst {np.max(tmin(X[S],Y[S],Y)-X):.4f}/{np.max(tmin(Y[S],X[S],X)-Y):.4f}")
