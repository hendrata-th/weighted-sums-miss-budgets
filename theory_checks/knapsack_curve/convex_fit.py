"""Fit of a mu-strongly convex decreasing curve to a finite front (both coordinates minimised), for Lemma 18.

fit(P, mu, K) solves a linear program: a piecewise-linear g on K equally spaced nodes plus the front's own abscissae,
decreasing, with slope increments of at least mu times the local node spacing (discrete mu-strong convexity),
minimising the largest vertical deviation |g(q_i) - s_i| over the front points (q_i, s_i). It then measures the
Hausdorff distance d (Euclidean, both directions, the graph sampled on 4000 points) between the front and the graph.
The fit is crude: the LP minimises the vertical deviation, and d is measured afterwards, so d is an upper bound on the
distance to the best mu-strongly convex curve, not that distance.

Returns (nodes, g, slopes, d), or None if the LP fails. This module is imported by kp_fit_middle.py and
kp_fit_whole.py; it is the same routine as the one used for the real-network fits of Section 7.6.
"""
import numpy as np
from scipy.optimize import linprog


def fit(P, mu, K=400):
    q = np.array([p[0] for p in P]); s = np.array([p[1] for p in P])
    nodes = np.unique(np.concatenate([np.linspace(q.min(), q.max(), K), q])); n = len(nodes)
    # variables: g_0..g_{n-1}, t ; minimise t
    A_ub, b_ub = [], []
    h = np.diff(nodes)
    for j in range(1, n - 1):    # slope_j - slope_{j-1} >= mu * (nodes[j+1]-nodes[j-1])/2
        row = np.zeros(n + 1)
        row[j - 1] += 1 / h[j - 1]; row[j] -= 1 / h[j - 1] + 1 / h[j]; row[j + 1] += 1 / h[j]
        A_ub.append(-row); b_ub.append(-mu * (h[j - 1] + h[j]) / 2)
    for j in range(n - 1):       # decreasing
        row = np.zeros(n + 1); row[j + 1] = 1; row[j] = -1; A_ub.append(row); b_ub.append(0)
    pos = np.searchsorted(nodes, q)
    for i, j in enumerate(pos):  # |g(q_i) - s_i| <= t
        row = np.zeros(n + 1); row[j] = 1; row[n] = -1; A_ub.append(row); b_ub.append(s[i])
        row = np.zeros(n + 1); row[j] = -1; row[n] = -1; A_ub.append(row); b_ub.append(-s[i])
    c = np.zeros(n + 1); c[n] = 1
    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=[(None, None)] * n + [(0, None)], method='highs')
    if r.status != 0: return None
    g = r.x[:n]
    # Hausdorff distance between the finite front and the graph (graph sampled on a fine grid by linear interpolation)
    xs = np.linspace(nodes[0], nodes[-1], 4000); gs = np.interp(xs, nodes, g)
    D = np.sqrt((xs[None, :] - q[:, None]) ** 2 + (gs[None, :] - s[:, None]) ** 2)
    d = max(D.min(1).max(), D.min(0).max())
    sl = np.diff(g) / h
    return nodes, g, sl, d
