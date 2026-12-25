"""PMOCO's two-objective knapsack geometry, measured on the exact fronts, and the numbers that Lemma 20 and
Corollary 22 give for it.

Paper: Section 6.2 (after Lemma 20: "the front spans about [0.77, 1] of the LP bound in each objective [...] t = 0.77,
Delta_i = 0.23, and only 13% of weights (the window [0.435, 0.565]) can reach the interior; budgets on [0, U] reach
23%"; "The rule": "This raises the share from 23% to 81% on PMOCO's instances"; after Corollary 22: "at most about 14
distinct interior points [...] 46 Pareto values on average, 44 of them interior [...] at least about 330
preferences") and Remark 58 in Appendix E.1 (W = 0.130, unit-range budgets 0.23).

Data: PMOCO's 40 KP50 test instances with their exact fronts (data/kp/kp50_fronts.json; item = (weight, value 1,
value 2), capacity 12.5). U_i is the LP (fractional-knapsack) bound of objective i. The front-range budgets are those
of the training code (src/kp/kp_learn.py, budget_range): b in [l, U_2], where l is z_2 at the LP optimum of z_1,
lowered by 20% of the range; two LP solves, no exact solver.

  python kp50_geometry.py              # under a second, nothing is written

Expected output: a/U = 0.774, 0.771 and b/U = 0.997, 0.996; W(t) = 0.1299 with window [0.4350, 0.5650]; budget shares
0.226 and 0.807; 46.4 Pareto values per instance, 44.4 interior; Corollary 22: 14.0 points, 331.9 weights.
"""
import os, json, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA = os.path.join(ROOT, "data")
CAP = 12.5; MARGIN = 0.2


def lp_bound(c, w, W):
    """Fractional-knapsack optimum of objective c (an upper bound on the integer optimum)."""
    o = np.argsort(-(c / w)); cs, ws = c[o], w[o]; full = np.cumsum(ws) <= W
    val = cs[full].sum(); rem = W - ws[full].sum()
    if (~full).any(): k = np.argmax(~full); val += cs[k] * rem / ws[k]
    return val


def obj2_at_lp1(c1, c2, w, W):
    """Value of objective 2 at the fractional (LP) optimum of objective 1."""
    o = np.argsort(-(c1 / w)); ws, v2 = w[o], c2[o]
    return (np.clip((W - (np.cumsum(ws) - ws)) / ws, 0, 1) * v2).sum()


def W_of(t, d1, d2):
    """Length of the window of Lemma 20(2) from the reference a - t(1, 1)."""
    return (t * (d1 + d2) + d1 * d2) / ((2 * t + d1) * (2 * t + d2))


D = json.load(open(os.path.join(DATA, "kp", "kp50_fronts.json")))
rows = []
for h in D:
    X = np.array(h["X"], float); w, v1, v2 = X[:, 0], X[:, 1], X[:, 2]
    P = np.array(h["pareto"], float); a = P.min(0); b = P.max(0)
    U1 = lp_bound(v1, w, CAP); U2 = lp_bound(v2, w, CAP)
    lo0 = obj2_at_lp1(v1, v2, w, CAP); lo = max(lo0 - MARGIN * (U2 - lo0), 0.0)      # the budget range is [lo, U2]
    unit = (b[1] - a[1]) / U2                                    # Lemma 20(3): c uniform on [0, 1], budget z2 >= c U2
    front = (min(b[1], U2) - max(a[1], lo)) / (U2 - lo)          # Lemma 20(3): budgets uniform on [lo, U2]
    rows.append((a[0] / U1, a[1] / U2, b[0] / U1, b[1] / U2, unit, front, len(P), lo > a[1]))
r = np.array(rows, float); m = r.mean(0)

print(f"PMOCO's KP50 test instances: {len(D)} exact fronts; U_i = LP bound of objective i; means over instances")
print(f"front range in units of U_i: a/U = {m[0]:.3f}, {m[1]:.3f}; b/U = {m[2]:.3f}, {m[3]:.3f}      (paper: about [0.77, 1])")
t, d = 0.77, 0.23
print(f"Lemma 20(2) at t = {t}, Delta_1 = Delta_2 = {d}: W(t) = {W_of(t, d, d):.4f}, window [{t / (2 * t + d):.4f}, {(t + d) / (2 * t + d):.4f}], "
      f"upper bound (D1 + D2)/(4t) + D1 D2/(4t^2) = {2 * d / (4 * t) + d * d / (4 * t * t):.4f}      (paper: 13%, [0.435, 0.565])")
print(f"Lemma 20(3), budgets z2 >= c U2 with c uniform on [0, 1]: share Delta_2/U_2 = {m[4]:.3f}      (paper: 23%)")
print(f"Lemma 20(3), budgets uniform on the front's range [l, U_2]: share {m[5]:.3f}, worst instance {r[:, 5].min():.3f}; "
      f"l lies above the front's low end on {int(r[:, 7].sum())} of {len(D)} instances      (paper: 81%)")
k = m[6] - 2
print(f"Pareto values per instance: {m[6]:.1f}; interior (without the two endpoints): {k:.1f}      (paper: 46, 44)")
W = W_of(t, d, d); G = 101
print(f"Corollary 22 at W = {W:.4f}: G = {G} equally spaced weights return at most W (G - 1) + 1 = {W * (G - 1) + 1:.1f} distinct interior points; "
      f"k = 44 interior points need G >= 1 + (k - 1)/W = {1 + 43 / W:.1f} weights      (paper: about 14, at least about 330)")
