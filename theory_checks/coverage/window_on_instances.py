"""The Tchebycheff window of Lemma 20(2) on the benchmark instances, from their exact fronts.

Paper: Section 7.5 ("Seen from the origin, the TSP front covers a Tchebycheff window of 34% on average, against 13% on
knapsack"); Appendix G.1 ("From PMOCO's reference point the front covers a Tchebycheff window of 12% of the weights at
n = 100 and 14% at n = 200. So only about 12 to 14 of 101 conditions land inside it, and about twice as many of
201"); Corollary 22 ("the window varies by instance"); and the window shares of Appendix F.5, "Exact solvers", two
objectives ("the window of Lemma 20 holds 12.6% of the preferences from the origin with raw values and 12.7% with
rescaled ones, and 95.6% from the ideal point either way").

From the origin, the optimum for a weight l on the first objective sits where l f1 = (1 - l) f2, i.e. at l = f2/(f1 + f2),
so the two endpoints of the front give the ends of the window: [a2/(a2 + b1), b2/(b2 + a1)] in the notation of
Lemma 20 for knapsack (maximised), and the same expression at the two endpoints for TSP (minimised, where the origin
lies on the ideal side, Lemma 61). From an ideal-side reference z* (knapsack: the LP bounds U) the window is
[(z2* - b2)/((z2* - b2) + (z1* - a1)), (z2* - a2)/((z2* - a2) + (z1* - b1))]. "Rescaled": objective i divided by U_i.

Data: data/kp/kp50_fronts.json (PMOCO's 40 test instances), kp100_fronts.json and kp200_fronts.json (40 instances
each), data/tsp/tsp13_fronts.json (40 instances).

  python window_on_instances.py        # under a second, nothing is written

Expected output: mean window 0.128 (knapsack n = 50), 0.123 (n = 100), 0.142 (n = 200), 0.338 (TSP n = 13); KP50
shares of the 101 preferences: 12.6% and 12.7% from the origin, 95.6% from the LP-estimated ideal point.
"""
import os, json, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA = os.path.join(ROOT, "data")


def lp_bound(c, w, W):
    """Fractional-knapsack optimum of objective c (an upper bound on the integer optimum)."""
    o = np.argsort(-(c / w)); cs, ws = c[o], w[o]; full = np.cumsum(ws) <= W
    val = cs[full].sum(); rem = W - ws[full].sum()
    if (~full).any(): k = np.argmax(~full); val += cs[k] * rem / ws[k]
    return val


def window_origin(P, maximise):
    """Ends of the window of weights on the first objective, reference point 0."""
    e_1 = P[P[:, 0].argmax() if maximise else P[:, 0].argmin()]      # best in objective 1
    e_2 = P[P[:, 1].argmax() if maximise else P[:, 1].argmin()]      # best in objective 2
    return sorted((e_1[1] / e_1.sum(), e_2[1] / e_2.sum()))


def window_ideal(P, zs):
    """Ends of the window from a reference z* >= b above a maximised front."""
    a = P.min(0); b = P.max(0)
    return (zs[1] - b[1]) / ((zs[1] - b[1]) + (zs[0] - a[0])), (zs[1] - a[1]) / ((zs[1] - a[1]) + (zs[0] - b[0]))


def inside(win, G):
    g = np.arange(G) / (G - 1)
    return int(((g >= win[0]) & (g <= win[1])).sum())


print("Window of Lemma 20(2) seen from the origin, raw objective values; means over instances")
sets = [("knapsack n = 50 ", os.path.join(DATA, "kp", "kp50_fronts.json"), True), ("knapsack n = 100", os.path.join(DATA, "kp", "kp100_fronts.json"), True),
        ("knapsack n = 200", os.path.join(DATA, "kp", "kp200_fronts.json"), True), ("TSP n = 13      ", os.path.join(DATA, "tsp", "tsp13_fronts.json"), False)]
for name, path, mx in sets:
    F = [np.array(h["pareto"], float) for h in json.load(open(path))[:40]]
    win = [window_origin(P, mx) for P in F]; w = np.array([hi - lo for lo, hi in win])
    print(f"  {name}: window {w.mean():.3f} (min {w.min():.3f}, max {w.max():.3f}) -> about {101 * w.mean():.0f} of 101 uniform conditions, {201 * w.mean():.0f} of 201; "
          f"grid weights inside: {np.mean([inside(x, 101) for x in win]):.1f} of 101, {np.mean([inside(x, 201) for x in win]):.1f} of 201")

D = json.load(open(os.path.join(DATA, "kp", "kp50_fronts.json"))); cnt = {k: [] for k in ("origin, raw", "origin, rescaled", "ideal, raw", "ideal, rescaled")}
for h in D:
    X = np.array(h["X"], float); P = np.array(h["pareto"], float)
    U = np.array([lp_bound(X[:, 1], X[:, 0], 12.5), lp_bound(X[:, 2], X[:, 0], 12.5)])
    cnt["origin, raw"].append(inside(window_origin(P, True), 101)); cnt["origin, rescaled"].append(inside(window_origin(P / U, True), 101))
    cnt["ideal, raw"].append(inside(window_ideal(P, U), 101)); cnt["ideal, rescaled"].append(inside(window_ideal(P / U, np.ones(2)), 101))
print("Knapsack n = 50, share of PMOCO's 101 preferences inside the window (ideal = the LP bounds U):")
print("  " + "; ".join(f"{k}: {100 * np.mean(v) / 101:.1f}%" for k, v in cnt.items()))
