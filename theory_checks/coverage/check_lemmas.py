"""Numerical checks of the coverage statements of Appendix E and of two lemmas of Appendix D, on random instances.
Evidence, not proof.

Paper statements checked, in this order (one random stream, fixed seed):
  Lemma 60 (share of the window; Proposition 21): the integral formula (quasi-Monte Carlo on the boxes) against Monte
      Carlo over the definition of the window, the closed form W(t) of Lemma 20 at m = 2, and the two-sided bounds;
      "Numbers." paragraph of Appendix E.2: 0.1299, 0.0150, 0.00165, 0.00018 for m = 2, 3, 4, 5 at t = 0.77,
      Delta_i = 0.23; the constants m!/m^m = (m-1)!/m^(m-1); the bounds on 300 random geometries.
  Lemma 59(1),(2) and Lemma 61 on random fronts with 2, 3 and 4 objectives: every front point is the unique optimum
      at its own weight, which lies in the window; outside the window every optimum lies on the boundary.
  Lemma 61: for z* = b + t 1 the ideal-side window is the set of Lemma 59(3).
  Proposition 62 (augmented Tchebycheff, m = 2): outside the window every maximiser is supported, and it is the
      endpoint when w > alpha (s_1 - 1), resp. 1 - w > alpha (s_2 - 1).
  Lemma 53 (stability of fronts) with L = 1.6, l = 0.4: d_H(F(Y), Gamma) against (1 + 2L/l)(delta + eps).
  Lemma 18 (upper transfer) for g(q) = (1 - q)^2, extreme points only (the practical sweep): regret against the
      bounds 2 tau + 2d(1 + 1/l) and 2L(tau + d) + 2d.

  python check_lemmas.py               # about 3 minutes, nothing is written

Expected output: formula 0.12994, 0.01504, 0.00165, 0.00018 (MC 0.13018, 0.01507, 0.00167, 0.00018); 0 violations
everywhere; largest ratio to the bound 0.115 (Lemma 53) and 0.165 / 0.074 (Lemma 18, stealth / damage).
"""
import itertools, math, numpy as np
from scipy.stats import qmc
rng = np.random.default_rng(7)
out = []
def say(*x): print(*x, flush=True)

# ---------------- Lemma 60: formula (quasi-MC on the boxes) vs Monte Carlo of the definition; bounds --------------
def formula(t, D):
    m = len(D); eps = np.array(D) / t; tot = 0.0
    for j in range(m):
        idx = [i for i in range(m) if i != j]
        lo = 1 / (1 + eps[idx]); vol = np.prod(1 - lo)
        S = qmc.Sobol(m - 1, scramble=True, seed=1).random(2 ** 18)
        v = lo + S * (1 - lo)
        tot += vol * np.mean((1 + v.sum(1)) ** (-m))
    return math.factorial(m - 1) * tot

def mc(t, D, n=4_000_000):
    m = len(D); w = rng.dirichlet(np.ones(m), n); a = 0.0; b = np.array(D, float)
    ok = t * w.max(1) <= ((t + b) * w).min(1)           # the form of Lemma 59(3)
    return ok.mean()

def mc_def(t, D, n=2_000_000):
    """Directly from the definition of the window (Appendix E.2) with r = a - t: a = 0, b = D."""
    m = len(D); w = rng.dirichlet(np.ones(m), n); b = np.array(D, float); ok = np.ones(n, bool)
    for j in range(m):
        others = [i for i in range(m) if i != j]
        ok &= w[:, j] * t <= (w[:, others] * (t + b[others])).min(1)
    return ok.mean()

def bounds(t, D):
    m = len(D); e = np.array(D) / t; em1 = sum(np.prod(np.delete(e, j)) for j in range(m))
    lo = math.factorial(m - 1) / m ** m * em1 / (1 + e.max()) ** (m - 1)
    hi = math.factorial(m - 1) / (m - e.sum()) ** m * em1 if e.sum() < m else float("inf")
    return lo, hi

say("Lemma 60 (share of the window) and the Numbers paragraph of Appendix E.2")
for t, D in [(0.77, [0.23, 0.23]), (0.77, [0.23] * 3), (0.77, [0.23] * 4), (0.77, [0.23] * 5), (0.77, [0.23, 0.40]),
             (0.5, [0.1, 0.3, 0.5]), (1.0, [0.05] * 3)]:
    f = formula(t, D); lo, hi = bounds(t, D)
    exact2 = (t * sum(D) + D[0] * D[1]) / ((2 * t + D[0]) * (2 * t + D[1])) if len(D) == 2 else None
    say(f"  m={len(D)} t={t} D={D}: formula {f:.5f}  MC(def) {mc_def(t, D):.5f}  W(t) {exact2 if exact2 is None else round(exact2, 5)}  bounds [{lo:.5f}, {hi:.5f}]  ok {lo <= f + 1e-9 and f <= hi + 1e-9}")
cm = [math.factorial(m - 1) / m ** (m - 1) for m in (2, 3, 4, 5)]; say("  c_m =", [round(c, 5) for c in cm], "vs 1/2, 2/9, 3/32, 24/625 =", [0.5, 2 / 9, 3 / 32, 24 / 625])
bad = 0
for _ in range(300):                                      # bounds on random geometries
    m = rng.integers(2, 5); t = rng.uniform(0.2, 2); D = rng.uniform(0.01, 0.6, m) * t
    f = formula(t, list(D)); lo, hi = bounds(t, list(D)); bad += not (lo <= f * (1 + 1e-6) and f <= hi * (1 + 1e-6))
say(f"  bounds of Lemma 60 on 300 random geometries: {bad} violations")

# ---------------- Lemma 59(1), Lemma 59(2), Lemma 61 on random fronts (m = 2, 3, 4) ----------------------------
def nondom_max(P):
    keep = [i for i, p in enumerate(P) if not any(np.all(q >= p) and np.any(q > p) for q in P)]
    return P[keep]

def Fj(F, j):
    """F^(j) of Appendix E.2: no z in F has z_i > y_i for every i != j."""
    oth = [i for i in range(F.shape[1]) if i != j]
    return {k for k, y in enumerate(F) if not np.any(np.all(F[:, oth] > y[oth], 1))}

viol = dict(L59_1=0, L59_2=0, L61_1=0, L61_2=0); n14 = n18 = 0
for trial in range(60):
    m = [2, 3, 4][trial % 3]
    raw = rng.dirichlet(np.ones(m), 400) ** rng.uniform(0.5, 2) + rng.normal(0, 0.02, (400, m))
    F = nondom_max(np.unique(raw.round(4), axis=0))
    if len(F) < 3: continue
    a, b = F.min(0), F.max(0)
    if np.any(b - a <= 0): continue
    r = a - rng.uniform(0.05, 1.0, m)
    for y in F:                                           # Lemma 59(1)
        w = 1 / (y - r); w /= w.sum(); T = (w * (F - r)).min(1); k = np.flatnonzero(T >= T.max() - 1e-12)
        inW = all(w[j] * (a[j] - r[j]) <= min(w[i] * (b[i] - r[i]) for i in range(m) if i != j) + 1e-12 for j in range(m))
        viol["L59_1"] += not (len(k) == 1 and np.allclose(F[k[0]], y) and inW)
    FJ = [Fj(F, j) for j in range(m)]
    for w in rng.dirichlet(np.ones(m), 400):              # Lemma 59(2)
        js = [j for j in range(m) if w[j] * (a[j] - r[j]) > min(w[i] * (b[i] - r[i]) for i in range(m) if i != j)]
        if not js: continue
        n14 += 1; T = (w * (F - r)).min(1); mx = set(np.flatnonzero(T >= T.max() - 1e-12))
        viol["L59_2"] += not any(mx <= FJ[j] for j in js)
    zs = b + rng.uniform(0.01, 1.0, m)                    # Lemma 61 (ideal side)
    for y in F:
        w = 1 / (zs - y); w /= w.sum(); T = (w * (zs - F)).max(1); k = np.flatnonzero(T <= T.min() + 1e-12)
        inW = all(w[j] * (zs[j] - a[j]) >= max(w[i] * (zs[i] - b[i]) for i in range(m) if i != j) - 1e-12 for j in range(m))
        viol["L61_1"] += not (len(k) == 1 and np.allclose(F[k[0]], y) and inW)
    for w in rng.dirichlet(np.ones(m), 400):
        js = [j for j in range(m) if w[j] * (zs[j] - a[j]) < max(w[i] * (zs[i] - b[i]) for i in range(m) if i != j)]
        if not js: continue
        n18 += 1; T = (w * (zs - F)).max(1); mn = set(np.flatnonzero(T <= T.min() + 1e-12))
        viol["L61_2"] += not any(mn <= FJ[j] for j in js)
say(f"Lemma 59(1),(2) and Lemma 61: {n14} weights outside W, {n18} outside W*; violations {viol}")
# Lemma 61: W* for z* = b + t 1 equals the set of Lemma 59(3) (same t)
ok = True
for _ in range(2000):
    m = rng.integers(2, 5); t = rng.uniform(0.05, 1); D = rng.uniform(0.05, 1, m); w = rng.dirichlet(np.ones(m))
    Wstar = all((t + D[j]) * w[j] >= max(t * w[i] for i in range(m) if i != j) for j in range(m))
    W16 = t * w.max() <= ((t + D) * w).min(); ok &= (Wstar == W16)
say(f"Lemma 61, W* = the set of Lemma 59(3), on 2000 random cases: {ok}")

# ---------------- Proposition 62 (augmented, m = 2) --------------------------------------------------------------
v = dict(a_ws=0, a_e1=0, b_ws=0, b_e2=0); na = nb = 0; extra_ok = True
for trial in range(300):
    raw = rng.dirichlet(np.ones(2), 300) ** rng.uniform(0.3, 3) + rng.normal(0, 0.03, (300, 2))
    F = nondom_max(np.unique(raw.round(4), axis=0))
    if len(F) < 3: continue
    a, b = F.min(0), F.max(0); r = a - rng.uniform(0.01, 1, 2); al = 10 ** rng.uniform(-4, -0.5)
    e1 = F[np.argmax(F[:, 0])]; e2 = F[np.argmax(F[:, 1])]
    wlo = (a[1] - r[1]) / ((a[1] - r[1]) + (b[0] - r[0])); whi = (b[1] - r[1]) / ((b[1] - r[1]) + (a[0] - r[0]))
    o1 = ~np.all(F == e1, 1); o2 = ~np.all(F == e2, 1)
    s1 = np.max((F[o1, 1] - a[1]) / (b[0] - F[o1, 0])); s2 = np.max((F[o2, 0] - a[0]) / (b[1] - F[o2, 1]))
    for w in rng.uniform(0, 1, 200):
        T = np.minimum(w * (F[:, 0] - r[0]), (1 - w) * (F[:, 1] - r[1])) + al * F.sum(1); mx = np.flatnonzero(T >= T.max() - 1e-12)
        if w < wlo:
            na += 1; ws = (w + al) * F[:, 0] + al * F[:, 1]; v["a_ws"] += not all(ws[k] >= ws.max() - 1e-12 for k in mx)
            if w > al * (s1 - 1): v["a_e1"] += not (len(mx) == 1 and np.allclose(F[mx[0]], e1))
        if w > whi:
            nb += 1; ws = al * F[:, 0] + (1 - w + al) * F[:, 1]; v["b_ws"] += not all(ws[k] >= ws.max() - 1e-12 for k in mx)
            if 1 - w > al * (s2 - 1): v["b_e2"] += not (len(mx) == 1 and np.allclose(F[mx[0]], e2))
say(f"Proposition 62: {na} weights below w_lo, {nb} above w_hi; violations {v}")

# ---------------- Lemma 53 (stability with general slopes) -------------------------------------------------------
def make_g(L, l, k=12):
    """piecewise-linear decreasing g on [0,1], g(0)=1, g(1)=0, slopes in [-L, -l] (rejection)."""
    while True:
        x = np.sort(np.r_[0, rng.uniform(0, 1, k - 1), 1]); s = rng.uniform(l, L, k)
        drop = s * np.diff(x)
        if abs(drop.sum() - 1) < 0.25:
            s = s / drop.sum();
            if s.min() >= l and s.max() <= L: return x, np.r_[1, 1 - np.cumsum(s * np.diff(x))]
def dist_to_graph(P, gx, gy, n=4001):
    q = np.linspace(0, 1, n); G = np.c_[q, np.interp(q, gx, gy)]
    return np.array([np.abs(G - p).max(1).min() for p in P]), G
def front_min(P):
    P = P[np.lexsort((P[:, 1], P[:, 0]))]; keep = []; best = np.inf
    for p in P:
        if p[1] < best: keep.append(p); best = p[1]
    return np.array(keep)
def dH(F, gx, gy):
    d1, G = dist_to_graph(F, gx, gy); d2 = np.array([np.abs(F - g).max(1).min() for g in G]); return max(d1.max(), d2.max())
worst = 0; cnt = 0
for trial in range(60):
    L, l = 1.6, 0.4
    gx, gy = make_g(L, l)
    q = rng.uniform(0, 1, 300); X = np.c_[q, np.interp(q, gx, gy)] + rng.uniform(-0.01, 0.01, (300, 2))
    X = np.clip(np.r_[X, X + rng.uniform(0, 0.2, X.shape)], 0, 1)               # plus dominated points
    delta = dH(front_min(X), gx, gy); eps = rng.uniform(0, 0.02)
    Y = np.clip(X + np.c_[np.zeros(len(X)), rng.uniform(-eps, eps, len(X))], 0, 1)   # (b) and (c) hold by construction
    Y = Y[rng.uniform(size=len(Y)) < 0.9]                                       # drop some points: (c) may fail -> re-check
    okc = all(np.any(np.all(Y <= x + np.r_[0, eps] + 1e-12, 1)) for x in X)
    okb = all(np.any(np.all(X <= y + np.r_[0, eps] + 1e-12, 1)) for y in Y)
    if not (okb and okc) or 2 * (delta + eps) >= l: continue
    cnt += 1; worst = max(worst, dH(front_min(Y), gx, gy) / ((1 + 2 * L / l) * (delta + eps)))
say(f"Lemma 53: {cnt} instances with (a)-(c) verified, L=1.6, l=0.4; largest d_H(F(Y),Gamma) / bound = {worst:.3f}")

# ---------------- Lemma 18 (upper transfer), practical sweep = extreme points only -------------------------------
def extreme_min(F):
    """strict vertices of the lower-left convex hull of a minimisation front sorted by x1."""
    h = []
    for p in F:
        while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 1e-15: h.pop()
        h.append(p)
    return np.array(h)
g = lambda q: (1 - q) ** 2; al, be, mu = 0.1, 0.7, 2.0; L, l = 2 * (1 - al), 2 * (1 - be)
worst_st = worst_dm = 0; nst = ndm = 0
for trial in range(40):
    d0 = 10 ** rng.uniform(-4, -2.3); q = rng.uniform(0, 1, 4000)
    X = np.c_[q, g(q)] + rng.uniform(-d0, d0, (4000, 2)); X = np.r_[X, X + rng.uniform(0, 0.05, X.shape)]
    F = front_min(X); gx = np.linspace(0, 1, 2001); d = dH(F, gx, g(gx)); tau = 2 * math.sqrt((1 + L) * d / mu)
    E = extreme_min(F); dist, _ = dist_to_graph(F, gx, g(gx))
    for xs in F:                                                   # stealth: budget sigma = xs2, x* = xs (it is F's optimum)
        sig = xs[1]; opt = F[F[:, 1] <= sig + 1e-15, 0].min(); xstar = F[(F[:, 1] <= sig + 1e-15)][np.argmin(F[F[:, 1] <= sig + 1e-15, 0])]
        qq = np.linspace(0, 1, 20001); cand = qq[np.abs(np.c_[qq, g(qq)] - xstar).max(1) <= d + 1e-12]
        for q0 in cand[[0, -1]] if len(cand) else []:
            if al + tau <= q0 + tau + 2 * d / l <= be - tau:
                nst += 1; r = E[E[:, 1] <= sig + 1e-15, 0].min() - opt
                worst_st = max(worst_st, r / (2 * tau + 2 * d * (1 + 1 / l)))
        phi = xs[0]; xstar = F[F[:, 0] <= phi + 1e-15][np.argmin(F[F[:, 0] <= phi + 1e-15, 1])]; opt = xstar[1]   # damage
        cand = qq[np.abs(np.c_[qq, g(qq)] - xstar).max(1) <= d + 1e-12]
        for q0 in cand[[0, -1]] if len(cand) else []:
            if al + tau <= q0 - tau - 2 * d <= be - tau:
                ndm += 1; r = E[E[:, 0] <= phi + 1e-15, 1].min() - opt
                worst_dm = max(worst_dm, r / (2 * L * (tau + d) + 2 * d))
say(f"Lemma 18 (extreme points only): {nst} stealth and {ndm} damage budget/anchor pairs in range; "
    f"largest regret / bound = {worst_st:.3f} (stealth), {worst_dm:.3f} (damage)")
