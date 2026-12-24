"""Table 6 (transfer to the complete host K_N) and the paragraph "Transfer to K_N up to N = 200" of Section 7.2.

Regenerates
  - Table 6: for every arm, the number of (seed, checkpoint) pairs out of 20 whose archive beats the exact generous
    sweep in both directions at N = 20, 40, 80, 120, 200; at N = 200 the worst regret r_st / r_dm and the regret
    averaged over the Pareto budgets, as means over the 20 pairs; the two sweeps' rows; the caption's interval mean;
  - Section 7.2, "Transfer to K_N up to N = 200": the factor by which the budget policy beats the sweep, and that it
    also wins on the Pareto-mean regret;
  - the caption of Figure 1: the number of Pareto points of K_200 and the share of them that is unsupported.

Reads
    results/graph_kn_transfer/round03/kn3_N<N>_t<step>.json     policies of the large set-up on K_N (5 seeds, steps
                                                                2k, 4k, 8k, 12k): arms big-* (size input N/32) and
                                                                bigNF-* (no size input); also the generous sweep
    results/graph_kn_transfer/round04/kn4cap_N<N>_t<step>.json  the size-input arms re-scored with the input clamped
                                                                at its training maximum 1.5 (N = 120, 200); also
                                                                the practical sweep (one answer per price)
The exact front of K_200 is also recomputed here by the dynamic program over block sizes (as exact/kn_dp.py, in
numpy): it gives the sweeps' rows a second time and the interval mean of the caption (the regret averaged over the
whole budget interval, which the result files do not hold).

Regrets are in % of C(N,2) pairs (stealth) and of the largest suspicion (damage). A statement of the form "about x"
is counted as reproduced when the recomputed value lies within 15% of x.

    python tables/table06_kn_transfer.py [--results DIR] [--json FILE]
"""
import glob, json, os, re, sys, collections
import numpy as np
from _check import Check, options

RES = options()[0]


def merged(rnd, pattern):
    """{N: {method: scores}} from all files of one round (one file per N and training step)."""
    kn = collections.defaultdict(dict); files = sorted(glob.glob(os.path.join(RES, "graph_kn_transfer", rnd, pattern)))
    if not files: sys.exit(f"no graph_kn_transfer/{rnd}/{pattern} under the results folder")
    for f in files:
        for r in json.load(open(f)): kn[r["N"]].update({k: v for k, v in r.items() if k != "N"})
    return kn


def pairs(d, arm, suffix=""):
    """Archive scores of the 20 (seed, checkpoint) pairs of one arm."""
    return [v for k, v in d.items() if re.fullmatch(re.escape(arm) + r"-t\d+" + suffix + r"_s\d+_arch", k)]


def beats(vs, o):
    return sum(v["st_max"] < o["st_max"] and v["dm_max"] < o["dm_max"] for v in vs)


def kn_front(N):
    """Exact Pareto front of K_N for f(k) = k: a partition into blocks of sizes s_i has PC = sum C(s_i, 2) and
    Susp = sum s_i C(N - s_i, 2), so min Susp for every PC is an unbounded-knapsack DP over block sizes."""
    M = N * (N - 1) // 2; INF = np.int64(1) << 62
    D = np.full((N + 1, M + 1), INF, np.int64); D[0, 0] = 0
    for s in range(1, N + 1):
        g = s * ((N - s) * (N - s - 1) // 2); c = s * (s - 1) // 2
        for n in range(s, N + 1):
            src = D[n - s, :M + 1 - c]
            np.minimum(D[n, c:], np.where(src < INF, src + g, INF), out=D[n, c:])
    best = D[N]; pc = np.nonzero(best < INF)[0]; su = best[pc]
    keep = su < np.concatenate([[INF], np.minimum.accumulate(su)[:-1]])
    return [(int(a), int(b)) for a, b in zip(pc[keep], su[keep])]


def classify(par):
    """Exact lower convex hull of the front. Returns (supported mask, extreme mask): the generous sweep returns every
    supported point (ties on hull edges included), the practical sweep one answer per price (hull vertices)."""
    hull = []
    for i, (x, y) in enumerate(par):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = par[hull[-2]], par[hull[-1]]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= 0: hull.pop()
            else: break
        hull.append(i)
    ext = np.zeros(len(par), bool); ext[hull] = True; sup = ext.copy()
    for a, b in zip(hull[:-1], hull[1:]):
        (x1, y1), (x2, y2) = par[a], par[b]
        for i in range(a + 1, b):
            x, y = par[i]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) == 0: sup[i] = True
    return sup, ext


def tmin(xs, ys, b):
    """min x over the points with y <= b (1 if there is none), for every budget b."""
    o = np.argsort(ys); cm = np.minimum.accumulate(xs[o]); k = np.searchsorted(ys[o], b, side="right")
    return np.where(k > 0, cm[np.maximum(k - 1, 0)], 1.0)


def sweep_regrets(X, Y, S):
    """Regret of the subset S of the front (X, Y), budget on Y, loss in X: worst, mean over the Pareto budgets,
    and mean over the whole budget interval [0, 1]."""
    r = tmin(X[S], Y[S], Y) - X
    cuts = np.unique(np.concatenate([[0.0, 1.0], Y])); lo = cuts[:-1]
    return float(r.max()), float(r.mean()), float(((tmin(X[S], Y[S], lo) - tmin(X, Y, lo)) * np.diff(cuts)).sum())


c = Check("Table 6 and Section 7.2, transfer to K_N")
kn, cap = merged("round03", "kn3_N*_t*.json"), merged("round04", "kn4cap_N*_t*.json")
NS = (20, 40, 80, 120, 200)
gen, prac = kn[200]["oracle_ws"], cap[200]["oracle_ext"]
c.add("generous sweep, N = 200: worst rst / rdm", "16.7 / 19.3", (100 * gen["st_max"], 100 * gen["dm_max"]))
c.add("generous sweep, N = 200: Pareto mean", "2.28 / 3.09", (100 * gen["st_mean"], 100 * gen["dm_mean"]), "{:.2f}")
c.add("practical sweep, N = 200: worst rst / rdm", "50.2 / 24.6", (100 * prac["st_max"], 100 * prac["dm_max"]))

# the same from the exact front of K_200, and the interval mean of the caption
par = kn_front(200); sup, ext = classify(par); P = np.array(par, float)
X, Y = P[:, 0] / (200 * 199 // 2), P[:, 1] / P[:, 1].max()
g_st, g_dm = sweep_regrets(X, Y, sup), sweep_regrets(Y, X, sup); p_st, p_dm = sweep_regrets(X, Y, ext), sweep_regrets(Y, X, ext)
c.add("exact DP, generous sweep: worst rst / rdm", "16.7 / 19.3", (100 * g_st[0], 100 * g_dm[0]))
c.add("exact DP, generous sweep: Pareto mean", "2.28 / 3.09", (100 * g_st[1], 100 * g_dm[1]), "{:.2f}")
c.add("exact DP, practical sweep: worst rst / rdm", "50.2 / 24.6", (100 * p_st[0], 100 * p_dm[0]))
c.add("caption: generous sweep, interval mean, stealth", "2.49%", 100 * g_st[2], "{:.2f}%")
c.add("caption: generous sweep, interval mean, damage", "2.49%", 100 * g_dm[2], "{:.2f}%")
same = (len(par), int((~sup).sum())) == (gen["n"], gen["n_uns"])
c.add("Figure 1, caption: Pareto points of K_200 (exact DP)", "7,013", f"{len(par):,}",
      note=f"the stored sweep scores hold {gen['n']} points, {gen['n_uns']} unsupported: " + ("the same front" if same else "NOT the same front"))
c.add("Figure 1, caption: share of them unsupported", "96%", 100 * float((~sup).mean()), "{:.0f}%")

ROWS = [  # arm, label, pairs at N = 20, 40, 80, 120, 200, worst at N = 200, Pareto mean at N = 200 (as printed)
    ("bigNF-bud", "bud, no size input", ("20", "20", "20", "20", "20"), "3.0 / 3.7", "0.97 / 1.52"),
    ("bigNF-pen", "pen, no size input", ("20", "19", "19", "19", "19"), "3.4 / 5.7", "1.13 / 1.84"),
    ("big-bud", "bud, size input", ("20", "20", "20", "19", "17"), "10.9 / 13.4", "3.16 / 4.26"),
    ("big-pen", "pen, size input", ("20", "20", "20", "20", "11"), "13.0 / 14.9", "3.40 / 4.29"),
    ("big-tch", "tch, size input", ("20", "20", "20", "17", "13"), "16.0 / 14.8", "3.71 / 4.38"),
    ("big-ws", "ws, size input", ("10", "1", "0", "0", "0"), "62.8 / 62.4", "31.6 / 18.9"),
]
CLAMP = [("big-bud", "bud, size input clamped at 1.5", ("20", "20"), "2.6 / 3.9"),
         ("big-pen", "pen, size input clamped at 1.5", ("20", "20"), "3.5 / 5.1")]
for arm, lab, counts, worst, pmean in ROWS:
    for N, p in zip(NS, counts):
        vs = pairs(kn[N], arm)
        c.add(f"{lab}: pairs beating the sweep, N = {N}", p, str(beats(vs, kn[N]["oracle_ws"])), note="" if len(vs) == 20 else f"{len(vs)} pairs")
    vs = pairs(kn[200], arm)
    c.add(f"{lab}: N = 200 worst rst / rdm", worst, (100 * np.mean([v["st_max"] for v in vs]), 100 * np.mean([v["dm_max"] for v in vs])))
    c.add(f"{lab}: N = 200 Pareto mean", pmean, (100 * np.mean([v["st_mean"] for v in vs]), 100 * np.mean([v["dm_mean"] for v in vs])),
          "{:.1f}" if arm == "big-ws" else "{:.2f}")
for arm, lab, counts, worst in CLAMP:
    for N, p in zip((120, 200), counts):
        vs = pairs(cap[N], arm, "-cap")
        c.add(f"{lab}: pairs beating the sweep, N = {N}", p, str(beats(vs, cap[N]["oracle_ws"])), note="" if len(vs) == 20 else f"{len(vs)} pairs")
    vs = pairs(cap[200], arm, "-cap")
    c.add(f"{lab}: N = 200 worst rst / rdm", worst, (100 * np.mean([v["st_max"] for v in vs]), 100 * np.mean([v["dm_max"] for v in vs])))

# ---------------------------------------------------------------- Section 7.2, "Transfer to K_N up to N = 200"
vs = pairs(kn[200], "bigNF-bud")
f_st = gen["st_max"] / np.mean([v["st_max"] for v in vs]); f_dm = gen["dm_max"] / np.mean([v["dm_max"] for v in vs])
c.add("text: bud without size input beats the sweep's worst case on K_200 by a factor of", "about five",
      "about five" if all(abs(f - 5) <= 0.15 * 5 for f in (f_st, f_dm)) else f"{f_st:.1f} / {f_dm:.1f}", note=f"stealth {f_st:.2f}, damage {f_dm:.2f}")
wins = np.mean([v["st_mean"] for v in vs]) < gen["st_mean"] and np.mean([v["dm_mean"] for v in vs]) < gen["dm_mean"]
n_pm = sum(v["st_mean"] < gen["st_mean"] and v["dm_mean"] < gen["dm_mean"] for v in vs)
c.add("text: it also wins on regret averaged over the Pareto budgets", "yes", "yes" if wins else "no", note=f"{n_pm} of {len(vs)} pairs in both directions")
c.add("text: removing the size input restores (bud, N = 200)", "20 of 20", f"{beats(vs, gen)} of {len(vs)}")
for arm in ("big-bud", "big-pen"):
    v2 = pairs(cap[200], arm, "-cap")
    c.add(f"text: clamping the size input at test time restores ({arm[4:]}, N = 200)", "20 of 20", f"{beats(v2, cap[200]['oracle_ws'])} of {len(v2)}")
ws0 = [N for N in NS if beats(pairs(kn[N], "big-ws"), kn[N]["oracle_ws"]) == 0]
c.add("text: the weighted-sum archive beats the sweep on no pair from N =", "80", str(min(ws0)) if ws0 == [N for N in NS if N >= min(ws0)] else "not monotone")
sys.exit(c.done())
