"""Shared by the scripts of the three-objective knapsack and of the matched controls (Section 7.4, Table 10,
Appendices F.4 and F.5): the exact files of data/kp3/, the estimated windows of Proposition 21, the stored summaries,
and half-up rounding.

The four exact scalarisations (kp3_exact.json holds 'far' and 'ideal', kp3_exact11.json 'farS' and 'idealR'):
  far    maximise min_i p_i z_i            reference 0, raw values          (PMOCO's loss; trained arms tch, tchP)
  farS   maximise min_i p_i z_i / U_i      reference 0, values divided by U (our loss from the origin; tchS)
  idealR minimise max_i p_i (U_i - z_i)    reference U, raw values          (PMOCO's loss from the LP ideal; tchU)
  ideal  minimise max_i p_i (1 - z_i/U_i)  reference U, values divided by U (ours; tchI)
with U the LP bound of each objective, used as the estimate of the ideal point.

Rounding: every number is rounded half-up (_check.half_up) to the digits the paper prints, so that exact halves such as
126/40 = 3.15 do not depend on their binary representation.
"""
import json, os
import numpy as np
from _check import DATA, half_up, options

M = 3
KINDS = dict(far=("far", False), farS=("far", True), idealR=("ideal", False), ideal=("ideal", True))   # side, divided by U
R10 = ("knapsack_three_objectives", "round10")
R11 = ("matched_controls", "round11")
POOLED = "rounds10_11_pooled_summary.json"       # made by tables/summarise/summarise11.py --with-round10
STAGE1 = "round10_stage1_scan.json"              # made by tables/summarise/stage1_scan.py


def exact():
    """(prefs, number of lattice weights, rows): the 40 instances of data/kp3/kp3_exact.json, each with the answers,
    boundary flags and Tchebycheff values of all four scalarisations (those of kp3_exact11.json merged in)."""
    with open(os.path.join(DATA, "kp3", "kp3_exact.json")) as f: ex = json.load(f)
    with open(os.path.join(DATA, "kp3", "kp3_exact11.json")) as f: ex11 = {r["i"]: r for r in json.load(f)["rows"]}
    for r in ex["rows"]:
        for key in ("answers", "boundary", "tvalue"): r[key].update(ex11[r["i"]][key])
        r["secs11"] = ex11[r["i"]]["secs"]                # solve time of the two scalarisations of kp3_exact11.json
    return np.array(ex["prefs"]), ex["n_grid"], ex["rows"]


def box(r):
    """U (LP bounds), b (exact single-objective optima), a (estimated nadir: smallest value over the Pareto points found)."""
    return np.array(r["U"]), np.array(r["ideal"]), np.array(r["nadir_est"])


def in_window(kind, P, r):
    """Is each preference of P inside the estimated window of Proposition 21 for this scalarisation? Weights with a
    zero component count as outside. The window is computed in the coordinates of the scalarisation: effective weights
    w = p (raw values) or p / U (values divided by U)."""
    U, b, a = box(r); side, scaled = KINDS[kind]
    W = np.atleast_2d(np.asarray(P, float)); W = W / U if scaled else W; ok = (W > 0).all(1)
    for j in range(M):
        others = [i for i in range(M) if i != j]
        if side == "far": ok &= W[:, j] * a[j] <= np.min(W[:, others] * b[others], 1) + 1e-12
        else: ok &= W[:, j] * (U[j] - a[j]) >= np.max(W[:, others] * (U[others] - b[others]), 1) - 1e-12
    return ok


def window_share(kind, r, mc=200000):
    """Monte Carlo share of the simplex inside the estimated window (200,000 uniform weights, seed 1000 + instance)."""
    return float(in_window(kind, np.random.default_rng(1000 + r["i"]).dirichlet(np.ones(M), size=mc), r).mean())


def values(masks, X):
    """Item sets stored as integer bit masks -> objective vectors."""
    mk = np.asarray(masks, np.int64).reshape(-1)
    bits = (mk[:, None] >> np.arange(X.shape[0], dtype=np.int64)) & 1
    return bits.astype(np.float64) @ X[:, 1:1 + M]


def tcheb(kind, P, Z, r, pairs=False):
    """Tchebycheff values under this scalarisation, and its sense: (values, +1) if it maximises (reference 0:
    min_i w_i z_i), (values, -1) if it minimises (reference U: max_i w_i (U_i - z_i)). Objectives with a zero weight
    are left out, as in the exact solver. Z holds one answer per preference of P; with pairs=True, Z is any set of
    points and the result is the matrix (preferences x points)."""
    U, _, _ = box(r); side, scaled = KINDS[kind]
    W = np.atleast_2d(np.asarray(P, float)); W = W / U if scaled else W; Z = np.atleast_2d(Z)
    if pairs: W = W[:, None, :]; Z = Z[None, :, :]
    if side == "far": return np.where(W > 0, W * Z, np.inf).min(-1), 1
    return np.where(W > 0, W * (U - Z), -np.inf).max(-1), -1


def on_boundary(z, fronts, tol=1e-7):
    """True if z stays weakly Pareto optimal when one objective is dropped: for some pair (i, j) of objectives no point
    of the pair's exact bi-objective front ('pair_fronts' of the exact file) is strictly better in both. Same test as
    exact/kp3_exact.py: on_boundary."""
    for (i, j), F in zip(((0, 1), (0, 2), (1, 2)), fronts):
        better = [q for p, q in F if p > z[i] + tol]
        if not better or max(better) <= z[j] + tol: return True
    return False


def _stored(stored, fresh, results=None):
    """Path of a summary file: results/summaries/<stored>; for a rerun (--results DIR) also the file under the name the
    summariser gives it, DIR/summaries/<fresh> or DIR/<fresh>. None if there is none."""
    root = results or options()[0]
    for p in (os.path.join(root, "summaries", stored), os.path.join(root, "summaries", fresh), os.path.join(root, fresh)):
        if os.path.exists(p): return p
    return None


def summary(name, results=None):
    """A round's stored summary, e.g. 'round11_summary11.json' (written as summary11.json by tables/summarise/summarise11.py)."""
    p = _stored(name, name.split("_", 1)[1], results)
    if p is None:
        n = name.split("_", 1)[1]
        raise SystemExit(f"summaries/{name} is missing in the results folder. Make it with:\n  python tables/summarise/{n.replace('summary', 'summarise').replace('.json', '.py')} --out OUT")
    with open(p) as f: return json.load(f)


def stage1_scan(results=None):
    """The stored output of tables/summarise/stage1_scan.py (list of drifts), or None if it is not there."""
    p = _stored(STAGE1, "stage1_scan.json", results)
    if p is None: return None
    with open(p) as f: return json.load(f)


def claim(c, label, words, holds, note=""):
    """Register a statement the paper makes in words (e.g. 'at least five times'): it either holds or does not."""
    c.add(label, words, words if holds else "does not hold", note=note)


def pooled(results=None):
    """The pooled scoring of rounds 10 and 11 (one best front for every row of Table 10 and Appendix F.4), made by
    tables/summarise/summarise11.py --with-round10."""
    p = _stored(POOLED, "summary10_11.json", results)
    if p is None:
        raise SystemExit(f"summaries/{POOLED} is missing in the results folder. Make it with:\n"
                         f"  python tables/summarise/summarise11.py --with-round10 --parts 3 --out OUT        (writes OUT/summary10_11.json)")
    with open(p) as f: return json.load(f)


def add(c, label, paper, x, nd=1, suffix="", scale=1.0, sep=" / ", prefix="", note=""):
    """Register scale * x (a number, or a tuple of numbers) rounded half-up to nd decimals and written as the paper
    writes it: prefix + numbers joined by sep + suffix. nd and sep may be tuples (one entry per number / per gap)."""
    xs = x if isinstance(x, (tuple, list)) else (x,)
    nds = nd if isinstance(nd, (tuple, list)) else (nd,) * len(xs)
    seps = tuple(sep) if isinstance(sep, (tuple, list)) else (sep,) * (len(xs) - 1)
    num = [f"{half_up(scale * float(v), n):.{n}f}" for v, n in zip(xs, nds)]
    got = prefix + "".join(a + b for a, b in zip(num, seps + ("",))) + suffix
    c.add(label, paper, got, note=note)
    c.items[-1]["raw"] = ", ".join(f"{scale * float(v):.6g}" for v in xs)     # the unrounded value, shown on a mismatch
