"""Round 10 (design10A.md), exact part: three-objective 0/1 knapsack, PMOCO's instance law (n = 50 items, weights and
three values U[0,1], capacity 12.5), and the coverage window of the paper's Proposition 21 and Corollary 22 at m = 3.

For each instance and each preference we solve the Tchebycheff problem EXACTLY (small MIPs, scipy/HiGHS) from two
reference points:
  far  : PMOCO's knapsack reward, maximise min_i pref_i * z_i  (Tchebycheff from the origin);
  ideal: the paper's tchI, minimise max_i pref_i (1 - z_i/U_i), with U_i the LP (fractional) bound.
Ties are broken lexicographically (second MIP: keep the Tchebycheff value, maximise sum_i z_i/U_i), so every answer is
a Pareto-optimal Tchebycheff maximiser.
Then we ask whether the optimum lies on the BOUNDARY of the front: the points that stay weakly Pareto optimal when one
objective is dropped (Proposition 21). That is decided exactly from the three bi-objective fronts (one per pair of
objectives), computed by kp_exact.kp_front (exact dynamic programme with dominance pruning).

Outputs, per instance: the instance, the LP bounds, the single-objective optima, the three pair fronts, the exact answers
for every preference and reference, their boundary flags, and an estimated box (ideal = single-objective optima; nadir =
componentwise minimum over the Pareto points we found, so it can only overestimate the true nadir).

  python kp3_exact.py --inst 40 --workers 4 --out kp3_exact.json          # about an hour on 4 cores
  python kp3_exact.py --inst 2 --grid 3 --rand 10 --out smoke.json          # smoke test
"""
import argparse, itertools, json, math, os, sys, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kp_exact import kp_front

N, CAP, M = 50, 12.5, 3
SEED_INST, SEED_PREF = 4310, 4311


def instances(I, n=N, seed=SEED_INST):
    """Fixed evaluation instances: columns (weight, v1, v2, v3), each U[0,1] (PMOCO's knapsack law plus a third value
    column). Drawn with numpy and rounded to float32 so that the GPU code sees exactly the same numbers."""
    A = np.random.default_rng(seed).random((I, n, 1 + M)).astype(np.float32).astype(np.float64)
    return [A[i] for i in range(I)]


def das_dennis(H, m=M):
    """All weights on the simplex with denominator H (PMOCO's three-objective grid: H = 13 gives 105 weights)."""
    out = [np.array(c, float) / H for c in itertools.product(range(H + 1), repeat=m) if sum(c) == H]
    return np.array(out)


def random_simplex(R, m=M, seed=SEED_PREF):
    return np.random.default_rng(seed).dirichlet(np.ones(m), size=R)


def lp_bound(v, w, cap):
    o = np.argsort(-v / w); W = 0.0; z = 0.0
    for j in o:
        if W + w[j] <= cap: W += w[j]; z += v[j]
        else: z += v[j] * (cap - W) / w[j]; break
    return z


OPTS = (dict(mip_rel_gap=1e-9), dict(mip_rel_gap=1e-9, presolve=False), dict(mip_rel_gap=1e-7), dict(mip_rel_gap=1e-6, presolve=False))


def _solve(c, A, lb, ub, integ, sb=(0.0, 0.0)):
    """milp over x in {0,1}^n and one continuous variable s in [sb] (fixed at 0 where unused). HiGHS (scipy 1.18)
    occasionally stops with 'Solve error' on these small problems, depending on the bounds given to s and on the
    scaling; then the same problem is retried with s free or in a wider box, with every row divided by its largest
    coefficient, with presolve off and with a looser gap (the gap only matters below the 1e-6 level of the objective).
    Every variant is the same optimisation problem. If all fail, RuntimeError (the caller records the problem as
    unsolved)."""
    n = len(integ) - 1; msg = ""
    boxes = [sb, (-np.inf, np.inf), (sb[0] - 1.0, sb[1] + 1.0)] if sb != (0.0, 0.0) else [sb, (-np.inf, np.inf)]
    d = np.maximum(np.abs(A).max(1), 1e-12); As, ls, us = A / d[:, None], np.asarray(lb) / d, np.asarray(ub) / d
    for o in OPTS:
        for AA, L, H in ((A, lb, ub), (As, ls, us)):
            for b in boxes:
                r = milp(c=c, constraints=LinearConstraint(AA, L, H), integrality=integ, options=o,
                         bounds=Bounds(np.r_[np.zeros(n), b[0]], np.r_[np.ones(n), b[1]]))
                if r.x is not None and r.status == 0: return r.x
                msg = r.message
    raise RuntimeError(msg)


def single_opt(X, i):
    w, V = X[:, 0], X[:, 1:]; n = len(w)
    c = np.r_[-V[:, i], 0.0]; A = np.r_[w, 0.0][None, :]
    x = _solve(c, A, [-np.inf], [CAP], np.r_[np.ones(n), 0])
    return np.round(x[:n]).astype(bool)


def tcheb(X, pref, kind, U, tol=1e-9):
    """Exact Tchebycheff optimum (items taken, bool) for one preference, solved lexicographically: stage 1 optimises the
    Tchebycheff value alone; stage 2 keeps that value (to a relative 1e-9) and maximises sum_i z_i/U_i, so the answer is
    a Pareto-optimal maximiser. Objectives with pref_i = 0 are left out (the limit of the Tchebycheff problem), so a
    weight with a zero component optimises the remaining objectives only.
    Scaling (this matters): HiGHS stops at an ABSOLUTE gap of 1e-6 and accepts rows violated by 1e-7, and the Tchebycheff
    value can be as small as 1e-4 (a preference with a tiny component). So the value is carried by t = s / sig in [0, 1],
    every Tchebycheff row is divided by pref_i (it then reads in units of z_i), and the stage-1 objective is K t with
    K = 1e6; stage 2 states the kept value as lower bounds on the z_i and multiplies its objective by 1e3. Variables: x (n
    binary), t (continuous)."""
    w, V = X[:, 0], X[:, 1:]; n = len(w); P = [i for i in range(M) if pref[i] > 0]
    integ = np.r_[np.ones(n), 0]
    if kind == "far":   # s = min_i pref_i z_i <= pref_i sum(V_i): sig bounds s, so t <= 1
        sig = min(pref[i] * V[:, i].sum() for i in P)
    else:               # s = max_i pref_i (1 - z_i/U_i) <= max_i pref_i (z = 0)
        sig = max(pref[i] for i in P)
    rows = [np.r_[w, 0.0]]; lo = [-np.inf]; hi = [CAP]
    for i in P:
        if kind == "far":   # sig t <= pref_i z_i   <=>  z_i - (sig/pref_i) t >= 0                  (maximise t)
            rows.append(np.r_[V[:, i], -sig / pref[i]]); lo.append(0.0); hi.append(np.inf)
        else:               # sig t >= pref_i (1 - z_i/U_i)  <=>  z_i + (U_i sig/pref_i) t >= U_i     (minimise t)
            rows.append(np.r_[V[:, i], U[i] * sig / pref[i]]); lo.append(U[i]); hi.append(np.inf)
    K = 1e6
    x = np.round(_solve(np.r_[np.zeros(n), -K if kind == "far" else K], np.array(rows), lo, hi, integ, (0.0, 1.0))[:n])
    z = x @ V
    sval = min(pref[i] * z[i] for i in P) if kind == "far" else max(pref[i] * (1 - z[i] / U[i]) for i in P)
    # stage 2: keep the value: far  pref_i z_i >= sval (1 - tol)  <=>  z_i >= sval (1 - tol) / pref_i
    #                          ideal pref_i (1 - z_i/U_i) <= sval (1 + tol)  <=>  z_i >= U_i (1 - sval (1 + tol) / pref_i)
    rows2 = [np.r_[w, 0.0]]; lo2 = [-np.inf]; hi2 = [CAP]
    for i in P:
        L = sval * (1 - tol) / pref[i] if kind == "far" else U[i] * (1 - sval * (1 + tol) / pref[i])
        rows2.append(np.r_[V[:, i], 0.0]); lo2.append(L - tol * max(abs(L), 1.0)); hi2.append(np.inf)
    x2 = np.round(_solve(np.r_[-1e3 * (V / U).sum(1), 0.0], np.array(rows2), lo2, hi2, integ)[:n])
    # guard: HiGHS accepts rows violated by about 1e-7, so stage 2 can trade a 1e-7 loss in the binding objective for a
    # gain elsewhere (seen once in round 10: 4e-7 in z_1). If the tie-break made the Tchebycheff value worse, keep stage 1.
    z2 = x2 @ V
    v2 = min(pref[i] * z2[i] for i in P) if kind == "far" else max(pref[i] * (1 - z2[i] / U[i]) for i in P)
    if (sval - v2 if kind == "far" else v2 - sval) > tol * abs(sval):
        x2 = x
    return x2.astype(bool), float(sval)


def lexmax_third(X, i, j, k, Ai, Bj):
    """3-objective Pareto representative above a pair-front point: max z_k + 1e-6 (z_i + z_j) s.t. z_i >= Ai, z_j >= Bj."""
    w, V = X[:, 0], X[:, 1:]; n = len(w)
    c = np.r_[-(V[:, k] + 1e-6 * (V[:, i] + V[:, j])), 0.0]
    A = np.array([np.r_[w, 0.0], np.r_[V[:, i], 0.0], np.r_[V[:, j], 0.0]])
    x = _solve(c, A, [-np.inf, Ai - 1e-9, Bj - 1e-9], [CAP, np.inf, np.inf], np.r_[np.ones(n), 0])
    return np.round(x[:n]).astype(bool)


PAIRS = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]        # (i, j, dropped k)


def pair_fronts(X):
    w, V = X[:, 0], X[:, 1:]; out = []
    for i, j, _ in PAIRS:
        P, _ = kp_front(w, V[:, i], V[:, j], CAP)
        out.append(sorted((-a, -b) for a, b in P))       # (z_i, z_j), z_i ascending, z_j descending
    return out


def on_boundary(z, fronts, tol=1e-7):
    """True if z stays weakly Pareto optimal when some objective is dropped: for some pair (i, j), no point of the pair's
    exact front is strictly better in both z_i and z_j."""
    for (i, j, _), F in zip(PAIRS, fronts):
        better = [b for a, b in F if a > z[i] + tol]
        if not better or max(better) <= z[j] + tol: return True
    return False


def dominated(X, z, U, tol=1e-7):
    """True if some feasible solution weakly dominates z with a strict gain (exact MIP)."""
    w, V = X[:, 0], X[:, 1:]; n = len(w)
    c = np.r_[-(V / U).sum(1), 0.0]
    A = np.array([np.r_[w, 0.0]] + [np.r_[V[:, i], 0.0] for i in range(M)])
    x = _solve(c, A, [-np.inf] + [z[i] - 1e-9 for i in range(M)], [CAP] + [np.inf] * M, np.r_[np.ones(n), 0])
    gain = (np.round(x[:n]) @ V - z) / U
    return bool(gain.sum() > tol)


def hv3(P, ref):
    """Hypervolume (maximisation) of points P (k, 3) above ref; exact by slicing along the third objective."""
    P = np.array([p for p in P if np.all(np.asarray(p) > ref)], float)
    if len(P) == 0: return 0.0
    P = P[np.argsort(-P[:, 2])]; vol = 0.0
    for t in range(len(P)):
        top = P[t, 2]; bot = P[t + 1, 2] if t + 1 < len(P) else ref[2]
        if top <= bot: continue
        Q = P[:t + 1, :2]; Q = Q[np.argsort(-Q[:, 0])]; area = 0.0; best = ref[1]
        for a, b in Q:
            if b > best: area += (a - ref[0]) * (b - best); best = b
        vol += area * (top - bot)
    return vol


def window_share(eps, m=M):
    """Proposition 21, main term: (m-1)!/m^m * e_{m-1}(eps)."""
    e = sum(np.prod(c) for c in itertools.combinations(eps, m - 1))
    return math.factorial(m - 1) / m ** m * e


def one_instance(args):
    idx, X, prefs = args; t0 = time.time()
    w, V = X[:, 0], X[:, 1:]; U = np.array([lp_bound(V[:, i], w, CAP) for i in range(M)])
    so = [single_opt(X, i) for i in range(M)]; ideal = np.array([V[s, i].sum() for i, s in enumerate(so)])
    fronts = pair_fronts(X)
    res = dict(i=idx, X=X.tolist(), U=U.tolist(), ideal=ideal.tolist(), pair_fronts=fronts, answers={}, boundary={}, tvalue={}, unsolved=0)
    pts = []
    for kind in ("far", "ideal"):
        Z = []; B = []; S = []
        for p in prefs:
            try:
                x, sv = tcheb(X, p, kind, U)
            except RuntimeError:                           # HiGHS failed on every variant: recorded, left out of all shares
                Z.append(None); B.append(None); S.append(None); res["unsolved"] += 1; continue
            z = x.astype(float) @ V
            Z.append(z.tolist()); B.append(on_boundary(z, fronts)); S.append(sv)
        res["answers"][kind] = Z; res["boundary"][kind] = B; res["tvalue"][kind] = S; pts += [z for z in Z if z is not None]
    for (i, j, k), F in zip(PAIRS, fronts):                # Pareto points above every pair-front point (for the box)
        for a, b in F:
            x = lexmax_third(X, i, j, k, a, b); pts.append((x.astype(float) @ V).tolist())
    pts = np.array(pts); nadir = pts.min(0)
    res["nadir_est"] = nadir.tolist(); res["secs"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", type=int, default=40); ap.add_argument("--grid", type=int, default=13)
    ap.add_argument("--rand", type=int, default=1000); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="kp3_exact.json")
    a = ap.parse_args()
    grid = das_dennis(a.grid); rnd = random_simplex(a.rand); prefs = np.vstack([grid, rnd])
    Xs = instances(a.inst); parts = a.out + ".parts"; os.makedirs(parts, exist_ok=True)
    tag = f"g{a.grid}_r{a.rand}"; done = {}
    for i in range(a.inst):
        f = os.path.join(parts, f"inst{i:03d}_{tag}.json")
        if os.path.exists(f): done[i] = json.load(open(f))
    jobs = [(i, X, prefs) for i, X in enumerate(Xs) if i not in done]
    print(f"{len(done)} instances already done, {len(jobs)} to solve", flush=True)
    def keep(r):
        json.dump(r, open(os.path.join(parts, f"inst{r['i']:03d}_{tag}.json"), "w")); done[r["i"]] = r
        print(f"instance {r['i']} solved in {r['secs']:.0f}s", flush=True)
    if a.workers > 1 and jobs:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(one_instance, jobs): keep(r)
    else:
        for j in jobs: keep(one_instance(j))
    rows = [done[i] for i in range(a.inst)]
    G = len(grid); off = lambda B: np.mean([not b for b in B if b is not None])
    for r in rows:
        bf, bi = r["boundary"]["far"], r["boundary"]["ideal"]
        print(f"inst {r['i']:2d}: off-boundary share far grid {off(bf[:G]):.3f} rand {off(bf[G:]):.3f} | "
              f"ideal grid {off(bi[:G]):.3f} rand {off(bi[G:]):.3f} | unsolved {r.get('unsolved', 0)} | {r['secs']:.0f}s", flush=True)
    json.dump(dict(n=N, cap=CAP, m=M, grid_H=a.grid, n_grid=len(grid), n_rand=a.rand, prefs=prefs.tolist(), rows=rows,
                   seeds=dict(inst=SEED_INST, pref=SEED_PREF)), open(a.out, "w"))
    import shutil; shutil.rmtree(parts, ignore_errors=True)


if __name__ == "__main__":
    main()
