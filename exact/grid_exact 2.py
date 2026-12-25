"""Round 6 (design6A.md), item 3: EXACT stealth-damage front of a small sparse host, f(k) = k, by mixed-integer
programming (scipy.optimize.milp, i.e. HiGHS; no other solver needed).

Model. y_ij = 1 iff vertices i and j are in the same part, for all pairs i < j; transitivity makes y an equivalence
relation. A host edge is red iff its ends are in different parts (by Lemma 1 of the summary, partition attacks lose
nothing on any host), so x_e = 1 - y_e. PC = sum of y_ij (optimal parts can be taken connected, so this is the number of
connected pairs). Susp = sum over vertices of pairs of red edges at that vertex = sum of x_e x_f over edge pairs sharing
a vertex, linearised by p_ef >= x_e + x_f - 1 (Susp only ever appears in a <= constraint or is minimised).

Front by lexicographic epsilon-constraint on Susp: start with sigma = Susp_max; (1) minimise PC subject to
Susp <= sigma, giving pc; (2) minimise Susp subject to PC <= pc, giving s: (pc, s) is a Pareto point; set sigma = s - 1
and repeat until sigma < 0. Every Pareto point is found exactly once. Each solve is proved optimal (mip_rel_gap = 0);
a solve that hits the time limit, or a run that passes --max_hours, marks the front inexact (its points are still
valid attacks and join the reference envelope).
  python grid_exact.py --name case30 --out ../results/grid_exact_case30.json"""
import argparse, itertools, json, os, time, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix


def build(N, E):
    pid = {}
    for i in range(N):
        for j in range(i + 1, N): pid[(i, j)] = len(pid)
    P = len(pid); inc = [[] for _ in range(N)]
    for e, (u, v) in enumerate(E): inc[u].append(e); inc[v].append(e)
    pairs = [(e, f) for w in range(N) for e, f in itertools.combinations(inc[w], 2)]
    nv = P + len(pairs); rows, cols, vals, lo, hi = [], [], [], [], []; r = 0
    for i, j, k in itertools.combinations(range(N), 3):
        a, b, c = pid[(i, j)], pid[(j, k)], pid[(i, k)]
        for (p, q, s) in ((a, b, c), (a, c, b), (c, b, a)):
            rows += [r, r, r]; cols += [p, q, s]; vals += [1, 1, -1]; lo.append(-np.inf); hi.append(1); r += 1
    ey = [pid[(min(u, v), max(u, v))] for u, v in E]
    for t, (e, f) in enumerate(pairs):                     # p_ef + y_e + y_f >= 1
        rows += [r, r, r]; cols += [P + t, ey[e], ey[f]]; vals += [1, 1, 1]; lo.append(1); hi.append(np.inf); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    return pid, P, pairs, ey, nv, LinearConstraint(A, np.array(lo), np.array(hi))


def front(N, E, time_limit=1800, log=print, max_hours=6.0):
    pid, P, pairs, ey, nv, base = build(N, E)
    integ = np.zeros(nv); integ[:P] = 1; bnd = Bounds(0, 1)
    cy = np.zeros(nv); cy[:P] = 1; cp = np.zeros(nv); cp[P:] = 1
    opts = dict(time_limit=time_limit, mip_rel_gap=0)
    pts, exact, sigma, t0 = [], True, len(pairs), time.time()
    while sigma >= 0:
        if time.time() - t0 > 3600 * max_hours:
            log(f"stopped after {max_hours} h at sigma={sigma}: front incomplete"); exact = False; break
        r1 = milp(cy, constraints=[base, LinearConstraint(cp[None], -np.inf, sigma)], integrality=integ, bounds=bnd, options=opts)
        if r1.x is None: log(f"no solution at sigma={sigma}: {r1.message}"); exact = False; break
        exact &= r1.status == 0; pc = int(round(r1.fun))
        r2 = milp(cp, constraints=[base, LinearConstraint(cy[None], -np.inf, pc)], integrality=integ, bounds=bnd, options=opts)
        if r2.x is None: log(f"no solution at pc={pc}: {r2.message}"); exact = False; break
        exact &= r2.status == 0
        y = np.round(r2.x[:P]); red = 1 - y[ey]
        s = int(round(sum(red[e] * red[f] for e, f in pairs))); pcv = int(y.sum())
        lab = np.full(N, -1)
        for i in range(N):
            if lab[i] < 0:
                lab[i] = i
                for j in range(i + 1, N):
                    if y[pid[(i, j)]] > 0.5: lab[j] = i
        pts.append(dict(pc=pcv, susp=s, labels=lab.tolist()))
        log(f"sigma<={sigma}: PC={pcv} Susp={s} ({time.time() - t0:.0f}s){'' if r1.status == 0 and r2.status == 0 else ' NOT PROVED OPTIMAL'}")
        sigma = s - 1
    return pts[::-1], exact


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--hosts", default="hosts7.json"); ap.add_argument("--name", required=True)
    ap.add_argument("--time_limit", type=float, default=1800); ap.add_argument("--max_hours", type=float, default=6.0); ap.add_argument("--out", required=True)
    a = ap.parse_args(); here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "graph")
    g = json.load(open(os.path.join(here, a.hosts)))[a.name]; N, E = g["N"], [tuple(e) for e in g["edges"]]
    t0 = time.time(); pts, exact = front(N, E, a.time_limit, log=lambda s: print(s, flush=True), max_hours=a.max_hours)
    json.dump(dict(name=a.name, N=N, edges=len(E), exact=bool(exact), secs=time.time() - t0, front=pts), open(a.out, "w"))
    print("done", a.name, len(pts), "points", "exact" if exact else "NOT EXACT", f"{time.time() - t0:.0f}s", flush=True)
