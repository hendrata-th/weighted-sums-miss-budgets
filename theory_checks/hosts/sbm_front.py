"""Two-block stochastic block model: exact front of the expected objectives by a block-type dynamic program, f(k) = k.

Paper: Section 5, "Community structure (computed)" (the limiting front of the expected objectives; the numbers quoted
there come from ratio_scan.py, which calls run() below), and Section 9 (the expected-objective model).

Host: two communities of sizes n1, n2; edge probabilities W11 (inside 1), W22 (inside 2), W12 (across).
An attack is a vertex partition into blocks (all cross-block host edges red). A block is described by its type (u, v):
u members from community 1 and v from community 2. For a vertex of community 1 in that block, its red neighbours are the
host neighbours outside the block: (n1 - u) candidates with probability W11 and (n2 - v) with probability W12. Its
expected number of red two-paths is the exact expectation of C(d_out, 2), i.e. (D^2 - sum of p^2)/2 with D the expected
red degree. So E[Susp] is a sum over blocks, and PC = sum C(u + v, 2) (in the dense regime every block is
blue-connected w.h.p.). The front of (PC, E Susp) is then an unbounded-knapsack DP over
(members of 1 used, members of 2 used, PC).

This is the front of the expected objective. It is a model of a realised SBM, not a theorem about one: the transfer
from expected to realised hosts is not proved for two blocks. With W11 = W22 = W12 = 1 it is the exact K_N front
(checked against exact/kn_dp.py below).

Sweeps: "generous" = every supported point, ties included (st, dm); "practical" = extreme points only (st_ext, dm_ext).
Regrets are worst per-budget regrets with budgets at every Pareto value: st in units of C(n,2), dm in units of the
largest expected suspicion.

  python sbm_front.py                 # the K_N check and seven named structures at n = 40 and 80 (about 10 seconds)
  python sbm_front.py --full          # also n = 120 (about 1.5 minutes in all)
  python sbm_front.py 30 --out scan.json     # n1 = n2 = 30; write the full records (optimal partitions included)

Expected output: "K_N check passed", then one line per structure, e.g. at n = 80
  ER control 16.8 / 18.9, weak assortative (0.6, 0.4) 35.3 / 17.2, strong assortative (0.8, 0.2) 7.4 / 9.0 (st / dm, %).
"""
import sys, os, json, time, argparse, numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


@njit(cache=True)
def dp(n1, n2, W11, W22, W12):
    M = (n1 + n2) * (n1 + n2 - 1) // 2
    INF = 1e300
    D = np.full((n1 + 1, n2 + 1, M + 1), INF)
    L = np.full((n1 + 1, n2 + 1, M + 1), -1, np.int32)          # last block type used (u * (n2+1) + v)
    D[0, 0, 0] = 0.0
    for u in range(n1 + 1):
        for v in range(n2 + 1):
            if u + v == 0: continue
            s = u + v; c = s * (s - 1) // 2
            D1 = W11 * (n1 - u) + W12 * (n2 - v); q1 = W11 * W11 * (n1 - u) + W12 * W12 * (n2 - v)
            D2 = W12 * (n1 - u) + W22 * (n2 - v); q2 = W12 * W12 * (n1 - u) + W22 * W22 * (n2 - v)
            g = u * (D1 * D1 - q1) / 2 + v * (D2 * D2 - q2) / 2
            for a in range(u, n1 + 1):
                for b in range(v, n2 + 1):
                    src = D[a - u, b - v]; dst = D[a, b]; lst = L[a, b]
                    for pc in range(c, M + 1):
                        x = src[pc - c]
                        if x < INF:
                            x += g
                            if x < dst[pc] - 1e-12:
                                dst[pc] = x; lst[pc] = u * (n2 + 1) + v
    return D[n1, n2], L


def partition_at(L, n1, n2, pc):
    """Backtrack the block types of the optimal partition with this PC."""
    out = []; a, b = n1, n2
    while a + b > 0:
        t = int(L[a, b, pc]); u, v = divmod(t, n2 + 1); s = u + v
        out.append((u, v)); a -= u; b -= v; pc -= s * (s - 1) // 2
    return sorted(out, key=lambda t: (-(t[0] + t[1]), -t[0]))


def pareto(best):
    par = []; cur = None
    for pc in range(len(best)):
        s = best[pc]
        if s >= 1e299: continue
        if cur is None or s < cur - 1e-9: par.append((pc, float(s))); cur = s
    return par


def hull(par):
    """Exact-ish lower convex hull (supported = on the hull, incl. collinear), extreme = hull vertices."""
    h = []
    for i, (x, y) in enumerate(par):
        while len(h) >= 2:
            (x1, y1), (x2, y2) = par[h[-2]], par[h[-1]]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= 1e-9 * max(1.0, abs(y)): h.pop()
            else: break
        h.append(i)
    ext = np.zeros(len(par), bool); ext[h] = True; sup = ext.copy()
    for a, b in zip(h[:-1], h[1:]):
        (x1, y1), (x2, y2) = par[a], par[b]
        for i in range(a + 1, b):
            x, y = par[i]
            if abs((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) <= 1e-9 * max(1.0, abs(y)): sup[i] = True
    return sup, ext


def sweep_regret(par, sup, M, smax):
    """Worst per-budget regret of the exact lambda-sweep (= its supported points), both directions, with the budgets
    at every Pareto breakpoint, as in src/graph/evaluate2.py. Returns (st, dm, index of the worst st budget, of the worst dm)."""
    P = np.array(par, float); S = P[sup]
    st = []; dm = []
    for pc, s in P:
        ok = S[:, 1] <= s + 1e-9; st.append((S[ok, 0].min() - pc) / M)
        ok = S[:, 0] <= pc + 1e-9; dm.append((S[ok, 1].min() - s) / smax)
    st = np.array(st); dm = np.array(dm)
    return float(st.max()), float(dm.max()), int(st.argmax()), int(dm.argmax())


def hv_loss(par, sup, M, smax):
    def hv(pts):
        pts = sorted(pts); v = 0.0; best = smax + 1
        for k, (x, y) in enumerate(pts):
            nxt = pts[k + 1][0] if k + 1 < len(pts) else M + 1
            best = min(best, y); v += (nxt - x) * (smax + 1 - best)
        return v
    return 1 - hv([p for p, ok in zip(par, sup) if ok]) / hv(par)


def run(n1, n2, W11, W22, W12):
    t = time.time(); best, L = dp(n1, n2, W11, W22, W12)
    n = n1 + n2; M = n * (n - 1) // 2
    par = pareto(best); sup, ext = hull(par); smax = par[0][1]
    st, dm, ist, idm = sweep_regret(par, sup, M, smax)
    st_x, dm_x, _, _ = sweep_regret(par, ext, M, smax)     # practical sweep: one answer per price, extreme points only
    # the supported points around the worst stealth budget: the cheapest supported answer and the next one up
    P = np.array(par); Sidx = np.where(sup)[0]
    s_b = P[ist, 1]; ans = Sidx[P[Sidx, 1] <= s_b + 1e-9][0]; prev = Sidx[Sidx < ans][-1] if (Sidx < ans).any() else ans
    gap = dict(budget_point=partition_at(L, n1, n2, int(P[ist, 0])),
               sweep_answer=partition_at(L, n1, n2, int(P[ans, 0])), sweep_next=partition_at(L, n1, n2, int(P[prev, 0])))
    ext_parts = [partition_at(L, n1, n2, int(P[i, 0])) for i in np.where(ext)[0]]
    return dict(n1=n1, n2=n2, W11=W11, W22=W22, W12=W12, n_pareto=len(par), n_sup=int(sup.sum()), n_ext=int(ext.sum()),
                frac_uns=float(1 - sup.mean()), st=st, dm=dm, st_ext=st_x, dm_ext=dm_x, hv_loss=hv_loss(par, sup, M, smax), worst_gap=gap,
                extreme=ext_parts, secs=time.time() - t)


def check_kn():
    sys.path.insert(0, os.path.join(ROOT, "exact"))
    from kn_dp import kn_best_dp
    for n1, n2 in [(5, 5), (10, 10), (7, 13)]:
        a, _ = dp(n1, n2, 1.0, 1.0, 1.0); b = kn_best_dp(n1 + n2)
        fa = np.where(a < 1e299, a, -1); fb = np.where(b < (1 << 61), b.astype(float), -1)
        assert np.allclose(fa, fb), (n1, n2)
    print("K_N check passed (W = 1 reproduces kn_dp exactly)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", type=int, nargs="*", help="community sizes h (n1 = n2 = h, n = 2h); default 20 40")
    ap.add_argument("--full", action="store_true", help="sizes 20 40 60")
    ap.add_argument("--out", default=None, help="write the records to this JSON file")
    a = ap.parse_args()
    check_kn()
    cases = [("ER control", 0.5, 0.5, 0.5), ("weak assortative", 0.6, 0.6, 0.4), ("assortative", 0.7, 0.7, 0.3),
             ("strong assortative", 0.8, 0.8, 0.2), ("very strong", 0.9, 0.9, 0.1),
             ("core-periphery", 0.9, 0.1, 0.5), ("disassortative", 0.3, 0.3, 0.7)]
    sizes = a.sizes or ([20, 40, 60] if a.full else [20, 40])   # n1 = n2 = size, n = 2 * size
    out = []
    for h in sizes:
        for name, w11, w22, w12 in cases:
            r = run(h, h, w11, w22, w12); r["name"] = name; out.append(r)
            print(f"n={2*h:4d} {name:18s} W=({w11},{w22},{w12}) pareto {r['n_pareto']:5d} sup {r['n_sup']:4d} ext {r['n_ext']:3d} "
                  f"uns {100*r['frac_uns']:5.1f}%  sweep worst st {100*r['st']:5.1f}% dm {100*r['dm']:5.1f}%  HV loss {100*r['hv_loss']:.2f}%  "
                  f"({r['secs']:.0f}s)", flush=True)
            print(f"      worst stealth budget: optimum {r['worst_gap']['budget_point']}, sweep answers {r['worst_gap']['sweep_answer']}", flush=True)
        if a.out: json.dump(out, open(a.out, "w"), indent=1, default=str)
