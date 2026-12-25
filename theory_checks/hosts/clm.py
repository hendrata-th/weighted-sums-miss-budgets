"""Chung-Lu (rank-1) hosts with m degree classes: front of the expected objectives, f(k) = k, by an unbounded-knapsack
dynamic program over block compositions (u_1..u_m).

Paper: Section 9, Limitations: "Preliminary computations on dense Chung-Lu hosts suggest that degree heterogeneity
shrinks the sweep's worst regret to a few percent while most of the front stays unsupported. These computations use the
expected-objective model, which replaces suspicion by its expectation over the random host".

Host: m equal classes with weights h_t, edge probability W_ts = h_t h_s / max(h)^2. Power-law-type weights
h_t = x_t^(-gamma), x_t = (t + 1/2)/m; gamma = 0 is the homogeneous host (the K_N shape).
The DP generalises sbm_front.dp (m = 2, any W) to m types and is checked against it below.
E Susp = sum over blocks, over members v of type t, of E C(d_out(v), 2) = (D_t^2 - q_t)/2 with D_t = sum_s W_ts (n_s - u_s),
q_t = sum_s W_ts^2 (n_s - u_s). PC = sum C(|block|, 2) (dense: blocks connected w.h.p.).
As for the block model, this is the front of a model; the transfer to realised hosts is not proved.

  python clm.py                              # m = 3 classes of 20 (n = 60), gamma = 0, 0.1, 0.25, 0.5, 1: about 1 minute
  python clm.py 4 10 0,0.1,0.25,0.5,1        # m = 4, n = 40: about 1 minute
  python clm.py 5 8 0.25,0.5,1               # m = 5, n = 40: about 7 minutes
  python clm.py 3 20 0.25 --out clm.json     # write the full records (optimal partitions included)

Expected output (m = 3, n = 60), generous worst regret st / dm in % and unsupported share:
  gamma 0: 16.9 / 18.7, 87.3% | 0.1: 11.8 / 13.1, 85.0% | 0.25: 1.9 / 5.3, 86.5% | 0.5: 2.5 / 7.9, 89.8% | 1: 2.8 / 12.5, 93.8%.
"""
import sys, os, json, time, itertools, argparse, numpy as np
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sbm_front import pareto, hull, sweep_regret, hv_loss, dp as dp2


@njit(cache=True)
def dpm(ns, W):
    m = len(ns); rad = np.ones(m, np.int64)
    for t in range(m - 2, -1, -1): rad[t] = rad[t + 1] * (ns[t + 1] + 1)
    S = rad[0] * (ns[0] + 1); n = ns.sum(); M = n * (n - 1) // 2; INF = 1e300
    D = np.full((S, M + 1), INF); D[0, 0] = 0.0
    L = np.full((S, M + 1), -1, np.int64)
    u = np.zeros(m, np.int64); a = np.zeros(m, np.int64)
    for T in range(1, S):                       # block type T (composition u)
        r = T
        for t in range(m): u[t] = r // rad[t]; r = r % rad[t]
        s = u.sum(); c = s * (s - 1) // 2; g = 0.0
        for t in range(m):
            if u[t] == 0: continue
            Dt = 0.0; qt = 0.0
            for q in range(m): Dt += W[t, q] * (ns[q] - u[q]); qt += W[t, q] ** 2 * (ns[q] - u[q])
            g += u[t] * (Dt * Dt - qt) / 2
        for X in range(T, S):                   # destination state X (composition a >= u), ascending
            r = X; ok = True
            for t in range(m):
                a[t] = r // rad[t]; r = r % rad[t]
                if a[t] < u[t]: ok = False; break
            if not ok: continue
            Y = X - T                            # mixed radix: a - u
            for pc in range(c, M + 1):
                x = D[Y, pc - c]
                if x < INF:
                    x += g
                    if x < D[X, pc] - 1e-12: D[X, pc] = x; L[X, pc] = T
    return D[S - 1], L, rad


def composition(T, rad, m):
    out = []
    for t in range(m): out.append(int(T // rad[t])); T %= rad[t]
    return tuple(out)


def partition_at(L, rad, ns, pc):
    m = len(ns); X = int(np.sum(np.array(ns) * rad)); out = []
    while X > 0:
        T = int(L[X, pc]); u = composition(T, rad, m); s = sum(u); out.append(u); X -= T; pc -= s * (s - 1) // 2
    return sorted(out, key=lambda t: (-sum(t), t))


def run(ns, h):
    ns = np.array(ns, np.int64); h = np.array(h, float); W = np.outer(h, h); W /= W.max()
    t0 = time.time(); best, L, rad = dpm(ns, W); n = int(ns.sum()); M = n * (n - 1) // 2
    par = pareto(best); sup, ext = hull(par); smax = par[0][1]
    st, dm, ist, idm = sweep_regret(par, sup, M, smax); stx, dmx, _, _ = sweep_regret(par, ext, M, smax)
    P = np.array(par); Sidx = np.where(sup)[0]; s_b = P[ist, 1]; ans = Sidx[P[Sidx, 1] <= s_b + 1e-9][0]
    ext_parts = [partition_at(L, rad, ns, int(P[i, 0])) for i in np.where(ext)[0]]
    return dict(ns=ns.tolist(), h=h.tolist(), n_pareto=len(par), n_sup=int(sup.sum()), n_ext=int(ext.sum()), frac_uns=float(1 - sup.mean()),
                st=st, dm=dm, st_ext=stx, dm_ext=dmx, hv_loss=hv_loss(par, sup, M, smax),
                worst_st=dict(opt=partition_at(L, rad, ns, int(P[ist, 0])), sweep=partition_at(L, rad, ns, int(P[ans, 0])), budget_frac=float(s_b / smax)),
                extreme=ext_parts, secs=time.time() - t0)


def check():
    for ns, W in [((6, 9), np.array([[1.0, .5], [.5, .3]])), ((8, 8), np.array([[1.0, .6], [.6, .36]]))]:
        a, _, _ = dpm(np.array(ns, np.int64), W); b, _ = dp2(ns[0], ns[1], W[0, 0], W[1, 1], W[0, 1])
        assert np.allclose(np.where(a < 1e299, a, -1), np.where(b < 1e299, b, -1)), ns
    # m = 3 with equal weights must equal m = 1 (K_N): compare with the 2-type code at W = 1
    a, _, _ = dpm(np.array([4, 5, 6], np.int64), np.ones((3, 3))); b, _ = dp2(7, 8, 1.0, 1.0, 1.0)
    assert np.allclose(np.where(a < 1e299, a, -1), np.where(b < 1e299, b, -1))
    print("checks passed (m-type DP = 2-type DP; equal weights = K_N)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("m", type=int, nargs="?", default=3, help="number of degree classes")
    ap.add_argument("per", type=int, nargs="?", default=20, help="vertices per class")
    ap.add_argument("gammas", nargs="?", default="0,0.1,0.25,0.5,1.0", help="comma-separated exponents")
    ap.add_argument("--out", default=None, help="write the records to this JSON file")
    a = ap.parse_args()
    check()
    m = a.m; per = a.per; gammas = [float(x) for x in a.gammas.split(",")]
    xs = (np.arange(m) + 0.5) / m; out = []
    for g in gammas:
        h = xs ** (-g); r = run([per] * m, h); r["gamma"] = g; out.append(r)
        print(f"m={m} n={m*per} gamma={g:.2f} hmax/hmin={h.max()/h.min():.2f} pareto {r['n_pareto']} uns {100*r['frac_uns']:.1f}% ext {r['n_ext']} "
              f"generous st {100*r['st']:.1f} dm {100*r['dm']:.1f} practical st {100*r['st_ext']:.1f} dm {100*r['dm_ext']:.1f} HV {100*r['hv_loss']:.2f}% ({r['secs']:.0f}s)", flush=True)
        print(f"   worst st at budget {r['worst_st']['budget_frac']:.3f} Smax: opt {r['worst_st']['opt'][:4]} sweep {r['worst_st']['sweep'][:4]}", flush=True)
    if a.out: json.dump(out, open(a.out, "w"), default=str)
