"""Chung-Lu (rank-1) hosts with distinct weights h_1 >= ... >= h_n: front of the expected objectives, f(k) = k,
restricted to partitions into contiguous intervals of the degree order. Exact DP over (prefix, PC).

Paper: Section 9, Limitations: "with continuous degree weights they also assume that optimal attacks split the vertices
into intervals of the degree order, a conjecture we have checked only by brute force on small hosts" (the brute-force
check is sorting_check.py).

Every interval partition is a partition, so this front is an inner bound of the true expected front, and equal to it
if the interval conjecture holds.
Block cost for B = [i, j): (c^2/2) Q_B [ (H - H_B)^2 - (Q - Q_B) ]  (the exact E sum_{v in B} C(d_out(v), 2) for
independent edges with probabilities c h_v h_w, c = 1/max(h)^2; H, Q are the sums of h and h^2, H_B, Q_B those over B).
Weights: h_v = x_v^(-gamma), x_v = lo + (1 - lo)(v + 1/2)/n; gamma = 0 is the homogeneous host.

  python ivdp.py                                        # lo = 0.1; gamma = 0, 0.25, 0.5, 1; n = 50, 100, 200 (seconds)
  python ivdp.py 0.1 0.02,0.05,0.1,0.25,1 50,100,200,400    # lo, exponents, sizes (about 20 seconds)
  python ivdp.py --check                                # against the exact m-class DP of clm.py on m-class hosts
  python ivdp.py 0.1 0.25 200 --out ivdp.json           # write the records

Expected output (default run), generous worst regret st / dm in % at n = 200:
  gamma 0: 16.74 / 19.26 (unsupported 95.7%) | 0.25: 0.55 / 0.58 (94.0%) | 0.5: 0.66 / 0.62 (96.8%) | 1: 0.81 / 0.93 (98.6%).
"""
import sys, os, json, time, argparse, numpy as np
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sbm_front import pareto, hull, sweep_regret, hv_loss


@njit(cache=True)
def ivdp(h):
    n = len(h); M = n * (n - 1) // 2; INF = 1e300
    c = 1.0 / (h.max() ** 2)
    Hp = np.zeros(n + 1); Qp = np.zeros(n + 1)
    for i in range(n): Hp[i + 1] = Hp[i] + h[i]; Qp[i + 1] = Qp[i] + h[i] * h[i]
    H = Hp[n]; Q = Qp[n]
    D = np.full((n + 1, M + 1), INF); D[0, 0] = 0.0
    for j in range(1, n + 1):
        for i in range(j):
            s = j - i; pcb = s * (s - 1) // 2
            HB = Hp[j] - Hp[i]; QB = Qp[j] - Qp[i]
            g = 0.5 * c * c * QB * ((H - HB) ** 2 - (Q - QB))
            src = D[i]; dst = D[j]
            for pc in range(pcb, M + 1):
                x = src[pc - pcb]
                if x < INF:
                    x += g
                    if x < dst[pc]: dst[pc] = x
    return D[n]


def run(h):
    h = np.sort(np.asarray(h, float))[::-1].copy(); n = len(h); M = n * (n - 1) // 2
    t0 = time.time(); best = ivdp(h); par = pareto(best); sup, ext = hull(par); smax = par[0][1]
    st, dm, _, _ = sweep_regret(par, sup, M, smax); stx, dmx, _, _ = sweep_regret(par, ext, M, smax)
    return dict(n=n, n_pareto=len(par), n_ext=int(ext.sum()), frac_uns=float(1 - sup.mean()), st=st, dm=dm, st_ext=stx, dm_ext=dmx,
                hv_loss=hv_loss(par, sup, M, smax), secs=time.time() - t0, par=par)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lo", type=float, nargs="?", default=0.1, help="smallest x (weights are x^-gamma on [lo, 1])")
    ap.add_argument("gammas", nargs="?", default="0,0.25,0.5,1", help="comma-separated exponents")
    ap.add_argument("ns", nargs="?", default="50,100,200", help="comma-separated sizes")
    ap.add_argument("--check", action="store_true", help="compare with the exact m-class DP on m-class hosts")
    ap.add_argument("--out", default=None, help="write the records to this JSON file")
    a = ap.parse_args()
    if a.check:                  # compare with the exact m-class DP on m-class hosts (ties broken by order)
        from clm import run as runm
        for m, per, g in [(3, 10, 0.25), (3, 10, 1.0), (3, 15, 0.5), (4, 8, 0.5), (2, 20, 0.5)]:
            xs = (np.arange(m) + 0.5) / m; hc = xs ** (-g); a_ = runm([per] * m, hc); b = run(np.repeat(hc, per))
            print(f"m={m} per={per} g={g}: exact pareto {a_['n_pareto']} st {100*a_['st']:.2f} dm {100*a_['dm']:.2f} | interval pareto {b['n_pareto']} st {100*b['st']:.2f} dm {100*b['dm']:.2f}", flush=True)
    else:
        lo = a.lo; gammas = [float(x) for x in a.gammas.split(",")]; ns = [int(x) for x in a.ns.split(",")]
        out = []
        for g in gammas:
            for n in ns:
                x = lo + (1 - lo) * (np.arange(n) + 0.5) / n; r = run(x ** (-g)); r.update(gamma=g, lo=lo); par = r.pop("par"); out.append(r)
                print(f"lo={lo} gamma={g} n={n} pareto {r['n_pareto']} ext {r['n_ext']} uns {100*r['frac_uns']:.1f}% generous st {100*r['st']:.2f} dm {100*r['dm']:.2f} practical st {100*r['st_ext']:.2f} dm {100*r['dm_ext']:.2f} HV {100*r['hv_loss']:.3f}% ({r['secs']:.0f}s)", flush=True)
        if a.out: json.dump(out, open(a.out, "w"))
