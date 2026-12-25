"""Per-budget regret of the generous sweep on K_N, worst and "Pareto mean"; Theorem 9 and Table 6.

Paper statements covered: Table 6, row "Generous sweep (oracle, Theorem 9)" at N = 200: worst r_st / r_dm =
16.7 / 19.3 (%) and Pareto mean 2.28 / 3.09 (%); Section 4.2, "at N = 200 the two values are 16.7% and 19.3%".

For each N, on the exact front of K_N (f(k) = k), with A = the supported set: at every Pareto point the
stealth regret (budget = that point's suspicion; extra PC in units of C(N,2)) and the damage regret (target
= that point's PC; extra suspicion in units of S_max). Printed: the mean over the Pareto points (st_mean,
dm_mean: the "Pareto mean" of Table 6), the maximum (st_max, dm_max) and the normalised position
(PC/M, Susp/S_max) of the Pareto point where each maximum is attained. The worst stealth budget sits just
below Susp(B3), near (1/3, 4/9); the worst damage target just below PC(B2), near (1/2, 1/4).
data/kn/ws_gap.json holds these rows for N = 20, 40, 200, 300, 500, 1000.

Run:
    python theory_checks/complete_graph/generous_sweep_regret.py [N,N,...] [--out file.json]
                                (default 20,40,200,300,500; about 6 s. N = 1000 adds 1 to 3 minutes and 4 GB)
Expected output (the line for N = 200):
    {'N': 200, 'n': 7013, 'st_mean': 0.0228, 'st_max': 0.1674, 'st_arg_pc': 0.3301, 'st_arg_s': 0.4477, 'dm_mean': 0.0309, 'dm_max': 0.1926, 'dm_arg_pc': 0.497, 'dm_arg_s': 0.2552}
"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
from kn_dp import kn_best_dp, pareto, classify

ap = argparse.ArgumentParser()
ap.add_argument("Ns", nargs="?", default="20,40,200,300,500"); ap.add_argument("--out", default=None)
a = ap.parse_args()
out=[]
for N in [int(x) for x in a.Ns.split(",")]:
    par=np.array(pareto(kn_best_dp(N)),float); sup,ext=classify([tuple(map(int,p)) for p in par]); sup=np.array(sup)
    M=N*(N-1)/2; smax=par[:,1].max(); F=par[sup]
    # stealth budget s_i: best PC among supported with susp<=s_i ; F sorted by pc asc, susp desc
    Fs=F[np.argsort(F[:,1])]; pcmin_suffix=np.minimum.accumulate(Fs[:,0])  # min pc among supported with susp<=Fs[j,1]
    j=np.searchsorted(Fs[:,1],par[:,1]+1e-9,side="right")-1
    st=(np.where(j>=0,pcmin_suffix[np.maximum(j,0)],M)-par[:,0])/M
    Fp=F[np.argsort(F[:,0])]; smin_pref=np.minimum.accumulate(Fp[:,1])
    k=np.searchsorted(Fp[:,0],par[:,0]+1e-9,side="right")-1
    dm=(np.where(k>=0,smin_pref[np.maximum(k,0)],smax)-par[:,1])/smax
    i=st.argmax(); i2=dm.argmax()
    r=dict(N=N,n=len(par),st_mean=float(st.mean()),st_max=float(st.max()),st_arg_pc=float(par[i,0]/M),st_arg_s=float(par[i,1]/smax),dm_mean=float(dm.mean()),dm_max=float(dm.max()),dm_arg_pc=float(par[i2,0]/M),dm_arg_s=float(par[i2,1]/smax))
    print({a_:(round(b,4) if isinstance(b,float) else b) for a_,b in r.items()},flush=True); out.append(r)
if a.out: json.dump(out,open(a.out,"w"),indent=1)
