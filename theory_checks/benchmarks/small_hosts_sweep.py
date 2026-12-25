"""Exact weighted-sum sweep on the 48 small graph hosts: worst per-budget regret in both directions, f(k) = k.

Paper: Table 5, row "Exact sweep (oracle)": 15.5% / 8.1%, and Table 1, row "Small hosts, N = 10-13: 15.5 / 8.1";
Table 2 (top) and Section 7.1: 38% of the Pareto points of these hosts are unsupported.

Hosts: data/graph/testset.json, 48 hosts G(N, rho) with N in {10, ..., 13} and rho in {0.5, 0.75}, six per cell,
with exact fronts by partition enumeration. The sweep is the generous one: every supported point of the exact front.
Stealth budgets sit at the suspicion of every Pareto value and the regret is in units of C(N, 2); damage targets sit
at the connectivity of every Pareto value and the regret is in units of the largest suspicion (all edges red).
"Worst" is each host's worst budget; the paper's numbers are the means over the 48 hosts.

  python small_hosts_sweep.py                       # under a second, nothing is written
  python small_hosts_sweep.py path/to/testset.json  # another test set in the same format

Expected output (last two lines):
  all: st mean 0.155 max 0.509 | dm mean 0.081 max 0.132
  unsupported share: 37.7% of all Pareto points (36.5% as a mean over hosts)
"""
import json, os, sys, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
T = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "graph", "testset.json")))
def smax(A, N):
    A = np.array(A); C = A @ A; iu = np.triu_indices(N, 1); return float(C[iu].sum())  # f(k)=k
rows = []
for h in T:
    N = h["N"]; M = N*(N-1)/2; par = h["fr"]["lin"]["pareto"]; sup = h["fr"]["lin"]["supported"]
    S = max(smax(h["A"], N), 1.0)
    P = np.array(par, float); sp = P[np.array(sup)]
    # stealth budget b = susp of each front point: opt pc = that point; sweep = min pc among supported with susp <= b
    rst = max((min(q[0] for q in sp if q[1] <= s + 1e-9) - pc) / M for pc, s in P)
    # damage target phi = pc of each front point: opt susp = that point's; sweep = min susp among supported with pc <= phi
    rdm = max((min(q[1] for q in sp if q[0] <= pc + 1e-9) - s) / S for pc, s in P)
    rows.append((N, h["p"], rst, rdm, 1 - np.mean(sup)))
R = np.array(rows)
for N in (10, 11, 12, 13):
    for p in (0.5, 0.75):
        m = (R[:,0]==N) & (R[:,1]==p)
        print(f"N={N} p={p}: worst st regret mean {R[m,2].mean():.3f} [{R[m,2].min():.3f},{R[m,2].max():.3f}]  dm mean {R[m,3].mean():.3f} [{R[m,3].min():.3f},{R[m,3].max():.3f}]  uns {R[m,4].mean():.2f}")
print("all: st mean %.3f max %.3f | dm mean %.3f max %.3f" % (R[:,2].mean(), R[:,2].max(), R[:,3].mean(), R[:,3].max()))
tot = sum(len(h["fr"]["lin"]["pareto"]) for h in T); uns = sum(len(h["fr"]["lin"]["supported"]) - sum(h["fr"]["lin"]["supported"]) for h in T)
print("unsupported share: %.1f%% of all Pareto points (%.1f%% as a mean over hosts)" % (100 * uns / tot, 100 * R[:,4].mean()))
