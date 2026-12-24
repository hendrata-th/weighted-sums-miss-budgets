"""Karate-club certificate, one solve: Proposition 24 (Section 7.6; proof in Appendix A.3).

Checks the two facts the proof rests on, with f(k) = k on Zachary's karate club (34 vertices, 78 edges,
labelled 0-33 as in networkx; C(34,2) = 561 pairs):
  (W) the three explicit attacks u, v, w have the values (PC, Susp) = (465, 2), (272, 11), (336, 10),
      so l(u) = l(v) = 4571 with l = 9 PC + 193 Susp, and w is within the budget Susp <= 10 (their blue components
      and red degrees are printed as in the table of Appendix A.3);
  (M) every attack with Susp <= 10 has l >= 4571: the mixed-integer program
          min 9 sum_ij y_ij + 193 sum_ef p_ef   subject to the partition model and sum_ef p_ef <= 10
      (561 binary pair variables, 528 continuous path variables, 18,481 rows with the budget row) is solved to
      proved optimality with HiGHS (scipy.optimize.milp, relative gap 0).
Together they give r_st(10; S) >= (465 - 336)/561 = 129/561 = 23.0% for the generous sweep S.

The model is exact/grid_exact.py (build): y_ij = 1 iff i and j are in the same part, transitivity in all three
rotations of every triple, and p_ef >= 1 - y_e - y_f for every pair of host edges sharing a vertex.

  python karate_onesolve.py            # one solve of 1 to 2 minutes on one core, nothing is written

Expected output (last lines): status 0, optimum 4571.000000, dual bound 4571.0000..., the optimal attack
re-evaluated on the graph as (465, 2), and "certificate: OK ... regret >= 129/561 = 23.0%".
networkx is optional: if it is installed, the edge list is also compared with networkx's karate_club_graph and the
three attacks are re-evaluated with networkx's connected components.
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "exact"))
DATA = os.path.join(ROOT, "data")
import grid_exact as G
from scipy.optimize import milp, LinearConstraint, Bounds

try:
    import networkx as nx
except ImportError:                                   # the certificate itself does not need networkx
    nx = None

g = json.load(open(os.path.join(DATA, "graph", "hosts7.json")))["karate"]
N, E = g["N"], [tuple(map(int, e)) for e in g["edges"]]
EH = {tuple(sorted(e)) for e in E}
print("karate host:", N, "vertices,", len(E), "edges")
if nx is not None:
    K = nx.karate_club_graph(); EK = {tuple(sorted(e)) for e in K.edges()}
    print("same edge set as networkx.karate_club_graph():", EH == EK)
else:
    K = None
    print("networkx not installed: comparison with networkx.karate_club_graph() skipped")


def evaluate(red, detail=None):
    """(PC, Susp) of the attack that reds the given host edges; f(k) = k, so Susp = number of red paths of length two."""
    red = {tuple(sorted(e)) for e in red}; assert red <= EH, "red edge not in graph"
    parent = list(range(N))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in EH - red: parent[find(a)] = find(b)
    size = {}
    for v in range(N): r = find(v); size[r] = size.get(r, 0) + 1
    pc = sum(c * (c - 1) // 2 for c in size.values())
    deg = [0] * N
    for a, b in red: deg[a] += 1; deg[b] += 1
    out = pc, sum(d * (d - 1) // 2 for d in deg)
    if detail is not None:                            # blue components and red degrees, as tabulated in the paper
        comp = {}
        for v in range(N): comp.setdefault(find(v), []).append(v)
        detail["components"] = sorted(comp.values(), key=lambda c: (len(c), c))
        detail["red degrees >= 2"] = {v: d for v, d in enumerate(deg) if d >= 2}
    if K is not None:                                 # the same evaluation with networkx's components
        H = nx.Graph(); H.add_nodes_from(range(N)); H.add_edges_from(e for e in EK if e not in red)
        assert out[0] == sum(len(c) * (len(c) - 1) // 2 for c in nx.connected_components(H))
    return out


att = {"u": [(0, 11), (5, 16), (6, 16), (20, 32), (20, 33)],
       "v": [(0, 8), (0, 31), (1, 30), (2, 8), (2, 27), (2, 28), (2, 32), (9, 33), (13, 33), (19, 33)],
       "w": [(0, 4), (0, 5), (0, 6), (0, 10), (22, 32), (22, 33), (23, 25), (24, 27), (24, 31), (25, 31)]}
val = {}
comps = {}
for k, r in att.items():
    d = {}; pc, s = val[k] = evaluate(r, d); comps[k] = d["components"]
    print(f"attack {k}: (PC, Susp) = ({pc}, {s}), l = 9 PC + 193 Susp = {9 * pc + 193 * s}")
    print("   blue components:", ", ".join(str(c) if len(c) <= 5 else f"a block of {len(c)}" for c in d["components"]),
          "; red degrees >= 2:", d["red degrees >= 2"])
if K is not None:
    club = [v for v in K.nodes if K.nodes[v]["club"] == "Mr. Hi"]; print("Mr. Hi faction:", sorted(club))
    swapped = sorted((set(club) - {8}) | {9})
    print("the two blocks of v are the two factions with members 8 and 9 exchanged:",
          sorted(map(sorted, comps["v"])) == sorted([swapped, sorted(set(range(N)) - set(swapped))]))

pid, P, pairs, ey, nv, base = G.build(N, E)
print("model: pair variables", P, "path variables", len(pairs), "rows", base.A.shape[0], "(plus the budget row)")
c = np.zeros(nv); c[:P] = 9; c[P:] = 193
cp = np.zeros(nv); cp[P:] = 1; integ = np.zeros(nv); integ[:P] = 1
t = time.time()
r = milp(c, constraints=[base, LinearConstraint(cp[None], -np.inf, 10)], integrality=integ, bounds=Bounds(0, 1),
         options=dict(mip_rel_gap=0, time_limit=3600))
y = np.round(r.x[:P]); red = [E[i] for i in range(len(E)) if y[ey[i]] == 0]
dual = getattr(r, "mip_dual_bound", float("nan"))
print(f"status {r.status} ({r.message}); optimum {r.fun:.6f}; dual bound {dual!r}; {time.time() - t:.0f}s")
pc, s = evaluate(red)
print(f"optimal attack re-evaluated on the graph: (PC, Susp) = ({pc}, {s}), l = {9 * pc + 193 * s}; "
      f"red edges {sorted(tuple(sorted(e)) for e in red)}")

M = N * (N - 1) // 2
ok_W = val["u"] == (465, 2) and val["v"] == (272, 11) and val["w"] == (336, 10)
ok_M = r.status == 0 and dual > 4570            # l is an integer, so a dual bound above 4570 gives l >= 4571
print(f"certificate: {'OK' if ok_W and ok_M else 'FAILED'}  (W) {ok_W}  (M) {ok_M};  "
      f"regret >= ({val['u'][0]} - {val['w'][0]})/{M} = {val['u'][0] - val['w'][0]}/{M} = {100 * (val['u'][0] - val['w'][0]) / M:.1f}%")
