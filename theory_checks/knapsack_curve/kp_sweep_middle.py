"""Exact weighted-sum sweep on the exact knapsack fronts (n = 50, 100, 200): worst regret overall and on the middle of
the range.

Paper: Section 5, after Lemma 18: "the exact sweep's worst regret there [on the middle of the exact fronts, 10-90% of
the range] with decay like 1/sqrt(n) (15.3, 10.1 and 7.4% in r1; times sqrt(n) it stays between 1.0 and 1.15 in both
directions)". The overall worst regrets are the "Exact sweep" rows of Tables 3 and 4 (18.5/20.1, 13.9/12.2, 9.8/9.7).

The sweep is every supported point of the exact front (generous sweep), anchored by the two endpoints. Knapsack is
maximised: r1 is the regret in z1 at a budget z2 >= b, r2 the regret in z2 at a budget z1 >= b, in units of the
front's range, with budgets at every Pareto value (Lemma 23). "Middle" keeps the budgets between 10% and 90% of the
budgeted objective's range. Means over the 40 instances of data/kp/kp<n>_fronts.json.

  python kp_sweep_middle.py            # about 2 seconds, nothing is written

Expected output:
  n=50: worst r1/r2 18.5/20.1 | middle 10-90%: 15.3/16.2 | x sqrt(n): 1.08/1.15 | supported 10 of 46
  n=100: worst r1/r2 13.9/12.2 | middle 10-90%: 10.1/9.8 | x sqrt(n): 1.01/0.98 | supported 19 of 145
  n=200: worst r1/r2 9.8/9.7 | middle 10-90%: 7.4/7.3 | x sqrt(n): 1.05/1.03 | supported 29 of 334
"""
import os, json, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PK = os.path.join(ROOT, "data", "kp")
def prof(P, A):
    lo = P.min(0); hi = P.max(0); rg = hi - lo
    E = np.vstack([A, P[P[:, 0].argmax()][None], P[P[:, 1].argmax()][None]])
    st, dm, p1, p2 = [], [], [], []
    for x, y in P:
        ok = E[:, 1] >= y - 1e-9; st.append((x - E[ok, 0].max()) / rg[0]); p1.append((y - lo[1]) / rg[1])
        ok = E[:, 0] >= x - 1e-9; dm.append((y - E[ok, 1].max()) / rg[1]); p2.append((x - lo[0]) / rg[0])
    return map(np.array, (st, dm, p1, p2))
for n in (50, 100, 200):
    D = json.load(open(os.path.join(PK, f'kp{n}_fronts.json')))[:40]
    out = []
    for h in D:
        P = np.array(h['pareto'], float); S = np.array(h['supported'], bool)
        st, dm, p1, p2 = prof(P, P[S])
        mid1 = (p1 >= 0.1) & (p1 <= 0.9); mid2 = (p2 >= 0.1) & (p2 <= 0.9)
        out.append((st.max(), dm.max(), st[mid1].max(), dm[mid2].max(), S.sum(), len(P)))
    o = np.array(out); m = o.mean(0)
    print(f'n={n}: worst r1/r2 {100*m[0]:.1f}/{100*m[1]:.1f} | middle 10-90%: {100*m[2]:.1f}/{100*m[3]:.1f} | x sqrt(n): {m[2]*np.sqrt(n):.2f}/{m[3]*np.sqrt(n):.2f} | supported {m[4]:.0f} of {m[5]:.0f}')
