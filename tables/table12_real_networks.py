"""Table 12 (real networks): the reference front, the two sweeps and the learned budget attackers.

Regenerates every cell of Table 12: number of vertices, kind of reference (exact / best known), number of points
and unsupported share of the reference front, worst regret r_st / r_dm of the generous sweep (every supported
point) and of the practical sweep (one answer per price), and the anchored archive regret of two learned budget
attackers, as means over 5 seeds:
    sparse-trained       the model trained on sparse G(N, d/(N-1)), 12k steps, budgets on [0, 1]
    fine-tuned on host   the same model after 3,000 steps on the host, with budgets on the front's range
The caption says that the dense-trained model is similar; its numbers are printed for information.

Reads
    results/graph_real_networks/round07/grid_scores.json    one row per host; keys <arm>-<mode>-t<step>_s<seed>
        [@<tag>]_<view>: sparse-bud-t12000_s<seed>_arch (sparse-trained), ftR6-bud-t3000_s<seed>@ft_arch (fine-tuned),
        bigNF-bud-t12000_s<seed>_arch (dense-trained); st_anc_max / dm_anc_max are the anchored worst regrets
        (the reference front's two endpoints added to the learned answers).

Regrets are in % of C(N,2) pairs (stealth) and of the largest suspicion (damage).

    python tables/table12_real_networks.py [--results DIR] [--json FILE]
"""
import re, sys
import numpy as np
from _check import Check, load

ROWS = [  # host, name in the paper, then the row as printed
    ("case30", "case30", "30", "exact", "46", "11%", "1.4 / 1.0", "2.3 / 18.0", "7.1 / 10.8", "6.4 / 13.0"),
    ("case39", "case39", "39", "exact", "42", "7%", "0.3 / 2.4", "1.1 / 17.1", "5.2 / 19.3", "3.1 / 9.5"),
    ("case57", "case57", "57", "exact", "71", "21%", "0.7 / 1.8", "0.7 / 11.8", "8.5 / 33.3", "5.1 / 9.1"),
    ("case118", "case118", "118", "best known", "71", "51%", "0.8 / 12.0", "1.1 / 12.0", "13.0 / 46.4", "10.7 / 41.1"),
    ("case300", "case300", "300", "best known", "84", "70%", "4.8 / 18.6", "4.8 / 18.6", "19.5 / 40.2", "12.7 / 83.4"),
    ("karate", "karate", "34", "best known", "130", "68%", "23.0 / 4.0", "23.0 / 4.7", "14.7 / 14.1", "14.3 / 18.0"),
    ("lesmis", "Les Misérables", "77", "best known", "327", "82%", "5.7 / 7.9", "5.7 / 7.9", "12.1 / 17.7", "34.8 / 24.6"),
]


def anchored(r, pattern):
    """Mean over the seeds of the anchored worst regrets (stealth, damage) of the keys matching pattern, in %."""
    vs = [v for k, v in r.items() if re.fullmatch(pattern, k)]
    return 100 * float(np.mean([v["st_anc_max"] for v in vs])), 100 * float(np.mean([v["dm_anc_max"] for v in vs])), len(vs)


c = Check("Table 12, real networks")
R = {r["name"]: r for r in load("graph_real_networks", "round07", "grid_scores.json")}
dense = []
for nm, name, N, ref, pts, uns, gen, prac, sparse, ft in ROWS:
    r = R[nm]
    c.add(f"{name}: N", N, str(r["N"]))
    c.add(f"{name}: reference", ref, "exact" if r["exact"] else "best known")
    c.add(f"{name}: points", pts, str(r["n_ref"]))
    c.add(f"{name}: unsupported share", uns, 100 * r["uns_share"], "{:.0f}%")
    c.add(f"{name}: generous sweep, rst / rdm", gen, (100 * r["oracle_ws"]["st_max"], 100 * r["oracle_ws"]["dm_max"]))
    c.add(f"{name}: practical sweep, rst / rdm", prac, (100 * r["oracle_ext"]["st_max"], 100 * r["oracle_ext"]["dm_max"]))
    for lab, p, pat in (("sparse-trained", sparse, r"sparse-bud-t12000_s\d+_arch"), ("fine-tuned on host", ft, r"ftR6-bud-t3000_s\d+@ft_arch")):
        st, dm, n = anchored(r, pat)
        c.add(f"{name}: learned bud, arch, anchored, {lab}", p, (st, dm), note="" if n == 5 else f"{n} seeds")
    st, dm, n = anchored(r, r"bigNF-bud-t12000_s\d+_arch"); dense.append(f"{name} {st:.1f} / {dm:.1f}")
code = c.done()
print("   for information, caption 'the dense-trained model is similar' (bud, arch, anchored): " + "; ".join(dense))
sys.exit(code)
