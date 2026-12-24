"""Table 7 (large random and community hosts against the best known front) and the text that goes with it.

Regenerates
  - Table 7: per cell (two hosts), the unsupported share of the reference front, the generous sweep's worst
    r_st / r_dm, the worst r_st of the solver's own penalised sweep, the budget policy without size input in the
    archive and sel views (means over 2 hosts x 5 seeds, and the (host, seed) pairs out of 10 that beat the sweep in
    both directions), and stealthsolve with all 61 runs;
  - Section 7.2, "Large random and community hosts": what the block search changed, the beat counts by view, the
    ranges quoted for the sweep and for the solver's own penalised sweep, the comparison with stealthsolve;
  - Section 5: "we measure 11-21% for 50 <= N <= 200, and 16.4% at N = 200, rho = 0.8";
  - Appendix G.2, "Large hosts against a stronger reference", and the sentence of Appendix F.6 on the second and
    third block-search levels.

Reads
    results/graph_large_hosts/round07/e4ref_scores.json    the 20 hosts scored against four cumulative reference
                                                           fronts: r4 (stealthsolve and all policy samples), +e1,
                                                           +e2, +e3 (adding the block search at three effort
                                                           levels); Table 7 uses the strongest, +e3
    results/graph_large_hosts/round04/big_scores.json      the first scoring, against the r4 reference (the "before"
                                                           numbers of the text; identical to level r4 above)

Policies: bigNF-bud = budget loss without the size input, large set-up, 12k steps (bigNF-pen, big-ws likewise).
Regrets are in % of C(N,2) pairs (stealth) and of the largest suspicion (damage).

    python tables/table07_large_hosts.py [--results DIR] [--json FILE]
"""
import re, sys
import numpy as np
from _check import Check, load

CELLS = [  # (kind, label or p, N), name in the paper, then the row as printed:
    #        unsup., sweep rst / rdm, penalised sweep rst, arch rst / rdm (pairs), sel rst / rdm (pairs), stealthsolve all
    (("er", 0.5, 50), "G(50, 0.5)", "85%", "21.3 / 9.9", "42.4", "4.4 / 7.3 (10)", "6.4 / 11.5 (0)", "6.1 / 9.6"),
    (("er", 0.5, 100), "G(100, 0.5)", "89%", "13.1 / 6.4", "34.1", "5.2 / 8.8 (0)", "7.2 / 12.7 (0)", "7.8 / 8.0"),
    (("er", 0.5, 200), "G(200, 0.5)", "91%", "10.9 / 11.7", "49.2", "6.2 / 9.5 (8)", "7.9 / 12.1 (5)", "7.4 / 8.0"),
    (("er", 0.8, 50), "G(50, 0.8)", "81%", "18.2 / 7.7", "50.9", "3.6 / 5.0 (10)", "6.0 / 8.7 (3)", "5.8 / 6.3"),
    (("er", 0.8, 100), "G(100, 0.8)", "88%", "14.5 / 12.6", "50.5", "3.7 / 5.8 (10)", "5.9 / 9.1 (10)", "6.4 / 5.9"),
    (("er", 0.8, 200), "G(200, 0.8)", "94%", "16.4 / 17.3", "50.3", "4.9 / 6.7 (10)", "6.3 / 9.2 (10)", "5.8 / 5.9"),
    (("sbm", "weak", 100), "SBM weak, N = 100", "91%", "43.1 / 14.3", "49.0", "7.2 / 9.6 (10)", "9.0 / 13.4 (9)", "7.2 / 8.2"),
    (("sbm", "weak", 200), "SBM weak, N = 200", "93%", "44.8 / 15.6", "45.3", "10.9 / 10.6 (10)", "12.9 / 13.0 (10)", "11.6 / 7.8"),
    (("sbm", "strong", 100), "SBM strong, N = 100", "93%", "15.8 / 18.7", "24.6", "4.3 / 9.4 (10)", "6.8 / 13.7 (10)", "3.8 / 8.9"),
    (("sbm", "strong", 200), "SBM strong, N = 200", "94%", "16.1 / 19.1", "24.9", "6.4 / 13.3 (10)", "9.6 / 17.4 (8)", "3.2 / 8.2"),
]
ER = [x[0] for x in CELLS if x[0][0] == "er"]


def cell_of(r):
    return (r["kind"], r["label"] or r["p_in"], r["N"])


def pairs(level, arm, view):
    """[(policy scores, generous sweep's scores)] for the (host, seed) pairs of one host at one reference level."""
    return [(v, level["oracle_ws"]) for k, v in level.items() if re.fullmatch(re.escape(arm) + r"-t\d+_s\d+_" + view, k)]


def beat(v, o):
    return v["st_max"] < o["st_max"] and v["dm_max"] < o["dm_max"]


def rng(xs, fmt="{:.0f}"):
    return fmt.format(min(xs)) + "–" + fmt.format(max(xs))


c = Check("Table 7, Sections 7.2 and 5, Appendices G.2 and F.6: large hosts")
rows = load("graph_large_hosts", "round07", "e4ref_scores.json")
first = {r["id"]: r for r in load("graph_large_hosts", "round04", "big_scores.json")}
TOP = {cell: [r["levels"]["+e3"] for r in rows if cell_of(r) == cell] for cell, *_ in CELLS}     # strongest reference
R4 = {cell: [first[r["id"]] for r in rows if cell_of(r) == cell] for cell, *_ in CELLS}          # first reference
mean = lambda T, k, m: 100 * float(np.mean([t[k][m] for t in T]))


def learned(T, arm, view):
    vs = [p for t in T for p in pairs(t, arm, view)]
    return 100 * float(np.mean([v["st_max"] for v, _ in vs])), 100 * float(np.mean([v["dm_max"] for v, _ in vs])), sum(beat(v, o) for v, o in vs), len(vs)


A, S = {}, {}
for cell, name, uns, sweep, pen, arch, sel, allr in CELLS:
    T = TOP[cell]; A[cell] = learned(T, "bigNF-bud", "arch"); S[cell] = learned(T, "bigNF-bud", "sel")
    c.add(f"{name}: unsupported share", uns, 100 * float(np.mean([t["uns_share"] for t in T])), "{:.0f}%", note="" if len(T) == 2 else f"{len(T)} hosts")
    c.add(f"{name}: sweep rst / rdm", sweep, (mean(T, "oracle_ws", "st_max"), mean(T, "oracle_ws", "dm_max")))
    c.add(f"{name}: solver's own penalised sweep, rst", pen, mean(T, "solver_pen", "st_max"))
    for lab, p, x in (("arch", arch, A[cell]), ("sel", sel, S[cell])):
        c.add(f"{name}: bud, no size input, {lab}, rst / rdm (pairs)", p, f"{x[0]:.1f} / {x[1]:.1f} ({x[2]})",
              note=f"unrounded {x[0]:.4g} / {x[1]:.4g}" + ("" if x[3] == 10 else f"; {x[3]} pairs"))
    c.add(f"{name}: stealthsolve, all 61 runs", allr, (mean(T, "solver_all", "st_max"), mean(T, "solver_all", "dm_max")))

# ---------------------------------------------------------------- Section 7.2, "Large random and community hosts"
er200 = [r for r in rows if r["kind"] == "er" and r["N"] == 200]
st = lambda r, lev: 100 * r["levels"][lev]["oracle_ws"]["st_max"]
before = [100 * first[r["id"]]["oracle_ws"]["st_max"] for r in er200]; after = [st(r, "+e3") for r in er200]
c.add("text: sweep's worst rst on the four N = 200 random hosts, before the block search", "25–36%", rng(before) + "%")
c.add("text: the same, after", "8–17%", rng(after) + "%")
rise = []          # per host and arm: the larger of the two directions' rise of the archive regret (mean over seeds)
for r in er200:
    for arm in ("bigNF-bud", "bigNF-pen"):
        ks = [k for k in r["levels"]["r4"] if re.fullmatch(re.escape(arm) + r"-t\d+_s\d+_arch", k)]
        rise.append(max(100 * float(np.mean([r["levels"]["+e3"][k][m] - r["levels"]["r4"][k][m] for k in ks])) for m in ("st_max", "dm_max")))
c.add("text: rise of the learned archives' regrets (points)", "1.3–2.7", rng(rise, "{:.1f}"))
last = [abs(st(r, "+e3") - st(r, "+e2")) for r in er200]
c.add("text: the highest effort level moved the sweep by at most one point", "yes", "yes" if max(last) <= 1 else "no",
      note="moves on the four hosts: " + ", ".join(f"{x:.2f}" for x in last))
c.add("text: cells where the archive beats the sweep on all 10 pairs", "8 of the 10", f"{sum(A[x[0]][2] == 10 for x in CELLS)} of the {len(CELLS)}")
c.add("text: pairs beaten at G(200, 0.5), archive", "8 of 10", f"{A[('er', 0.5, 200)][2]} of {A[('er', 0.5, 200)][3]}")
T = TOP[("er", 0.5, 100)]
c.add("text: G(100, 0.5), stealth: archive against sweep", "5.2% against 13.1%", f"{A[('er', 0.5, 100)][0]:.1f}% against {mean(T, 'oracle_ws', 'st_max'):.1f}%")
c.add("text: G(100, 0.5), damage: archive against sweep", "8.8% against 6.4%", f"{A[('er', 0.5, 100)][1]:.1f}% against {mean(T, 'oracle_ws', 'dm_max'):.1f}%")
c.add("text: pairs beaten at G(100, 0.5), archive", "no pair", "no pair" if A[("er", 0.5, 100)][2] == 0 else str(A[("er", 0.5, 100)][2]))
pen_counts = [learned(TOP[x[0]], "bigNF-pen", "arch")[2] for x in CELLS]
c.add("text: the pen policy gives the same counts (archive)", "yes", "yes" if pen_counts == [A[x[0]][2] for x in CELLS] else "no",
      note="pen: " + ", ".join(map(str, pen_counts)))
c.add("text: sel view, cells with at least 8 of 10 pairs", "6", str(sum(S[x[0]][2] >= 8 for x in CELLS)))
low = [x[0] for x in CELLS if S[x[0]][2] < 8]
c.add("text: sel view, where it does not, it loses in damage", "yes",
      "yes" if all(S[cell][1] > mean(TOP[cell], "oracle_ws", "dm_max") for cell in low) else "no", note=f"{len(low)} cells, compared on cell means")
ratio = [mean(TOP[x[0]], "oracle_ws", "st_max") / A[x[0]][0] for x in CELLS]
c.add("text: archives win in stealth everywhere", "yes", "yes" if min(ratio) > 1 else "no")
c.add("text: ... by a factor of", "1.8 to 6", f"{min(ratio):.1f} to {max(ratio):.0f}", note=f"unrounded {min(ratio):.3g} to {max(ratio):.3g}")
ws = sum(learned(TOP[cell], "big-ws", v)[2] for cell in ER if cell[2] >= 100 for v in ("arch", "sel"))
c.add("text: weighted-sum policy, pairs beaten on the random hosts with N >= 100", "no pair", "no pair" if ws == 0 else str(ws), note="archive and sel views")
sw = [mean(TOP[cell], "oracle_ws", "st_max") for cell in ER]
c.add("text: the sweep loses, on G(N, rho)", "11–21%", rng(sw) + "%")
T = TOP[("er", 0.8, 200)]
c.add("text: sweep at N = 200, rho = 0.8", "16.4% / 17.3%", f"{mean(T, 'oracle_ws', 'st_max'):.1f}% / {mean(T, 'oracle_ws', 'dm_max'):.1f}%")
c.add("text: at N = 200, rho = 0.5 the sweep loses less than 1/6", "yes", "yes" if mean(TOP[("er", 0.5, 200)], "oracle_ws", "st_max") < 100 / 6 else "no")
c.add("text: weak communities raise the loss to", "43–45%", rng([mean(TOP[cell], "oracle_ws", "st_max") for cell, *_ in CELLS if cell[1] == "weak"]) + "%")
c.add("text: a sweep with a real heuristic solver loses", "25–51%", rng([mean(TOP[cell], "solver_pen", "st_max") for cell, *_ in CELLS]) + "%")
ok = all(A[cell][0] < mean(TOP[cell], "solver_all", "st_max") and A[cell][1] > mean(TOP[cell], "solver_all", "dm_max") for cell in ER if cell[2] == 200)
c.add("text: G(N, rho), N = 200: archive better in stealth, worse in damage than stealthsolve", "yes", "yes" if ok else "no")
ok = all(A[cell][0] > mean(TOP[cell], "solver_all", "st_max") and A[cell][1] > mean(TOP[cell], "solver_all", "dm_max") for cell, *_ in CELLS if cell[1] == "strong")
c.add("text: strong-community hosts: the solver is better in both", "yes", "yes" if ok else "no")

# ---------------------------------------------------------------- Section 5
c.add("Section 5: sweep's loss measured for 50 <= N <= 200", "11–21%", rng(sw) + "%")
c.add("Section 5: at N = 200, rho = 0.8", "16.4%", mean(T, "oracle_ws", "st_max"), "{:.1f}%")

# ---------------------------------------------------------------- Appendix G.2 and F.6
c.add("App. G.2: sweep's worst rst on the four N = 200 random hosts, first reference", "25.1, 34.9, 26.5 and 36.1%",
      ", ".join(f"{x:.1f}" for x in before[:-1]) + f" and {before[-1]:.1f}%")
c.add("App. G.2: the same, strongest reference", "7.9, 14.0, 16.7 and 16.0%", ", ".join(f"{x:.1f}" for x in after[:-1]) + f" and {after[-1]:.1f}%")
c.add("App. G.2: rise of the learned archives' worst regrets (points)", "1.3 to 2.7", f"{min(rise):.1f} to {max(rise):.1f}")
cell = ("er", 0.5, 50)
c.add("App. G.2: G(50, 0.5), sweep's rst, first -> strongest reference", "16.0 → 21.3%", f"{mean(R4[cell], 'oracle_ws', 'st_max'):.1f} → {mean(TOP[cell], 'oracle_ws', 'st_max'):.1f}%")
cell = ("er", 0.5, 100)
c.add("App. G.2: G(100, 0.5), sweep's rdm fell", "from 18.3 to 6.4%", f"from {mean(R4[cell], 'oracle_ws', 'dm_max'):.1f} to {mean(TOP[cell], 'oracle_ws', 'dm_max'):.1f}%")
for arm in ("bigNF-bud", "bigNF-pen"):
    vs = [p for t in TOP[cell] for p in pairs(t, arm, "arch")]
    c.add(f"App. G.2: G(100, 0.5), {arm[6:]} archives losing in damage", "every pair", "every pair" if all(v["dm_max"] > o["dm_max"] for v, o in vs) else
          f"{sum(v['dm_max'] > o['dm_max'] for v, o in vs)} of {len(vs)}")
fell = [name for cell, name, *_ in CELLS if S[cell][2] < learned(R4[cell], "bigNF-bud", "sel")[2]]
c.add("App. G.2: sel counts fell on the rho = 0.5 hosts and on G(50, 0.8)", "yes",
      "yes" if {"G(50, 0.5)", "G(100, 0.5)", "G(200, 0.5)", "G(50, 0.8)"} <= set(fell) else "no", note="cells where the bud sel count fell: " + "; ".join(fell))
c.add("App. F.6: second to third level, the sweep's worst rst on the N = 200 random hosts moved by at most one point", "yes",
      "yes" if max(last) <= 1 else "no", note=f"largest move {max(last):.2f}")
sys.exit(c.done())
