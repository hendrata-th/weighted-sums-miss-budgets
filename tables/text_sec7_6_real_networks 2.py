"""In-text numbers of Section 7.6 (real networks) and of Appendix G.2, "Real networks: what we tried" and
"Real networks." (Table 12 itself: table12_real_networks.py; the karate certificate of Proposition 24 has its own
script.)

Regenerates
  - the sweeps on the exact grids (at most 1.4% of pairs and 2.4% of suspicion, 7-21% unsupported, 12-18% lost by one
    answer per price) and the structure of those fronts: hull vertices, points on hull edges strictly between
    vertices, the hull edge that carries the most points, and the distance of the best strongly convex fit;
  - that no learned attacker beats either sweep, the karate comparison, the number of evaluation budgets that land on
    the front before and after the range fix, the effect of the range fix on fine-tuning, the random look-alikes;
  - Appendix G.2: the anchored change from moving the budgets onto the front's range, seeds on which the range fix
    helps, front points recovered and hypervolume of the learned archives, the sweep's regret on the karate club at
    Susp <= 7 and Susp <= 9.

Reads
    results/graph_real_networks/round07/grid_scores.json        every host scored against its reference front
        (keys <arm>-<mode>-t<step>_s<seed>[@<tag>]_<view>[_rng]; tag r7m = budgets on the front's range, ft / ftu =
        fine-tuned on the host and evaluated on the front's range / on [0, 1]; _rng = stealth in units of the
        front's PC range)
    results/graph_real_networks/round07/grid_exact_<host>.json  exact MIP fronts of case30, case39, case57 and the
        exact pieces of the karate front
    results/graph_real_networks/round07/grid_ref_karate.json, grid_pol_*_karate.json   stealthsolve's answers and
        every policy sample on the karate club: with the exact pieces they give its best known front
    results/graph_real_networks/round07/grid_pol_r7m_<grid>.json   the samples of the random-graph models with budgets
        on the front's range (whether an archive holds a zero-suspicion attack)
    data/graph/hosts7.json (the networks), data/graph/anchors7.json (the top of each host's budget range)

Units: stealth regret in % of C(N,2) pairs, damage regret in % of the largest suspicion. The strongly convex fit
needs scipy (linear programs); everything else is numpy. A statement of the form "about x" is counted as reproduced
when the recomputed values lie within 15% of x.

    python tables/text_sec7_6_real_networks.py [--results DIR] [--json FILE]
"""
import glob, json, os, re, sys, collections
import numpy as np
from _check import Check, options, DATA

RES = options()[0]
RD = os.path.join(RES, "graph_real_networks", "round07")
HOSTS = json.load(open(os.path.join(DATA, "graph", "hosts7.json")))
ANCHORS = json.load(open(os.path.join(DATA, "graph", "anchors7.json")))
EXACT = ("case30", "case39", "case57"); GRIDS = EXACT + ("case118", "case300"); REAL = GRIDS + ("karate", "lesmis")
MARGIN = 1.6          # top of the budget range on a host: chi = min(1, MARGIN * PC_top / C(N,2))


def host(nm):
    """N, C(N,2), the largest suspicion (f(k) = k: number of common-neighbour pairs) and the connected pairs."""
    g = HOSTS[nm]; N = g["N"]; A = np.zeros((N, N), np.int64)
    for u, v in g["edges"]: A[u, v] = A[v, u] = 1
    smax = float((A @ A)[np.triu_indices(N, 1)].sum()); seen = np.zeros(N, bool); top = 0
    for s in range(N):
        if seen[s]: continue
        comp = [s]; seen[s] = True; k = 0
        while k < len(comp):
            for w in np.nonzero(A[comp[k]])[0]:
                if not seen[w]: seen[w] = True; comp.append(int(w))
            k += 1
        top += len(comp) * (len(comp) - 1) // 2
    return N, N * (N - 1) // 2, smax, top


def envelope(points):
    """Pareto envelope of (pc, susp) points, both minimised, pc ascending."""
    env = []
    for pc, s in sorted(set((int(a), float(b)) for a, b in points), key=lambda t: (t[1], t[0])):
        if not env or pc < env[-1][0]: env.append((pc, s))
    return sorted(env)


def reference(nm):
    """The reference front as the scoring built it: the exact MIP front where it is proved, otherwise the envelope of
    the two trivial attacks, stealthsolve's answers, every policy sample and the exact pieces."""
    N, M, smax, top = host(nm); ends = [(0, smax), (top, 0.0)]; xf = os.path.join(RD, f"grid_exact_{nm}.json")
    X = json.load(open(xf)) if os.path.exists(xf) else None
    xpts = [(p["pc"], float(p["susp"])) for p in X["front"]] if X else []
    if X and X["exact"]: par = envelope(xpts + ends)
    else:
        ref = json.load(open(os.path.join(RD, f"grid_ref_{nm}.json"))); pts = ends + [tuple(x) for x in ref["pen"]] + [tuple(x) for x in ref["con"]]
        for pf in sorted(glob.glob(os.path.join(RD, f"grid_pol_*_{nm}.json"))):
            for d in json.load(open(pf))["nets"].values(): pts += [tuple(x) for x in d["arch"]] + [tuple(x) for x in d["sel"]]
        par = envelope(pts + xpts)
    return [(int(pc), int(round(s))) for pc, s in par], M, smax, X


def hull(par):
    """Exact lower convex hull of a front (pc ascending). Returns (indices of the hull vertices, supported mask):
    the practical sweep returns the vertices, the generous sweep every point on the hull."""
    idx = []
    for i, (x, y) in enumerate(par):
        while len(idx) >= 2:
            (x1, y1), (x2, y2) = par[idx[-2]], par[idx[-1]]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= 0: idx.pop()
            else: break
        idx.append(i)
    sup = np.zeros(len(par), bool); sup[idx] = True
    for a, b in zip(idx[:-1], idx[1:]):
        (x1, y1), (x2, y2) = par[a], par[b]
        for i in range(a + 1, b):
            x, y = par[i]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) == 0: sup[i] = True
    return idx, sup


def fit(P, mu, K=400):
    """Best mu-strongly convex decreasing curve through the front P (q, s): a linear program on a grid of K nodes plus
    the front's abscissae, minimising the largest vertical deviation. Returns (nodes, values, slopes, Hausdorff
    distance between the front and the curve)."""
    from scipy.optimize import linprog
    q = np.array([p[0] for p in P]); s = np.array([p[1] for p in P])
    nodes = np.unique(np.concatenate([np.linspace(q.min(), q.max(), K), q])); n = len(nodes); h = np.diff(nodes)
    A_ub, b_ub = [], []
    for j in range(1, n - 1):                    # slope_j - slope_{j-1} >= mu * (nodes[j+1] - nodes[j-1]) / 2
        row = np.zeros(n + 1); row[j - 1] += 1 / h[j - 1]; row[j] -= 1 / h[j - 1] + 1 / h[j]; row[j + 1] += 1 / h[j]
        A_ub.append(-row); b_ub.append(-mu * (h[j - 1] + h[j]) / 2)
    for j in range(n - 1):                       # decreasing
        row = np.zeros(n + 1); row[j + 1] = 1; row[j] = -1; A_ub.append(row); b_ub.append(0)
    for i, j in enumerate(np.searchsorted(nodes, q)):      # |g(q_i) - s_i| <= t
        row = np.zeros(n + 1); row[j] = 1; row[n] = -1; A_ub.append(row); b_ub.append(s[i])
        row = np.zeros(n + 1); row[j] = -1; row[n] = -1; A_ub.append(row); b_ub.append(-s[i])
    c = np.zeros(n + 1); c[n] = 1
    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=[(None, None)] * n + [(0, None)], method="highs")
    if r.status != 0: return None
    g = r.x[:n]; xs = np.linspace(nodes[0], nodes[-1], 4000); gs = np.interp(xs, nodes, g)
    D = np.sqrt((xs[None, :] - q[:, None]) ** 2 + (gs[None, :] - s[:, None]) ** 2)
    return nodes, g, np.diff(g) / h, max(D.min(1).max(), D.min(0).max())


def best_fit_distance(P, mus, frac=(0.25, 0.75)):
    """Distance d of the fit that gives the smallest bound of Lemma 18, 2 tau + 2 d (1 + 1/l) with
    tau = 2 sqrt((1 + L) d / mu) and slopes between l and L on the middle half of the front's range."""
    q = np.array([p[0] for p in P]); a = q.min() + frac[0] * (q.max() - q.min()); b = q.min() + frac[1] * (q.max() - q.min()); best = None
    for mu in mus:
        f = fit(P, mu)
        if f is None: continue
        nodes, g, sl, d = f; mid = (nodes[:-1] >= a) & (nodes[1:] <= b)
        if not mid.any(): continue
        L, l = -sl[mid].min(), -sl[mid].max()
        if l <= 0: continue
        bound = 4 * np.sqrt((1 + L) * d / mu) + 2 * d * (1 + 1 / l)
        if best is None or bound < best[0]: best = (bound, d, mu)
    return best


def groups(r, tag, view="arch", rng=False):
    """{arm-mode-step: [scores, one per seed]} of one host; tag '' = budgets on [0, 1], else '@tag'."""
    G = collections.defaultdict(list); suf = ("@" + tag if tag else "") + "_" + view + ("_rng" if rng else "")
    for k, v in r.items():
        if not isinstance(v, dict) or not k.endswith(suf) or k.startswith(("oracle", "solver")): continue
        base = k[:-len(suf)]
        if not tag and "@" in base: continue
        G[re.sub(r"_s\d+$", "", base)].append(v)
    return G


def m(vs, key): return float(np.mean([v[key] for v in vs]))
def rng(xs, fmt="{:.0f}", sep="–"): return fmt.format(min(xs)) + sep + fmt.format(max(xs))
def about(xs, target, rel=0.15): return all(abs(x - target) <= rel * target for x in xs)


c = Check("Section 7.6 and Appendix G.2, real networks")
R = {r["name"]: r for r in json.load(open(os.path.join(RD, "grid_scores.json")))}
gen = lambda nm, k: 100 * R[nm]["oracle_ws"][k]; prac = lambda nm, k: 100 * R[nm]["oracle_ext"][k]

# ---------------------------------------------------------------- the sweeps on the exact grids
c.add("generous sweep on the exact grids loses at most (pairs)", "1.4%", max(gen(n, "st_max") for n in EXACT), "{:.1f}%")
c.add("... and at most (suspicion)", "2.4%", max(gen(n, "dm_max") for n in EXACT), "{:.1f}%")
c.add("karate club, generous sweep (certified)", "23%", gen("karate", "st_max"), "{:.0f}%")
c.add("unsupported share of the exact grid fronts", "7–21%", rng([100 * R[n]["uns_share"] for n in EXACT]) + "%")
c.add("one answer per price loses (maximum suspicion)", "12–18%", rng([prac(n, "dm_max") for n in EXACT]) + "%")

# ---------------------------------------------------------------- structure of the exact grid fronts
vert, tied, share, edge_pts, edge_s, dist = [], [], [], [], [], []
mus = np.geomspace(0.01, 1000, 41)
for nm in EXACT:
    par, M, smax, _ = reference(nm); idx, sup = hull(par)
    assert len(par) == R[nm]["n_ref"], "the front rebuilt from grid_exact differs from the scored one"
    vert.append(len(idx)); tied.append(int(sup.sum()) - len(idx)); share.append(100 * tied[-1] / len(par))
    edges = [(int(sup[a:b + 1].sum()), (par[a][1] - par[b][1]) / smax) for a, b in zip(idx[:-1], idx[1:])]
    n_e, s_e = max(edges, key=lambda e: e[0]); edge_pts.append(n_e); edge_s.append(100 * s_e)
    dist.append(100 * best_fit_distance([(pc / M, s / smax) for pc, s in par], mus)[1])
c.add("share of each exact grid front on hull edges, strictly between vertices", "44% and 60%", f"{min(share):.0f}% and {max(share):.0f}%")
c.add("points on hull edges (case30, case39, case57)", "23, 25 and 31", f"{tied[0]}, {tied[1]} and {tied[2]}")
c.add("hull vertices (case30, case39, case57)", "18, 14 and 25", f"{vert[0]}, {vert[1]} and {vert[2]}")
c.add("front points on the single straight edge that carries most", "9 to 12", rng(edge_pts, "{}", " to "))
c.add("... which spans (maximum suspicion)", "13–20%", rng(edge_s) + "%")
c.add("distance of the closest strongly convex fit", "2.6–5.5%", rng(dist, "{:.1f}") + "%", note="case30, case39, case57: " + ", ".join(f"{x:.2f}" for x in dist))

# ---------------------------------------------------------------- karate club: reference front and the sweep on it
par, M, smax, X = reference("karate"); idx, sup = hull(par)
c.add("karate: points of the best known front (rebuilt here; Table 12)", "130", str(len(par)))
low = sorted(p["susp"] for p in X["front"]); gap = int(np.argmax(np.diff(low)))
c.add("karate: exact MIP pieces", "Susp ≤ 11 and Susp ≥ 56", f"Susp ≤ {low[gap]} and Susp ≥ {low[gap + 1]}")


def sweep_loss(b):
    """Pairs lost by the generous sweep at the budget Susp <= b: best supported answer minus best answer."""
    return min(pc for (pc, s), ok in zip(par, sup) if ok and s <= b) - min(pc for pc, s in par if s <= b)


worst = max(sorted({s for _, s in par}), key=sweep_loss)
c.add("karate: the sweep's worst budget (on the best known front; the certificate has its own script)", "Susp ≤ 10", f"Susp ≤ {worst}")
c.add("karate: pairs lost there (best known front)", "129 of 561", f"{sweep_loss(worst)} of {M}")
c.add("App. G.2: karate, the sweep's regret at Susp <= 7", "15%", 100 * sweep_loss(7) / M, "{:.0f}%")
c.add("App. G.2: karate, the sweep's regret at Susp <= 9", "20%", 100 * sweep_loss(9) / M, "{:.0f}%")

# ---------------------------------------------------------------- the learned attackers
n_gen = n_prac = n_all = 0                       # every scored variant: all arms, steps, views, units, raw and anchored
for nm in REAL:
    r = R[nm]
    for k, v in r.items():
        if not isinstance(v, dict) or k.startswith(("oracle", "solver")): continue
        u = "_rng" if k.endswith("_rng") else ""; o, e = r["oracle_ws" + u], r["oracle_ext" + u]; n_all += 1
        for a in ("", "_anc"):
            n_gen += v[f"st{a}_max"] < o["st_max"] and v[f"dm{a}_max"] < o["dm_max"]
            if nm in GRIDS: n_prac += v[f"st{a}_max"] < e["st_max"] and v[f"dm{a}_max"] < e["dm_max"]
c.add("learned attackers beating the generous sweep in both directions on a real network", "none", "none" if n_gen == 0 else str(n_gen),
      note=f"{n_all} scored (host, variant, seed, view) entries, raw and anchored")
c.add("learned attackers beating the practical sweep on a grid", "none", "none" if n_prac == 0 else str(n_prac))
TAB = {"sparse-trained": ("", "sparse-bud-t12000"), "fine-tuned": ("ft", "ftR6-bud-t3000"), "dense-trained": ("", "bigNF-bud-t12000")}
anc = {nm: {lab: (100 * m(groups(R[nm], tag)[g], "st_anc_max"), 100 * m(groups(R[nm], tag)[g], "dm_anc_max")) for lab, (tag, g) in TAB.items()} for nm in REAL}
ok = all(st > gen(nm, "st_max") and dm > gen(nm, "dm_max") for nm in GRIDS + ("lesmis",) for st, dm in anc[nm].values())
c.add("on the grids and Les Miserables they lose in both directions", "yes", "yes" if ok else "no", note="anchored archive means of Table 12 and the dense-trained model")
k2 = [anc["karate"][lab] for lab in ("sparse-trained", "fine-tuned")]
c.add("karate: learned stealth regret against the sweep's", "14–15% against 23%", rng([x[0] for x in k2]) + f"% against {gen('karate', 'st_max'):.0f}%")
c.add("karate: learned damage regret against the sweep's", "14–18% against 4%", rng([x[1] for x in k2]) + f"% against {gen('karate', 'dm_max'):.0f}%")

# budgets that land on the front
cov = {nm: R[nm]["pc_range"] / R[nm]["M"] for nm in GRIDS}
chi = {nm: min(1.0, MARGIN * ANCHORS[nm]["pc_top"] / (ANCHORS[nm]["N"] * (ANCHORS[nm]["N"] - 1) / 2)) for nm in GRIDS}
n01 = [sum(i / 40 <= cov[nm] + 1e-12 for i in range(41)) for nm in GRIDS]
nchi = [sum(chi[nm] * i / 40 <= cov[nm] + 1e-12 for i in range(41)) for nm in GRIDS]
c.add("on the grids the front ends at (share of all pairs)", "10–29%", rng([100 * x for x in cov.values()]) + "%")
c.add("evaluation budgets on [0, 1] that land on the front, of 41", "5 to 12", rng(n01, "{}", " to "))
c.add("... with the budgets on the front's range [0, chi]", "17 to 26", rng(nchi, "{}", " to "))

# fine-tuning on the network, 3,000 steps: from dense-trained (ftR3), sparse-trained (ftR6) or random weights (scr)
n_ft = sum(v[f"st{a}_max"] < R[nm]["oracle_ws"]["st_max"] and v[f"dm{a}_max"] < R[nm]["oracle_ws"]["dm_max"]
           for nm in REAL for arm in ("ftR3", "ftR6", "scr") for v in groups(R[nm], "ft")[arm + "-bud-t3000"] for a in ("", "_anc"))
c.add("fine-tuned attackers (dense, sparse or random start) beating the generous sweep", "none", "none" if n_ft == 0 else str(n_ft))
# range fix: dense-trained model fine-tuned with budgets on the front's range (ftR3, evaluated there) against the same
# fine-tuning with budgets on [0, 1] (ftR3nm, evaluated there)
fac, dm5, st5, st_fix = [], [], [], []
for nm in EXACT:
    a, b = groups(R[nm], "ft")["ftR3-bud-t3000"], groups(R[nm], "ftu")["ftR3nm-bud-t3000"]
    fac.append(m(b, "dm_max") / m(a, "dm_max")); dm5.append(sum(x["dm_max"] < y["dm_max"] for x, y in zip(a, b)))
    st5.append(sum(x["st_anc_max"] < y["st_anc_max"] for x, y in zip(a, b))); st_fix.append(m(a, "st_anc_max") / m(b, "st_anc_max"))
c.add("range fix cuts the fine-tuned dense model's damage regret on the exact grids by a factor of", "2 to 3", rng(fac, "{:.0f}", " to "),
      note="case30, case39, case57: " + ", ".join(f"{x:.2f}" for x in fac))
c.add("... on how many seeds per grid", "5 of 5", "5 of 5" if dm5 == [5, 5, 5] else ", ".join(map(str, dm5)) + " of 5")
c.add("... but not its stealth regret (anchored, ratio with / without the fix below 0.9 on no grid)", "yes", "yes" if min(st_fix) >= 0.9 else "no",
      note="ratios: " + ", ".join(f"{x:.2f}" for x in st_fix))
c.add("the sweep's damage regret on the exact grids ('the sweep's 1-2%')", "1–2%", rng([gen(n, "dm_max") for n in EXACT]) + "%",
      note="lowest fine-tuned damage regret on these grids: " + f"{min(100 * m(groups(R[n], 'ft')[a + '-bud-t3000'], 'dm_max') for n in EXACT for a in ('ftR3', 'ftR6')):.1f}%")

# sparse random look-alikes G(N, M) with each grid's numbers of vertices and edges
alike = {nm: [R[f"er_{nm}_{i}"] for i in (0, 1)] for nm in GRIDS}
n_er = sum(v[f"st{a}_max"] < x["oracle_ws"]["st_max"] and v[f"dm{a}_max"] < x["oracle_ws"]["dm_max"]
           for nm in GRIDS for x in alike[nm] for v in groups(x, "")["sparse-bud-t12000"] for a in ("", "_anc"))
c.add("sparse-trained model beating the sweep on a random look-alike, any seed", "none", "none" if n_er == 0 else str(n_er))
r_raw, r_anc = [], []
for nm in GRIDS:
    g = groups(R[nm], "", rng=True)["sparse-bud-t12000"]; h = [v for x in alike[nm] for v in groups(x, "", rng=True)["sparse-bud-t12000"]]
    r_raw.append(m(h, "st_max") / m(g, "st_max")); r_anc.append(m(h, "st_anc_max") / m(g, "st_anc_max"))
c.add("anchored stealth regret on the look-alikes within a factor of two of the grid's, sizes", "four of five",
      {4: "four", 5: "five", 3: "three"}.get(sum(0.5 <= x <= 2 for x in r_anc), str(sum(0.5 <= x <= 2 for x in r_anc))) + " of five",
      note="look-alike / grid, range units: " + ", ".join(f"{x:.2f}" for x in r_anc))
c.add("App. G.2: unanchored, in units of the front's range, look-alike / grid", "a fifth to a half",
      "a fifth to a half" if about([min(r_raw)], 0.2) and about([max(r_raw)], 0.5) else rng(r_raw, "{:.2f}"), note=", ".join(f"{x:.2f}" for x in r_raw))

# ---------------------------------------------------------------- Appendix G.2, "Real networks: what we tried"
chg = []                                        # budgets on [0, 1] -> on the front's range, no retraining, anchored
for nm in ("case30", "case39", "case57", "case118"):
    for arm in ("bigNF-bud-t12000", "sparse-bud-t12000"):
        chg.append(100 * (m(groups(R[nm], "r7m")[arm], "st_anc_max") / m(groups(R[nm], "")[arm], "st_anc_max") - 1))
c.add("App. G.2: anchored change of the archives' stealth regret from moving the budgets", "−11% and +10%",
      f"{min(chg):+.0f}% and {max(chg):+.0f}%".replace("-", "−"), note="dense- and sparse-trained bud on case30, 39, 57, 118")
c.add("App. G.2: ... so it is not cut by a third on any grid", "yes", "yes" if min(chg) > -100 / 3 else "no")
zero = 0; lost = []                             # the same archives with budgets on [0, chi], unanchored
for nm in GRIDS:
    nets = json.load(open(os.path.join(RD, f"grid_pol_r7m_{nm}.json")))["nets"]
    for arm in ("bigNF-bud-t12000", "sparse-bud-t12000"):
        zero += sum(any(s == 0 for _, s in d["arch"]) for k, d in nets.items() if re.fullmatch(re.escape(arm) + r"_s\d+", k))
        lost.append(100 * m(groups(R[nm], "r7m")[arm], "st_max"))
c.add("App. G.2: with budgets on [0, chi] only, archives that contain a zero-suspicion attack (grids)", "never", "never" if zero == 0 else str(zero),
      note="dense- and sparse-trained bud, 5 seeds, 5 grids")
c.add("App. G.2: ... so unanchored they lose most of the pairs at the smallest stealth budgets", "yes", "yes" if min(lost) > 50 else "no",
      note=f"worst stealth regret {min(lost):.0f}-{max(lost):.0f}% of all pairs (a budget with no answer is charged every pair)")
st5u = []                                       # unanchored, each in units of the front's range: the comparison as first scored
for nm in EXACT:
    a, b = groups(R[nm], "ft", rng=True)["ftR3-bud-t3000"], groups(R[nm], "ftu", rng=True)["ftR3nm-bud-t3000"]
    st5u.append(sum(x["st_max"] < y["st_max"] for x, y in zip(a, b)))
c.add("App. G.2: seeds on which the range fix is better in stealth (anchored), per grid", "1 to 3 of 5", rng(st5, "{}", " to ") + " of 5",
      note="anchored: " + ", ".join(map(str, st5)) + "; unanchored: " + ", ".join(map(str, st5u)) + " of 5")
c.add("App. G.2: ... and in damage", "5 of 5", "5 of 5" if dm5 == [5, 5, 5] else ", ".join(map(str, dm5)) + " of 5")
ft_rng = [v["st_max"] for nm in EXACT for arm in ("ftR3", "ftR6") for v in groups(R[nm], "ft", rng=True)[arm + "-bud-t3000"]]
c.add("App. G.2: fine-tuned seeds with stealth regret below 10% of the front's range (exact grids)", "none", "none" if min(ft_rng) >= 0.10 else str(sum(x < 0.10 for x in ft_rng)),
      note=f"lowest {100 * min(ft_rng):.1f}% of the range over {len(ft_rng)} seeds")

# ---------------------------------------------------------------- Appendix G.2, "Real networks."
hv, hits = [], []
for nm in EXACT:
    for arm in ("bigNF-bud-t12000", "sparse-bud-t12000"):
        vs = groups(R[nm], "")[arm]; hv.append(m(vs, "hv_ratio")); hits += [v["hit_sup"] + v["hit_uns"] for v in vs]
c.add("App. G.2: front points recovered by a learned archive on the exact grids, at most ('a handful': up to 5)", "a handful",
      "a handful" if max(hits) <= 5 else str(max(hits)), note=f"at most {max(hits)} of 42-71 points per seed; dense- and sparse-trained bud")
c.add("App. G.2: their hypervolume ratio", "0.96–0.985", f"{min(hv):.2f}–{max(hv):.3f}", note="seed means, " + ", ".join(f"{x:.4f}" for x in hv))
sys.exit(c.done())
