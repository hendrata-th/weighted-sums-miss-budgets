"""Table 1, the graph rows: "Small hosts", "K200", "G(N, rho)", "Two-block SBMs", "Power grids 30, 39, 57",
"Karate club", "Grids 118, 300; Les Mis.", with the Wins column and footnotes a and f.
(The knapsack and TSP rows of Table 1 have their own script.)

Each row restates numbers of the table it cites: the exact (generous) sweep's worst regret r_st / r_dm, the best fix
and its worst regret, and how often the fix beats the sweep in both directions. Ranges run over the cells of the
cited table and, on real networks, over the hosts and the two learned variants of Table 12.

Reads
    results/graph_small_hosts/round01/ev_lin.json             Table 5: sel view, 5 seeds
    results/graph_kn_transfer/round03/kn3_N200_t*.json        Table 6: archive view on K_200, 20 (seed, checkpoint) pairs
    results/graph_kn_transfer/round04/kn4cap_N200_t*.json     Table 6: the clamped arms (for the choice of the best fix)
    results/graph_large_hosts/round07/e4ref_scores.json       Table 7: archive view against the strongest reference
    results/graph_real_networks/round07/grid_scores.json      Table 12: anchored archive view

"Best fix" is checked on the two rows with a single setting (small hosts, K_200): among the arms of the cited table,
in the view shown, it is an arm with the most wins that no other such arm beats in both regrets.

    python tables/table01_graph_rows.py [--results DIR] [--json FILE]
"""
import glob, json, os, re, sys, collections
import numpy as np
from _check import Check, options, load

RES = options()[0]
mean = lambda vs, m: 100 * float(np.mean([v[m] for v in vs]))
rng = lambda xs: f"{min(xs):.1f}–{max(xs):.1f}"


def beats(vs, o):
    return sum(v["st_max"] < o["st_max"] and v["dm_max"] < o["dm_max"] for v in vs)


def best_fix(arms):
    """arms: {name: (wins, rst, rdm)}. Names with the most wins that no other arm with as many wins beats in both regrets."""
    top = max(a[0] for a in arms.values()); cand = {k: a for k, a in arms.items() if a[0] == top}
    return sorted(k for k, a in cand.items() if not any(b[1] < a[1] and b[2] < a[2] for j, b in cand.items() if j != k))


c = Check("Table 1, graph rows")

# ---------------------------------------------------------------- Small hosts, N = 10-13 (Table 5, sel view)
rows = load("graph_small_hosts", "round01", "ev_lin.json")["rows"]
G = collections.defaultdict(list)
for k in rows[0]:
    if isinstance(rows[0][k], dict):
        G[re.sub(r"_s\d+(?=_|$)", "", k)].append({m: float(np.mean([r[k][m] for r in rows])) for m in ("st_max", "dm_max")})
o = G["oracle_ws"][0]
c.add("Small hosts: exact sweep", "15.5 / 8.1", (100 * o["st_max"], 100 * o["dm_max"]))
arms = {m: (beats(G[m + "_sel"], o), mean(G[m + "_sel"], "st_max"), mean(G[m + "_sel"], "dm_max")) for m in ("ws", "tch", "bud", "pen")}
c.add("Small hosts: best fix (sel view)", "pen, sel", ", ".join(best_fix(arms)) + ", sel")
c.add("Small hosts: fix", "5.2 / 4.0", arms["pen"][1:])
c.add("Small hosts: wins", "5/5", f"{arms['pen'][0]}/{len(G['pen_sel'])}")

# ---------------------------------------------------------------- K200 (Table 6, archive view)
def merged(rnd, pattern):
    d = {}; files = sorted(glob.glob(os.path.join(RES, "graph_kn_transfer", rnd, pattern)))
    if not files: sys.exit(f"no graph_kn_transfer/{rnd}/{pattern} under the results folder")
    for f in files:
        for r in json.load(open(f)): d.update({k: v for k, v in r.items() if k != "N"})
    return d


kn, cap = merged("round03", "kn3_N200_t*.json"), merged("round04", "kn4cap_N200_t*.json"); o = kn["oracle_ws"]
pairs = lambda d, arm, suf="": [v for k, v in d.items() if re.fullmatch(re.escape(arm) + r"-t\d+" + suf + r"_s\d+_arch", k)]
T6 = {"bud, no size input": pairs(kn, "bigNF-bud"), "pen, no size input": pairs(kn, "bigNF-pen"), "bud, size input": pairs(kn, "big-bud"),
      "pen, size input": pairs(kn, "big-pen"), "tch, size input": pairs(kn, "big-tch"), "ws, size input": pairs(kn, "big-ws"),
      "bud, size input clamped": pairs(cap, "big-bud", "-cap"), "pen, size input clamped": pairs(cap, "big-pen", "-cap")}
arms = {k: (beats(vs, o), mean(vs, "st_max"), mean(vs, "dm_max")) for k, vs in T6.items()}
c.add("K200: exact sweep", "16.7 / 19.3", (100 * o["st_max"], 100 * o["dm_max"]))
c.add("K200: best fix (archive view; mode of the arms the rule selects)", "bud, arch", ", ".join(sorted({k.split(",")[0] for k in best_fix(arms)})) + ", arch",
      note="selected among the arms of Table 6: " + "; ".join(best_fix(arms)))
c.add("K200: fix (bud, no size input)", "3.0 / 3.7", arms["bud, no size input"][1:])
c.add("K200: wins", "20/20", f"{arms['bud, no size input'][0]}/{len(T6['bud, no size input'])}")

# ---------------------------------------------------------------- large hosts (Table 7, archive view, strongest reference)
cells = collections.defaultdict(list)
for r in load("graph_large_hosts", "round07", "e4ref_scores.json"): cells[(r["kind"], r["label"] or r["p_in"], r["N"])].append(r["levels"]["+e3"])
stats = {}
for cell, T in cells.items():
    vs = [(v, t["oracle_ws"]) for t in T for k, v in t.items() if re.fullmatch(r"bigNF-bud-t\d+_s\d+_arch", k)]
    stats[cell] = dict(sw=(mean([t["oracle_ws"] for t in T], "st_max"), mean([t["oracle_ws"] for t in T], "dm_max")),
                       fix=(mean([v for v, _ in vs], "st_max"), mean([v for v, _ in vs], "dm_max")), wins=sum(beats([v], o_) for v, o_ in vs), n=len(vs))
for kind, lab, PAPER in (("er", "G(N, rho), N = 50-200", ("10.9–21.3 / 6.4–17.3", "3.6–6.2 / 5.0–9.5", "48/60")),
                         ("sbm", "Two-block SBMs", ("15.8–44.8 / 14.3–19.1", "4.3–10.9 / 9.4–13.3", "40/40"))):
    S = [s for cell, s in stats.items() if cell[0] == kind]
    c.add(f"{lab}: exact sweep", PAPER[0], rng([s["sw"][0] for s in S]) + " / " + rng([s["sw"][1] for s in S]), note=f"{len(S)} cells")
    c.add(f"{lab}: fix (bud, arch)", PAPER[1], rng([s["fix"][0] for s in S]) + " / " + rng([s["fix"][1] for s in S]))
    c.add(f"{lab}: wins", PAPER[2], f"{sum(s['wins'] for s in S)}/{sum(s['n'] for s in S)}")
c.add("footnote a: wins on G(100, 0.5)", "None", "None" if stats[("er", 0.5, 100)]["wins"] == 0 else str(stats[("er", 0.5, 100)]["wins"]))

# ---------------------------------------------------------------- real networks (Table 12, anchored archive view)
R = {r["name"]: r for r in load("graph_real_networks", "round07", "grid_scores.json")}


def variants(nm):
    """Anchored archive regret (rst, rdm), mean over seeds, of the two learned variants of Table 12."""
    out = []
    for pat in (r"sparse-bud-t12000_s\d+_arch", r"ftR6-bud-t3000_s\d+@ft_arch"):
        vs = [v for k, v in R[nm].items() if re.fullmatch(pat, k)]; out.append((mean(vs, "st_anc_max"), mean(vs, "dm_anc_max")))
    return out


for lab, hosts, PAPER in (("Power grids 30, 39, 57", ("case30", "case39", "case57"), ("0.3–1.4 / 1.0–2.4", "3.1–8.5 / 9.1–33.3", "no")),
                          ("Karate club", ("karate",), ("23.0 / 4.0", "14.3–14.7 / 14.1–18.0", "no")),
                          ("Grids 118, 300; Les Mis.", ("case118", "case300", "lesmis"), ("0.8–5.7 / 7.9–18.6", "10.7–34.8 / 17.7–83.4", "no"))):
    sw = [(100 * R[nm]["oracle_ws"]["st_max"], 100 * R[nm]["oracle_ws"]["dm_max"]) for nm in hosts]
    fx = [(nm, v) for nm in hosts for v in variants(nm)]
    if len(hosts) == 1: c.add(f"{lab}: exact sweep", PAPER[0], sw[0])
    else: c.add(f"{lab}: exact sweep", PAPER[0], rng([s[0] for s in sw]) + " / " + rng([s[1] for s in sw]))
    c.add(f"{lab}: fix (bud, arch, anchored)", PAPER[1], rng([v[0] for _, v in fx]) + " / " + rng([v[1] for _, v in fx]))
    win = [v[0] < 100 * R[nm]["oracle_ws"]["st_max"] and v[1] < 100 * R[nm]["oracle_ws"]["dm_max"] for nm, v in fx]
    c.add(f"{lab}: wins (does the mean beat the sweep in both directions)", PAPER[2], "yes" if all(win) else "no" if not any(win) else "mixed")
k = variants("karate"); ks = (100 * R["karate"]["oracle_ws"]["st_max"], 100 * R["karate"]["oracle_ws"]["dm_max"])
c.add("footnote f (karate): better in stealth only", "yes", "yes" if all(v[0] < ks[0] and v[1] > ks[1] for v in k) else "no")
c.add("footnote on the karate club: the sweep's stealth regret / damage regret", "23.0% / 4.0%", f"{ks[0]:.1f}% / {ks[1]:.1f}%")
sys.exit(c.done())
