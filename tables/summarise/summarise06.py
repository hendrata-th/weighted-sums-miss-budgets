"""Round-6 summary: PMOCO on KP50 with 5 seeds per arm, bi-objective TSP at n = 13, and real networks.

Every line is a group of seeds: mean [min, max]. Knapsack and TSP: anchored worst regret in % of the front's range
(r1 = budget on the second objective, optimise the first; r2 = the reverse). 'beat' = seeds whose anchored worst
regret is below the tie-counting lambda-sweep oracle's ('both' = r1 and r2 at once). Graphs: worst regret in the paper's
units (st: PC / C(N,2); dm: Susp / Smax) and in range units (PC divided by the front's PC range). Each section ends with
the predictions stated before the run and HELD / NOT HELD.

Reads (each item is reported as 'no results yet' when its files are missing):
    results/knapsack_pmoco_kp50/round06/ev_pm6_parity.json    item 1
    results/tsp13/round06/ev_tsp6_*.json                      item 2
    results/graph_real_networks/round06/grid_scores.json      item 3

Prints the summary text (stored as results/summaries/round06_summary6.txt) and writes summary6_all.json
(stored as results/summaries/round06_summary6_all.json).

    python tables/summarise/summarise06.py [--results DIR] [--out DIR] [--logs DIR] > summary6.txt

--results DIR   the results folder (default: results/ of this repository)
--out DIR       where summary6_all.json is written (default: the current directory)
--logs DIR      folder with the training logs of a run; the 'Diagnostics' block (minutes per training run, errors)
                is computed from them. The logs are not part of the repository, so without this option the block
                has only its header."""
import json, glob, os, re, sys, collections, numpy as np

ROUND = "round06"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
OUTDIR, LOGS = ".", None
OUT = {}


def find(pattern):
    """Result files of this round matching pattern, from every experiment folder, in file-name order."""
    return sorted(glob.glob(os.path.join(RES, "*", ROUND, pattern)), key=os.path.basename)


def pool(rows, k):
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(sup=sum(r[k]["hit_sup"] for r in rows) / max(n - nu, 1), uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1))
    for m in rows[0][k]:
        if m in ("n", "n_uns", "hit_sup", "hit_uns"): continue
        out[m] = float(np.sum([r[k][m] for r in rows])) if m.endswith("_fail") else float(np.mean([r[k][m] for r in rows]))
    return out


def pooled(files, by_instance=False):
    """PMOCO-instance files: same 40 instances, merge keys. Our-law files: one size per file, concatenate rows by key."""
    if not by_instance:
        res = {}
        for f in files:
            rows = json.load(open(f))["rows"]
            for k in rows[0]:
                if isinstance(rows[0][k], dict): res[k] = pool(rows, k)
        return res
    rows_by = collections.defaultdict(dict)                      # (n, i) -> merged row
    for f in files:
        for r in json.load(open(f))["rows"]: rows_by[(r["n"], r["i"])].update(r)
    rows = list(rows_by.values()); keys = set.intersection(*[{k for k in r if isinstance(r[k], dict)} for r in rows]) if rows else set()
    return {k: pool(rows, k) for k in keys}


def group(res):
    g = collections.defaultdict(list)
    for k, v in res.items(): g[re.sub(r"_s\d+(?=_|$)", "", k)].append(v)
    return g


def stepkey(name):
    m = re.search(r"-t(\d+)", name); return (re.sub(r"-t\d+", "", name), int(m.group(1)) if m else 0)


def ms(a, pct=True, d=1):
    if not a: return "-"
    a = [100 * x if pct else x for x in a]; return f"{np.mean(a):.{d}f}[{min(a):.{d}f},{max(a):.{d}f}]"


def verdict(ok): return "HELD" if ok else "NOT HELD"


def table(res, title, views):
    o = res["oracle_ws"]
    print(f"\n=== {title}")
    print(f"    oracle (lambda-sweep): anchored worst r1 {100*o['r1_anc_max']:.1f}, r2 {100*o['r2_anc_max']:.1f}, hv {o['hv_ratio']:.3f}")
    print("    group                       view    uns recall      | hv    | anc worst r1      | anc worst r2      | fails r1/r2 | beat r1/r2/both")
    G = group({k: v for k, v in res.items() if not k.startswith("oracle")})
    order = lambda x: (stepkey(x.rsplit("_", 1)[0]), views.index(x.rsplit("_", 1)[1]) if x.rsplit("_", 1)[1] in views else 9)
    for g in sorted(G, key=order):
        base, view = g.rsplit("_", 1)
        if view not in views: continue
        vs = G[g]; n = len(vs)
        b1 = sum(v["r1_anc_max"] < o["r1_anc_max"] for v in vs); b2 = sum(v["r2_anc_max"] < o["r2_anc_max"] for v in vs)
        bb = sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in vs)
        print(f"    {base:27s} {view:6s}  {ms([v['uns'] for v in vs]):15s} | {np.mean([v['hv_ratio'] for v in vs]):.3f} | "
              f"{ms([v['r1_anc_max'] for v in vs]):17s} | {ms([v['r2_anc_max'] for v in vs]):17s} | "
              f"{np.mean([v['r1_fail'] for v in vs]):5.0f}/{np.mean([v['r2_fail'] for v in vs]):<5.0f} | {b1}/{n} {b2}/{n} {bb}/{n}")
    return G


def m_(G, g, k): return float(np.mean([v[k] for v in G[g]])) if G.get(g) else None


def beats(G, g, o, view_ok=True):
    vs = G.get(g, [])
    return sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in vs), len(vs)


def pred(label, text, ok, detail=""):
    print(f"    prediction {label}: {text}: {detail} -> {verdict(ok) if ok is not None else 'NO DATA'}")
    OUT.setdefault("predictions", {})[label] = dict(text=text, detail=detail, held=ok)


def item1():
    f = find("ev_pm6_parity.json")
    if not f: print("\n=== Item 1: no results yet"); return
    res = pooled(f[:1]); G = table(res, "Item 1: PMOCO on its KP50 benchmark, from scratch at 160k steps, 5 seeds per arm (seeds 0-2 tch/tchI from round 4, 3-4 new; budR/penR from round 5)", ["greedy", "sel", "arch"])
    o = res["oracle_ws"]; OUT["item1"] = {g: [v for v in vs] for g, vs in G.items()}
    b, n = beats(G, "tchI-sc-t160000_sel", o); pred("P1a", "tchI-sc sel beats the sweep both ways on >= 4/5 seeds", n >= 5 and b >= 4 if n else None, f"{b}/{n}")
    b, n = beats(G, "tchI-sc-t160000_greedy", o); pred("P1b", "tchI-sc greedy (PMOCO's protocol) beats the sweep both ways on >= 4/5 seeds", n >= 5 and b >= 4 if n else None, f"{b}/{n}")
    b, n = beats(G, "tch-sc-t160000_greedy", o); pred("P1c", "tch-sc greedy beats the sweep both ways on <= 1/5 seeds", b <= 1 if n else None, f"{b}/{n}")
    a, c = m_(G, "tch-sc-t160000_sel", "r1_anc_max"), m_(G, "tchI-sc-t160000_sel", "r1_anc_max")
    pred("P1d", "tch-sc sel worst r1 is at least 3 points above tchI-sc sel (seed means)", (a - c >= 0.03) if a is not None and c is not None else None,
         f"{100*a:.1f} vs {100*c:.1f}" if a is not None and c is not None else "")
    b_, c_ = m_(G, "budR-sc-t160000_sel", "r1_anc_max"), m_(G, "tchI-sc-t160000_sel", "r1_anc_max")
    if b_ is not None and c_ is not None: print(f"    indicative: budR-sc sel worst r1 {100*b_:.1f} vs tchI-sc {100*c_:.1f} (round 5 with 3 tchI seeds: 15.9 vs 13.0)")


def item2():
    fs = find("ev_tsp6_*.json")
    if not fs: print("\n=== Item 2: no results yet"); return
    res = pooled(fs); G = table(res, "Item 2: PMOCO on bi-objective TSP, n = 13, 40 instances with exact fronts (orig = published TSP20 model, zero-shot; ft = fine-tuned from it; sc = from scratch)", ["greedy", "sel", "arch"])
    o = res["oracle_ws"]; OUT["item2"] = {g: vs for g, vs in G.items()}
    print(f"    practical sweep (extreme points only): anchored worst r1 {100*res['oracle_ext']['r1_anc_max']:.1f}, r2 {100*res['oracle_ext']['r2_anc_max']:.1f}")
    ok = []; det = []
    for g in ("orig_greedy", "orig_sel", "ws-ft-t30000_sel", "ws-sc-t100000_sel"):
        if g in G:
            u = m_(G, g, "uns"); b, n = beats(G, g, o); ok.append(u <= 0.15 and b <= max(1, n // 5)); det.append(f"{g} uns {100*u:.0f}% beat {b}/{n}")
    pred("T1", "the published model and the ws arms (PMOCO's actual TSP loss): sel/greedy unsupported recall <= 15% and beat the sweep both ways on <= 1/5 seeds", all(ok) if ok else None, "; ".join(det))
    ok = []; det = []
    for m in ("tchI", "bud", "pen"):
        g = f"{m}-ft-t30000_sel"
        if g in G: b, n = beats(G, g, o); ok.append(b >= 4); det.append(f"{m} {b}/{n}")
    pred("T2", "fine-tuned tchI, bud and pen (sel, 30k) each beat the sweep both ways on >= 4/5 seeds", all(ok) if ok else None, ", ".join(det))
    a, c = m_(G, "tch-ft-t30000_sel", "uns"), m_(G, "tchI-ft-t30000_sel", "uns")
    pred("T3", "tch (reference 0) sel unsupported recall is at least 10 points below tchI's (ft, 30k)", (c - a >= 0.10) if a is not None and c is not None else None,
         f"tch {100*a:.0f}% vs tchI {100*c:.0f}%" if a is not None and c is not None else "")
    ok = []; det = []
    for m, want in (("tchI", "hi"), ("bud", "hi"), ("ws", "lo")):
        g = f"{m}-sc-t100000_sel"
        if g in G: b, n = beats(G, g, o); ok.append(b >= 4 if want == "hi" else b <= 1); det.append(f"{m} {b}/{n}")
    pred("T4", "from scratch (100k): tchI and bud sel beat the sweep both ways on >= 4/5 seeds, ws on <= 1/5", all(ok) if ok else None, ", ".join(det))


def item3():
    f = find("grid_scores.json")
    if not f: print("\n=== Item 3: no results yet"); return
    rows = json.load(open(f[0])); OUT["item3"] = rows
    print("\n=== Item 3: real networks, f(k) = k. 'exact' = MIP front (proved); 'envelope' = best known front (regrets are lower bounds)")
    print("    host     N    edges ref       pts  uns   PCrange/C(N,2) | sweep st / dm (paper %) | sweep st (range %) | practical st/dm | solver_pen st/dm")
    for r in rows:
        o, e = r["oracle_ws"], r["oracle_ext"]; sp = r.get("solver_pen")
        print(f"    {r['name']:8s} {r['N']:4d} {r['edges']:5d} {'exact' if r['exact'] else 'envelope':9s} {r['n_ref']:4d} {100*r['uns_share']:4.0f}% {100*r['pc_range']/r['M']:6.1f}%        | "
              f"{100*o['st_max']:5.1f} / {100*o['dm_max']:5.1f}           | {100*r['oracle_ws_rng']['st_max']:5.1f}              | {100*e['st_max']:5.1f}/{100*e['dm_max']:5.1f}     | "
              + (f"{100*sp['st_max']:5.1f}/{100*sp['dm_max']:5.1f}" if sp else "-"))
    print("    learned attackers (worst regret over budgets, range units for st; mean over seeds; beat = both st and dm below the sweep's)")
    for r in rows:
        G = collections.defaultdict(list)
        for k, v in r.items():
            if isinstance(v, dict) and k.endswith("_rng") and not k.startswith(("oracle", "solver")):
                G[re.sub(r"_s\d+(?=_)", "", k[:-4])].append(v)
        o = r["oracle_ws_rng"]
        for g in sorted(G):
            if not (g.startswith(("bigNF-", "sparse-")) and ("-bud-" in g or "-pen-" in g or "-ws-" in g)): continue
            vs = G[g]; b = sum(v["st_max"] < o["st_max"] and v["dm_max"] < o["dm_max"] for v in vs)
            print(f"      {r['name']:8s} {g:28s} st {ms([v['st_max'] for v in vs]):16s} dm {ms([v['dm_max'] for v in vs]):16s} beat {b}/{len(vs)}")
    grids = [r for r in rows if r["name"].startswith("case")]; soc = [r for r in rows if not r["name"].startswith("case")]
    pred("G1", "on every power grid the generous sweep's worst stealth regret is <= 5% of pairs (paper units) and the unsupported share <= 30%",
         all(r["oracle_ws"]["st_max"] <= 0.05 and r["uns_share"] <= 0.30 for r in grids) if grids else None,
         ", ".join(f"{r['name']} {100*r['oracle_ws']['st_max']:.1f}% / {100*r['uns_share']:.0f}%" for r in grids))
    pred("G2", "on at least one social graph the sweep's worst stealth regret is >= 10% (paper units)",
         any(r["oracle_ws"]["st_max"] >= 0.10 for r in soc) if soc else None, ", ".join(f"{r['name']} {100*r['oracle_ws']['st_max']:.1f}%" for r in soc))
    det = []; ok = []
    for r in rows:
        o = r["oracle_ws_rng"]
        for arm in ("sparse", "bigNF"):
            vs = [v for k, v in r.items() if isinstance(v, dict) and k.startswith(f"{arm}-bud-t") and k.endswith("_arch_rng")]
            if vs:
                b = sum(v["st_max"] <= o["st_max"] + 0.01 and v["dm_max"] <= o["dm_max"] + 0.01 for v in vs)
                det.append(f"{r['name']} {arm} {b}/{len(vs)}")
                if arm == "sparse": ok.append(b >= 0.8 * len(vs))
    pred("G3", "the sparse-trained bud attacker (arch) is within 1 point of the sweep or better, in both directions (range units), on >= 4/5 seeds on every host",
         all(ok) if ok else None, "; ".join(det))


def diag():
    print("\n=== Diagnostics")
    if LOGS is None: return                                       # the training logs are not in the repository
    for pat, lab in (("train_t_*.log", "TSP training"), ("train_g6_sparse_*.log", "sparse graph arm"), ("train_psc_*.log", "PMOCO knapsack")):
        fs = sorted(glob.glob(os.path.join(LOGS, pat)))
        if not fs: continue
        secs = []
        for fn in fs:
            last = [l for l in open(fn) if l.startswith('{"step"') and '"secs"' in l]
            if last: secs.append(json.loads(last[-1])["secs"] / 60)
        print(f"    {lab}: {len(fs)} logs, minutes per run {ms(secs, pct=False)}")
    for fn in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        txt = open(fn, errors="ignore").read()
        if "Traceback" in txt: print(f"    ERROR in {fn}: {txt.strip().splitlines()[-1][:160]}")


if __name__ == "__main__":
    a = sys.argv[1:]
    for i, x in enumerate(a):
        if x == "--results": RES = os.path.abspath(a[i + 1])
        if x == "--out": OUTDIR = a[i + 1]
        if x == "--logs": LOGS = a[i + 1]
    os.makedirs(OUTDIR, exist_ok=True)
    item1(); item2(); item3(); diag()
    json.dump(OUT, open(os.path.join(OUTDIR, "summary6_all.json"), "w"), default=float)
