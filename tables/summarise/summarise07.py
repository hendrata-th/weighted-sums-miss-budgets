"""Round-7 summary: the large hosts re-scored against stronger reference fronts, real networks with the budget
range fix, per-host fine-tuning and sparse random look-alikes, and published solvers on exact fronts.

Every learned line is a group of seeds: mean [min, max]. Graphs: worst regret over budgets, st in the paper's units
(PC / C(N,2)) or in range units (PC / the front's PC range, real networks), dm = Susp / Smax. 'beat' = (host, seed)
pairs whose worst st AND worst dm are both strictly below the baseline's. Knapsack / TSP (item 3): anchored worst regret
in % of the front's range, per instance, averaged over the 40 instances (r1 = budget on the second objective, optimise
the first; r2 = the reverse). Each item ends with the predictions stated before the run and HELD / NOT HELD.

Reads (each block is skipped when its files are missing):
    results/graph_large_hosts/round07/e4ref_scores.json     item 1: the round-4 hosts at reference levels r4, +e1, +e2, +e3
    results/graph_real_networks/round07/grid_scores.json    item 2: real networks and look-alikes
    data/graph/anchors7.json                                item 2: the top of each host's budget range (chi)
    results/published_solvers/round07/pub_*.json            item 3: EMNH and NHDE-P on KP50 and TSP13
    results/knapsack_pmoco_kp50/round04/ev_pm4_sc_tch_t40000.json, results/tsp13/round06/ev_tsp6_orig.json
                                                            item 3: PMOCO's published checkpoints (rows orig_*), printed
                                                            alongside; the run used a copy of these rows
Prints the summary text (stored as results/summaries/round07_summary7.txt) and writes summary7_all.json
(stored as results/summaries/round07_summary7_all.json).

    python tables/summarise/summarise07.py [--results DIR] [--out DIR] [--logs DIR] > summary7.txt

--results DIR   the results folder (default: results/ of this repository)
--out DIR       where summary7_all.json is written (default: the current directory)
--logs DIR      a run's log folder: adds the per-host training times to the Diagnostics block, as in the stored
                summary (the logs are not part of this repository)"""
import json, glob, os, re, sys, collections, numpy as np

ROUND = "round07"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
DATA = os.path.abspath(os.path.join(HERE, "..", "..", "data"))
OUTDIR, LOGS = ".", None
OUT = {}
MARGIN = 1.6     # budget top = min(1, MARGIN * pc_top / C(N,2)), as in src/graph/grid_hosts.py


def find(pattern, rnd=ROUND):
    """Result files of one round matching pattern, from every experiment folder, in file-name order."""
    return sorted(glob.glob(os.path.join(RES, "*", rnd, pattern)), key=os.path.basename)


def chi_of(nm):
    """Top of the PC-budget range used to condition the attacker on host nm, as a fraction of C(N,2) (chi of
    src/graph/grid_hosts.py, which reads the same anchors)."""
    A = json.load(open(os.path.join(DATA, "graph", "anchors7.json")))
    N = A[nm]["N"]; return min(1.0, MARGIN * A[nm]["pc_top"] / (N * (N - 1) / 2))


def pmoco_published():
    """PMOCO's published checkpoints on the same instances and exact fronts: the KP50 model (scored in round 4) and
    the TSP20 model zero-shot at n = 13 (scored in round 6)."""
    ref = {}
    for prob, (pattern, rnd) in (("kp", ("ev_pm4_sc_tch_t40000.json", "round04")), ("tsp", ("ev_tsp6_orig.json", "round06"))):
        fs = find(pattern, rnd)
        if fs:
            s = json.load(open(fs[0]))["summary"]; ref[prob] = {k: s[k] for k in ("oracle_ws", "orig_greedy", "orig_sel", "orig_arch")}
    return ref


def ms(a, pct=True, d=1):
    if not a: return "-"
    a = [100 * x if pct else x for x in a]; return f"{np.mean(a):.{d}f}[{min(a):.{d}f},{max(a):.{d}f}]"


def verdict(ok): return "HELD" if ok else "NOT HELD"


def pred(label, text, ok, detail=""):
    print(f"    prediction {label}: {text}: {detail} -> {verdict(ok) if ok is not None else 'NO DATA'}")
    OUT.setdefault("predictions", {})[label] = dict(text=text, detail=detail, held=ok)


def beat(v, o): return v["st_max"] < o["st_max"] and v["dm_max"] < o["dm_max"]


# ================================================= item 1 =================================================
def item1():
    f = find("e4ref_scores.json")
    if not f: print("\n=== Item 1: no results yet"); return
    rows = json.load(open(f[0])); OUT["item1"] = rows
    print("\n=== Item 1: round 4's large hosts (E4) against stronger reference fronts (cumulative levels r4, +e1, +e2, +e3)")
    print("    generous sweep (oracle_ws) worst st / dm in % at each level; then, at the strongest level: practical sweep (ext),")
    print("    stealthsolve's own penalised sweep, reference size and unsupported share, block-search CPU minutes per effort")
    for r in rows:
        L = r["levels"]; top = list(L)[-1]; T = L[top]
        lev = "  ".join(f"{k:4s} {100 * v['oracle_ws']['st_max']:5.1f}/{100 * v['oracle_ws']['dm_max']:5.1f}" for k, v in L.items())
        cpu = " ".join(f"{e} {b['secs'] / 60:.0f}" for e, b in r["block"].items())
        print(f"    {r['id']:2d} {r['kind']:3s} {(r['label'] or 'p=' + str(r['p_in'])):7s} N={r['N']:<3d} | {lev} | ext {100 * T['oracle_ext']['st_max']:5.1f}/"
              f"{100 * T['oracle_ext']['dm_max']:5.1f} pen {100 * T['solver_pen']['st_max']:5.1f}/{100 * T['solver_pen']['dm_max']:5.1f} | ref {T['n_ref']} "
              f"uns {100 * T['uns_share']:.0f}% | cpu min {cpu}")
    print("    learned archives per cell, at r4 and at the strongest level (mean over hosts and seeds; b = pairs beating the ws sweep both ways)")
    cells = collections.defaultdict(list)
    for r in rows: cells[(r["kind"], r["label"] or f"p={r['p_in']}", r["N"])].append(r)
    for c in sorted(cells):
        rs = cells[c]; s = f"    {c[0]:3s} {c[1]:7s} N={c[2]:<3d}"
        for arm in ("bigNF-bud", "bigNF-pen", "big-bud", "big-pen", "big-tch", "big-ws"):
            for lev in ("r4", "top"):
                vs = []
                for r in rs:
                    L = r["levels"]["r4"] if lev == "r4" else r["levels"][list(r["levels"])[-1]]
                    vs += [(L[k], L["oracle_ws"]) for k in L if re.fullmatch(re.escape(arm) + r"-t\d+_s\d+_arch", k)]
                if not vs: continue
                b = sum(beat(v, o) for v, o in vs)
                s += f" | {arm}{'' if lev == 'r4' else '*'} {100 * np.mean([v['st_max'] for v, _ in vs]):.1f}/{100 * np.mean([v['dm_max'] for v, _ in vs]):.1f} b{b}/{len(vs)}"
        print(s)
    print("    (* = strongest reference)")
    er200 = [r for r in rows if r["kind"] == "er" and r["N"] == 200]
    full = [r for r in er200 if "+e3" in r["levels"]]
    det = [f"host {r['id']} {100 * r['levels']['r4']['oracle_ws']['st_max']:.1f} -> {100 * r['levels'][list(r['levels'])[-1]]['oracle_ws']['st_max']:.1f}" for r in er200]
    drop = [r["levels"]["r4"]["oracle_ws"]["st_max"] - r["levels"]["+e3"]["oracle_ws"]["st_max"] > 0.05 for r in full]
    pred("E1a", "on the ER N = 200 hosts the generous sweep's worst stealth regret drops by more than 5 points from the round-4 reference to the strongest, on >= 3 of 4 hosts",
         sum(drop) >= 3 if len(full) == 4 else None, "; ".join(det))
    ok = []; det = []
    for p in (0.5, 0.8):
        rs = [r for r in full if r["p_in"] == p]
        for arm in ("bigNF-bud", "bigNF-pen"):
            vs = [(r["levels"]["+e3"][k], r["levels"]["+e3"]["oracle_ws"]) for r in rs for k in r["levels"]["+e3"] if re.fullmatch(re.escape(arm) + r"-t\d+_s\d+_arch", k)]
            if vs: b = sum(beat(v, o) for v, o in vs); ok.append(b >= 0.8 * len(vs)); det.append(f"p={p} {arm} {b}/{len(vs)}")
    pred("E1b", "at the strongest reference the bigNF bud and pen archives each beat the generous sweep both ways on >= 8/10 (host, seed) pairs in each ER N = 200 cell",
         all(ok) if len(ok) == 4 else None, ", ".join(det))
    ok = []; det = []
    for r in full:
        for arm in ("bigNF-bud", "bigNF-pen"):
            ks = [k for k in r["levels"]["r4"] if re.fullmatch(re.escape(arm) + r"-t\d+_s\d+_arch", k)]
            if not ks: continue
            d = max(np.mean([r["levels"]["+e3"][k][m] - r["levels"]["r4"][k][m] for k in ks]) for m in ("st_max", "dm_max"))
            ok.append(d < 0.02); det.append(f"{r['id']} {arm} +{100 * d:.1f}")
    pred("E1c", "the bigNF bud/pen archives' worst regrets (mean over seeds) rise by less than 2 points from r4 to +e3 on every ER N = 200 host, in both directions",
         all(ok) if ok and len(full) == 4 else None, ", ".join(det))
    st = [abs(r["levels"]["+e3"]["oracle_ws"]["st_max"] - r["levels"]["+e2"]["oracle_ws"]["st_max"]) for r in full if "+e2" in r["levels"]]
    pred("E1d", "the reference has settled: from +e2 to +e3 the sweep's worst stealth regret moves by at most 2 points on >= 3 of 4 ER N = 200 hosts (else report E4 as a range)",
         sum(x <= 0.02 for x in st) >= 3 if len(st) == 4 else None, ", ".join(f"{100 * x:.1f}" for x in st))


# ================================================= item 2 =================================================
def groups(r, tag, view="arch", rng=True):
    """{group: [score dicts]} for one host; tag '' = round 6 (no suffix), else '@tag'."""
    G = collections.defaultdict(list); suf = ("@" + tag if tag else "") + "_" + view + ("_rng" if rng else "")
    for k, v in r.items():
        if not isinstance(v, dict) or not k.endswith(suf) or k.startswith(("oracle", "solver")): continue
        base = k[:-len(suf)]
        if not tag and "@" in base: continue
        G[re.sub(r"_s\d+$", "", base)].append(v)
    return G


def item2():
    f = find("grid_scores.json")
    if not f: print("\n=== Item 2: no results yet"); return
    rows = json.load(open(f[0])); OUT["item2"] = rows; R = {r["name"]: r for r in rows}
    chi = chi_of if os.path.exists(os.path.join(DATA, "graph", "anchors7.json")) else None
    print("\n=== Item 2: real networks and their sparse random look-alikes, f(k) = k. 'exact' = MIP front (proved); 'envelope' = best known")
    print("    host            N  edges ref       pts  uns  front PC range | budgets on the front: r6 / r7m | sweep st(rng)/dm | practical st(rng)/dm")
    for r in rows:
        cov = r["pc_range"] / r["M"]; cm = chi(r["name"]) if chi else float("nan")
        n6 = sum(i / 40 <= cov + 1e-12 for i in range(41)); n7 = sum(cm * i / 40 <= cov + 1e-12 for i in range(41)) if chi else -1
        o, e = r["oracle_ws_rng"], r["oracle_ext_rng"]
        print(f"    {r['name']:13s} {r['N']:4d} {r['edges']:5d} {'exact' if r['exact'] else 'envelope':9s} {r['n_ref']:4d} {100 * r['uns_share']:4.0f}% {100 * cov:6.1f}% of pairs"
              f"   | {n6:2d} / {n7:2d} of 41 (chi {cm:.3f}) | {100 * o['st_max']:5.1f}/{100 * o['dm_max']:5.1f}    | {100 * e['st_max']:5.1f}/{100 * e['dm_max']:5.1f}")
    print("    round-3/6 nets, archive, budgets on [0, 1] (r6) vs on the front's range (r7m); st in range units; b = beats ws / beats practical")
    for r in rows:
        o, e = r["oracle_ws_rng"], r["oracle_ext_rng"]
        for tag in ("", "r7m"):
            G = groups(r, tag)
            for g in ("bigNF-bud-t12000", "bigNF-pen-t12000", "sparse-bud-t12000", "sparse-pen-t12000"):
                vs = G.get(g)
                if not vs: continue
                print(f"      {r['name']:13s} {g:18s} {tag or 'r6':4s} st {ms([v['st_max'] for v in vs]):18s} dm {ms([v['dm_max'] for v in vs]):16s}"
                      f" b {sum(beat(v, o) for v in vs)}/{len(vs)} / {sum(beat(v, e) for v in vs)}/{len(vs)}")
    print("    per-host training (archive; ft = budgets on the front's range, ftu = on [0, 1]); st in range units; b = beats ws / beats practical")
    for r in rows:
        o, e = r["oracle_ws_rng"], r["oracle_ext_rng"]
        for tag in ("ft", "ftu"):
            G = groups(r, tag)
            for g in sorted(G, key=lambda x: (x.split("-")[0], int(re.search(r"-t(\d+)", x).group(1)))):
                vs = G[g]
                print(f"      {r['name']:8s} {g:18s} {tag:3s} st {ms([v['st_max'] for v in vs]):18s} dm {ms([v['dm_max'] for v in vs]):16s}"
                      f" b {sum(beat(v, o) for v in vs)}/{len(vs)} / {sum(beat(v, e) for v in vs)}/{len(vs)}")
    grids = [n for n in ("case30", "case39", "case57", "case118") if n in R]
    ok = []; det = []
    for n in grids:
        a, b = groups(R[n], ""), groups(R[n], "r7m"); hit = 0; m = 0
        for g in ("bigNF-bud-t12000", "sparse-bud-t12000"):
            if a.get(g) and b.get(g):
                x, y = np.mean([v["st_max"] for v in a[g]]), np.mean([v["st_max"] for v in b[g]]); m += 1; hit += y <= 2 / 3 * x
                det.append(f"{n} {g.split('-')[0]} {100 * x:.0f}->{100 * y:.0f}")
        if m: ok.append(hit == m)
    pred("E2a", "budgets on the front's range alone (no retraining) cut the worst stealth regret (range units, archive) of bigNF-bud and sparse-bud by at least a third on >= 3 of the 4 grids",
         sum(ok) >= 3 if len(ok) == 4 else None, ", ".join(det))
    STEP = os.environ.get("STEPS_H", "3000")
    def ft(n, arm, tag): return groups(R[n], tag).get(f"{arm}-bud-t{STEP}", []) if n in R else []
    ok = []; det = []
    for n in ("case30", "case39", "case57"):
        for arm in ("ftR3", "ftR6"):
            vs = ft(n, arm, "ft")
            if vs: b = sum(v["st_max"] < 0.10 for v in vs); ok.append(b >= 0.8 * len(vs)); det.append(f"{n} {arm} {b}/{len(vs)}")
    pred("E2b", "per-host fine-tuning with the range fix (ftR3, ftR6 at the last step, archive) brings the worst stealth regret below 10% of the front's PC range on >= 4/5 seeds on case30, case39, case57",
         all(ok) if len(ok) == 6 else None, ", ".join(det))
    ok = []; det = []
    for n in ("case30", "case39", "case57"):
        a, b = ft(n, "ftR3", "ft"), ft(n, "ftR3nm", "ftu")
        if a and b and len(a) == len(b):
            w = sum(x["st_max"] < y["st_max"] for x, y in zip(a, b)); ok.append(w >= 0.8 * len(a)); det.append(f"{n} {w}/{len(a)}")
    pred("E2c", "the range fix matters: ftR3 (fix) has a lower worst stealth regret than ftR3nm (no fix, each evaluated on its training range) on >= 4/5 seeds on each of case30, case39, case57",
         all(ok) if len(ok) == 3 else None, ", ".join(det))
    det = []; best = 0; n_ = 0
    if "karate" in R:
        o = R["karate"]["oracle_ws"]
        for arm in ("ftR3", "ftR6"):
            vs = groups(R["karate"], "ft", rng=False).get(f"{arm}-bud-t{STEP}", [])
            if vs: b = sum(beat(v, o) for v in vs); best = max(best, b); n_ = len(vs); det.append(f"{arm} {b}/{len(vs)} (st {ms([v['st_max'] for v in vs])}, dm {ms([v['dm_max'] for v in vs])}; sweep {100 * o['st_max']:.1f}/{100 * o['dm_max']:.1f})")
    pred("E2d", "on karate (sweep 23.0% stealth, certified) ftR3 or ftR6 beats the generous sweep both ways (paper units) on >= 3/5 seeds",
         best >= 3 if n_ else None, "; ".join(det))
    ok = []; det = []
    for n in ("case30", "case39", "case57", "case118"):
        vs = ft(n, "ftR3", "ft") + ft(n, "ftR6", "ft"); e = R[n]["oracle_ext_rng"] if n in R else None
        if vs: b = max(sum(beat(v, e) for v in ft(n, a_, "ft")) / max(len(ft(n, a_, "ft")), 1) for a_ in ("ftR3", "ftR6")); ok.append(b >= 0.8); det.append(f"{n} best arm {100 * b:.0f}%")
    pred("E2e", "per-host fine-tuning beats the PRACTICAL sweep (one answer per price) both ways (range units) on >= 4/5 seeds for at least one of ftR3/ftR6, on each of case30, case39, case57, case118",
         all(ok) if len(ok) == 4 else None, ", ".join(det))
    ok = []; det = []
    for n in ("case30", "case39", "case57", "case118", "case300"):
        lk = [R[x] for x in (f"er_{n}_0", f"er_{n}_1") if x in R]
        if n not in R or not lk: continue
        g = groups(R[n], "").get("sparse-bud-t12000", []); h = [v for x in lk for v in groups(x, "").get("sparse-bud-t12000", [])]
        if g and h:
            x, y = np.mean([v["st_max"] for v in g]), np.mean([v["st_max"] for v in h]); ok.append(y >= 0.5 * x); det.append(f"{n} {100 * x:.0f} vs look-alikes {100 * y:.0f}")
    pred("E2f", "sparsity, not grid topology: the round-6 sparse-bud archive's worst stealth regret (range units, budgets on [0, 1]) on the look-alikes is at least half of that on the matching grid, for >= 4 of 5 grid sizes",
         sum(ok) >= 4 if len(ok) == 5 else None, ", ".join(det))


# ================================================= item 3 =================================================
def item3():
    fs = find("pub_*.json")
    if not fs: print("\n=== Item 3: no results yet"); return
    ref = pmoco_published()
    print("\n=== Item 3: published neural MOCO solvers on the exact fronts (40 instances; anchored worst regret, % of range, averaged over instances)")
    print("    problem method             uns recall | hv    | worst r1 | worst r2 | budget-avg r1/r2 | beats the exact sweep r1/r2")
    S = collections.defaultdict(dict)
    for f in fs:
        d = json.load(open(f)); prob = d["args"]["problem"]
        for k, v in d["summary"].items(): S[prob][k] = v
    for prob in ("kp", "tsp"):
        if prob not in S: continue
        for k, v in ref.get(prob, {}).items():
            if k.startswith("orig_"): S[prob]["PMOCO-published_" + k[5:]] = v
        o = S[prob]["oracle_ws"]
        for k in ["oracle_ws"] + sorted(k for k in S[prob] if not k.startswith("oracle")):
            v = S[prob][k]
            print(f"    {prob:4s}    {k:22s} {100 * v['uns_recall']:5.1f}%   | {v['hv_ratio']:.3f} | {100 * v['r1_anc_max']:6.1f}   | {100 * v['r2_anc_max']:6.1f}   | "
                  f"{100 * v['r1_anc_mean']:5.1f} / {100 * v['r2_anc_mean']:5.1f}    | {'yes' if v['r1_anc_max'] < o['r1_anc_max'] else 'no'} / {'yes' if v['r2_anc_max'] < o['r2_anc_max'] else 'no'}")
    OUT["item3"] = S
    ok = []; det = []
    for prob in ("kp", "tsp"):
        v = S.get(prob, {}).get("NHDE-P_sel"); o = S.get(prob, {}).get("oracle_ws")
        if v: ok.append(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"]); det.append(f"{prob} {100 * v['r1_anc_max']:.1f}/{100 * v['r2_anc_max']:.1f} vs {100 * o['r1_anc_max']:.1f}/{100 * o['r2_anc_max']:.1f}")
    pred("P3a", "NHDE-P (its archive) beats the exact sweep's worst regret in both directions on both KP50 and TSP13", all(ok) if len(ok) == 2 else None, ", ".join(det))
    ok = []; det = []
    for prob in ("kp", "tsp"):
        v = S.get(prob, {}).get("EMNH_sel"); o = S.get(prob, {}).get("oracle_ws")
        if v: ok.append(v["r1_anc_max"] >= o["r1_anc_max"] - 0.01 and v["r2_anc_max"] >= o["r2_anc_max"] - 0.01); det.append(f"{prob} {100 * v['r1_anc_max']:.1f}/{100 * v['r2_anc_max']:.1f} vs {100 * o['r1_anc_max']:.1f}/{100 * o['r2_anc_max']:.1f}")
    pred("P3b", "EMNH's returned set (weighted-sum selection) is no better than the exact sweep (worst r1 and r2 within 1 point or worse) on both problems", all(ok) if len(ok) == 2 else None, ", ".join(det))
    ok = []; det = []
    for prob in ("kp", "tsp"):
        v = S.get(prob, {}).get("NHDE-P_sel"); w = S.get(prob, {}).get("EMNH_sel")
        if v and w: ok.append(v["uns_recall"] >= 0.10 and w["uns_recall"] <= 0.05); det.append(f"{prob} NHDE-P {100 * v['uns_recall']:.0f}%, EMNH {100 * w['uns_recall']:.0f}%")
    pred("P3c", "unsupported recall: NHDE-P >= 10% and EMNH's returned set <= 5% on both problems", all(ok) if len(ok) == 2 else None, ", ".join(det))


def diag():
    if not LOGS: return
    print("\n=== Diagnostics")
    fs = sorted(glob.glob(os.path.join(LOGS, "train_h7_*.log"))); secs = []
    for fn in fs:
        last = [l for l in open(fn) if l.startswith('{"step"') and '"secs"' in l]
        if last: secs.append(json.loads(last[-1])["secs"] / 60)
    if fs: print(f"    per-host training: {len(fs)} logs, minutes per run {ms(secs, pct=False)}")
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
    json.dump(OUT, open(os.path.join(OUTDIR, "summary7_all.json"), "w"), default=float)
