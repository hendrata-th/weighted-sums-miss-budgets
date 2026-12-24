"""Round-4 summary: PMOCO from scratch and long fine-tunes, our knapsack model on PMOCO's instances, large hosts
against the first reference front, K_N transfer with the size input clamped, entropy bonuses on knapsack.

Every line is a group of seeds: mean [min, max]. 'beat' = seeds whose worst regret is below the lambda-sweep oracle's.
Two oracles everywhere (item 5):
  ws  = tie-counting sweep (every supported point; the oracle of rounds 1-3, the harder one to beat)
  ext = one answer per price (extreme points of the hull only; what a practical sweep returns)
Each section ends with the prediction stated before the run and whether it held. Round-3 files are read for the
side-by-side lines (K_N transfer without the clamp, round-3 PMOCO fine-tunes).

Reads (each block is skipped when its files are missing):
    results/knapsack_pmoco_kp50/round04/ev_pm4_*.json       item 1: PMOCO on its 40 KP50 instances
    results/knapsack_pmoco_kp50/round03/ev_pmoco_*_t15000.json   the round-3 15k fine-tunes, for comparison
    results/knapsack_pmoco_kp50/round04/ev_kpm_t*.json      item 2: our knapsack model on PMOCO's instances
    results/graph_large_hosts/round04/big_scores.json       items 3-4: large random and SBM hosts
    results/graph_kn_transfer/round04/kn4cap_N*_t*.json     item 6: K_N with the size input clamped
    results/graph_kn_transfer/round03/kn3_N*_t*.json        the same policies without the clamp
    results/knapsack_own_model/round04/ev_kp4_*.json        item 8: entropy bonuses on our knapsack model
    results/knapsack_own_model/round04/diag4.json           training diagnostics (entropy, distinct samples)

Prints the summary text (stored as results/summaries/round04_summary4.txt) and writes summary4_all.json
(stored as results/summaries/round04_summary4_all.json).

    python tables/summarise/summarise04.py [--results DIR] [--out DIR] [--ckpt DIR] > summary4.txt

--results DIR   the results folder (default: results/ of this repository)
--out DIR       where summary4_all.json is written (default: the current directory)
--ckpt DIR      recompute the training diagnostics from the checkpoints *_t*.pt in DIR (needs torch) and write
                diag4.json to --out; without it the stored diag4.json is read."""
import json, glob, os, re, sys, collections, numpy as np

ROUND = "round04"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
OUTDIR, CKPT = ".", None
a = sys.argv[1:]
for i, x in enumerate(a):
    if x == "--results": RES = os.path.abspath(a[i + 1])
    if x == "--out": OUTDIR = a[i + 1]
    if x == "--ckpt": CKPT = a[i + 1]
os.makedirs(OUTDIR, exist_ok=True)
OUT = {}


def find(pattern, rnd=ROUND):
    """Result files of one round matching pattern, from every experiment folder, in file-name order."""
    return sorted(glob.glob(os.path.join(RES, "*", rnd, pattern)), key=os.path.basename)


def pool(rows, k):
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(sup=sum(r[k]["hit_sup"] for r in rows) / max(n - nu, 1), uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1))
    for m in rows[0][k]:
        if m in ("n", "n_uns", "hit_sup", "hit_uns"): continue
        out[m] = float(np.sum([r[k][m] for r in rows])) if m.endswith("_fail") else float(np.mean([r[k][m] for r in rows]))
    return out


def pooled(files):
    """Pool every method over the instances of each file (files with the same instances are merged by key)."""
    res = {}
    for f in files:
        rows = json.load(open(f))["rows"]
        for k in rows[0]:
            if isinstance(rows[0][k], dict): res[k] = pool(rows, k)
    return res


def group(res):
    g = collections.defaultdict(list)
    for k, v in res.items(): g[re.sub(r"_s\d+(?=_|$)", "", k)].append(v)
    return g


def stepkey(name):
    m = re.search(r"-t(\d+)", name); return (re.sub(r"-t\d+", "", name), int(m.group(1)) if m else 0)


def ms(a, pct=True, d=1):
    if not a: return "-"
    a = [100 * x if pct else x for x in a]; return f"{np.mean(a):.{d}f}[{min(a):.{d}f},{max(a):.{d}f}]"


def beats(vs, o, keys):
    return sum(all(v[k] < o[k] for k in keys) for v in vs)


def verdict(ok):
    return "HELD" if ok else "NOT HELD"


# ---------------- diagnostics from the new checkpoints ----------------
diag = {}
if CKPT:
    import torch
    for p in sorted(glob.glob(os.path.join(CKPT, "*_t*.pt"))):
        try: ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e: print("cannot read", p, e); continue
        t = ck["args"].get("tstep"); log = [r for r in ck.get("log", []) if r["step"] <= (t or 1e18)][-5:]
        diag[os.path.basename(p)[:-3]] = {x: float(np.mean([r[x] for r in log])) for x in ("ent", "distinct", "c") if log and x in log[0]}
    json.dump(diag, open(os.path.join(OUTDIR, "diag4.json"), "w"), indent=1)
elif find("diag4.json"):
    diag = json.load(open(find("diag4.json")[0]))


def dmean(pattern, x):
    v = [d[x] for k, d in diag.items() if re.fullmatch(pattern, k) and x in d]; return float(np.mean(v)) if v else float("nan")


def kp_table(res, title, views, ref_groups=()):
    """Knapsack-type table (PMOCO KP50 or our generator). Beats against both oracles, in r1, r2 and both directions."""
    ows, oex = res["oracle_ws"], res.get("oracle_ext")
    print(f"\n=== {title}")
    print(f"    oracle ws : anchored worst r1 {100*ows['r1_anc_max']:.1f}, r2 {100*ows['r2_anc_max']:.1f}, hv {ows['hv_ratio']:.3f}")
    if oex: print(f"    oracle ext: anchored worst r1 {100*oex['r1_anc_max']:.1f}, r2 {100*oex['r2_anc_max']:.1f}, hv {oex['hv_ratio']:.3f}, "
                  f"sup recall {100*oex['sup']:.0f}%")
    print("    group                     view    uns recall    | hv    | anc worst r1      | anc worst r2      | fails r1/r2 | beat ws r1/r2/both | beat ext both")
    G = group({k: v for k, v in res.items() if not k.startswith("oracle")})
    order = lambda x: (stepkey(x.rsplit("_", 1)[0]), views.index(x.rsplit("_", 1)[1]) if x.rsplit("_", 1)[1] in views else 9)
    for g in sorted(G, key=order):
        base, view = g.rsplit("_", 1)
        if view not in views: continue
        vs = G[g]; n = len(vs)
        b1 = beats(vs, ows, ["r1_anc_max"]); b2 = beats(vs, ows, ["r2_anc_max"]); bb = beats(vs, ows, ["r1_anc_max", "r2_anc_max"])
        be = beats(vs, oex, ["r1_anc_max", "r2_anc_max"]) if oex else 0
        print(f"    {base:25s} {view:6s}  {ms([v['uns'] for v in vs]):13s} | {np.mean([v['hv_ratio'] for v in vs]):.3f} | "
              f"{ms([v['r1_anc_max'] for v in vs]):17s} | {ms([v['r2_anc_max'] for v in vs]):17s} | "
              f"{np.mean([v['r1_fail'] for v in vs]):5.0f}/{np.mean([v['r2_fail'] for v in vs]):<5.0f} | "
              f"{b1}/{n} {b2}/{n} {bb}/{n}        | {be}/{n}")
    return G


# ================= item 1: PMOCO trained from scratch / long fine-tune with the budget loss =================
pm_files = find("ev_pm4_*.json")
r3_pm = find("ev_pmoco_*_t15000.json", "round03")
if pm_files or r3_pm:
    res = pooled(r3_pm + pm_files)          # round-3 files first, so round-4 re-scores of the same model win
    OUT["pmoco"] = res
    G = kp_table(res, "Item 1: PMOCO on its own KP50 benchmark (40 instances, exact fronts). sc = from scratch, ftL = long "
                 "fine-tune, ft = round-3 15k fine-tune, orig = published model", ["greedy", "sel", "arch"])
    for nm in ("sc", "ftL"):
        steps = sorted({stepkey(g.rsplit("_", 1)[0])[1] for g in G if f"-{nm}-" in g})
        if not steps: continue
        T = steps[-1]; ctl = G.get(f"tch-{nm}-t{T}_sel", [])
        fctl = np.mean([v["r1_fail"] + v["r2_fail"] for v in ctl]) if ctl else float("nan")
        for m in ("bud", "pen"):
            vs = G.get(f"{m}-{nm}-t{T}_sel", [])
            if not vs: continue
            bb = beats(vs, res["oracle_ws"], ["r1_anc_max", "r2_anc_max"]); fl = np.mean([v["r1_fail"] + v["r2_fail"] for v in vs])
            line = f"    prediction 1 ({m}-{nm}, t{T}, sel): beats the ws sweep in both directions on every seed: {bb}/{len(vs)}"
            if nm == "sc": line += f"; failures {fl:.0f} vs tch-sc control {fctl:.0f}" + (" (no control)" if not ctl else "")
            print(line + f" -> {verdict(bb == len(vs) and (nm != 'sc' or not ctl or fl <= fctl))}")
        if nm == "ftL":
            for m in ("bud", "pen"):
                tr = [(t, np.mean([v["r1_fail"] + v["r2_fail"] for v in G.get(f"{m}-ftL-t{t}_sel", [])]) if G.get(f"{m}-ftL-t{t}_sel") else None)
                      for t in steps]
                r3 = G.get(f"{m}-ft-t15000_sel")
                s = ", ".join(f"t{t}: {f:.0f}" for t, f in tr if f is not None)
                if not s: continue
                if r3: s = f"round-3 ft t15000: {np.mean([v['r1_fail'] + v['r2_fail'] for v in r3]):.0f}, " + s
                print(f"    long fine-tune, {m}: budget failures (r1+r2, summed over 40 instances x 101 budgets, seed mean) by step: {s}")
    tr = [(k, d.get("distinct")) for k, d in diag.items() if re.match(r"p(sc|ftL)_", k)]
    if tr:
        gd = collections.defaultdict(list)
        for k, d in tr:
            m = re.fullmatch(r"(psc|pftL)_(\w+?)_s\d+_t(\d+)", k)
            if m and d is not None: gd[f"{m.group(2)}-{m.group(1)[1:]}-t{m.group(3)}"].append(d)
        print("    training distinct-outcome fraction (last 500 steps): " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in sorted(gd.items(), key=lambda t: stepkey(t[0]))))

# ================= item 2: head-to-head on PMOCO's instances =================
kpm = find("ev_kpm_t*.json")
if kpm:
    res = pooled(kpm); OUT["h2h"] = res
    G = kp_table(res, "Item 2: OUR knapsack model, trained on PMOCO's instance law, on PMOCO's 40 KP50 instances (same protocol "
                 "and oracle as item 1)", ["greedy", "sel", "arch"])
    pmres = OUT.get("pmoco", {}); PG = group({k: v for k, v in pmres.items() if not k.startswith("oracle")})
    sc = sorted({g.rsplit("_", 1)[0] for g in PG if g.startswith("tchI-sc-")}, key=stepkey)
    rivals = [r for r in ["tchI-ft-t15000"] + sc[-1:] + ["orig"] if PG.get(r + "_sel")]
    if not rivals: rivals = sorted({g.rsplit("_", 1)[0] for g in PG if g.startswith("tchI-")}, key=stepkey)[-1:]
    T = max(stepkey(g.rsplit("_", 1)[0])[1] for g in G)
    for riv in rivals:
        rv = PG[riv + "_sel"]; r1, r2 = np.mean([v["r1_anc_max"] for v in rv]), np.mean([v["r2_anc_max"] for v in rv])
        hv = np.mean([v["hv_ratio"] for v in rv]); un = np.mean([v["uns"] for v in rv])
        print(f"    vs PMOCO {riv} (sel, seed mean: r1 {100*r1:.1f}, r2 {100*r2:.1f}, uns {100*un:.0f}%, hv {hv:.3f}):")
        for m in ("bud", "pen", "tchI", "ws"):
            vs = G.get(f"pm-{m}-t{T}_sel")
            if not vs: continue
            b = sum(v["r1_anc_max"] < r1 and v["r2_anc_max"] < r2 for v in vs)
            line = f"      pm-{m}-t{T} sel beats it in both directions on {b}/{len(vs)} seeds"
            if m in ("bud", "pen") and riv == rivals[0]: line += f"   prediction 2 (>= 4/5): {verdict(b >= 0.8 * len(vs))}"
            print(line)

# ================= items 3-4: large dense hosts =================
bs = find("big_scores.json")
if bs:
    rows = json.load(open(bs[0])); OUT["big"] = rows
    print("\n=== Items 3-4: large hosts, f = k. Reference = best known front (solver + all policy samples): every regret is a LOWER bound.")
    print("    worst regret in % (st of C(N,2) / dm of max Susp); 'b' = (host, seed) pairs beating that sweep in BOTH directions")
    cells = collections.defaultdict(list)
    for r in rows: cells[(r["kind"], r["label"] or f"p={r['p_in']}", r["N"])].append(r)
    for (kind, lab, N), rs in sorted(cells.items(), key=lambda t: (t[0][0], t[0][1], t[0][2])):
        f = lambda k, m: 100 * np.mean([r[k][m] for r in rs if k in r]) if any(k in r for r in rs) else float("nan")
        print(f"\n    {kind} {lab} N={N} ({len(rs)} hosts, ref size {np.mean([r['n_ref'] for r in rs]):.0f}, unsupported {100*np.mean([r['uns_share'] for r in rs]):.0f}%)")
        print(f"      sweep ws {f('oracle_ws','st_max'):.1f}/{f('oracle_ws','dm_max'):.1f} | sweep ext {f('oracle_ext','st_max'):.1f}/{f('oracle_ext','dm_max'):.1f}"
              f" | stealthsolve's own penalised sweep {f('solver_pen','st_max'):.1f}/{f('solver_pen','dm_max'):.1f} | solver all {f('solver_all','st_max'):.1f}/{f('solver_all','dm_max'):.1f}")
        nets = sorted({re.sub(r"_s\d+_(sel|arch)$", "", k) for r in rs for k in r if re.search(r"_s\d+_(sel|arch)$", k)}, key=stepkey)
        for nm in nets:
            s = f"      {nm:18s}"
            for view in ("sel", "arch"):
                vs = [(r, r[k]) for r in rs for k in r if re.fullmatch(re.escape(nm) + r"_s\d+_" + view, k)]
                if not vs: continue
                bw = sum(v["st_max"] < r["oracle_ws"]["st_max"] and v["dm_max"] < r["oracle_ws"]["dm_max"] for r, v in vs)
                be = sum(v["st_max"] < r["oracle_ext"]["st_max"] and v["dm_max"] < r["oracle_ext"]["dm_max"] for r, v in vs)
                s += (f" | {view} {100*np.mean([v['st_max'] for _, v in vs]):.1f}/{100*np.mean([v['dm_max'] for _, v in vs]):.1f}"
                      f" uns {100*np.mean([v['hit_uns'] / max(v['n_uns'], 1) for _, v in vs]):.0f}% b_ws {bw}/{len(vs)} b_ext {be}/{len(vs)}")
            print(s)
    er200 = [r for r in rows if r["kind"] == "er" and r["N"] == max(x["N"] for x in rows)]
    if er200:
        w = min(r["oracle_ws"]["st_max"] for r in er200)
        print(f"\n    prediction 3a: ER at the largest N, ws-sweep worst stealth regret >= 1/6 - 0.03 = 13.7% on every host: min {100*w:.1f} -> {verdict(w >= 1/6 - 0.03)}")
        for r in er200:
            vs = [v for k, v in r.items() if re.fullmatch(r"bigNF-bud-t\d+_s\d+_arch", k)]
            if vs:
                b = sum(v["st_max"] < r["oracle_ws"]["st_max"] and v["dm_max"] < r["oracle_ws"]["dm_max"] for v in vs)
                print(f"    prediction 3b: host {r['id']} (p={r['p_in']}): bigNF-bud archive beats the ws sweep both ways on {b}/{len(vs)} seeds (>= 4/5) -> {verdict(b >= 0.8 * len(vs))}")
    wk = [r for r in rows if r["label"] == "weak"]; sg = [r for r in rows if r["label"] == "strong"]
    er = [r for r in rows if r["kind"] == "er" and r["N"] >= 100]
    st = lambda rs: [100 * r["oracle_ws"]["st_max"] for r in rs]
    if wk:
        print(f"    prediction 4a (weak SBM): ws-sweep worst stealth regret >= 30% on every host (limit ~36): "
              + ", ".join(f"N={r['N']} {x:.1f}" for r, x in zip(wk, st(wk))) + f" -> {verdict(min(st(wk)) >= 30)}")
    if sg:
        others = st(wk) + st(er)
        print(f"    prediction 4b (strong SBM): lowest ws-sweep worst stealth regret of all large hosts (limit ~8): "
              + ", ".join(f"N={r['N']} {x:.1f}" for r, x in zip(sg, st(sg))) + (f" vs others min {min(others):.1f}" if others else "")
              + f" -> {verdict(not others or max(st(sg)) < min(others))}")

# ================= item 6: size input capped =================
cap = collections.defaultdict(dict)
for f in find("kn4cap_N*_t*.json"):
    for r in json.load(open(f)): cap[r["N"]].update({k: v for k, v in r.items() if k != "N"})
unc = collections.defaultdict(dict)
for f in find("kn3_N*_t*.json", "round03"):
    for r in json.load(open(f)): unc[r["N"]].update({k: v for k, v in r.items() if k != "N"})
if cap:
    OUT["cap"] = cap
    print("\n=== Item 6: K_N transfer with the size input N/32 clamped at its training maximum (archive worst regret %, st/dm).")
    print("    'b' = (seed, checkpoint) pairs beating the ws sweep in BOTH directions, pooled over the 4 checkpoints; uncapped = round 3")
    for N in sorted(cap):
        o = cap[N]["oracle_ws"]; oe = cap[N].get("oracle_ext")
        print(f"    N={N}: sweep ws {100*o['st_max']:.1f}/{100*o['dm_max']:.1f}" + (f", sweep ext {100*oe['st_max']:.1f}/{100*oe['dm_max']:.1f}" if oe else ""))
        arms = sorted({re.sub(r"-t\d+-cap_s\d+_arch$", "", k) for k in cap[N] if k.endswith("-cap_s0_arch") or re.search(r"-cap_s\d+_arch$", k)})
        for arm in arms:
            vc = [v for k, v in cap[N].items() if re.fullmatch(re.escape(arm) + r"-t\d+-cap_s\d+_arch", k)]
            vu = [v for k, v in unc.get(N, {}).items() if re.fullmatch(re.escape(arm) + r"-t\d+_s\d+_arch", k)]
            bc = beats(vc, o, ["st_max", "dm_max"]); s = (f"      {arm:10s} capped {100*np.mean([v['st_max'] for v in vc]):.1f}/{100*np.mean([v['dm_max'] for v in vc]):.1f}"
                                                        f" worst seed {100*max(v['st_max'] for v in vc):.1f}/{100*max(v['dm_max'] for v in vc):.1f} b {bc}/{len(vc)}")
            if vu:
                bu = beats(vu, unc[N]["oracle_ws"], ["st_max", "dm_max"])
                s += (f"  ||  uncapped {100*np.mean([v['st_max'] for v in vu]):.1f}/{100*np.mean([v['dm_max'] for v in vu]):.1f}"
                      f" worst seed {100*max(v['st_max'] for v in vu):.1f}/{100*max(v['dm_max'] for v in vu):.1f} b {bu}/{len(vu)}")
            if oe: s += f"  || capped b_ext {beats(vc, oe, ['st_max', 'dm_max'])}/{len(vc)}"
            print(s)
    Nmax = max(cap)
    for arm in ("big-bud", "big-pen"):
        vc = [v for k, v in cap[Nmax].items() if re.fullmatch(re.escape(arm) + r"-t\d+-cap_s\d+_arch", k)]
        if vc:
            b = beats(vc, cap[Nmax]["oracle_ws"], ["st_max", "dm_max"])
            print(f"    prediction 6 ({arm}, N={Nmax}): capped reaches >= 90% of pairs (18/20) -> {b}/{len(vc)} {verdict(b >= 0.9 * len(vc))}")

# ================= item 8: knapsack entropy retry =================
kp = find("ev_kp4_*.json")
if kp:
    rows = sum([json.load(open(f))["rows"] for f in kp], []); res = {k: pool(rows, k) for k in rows[0] if isinstance(rows[0][k], dict)}
    OUT["kp_ent"] = res
    G = kp_table(res, f"Item 8: knapsack entropy retry ({len(rows)} instances, n = 25-50). E = 0.01 (round 3), E0.1, E0.3; no E = no bonus",
                 ["sel", "arch"])
    print("    entropy / distinct samples at each checkpoint (seed means, from the training logs):")
    for g in sorted({x.rsplit("_", 1)[0] for x in G if x.startswith(("bud", "pen"))}, key=stepkey):
        mm = re.fullmatch(r"(bud|pen)(E[\d.]*)?-t(\d+)", g)
        if not mm: continue
        e = mm.group(2) or ""; pat = (rf"k4_{mm.group(1)}{e}_s\d+_t{mm.group(3)}" if e not in ("", "E") else None)
        if pat: print(f"      {g:18s} ent {dmean(pat, 'ent'):.3f} distinct {dmean(pat, 'distinct'):.3f}")
    for m in ("bud", "pen"):
        for e in ("E0.1", "E0.3"):
            steps = sorted({stepkey(g.rsplit("_", 1)[0])[1] for g in G if g.startswith(f"{m}{e}-")})
            if len(steps) < 2: continue
            a, b = steps[0], steps[-1]
            ra = np.mean([v["uns"] for v in G[f"{m}{e}-t{a}_arch"]]); rb = np.mean([v["uns"] for v in G[f"{m}{e}-t{b}_arch"]])
            wa = max(np.mean([v["r1_anc_max"] for v in G[f"{m}{e}-t{a}_sel"]]), np.mean([v["r2_anc_max"] for v in G[f"{m}{e}-t{a}_sel"]]))
            wb = max(np.mean([v["r1_anc_max"] for v in G[f"{m}{e}-t{b}_sel"]]), np.mean([v["r2_anc_max"] for v in G[f"{m}{e}-t{b}_sel"]]))
            ok = (ra - rb) <= 0.03 and (wb - wa) <= 0.01
            print(f"    prediction 8 ({m}{e}): archive uns recall t{a} {100*ra:.1f} -> t{b} {100*rb:.1f} (drop <= 3 pts), "
                  f"worst per-condition regret {100*wa:.1f} -> {100*wb:.1f} (rise <= 1 pt) -> {verdict(ok)}")

# ================= item 5: the two sweeps side by side =================
print("\n=== Item 5: tie-counting (ws) vs one-answer-per-price (ext) lambda-sweep, worst regret % (both directions)")
if "pmoco" in OUT and "oracle_ext" in OUT["pmoco"]:
    a, b = OUT["pmoco"]["oracle_ws"], OUT["pmoco"]["oracle_ext"]
    print(f"    PMOCO KP50     ws {100*a['r1_anc_max']:.1f}/{100*a['r2_anc_max']:.1f}   ext {100*b['r1_anc_max']:.1f}/{100*b['r2_anc_max']:.1f}")
if "kp_ent" in OUT and "oracle_ext" in OUT["kp_ent"]:
    a, b = OUT["kp_ent"]["oracle_ws"], OUT["kp_ent"]["oracle_ext"]
    print(f"    our KP n25-50  ws {100*a['r1_anc_max']:.1f}/{100*a['r2_anc_max']:.1f}   ext {100*b['r1_anc_max']:.1f}/{100*b['r2_anc_max']:.1f}")
for N in sorted(cap):
    if "oracle_ext" in cap[N]:
        a, b = cap[N]["oracle_ws"], cap[N]["oracle_ext"]
        print(f"    K_N N={N:<5d}   ws {100*a['st_max']:.1f}/{100*a['dm_max']:.1f}   ext {100*b['st_max']:.1f}/{100*b['dm_max']:.1f}   (limits: ws 16.7/19.4, ext ~50/~25)")
if "big" in OUT:
    for r in OUT["big"]:
        print(f"    {r['kind']:3s} {(r['label'] or 'p=' + str(r['p_in'])):7s} N={r['N']:<4d} ws {100*r['oracle_ws']['st_max']:.1f}/{100*r['oracle_ws']['dm_max']:.1f}"
              f"   ext {100*r['oracle_ext']['st_max']:.1f}/{100*r['oracle_ext']['dm_max']:.1f}")
pairs = []
for key, (m1, m2) in (("pmoco", ("r1_anc_max", "r2_anc_max")), ("kp_ent", ("r1_anc_max", "r2_anc_max"))):
    if key in OUT and "oracle_ext" in OUT[key]: pairs += [(OUT[key]["oracle_ws"][m], OUT[key]["oracle_ext"][m]) for m in (m1, m2)]
for N in cap:
    if "oracle_ext" in cap[N]: pairs += [(cap[N]["oracle_ws"][m], cap[N]["oracle_ext"][m]) for m in ("st_max", "dm_max")]
for r in OUT.get("big", []): pairs += [(r["oracle_ws"][m], r["oracle_ext"][m]) for m in ("st_max", "dm_max")]
if pairs:
    ok = all(a <= b + 1e-12 for a, b in pairs)
    print(f"    prediction 5: the ws sweep is never easier to beat than ext ({sum(a <= b + 1e-12 for a, b in pairs)}/{len(pairs)} comparisons), "
          f"so ws beat counts stay the headline and ext is supplementary -> {verdict(ok)}")
json.dump(OUT, open(os.path.join(OUTDIR, "summary4_all.json"), "w"), default=str)
