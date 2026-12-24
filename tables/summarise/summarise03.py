"""Round-3 summary: the large set-up (K = 256 labels, hosts with N <= 48, checkpoints at 2k, 4k, 8k and 12k steps).

Every line is a method group (arm, mode, training step) over seeds: mean [min, max].
'beat' counts the seeds whose worst regret is below the exact lambda-sweep oracle's (for K_N: in BOTH directions).
Arms: big = with the size input N/32, bigNF = without it, bigD = with size input and dropout of it; E = entropy bonus.

Reads (each block is skipped when its files are missing):
    results/graph_small_hosts/round03/ev_g3_t*.json        the 48 small hosts with exact fronts, one file per step
    results/graph_kn_transfer/round03/kn3_N*_t*.json       transfer to the complete host K_N
    results/graph_kn_transfer/round03/diag3.json           training diagnostics: entropy, distinct samples, validation
    results/knapsack_own_model/round03/ev_kp3_*.json       our knapsack model, one file per size
    results/knapsack_pmoco_kp50/round03/ev_pmoco_*.json    PMOCO fine-tuned on its KP50 benchmark

Prints the summary text (stored as results/summaries/round03_summary3.txt) and writes summary3_all.json
(stored as results/summaries/round03_summary3_all.json).

    python tables/summarise/summarise03.py [--results DIR] [--out DIR] [--ckpt DIR] > summary3.txt

--results DIR   the results folder (default: results/ of this repository)
--out DIR       where summary3_all.json is written (default: the current directory)
--ckpt DIR      recompute the training diagnostics from the checkpoints *_t*.pt in DIR (needs torch) and write
                diag3.json to --out; without it the stored diag3.json is read."""
import json, glob, os, re, sys, collections, numpy as np

ROUND = "round03"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
OUTDIR, CKPT = ".", None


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

def group(res):
    g = collections.defaultdict(list)
    for k, v in res.items(): g[re.sub(r"_s\d+(?=_|$)", "", k)].append(v)
    return g

def stepkey(name):
    m = re.search(r"-t(\d+)", name); return (re.sub(r"-t\d+", "", name), int(m.group(1)) if m else 0)

def nmean(xs):
    xs = [x for x in xs if x is not None]; return float(np.mean(xs)) if xs else float("nan")

def ms(a, pct=True, d=1):
    a = [100 * x if pct else x for x in a]; return f"{np.mean(a):.{d}f}[{min(a):.{d}f},{max(a):.{d}f}]"


a = sys.argv[1:]
for i, x in enumerate(a):
    if x == "--results": RES = os.path.abspath(a[i + 1])
    if x == "--out": OUTDIR = a[i + 1]
    if x == "--ckpt": CKPT = a[i + 1]
os.makedirs(OUTDIR, exist_ok=True)

out = {}
# ---------------- diagnostics from checkpoints ----------------
diag = {}
if CKPT:
    import torch
    for p in sorted(glob.glob(os.path.join(CKPT, "*_t*.pt"))):
        try: ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e: print("cannot read", p, e); continue
        t = ck["args"].get("tstep"); log = [r for r in ck.get("log", []) if r["step"] <= t][-5:]
        d = dict(tstep=t, ent=float(np.mean([r["ent"] for r in log])) if log and "ent" in log[0] else None,
                 distinct=float(np.mean([r["distinct"] for r in log])) if log and "distinct" in log[0] else None)
        for v in ck.get("val", []):
            if v["step"] == t: d.update({k: x for k, x in v.items() if k != "step"})
        diag[os.path.basename(p)[:-3]] = d
    json.dump(diag, open(os.path.join(OUTDIR, "diag3.json"), "w"), indent=1)
elif find("diag3.json"):
    diag = json.load(open(find("diag3.json")[0]))

def diag_of(prefix_re):
    return [d for k, d in diag.items() if re.fullmatch(prefix_re, k)]

# ---------------- graph test set ----------------
for f in sorted(find("ev_g3_t*.json"), key=lambda s: int(re.search(r"t(\d+)", os.path.basename(s)).group(1))):
    rows = json.load(open(f))["rows"]; keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    res = {k: pool(rows, k) for k in keys}; out[os.path.basename(f)] = res
    if "oracle_ws" in res and "printed_oracle" not in out:
        o = res["oracle_ws"]; out["printed_oracle"] = 1
        print(f"=== Graph test set (48 exact hosts, N = 10-13, f = k). Oracle (exact lambda-sweep): worst st {100*o['st_max']:.1f}, worst dm {100*o['dm_max']:.1f}, hv {o['hv_ratio']:.3f}")
        print("    group                 sel: uns recall | worst st | worst dm   ||  arch: uns recall | worst st | worst dm")
    for g, vs in sorted(group({k: v for k, v in res.items() if k != "oracle_ws"}).items()):
        if not g.endswith("_sel"): continue
        va = group(res)[g[:-4] + "_arch"]
        print(f"    {g[:-4]:20s} {ms([v['uns'] for v in vs])} | {ms([v['st_max'] for v in vs])} | {ms([v['dm_max'] for v in vs])}  ||  "
              f"{ms([v['uns'] for v in va])} | {ms([v['st_max'] for v in va])} | {ms([v['dm_max'] for v in va])}")
# ---------------- K_N ----------------
kn = collections.defaultdict(dict)
for f in find("kn3_N*_t*.json"):
    for r in json.load(open(f)):
        kn[r["N"]].update({k: v for k, v in r.items() if k != "N"})
if kn:
    out["kn"] = kn
    print("\n=== K_N transfer, archive worst regret in % (st of C(N,2) / dm of max Susp); 'b' = seeds beating the exact lambda-sweep in BOTH directions")
    Ns = sorted(kn); print("    oracle: " + "  ".join(f"N={N} {100*kn[N]['oracle_ws']['st_max']:.1f}/{100*kn[N]['oracle_ws']['dm_max']:.1f}" for N in Ns))
    names = sorted({g[:-5] for N in Ns for g in group({k: v for k, v in kn[N].items() if k != "oracle_ws"}) if g.endswith("_arch")}, key=stepkey)
    for nm in names:
        s = f"    {nm:20s}"
        for N in Ns:
            vs = group(kn[N]).get(nm + "_arch", []); o = kn[N]["oracle_ws"]
            if not vs: continue
            b = sum(v["st_max"] < o["st_max"] and v["dm_max"] < o["dm_max"] for v in vs)
            s += f" | N={N} {100*np.mean([v['st_max'] for v in vs]):.1f}/{100*np.mean([v['dm_max'] for v in vs]):.1f} b{b}/{len(vs)}"
        print(s)
    print("    worst-seed view (max over seeds, st/dm):")
    for nm in names:
        s = f"    {nm:20s}"
        for N in Ns:
            vs = group(kn[N]).get(nm + "_arch", [])
            if vs: s += f" | N={N} {100*max(v['st_max'] for v in vs):.1f}/{100*max(v['dm_max'] for v in vs):.1f}"
        print(s)
# ---------------- validation and diagnostics (graph) ----------------
gd = collections.defaultdict(list)
for k, d in diag.items():
    m = re.fullmatch(r"g3_(\w+?)_(\w+)_s\d+_t(\d+)", k)
    if m: gd[f"{m.group(1)}-{m.group(2)}-t{m.group(3)}"].append(d)
if gd:
    vk = sorted({x for ds in gd.values() for d in ds for x in d if x.startswith("val_")})
    print("\n=== Graph training diagnostics at each checkpoint (seed means): entropy/logK, distinct outcomes, validation (lower is better)")
    print("    group                 ent   distinct  " + "  ".join(vk))
    for g in sorted(gd, key=stepkey):
        ds = gd[g]; f = lambda x: np.mean([d[x] for d in ds if d.get(x) is not None]) if any(d.get(x) is not None for d in ds) else float("nan")
        print(f"    {g:20s} {f('ent'):.3f}  {f('distinct'):.3f}     " + "  ".join(f"{f(x):.4f}" for x in vk))
# ---------------- knapsack ----------------
kp = sum([json.load(open(f))["rows"] for f in find("ev_kp3_*.json")], [])
if kp:
    keys = [k for k in kp[0] if isinstance(kp[0][k], dict)]; res = {k: pool(kp, k) for k in keys}; out["kp"] = res; o = res["oracle_ws"]
    print(f"\n=== Knapsack ({len(kp)} instances, n = 25-50). Oracle anchored worst: r1 {100*o['r1_anc_max']:.1f}, r2 {100*o['r2_anc_max']:.1f}")
    print("    group           sel: uns | anc worst r1 (beat) | anc worst r2 (beat)  ||  arch: uns | anc r1 | anc r2 | fails r1/r2  ||  ent  distinct")
    G = group({k: v for k, v in res.items() if k != "oracle_ws"})
    for g in sorted({x[:-4] for x in G if x.endswith("_sel")}, key=stepkey):
        vs, va = G[g + "_sel"], G[g + "_arch"]
        b1 = sum(v["r1_anc_max"] < o["r1_anc_max"] for v in vs); b2 = sum(v["r2_anc_max"] < o["r2_anc_max"] for v in vs)
        mm = re.fullmatch(r"(\w+?)(E?)-t(\d+)", g); ds = diag_of(rf"k3_{mm.group(1)}{mm.group(2)}_s\d+_t{mm.group(3)}") if mm else []
        e, dd = nmean([d["ent"] for d in ds]), nmean([d["distinct"] for d in ds])
        print(f"    {g:15s} {ms([v['uns'] for v in vs])} | {ms([v['r1_anc_max'] for v in vs])} ({b1}/{len(vs)}) | {ms([v['r2_anc_max'] for v in vs])} ({b2}/{len(vs)})  ||  "
              f"{ms([v['uns'] for v in va])} | {ms([v['r1_anc_max'] for v in va])} | {ms([v['r2_anc_max'] for v in va])} | "
              f"{np.mean([v['r1_fail'] for v in va]):.0f}/{np.mean([v['r2_fail'] for v in va]):.0f}  ||  {e:.3f}  {dd:.3f}")
# ---------------- PMOCO ----------------
pm = {}
for f in find("ev_pmoco_*.json"):
    pm.update(json.load(open(f))["summary"])
if pm:
    out["pmoco"] = pm; o = pm["oracle_ws"]
    print(f"\n=== PMOCO on its own KP50 benchmark (test instances with exact fronts). "
          f"Oracle: anchored worst r1 {100*o['r1_anc_max']:.1f}, r2 {100*o['r2_anc_max']:.1f}, hv {o['hv_ratio']:.3f}")
    print("    'greedy' = PMOCO's own protocol (one answer per condition); 'sel'/'arch' = 50 samples per condition")
    print("    group                    view    uns recall | sup recall | hv    | anc worst r1 (beat) | anc worst r2 (beat) | as reported r1/r2 | fails r1/r2")
    G = group({k: v for k, v in pm.items() if k != "oracle_ws"})
    for g in sorted(G, key=lambda x: (stepkey(x.rsplit("_", 1)[0]), ["greedy", "sel", "arch"].index(x.rsplit("_", 1)[1]))):
        vs = G[g]; base, view = g.rsplit("_", 1)
        b1 = sum(v["r1_anc_max"] < o["r1_anc_max"] for v in vs); b2 = sum(v["r2_anc_max"] < o["r2_anc_max"] for v in vs)
        print(f"    {base:24s} {view:6s}  {ms([v['uns_recall'] for v in vs])} | {ms([v['sup_recall'] for v in vs])} | {np.mean([v['hv_ratio'] for v in vs]):.3f} | "
              f"{ms([v['r1_anc_max'] for v in vs])} ({b1}/{len(vs)}) | {ms([v['r2_anc_max'] for v in vs])} ({b2}/{len(vs)}) | "
              f"{100*np.mean([v['r1_max'] for v in vs]):.1f}/{100*np.mean([v['r2_max'] for v in vs]):.1f} | {np.mean([v['r1_fail'] for v in vs]):.0f}/{np.mean([v['r2_fail'] for v in vs]):.0f}")
    pd = collections.defaultdict(list)
    for k, d in diag.items():
        m = re.fullmatch(r"p_(\w+?)_s\d+_t(\d+)", k)
        if m and d.get("distinct") is not None: pd[f"{m.group(1)}-ft-t{m.group(2)}"].append(d["distinct"])
    if pd: print("    training distinct-outcome fraction (last 500 steps): " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in sorted(pd.items(), key=lambda t: stepkey(t[0]))))
json.dump({k: v for k, v in out.items() if k != "printed_oracle"}, open(os.path.join(OUTDIR, "summary3_all.json"), "w"), default=str)
