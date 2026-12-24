"""Round-5 summary: budgets spread over the front's range, on knapsack.

Every line is a group of seeds: mean [min, max]. Anchored worst regret in % (r1 = budget on z2, maximise z1;
r2 = budget on z1, maximise z2). 'beat' = seeds whose anchored worst regret is below the tie-counting lambda-sweep
oracle's (on these instances the one-answer-per-price sweep gives the same numbers, round 4). Name suffixes:
'R' = trained with the budget spread over the front's range; '+R' = trained as before (budget c * U2), scored with
the budget spread over the range; none = as before. Each section ends with the predictions stated before the run
and HELD / NOT HELD.

Reads (each block is skipped when its files are missing):
    results/knapsack_pmoco_kp50/round05/ev_pm5_*.json    PMOCO's model on its 40 KP50 instances
    results/knapsack_pmoco_kp50/round05/ev_kpm5_*.json   our knapsack model on PMOCO's instances
    results/knapsack_own_model/round05/ev_kp5_*.json     our knapsack model on our own instance law
    results/knapsack_own_model/round05/diag5.json        training diagnostics (entropy, distinct-outcome fraction)

Prints the summary text (stored as results/summaries/round05_summary5.txt) and writes summary5_all.json
(stored as results/summaries/round05_summary5_all.json).

    python tables/summarise/summarise05.py [--results DIR] [--out DIR] [--ckpt DIR] > summary5.txt

--results DIR   the results folder (default: results/ of this repository)
--out DIR       where summary5_all.json is written (default: the current directory)
--ckpt DIR      recompute the training diagnostics from the checkpoints *_t*.pt in DIR (needs torch) and write
                diag5.json to --out; without it the stored diag5.json is read."""
import json, glob, os, re, sys, collections, numpy as np

ROUND = "round05"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
OUTDIR, CKPT = ".", None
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


def remap_check(G, label):
    """Prediction A: remapping a unit-trained model at test time at least halves r1 failures and cuts worst r1 by >= 2 pts.
    Checked for every checkpoint group that was scored both ways."""
    pairs = sorted(((g.replace("+R", "", 1), g) for g in G if "+R" in g and g.endswith("_sel")), key=lambda t: stepkey(t[0]))
    for unit, rem in pairs:
        if not G.get(unit): continue
        fu, fr = m_(G, unit, "r1_fail"), m_(G, rem, "r1_fail"); wu, wr = m_(G, unit, "r1_anc_max"), m_(G, rem, "r1_anc_max")
        ok = fr <= 0.5 * fu and wr <= wu - 0.02
        print(f"    prediction {label} ({rem.rsplit('_', 1)[0]} vs {unit.rsplit('_', 1)[0]}, sel): r1 failures {fu:.0f} -> {fr:.0f} (at least halve), "
              f"worst r1 {100*wu:.1f} -> {100*wr:.1f} (>= 2 pts lower) -> {verdict(ok)}")


def beat_check(G, o, label, g):
    if not G.get(g): return
    vs = G[g]; need = int(np.ceil(0.8 * len(vs))); b = sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in vs)
    print(f"    prediction {label} ({g.rsplit('_', 1)[0]}, sel): beats the sweep in both directions on >= {need}/{len(vs)} seeds: {b}/{len(vs)} -> {verdict(b >= need)}")


def last(G, prefix):
    gs = sorted({g.rsplit("_", 1)[0] for g in G if g.startswith(prefix + "-t") or re.fullmatch(re.escape(prefix) + r"-t\d+_\w+", g)}, key=stepkey)
    return gs[-1] if gs else None


def diagnostics():
    """Mean entropy and distinct-outcome fraction over the last five log records of each checkpoint."""
    if CKPT is None:                                             # the stored diagnostics of the original run
        f = find("diag5.json")
        return json.load(open(f[0])) if f else {}
    import torch
    diag = {}
    for p in sorted(glob.glob(os.path.join(CKPT, "*_t*.pt"))):
        try: ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e: print("cannot read", p, e); continue
        t = ck["args"].get("tstep"); log = [r for r in ck.get("log", []) if r["step"] <= (t or 1e18)][-5:]
        diag[os.path.basename(p)[:-3]] = {x: float(np.mean([r[x] for r in log])) for x in ("ent", "distinct") if log and x in log[0]}
    json.dump(diag, open(os.path.join(OUTDIR, "diag5.json"), "w"), indent=1)
    return diag


def main():
    diag = diagnostics()

    # ================= PMOCO's model on its 40 KP50 instances =================
    f = find("ev_pm5_*.json")
    if f:
        res = pooled(f); OUT["pmoco"] = res; o = res["oracle_ws"]
        G = table(res, "PMOCO's model on its own KP50 benchmark (40 exact instances). sc = from scratch 160k, ft = fine-tune of the "
                  "published model (round 3: 15k; round 5 'R': 30k), ftL = round-4 long fine-tune, orig = published model",
                  ["greedy", "sel", "arch"])
        remap_check(G, "A1")
        for m in ("bud", "pen"):
            g = last(G, f"{m}R-sc"); beat_check(G, o, "B1", f"{g}_sel" if g else "")
            g = last(G, f"{m}R-ft"); beat_check(G, o, "B2", f"{g}_sel" if g else "")
        t = G.get("tchI-sc-t160000_sel")
        if t:
            print(f"    for comparison, tchI-sc-t160000 sel: worst r1 {100*m_(G,'tchI-sc-t160000_sel','r1_anc_max'):.1f}, "
                  f"r2 {100*m_(G,'tchI-sc-t160000_sel','r2_anc_max'):.1f}, uns recall {100*m_(G,'tchI-sc-t160000_sel','uns'):.0f}%")

    # ================= our model on PMOCO's instances =================
    f = find("ev_kpm5_*.json")
    if f:
        res = pooled(f); OUT["kpm"] = res; o = res["oracle_ws"]
        G = table(res, "OUR knapsack model trained on PMOCO's instance law, on PMOCO's 40 instances (same protocol and oracle)",
                  ["greedy", "sel", "arch"])
        remap_check(G, "A2")
        for m in ("bud", "pen"):
            g = last(G, f"pm-{m}R"); beat_check(G, o, "B3", f"{g}_sel" if g else "")
        if G.get("pm-tchI-t15000_sel"):
            tr1, tr2 = m_(G, "pm-tchI-t15000_sel", "r1_anc_max"), m_(G, "pm-tchI-t15000_sel", "r2_anc_max")
            for m in ("bud", "pen"):
                g = last(G, f"pm-{m}R")
                if g:
                    r1, r2 = m_(G, g + "_sel", "r1_anc_max"), m_(G, g + "_sel", "r2_anc_max")
                    print(f"    indicative C ({g} vs pm-tchI-t15000, sel seed means): r1 {100*r1:.1f} vs {100*tr1:.1f}, r2 {100*r2:.1f} vs {100*tr2:.1f}; "
                          f"within 1 pt of tchI in both directions -> {verdict(r1 <= tr1 + 0.01 and r2 <= tr2 + 0.01)}")

    # ================= our model on our own instance law =================
    f = find("ev_kp5_*.json")
    if f:
        res = pooled(f, by_instance=True); OUT["kp"] = res; o = res["oracle_ws"]
        G = table(res, "OUR knapsack model on our own test set (n = 25-50, 10 instances per size; rounds 1-4 instance law)", ["sel", "arch"])
        remap_check(G, "A3 (indicative)")
        for m in ("bud", "pen"):
            g = last(G, f"{m}R"); u = f"{m}-t{stepkey(g)[1]}" if g else None
            if g and G.get(u + "_sel"):
                gs, ga = g + "_sel", g + "_arch"; us, ua = u + "_sel", u + "_arch"
                b = sum(v["r1_anc_max"] < o["r1_anc_max"] and v["r2_anc_max"] < o["r2_anc_max"] for v in G[gs])
                wr = max(m_(G, gs, "r1_anc_max"), m_(G, gs, "r2_anc_max")); wu = max(m_(G, us, "r1_anc_max"), m_(G, us, "r2_anc_max"))
                ar, au = m_(G, ga, "uns"), m_(G, ua, "uns")
                ok = b == len(G[gs]) and wr <= wu + 0.01 and ar >= au - 0.03
                print(f"    prediction B4 ({g} vs {u}): beats both ways {b}/{len(G[gs])}; worst per-condition {100*wr:.1f} vs {100*wu:.1f} "
                      f"(<= +1 pt); archive uns recall {100*ar:.1f} vs {100*au:.1f} (>= -3 pts) -> {verdict(ok)}")

    dk = sorted(k for k in diag if re.match(r"(pRsc|pRft|kpmR|k5R)_", k))
    if dk: print("\n    training distinct-outcome fraction (last 500 steps): " + ", ".join(f"{k} {diag[k].get('distinct', float('nan')):.3f}" for k in dk))
    json.dump(OUT, open(os.path.join(OUTDIR, "summary5_all.json"), "w"), default=str)


if __name__ == "__main__":
    a = sys.argv[1:]
    for i, x in enumerate(a):
        if x == "--results": RES = os.path.abspath(a[i + 1])
        if x == "--out": OUTDIR = a[i + 1]
        if x == "--ckpt": CKPT = a[i + 1]
    os.makedirs(OUTDIR, exist_ok=True)
    main()
