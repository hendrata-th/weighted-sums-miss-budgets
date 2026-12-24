"""Round-2 summary: the round-1 policies re-scored with feasibility-aware and anchored regrets, K = 256 labels, K_N.

One line per method group: mean [min, max] over seeds.
Graph rows: unsupported recall, HV ratio, worst regret as in round 1 (st_max, dm_max), worst regret over feasible
budgets only (*_feas_max), anchored worst regret (*_anc_max), and failures (*_fail = budgets with no feasible answer,
summed over instances). Knapsack rows: the same with r1 (budget z2 >= b, lose z1) and r2 (budget z1 >= b, lose z2).

The same script serves the default-length run (round02) and the five-times-longer run (round02_long).

Reads (each block is skipped when its files are missing), with <round> = round02 or round02_long:
    results/graph_small_hosts/<round>/ev_lin.json, ev_linK.json, ev_sq.json   48 small hosts with exact fronts
    results/knapsack_own_model/<round>/ev_kp_*.json                           our knapsack model, one file per size
    results/graph_kn_transfer/<round>/kn_transfer_N*.json                     the graph policies on the complete host

Prints the summary text (stored as results/summaries/round02_summary.txt, round02_long_summary.txt) and writes
summary2_all.json or summary2_long_all.json (stored as results/summaries/round02_summary_all.json,
round02_long_summary_all.json).

    python tables/summarise/summarise02.py [--round round02|round02_long] [--results DIR] [--out DIR] > summary2.txt

--round NAME    which run to summarise (default: round02)
--results DIR   the results folder (default: results/ of this repository)
--out DIR       where the JSON is written (default: the current directory)"""
import json, glob, os, sys, numpy as np, collections

ROUND = "round02"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
OUTDIR = "."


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

def groups_of(res):
    g = collections.defaultdict(list)
    for k, v in res.items():
        if k == "oracle_ws": g[k].append(v); continue
        mode, seed, kind = k.split("_"); g[f"{mode}_{kind}"].append(v)
    return g

def line(name, vs, mets):
    s = f"{name:13s} n={len(vs)} "
    for m in mets:
        if m not in vs[0]: continue
        a = [v[m] for v in vs]
        s += (f"{m} {np.mean(a):.0f}[{min(a):.0f},{max(a):.0f}] " if m.endswith("_fail") else f"{m} {np.mean(a):.3f}[{min(a):.3f},{max(a):.3f}] ")
    return s

G_METS = ["uns", "sup", "hv_ratio", "st_mean", "st_max", "st_feas_max", "st_anc_max", "st_fail", "dm_mean", "dm_max", "dm_feas_max", "dm_anc_max", "dm_fail"]
K_METS = ["uns", "sup", "hv_ratio", "r1_mean", "r1_max", "r1_feas_max", "r1_anc_max", "r1_fail", "r2_mean", "r2_max", "r2_feas_max", "r2_anc_max", "r2_fail"]


def main():
    out = {}
    probs = []
    for name, pattern in [("graph_lin", "ev_lin.json"), ("graph_lin_K256", "ev_linK.json"), ("graph_sq", "ev_sq.json")]:
        fs = find(pattern)
        if fs: probs.append((name, json.load(open(fs[0]))["rows"], G_METS))
    kp = sum([json.load(open(f))["rows"] for f in find("ev_kp_*.json")], [])
    if kp: probs.append(("kp", kp, K_METS))
    for name, rows, mets in probs:
        keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
        res = {k: pool(rows, k) for k in keys}; out[name] = res
        print(f"=== {name}  ({len(rows)} instances; Pareto points {sum(r['oracle_ws']['n'] for r in rows)}, unsupported {sum(r['oracle_ws']['n_uns'] for r in rows)})")
        for g, vs in sorted(groups_of(res).items(), key=lambda t: (t[0] != "oracle_ws", t[0])): print(line(g, vs, mets))
    kn = sorted(sum([json.load(open(f)) for f in find("kn_transfer_N*.json")], []), key=lambda r: r["N"])
    if kn:
        print("=== K_N transfer (graph f = k policies on the complete host; % of C(N,2) for st, % of max Susp for dm)")
        print("    'beat' = seeds whose archive worst regret is below the exact lambda-sweep oracle's, same direction")
        for r in kn:
            o = r["oracle_ws"]
            print(f"N={r['N']}  Pareto {o['n']}, unsupported {o['n_uns']/o['n']:.1%};  oracle st mean {100*o['st_mean']:.1f} worst {100*o['st_max']:.1f}, dm worst {100*o['dm_max']:.1f}")
            for g, vs in sorted(groups_of({k: v for k, v in r.items() if isinstance(v, dict)}).items()):
                if g == "oracle_ws": continue
                f = lambda m: [100 * v[m] for v in vs]
                beat_st = sum(x < 100 * o["st_max"] for x in f("st_max")); beat_dm = sum(x < 100 * o["dm_max"] for x in f("dm_max"))
                print(f"   {g:12s} n={len(vs)} st_mean {np.mean(f('st_mean')):.1f} st_max {np.mean(f('st_max')):.1f}[{min(f('st_max')):.1f},{max(f('st_max')):.1f}] beat {beat_st}/{len(vs)} "
                      f"st_anc_max {np.mean(f('st_anc_max')):.1f} | dm_max {np.mean(f('dm_max')):.1f}[{min(f('dm_max')):.1f},{max(f('dm_max')):.1f}] beat {beat_dm}/{len(vs)} "
                      f"dm_anc_max {np.mean(f('dm_anc_max')):.1f} dm_fail {np.mean([v['dm_fail'] for v in vs]):.0f} | hv {np.mean([v['hv_ratio'] for v in vs]):.3f} "
                      f"uns_recall {np.mean([100 * v['hit_uns'] / max(v['n_uns'], 1) for v in vs]):.1f}%")
        out["kn_transfer"] = kn
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(out, open(os.path.join(OUTDIR, "summary2_long_all.json" if ROUND.endswith("_long") else "summary2_all.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    for i, x in enumerate(a):
        if x == "--results": RES = os.path.abspath(a[i + 1])
        if x == "--out": OUTDIR = a[i + 1]
        if x == "--round": ROUND = a[i + 1]
    if ROUND not in ("round02", "round02_long"): sys.exit("--round must be round02 or round02_long")
    main()
