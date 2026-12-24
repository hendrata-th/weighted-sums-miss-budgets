"""Round-1 summary: small graph hosts (f(k) = k and f(k) = k^2), our knapsack model, and transfer to K_N.

One line per method group (mode, view): mean [min, max] over the seeds. sup / uns = recall of supported / unsupported
Pareto points pooled over the instances; hv_ratio = HV(A) / HV(F); *_mean / *_max = regret averaged over the Pareto
budgets / worst regret over the budgets, each averaged over the instances (graphs: st = stealth, dm = damage;
knapsack: r1, r2). K_N block: one host per N, regrets in % of C(N,2) (stealth) and of the largest suspicion (damage).

Reads (each block is skipped when its files are missing):
    results/graph_small_hosts/round01/ev_lin.json, ev_sq.json    48 small hosts with exact fronts
    results/knapsack_own_model/round01/ev_kp_*.json              our knapsack model, one file per size
    results/graph_kn_transfer/round01/kn_transfer_N*.json        the same graph policies on the complete host

Prints the summary text (stored as results/summaries/round01_summary.txt) and writes summary1_all.json
(stored as results/summaries/round01_summary_all.json).

    python tables/summarise/summarise01.py [--results DIR] [--out DIR] > summary1.txt

--results DIR   the results folder (default: results/ of this repository)
--out DIR       where summary1_all.json is written (default: the current directory)"""
import json, glob, os, sys, numpy as np, collections

ROUND = "round01"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
OUTDIR = "."


def find(pattern):
    """Result files of this round matching pattern, from every experiment folder, in file-name order."""
    return sorted(glob.glob(os.path.join(RES, "*", ROUND, pattern)), key=os.path.basename)


def pool(rows, k):
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    return dict(sup=sum(r[k]["hit_sup"] for r in rows)/(n-nu), uns=sum(r[k]["hit_uns"] for r in rows)/max(nu,1),
                **{m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][k] if m not in ("n","n_uns","hit_sup","hit_uns")})


def main():
    out = {}
    kp = sum([json.load(open(f))["rows"] for f in find("ev_kp_*.json")], [])
    probs = []
    for name, pattern in [("graph_lin", "ev_lin.json"), ("graph_sq", "ev_sq.json")]:
        fs = find(pattern)
        if fs: probs.append((name, json.load(open(fs[0]))["rows"]))
    if kp: probs.append(("kp", kp))
    for name, rows in probs:
        keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
        res = {k: pool(rows, k) for k in keys}; out[name] = res
        print(f"=== {name}  ({len(rows)} instances; Pareto points {sum(r['oracle_ws']['n'] for r in rows)}, unsupported {sum(r['oracle_ws']['n_uns'] for r in rows)})")
        groups = collections.defaultdict(list)
        for k, v in res.items():
            if k.startswith(("ws_","bud_","tch_","pen_")):
                mode, seed, kind = k.split("_"); groups[f"{mode}_{kind}"].append(v)
            else: groups[k].append(v)
        for g, vs in groups.items():
            line = f"{g:10s} n={len(vs)} "
            for m in ["sup","uns","hv_ratio"] + [m for m in vs[0] if m.endswith("mean") or m.endswith("max")]:
                a = [v[m] for v in vs]; line += f"{m} {np.mean(a):.3f}[{min(a):.3f},{max(a):.3f}] "
            print(line)
    # K_N transfer (exact fronts, f = k): per N, mean [min, max] over seeds
    kn = sorted(sum([json.load(open(f)) for f in find("kn_transfer_N*.json")], []), key=lambda r: r["N"])
    if kn:
        print("=== K_N transfer (graph f = k policies on the complete host; regrets in % of C(N,2) / % of max Susp)")
        for r in kn:
            o = r["oracle_ws"]; print(f"N={r['N']}  Pareto {o['n']}, unsupported {o['n_uns']/o['n']:.1%};  exact WS oracle: stealth regret mean {100*o['st_mean']:.1f} worst {100*o['st_max']:.1f}, damage worst {100*o['dm_max']:.1f}")
            groups = collections.defaultdict(list)
            for k, v in r.items():
                if isinstance(v, dict) and k != "oracle_ws": mode, seed, kind = k.split("_"); groups[f"{mode}_{kind}"].append(v)
            for g, vs in sorted(groups.items()):
                f = lambda m: [100 * v[m] for v in vs]
                uns = [100 * v["hit_uns"] / max(v["n_uns"], 1) for v in vs]
                print(f"   {g:10s} n={len(vs)}  st_mean {np.mean(f('st_mean')):.1f}  st_max {np.mean(f('st_max')):.1f}[{min(f('st_max')):.1f},{max(f('st_max')):.1f}]  "
                      f"dm_max {np.mean(f('dm_max')):.1f}  hv {np.mean([v['hv_ratio'] for v in vs]):.3f}  uns_recall {np.mean(uns):.1f}%")
        out["kn_transfer"] = kn
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(out, open(os.path.join(OUTDIR, "summary1_all.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    for i, x in enumerate(a):
        if x == "--results": RES = os.path.abspath(a[i + 1])
        if x == "--out": OUTDIR = a[i + 1]
    main()
