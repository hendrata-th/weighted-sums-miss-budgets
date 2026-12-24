"""Round 7 (design7A.md), item 1: re-score round 4's large hosts (E4) against stronger reference fronts.

In round 4 the reference front of each large host was the Pareto envelope of everything found (stealthsolve's hybrid
frontier + every learned policy + the two trivial attacks), and the lambda-sweep baselines were read off that same
envelope. So a weak reference made the sweep look worse than it is. Here the reference grows in four cumulative levels:
  r4   : round 4's envelope (big_ref_<id>.json + big_pol_*_<id>.json, shipped in graph/r4/)
  +e1  : + blocksearch.py at effort 1 (R 1, ils 2) for k = 1..12   (big_block_e1_k<k>_<id>.json)
  +e2  : + effort 2 (R 3, ils 8)
  +e3  : + effort 3 (R 6, ils 20)
At every level the reference is the envelope of all points so far, and every method is scored against it exactly as in
round 4 (evaluate2.score): oracle_ws (every supported point of the reference), oracle_ext (its extreme points only),
solver_pen / solver_all (stealthsolve's own answers), and each learned net's 'sel' and 'arch'. A stronger reference can
only raise a method's regret, except the sweep's, which is read off the reference and can move either way.
Every regret is still a lower bound on the regret against the unknown exact front.
  python e4ref.py --res ../results            -> e4ref_scores.json
"""
import argparse, glob, json, os, sys, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py
LEVELS = [("r4", None), ("+e1", "e1"), ("+e2", "e2"), ("+e3", "e3")]


def main():
    from big_hosts import adjacency, envelope, connected_pairs
    from kn_dp import classify
    from evaluate2 import score
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default=os.path.join("..", "results"))
    ap.add_argument("--out", default="e4ref_scores.json"); a = ap.parse_args()
    hs = json.load(open(os.path.join(a.res, "big_hosts.json"))); rows = []
    for h in hs:
        i = h["id"]; rf = os.path.join(a.res, f"big_ref_{i}.json")
        if not os.path.exists(rf): continue
        A = adjacency(h); N = h["N"]; M = N * (N - 1) // 2
        Ai = A.astype(np.int64); C = Ai @ Ai; smax = float(C[np.triu_indices(N, 1)].sum()); top = connected_pairs(A)
        ref = json.load(open(rf)); triv = [(0, smax), (top, 0.0)]
        pts = triv + [tuple(x) for x in ref["pen"]] + [tuple(x) for x in ref["con"]]
        found = {}
        for pf in sorted(glob.glob(os.path.join(a.res, f"big_pol_*_{i}.json"))):
            for name, d in json.load(open(pf))["nets"].items():
                found[name] = d; pts += [tuple(x) for x in d["arch"]] + [tuple(x) for x in d["sel"]]
        row = dict(id=i, kind=h["kind"], label=h.get("label", ""), N=N, p_in=h["p_in"], p_out=h["p_out"], levels={}, block={})
        for lev, tag in LEVELS:
            if tag is not None:
                fs = sorted(glob.glob(os.path.join(a.res, f"big_block_{tag}_k*_{i}.json")))
                if not fs: continue                                  # this effort level was not run for this host
                bl = [json.load(open(f)) for f in fs]
                row["block"][tag] = dict(ks=sorted(b.get("k", -1) for b in bl), secs=float(sum(b["secs"] for b in bl)),
                                         pts=int(sum(len(b["pts"]) for b in bl)))
                for b in bl: pts += [tuple(x) for x in b["pts"]]
            par = envelope(pts); sup, ext = classify([(int(x), int(round(y))) for x, y in par])
            L = dict(n_ref=len(par), uns_share=float(1 - sup.mean()))
            L["oracle_ws"] = score(par, sup, [p for p, ok in zip(par, sup) if ok], M, smax)
            L["oracle_ext"] = score(par, sup, [p for p, ok in zip(par, ext) if ok], M, smax)
            L["solver_pen"] = score(par, sup, envelope(ref["pen"] + triv), M, smax)
            L["solver_all"] = score(par, sup, envelope(ref["pen"] + ref["con"] + triv), M, smax)
            for name, d in found.items():
                L[name + "_sel"] = score(par, sup, [tuple(x) for x in d["sel"]], M, smax)
                L[name + "_arch"] = score(par, sup, [tuple(x) for x in d["arch"]], M, smax)
            row["levels"][lev] = L
            o = L["oracle_ws"]
            print(f"{i:2d} {h['kind']:3s} {h.get('label', '') or 'p=' + str(h['p_in']):7s} N={N:<3d} {lev:4s} ref {len(par):4d} "
                  f"uns {L['uns_share']:.2f} sweep ws st/dm {100 * o['st_max']:.1f}/{100 * o['dm_max']:.1f}", flush=True)
        rows.append(row)
    json.dump(rows, open(os.path.join(a.res, a.out), "w"))


if __name__ == "__main__":
    main()
