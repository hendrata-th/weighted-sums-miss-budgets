"""Round 6 (design6A.md), item 3: real networks, f = k.

Hosts (hosts6.json, edge lists, buses or people numbered 0..N-1, parallel lines merged):
  case30, case39, case57, case118, case300 : IEEE power-grid test cases from MATPOWER (data/caseXX.m, branch table)
  karate (N = 34), lesmis (N = 77)          : two classic social networks (Zachary's karate club; Les Miserables
                                              co-appearances, unweighted), denser than the grids, as a contrast
Pipeline (JSON into --res, default ../results), as big_hosts.py in round 4:
  solve  -> grid_ref_<name>.json    stealthsolve hybrid frontier (penalised sweep + budget-constrained solves), CPU
  exact  -> grid_exact_<name>.json  written by grid_exact.py (MIP, exact) for the small hosts
  policy -> grid_pol_<tag>_<name>.json  every checkpoint sampled on the host ('sel' and 'arch'), GPU
  score  -> grid_scores.json        reference front = the EXACT front where grid_exact_<name>.json exists and is proved
                                    exact; otherwise the Pareto envelope of everything found (then every regret is a lower
                                    bound on the true regret). Baselines as in round 4: oracle_ws (every supported point
                                    of the reference), oracle_ext (its extreme points), solver_pen (stealthsolve's own
                                    penalised sweep), solver_all. Regrets in the paper's units (PC / C(N,2), Susp / Smax)
                                    and also '_rng' with PC divided by the front's PC range instead of C(N,2) (on sparse
                                    hosts a zero-suspicion attack already disconnects most pairs, so the front's PC range
                                    is a small part of C(N,2)).
  python grid_hosts.py solve --names case30 case39
  python grid_hosts.py policy --ckpts ../ckpt/*.pt --names case30 --device cuda:0 --tag r6
  python grid_hosts.py score"""
import argparse, glob, json, os, time, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py
GDATA = os.path.join(repo_paths.DATA, "graph")
HOSTS = "hosts7.json"      # round 7: hosts6.json plus the ten sparse random diagnostic hosts er_<grid>_<r> (make_hosts7.py)
NAMES = list(json.load(open(os.path.join(GDATA, HOSTS))))


def adjacency(name, hosts=HOSTS):
    g = json.load(open(os.path.join(GDATA, hosts)))[name]; N = g["N"]; A = np.zeros((N, N), np.uint8)
    for u, v in g["edges"]: A[u, v] = A[v, u] = 1
    return A


MARGIN = 1.6     # round 7: budget top = min(1, MARGIN * pc_top / C(N,2)); see chi()


def chi(nm, res=None):
    """Round 7 (design7A.md, item 2): the top of the PC-budget range used to condition the attacker on host nm, as a
    fraction of C(N,2): min(1, MARGIN * pc_top / C(N,2)). pc_top = PC of the least suspicious answer of stealthsolve's
    penalised sweep (anchors7.json, computed while packaging with 'grid_hosts.py anchor'; recomputed into --res if
    missing). Budgets above the front's PC range are met by the least suspicious attack, so on sparse hosts most of [0, 1]
    is wasted (case30: the front ends at PC 98 of 435). The 60% margin covers the one host where the solver's least
    suspicious answer is not at Susp 0 (case300: PC 12,423 at Susp 8; a Susp-0 attack at PC 19,459 exists)."""
    A = json.load(open(os.path.join(GDATA, "anchors7.json"))) if os.path.exists(os.path.join(GDATA, "anchors7.json")) else {}
    if nm not in A and res is not None and os.path.exists(os.path.join(res, f"grid_anchor_{nm}.json")):
        A[nm] = json.load(open(os.path.join(res, f"grid_anchor_{nm}.json")))
    if nm not in A: raise SystemExit(f"no anchor for {nm}: run  python grid_hosts.py anchor --names {nm}")
    N = A[nm]["N"]; return min(1.0, MARGIN * A[nm]["pc_top"] / (N * (N - 1) / 2))


def pen_sweep(A, nm, L, ils):
    from stealthsolve import ftable, solve, standard_starts
    N = A.shape[0]; F = ftable("lin", N); rng = np.random.default_rng(1000 + NAMES.index(nm))
    cbar = max(F[min(int(round((A.astype(int) @ A.astype(int)).sum() / (N * (N - 1)))), N)], 1.0)
    lams = list(np.exp(np.linspace(np.log(1e-3 / cbar), np.log(1e3 / cbar), L)))
    pen = []; prev = None
    for lam in sorted(lams, reverse=True):
        lab, s, pc = solve(A, F, standard_starts(A, rng, extra=[prev] if prev is not None else [], n_random=1), lam=lam,
                           seed=int(rng.integers(1 << 30)), ils_rounds=ils)
        prev = lab; pen.append((pc, s, lab))
    return pen, rng, F


def cmd_anchor(a):
    """Round 7: only the penalised sweep of 'solve' (the same seeds, so the same answers), for pc_top."""
    for nm in a.names:
        A = adjacency(nm); N = A.shape[0]; t0 = time.time(); pen, _, _ = pen_sweep(A, nm, a.L, a.ils)
        top = min(pen, key=lambda t: (t[1], t[0]))
        out = dict(name=nm, N=N, pc_top=int(top[0]), susp_top=float(top[1]), secs=time.time() - t0,
                   pen=[(int(p[0]), float(p[1])) for p in pen])
        json.dump(out, open(os.path.join(a.res, f"grid_anchor_{nm}.json"), "w"))
        print(nm, N, "pc_top", out["pc_top"], "at Susp", out["susp_top"], f"{out['secs']:.0f}s", flush=True)


def cmd_solve(a):
    """stealthsolve's hybrid frontier (round 4), with one change for sparse hosts: the PC budgets are spread over the
    front's PC range [0, PC of the least suspicious attack found by the penalised sweep], not over [0, C(N,2)]. On a
    sparse host a zero-suspicion attack already disconnects most pairs, so budgets above that are wasted."""
    from stealthsolve import solve, standard_starts
    for nm in a.names:
        A = adjacency(nm); N = A.shape[0]; t0 = time.time()
        pen, rng, F = pen_sweep(A, nm, a.L, a.ils)
        top = int(min(pen, key=lambda t: (t[1], t[0]))[0])
        phis = sorted(set(int(round(x)) for x in np.linspace(0, top, min(top + 1, a.G))))
        con = []; prev = None
        for phi in sorted(phis, reverse=True):
            extra = [p[2] for p in pen] + ([prev] if prev is not None else [])
            lab, s, pc = solve(A, F, standard_starts(A, rng, extra=extra, n_random=1), phi=phi, seed=int(rng.integers(1 << 30)), ils_rounds=a.ils)
            prev = lab; con.append((pc, s))
        out = dict(name=nm, secs=time.time() - t0, pc_top=top, pen=[(int(p[0]), float(p[1])) for p in pen], con=[(int(c[0]), float(c[1])) for c in con])
        json.dump(out, open(os.path.join(a.res, f"grid_ref_{nm}.json"), "w"))
        print(nm, f"{out['secs']:.0f}s", "PC budgets", len(phis), "up to", top, flush=True)


def cmd_policy(a):
    from model import build
    from evaluate2 import net_name
    from big_hosts import sample
    torch.set_num_threads(a.threads); torch.manual_seed(1); nets = {}
    for p in a.ckpts:
        ck = torch.load(p, map_location=a.device); net = build(ck["args"]).to(a.device); net.load_state_dict(ck["state"]); net.eval()
        nets[net_name(ck["args"])] = (net, ck["args"]["mode"])
    for nm in a.names:
        A = adjacency(nm); N = A.shape[0]; cmax = chi(nm, a.res) if a.chi == "auto" else float(a.chi)
        out = dict(name=nm, cmax=cmax, nets={}); t0 = time.time()
        S = a.S if N <= 100 else max(a.S // 2, 8)
        for name, (net, mode) in nets.items():
            sel, arch = sample(net, mode, A, a.G, S, a.chunk, a.device, cmax=cmax)
            out["nets"][name] = dict(sel=sel, arch=arch)
        json.dump(out, open(os.path.join(a.res, f"grid_pol_{a.tag}_{nm}.json"), "w"))
        print(nm, N, f"{time.time() - t0:.0f}s", flush=True)


def cmd_score(a):
    from kn_dp import classify
    from evaluate2 import score
    from big_hosts import envelope, connected_pairs
    rows = []
    for nm in NAMES:
        rf = os.path.join(a.res, f"grid_ref_{nm}.json"); xf = os.path.join(a.res, f"grid_exact_{nm}.json")
        pols = sorted(glob.glob(os.path.join(a.res, f"grid_pol_*_{nm}.json")))
        if not (os.path.exists(rf) or os.path.exists(xf) or pols): continue
        A = adjacency(nm); N = A.shape[0]; M = N * (N - 1) // 2
        Ai = A.astype(np.int64); C = Ai @ Ai; smax = float(C[np.triu_indices(N, 1)].sum())
        top = connected_pairs(A); pts = [(0, smax), (top, 0.0)]
        ref = json.load(open(rf)) if os.path.exists(rf) else dict(pen=[], con=[])
        pts += [tuple(x) for x in ref["pen"]] + [tuple(x) for x in ref["con"]]
        found = {}
        for pf in pols:                             # round 7: a net sampled under several tags is kept once per tag
            tag = os.path.basename(pf)[len("grid_pol_"):-len(f"_{nm}.json")]
            for name, d in json.load(open(pf))["nets"].items():
                found[name if tag == "r6" else f"{name}@{tag}"] = d; pts += [tuple(x) for x in d["arch"]] + [tuple(x) for x in d["sel"]]
        env = envelope(pts); exact = None
        if os.path.exists(xf):
            X = json.load(open(xf)); exact = bool(X["exact"])
            xpts = [(p["pc"], float(p["susp"])) for p in X["front"]]; pts += xpts; env = envelope(pts)
            xpar = envelope(xpts + [(0, smax), (top, 0.0)])
            if exact:                               # sanity: nothing found may dominate a point of a proved front
                beaten = [q for q in env if any(q[0] <= p[0] and q[1] <= p[1] and q != p for p in xpts)]
                if beaten: print(nm, "WARNING: found points dominate the MIP front:", beaten[:5], flush=True); exact = False
        par = xpar if exact else env
        sup, ext = classify([(int(x), int(round(y))) for x, y in par]); pcr = max(int(p[0]) for p in par)
        row = dict(name=nm, N=N, edges=int(A.sum() // 2), exact=bool(exact), n_ref=len(par), uns_share=float(1 - sup.mean()),
                   pc_range=pcr, M=M, smax=smax, solver_envelope_size=len(env))
        def both(key, found_pts):
            row[key] = score(par, sup, found_pts, M, smax); row[key + "_rng"] = score(par, sup, found_pts, pcr, smax)
        both("oracle_ws", [p for p, ok in zip(par, sup) if ok]); both("oracle_ext", [p for p, ok in zip(par, ext) if ok])
        if ref["pen"]:
            both("solver_pen", envelope(ref["pen"] + [(0, smax), (top, 0.0)]))
            both("solver_all", envelope(ref["pen"] + ref["con"] + [(0, smax), (top, 0.0)]))
        for name, d in found.items():
            both(name + "_sel", [tuple(x) for x in d["sel"]]); both(name + "_arch", [tuple(x) for x in d["arch"]])
        rows.append(row)
        print(nm, N, "exact" if exact else "envelope", "ref", len(par), f"uns {row['uns_share']:.2f}",
              "sweep worst st/dm %.3f/%.3f (range units %.3f)" % (row["oracle_ws"]["st_max"], row["oracle_ws"]["dm_max"], row["oracle_ws_rng"]["st_max"]), flush=True)
    json.dump(rows, open(os.path.join(a.res, "grid_scores.json"), "w"))


if __name__ == "__main__":
    import sys; sys.path.insert(0, HERE)
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("solve", "anchor", "policy", "score"):
        q = sp.add_parser(nm); q.add_argument("--res", default=os.path.join("..", "results"))
        if nm in ("solve", "anchor", "policy"): q.add_argument("--names", nargs="+", required=True, choices=NAMES)
        if nm in ("solve", "anchor"):
            q.add_argument("--G", type=int, default=101); q.add_argument("--L", type=int, default=20); q.add_argument("--ils", type=int, default=4)
        if nm == "policy":
            q.add_argument("--ckpts", nargs="+", required=True); q.add_argument("--tag", required=True); q.add_argument("--G", type=int, default=41)
            q.add_argument("--S", type=int, default=64); q.add_argument("--chunk", type=int, default=4); q.add_argument("--device", default="cpu")
            q.add_argument("--threads", type=int, default=1)
            q.add_argument("--chi", default="1", help="round 7: '1' = budgets on [0, 1] as in round 6; 'auto' = on [0, chi(host)]")
    a = ap.parse_args(); os.makedirs(a.res, exist_ok=True)
    dict(solve=cmd_solve, anchor=cmd_anchor, policy=cmd_policy, score=cmd_score)[a.cmd](a)
