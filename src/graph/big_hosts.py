"""Round 4 (design4A.md), items 3-4: large dense hosts with no exact front, f = k.

Hosts (fixed by seed, rebuilt on demand, never stored as matrices):
  er   : G(N, p), N in {50, 100, 200}, p in {0.5, 0.8}, 2 hosts each               (item 3; Target 4 test)
  sbm  : two equal communities, p_in / p_out = 0.6 / 0.4 ('weak') or 0.8 / 0.2 ('strong'), N in {100, 200}, 2 each  (item 4)

Pipeline (each step writes JSON into --res, default ../results):
  hosts   -> big_hosts.json                list of host specs
  solve   -> big_ref_<id>.json             stealthsolve hybrid frontier (penalised sweep + constrained solves), CPU
  policy  -> big_pol_<tag>_<id>.json       every checkpoint sampled on the host: 'sel' (best sample per condition) and
                                           'arch' (Pareto envelope of all samples), GPU
  score   -> big_scores.json               reference front = Pareto envelope of EVERYTHING found (solver + all policies +
                                           the two trivial attacks). Every method is scored against it with
                                           evaluate2.score; the lambda-sweep baselines are
                                             oracle_ws  : every supported point of the reference (tie-counting sweep),
                                             oracle_ext : its extreme points only (one answer per price),
                                             solver_pen : what stealthsolve's own penalised sweep returned (a real sweep).
Because the reference is only the best KNOWN front, every regret here is a lower bound on the true regret against the
(unknown) exact front, for every method. The oracle_ws / oracle_ext numbers are the best a lambda-sweep could do if it
found every hull point of the best known front.
  python big_hosts.py hosts
  python big_hosts.py solve --ids 0 1 2
  python big_hosts.py policy --ckpts ../ckpt3/g3_*_t12000.pt --ids 0 1 --device cuda:0 --tag t12000
  python big_hosts.py score"""
import argparse, glob, json, os, time, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py


def host_specs(smoke=False):
    out = []; sid = 0
    if smoke:
        for N, kind, lab, a, b in [(30, "er", "", 0.5, 0.5), (30, "sbm", "weak", 0.6, 0.4)]:
            out.append(dict(id=len(out), kind=kind, label=lab, N=N, p_in=a, p_out=b, seed=1000 + len(out)))
        return out
    for N in (50, 100, 200):
        for p in (0.5, 0.8):
            for r in range(2):
                out.append(dict(id=len(out), kind="er", N=N, p_in=p, p_out=p, seed=1000 + len(out)))
    for N in (100, 200):
        for name, (a, b) in (("weak", (0.6, 0.4)), ("strong", (0.8, 0.2))):
            for r in range(2):
                out.append(dict(id=len(out), kind="sbm", label=name, N=N, p_in=a, p_out=b, seed=1000 + len(out)))
    return out


def adjacency(h):
    """Rebuild a host from its spec. SBM: vertices 0..N/2-1 form community 1, the rest community 2."""
    rng = np.random.default_rng(h["seed"]); N = h["N"]
    comm = (np.arange(N) >= N // 2) if h["kind"] == "sbm" else np.zeros(N, bool)
    P = np.where(comm[:, None] == comm[None, :], h["p_in"], h["p_out"])
    A = np.triu(rng.random((N, N)) < P, 1); A = (A | A.T).astype(np.uint8)
    return A


def connected_pairs(A):
    N = A.shape[0]; seen = np.zeros(N, bool); tot = 0
    for v in range(N):
        if seen[v]: continue
        comp = [v]; seen[v] = True; k = 0
        while k < len(comp):
            u = comp[k]; k += 1
            for w in np.nonzero(A[u])[0]:
                if not seen[w]: seen[w] = True; comp.append(int(w))
        tot += len(comp) * (len(comp) - 1) // 2
    return tot


def envelope(points):
    env = []
    for pc, s in sorted(set((int(a), float(b)) for a, b in points), key=lambda t: (t[1], t[0])):
        if not env or pc < env[-1][0]: env.append((pc, s))
    return sorted(env)


def cmd_hosts(a):
    hs = host_specs(a.smoke); json.dump(hs, open(os.path.join(a.res, "big_hosts.json"), "w"), indent=1)
    for h in hs:
        A = adjacency(h); print(h["id"], h["kind"], h.get("label", ""), h["N"], h["p_in"], h["p_out"], "edges", int(A.sum() // 2), flush=True)


def cmd_solve(a):
    from stealthsolve import ftable, frontier
    hs = json.load(open(os.path.join(a.res, "big_hosts.json")))
    for i in a.ids:
        h = hs[i]; A = adjacency(h); N = h["N"]; M = N * (N - 1) // 2; F = ftable("lin", N)
        rng = np.random.default_rng(h["seed"] + 7); t0 = time.time()
        phis = sorted(set(int(round(x)) for x in np.linspace(0, M, a.G)))
        cbar = max(F[min(int(round((A.astype(int) @ A.astype(int)).sum() / (N * (N - 1)))), N)], 1.0)
        lams = list(np.exp(np.linspace(np.log(1e-3 / cbar), np.log(1e3 / cbar), a.L)))
        env, pen, con = frontier(A, F, phis, lams, rng, ils_rounds=a.ils)
        out = dict(id=i, secs=time.time() - t0, pen=[(int(p[0]), float(p[1])) for p in pen],
                   con=[(int(c[0]), float(c[1])) for c in con])
        json.dump(out, open(os.path.join(a.res, f"big_ref_{i}.json"), "w"))
        print(i, f"{out['secs']:.0f}s", len(env), flush=True)


def sample(net, mode, A, G, S, chunk, dev, cmax=1.0):
    from tenv import ftab, susp_pc, ref_susp
    from objectives import value
    N = A.shape[0]; M = N * (N - 1) / 2; F = ftab("lin", N, dev)
    At1 = torch.tensor(A, dtype=torch.float32, device=dev)[None]
    smax = float(ref_susp(At1, F)[0]); sel, allp = [], []
    cs = torch.linspace(0, cmax, G, device=dev)          # round 7: cmax < 1 puts the budgets on the front's PC range
    for i in range(0, G, chunk):
        c = cs[i:i + chunk].repeat_interleave(S); B = len(c); At = At1.expand(B, N, N).contiguous()
        with torch.no_grad():
            lab = torch.distributions.Categorical(logits=net(At, c)).sample()
            s, pc = susp_pc(At, lab, F)
            v = value("bud" if mode == "pen" else mode, c, s / smax, pc / M).view(-1, S); idx = v.argmin(1)
        s = s.view(-1, S).cpu().numpy(); pc = pc.view(-1, S).cpu().numpy(); idx = idx.cpu().numpy()
        sel += [(int(round(pc[g, idx[g]])), float(s[g, idx[g]])) for g in range(len(idx))]
        allp += [(int(round(x)), float(y)) for x, y in zip(pc.ravel(), s.ravel())]
    return sel, envelope(allp)


def cmd_policy(a):
    from model import build
    from evaluate2 import net_name
    torch.set_num_threads(a.threads); torch.manual_seed(1)
    hs = json.load(open(os.path.join(a.res, "big_hosts.json")))
    nets = {}
    for p in a.ckpts:
        ck = torch.load(p, map_location=a.device); net = build(ck["args"]).to(a.device); net.load_state_dict(ck["state"]); net.eval()
        nets[net_name(ck["args"])] = (net, ck["args"]["mode"])
    for i in a.ids:
        h = hs[i]; A = adjacency(h); N = h["N"]; out = dict(id=i, nets={}); t0 = time.time()
        S = a.S if N <= 100 else max(a.S // 2, 8)
        for name, (net, mode) in nets.items():
            sel, arch = sample(net, mode, A, a.G, S, a.chunk, a.device)
            out["nets"][name] = dict(sel=sel, arch=arch)
        json.dump(out, open(os.path.join(a.res, f"big_pol_{a.tag}_{i}.json"), "w"))
        print(i, N, f"{time.time() - t0:.0f}s", flush=True)


def cmd_score(a):
    from kn_dp import classify
    from evaluate2 import score
    hs = json.load(open(os.path.join(a.res, "big_hosts.json"))); rows = []
    for h in hs:
        i = h["id"]; rf = os.path.join(a.res, f"big_ref_{i}.json")
        pols = sorted(glob.glob(os.path.join(a.res, f"big_pol_*_{i}.json")))
        if not os.path.exists(rf) and not pols: continue
        A = adjacency(h); N = h["N"]; M = N * (N - 1) // 2
        Ai = A.astype(np.int64); C = Ai @ Ai; smax = float((C[np.triu_indices(N, 1)]).sum())   # all host edges red
        top = connected_pairs(A)                    # PC of the empty attack (= M when the host is connected)
        pts = [(0, smax), (top, 0.0)]               # all host edges red; nothing red
        ref = json.load(open(rf)) if os.path.exists(rf) else dict(pen=[], con=[])
        pts += [tuple(x) for x in ref["pen"]] + [tuple(x) for x in ref["con"]]
        found = {}
        for pf in pols:
            for name, d in json.load(open(pf))["nets"].items():
                found[name] = d; pts += [tuple(x) for x in d["arch"]] + [tuple(x) for x in d["sel"]]
        par = envelope(pts); sup, ext = classify([(int(x), int(round(y))) for x, y in par])
        row = dict(id=i, kind=h["kind"], label=h.get("label", ""), N=N, p_in=h["p_in"], p_out=h["p_out"],
                   n_ref=len(par), uns_share=float(1 - sup.mean()))
        row["oracle_ws"] = score(par, sup, [p for p, ok in zip(par, sup) if ok], M, smax)
        row["oracle_ext"] = score(par, sup, [p for p, ok in zip(par, ext) if ok], M, smax)
        if ref["pen"]:
            row["solver_pen"] = score(par, sup, envelope(ref["pen"] + [(0, smax), (top, 0.0)]), M, smax)
            row["solver_all"] = score(par, sup, envelope(ref["pen"] + ref["con"] + [(0, smax), (top, 0.0)]), M, smax)
        for name, d in found.items():
            row[name + "_sel"] = score(par, sup, [tuple(x) for x in d["sel"]], M, smax)
            row[name + "_arch"] = score(par, sup, [tuple(x) for x in d["arch"]], M, smax)
        rows.append(row)
        print(i, h["kind"], h.get("label", ""), N, "ref", len(par), f"uns {row['uns_share']:.2f}",
              "sweep worst st/dm", round(row["oracle_ws"]["st_max"], 3), round(row["oracle_ws"]["dm_max"], 3), flush=True)
    json.dump(rows, open(os.path.join(a.res, "big_scores.json"), "w"))


if __name__ == "__main__":
    import sys; sys.path.insert(0, HERE)
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("hosts", "solve", "policy", "score"):
        q = sp.add_parser(nm); q.add_argument("--res", default=os.path.join("..", "results")); q.add_argument("--smoke", action="store_true")
        if nm in ("solve", "policy"): q.add_argument("--ids", type=int, nargs="+", required=True)
        if nm == "solve":
            q.add_argument("--G", type=int, default=41); q.add_argument("--L", type=int, default=20); q.add_argument("--ils", type=int, default=4)
        if nm == "policy":
            q.add_argument("--ckpts", nargs="+", required=True); q.add_argument("--tag", required=True); q.add_argument("--G", type=int, default=41)
            q.add_argument("--S", type=int, default=64); q.add_argument("--chunk", type=int, default=4); q.add_argument("--device", default="cpu")
            q.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.res, exist_ok=True)
    dict(hosts=cmd_hosts, solve=cmd_solve, policy=cmd_policy, score=cmd_score)[a.cmd](a)
