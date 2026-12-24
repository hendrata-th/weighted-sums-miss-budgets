"""Evaluate trained attackers (and baselines) against exact frontiers.
  python evaluate.py --test testset.json --f lin --ckpts ckpt_ws_lin.pt ckpt_tch_lin.pt ckpt_bud_lin.pt --out eval_lin.json
For each host and method: G conditions x S samples. 'selected' = the best sample under each condition's own
objective (what the policy answers when asked for that point); 'envelope' = Pareto envelope of all samples."""
import argparse, json, numpy as np, torch
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py
from model import Attacker
from tenv import ftab, susp_pc, ref_susp
from objectives import value
from common import staircase_hv, recall

def envelope(points):
    env = []
    for pc, s in sorted(set(points), key=lambda t: (t[1], t[0])):
        if not env or pc < env[-1][0]: env.append((pc, s))
    return env

def run_policy(net, mode, A, F, G, S, dev):
    N = A.shape[0]; M = N * (N - 1) / 2
    At = torch.tensor(A, dtype=torch.float32, device=dev)[None].repeat(G * S, 1, 1)
    c = torch.linspace(0, 1, G, device=dev).repeat_interleave(S)
    with torch.no_grad():
        lab = torch.distributions.Categorical(logits=net(At, c)).sample()
        s, pc = susp_pc(At, lab, F); sn = s / ref_susp(At, F); pn = pc / M
        v = value("bud" if mode == "pen" else mode, c, sn, pn).view(G, S); idx = v.argmin(1)
    s = s.view(G, S).cpu().numpy(); pc = pc.view(G, S).cpu().numpy(); idx = idx.cpu().numpy()
    sel = [(int(round(pc[g, idx[g]])), float(s[g, idx[g]])) for g in range(G)]
    allp = [(int(round(a)), float(b)) for a, b in zip(pc.ravel(), s.ravel())]
    return sel, allp

def run_random(A, F, n, K, rng, dev):
    N = A.shape[0]
    At = torch.tensor(A, dtype=torch.float32, device=dev)[None].repeat(n, 1, 1)
    k = torch.tensor(rng.integers(2, K + 1, n), device=dev)
    lab = (torch.rand(n, N, device=dev) * k[:, None]).long()
    s, pc = susp_pc(At, lab, F)
    return [(int(round(a)), float(b)) for a, b in zip(pc.tolist(), s.tolist())]

def run_solver(A, f, G, seed):
    from stealthsolve import ftable, frontier
    N = A.shape[0]; M = N * (N - 1) // 2; F = ftable(f, N); rng = np.random.default_rng(seed)
    phis = sorted(set(int(round(x)) for x in np.linspace(0, M, G)))
    cbar = max(F[min(int(round((A.astype(int) @ A.astype(int)).sum() / (N * (N - 1)))), N)], 1.0)
    lams = list(np.exp(np.linspace(np.log(1e-3 / cbar), np.log(1e3 / cbar), 20)))
    env, _, _ = frontier(A.astype(np.uint8), F, phis, lams, rng, ils_rounds=4)
    return [(int(pc), float(s)) for pc, s, _ in env]

def score(par, sup, found, M, smax):
    par = [tuple(x) for x in par]; sup = np.array(sup, bool)
    hit = recall(par, found)
    ref = (M + 1, smax + 1)
    return dict(n=len(par), n_uns=int((~sup).sum()), hit_sup=int((hit & sup).sum()), hit_uns=int((hit & ~sup).sum()),
                hv_ratio=staircase_hv(found, *ref) / staircase_hv(par, *ref))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=os.path.join(repo_paths.DATA, "graph", "testset.json")); ap.add_argument("--f", default="lin")
    ap.add_argument("--ckpts", nargs="*", default=[]); ap.add_argument("--G", type=int, default=41); ap.add_argument("--S", type=int, default=128)
    ap.add_argument("--solver", action="store_true"); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    torch.manual_seed(1); rng = np.random.default_rng(1)
    nets = {}
    for p in a.ckpts:
        ck = torch.load(p, map_location=a.device); net = Attacker(K=ck["args"]["K"]).to(a.device)
        net.load_state_dict(ck["state"]); net.eval(); nets[ck["args"]["mode"]] = (net, ck["args"]["K"])
    rows = []
    for hi, h in enumerate(json.load(open(a.test))):
        A = np.array(h["A"], np.uint8); N = A.shape[0]; M = N * (N - 1) // 2
        fr = h["fr"][a.f]; par, sup = fr["pareto"], fr["supported"]
        F = ftab(a.f, N, a.device); smax = float(ref_susp(torch.tensor(A, dtype=torch.float32)[None], ftab(a.f, N))[0])
        row = dict(host=hi, N=N, p=h["p"])
        row["oracle_ws"] = score(par, sup, [tuple(x) for x, ok in zip(par, sup) if ok], M, smax)
        for mode, (net, K) in nets.items():
            sel, allp = run_policy(net, mode, A, F, a.G, a.S, a.device)
            row[mode] = score(par, sup, sel, M, smax); row[mode + "_env"] = score(par, sup, envelope(allp), M, smax)
        row["random_env"] = score(par, sup, envelope(run_random(A, F, a.G * a.S, 16, rng, a.device)), M, smax)
        if a.solver: row["solver"] = score(par, sup, run_solver(A, a.f, a.G, hi), M, smax)
        rows.append(row); print(hi, N, h["p"], {k: (v["hit_sup"], v["hit_uns"], round(v["hv_ratio"], 3)) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    summ = {}
    for k in keys:
        n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
        summ[k] = dict(sup_recall=sum(r[k]["hit_sup"] for r in rows) / (n - nu), uns_recall=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1),
                       hv_ratio_mean=float(np.mean([r[k]["hv_ratio"] for r in rows])), n_pareto=n, n_uns=nu)
    print(json.dumps(summ, indent=1))
    json.dump(dict(rows=rows, summary=summ, args=vars(a)), open(a.out, "w"))

if __name__ == "__main__": main()
