"""Transfer test: graph policies trained on G(N,p) with N <= 14, evaluated on the complete host K_N (N = 20..200)
against the EXACT f = k front from the block-size DP (kn_dp.py). Same metrics as evaluate2.py.
Caveat: a policy with K block labels cannot output more than K blocks on K_N (blocks are cliques). Round 1 used
K = 16; round 2 adds K = 256 policies (names like penK256_s0), which removes the cap for N <= 200.
Round 4 (design4A.md): 'oracle_ext' scores the one-answer-per-price lambda-sweep (extreme points only) next to the
tie-counting 'oracle_ws' (every supported point); --size_cap clamps the size input N/32 at test time (item 6), and
the net names then end in '-cap'."""
import sys, json, glob, argparse, numpy as np, torch
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py
from model import Attacker, build
from tenv import ftab, susp_pc
from objectives import value
from evaluate import envelope
from evaluate2 import score, summarise, net_name
from kn_dp import kn_best_dp, pareto, classify


def answers(net, mode, N, F, G, S, chunk, dev="cpu"):
    M = N * (N - 1) / 2; A1 = torch.ones(N, N, device=dev) - torch.eye(N, device=dev)
    smax = N * (N - 1) * (N - 2) / 2.0           # all edges red: every pair has codegree N-2 -> C(N,2)*(N-2)
    sel, allp = [], []
    cs = torch.linspace(0, 1, G, device=dev)
    for i in range(0, G, chunk):
        c = cs[i:i + chunk].repeat_interleave(S); B = len(c)
        with torch.no_grad():
            lab = torch.distributions.Categorical(logits=net(A1[None].expand(B, N, N).contiguous(), c)).sample()
            s, pc = susp_pc(A1[None].expand(B, N, N).contiguous(), lab, F)
            v = value("bud" if mode == "pen" else mode, c, s / smax, pc / M).view(-1, S); idx = v.argmin(1)
        s = s.view(-1, S).cpu().numpy(); pc = pc.view(-1, S).cpu().numpy(); idx = idx.cpu().numpy()
        sel += [(int(round(pc[g, idx[g]])), float(s[g, idx[g]])) for g in range(len(idx))]
        allp += [(int(round(a)), float(b)) for a, b in zip(pc.ravel(), s.ravel())]
    return sel, allp, smax


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--Ns", default="20,40,80,120,200"); ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--device", default="cpu"); ap.add_argument("--out", default="kn_transfer.json")
    ap.add_argument("--size_cap", type=float, default=0.0, help="round 4: clamp the size input N/32 at this value (0 = off)"); a = ap.parse_args()
    Ns = [int(x) for x in a.Ns.split(",")]; ckpts = a.ckpts
    torch.set_num_threads(a.threads); torch.manual_seed(1)
    nets = {}
    for p in ckpts:
        ck = torch.load(p, map_location=a.device); net = build(ck["args"]).to(a.device); net.load_state_dict(ck["state"]); net.eval()
        if a.size_cap > 0: net.size_cap = a.size_cap
        nets[net_name(ck["args"]) .replace("_s", "-cap_s", 1) if a.size_cap > 0 else net_name(ck["args"])] = (net, ck["args"]["mode"])
        assert ck["args"].get("f", "lin") == "lin", "K_N exact fronts are for f = k only"
    rows = []
    for N in Ns:
        best = kn_best_dp(N); par = pareto(best); sup, ext = classify(par); M = N * (N - 1) // 2
        F = ftab("lin", N, a.device); row = dict(N=N)
        row["oracle_ws"] = score(par, sup, [p for p, ok in zip(par, sup) if ok], M, float(par[0][1]))
        row["oracle_ext"] = score(par, sup, [p for p, ok in zip(par, ext) if ok], M, float(par[0][1]))
        for name, (net, mode) in nets.items():
            sel, allp, smax = answers(net, mode, N, F, 41, 32 if N > 100 else 64, 4, a.device)
            assert abs(smax - par[0][1]) < 1e-6
            row[name + "_sel"] = score(par, sup, sel, M, smax); row[name + "_arch"] = score(par, sup, envelope(allp), M, smax)
        rows.append(row)
        print(N, {k: (round(v["hit_sup"] / max(v["n"] - v["n_uns"], 1), 2), round(v["hit_uns"] / max(v["n_uns"], 1), 3),
                      round(v["hv_ratio"], 3), round(v["st_mean"], 3), round(v["st_max"], 3)) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
