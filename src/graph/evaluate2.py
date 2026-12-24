"""Beam/archive vs budget test on the stealth-damage problem (27 Nov 2026).
For every checkpoint: 'sel' = best sample per condition under its own objective (what the policy answers);
'arch' = Pareto envelope of ALL G*S samples (the analogue of keeping every beam in Charkhgard et al. 2025).
Metrics per host: recall of supported / unsupported exact Pareto points, normalised hypervolume ratio, and
per-budget regret under two hard budgets:
  stealth budget b (Susp <= b): regret = (best PC found - optimal PC) / C(N,2)
  damage target phi (PC <= phi): regret = (best Susp found - optimal Susp) / Susp_max
evaluated at every exact Pareto breakpoint (where the step functions change). Infeasible answers (nothing
found within the budget) count as the worst value (C(N,2) or Susp_max).
Round 2 (design2A.md) adds: *_fail = number of budgets with no feasible answer; *_feas_max = worst regret over
feasible budgets only; *_anc_* = regret after adding the front's two lexicographic endpoints to the answers.
  python evaluate2.py --f lin --ckpts ckpt/*_lin_s*.pt --out ev_lin.json"""
import argparse, json, numpy as np, torch
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py
from model import Attacker, build
from tenv import ftab, ref_susp
from common import staircase_hv, recall
from evaluate import envelope, run_policy


def budget_regret(par, found, M, smax):
    """par, found: lists of (pc, susp). Returns per-breakpoint regrets (st, dm) and feasibility masks (st_ok, dm_ok).
    An infeasible budget (nothing found within it) is charged the worst value (C(N,2) or Susp_max), as in round 1."""
    F = np.array(found, float) if len(found) else np.zeros((0, 2))
    st, dm, sok, dok = [], [], [], []
    for pc, s in par:
        # stealth budget b = s (this Pareto point's suspicion): optimal PC is pc
        ok = F[:, 1] <= s + 1e-9 if len(F) else np.zeros(0, bool)
        best = F[ok, 0].min() if ok.any() else M
        st.append((best - pc) / M); sok.append(bool(ok.any()))
        # damage target phi = pc: optimal Susp is s
        ok = F[:, 0] <= pc if len(F) else np.zeros(0, bool)
        best = F[ok, 1].min() if ok.any() else smax
        dm.append((best - s) / smax); dok.append(bool(ok.any()))
    return np.array(st), np.array(dm), np.array(sok), np.array(dok)


def endpoints(par):
    """The two lexicographic optima of the exact front: min PC (ties: min Susp) and min Susp (ties: min PC).
    Round 2 'anchored' scores add these two points to every method's answers (two single-objective solves)."""
    return [min(par, key=lambda t: (t[0], t[1])), min(par, key=lambda t: (t[1], t[0]))]


def score(par, sup, found, M, smax):
    par = [tuple(x) for x in par]; sup = np.array(sup, bool)
    hit = recall(par, found)
    ref = (M + 1, smax + 1)
    st, dm, sok, dok = budget_regret(par, found, M, smax)
    sta, dma, _, _ = budget_regret(par, list(found) + endpoints(par), M, smax)
    return dict(n=len(par), n_uns=int((~sup).sum()), hit_sup=int((hit & sup).sum()), hit_uns=int((hit & ~sup).sum()),
                hv_ratio=staircase_hv(found, *ref) / staircase_hv(par, *ref),
                st_mean=float(st.mean()), st_max=float(st.max()), dm_mean=float(dm.mean()), dm_max=float(dm.max()),
                st_uns_mean=float(st[~sup].mean()) if (~sup).any() else 0.0,
                dm_uns_mean=float(dm[~sup].mean()) if (~sup).any() else 0.0,
                # round 2: budgets with no feasible answer, worst regret over feasible budgets only, anchored regret
                st_fail=int((~sok).sum()), dm_fail=int((~dok).sum()),
                st_feas_max=float(st[sok].max()) if sok.any() else 1.0, dm_feas_max=float(dm[dok].max()) if dok.any() else 1.0,
                st_anc_mean=float(sta.mean()), st_anc_max=float(sta.max()), dm_anc_mean=float(dma.mean()), dm_anc_max=float(dma.max()))


def summarise(rows, k):
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(sup_recall=sum(r[k]["hit_sup"] for r in rows) / (n - nu), uns_recall=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1))
    for m in rows[0][k]:
        if m in ("n", "n_uns", "hit_sup", "hit_uns"): continue
        out[m] = float(np.sum([r[k][m] for r in rows])) if m.endswith("_fail") else float(np.mean([r[k][m] for r in rows]))
    return out


def net_name(args):
    """Checkpoint key: mode, plus the label count when it is not the round-1 default of 16 (e.g. penK256_s0).
    Round 3 checkpoints carry an arm and a training step: <arm>-<mode>-t<step>_s<seed>, e.g. big-pen-t4000_s0."""
    if "tstep" in args:
        return f'{args.get("arm", "big")}-{args["mode"]}-t{args["tstep"]}_s{args.get("seed", 0)}'
    K = args.get("K", 16)
    return f'{args["mode"]}{"" if K == 16 else "K%d" % K}_s{args.get("seed", 0)}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=os.path.join(repo_paths.DATA, "graph", "testset.json")); ap.add_argument("--f", default="lin")
    ap.add_argument("--ckpts", nargs="*", default=[]); ap.add_argument("--G", type=int, default=79); ap.add_argument("--S", type=int, default=128)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--device", default="cpu"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(1)
    nets = {}
    for p in a.ckpts:
        ck = torch.load(p, map_location=a.device); net = build(ck["args"]).to(a.device)
        net.load_state_dict(ck["state"]); net.eval()
        nets[net_name(ck["args"])] = (net, ck["args"]["mode"])
    hosts = json.load(open(a.test)); rows = []
    for hi, h in enumerate(hosts):
        A = np.array(h["A"], np.uint8); N = A.shape[0]; M = N * (N - 1) // 2
        fr = h["fr"][a.f]; par, sup = fr["pareto"], fr["supported"]
        F = ftab(a.f, N, a.device); smax = float(ref_susp(torch.tensor(A, dtype=torch.float32, device=a.device)[None], F)[0])
        row = dict(host=hi, N=N, p=h["p"])
        row["oracle_ws"] = score(par, sup, [tuple(x) for x, ok in zip(par, sup) if ok], M, smax)
        for name, (net, mode) in nets.items():
            sel, allp = run_policy(net, mode, A, F, a.G, a.S, a.device)
            row[name + "_sel"] = score(par, sup, sel, M, smax)
            row[name + "_arch"] = score(par, sup, envelope(allp), M, smax)
        rows.append(row); print(hi, flush=True)
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    summ = {k: summarise(rows, k) for k in keys}
    for k, v in summ.items():
        print(f"{k:16s} sup {v['sup_recall']:.2f} uns {v['uns_recall']:.2f} hv {v['hv_ratio']:.3f} "
              f"stealth-regret mean {v['st_mean']:.3f} max {v['st_max']:.3f} anchored max {v['st_anc_max']:.3f} | "
              f"damage-regret mean {v['dm_mean']:.3f} max {v['dm_max']:.3f} anchored max {v['dm_anc_max']:.3f} | fails {v['st_fail']:.0f}/{v['dm_fail']:.0f}")
    json.dump(dict(rows=rows, summary=summ, args=vars(a)), open(a.out, "w"))


if __name__ == "__main__":
    main()
