"""Round 3, published-model arm (design3A.md): PMOCO (Lin et al., ICLR 2022; github.com/Xi-L/PMOCO, MIT licence,
commit 8e734c8) on its own bi-objective knapsack benchmark (n = 50 items, weights and both values U[0,1], capacity 12.5).

We start every run from the official pretrained KP50 checkpoint (pmoco_kp50_pretrained.pt: their Tchebycheff
training, epoch 29, 164,115 Adam steps) and fine-tune it for the same number of steps under four conditionings:
  tch : PMOCO's own loss, unchanged: maximise min_i pref_i * z_i, pref = normalised U[0,1]^2 (the control: same extra
        compute, same objective as published)
  tchI: Tchebycheff to the ideal point: maximise -max(c (1 - z1/U1), (1-c)(1 - z2/U2)) + 1e-3 (z1/U1 + z2/U2), with U_i
        the LP (fractional-knapsack) bound of objective i; hypernetwork input (c, 1 - c), c ~ U[0, 1]
  bud : budget conditioning: maximise z1 subject to z2 >= c * U2; an infeasible rollout scores -1 - 10 * violation,
        below every feasible one (as in kp/kp_learn.py); hypernetwork input (c, 1 - c)
  pen : as bud with the adaptive clamped exact penalty z1/sum(v1) - nu(c) * violation (one nu per condition bin)
The network, its hypernetwork and the POMO rollout (50 sampled rollouts per instance, one condition per batch of 64
instances) are PMOCO's. The only training change for every mode, the control included, is that the advantage
(reward minus the mean over the 50 rollouts) is also divided by its standard deviation, because the budget reward
jumps by about 1 at the feasibility boundary.

Evaluation: 40 fixed instances with exact Pareto fronts (kp50_fronts.json, made by kp_exact.py), 101 conditions
(PMOCO's default). 'greedy' = PMOCO's own test protocol (argmax decoding, one answer per condition). 'sampled' = 50
sampled rollouts per condition; 'sel' picks one per condition by the mode's own rule, 'arch' keeps the Pareto
envelope of everything. Scores: kp/kp_learn.metrics (unsupported recall, per-budget regret incl. anchored, failures).
  python pmoco_budget.py train --mode bud --seed 0 --steps 15000 --ckpt_at 5000 --device cuda:0 --out ../ckpt/p_bud_s0.pt
  python pmoco_budget.py eval --ckpts ../ckpt/p_*_t*.pt --device cuda:0 --out ../results/ev_pmoco.json

Round 4 (design4A.md, item 1) adds --init scratch (PMOCO's network from a random initialisation instead of the published
checkpoint) and --name (the label in result keys: 'ft' = fine-tune as in round 3, 'ftL' = long fine-tune, 'sc' = from
scratch), and 'oracle_ext' (item 5: the one-answer-per-price lambda-sweep, extreme points only) in eval.
  python pmoco_budget.py train --mode bud --init scratch --name sc --seed 0 --steps 160000 --ckpt_at 40000,80000 --out ../ckpt/psc_bud_s0.pt

Round 5 (design5A.md) adds the budget RANGE (see kp/kp_learn.py budget_range): --brange front (train, bud/pen) sets the
budget to z2 >= lo + c (hi - lo) from two LP solves instead of z2 >= c * U2; the hypernetwork still receives (c, 1 - c).
Names get 'R' after the mode (budR-sc-t160000_s0). eval --remap also scores every unit-trained bud/pen checkpoint
with budgets spread over that range (the hypernetwork then receives the budget fraction); names get '+R' (bud+R-sc-...).
  python pmoco_budget.py train --mode bud --brange front --init scratch --name sc --seed 0 --steps 160000 --out ../ckpt/pR_sc_bud_s0.pt"""
import argparse, json, os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "kp"))
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); import repo_paths   # src/repo_paths.py
KDATA = os.path.join(repo_paths.DATA, "kp")
from MOKPModel import KPModel
from kp_learn import lp_bound, metrics, supported, extreme, budget_range

MP = dict(embedding_dim=128, sqrt_embedding_dim=128 ** 0.5, encoder_layer_num=6, qkv_dim=16, head_num=8,
          logit_clipping=10, ff_hidden_dim=512, eval_type='argmax')
N_ITEMS, CAP = 50, 12.5


class Model(KPModel):
    """PMOCO's KPModel with a device-safe pre_forward (the original builds a CPU numpy buffer)."""
    def pre_forward_dev(self, problems):
        B, n, _ = problems.shape
        enc = self.encoder(problems)
        self.encoded_nodes = enc; self.encoded_graph = enc.mean(dim=1, keepdim=True)
        self.decoder.set_kv(enc)


def load(path, dev):
    m = Model(**MP).to(dev); ck = torch.load(path, map_location=dev)
    m.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck["state"]); return m, ck


def rollout(model, problems, pref, P, sample):
    """PMOCO's knapsack rollout (KPEnv semantics) with explicit devices. problems: (B, n, 3) = (weight, v1, v2).
    Returns taken (B, P, n) bool, z (B, P, 2) float, sum of log-probs (B, P)."""
    B, n, _ = problems.shape; dev = problems.device
    model.decoder.assign(pref); model.pre_forward_dev(problems)
    w = problems[:, :, 0]; cap = torch.full((B, P), CAP, device=dev)
    taken = torch.zeros(B, P, n, dtype=torch.bool, device=dev); lp = torch.zeros(B, P, device=dev)
    finished = torch.zeros(B, P, dtype=torch.bool, device=dev)
    mask = torch.zeros(B, P, n, device=dev)
    for _ in range(n):
        probs = model.decoder(model.encoded_graph, capacity=cap, ninf_mask=mask)           # (B, P, n)
        if sample:
            a = probs.reshape(B * P, n).multinomial(1).reshape(B, P)
        else:
            a = probs.argmax(2)
        p = probs.gather(2, a[:, :, None])[:, :, 0]
        live = ~finished
        lp = lp + torch.where(live, p.clamp(min=1e-30).log(), torch.zeros_like(p))
        sel = torch.nn.functional.one_hot(a, n).bool() & live[:, :, None]
        taken = taken | sel; cap = cap - (w[:, None, :] * sel).sum(2)
        unfit = (cap[:, :, None] - w[:, None, :]) < 0
        full = taken | unfit; finished = full.all(2)
        mask = torch.where(full, torch.full_like(mask, -np.inf), torch.zeros_like(mask))
        mask[finished] = 0.0
        if finished.all(): break
    z = torch.stack([(problems[:, None, :, 1] * taken).sum(2), (problems[:, None, :, 2] * taken).sum(2)], -1)
    return taken, z, lp


def mode_reward(mode, c, pref, z, V, U, nu=None, cb=None):
    """z: (B, P, 2); V: (B, 2) sums of values; U: (B, 2) LP bounds. Higher is better.
    cb (round 5): budget fraction per instance, shape (B,) (budget z2 >= cb * U2); default c for every instance."""
    if mode == "tch":                                       # PMOCO: maximise min_i pref_i z_i (reference 0)
        return (pref[None, None, :] * z).min(2).values
    a = z[..., 0] / U[:, None, 0]; b = z[..., 1] / U[:, None, 1]
    if mode == "tchI":
        return -torch.maximum(c * (1 - a), (1 - c) * (1 - b)) + 1e-3 * (a + b)
    a1 = z[..., 0] / V[:, None, 0]; b1 = z[..., 1] / V[:, None, 1]
    cbv = (c if cb is None else cb) * torch.ones(U.shape[0], device=U.device)
    viol = (cbv[:, None] * U[:, None, 1] / V[:, None, 1] - b1).clamp(min=0)
    if mode == "bud":
        return torch.where(viol > 1e-9, -1.0 - 10 * viol, a1)
    if mode == "pen":
        return a1 - nu * viol
    raise ValueError(mode)


def bounds(problems):
    w, v1, v2 = problems[:, :, 0], problems[:, :, 1], problems[:, :, 2]
    W = torch.full((problems.shape[0],), CAP, device=problems.device)
    return torch.stack([lp_bound(v1, w, W), lp_bound(v2, w, W)], 1), torch.stack([v1.sum(1), v2.sum(1)], 1)


def train(a):
    dev = a.device; torch.manual_seed(a.seed)
    if a.init == "scratch":
        model = Model(**MP).to(dev)                     # PMOCO's network, random initialisation (round 4)
    else:
        model, _ = load(repo_paths.PMOCO_KP50, dev)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-6)
    NB = 20; nu = torch.full((NB,), 2.0, device=dev); at = sorted(set([int(x) for x in a.ckpt_at.split(",") if x] + [a.steps]))
    stem = a.out[:-3] if a.out.endswith(".pt") else a.out; log = []; t0 = time.time()
    for step in range(1, a.steps + 1):
        problems = torch.rand(a.B, N_ITEMS, 3, device=dev)
        if a.mode == "tch":
            pref = torch.rand(2, device=dev); pref = pref / pref.sum(); c = pref[0]
        else:
            c = torch.rand((), device=dev); pref = torch.stack([c, 1 - c])
        U, V = bounds(problems); cb = None
        if a.brange == "front" and a.mode in ("bud", "pen"):
            lo, hi = budget_range(problems[:, :, 1], problems[:, :, 2], problems[:, :, 0], torch.full((a.B,), CAP, device=dev))
            cb = (lo + c * (hi - lo)) / U[:, 1]
        taken, z, lp = rollout(model, problems, pref, N_ITEMS, sample=True)
        with torch.no_grad():
            k = min(int(c * NB), NB - 1)
            r = mode_reward(a.mode, c, pref, z, V, U, nu[k], cb=cb)
            if a.mode == "pen":
                cbv = (c if cb is None else cb) * torch.ones(a.B, device=dev)
                b1 = z[..., 1] / V[:, None, 1]; viol = (cbv[:, None] * U[:, None, 1] / V[:, None, 1] - b1).clamp(min=0)
                best = r.argmax(1); feas = (viol.gather(1, best[:, None])[:, 0] <= 1e-9).float().mean()
                nu[k] = (nu[k] * (1.10 if feas < 0.95 else 0.97)).clamp(0.1, 1e4)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
        loss = -(adv * lp).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                Z = z.cpu().numpy().round(6); distinct = float(np.mean([len(set(map(tuple, Z[b]))) for b in range(Z.shape[0])]) / N_ITEMS)
            rec = dict(step=step, c=float(c), mean_r=float(r.mean()), best_r=float(r.max(1).values.mean()), distinct=distinct, secs=time.time() - t0)
            log.append(rec); print(json.dumps(rec), flush=True)
        if step in at:
            torch.save(dict(state=model.state_dict(), args=vars(a) | dict(tstep=step), log=log), f"{stem}_t{step}.pt")


def make_fronts(a):
    """Exact fronts for the evaluation instances (float32 data, stored exactly)."""
    from kp_exact import kp_front
    g = torch.Generator().manual_seed(4242); out = []
    for i in range(a.inst):
        X = torch.rand(N_ITEMS, 3, generator=g).numpy().astype(np.float64)
        Pm, _ = kp_front(X[:, 0], X[:, 1], X[:, 2], CAP)
        sup = supported(np.array(Pm)); par = [(-x, -y) for x, y in Pm]
        out.append(dict(X=X.tolist(), pareto=par, supported=sup.tolist())); print(i, len(par), int((~sup).sum()), flush=True)
    json.dump(out, open(a.out, "w"))


def evaluate(a):
    dev = a.device; torch.manual_seed(1)
    inst = json.load(open(os.path.join(KDATA, a.fronts)))[:a.inst]
    nets = {"orig": (load(repo_paths.PMOCO_KP50, dev)[0], "tch")} if a.orig else {}
    nets = {k: (m, md, "unit") for k, (m, md) in nets.items()}
    for p in a.ckpts:
        m, ck = load(p, dev); ar = ck["args"]; br = ar.get("brange", "unit") if ar["mode"] in ("bud", "pen") else "unit"
        tail = f'-{ar.get("name", "ft")}-t{ar["tstep"]}_s{ar["seed"]}'
        nets[ar["mode"] + ("R" if br == "front" else "") + tail] = (m, ar["mode"], br)
        if br == "unit" and ar["mode"] in ("bud", "pen") and a.remap: nets[ar["mode"] + "+R" + tail] = (m, ar["mode"], "remap")
    rows = []
    for i, h in enumerate(inst):
        X = np.array(h["X"]); par = [tuple(x) for x in h["pareto"]]; sup = np.array(h["supported"], bool)
        prob = torch.tensor(X, dtype=torch.float32, device=dev)[None]; U, V = bounds(prob)
        lo, hi = budget_range(prob[:, :, 1], prob[:, :, 2], prob[:, :, 0], torch.full((1,), CAP, device=dev))
        ext = extreme(np.array([(-x, -y) for x, y in par]))
        row = dict(i=i, oracle_ws=metrics(par, sup, [p for p, s in zip(par, sup) if s]),
                   oracle_ext=metrics(par, sup, [p for p, e in zip(par, ext) if e]))
        for name, (m, mode, kind) in nets.items():
            m.eval(); g_ans, s_sel, s_all = [], [], []
            for j in range(a.G):
                t = j / (a.G - 1)
                if mode == "tch": pref = torch.tensor([1 - t, t], device=dev); c = pref[0]
                else: c = torch.tensor(t, device=dev); pref = torch.stack([c, 1 - c])
                if kind != "unit":                      # round 5: budget spread over [lo, hi]
                    c = ((lo + t * (hi - lo)) / U[:, 1])[0]
                    if kind == "remap": pref = torch.stack([c, 1 - c])
                with torch.no_grad():
                    tk, _, _ = rollout(m, prob, pref, 1, sample=False)
                    ts, zs, _ = rollout(m, prob.expand(a.S // N_ITEMS or 1, -1, -1).contiguous(), pref, N_ITEMS, sample=True)
                    zs = zs.reshape(1, -1, 2); ts = ts.reshape(1, -1, N_ITEMS)
                    r = mode_reward("bud" if mode == "pen" else mode, c, pref, zs, V, U)[0]
                Tg = tk[0, 0].cpu().numpy(); g_ans.append((float(X[Tg, 1].sum()), float(X[Tg, 2].sum())))
                T = ts[0].cpu().numpy(); Z = [(float(X[x, 1].sum()), float(X[x, 2].sum())) for x in T]
                s_sel.append(Z[int(r.argmax())]); s_all += Z
            from kp_learn import envelope_max
            row[name + "_greedy"] = metrics(par, sup, g_ans)
            row[name + "_sel"] = metrics(par, sup, s_sel)
            row[name + "_arch"] = metrics(par, sup, envelope_max(s_all + g_ans))
        rows.append(row); print(i, flush=True)
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]; summ = {}
    for k in keys:
        n = sum(r[k]["n"] for r in rows); nu_ = sum(r[k]["n_uns"] for r in rows)
        summ[k] = dict(sup_recall=sum(r[k]["hit_sup"] for r in rows) / (n - nu_), uns_recall=sum(r[k]["hit_uns"] for r in rows) / max(nu_, 1),
                       **{mm: (float(np.sum([r[k][mm] for r in rows])) if mm.endswith("_fail") else float(np.mean([r[k][mm] for r in rows])))
                          for mm in rows[0][k] if mm not in ("n", "n_uns", "hit_sup", "hit_uns")})
        v = summ[k]
        print(f"{k:22s} uns {v['uns_recall']:.3f} hv {v['hv_ratio']:.3f} r1 anc max {v['r1_anc_max']:.3f} r2 anc max {v['r2_anc_max']:.3f} fails {v['r1_fail']:.0f}/{v['r2_fail']:.0f}", flush=True)
    json.dump(dict(rows=rows, summary=summ, args=vars(a)), open(a.out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--mode", required=True, choices=["tch", "tchI", "bud", "pen"]); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=15000); t.add_argument("--B", type=int, default=64); t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--ckpt_at", default=""); t.add_argument("--device", default="cpu"); t.add_argument("--threads", type=int, default=1); t.add_argument("--out", required=True)
    t.add_argument("--init", default="pretrained", choices=["pretrained", "scratch"]); t.add_argument("--name", default="ft")
    t.add_argument("--brange", default="unit", choices=["unit", "front"], help="round 5: budget range (bud/pen only)")
    f = sp.add_parser("fronts"); f.add_argument("--inst", type=int, default=40); f.add_argument("--out", default="kp50_fronts.json")
    e = sp.add_parser("eval"); e.add_argument("--ckpts", nargs="*", default=[]); e.add_argument("--orig", action="store_true", help="also score the published pretrained model"); e.add_argument("--fronts", default="kp50_fronts.json")
    e.add_argument("--inst", type=int, default=40); e.add_argument("--G", type=int, default=101); e.add_argument("--S", type=int, default=50)
    e.add_argument("--threads", type=int, default=1); e.add_argument("--device", default="cpu"); e.add_argument("--out", required=True)
    e.add_argument("--remap", action="store_true", help="round 5: also score unit-trained bud/pen checkpoints over the front range")
    a = ap.parse_args(); torch.set_num_threads(getattr(a, "threads", 1))
    {"train": train, "fronts": make_fronts, "eval": evaluate}[a.cmd](a)
