"""Round 6 (design6A.md), item 2: PMOCO (Lin et al., ICLR 2022; github.com/Xi-L/PMOCO, MIT licence, commit 8e734c8) on
its bi-objective TSP benchmark, scored against EXACT Pareto fronts at n = 13.

Instances are PMOCO's: n cities with 4 coordinates U[0,1]; objective 1 is the Euclidean tour length in coordinates 0-1,
objective 2 in coordinates 2-3. Both are minimised. The network, its hypernetwork and the POMO rollout (one rollout from
every start city) are PMOCO's (MOTSPModel.py, unchanged). The published TSP20 checkpoint is pmoco_tsp20_pretrained.pt
(their saved_TSP20_model/checkpoint_motsp-200.pt; it records epoch 120).

Modes (the training reward; higher is better; one condition per batch of 64 instances, as in PMOCO):
  ws  : -(pref . L), pref = normalised U[0,1]^2. This is what PMOCO's released TSP trainer optimises
        (MOTSPTrainer.py line 176 overwrites the Tchebycheff reward with the weighted sum).
  tch : -max_i pref_i L_i (Tchebycheff with reference z = 0), as PMOCO's paper and tester state.
  tchI: Tchebycheff from the ideal point: -max(c a1, (1 - c) a2) - 1e-3 (a1 + a2), a_i = (L_i - I_i) / R_i, where I_i is
        the best objective-i tour length found by 2-opt and R_i the range between the two 2-opt anchor tours.
  bud : minimise L1 subject to L2 <= b, b = lo + c (hi - lo) over the front's range estimated from the same two 2-opt tours
        (lo = I_2 - 5% of R_2, hi = L2 of the objective-1 tour + 5% of R_2; round 5's lesson: spread the budget over the
        front). Feasible: -L1 / (n sqrt 2), in [-1, 0]; infeasible: -1 - 10 * violation / R_2, below every feasible one.
  pen : -L1 / (n sqrt 2) - nu(c) * violation / R_2, one adaptive clamped price per condition bin (as for the knapsack).
  tchI, bud and pen give the hypernetwork (c, 1 - c), c ~ U[0, 1]. The 2-opt anchors use no exact solver: 2-opt from
  every nearest-neighbour start, on the GPU, per training batch.
As in pmoco_budget.py, the only change to PMOCO's update for every mode, ws and tch included, is that the advantage
(reward minus the mean over the rollouts of an instance) is divided by its standard deviation.

Evaluation: 40 fixed instances with exact fronts (tsp13_fronts.json, made by 'fronts' with tsp_exact.py), 101
conditions. 'greedy' = PMOCO's test protocol: argmax decoding from every start city, one answer per condition picked
by the mode's rule (the published model: PMOCO's tester rule, Tchebycheff with z = 0). 'sampled' = S sampled rollouts
per condition; 'sel' keeps one per condition by the mode's rule; 'arch' keeps the Pareto envelope of everything. Tour
lengths are recomputed in float64 from the tours. Scores: kp/kp_learn.metrics on the negated lengths (r1: budget on
L2, minimise L1, the direction bud is trained for; r2: the reverse; anchored = the two exact endpoints added).
  python pmoco_tsp.py fronts --inst 40 --n 13 --out tsp13_fronts.json      # about 10 min on one CPU (numba)
  python pmoco_tsp.py train --mode bud --init pretrained --name ft --seed 0 --steps 30000 --device cuda:0 --out ../ckpt/t_ft_bud_s0.pt
  python pmoco_tsp.py eval --orig --ckpts ../ckpt/t_*_t30000.pt --device cuda:0 --out ../results/ev_tsp.json"""
import argparse, json, math, os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "kp"))
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py
TDATA = os.path.join(repo_paths.DATA, "tsp")
from MOTSPModel import TSPModel
from kp_learn import metrics, supported, extreme, envelope_max

MP = dict(embedding_dim=128, sqrt_embedding_dim=128 ** 0.5, encoder_layer_num=6, qkv_dim=16, head_num=8,
          logit_clipping=10, ff_hidden_dim=512, eval_type='argmax')
MARGIN = 0.05


def tload(path, dev):
    try:
        return torch.load(path, map_location=dev, weights_only=False)
    except TypeError:                                   # torch < 1.13 has no weights_only
        return torch.load(path, map_location=dev)


def load(path, dev):
    m = TSPModel(**MP).to(dev); ck = tload(path, dev)
    m.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck["state"]); return m, ck


def lengths(X, tour):
    """X: (B, n, 4); tour: (B, P, n) city indices -> (B, P, 2) tour lengths."""
    B, P, n = tour.shape
    seq = X[:, None].expand(B, P, n, 4).gather(2, tour[..., None].expand(B, P, n, 4)); nxt = seq.roll(-1, dims=2)
    d1 = ((seq[..., :2] - nxt[..., :2]) ** 2).sum(-1).sqrt().sum(-1)
    d2 = ((seq[..., 2:] - nxt[..., 2:]) ** 2).sum(-1).sqrt().sum(-1)
    return torch.stack([d1, d2], -1)


def rollout(model, X, pref, P, sample):
    """PMOCO's POMO rollout with explicit devices: rollout k starts at city k mod n. Returns tours (B, P, n),
    lengths (B, P, 2) and summed log-probabilities (B, P)."""
    B, n, _ = X.shape; dev = X.device
    model.decoder.assign(pref); enc = model.encoder(X); model.decoder.set_kv(enc); E = enc.shape[2]
    pick = lambda node: enc.gather(1, node[:, :, None].expand(B, P, E))
    first = (torch.arange(P, device=dev) % n)[None].expand(B, P)
    model.decoder.set_q1(pick(first))
    mask = torch.zeros(B, P, n, device=dev).scatter(2, first[:, :, None], float("-inf"))
    cur = first; tour = [first]; lp = torch.zeros(B, P, device=dev)
    for _ in range(n - 1):
        probs = model.decoder(pick(cur), ninf_mask=mask)
        a = probs.reshape(B * P, n).multinomial(1).reshape(B, P) if sample else probs.argmax(2)
        lp = lp + probs.gather(2, a[:, :, None])[:, :, 0].clamp(min=1e-30).log()
        mask = mask.scatter(2, a[:, :, None], float("-inf")); cur = a; tour.append(a)
    tour = torch.stack(tour, 2)
    return tour, lengths(X, tour), lp


@torch.no_grad()
def two_opt(D, tours, iters=200):
    """Best-improvement 2-opt for a batch: D (M, n, n), tours (M, n)."""
    M, n = tours.shape; dev = D.device; ar = torch.arange(n, device=dev)
    I, J = torch.triu_indices(n, n, 2, device=dev); keep = ~((I == 0) & (J == n - 1)); I, J = I[keep], J[keep]
    bi = torch.arange(M, device=dev)[:, None]
    for _ in range(iters):
        a = tours; b = tours.roll(-1, 1)
        delta = D[bi, a[:, I], a[:, J]] + D[bi, b[:, I], b[:, J]] - D[bi, a[:, I], b[:, I]] - D[bi, a[:, J], b[:, J]]
        best, k = delta.min(1); imp = best < -1e-7
        if not bool(imp.any()): break
        i, j = I[k][:, None], J[k][:, None]
        rev = torch.where((ar[None] > i) & (ar[None] <= j), i + 1 + j - ar[None], ar[None].expand(M, n))
        tours = torch.where(imp[:, None], tours.gather(1, rev), tours)
    return tours


@torch.no_grad()
def nn_tours(D, starts):
    M, n, _ = D.shape; dev = D.device; rows = torch.arange(M, device=dev)
    vis = torch.zeros(M, n, dtype=torch.bool, device=dev); cur = starts; vis[rows, cur] = True; tour = [cur]
    for _ in range(n - 1):
        nxt = D[rows, cur].masked_fill(vis, float("inf")).argmin(1); vis[rows, nxt] = True; tour.append(nxt); cur = nxt
    return torch.stack(tour, 1)


@torch.no_grad()
def anchors(X):
    """2-opt from every nearest-neighbour start, per objective. Returns L (B, 2, 2): L[:, o] = both lengths of the best
    tour found for objective o. Ideal estimate I = (L[:,0,0], L[:,1,1]); the other entries estimate the nadir."""
    B, n, _ = X.shape; out = []
    for o in range(2):
        C = X[..., 2 * o:2 * o + 2]; D = torch.cdist(C, C).repeat_interleave(n, 0)
        st = torch.arange(n, device=X.device).repeat(B)
        t = two_opt(D, nn_tours(D, st)); L = lengths(X.repeat_interleave(n, 0), t[:, None])[:, 0].view(B, n, 2)
        k = L[..., o].argmin(1); out.append(L[torch.arange(B, device=X.device), k])
    return torch.stack(out, 1)


def scales(L):
    """From anchors: ideal I (B, 2), range R (B, 2), budget range lo, hi (B,) for L2."""
    I = torch.stack([L[:, 0, 0], L[:, 1, 1]], 1); Nd = torch.stack([L[:, 1, 0], L[:, 0, 1]], 1)
    R = (Nd - I).clamp(min=0.05)
    return I, R, I[:, 1] - MARGIN * R[:, 1], Nd[:, 1] + MARGIN * R[:, 1]


def mode_reward(mode, c, pref, Lr, I, R, lo, hi, n, nu=None):
    """Lr: (B, P, 2) tour lengths. Higher is better. c, pref: the batch's condition."""
    if mode == "ws":
        return -(pref[None, None, :] * Lr).sum(2)
    if mode == "tch":
        return -(pref[None, None, :] * Lr).max(2).values
    a = (Lr[..., 0] - I[:, None, 0]) / R[:, None, 0]; b = (Lr[..., 1] - I[:, None, 1]) / R[:, None, 1]
    if mode == "tchI":
        return -torch.maximum(c * a, (1 - c) * b) - 1e-3 * (a + b)
    budget = lo + c * (hi - lo)
    viol = ((Lr[..., 1] - budget[:, None]) / R[:, None, 1]).clamp(min=0); f = -Lr[..., 0] / (n * math.sqrt(2))
    if mode == "bud":
        return torch.where(viol > 1e-9, -1.0 - 10 * viol, f)
    if mode == "pen":
        return f - nu * viol
    raise ValueError(mode)


def condition(mode, dev, t=None):
    """Training (t None): ws/tch draw PMOCO's random preference; the others draw c ~ U[0,1] and pass (c, 1 - c).
    Evaluation: condition t in [0, 1] (ws/tch: pref = (1 - t, t), as pmoco_budget.py)."""
    if mode in ("ws", "tch"):
        if t is None:
            pref = torch.rand(2, device=dev); pref = pref / pref.sum()
        else:
            pref = torch.tensor([1 - t, t], device=dev, dtype=torch.float32)
        return pref[0], pref
    c = torch.rand((), device=dev) if t is None else torch.tensor(t, device=dev, dtype=torch.float32)
    return c, torch.stack([c, 1 - c])


def train(a):
    dev = a.device; torch.manual_seed(a.seed)
    if a.init == "scratch":
        model = TSPModel(**MP).to(dev)
    else:
        model, _ = load(repo_paths.PMOCO_TSP20, dev)
    model.train(); opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-6)
    NB = 20; nu = torch.full((NB,), 2.0, device=dev); at = sorted(set([int(x) for x in a.ckpt_at.split(",") if x] + [a.steps]))
    stem = a.out[:-3] if a.out.endswith(".pt") else a.out; log = []; t0 = time.time()
    for step in range(1, a.steps + 1):
        X = torch.rand(a.B, a.n, 4, device=dev); c, pref = condition(a.mode, dev)
        if a.mode in ("tchI", "bud", "pen"):
            I, R, lo, hi = scales(anchors(X))
        else:
            I = R = lo = hi = None
        tour, Lr, lp = rollout(model, X, pref, a.n, sample=True)
        with torch.no_grad():
            k = min(int(c * NB), NB - 1)
            r = mode_reward(a.mode, c, pref, Lr, I, R, lo, hi, a.n, nu[k])
            if a.mode == "pen":
                budget = lo + c * (hi - lo); best = r.argmax(1)
                feas = (Lr[..., 1].gather(1, best[:, None])[:, 0] <= budget + 1e-9).float().mean()
                nu[k] = (nu[k] * (1.10 if feas < 0.95 else 0.97)).clamp(0.1, 1e4)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
        loss = -(adv * lp).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                Z = Lr.cpu().numpy().round(6); distinct = float(np.mean([len(set(map(tuple, Z[b]))) for b in range(Z.shape[0])]) / a.n)
            rec = dict(step=step, c=float(c), mean_r=float(r.mean()), best_r=float(r.max(1).values.mean()),
                       L1=float(Lr[..., 0].mean()), L2=float(Lr[..., 1].mean()), distinct=distinct, secs=time.time() - t0)
            log.append(rec); print(json.dumps(rec), flush=True)
        if step in at:
            torch.save(dict(state=model.state_dict(), args=vars(a) | dict(tstep=step), log=log), f"{stem}_t{step}.pt")


def make_fronts(a):
    """Exact fronts for the evaluation instances (float32 coordinates, stored exactly), by enumeration (tsp_exact.py)."""
    from tsp_exact import tsp_front
    g = torch.Generator().manual_seed(4243); out = []; t0 = time.time()
    for i in range(a.inst):
        X = torch.rand(a.n, 4, generator=g).numpy().astype(np.float64)
        P = tsp_front(X); sup = supported(np.array(P))
        out.append(dict(X=X.tolist(), pareto=P, supported=sup.tolist()))
        print(i, len(P), int((~sup).sum()), f"{time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(a.out, "w"))


def tour_len64(X, T):
    """X: (n, 4) float64; T: (k, n) tours -> (k, 2) float64 lengths."""
    S = X[T]; Nx = np.roll(S, -1, axis=1)
    return np.stack([np.sqrt(((S[..., :2] - Nx[..., :2]) ** 2).sum(-1)).sum(-1), np.sqrt(((S[..., 2:] - Nx[..., 2:]) ** 2).sum(-1)).sum(-1)], -1)


def evaluate(a):
    dev = a.device; torch.manual_seed(1)
    inst = json.load(open(os.path.join(TDATA, a.fronts)))[:a.inst]
    nets = {"orig": (load(repo_paths.PMOCO_TSP20, dev)[0], "tch")} if a.orig else {}
    for p in a.ckpts:
        m, ck = load(p, dev); ar = ck["args"]
        nets[f'{ar["mode"]}-{ar.get("name", "ft")}-t{ar["tstep"]}_s{ar["seed"]}'] = (m, ar["mode"])
    rows = []
    for i, h in enumerate(inst):
        X = np.array(h["X"]); n = X.shape[0]; par = [(-x, -y) for x, y in h["pareto"]]; sup = np.array(h["supported"], bool)
        prob = torch.tensor(X, dtype=torch.float32, device=dev)[None]
        I, R, lo, hi = [t.double().cpu() for t in scales(anchors(prob))]
        ext = extreme(np.array(h["pareto"]))
        row = dict(i=i, oracle_ws=metrics(par, sup, [p for p, s in zip(par, sup) if s]),
                   oracle_ext=metrics(par, sup, [p for p, e in zip(par, ext) if e]))
        reps = max(a.S // n, 1)
        for name, (m, mode) in nets.items():
            m.eval(); g_ans, s_sel, s_all = [], [], []
            rule = "bud" if mode == "pen" else mode
            for j in range(a.G):
                t = j / (a.G - 1); c, pref = condition(mode, dev, t)
                with torch.no_grad():
                    tg, _, _ = rollout(m, prob, pref, n, sample=False)
                    ts, _, _ = rollout(m, prob.expand(reps, -1, -1).contiguous(), pref, n, sample=True)
                Tg = tg[0].cpu().numpy(); Ts = ts.reshape(-1, n).cpu().numpy()
                Lg = tour_len64(X, Tg); Ls = tour_len64(X, Ts)
                cd, pd = c.double().cpu(), pref.double().cpu()
                rg = mode_reward(rule, cd, pd, torch.tensor(Lg)[None], I, R, lo, hi, n)[0]
                rs = mode_reward(rule, cd, pd, torch.tensor(Ls)[None], I, R, lo, hi, n)[0]
                lg = Lg[int(rg.argmax())]; g_ans.append((-lg[0], -lg[1]))
                ls = Ls[int(rs.argmax())]; s_sel.append((-ls[0], -ls[1]))
                s_all += [(-x, -y) for x, y in Ls]
            row[name + "_greedy"] = metrics(par, sup, g_ans)
            row[name + "_sel"] = metrics(par, sup, s_sel)
            row[name + "_arch"] = metrics(par, sup, envelope_max(s_all + g_ans))
        rows.append(row); print(i, flush=True)
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]; summ = {}
    for k in keys:
        nn_ = sum(r[k]["n"] for r in rows); nu_ = sum(r[k]["n_uns"] for r in rows)
        summ[k] = dict(sup_recall=sum(r[k]["hit_sup"] for r in rows) / max(nn_ - nu_, 1), uns_recall=sum(r[k]["hit_uns"] for r in rows) / max(nu_, 1),
                       **{mm: (float(np.sum([r[k][mm] for r in rows])) if mm.endswith("_fail") else float(np.mean([r[k][mm] for r in rows])))
                          for mm in rows[0][k] if mm not in ("n", "n_uns", "hit_sup", "hit_uns")})
        v = summ[k]
        print(f"{k:24s} uns {v['uns_recall']:.3f} hv {v['hv_ratio']:.3f} r1 anc max {v['r1_anc_max']:.3f} r2 anc max {v['r2_anc_max']:.3f} fails {v['r1_fail']:.0f}/{v['r2_fail']:.0f}", flush=True)
    json.dump(dict(rows=rows, summary=summ, args=vars(a)), open(a.out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--mode", required=True, choices=["ws", "tch", "tchI", "bud", "pen"]); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=30000); t.add_argument("--B", type=int, default=64); t.add_argument("--n", type=int, default=13)
    t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--ckpt_at", default=""); t.add_argument("--device", default="cpu")
    t.add_argument("--threads", type=int, default=1); t.add_argument("--out", required=True)
    t.add_argument("--init", default="pretrained", choices=["pretrained", "scratch"]); t.add_argument("--name", default="ft")
    f = sp.add_parser("fronts"); f.add_argument("--inst", type=int, default=40); f.add_argument("--n", type=int, default=13); f.add_argument("--out", default="tsp13_fronts.json")
    e = sp.add_parser("eval"); e.add_argument("--ckpts", nargs="*", default=[]); e.add_argument("--orig", action="store_true", help="also score the published TSP20 model")
    e.add_argument("--fronts", default="tsp13_fronts.json"); e.add_argument("--inst", type=int, default=40); e.add_argument("--G", type=int, default=101)
    e.add_argument("--S", type=int, default=52); e.add_argument("--threads", type=int, default=1); e.add_argument("--device", default="cpu"); e.add_argument("--out", required=True)
    a = ap.parse_args(); torch.set_num_threads(getattr(a, "threads", 1))
    {"train": train, "fronts": make_fronts, "eval": evaluate}[a.cmd](a)
