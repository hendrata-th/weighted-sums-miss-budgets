"""Round 10 (design10A.md), learned part: PMOCO's knapsack network (Lin et al., ICLR 2022; github.com/Xi-L/PMOCO, MIT
licence, commit 8e734c8) on a THREE-objective knapsack (n = 50 items, weight and three values U[0,1], capacity 12.5:
PMOCO's KP50 law with a third value column).

PMOCO publishes no three-objective knapsack model, so every run starts from its published bi-objective KP50 checkpoint
(repo_paths.PMOCO_KP50, in the fetched clone of PMOCO's repository) widened to three objectives:
  encoder input  Linear(3 -> 128) becomes Linear(4 -> 128); the new column (v3) starts as the mean of the v1 and v2 columns;
  hypernetwork   Linear(2 -> 256) becomes Linear(3 -> 256); the new column (pref_3) starts as the mean of the two old ones,
                 so the preference (1/3, 1/3, 1/3) starts exactly where (1/2, 1/2) was.
Everything else (encoder, decoder, POMO rollout, Adam, lr 1e-4, 64 instances per step, 50 rollouts per instance) is as in
rounds 3-9. As there, the advantage is divided by its standard deviation over the rollouts, for every mode.

Training conditions (one preference per step, shared by the batch):
  tch  : PMOCO's loss, unchanged: maximise min_i pref_i z_i (Tchebycheff from the origin); pref uniform on the simplex.
  tchP : the same loss with PMOCO's own preference sampler, pref = U[0,1]^3 normalised (not uniform on the simplex).
  tchI : Tchebycheff to the ideal side: maximise -max_i pref_i (1 - z_i/U_i) + 1e-3 sum_i z_i/U_i, U_i the LP bound;
         pref uniform on the simplex. The hypernetwork receives pref in every mode.
tch and tchI differ in the reference point AND in the scaling by U_i AND in the augmentation term; tchP is the control
closest to PMOCO's published recipe.

Round 11 (design11A.md) adds the two missing corners of a 2 x 2 design, reference point x (scaling + augmentation), so
that each pair below differs in the reference point ONLY (same scaling, same augmentation, same preference sampler):
  tchS : far reference, scaled and augmented: maximise min_i pref_i z_i/U_i + 1e-3 sum_i z_i/U_i     (pairs with tchI)
  tchU : ideal reference, raw and unaugmented: maximise -max_i pref_i (U_i - z_i)                     (pairs with tch)
Both draw pref uniformly on the simplex, as tch and tchI do. In one formula, with a_i = z_i/U_i:
  tch  = min_i p_i (z_i - 0),         tchU = min_i p_i (z_i - U_i)            (raw, no augmentation)
  tchS = min_i p_i (a_i - 0) + 1e-3 sum a_i,  tchI = min_i p_i (a_i - 1) + 1e-3 sum a_i   (scaled, augmented)
since -max_i p_i (r_i - z_i) = min_i p_i (z_i - r_i).

Evaluation (eval): the 40 instances and the 1,105 preferences of data/kp3/kp3_exact.json (the 105-weight Das-Dennis grid,
H = 13, then 1,000 uniform random weights). Per preference, all 40 instances in one batch:
  greedy : argmax decoding, one answer (PMOCO's test protocol);
  sel    : 50 sampled rollouts, the one with the best reward under the model's own training loss;
  arch   : the 3-D Pareto envelope of everything the model produced on the instance (all samples, all preferences).
Answers are stored as item sets (int bit masks, item j = bit j); tables/summarise/summarise10.py recomputes their objective values in
float64 and scores them (CPU).
  python pmoco3.py train --mode tchI --seed 0 --steps 30000 --ckpt_at 10000,20000 --device cuda:0 --out ckpt/p10_tchI_s0.pt
  python pmoco3.py eval --ckpts ckpt/p10_*_t30000.pt --exact ../../data/kp3/kp3_exact.json --device cuda:0 --out ev10_t30000.json
"""
import argparse, json, os, sys, time, numpy as np, torch
import torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py
from MOKPModel import KPModel

MP = dict(embedding_dim=128, sqrt_embedding_dim=128 ** 0.5, encoder_layer_num=6, qkv_dim=16, head_num=8,
          logit_clipping=10, ff_hidden_dim=512, eval_type='argmax')
M, N_ITEMS, CAP = 3, 50, 12.5


class Model3(KPModel):
    """PMOCO's KPModel with M value columns and an M-dimensional preference, and a device-safe pre_forward."""
    def __init__(self, **mp):
        super().__init__(**mp)
        self.encoder.embedding = nn.Linear(1 + M, mp["embedding_dim"])
        self.decoder.hyper_fc1 = nn.Linear(M, self.decoder.hyper_fc1.out_features, bias=True)

    def pre_forward_dev(self, problems):
        enc = self.encoder(problems)
        self.encoded_nodes = enc; self.encoded_graph = enc.mean(dim=1, keepdim=True)
        self.decoder.set_kv(enc)


def widen(state2):
    """Published bi-objective state dict -> three-objective one (see the module docstring)."""
    s = {k: v.clone() for k, v in state2.items()}
    We = s["encoder.embedding.weight"]                      # (128, 3): columns weight, v1, v2
    s["encoder.embedding.weight"] = torch.cat([We, 0.5 * (We[:, 1:2] + We[:, 2:3])], 1)
    Wh = s["decoder.hyper_fc1.weight"]                      # (256, 2): columns pref_1, pref_2
    s["decoder.hyper_fc1.weight"] = torch.cat([Wh, 0.5 * (Wh[:, 0:1] + Wh[:, 1:2])], 1)
    return s


def load(path, dev):
    ck = torch.load(path, map_location=dev); st = ck["model_state_dict"] if "model_state_dict" in ck else ck["state"]
    m = Model3(**MP).to(dev)
    if st["encoder.embedding.weight"].shape[1] == 3: st = widen(st)   # the published bi-objective checkpoint
    m.load_state_dict(st); return m, ck


def lp_bound(c, w, W):
    """Fractional knapsack optimum of objective c (an upper bound on the integer optimum); c, w: (B, n), W: (B,)."""
    o = (c / w).argsort(1, descending=True); cs, ws = c.gather(1, o), w.gather(1, o)
    full = ws.cumsum(1) <= W[:, None]; val = (cs * full).sum(1); rem = W - (ws * full).sum(1)
    nxt = (~full).float().argmax(1); has = (~full).any(1)
    frac = torch.where(has, cs.gather(1, nxt[:, None])[:, 0] * (rem / ws.gather(1, nxt[:, None])[:, 0]), torch.zeros_like(rem))
    return val + frac


def bounds(problems):
    w = problems[:, :, 0]; W = torch.full((problems.shape[0],), CAP, device=problems.device, dtype=problems.dtype)
    return torch.stack([lp_bound(problems[:, :, 1 + i], w, W) for i in range(M)], 1)


def rollout(model, problems, pref, P, sample):
    """PMOCO's knapsack rollout (KPEnv semantics). problems: (B, n, 1 + M). Returns taken (B, P, n), z (B, P, M), log-prob (B, P)."""
    B, n, _ = problems.shape; dev = problems.device
    model.decoder.assign(pref); model.pre_forward_dev(problems)
    w = problems[:, :, 0]; cap = torch.full((B, P), CAP, device=dev)
    taken = torch.zeros(B, P, n, dtype=torch.bool, device=dev); lp = torch.zeros(B, P, device=dev)
    finished = torch.zeros(B, P, dtype=torch.bool, device=dev); mask = torch.zeros(B, P, n, device=dev)
    for _ in range(n):
        probs = model.decoder(model.encoded_graph, capacity=cap, ninf_mask=mask)
        a = probs.reshape(B * P, n).multinomial(1).reshape(B, P) if sample else probs.argmax(2)
        p = probs.gather(2, a[:, :, None])[:, :, 0]; live = ~finished
        lp = lp + torch.where(live, p.clamp(min=1e-30).log(), torch.zeros_like(p))
        sel = torch.nn.functional.one_hot(a, n).bool() & live[:, :, None]
        taken = taken | sel; cap = cap - (w[:, None, :] * sel).sum(2)
        full = taken | ((cap[:, :, None] - w[:, None, :]) < 0); finished = full.all(2)
        mask = torch.where(full, torch.full_like(mask, -np.inf), torch.zeros_like(mask)); mask[finished] = 0.0
        if finished.all(): break
    z = (problems[:, None, :, 1:1 + M] * taken[..., None]).sum(2)
    return taken, z, lp


def reward(mode, pref, z, U):
    """z: (B, P, M); U: (B, M). Higher is better."""
    if mode in ("tch", "tchP"):
        return (pref * z).min(-1).values
    if mode == "tchU":                                      # round 11: reference U, raw values, no augmentation
        return -(pref * (U[:, None, :] - z)).max(-1).values
    a = z / U[:, None, :]
    if mode == "tchS":                                      # round 11: reference 0, scaled, augmented
        return (pref * a).min(-1).values + 1e-3 * a.sum(-1)
    if mode == "tchI":
        return -(pref * (1 - a)).max(-1).values + 1e-3 * a.sum(-1)
    raise ValueError(mode)


def sample_pref(kind, dev):
    if kind == "pmoco":
        p = torch.rand(M, device=dev); return p / p.sum()
    return torch.distributions.Dirichlet(torch.ones(M, device=dev)).sample()


def train(a):
    dev = a.device; torch.manual_seed(a.seed); np.random.seed(a.seed)
    model, _ = load(a.pretrained or repo_paths.PMOCO_KP50, dev); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-6)
    at = sorted(set([int(x) for x in a.ckpt_at.split(",") if x] + [a.steps]))
    stem = a.out[:-3] if a.out.endswith(".pt") else a.out; log = []; t0 = time.time()
    psample = "pmoco" if a.mode == "tchP" else "dirichlet"
    for step in range(1, a.steps + 1):
        problems = torch.rand(a.B, N_ITEMS, 1 + M, device=dev); pref = sample_pref(psample, dev)
        U = bounds(problems)
        taken, z, lp = rollout(model, problems, pref, a.P, sample=True)
        with torch.no_grad():
            r = reward(a.mode, pref, z, U)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
        loss = -(adv * lp).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                Z = z.cpu().numpy().round(6); distinct = float(np.mean([len(set(map(tuple, Z[b]))) for b in range(Z.shape[0])]) / a.P)
            rec = dict(step=step, pref=[round(float(x), 4) for x in pref], mean_r=float(r.mean()), best_r=float(r.max(1).values.mean()),
                       distinct=distinct, secs=time.time() - t0)
            log.append(rec); print(json.dumps(rec), flush=True)
        if step in at:
            torch.save(dict(state=model.state_dict(), args=vars(a) | dict(tstep=step), log=log), f"{stem}_t{step}.pt")


def envelope3(Z):
    """Non-dominated subset (maximisation) of the rows of Z (k, 3), duplicates removed. Sorted by z1 descending, a point is
    dominated iff an earlier one has z2 and z3 at least as large: the staircase sweep of exact/kp_exact.py (numba),
    with a chunked numpy fallback."""
    Z = np.unique(np.round(np.asarray(Z, np.float64), 9), axis=0)
    if len(Z) == 0: return Z
    o = np.lexsort((-Z[:, 2], -Z[:, 1], -Z[:, 0]))
    try:
        from kp_exact import _prune            # exact/kp_exact.py
        return Z[_prune(o, Z[:, 1].copy(), Z[:, 2].copy())]
    except ImportError:
        Z = Z[o]; keep = np.ones(len(Z), bool)
        for s in range(0, len(Z), 256):
            Q = Z[s:s + 256]; P = Z[:s + 256]
            keep[s:s + 256] = ~((P[None] >= Q[:, None]).all(2) & (P[None] > Q[:, None]).any(2)).any(1)
        return Z[keep]


def tomask(T):
    """Item sets (k, n) bool -> int64 bit masks (item j = bit j; n <= 62)."""
    T = np.atleast_2d(np.asarray(T, bool)); return (T.astype(np.int64) << np.arange(T.shape[1], dtype=np.int64)).sum(1)


def evaluate(a):
    dev = a.device; torch.manual_seed(1)
    ex = json.load(open(a.exact)); prefs = np.array(ex["prefs"])[:a.maxpref or None]; J = len(prefs)
    rows = ex["rows"][:a.inst]; I = len(rows)
    Xs = [np.array(r["X"]) for r in rows]; Vs = [X[:, 1:1 + M] for X in Xs]
    probs = torch.tensor(np.stack(Xs), dtype=torch.float32, device=dev); U = bounds(probs)
    assert N_ITEMS <= 62
    out = dict(args=vars(a), n_grid=ex["n_grid"], J=J, I=I, nets={})
    for path in a.ckpts:
        m, ck = load(path, dev); ar = ck["args"]; name = f'{ar["mode"]}-t{ar["tstep"]}_s{ar["seed"]}'; m.eval(); t0 = time.time()
        G = np.zeros((I, J, M)); S = np.zeros((I, J, M)); Gm = np.zeros((I, J), np.int64); Sm = np.zeros((I, J), np.int64)
        allz = [[] for _ in range(I)]; allm = [[] for _ in range(I)]; nd = np.zeros((I, J))
        for j in range(J):
            pref = torch.tensor(prefs[j], dtype=torch.float32, device=dev)
            with torch.no_grad():
                tk, _, _ = rollout(m, probs, pref, 1, sample=False)
                ts, zs, _ = rollout(m, probs, pref, a.S, sample=True)
                best = reward(ar["mode"], pref, zs, U).argmax(1).cpu().numpy()
            tk = tk[:, 0].cpu().numpy(); ts = ts.cpu().numpy()
            for i in range(I):
                G[i, j] = tk[i] @ Vs[i]; Gm[i, j] = tomask(tk[i])[0]
                Zi = ts[i].astype(np.float64) @ Vs[i]; Mi = tomask(ts[i]); S[i, j] = Zi[best[i]]; Sm[i, j] = Mi[best[i]]
                allz[i].append(Zi); allm[i].append(Mi); nd[i, j] = len(np.unique(Mi))
            if j % 100 == 0: print(f"{name}: {j}/{J} preferences, {time.time() - t0:.0f}s", flush=True)
        arch = []
        for i in range(I):                                  # envelope of everything, stored as item sets
            Z = np.vstack(allz[i] + [G[i]]); Mk = np.concatenate(allm[i] + [Gm[i]])
            look = {tuple(np.round(z, 9)): int(k) for z, k in zip(Z, Mk)}
            arch.append([look[tuple(np.round(z, 9))] for z in envelope3(Z)])
        out["nets"][name] = dict(ckpt=os.path.basename(path), mode=ar["mode"], tstep=ar["tstep"], seed=ar["seed"],
                                 greedy=Gm.tolist(), sel=Sm.tolist(), arch=arch, distinct_samples=nd.mean(1).tolist(), secs=time.time() - t0)
        print(f"{name} done, {time.time() - t0:.0f}s, arch sizes {np.mean([len(x) for x in arch]):.0f}", flush=True)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--mode", required=True, choices=["tch", "tchP", "tchI", "tchS", "tchU"]); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=30000); t.add_argument("--B", type=int, default=64); t.add_argument("--P", type=int, default=50)
    t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--ckpt_at", default=""); t.add_argument("--pretrained", default="")
    t.add_argument("--device", default="cpu"); t.add_argument("--threads", type=int, default=1); t.add_argument("--out", required=True)
    e = sp.add_parser("eval"); e.add_argument("--ckpts", nargs="+", required=True); e.add_argument("--exact", default=os.path.join(repo_paths.DATA, "kp3", "kp3_exact.json"))
    e.add_argument("--inst", type=int, default=40); e.add_argument("--S", type=int, default=50)
    e.add_argument("--maxpref", type=int, default=0, help="score only the first K preferences (smoke tests; 0 = all)")
    e.add_argument("--device", default="cpu"); e.add_argument("--threads", type=int, default=1); e.add_argument("--out", required=True)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    {"train": train, "eval": evaluate}[a.cmd](a)
