"""Weighted-sum vs budget (epsilon-constraint) conditioned neural solvers for the bi-objective 0/1 knapsack,
in the setting of Charkhgard et al. (Discrete Optimization 55, 2025): inverse strongly correlated instances
c1, c2 ~ U{1..100}, w = c1 + 10, W ~ U[0.25, 0.5] * sum(w), n = 25..50. Both objectives are maximised.

Policy: small transformer encoder over items, FiLM-conditioned on one scalar c in [0,1], autoregressive pointer
decoder that adds items until none fits (capacity is masked, so every rollout is feasible and maximal).
Training: REINFORCE with a shared per-instance baseline (POMO-style), fresh instances every step.
Conditionings (z_i normalised by sum(c_i)):
  ws : maximise c*z1 + (1-c)*z2
  bud: maximise z1 subject to z2 >= c * U2, U2 = fractional-knapsack (LP) bound on z2; infeasible scores below
       every feasible rollout (-1 - 10*violation), exactly as in the graph pilot.
  pen: as bud, but with an adaptive, clamped exact penalty a - nu*(violation), one nu per condition bin.
  tch: augmented Tchebycheff to the utopia point (1, 1) in sum-normalised units ("take every item").
Round 2 (design2A.md) adds two modes:
  tchI: Tchebycheff with a near-ideal reference: objectives normalised by their LP bounds U1, U2 (each >= the true
        single-objective optimum), reference (1, 1) in those units. Tests whether tch's knapsack behaviour comes from
        its far-away reference point.
  penX: pen, with training conditions drawn from the arcsine law Beta(1/2, 1/2) instead of U[0, 1], which puts more
        training mass near both ends of the budget range. Tests whether training alone closes the endpoint misses.
Round 2 scoring adds failures, feasible-only regret and anchored regret (see metrics()).
Round 3 (design3A.md) adds, for training: --ent (entropy bonus; rounds 1-2 used none on knapsack), --ckpt_at (checkpoints
along training, saved as <out>_t<step>.pt), and two diagnostics logged every 100 steps: 'ent' = mean entropy of the
item choice per decision, divided by log(number of items that fit) so that 1 = uniform, and 'distinct' = fraction of
distinct (z1, z2) outcomes among the S samples of an instance.
Round 4 (design4A.md) adds:
  --dist pmoco (train): PMOCO's instance law instead (n = 50, weights and both values U[0, 1], capacity 12.5), so that our
        architecture can be compared with PMOCO on PMOCO's own benchmark (item 2). The value features are then not divided
        by R = 100 (the checkpoint records 'dist' and evaluation restores the scaling).
  evalpm: scores checkpoints on PMOCO's 40 exact KP50 instances (data/kp/kp50_fronts.json) exactly as pmoco_budget.py
        eval does: 101 conditions, 'greedy' (argmax decoding, one answer per condition), 'sel' (50 samples, best by the
        mode's own rule), 'arch' (Pareto envelope of all samples and greedy answers).
  'oracle_ext' (item 5): the one-answer-per-price lambda-sweep (extreme points of the front only), next to 'oracle_ws'
        (every supported point, ties included), in both eval and evalpm.
Round 5 (design5A.md) adds the budget RANGE. Until round 4 the budget was z2 >= c * U2 with c in [0, 1]; on PMOCO's
instances the front only occupies z2 in about [0.77, 1.0] * U2, so most conditions collapse onto the max-z1 end.
  --brange front (train, bud/pen only): the budget is z2 >= lo + c (hi - lo), with hi = U2 and lo = z2 at the LP
        optimum of z1, pulled 20% of the range lower (budget_range(): two fractional-knapsack solves, no exact solver).
        The network still receives c. Checkpoint names get 'R' after the mode (budR, pm-penR).
  --remap (eval, evalpm): ALSO scores every unit-trained bud/pen checkpoint with its budgets spread over the same range
        (the network then receives the budget fraction, as in training). Names get '+R' after the mode (pm-bud+R).
  python kp_learn.py train --mode ws --seed 0 --steps 3000 --out ckpt/kp_ws_s0.pt
  python kp_learn.py eval --ckpts ckpt/kp_*.pt --out ev_kp.json
  python kp_learn.py train --mode bud --dist pmoco --seed 0 --steps 15000 --ckpt_at 3000 --out ckpt/kpm_bud_s0.pt
  python kp_learn.py evalpm --ckpts ckpt/kpm_*_t*.pt --out ev_kpm.json"""
import argparse, json, sys, time, numpy as np, torch, torch.nn as nn
import os, sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import repo_paths   # src/repo_paths.py


def supported(P, tol=1e-9):
    """Point i (of a minimisation front P) is supported iff some weights make it a minimiser (ties allowed)."""
    n = len(P); ok = []
    for i in range(n):
        lo, hi, good = 0.0, np.inf, True
        for j in range(n):
            if j == i: continue
            a = P[i][1] - P[j][1]; b = P[i][0] - P[j][0]
            if abs(a) < 1e-15:
                if b > tol: good = False; break
                continue
            bd = -b / a
            if a > 0: hi = min(hi, bd + tol)
            else: lo = max(lo, bd - tol)
        ok.append(good and lo <= hi)
    return np.array(ok)

R = 100
PM_N, PM_CAP = 50, 12.5                   # PMOCO's knapsack benchmark (round 4)


def extreme(P, tol=1e-9):
    """Extreme points (strict vertices of the lower convex hull) of a minimisation front P sorted by first coordinate.
    These are the only answers a lambda-sweep that returns ONE point per price can give (round 4, item 5)."""
    P = [tuple(map(float, p)) for p in P]; o = sorted(range(len(P)), key=lambda i: (P[i][0], P[i][1])); h = []
    sc = max(1.0, max(abs(x) for p in P for x in p)) ** 2
    for i in o:
        x, y = P[i]
        while len(h) >= 2:
            (x1, y1), (x2, y2) = P[h[-2]], P[h[-1]]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= tol * sc: h.pop()
            else: break
        h.append(i)
    ext = np.zeros(len(P), bool); ext[h] = True
    return ext


def instances_pm(H, gen):
    X = torch.rand(H, PM_N, 3, generator=gen)                  # (weight, v1, v2), as in pmoco/pmoco_budget.py
    return X[:, :, 1], X[:, :, 2], X[:, :, 0], torch.full((H,), PM_CAP)


def instances(H, n, gen):
    c1 = torch.randint(1, R + 1, (H, n), generator=gen).float(); c2 = torch.randint(1, R + 1, (H, n), generator=gen).float()
    w = c1 + R / 10; sw = w.sum(1)
    W = (0.25 + 0.25 * torch.rand(H, generator=gen)) * sw
    return c1, c2, w, W


def lp_bound(c, w, W):
    """Fractional knapsack optimum for objective c (upper bound on the integer optimum)."""
    r = c / w; o = r.argsort(1, descending=True)
    cs, ws = c.gather(1, o), w.gather(1, o)
    cw = ws.cumsum(1); full = cw <= W[:, None]
    val = (cs * full).sum(1)
    rem = W - (ws * full).sum(1)
    nxt = (~full).float().argmax(1); has = (~full).any(1)
    frac = torch.where(has, cs.gather(1, nxt[:, None])[:, 0] * (rem / ws.gather(1, nxt[:, None])[:, 0]), torch.zeros_like(rem))
    return val + frac


BUDGET_MODES = ("bud", "pen", "penX")
MARGIN = 0.2                              # round 5: lower end of the budget range pulled 20% of the range below the proxy


def obj2_at_lp1(c1, c2, w, W):
    """Value of objective 2 at the fractional (LP) optimum of objective 1: a cheap proxy for z2 at the max-z1 end."""
    o = (c1 / w).argsort(1, descending=True)
    ws, v2 = w.gather(1, o), c2.gather(1, o)
    frac = ((W[:, None] - (ws.cumsum(1) - ws)) / ws).clamp(0, 1)
    return (frac * v2).sum(1)


def budget_range(c1, c2, w, W):
    """Round 5: the z2 range the front can occupy, from two LP solves. hi = U2 (LP bound on z2);
    lo = z2 at the LP optimum of z1, minus MARGIN * (hi - lo), clamped at 0. Shapes (B,)."""
    hi = lp_bound(c2, w, W); lo0 = obj2_at_lp1(c1, c2, w, W)
    return (lo0 - MARGIN * (hi - lo0)).clamp(min=0.0), hi


def cond_pair(kind, u, c1, c2, w, W, U2):
    """Network input and budget fraction cb (budget: z2 >= cb * U2) for raw conditions u in [0, 1].
      unit : input u, cb = u                       (rounds 1-4)
      front: input u, cb = (lo + u (hi - lo)) / U2 (trained this way, round 5)
      remap: input cb, cb as front                 (a unit-trained model asked for budgets spread over the range)
    u has shape (B,) with one instance per entry, or (G,) with a single instance."""
    if kind == "unit": return u, u
    lo, hi = budget_range(c1, c2, w, W); cb = (lo + u * (hi - lo)) / U2
    return (u if kind == "front" else cb), cb


class Policy(nn.Module):
    def __init__(self, d=64, L=3, heads=4):
        super().__init__()
        self.inp = nn.Linear(4, d)
        self.enc = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True) for _ in range(L)])
        self.film = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, 2 * d * L))
        self.q = nn.Linear(2 * d + 2, d); self.k = nn.Linear(d, d); self.d, self.L = d, L
        self.vscale = float(R)                 # value scale of the input features (1.0 for --dist pmoco, round 4)

    def encode(self, c1, c2, w, W, cond):
        x = torch.stack([c1 / self.vscale, c2 / self.vscale, w / w.max(1, keepdim=True).values, w / W[:, None]], -1)
        h = self.inp(x); B = h.shape[0]
        f = self.film(cond[:, None]).view(B, self.L, 2, self.d)
        for l, lay in enumerate(self.enc):
            h = lay(h); h = h * (1 + f[:, l, 0, None]) + f[:, l, 1, None]
        return h

    def rollout(self, c1, c2, w, W, cond, greedy=False):
        """Returns z1, z2 (B,), sum log-prob (B,)."""
        h = self.encode(c1, c2, w, W, cond); B, n, _ = h.shape
        K = self.k(h); g = h.mean(1)
        dev = h.device
        taken = torch.zeros(B, n, dtype=torch.bool, device=dev); rem = W.clone(); lp = torch.zeros(B, device=dev)
        ent = torch.zeros(B, device=dev); entn = torch.zeros(B, device=dev); nd = torch.zeros(B, device=dev)
        z1 = torch.zeros(B, device=dev); z2 = torch.zeros(B, device=dev)
        for _ in range(n):
            fits = (~taken) & (w <= rem[:, None] + 1e-9)
            alive = fits.any(1)
            if not alive.any(): break
            ctx = torch.cat([g, (h * taken[..., None]).sum(1) / n, (rem / W)[:, None], cond[:, None]], -1)
            q = self.q(ctx)
            logit = 10 * torch.tanh((K @ q[:, :, None])[..., 0] / self.d ** 0.5)
            logit = logit.masked_fill(~fits, -1e9)
            dist = torch.distributions.Categorical(logits=logit)
            a = logit.argmax(1) if greedy else dist.sample()
            lp = lp + torch.where(alive, dist.log_prob(a), torch.zeros(B, device=dev))
            e = torch.where(alive, dist.entropy(), torch.zeros(B, device=dev)); ent = ent + e
            nf = fits.sum(1).float(); multi = alive & (nf > 1)
            entn = entn + torch.where(multi, e / nf.clamp(min=2).log(), torch.zeros(B, device=dev)); nd = nd + multi.float()
            sel = torch.nn.functional.one_hot(a, n).bool() & alive[:, None]
            taken = taken | sel
            rem = rem - (w * sel).sum(1); z1 = z1 + (c1 * sel).sum(1); z2 = z2 + (c2 * sel).sum(1)
        self.last_ent = ent; self.last_entn = (entn / nd.clamp(min=1)).detach()      # diagnostics (round 3)
        return z1, z2, lp


def reward(mode, cond, z1, z2, c1, c2, U2, nu=None, U1=None):
    if mode == "tchI":                    # Tchebycheff to a near-ideal reference: LP bounds, (1, 1) in those units
        a = z1 / U1; b = z2 / U2
        return -torch.maximum(cond * (1 - a), (1 - cond) * (1 - b)) + 1e-3 * (a + b)
    if mode == "penX": mode = "pen"       # same reward as pen; only the training condition law differs
    a = z1 / c1.sum(1); b = z2 / c2.sum(1)
    if mode == "ws": return cond * a + (1 - cond) * b
    eps = cond * U2 / c2.sum(1); viol = (eps - b).clamp(min=0)
    if mode == "bud":                     # lexicographic: infeasible scores below every feasible rollout
        return torch.where(viol > 1e-9, -1.0 - 10 * viol, a)
    if mode == "pen":                     # adaptive EXACT penalty (clamped). A signed Lagrangian a - nu*(eps - b)
        return a - nu * viol              # would be a weighted sum again and reach only the convex hull.
    if mode == "tch":                     # Tchebycheff to the utopia (1, 1) in normalised objectives, augmented
        return -torch.maximum(cond * (1 - a), (1 - cond) * (1 - b)) + 1e-3 * (a + b)
    raise ValueError(mode)


def train(a):
    torch.manual_seed(a.seed); gen = torch.Generator().manual_seed(a.seed); dev = a.device
    at = sorted(set([int(x) for x in getattr(a, "ckpt_at", "").split(",") if x] + [a.steps]))
    stem = a.out[:-3] if a.out.endswith(".pt") else a.out
    net = Policy().to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr); t0 = time.time(); log = []
    pm = getattr(a, "dist", "charkhgard") == "pmoco"
    if pm: net.vscale = 1.0
    NB = 20; nu = torch.full((NB,), 2.0, device=dev)
    for step in range(1, a.steps + 1):
        n = PM_N if pm else int(torch.randint(25, 51, (1,), generator=gen))
        c1, c2, w, W = [t.to(dev) for t in (instances_pm(a.H, gen) if pm else instances(a.H, n, gen))]
        U2 = lp_bound(c2, w, W); U1 = lp_bound(c1, w, W)
        u = torch.rand(a.H, generator=gen)
        cond = (torch.sin(0.5 * torch.pi * u) ** 2 if a.mode == "penX" else u).to(dev)   # penX: arcsine = Beta(1/2, 1/2)
        rep = lambda t: t.repeat_interleave(a.S, 0)
        cin, cb = cond_pair(getattr(a, "brange", "unit") if a.mode in BUDGET_MODES else "unit", cond, c1, c2, w, W, U2)
        z1, z2, lp = net.rollout(rep(c1), rep(c2), rep(w), rep(W), rep(cin))
        with torch.no_grad():
            bins = (rep(cond) * NB).long().clamp(max=NB - 1)
            r = reward(a.mode, rep(cb), z1, z2, rep(c1), rep(c2), rep(U2), nu[bins], U1=rep(U1)).view(a.H, a.S)
            if a.mode in ("pen", "penX"):           # raise the price where the best sample per instance is still infeasible
                eps = (rep(cb) * rep(U2) / rep(c2).sum(1)).view(a.H, a.S); b = (z2 / rep(c2).sum(1)).view(a.H, a.S)
                best = r.argmax(1); feas = ((eps - b).gather(1, best[:, None])[:, 0] <= 1e-9).float()
                hb = bins.view(a.H, a.S)[:, 0]
                for k in hb.unique():
                    nu[k] = (nu[k] * (1.10 if feas[hb == k].mean() < 0.95 else 0.97)).clamp(0.1, 1e4)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
        loss = -(adv * lp.view(a.H, a.S)).mean() - getattr(a, "ent", 0.0) * net.last_ent.mean() / n   # per item, as in the graph trainer
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if step % 100 == 0:
            Z1 = z1.view(a.H, a.S).tolist(); Z2 = z2.view(a.H, a.S).tolist()
            distinct = sum(len(set(zip(x, y))) for x, y in zip(Z1, Z2)) / (a.H * a.S)
            rec = dict(step=step, n=n, mean_r=float(r.mean()), best_r=float(r.max(1).values.mean()),
                       ent=float(net.last_entn.mean()), distinct=distinct, secs=time.time() - t0)
            log.append(rec); print(json.dumps(rec), flush=True)
        if len(at) > 1 and step in at:
            torch.save(dict(state=net.state_dict(), args=vars(a) | dict(tstep=step), log=log), f"{stem}_t{step}.pt")
    if len(at) == 1:
        torch.save(dict(state=net.state_dict(), args=vars(a), log=log), a.out)


# ---------------- evaluation ----------------
def envelope_max(pts):
    """Pareto envelope for maximisation of both coordinates."""
    env = []
    for x, y in sorted(set(pts), key=lambda t: (-t[0], -t[1])):
        if not env or y > env[-1][1]: env.append((x, y))
    return env


SNAP = 1e-4


def snap(par, found, tol=SNAP):
    """Round 8: replace every answer within tol (max-norm) of a Pareto value by that value.  Published solvers and our own
    knapsack model report float32 objective values, while the exact fronts are float64 sums; a Pareto value found
    exactly comes back off by up to about 5e-6 at n = 50 and 3e-5 at n = 200 (float32 accumulation), so the 1e-9 tests in
    metrics() scored it as a miss (rounds 4-7: EMNH, NHDE-P, and our model on PMOCO's law). tol = 1e-4 is above that
    error and below half the smallest gap between two Pareto values of any test instance (2.5e-4 at n = 200).
    Returns (answers, stats) with stats = [exact (<= 1e-9), snapped, near (in (tol, 1e-3]: would be ambiguous), total]."""
    P = np.array(par, float); out = []; st = [0, 0, 0, len(found)]
    for x in found:
        d = np.abs(P - np.asarray(x, float)).max(1); j = int(d.argmin())
        if d[j] <= 1e-9: st[0] += 1; out.append(tuple(P[j]))
        elif d[j] <= tol: st[1] += 1; out.append(tuple(P[j]))
        else:
            if d[j] <= 1e-3: st[2] += 1
            out.append(tuple(map(float, x)))
    return out, st


def metrics(par, sup, found):
    """par: exact front [(z1, z2)] (max); sup: bool mask; found: list of (z1, z2)."""
    P = np.array(par, float); F = np.array(found, float) if len(found) else np.zeros((0, 2)); sup = np.array(sup, bool)
    hit = np.array([bool(len(F)) and bool(np.any((F[:, 0] >= x - 1e-9) & (F[:, 1] >= y - 1e-9))) for x, y in P])
    lo = P.min(0); hi = P.max(0); rng_ = np.maximum(hi - lo, 1e-9)
    def hvol(Q):     # normalised to [0,1]^2 by ideal/nadir of the exact front, reference (-0.1, -0.1)
        Q = (np.array(Q, float) - lo) / rng_; Q = Q[(Q[:, 0] > -0.1) & (Q[:, 1] > -0.1)] if len(Q) else Q
        if not len(Q): return 0.0
        Q = sorted(map(tuple, Q), key=lambda t: -t[0]); v = 0.0; besty = -0.1
        for x, y in Q:
            if y > besty: v += (x + 0.1) * (y - besty); besty = y
        return v
    def regrets(F):
        st, dm, s_ok, d_ok = [], [], [], []
        for x, y in P:
            ok = F[:, 1] >= y - 1e-9 if len(F) else np.zeros(0, bool)          # budget: z2 >= y, maximise z1
            st.append(min(1.0, (x - F[ok, 0].max()) / rng_[0]) if ok.any() else 1.0); s_ok.append(bool(ok.any()))
            ok = F[:, 0] >= x - 1e-9 if len(F) else np.zeros(0, bool)          # budget: z1 >= x, maximise z2
            dm.append(min(1.0, (y - F[ok, 1].max()) / rng_[1]) if ok.any() else 1.0); d_ok.append(bool(ok.any()))
        return np.array(st), np.array(dm), np.array(s_ok), np.array(d_ok)
    st, dm, s_ok, d_ok = regrets(F)
    # anchored: add the front's two lexicographic endpoints (max z1, and max z2), i.e. two single-objective solves
    E = np.vstack([F.reshape(-1, 2), P[P[:, 0].argmax()][None], P[P[:, 1].argmax()][None]])
    sta, dma, _, _ = regrets(E)
    return dict(n=len(P), n_uns=int((~sup).sum()), hit_sup=int((hit & sup).sum()), hit_uns=int((hit & ~sup).sum()),
                hv_ratio=hvol(F) / hvol(P), r1_mean=float(st.mean()), r1_max=float(st.max()), r2_mean=float(dm.mean()), r2_max=float(dm.max()),
                r1_fail=int((~s_ok).sum()), r2_fail=int((~d_ok).sum()),
                r1_feas_max=float(st[s_ok].max()) if s_ok.any() else 1.0, r2_feas_max=float(dm[d_ok].max()) if d_ok.any() else 1.0,
                r1_anc_mean=float(sta.mean()), r1_anc_max=float(sta.max()), r2_anc_mean=float(dma.mean()), r2_anc_max=float(dma.max()))


def evaluate(a):
    from kp_exact import kp_front
    torch.set_num_threads(a.threads); torch.manual_seed(1); dev = a.device
    nets = variants(a, dev)
    gen = torch.Generator().manual_seed(12345); rows = []
    for n in a.sizes:
        for i in range(a.per):
            c1, c2, w, W = instances(1, n, gen)
            Pm, _ = kp_front(w[0].double().numpy(), c1[0].double().numpy(), c2[0].double().numpy(), float(W[0]))
            sup = supported(np.array(Pm)); par = [(-x, -y) for x, y in Pm]       # back to maximisation
            c1, c2, w, W = [t.to(dev) for t in (c1, c2, w, W)]; U2 = lp_bound(c2, w, W); U1 = lp_bound(c1, w, W)
            row = dict(n=n, i=i)
            row["oracle_ws"] = metrics(par, sup, [p for p, s in zip(par, sup) if s])
            ext = extreme(np.array(Pm)); row["oracle_ext"] = metrics(par, sup, [p for p, e in zip(par, ext) if e])
            for name, (net, mode, kind) in nets.items():
                cin, cb = cond_pair(kind, torch.linspace(0, 1, a.G, device=dev), c1, c2, w, W, U2)
                cin, cb = cin.repeat_interleave(a.S), cb.repeat_interleave(a.S)
                rep = lambda t: t.repeat(a.G * a.S, *([1] * (t.dim() - 1)))
                with torch.no_grad():
                    z1, z2, _ = net.rollout(rep(c1), rep(c2), rep(w), rep(W), cin)
                    r = reward("bud" if mode in ("pen", "penX") else mode, cb, z1, z2, rep(c1), rep(c2), rep(U2), U1=rep(U1)).view(a.G, a.S)
                Z1 = z1.view(a.G, a.S).cpu().numpy(); Z2 = z2.view(a.G, a.S).cpu().numpy(); idx = r.argmax(1).cpu().numpy()
                sel = [(float(Z1[g, idx[g]]), float(Z2[g, idx[g]])) for g in range(a.G)]
                allp = list(zip(Z1.ravel().tolist(), Z2.ravel().tolist()))
                row[name + "_sel"] = metrics(par, sup, sel); row[name + "_arch"] = metrics(par, sup, envelope_max(allp))
            rows.append(row); print(n, i, len(par), int((~np.array(sup)).sum()), flush=True)
    summarise_rows(rows, a)


def load_policy(p, dev):
    ck = torch.load(p, map_location=dev); net = Policy().to(dev); net.load_state_dict(ck["state"]); net.eval()
    ar = ck["args"]; pm = ar.get("dist", "charkhgard") == "pmoco"
    if pm: net.vscale = 1.0
    E = ar.get("ent", 0); tag = (("E" if E <= 0.01 else f"E{E:g}") if E > 0 else "") + (f'-t{ar["tstep"]}' if "tstep" in ar else "")
    R_ = "R" if ar.get("brange", "unit") == "front" and ar["mode"] in BUDGET_MODES else ""
    return net, f'{"pm-" if pm else ""}{ar["mode"]}{R_}{tag}_s{ar["seed"]}', ar["mode"]


def variants(a, dev):
    """name -> (net, mode, condition kind). Round 5: front-trained budget models are scored with their own range; with
    --remap every unit-trained budget model is scored twice, as trained ('unit') and spread over the range ('remap')."""
    out = {}
    for p in a.ckpts:
        net, name, mode = load_policy(p, dev); br = torch.load(p, map_location="cpu")["args"].get("brange", "unit")
        if mode not in BUDGET_MODES: out[name] = (net, mode, "unit"); continue
        out[name] = (net, mode, br)
        if br == "unit" and getattr(a, "remap", False):
            pre = "pm-" if name.startswith("pm-") else ""
            out[pre + name[len(pre):].replace(mode, mode + "+R", 1)] = (net, mode, "remap")
    return out


def evaluate_pm(a):
    """Round 4, item 2: our policies on PMOCO's 40 exact KP50 instances, PMOCO's protocol (see module docstring)."""
    torch.set_num_threads(a.threads); torch.manual_seed(1); dev = a.device
    nets = variants(a, dev)
    inst = json.load(open(a.fronts))[:a.inst]; rows = []
    for i, h in enumerate(inst):
        X = np.array(h["X"]); par = [tuple(x) for x in h["pareto"]]; sup = np.array(h["supported"], bool)
        ext = extreme(np.array([(-x, -y) for x, y in par]))
        row = dict(i=i, oracle_ws=metrics(par, sup, [p for p, s in zip(par, sup) if s]),
                   oracle_ext=metrics(par, sup, [p for p, e in zip(par, ext) if e]))
        T = torch.tensor(X, dtype=torch.float32, device=dev)[None]
        w, c1, c2 = T[:, :, 0], T[:, :, 1], T[:, :, 2]; W = torch.full((1,), PM_CAP, device=dev)
        U1 = lp_bound(c1, w, W); U2 = lp_bound(c2, w, W)
        for name, (net, mode, kind) in nets.items():
            cond, cbg = cond_pair(kind, torch.linspace(0, 1, a.G, device=dev), c1, c2, w, W, U2)
            rep = lambda t, k: t.repeat(k, *([1] * (t.dim() - 1)))
            with torch.no_grad():
                g1, g2, _ = net.rollout(rep(c1, a.G), rep(c2, a.G), rep(w, a.G), rep(W, a.G), cond, greedy=True)
                cs = cond.repeat_interleave(a.S); cbs = cbg.repeat_interleave(a.S)
                z1, z2, _ = net.rollout(rep(c1, a.G * a.S), rep(c2, a.G * a.S), rep(w, a.G * a.S), rep(W, a.G * a.S), cs)
                r = reward("bud" if mode in ("pen", "penX") else mode, cbs, z1, z2, rep(c1, a.G * a.S), rep(c2, a.G * a.S),
                           rep(U2, a.G * a.S), U1=rep(U1, a.G * a.S)).view(a.G, a.S)
            Z1 = z1.view(a.G, a.S).cpu().numpy(); Z2 = z2.view(a.G, a.S).cpu().numpy(); idx = r.argmax(1).cpu().numpy()
            gr = list(zip(g1.cpu().numpy().tolist(), g2.cpu().numpy().tolist()))
            sel = [(float(Z1[g, idx[g]]), float(Z2[g, idx[g]])) for g in range(a.G)]
            allp = list(zip(Z1.ravel().tolist(), Z2.ravel().tolist())) + gr
            if a.snap > 0:                                 # round 8: float32 values -> the exact Pareto values they stand for
                row[name + "~raw_greedy"] = metrics(par, sup, gr); row[name + "~raw_sel"] = metrics(par, sup, sel)
                row[name + "~raw_arch"] = metrics(par, sup, envelope_max(allp))      # the round 4-7 scoring, for comparison
                gr, s1 = snap(par, gr, a.snap); sel, s2 = snap(par, sel, a.snap); allp, s3 = snap(par, allp, a.snap)
                row[name + "_snap"] = [x + y + z for x, y, z in zip(s1, s2, s3)]
            row[name + "_greedy"] = metrics(par, sup, gr); row[name + "_sel"] = metrics(par, sup, sel)
            row[name + "_arch"] = metrics(par, sup, envelope_max(allp))
        rows.append(row); print(i, flush=True)
    summarise_rows(rows, a)


def summarise_rows(rows, a):
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]; summ = {}
    for k in keys:
        nn_ = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
        summ[k] = dict(sup_recall=sum(r[k]["hit_sup"] for r in rows) / (nn_ - nu), uns_recall=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1),
                       **{m: (float(np.sum([r[k][m] for r in rows])) if m.endswith("_fail") else float(np.mean([r[k][m] for r in rows])))
                          for m in rows[0][k] if m not in ("n", "n_uns", "hit_sup", "hit_uns")})
        v = summ[k]
        print(f"{k:14s} sup {v['sup_recall']:.2f} uns {v['uns_recall']:.2f} hv {v['hv_ratio']:.3f} "
              f"regret(z2>=b) mean {v['r1_mean']:.3f} max {v['r1_max']:.3f} anchored {v['r1_anc_max']:.3f} fails {v['r1_fail']:.0f} | "
              f"regret(z1>=b) mean {v['r2_mean']:.3f} max {v['r2_max']:.3f} anchored {v['r2_anc_max']:.3f} fails {v['r2_fail']:.0f}")
    for k in [k for k in rows[0] if k.endswith("_snap")]:     # round 8: [exact, snapped, near-but-not-snapped, total]
        t = np.sum([r[k] for r in rows], 0).tolist(); summ[k] = t; print(f"{k}: exact {t[0]}, snapped {t[1]}, near {t[2]}, of {t[3]}")
    json.dump(dict(rows=rows, summary=summ, args=vars(a)), open(a.out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--mode", required=True, choices=["ws", "bud", "pen", "tch", "tchI", "penX"]); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=3000); t.add_argument("--H", type=int, default=16); t.add_argument("--S", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--ent", type=float, default=0.0); t.add_argument("--ckpt_at", default=""); t.add_argument("--threads", type=int, default=1); t.add_argument("--device", default="cpu"); t.add_argument("--out", required=True)
    t.add_argument("--dist", default="charkhgard", choices=["charkhgard", "pmoco"])
    t.add_argument("--brange", default="unit", choices=["unit", "front"], help="round 5: budget range (bud/pen only)")
    e = sp.add_parser("eval"); e.add_argument("--ckpts", nargs="+"); e.add_argument("--sizes", type=int, nargs="+", default=[25, 30, 35, 40, 45, 50])
    e.add_argument("--per", type=int, default=10); e.add_argument("--G", type=int, default=41); e.add_argument("--S", type=int, default=64)
    e.add_argument("--threads", type=int, default=1); e.add_argument("--device", default="cpu"); e.add_argument("--out", required=True)
    e.add_argument("--remap", action="store_true", help="round 5: also score unit-trained budget models over the front range")
    q = sp.add_parser("evalpm"); q.add_argument("--ckpts", nargs="+"); q.add_argument("--fronts", default=os.path.join(repo_paths.DATA, "kp", "kp50_fronts.json"))
    q.add_argument("--inst", type=int, default=40); q.add_argument("--G", type=int, default=101); q.add_argument("--S", type=int, default=50)
    q.add_argument("--threads", type=int, default=1); q.add_argument("--device", default="cpu"); q.add_argument("--out", required=True)
    q.add_argument("--remap", action="store_true", help="round 5: also score unit-trained budget models over the front range")
    q.add_argument("--snap", type=float, default=0.0, help="round 8: snap float32 answers within this distance to the exact Pareto value (1e-4)")
    a = ap.parse_args()
    if a.cmd == "train":
        torch.set_num_threads(a.threads); train(a)
    elif a.cmd == "evalpm":
        evaluate_pm(a)
    else:
        evaluate(a)
