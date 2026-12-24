"""Round 3 (design3A.md): train a conditioned attacker on BIGGER hosts, with checkpoints along the way and diagnostics.
Same model, objectives and REINFORCE update as train.py (rounds 1-2). New:
  --Nmax 48 --Ndist loguniform : host size N per step, log-uniform on {Nmin..Nmax} (each doubling of N gets equal weight)
  --nofeatN                    : drop the size input N/32 (arm bigNF; the rest of the network is size-free already)
  --pmax 1.0                   : allow near-complete hosts in training (arm bigD)
  --host case30 [--init CKPT]  : round 7 (design7A.md, item 2): train on ONE fixed host (an edge list in hosts7.json, via
                                 grid_hosts.adjacency), every step 32 budgets x 32 samples on that host, starting from
                                 the weights of CKPT (K and the size input are taken from CKPT); validation on that host
  --chi auto                   : round 7 (with --host): budgets c ~ U[0, chi(host)] instead of U[0, 1], chi = the top of
                                 the host's front PC range (grid_hosts.chi); the network still sees the budget itself
  --deg 2,5                    : round 6 (design6A.md, item 3, arm 'sparse'): SPARSE training hosts G(N, d/(N-1)) with
                                 mean degree d ~ U[2, 5] instead of p ~ U[pmin, pmax]; validation hosts likewise
  --ckpt_at 2000,4000,8000,12000 : save a checkpoint at each of these steps (<out>_t<step>.pt); the last one is the end
  logging every 100 steps      : policy entropy per vertex / log K ("ent", 1 = uniform over labels) and the fraction of
                                 distinct (Susp, PC) outcomes among the S samples of a host ("distinct", 1 = all differ)
  validation at every checkpoint (no exact fronts needed): fixed held-out G(N,p) hosts at N = 48 and N = 96, p in
                                 [0.3, 0.85]. For the Pareto envelope of all samples we report the mean, over a grid of 41
                                 budgets, of the best normalised Susp with PC/C(N,2) <= phi ('val_dm') and of the best
                                 PC/C(N,2) with Susp/Susp_max <= b ('val_st'); 1 when nothing fits. Lower is better.
  python train3.py --mode pen --K 256 --Nmax 48 --Ndist loguniform --steps 12000 --ckpt_at 2000,4000,8000,12000 --out ../ckpt/g3_big_pen_s0.pt"""
import argparse, time, json, math, torch
from model import Attacker
from tenv import ftab, susp_pc, ref_susp
from objectives import value
from train import random_hosts


def draw_N(a):
    if a.Ndist == "uniform":
        return int(torch.randint(a.Nmin, a.Nmax + 1, (1,)))
    u = float(torch.rand(1)); return int(min(a.Nmax, math.floor(math.exp(math.log(a.Nmin) + u * (math.log(a.Nmax + 1) - math.log(a.Nmin))))))


def val_hosts(device, sizes=(48, 96), per=8, smoke=False, deg=None):
    """Fixed held-out hosts, independent of the training seed. deg = (dmin, dmax): sparse hosts (round 6)."""
    g = torch.Generator().manual_seed(777); out = []
    for N in sizes:
        for _ in range(per):
            u = float(torch.rand(1, generator=g))
            p = 0.3 + 0.55 * u if deg is None else (deg[0] + (deg[1] - deg[0]) * u) / (N - 1)
            U = (torch.rand(N, N, generator=g) < p).float().triu(1); out.append((U + U.T).to(device))
    return out


@torch.no_grad()
def validate(net, hosts, G=21, S=32, grid=41, cmax=1.0):
    net.eval(); res = {}
    phis = torch.linspace(0, cmax, grid)
    for A in hosts:
        N = A.shape[0]; F = ftab("lin", N, A.device)
        c = torch.linspace(0, cmax, G, device=A.device).repeat_interleave(S); Ab = A[None].expand(G * S, N, N).contiguous()
        lab = torch.distributions.Categorical(logits=net(Ab, c)).sample()
        s, pc = susp_pc(Ab, lab, F); sn = (s / ref_susp(Ab[:1], F)[0]).cpu(); pn = (pc / (N * (N - 1) / 2)).cpu()
        dm = torch.stack([torch.where(pn <= f + 1e-9, sn, torch.ones_like(sn)).min() for f in phis]).mean()
        st = torch.stack([torch.where(sn <= b + 1e-9, pn, torch.ones_like(pn)).min() for b in torch.linspace(0, 1, grid)]).mean()
        r = res.setdefault(N, [[], []]); r[0].append(float(dm)); r[1].append(float(st))
    net.train()
    return {f"val_dm_N{N}": sum(v[0]) / len(v[0]) for N, v in res.items()} | {f"val_st_N{N}": sum(v[1]) / len(v[1]) for N, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ws", "tch", "bud", "pen"]); ap.add_argument("--f", default="lin")
    ap.add_argument("--arm", default="big"); ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--H", type=int, default=32); ap.add_argument("--S", type=int, default=32)
    ap.add_argument("--Nmin", type=int, default=8); ap.add_argument("--Nmax", type=int, default=48)
    ap.add_argument("--Ndist", default="loguniform", choices=["uniform", "loguniform"])
    ap.add_argument("--pmin", type=float, default=0.3); ap.add_argument("--pmax", type=float, default=0.85)
    ap.add_argument("--nofeatN", action="store_true"); ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ckpt_at", default=""); ap.add_argument("--val_sizes", default="48,96"); ap.add_argument("--val_per", type=int, default=8)
    ap.add_argument("--deg", default="", help="round 6: 'dmin,dmax' = sparse hosts with mean degree U[dmin, dmax]")
    ap.add_argument("--host", default="", help="round 7: train on this one fixed host (name in hosts7.json)")
    ap.add_argument("--init", default="", help="round 7: start from this checkpoint's weights")
    ap.add_argument("--chi", default="1", help="round 7: budgets on [0, chi]; 'auto' = grid_hosts.chi(host)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ick = torch.load(a.init, map_location="cpu") if a.init else None
    if ick is not None: a.K = ick["args"].get("K", a.K); a.nofeatN = ick["args"].get("nofeatN", a.nofeatN)
    A0 = None
    if a.host:
        from grid_hosts import adjacency
        A0 = torch.tensor(adjacency(a.host), dtype=torch.float32, device=a.device)
    if a.chi == "auto":
        from grid_hosts import chi
        cmax = chi(a.host)
    else:
        cmax = float(a.chi)
    print(json.dumps(dict(host=a.host, init=a.init, cmax=cmax)), flush=True)
    deg = tuple(float(x) for x in a.deg.split(",")) if a.deg else None
    if a.threads: torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); dev = a.device
    net = Attacker(K=a.K, sizefeat=not a.nofeatN).to(dev)
    if ick is not None: net.load_state_dict(ick["state"])
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    NB = 20; nu = torch.full((NB,), 2.0, device=dev)
    at = sorted(set([int(x) for x in a.ckpt_at.split(",") if x] + [a.steps]))
    vh = [A0] if A0 is not None else val_hosts(dev, [int(x) for x in a.val_sizes.split(",")], a.val_per, deg=deg)
    log = []; vals = []; t0 = time.time(); stem = a.out[:-3] if a.out.endswith(".pt") else a.out
    for step in range(1, a.steps + 1):
        N = draw_N(a) if A0 is None else A0.shape[0]; F = ftab(a.f, N, dev)
        if A0 is not None:
            A = A0[None].expand(a.H, N, N).contiguous()
        elif deg is None:
            A = random_hosts(a.H, N, a.pmin, a.pmax, dev)
        else:
            A = random_hosts(a.H, N, deg[0] / (N - 1), min(deg[1] / (N - 1), 1.0), dev)
        c = torch.rand(a.H, device=dev) * cmax
        Ab = A.repeat_interleave(a.S, 0); cb = c.repeat_interleave(a.S, 0)
        logits = net(Ab, cb); dist = torch.distributions.Categorical(logits=logits)
        lab = dist.sample()
        with torch.no_grad():
            s, pc = susp_pc(Ab, lab, F)
            sn = s / ref_susp(Ab, F); pn = pc / (N * (N - 1) / 2)
            bins = (cb / cmax * NB).long().clamp(max=NB - 1)
            r = -value(a.mode, cb, sn, pn, nu[bins] if a.mode == "pen" else None).view(a.H, a.S)
            if a.mode == "pen":
                best = r.argmax(1); feas = ((pn - cb).view(a.H, a.S).gather(1, best[:, None])[:, 0] <= 1e-9).float()
                hb = bins.view(a.H, a.S)[:, 0]
                for b in hb.unique():
                    f = feas[hb == b].mean()
                    nu[b] = (nu[b] * (1.10 if f < 0.95 else 0.97)).clamp(0.1, 1e4)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
        ent = dist.entropy()                                     # (B, N)
        lp = dist.log_prob(lab).sum(-1).view(a.H, a.S)
        loss = -(adv * lp).mean() - a.ent * ent.sum(-1).mean() / N
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                sv = s.view(a.H, a.S).cpu().tolist(); pv = pc.view(a.H, a.S).cpu().tolist()
                distinct = sum(len(set(zip(x, y))) for x, y in zip(sv, pv)) / (a.H * a.S)
            rec = dict(step=step, N=N, mean_r=float(r.mean()), best_r=float(r.max(1).values.mean()),
                       ent=float(ent.detach().mean()) / math.log(a.K), distinct=distinct, secs=time.time() - t0)
            log.append(rec); print(json.dumps(rec), flush=True)
        if step in at:
            v = dict(step=step, **validate(net, vh, cmax=cmax)); vals.append(v); print(json.dumps(v), flush=True)
            args = vars(a) | dict(tstep=step, cmax=cmax)
            torch.save(dict(state=net.state_dict(), args=args, log=log, val=vals), f"{stem}_t{step}.pt")


if __name__ == "__main__":
    main()
