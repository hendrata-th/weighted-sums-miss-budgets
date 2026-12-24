"""Train a conditioned attacker with REINFORCE and a shared per-instance baseline (POMO-style).
  python train.py --mode bud --f lin --steps 3000 --out ckpt_bud_lin.pt [--device cuda] [--threads 4]
Hosts are fresh G(N,p) draws every step: N uniform in [Nmin,Nmax], p uniform in [pmin,pmax]."""
import argparse, time, json, torch
from model import Attacker
from tenv import ftab, susp_pc, ref_susp
from objectives import value

def random_hosts(H, N, pmin, pmax, device):
    p = torch.empty(H, 1, 1, device=device).uniform_(pmin, pmax)
    U = (torch.rand(H, N, N, device=device) < p).float().triu(1)
    return U + U.transpose(1, 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ws", "tch", "bud", "pen"]); ap.add_argument("--f", default="lin")
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--H", type=int, default=32); ap.add_argument("--S", type=int, default=32)
    ap.add_argument("--Nmin", type=int, default=8); ap.add_argument("--Nmax", type=int, default=14)
    ap.add_argument("--pmin", type=float, default=0.3); ap.add_argument("--pmax", type=float, default=0.85)
    ap.add_argument("--K", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); dev = a.device
    net = Attacker(K=a.K).to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    NB = 20; nu = torch.full((NB,), 2.0, device=dev)          # 'pen' mode: one penalty price per condition bin
    log = []; t0 = time.time()
    for step in range(1, a.steps + 1):
        N = int(torch.randint(a.Nmin, a.Nmax + 1, (1,))); F = ftab(a.f, N, dev)
        A = random_hosts(a.H, N, a.pmin, a.pmax, dev)
        c = torch.rand(a.H, device=dev)
        Ab = A.repeat_interleave(a.S, 0); cb = c.repeat_interleave(a.S, 0)
        logits = net(Ab, cb); dist = torch.distributions.Categorical(logits=logits)
        lab = dist.sample()
        with torch.no_grad():
            s, pc = susp_pc(Ab, lab, F)
            sn = s / ref_susp(Ab, F); pn = pc / (N * (N - 1) / 2)
            bins = (cb * NB).long().clamp(max=NB - 1)
            r = -value(a.mode, cb, sn, pn, nu[bins] if a.mode == "pen" else None).view(a.H, a.S)
            if a.mode == "pen":           # adaptive price: raise nu where the best sample per host is still infeasible
                best = r.argmax(1); feas = ((pn - cb).view(a.H, a.S).gather(1, best[:, None])[:, 0] <= 1e-9).float()
                hb = bins.view(a.H, a.S)[:, 0]
                for b in hb.unique():
                    f = feas[hb == b].mean()
                    nu[b] = (nu[b] * (1.10 if f < 0.95 else 0.97)).clamp(0.1, 1e4)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
        lp = dist.log_prob(lab).sum(-1).view(a.H, a.S)
        loss = -(adv * lp).mean() - a.ent * dist.entropy().sum(-1).mean() / N
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if step % 100 == 0:
            rec = dict(step=step, N=N, mean_r=float(r.mean()), best_r=float(r.max(1).values.mean()), secs=time.time() - t0)
            log.append(rec); print(json.dumps(rec), flush=True)
    torch.save(dict(state=net.state_dict(), args=vars(a), log=log), a.out)

if __name__ == "__main__": main()
