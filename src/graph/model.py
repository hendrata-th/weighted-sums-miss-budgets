"""Condition-aware GNN attacker: outputs a categorical distribution over K block labels per vertex.
Symmetry between blocks is broken by random node features resampled for every sample."""
import torch, torch.nn as nn

class Attacker(nn.Module):
    def __init__(self, d=96, L=5, K=16, rdim=8, sizefeat=True):
        super().__init__()
        self.K, self.rdim, self.sizefeat = K, rdim, sizefeat
        self.size_cap = None                    # round 4 (item 6): cap the size input N/32 at test time, e.g. 1.5 = training max
        self.inp = nn.Linear(3 + rdim, d)
        self.cond = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, 2 * d * L))
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(L)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
        self.out = nn.Linear(d, K); self.d, self.L = d, L

    def forward(self, A, c):
        """A: (B,N,N); c: (B,) condition in [0,1]. Returns logits (B,N,K)."""
        B, N, _ = A.shape
        deg = A.sum(-1, keepdim=True)
        x = torch.cat([deg / max(N - 1, 1), deg / deg.mean(1, keepdim=True).clamp(min=1),
                       torch.full_like(deg, (min(N / 32.0, self.size_cap) if self.size_cap else N / 32.0) if self.sizefeat else 0.0),
                       # round 3: arm bigNF drops this size input; round 4: size_cap clamps it
                       torch.randn(B, N, self.rdim, device=A.device)], -1)
        h = self.inp(x)
        film = self.cond(c[:, None]).view(B, self.L, 2, self.d)
        An = A / deg.clamp(min=1)
        for l, (lay, nrm) in enumerate(zip(self.layers, self.norms)):
            m = torch.bmm(An, h); g = h.mean(1, keepdim=True).expand_as(h)
            u = lay(torch.cat([h, m, g], -1))
            u = u * (1 + film[:, l, 0, None, :]) + film[:, l, 1, None, :]
            h = nrm(h + u)
        return self.out(h)


def build(args):
    """Rebuild a policy from the 'args' dict stored in a checkpoint (rounds 1-3)."""
    return Attacker(K=args.get("K", 16), sizefeat=not args.get("nofeatN", False))
