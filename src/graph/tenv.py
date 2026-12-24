"""Batched, exact evaluation of attacks in torch. Attack = vertex labels; red = host edges between
different labels; PC is the TRUE number of blue-connected pairs (blocks split into blue components)."""
import torch
from math import comb

def ftab(kind, N, device="cpu"):
    k = list(range(N + 1))
    if kind == "lin": v = k
    elif kind == "sq": v = [x * x for x in k]
    elif kind[0] == "c": b = int(kind[1:]); v = [comb(x, b) for x in k]
    else: raise ValueError(kind)
    return torch.tensor(v, dtype=torch.float32, device=device)

def susp_pc(A, lab, F):
    """A: (B,N,N) float {0,1}; lab: (B,N) long; F: (N+1,) table. Returns susp (B,), pc (B,)."""
    B, N, _ = A.shape
    same = (lab[:, :, None] == lab[:, None, :]).float()
    R = A * (1 - same); C = torch.bmm(R, R)
    iu = torch.triu_indices(N, N, 1, device=A.device)
    c = C[:, iu[0], iu[1]].round().long().clamp(max=F.numel() - 1)
    susp = F[c].sum(-1)
    reach = ((A * same) + torch.eye(N, device=A.device)).clamp(max=1)
    for _ in range(max(1, (N - 1).bit_length())):
        reach = (torch.bmm(reach, reach) > 0).float()
    pc = (reach.sum(-1) - 1).sum(-1) / 2
    return susp, pc

def ref_susp(A, F):
    """Susp when every host edge is red (singletons): the maximum, used to normalise."""
    C = torch.bmm(A, A); N = A.shape[1]
    iu = torch.triu_indices(N, N, 1, device=A.device)
    return F[C[:, iu[0], iu[1]].round().long()].sum(-1).clamp(min=1.0)
