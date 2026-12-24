"""Three ways to condition a policy on a point of the frontier. s = Susp/Susp_max, p = PC/C(N,2),
both in [0,1] and both minimised. Lower value = better."""
import torch, math
LOGIT = 7.0                       # weights mu = sigmoid(t), t in [-LOGIT, LOGIT]

def cond_to_mu(c): return torch.sigmoid((2 * c - 1) * LOGIT)

def value(mode, c, s, p, nu=None):
    if mode == "ws":                      # weighted sum: lam*Susp + PC (rescaled); reaches only the hull
        mu = cond_to_mu(c); return mu * s + (1 - mu) * p
    if mode == "tch":                     # Tchebycheff to utopia (0,0), augmented
        mu = cond_to_mu(c); return torch.maximum(mu * s, (1 - mu) * p) + 1e-3 * (s + p)
    if mode == "bud":                     # budget phi = c: min s s.t. p <= c; infeasible is worse than any feasible
        viol = (p - c).clamp(min=0)
        return torch.where(viol > 1e-9, 1.0 + 10.0 * viol, s)
    if mode == "pen":                     # budget with an adaptive EXACT penalty s + nu(c) * (p - c)_+ ; nu is set by
        viol = (p - c).clamp(min=0)       # the trainer per condition bin (see train.py). Clamped on purpose: a signed
        return s + nu * viol              # Lagrangian s + nu*(p - c) is a weighted sum and reaches only the hull.
    raise ValueError(mode)
