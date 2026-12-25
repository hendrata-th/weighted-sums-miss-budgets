"""Interval conjecture, brute force on small hosts (Chung-Lu expected objectives, f(k) = k).

Paper: Section 9, Limitations: optimal attacks on Chung-Lu hosts with continuous degree weights are assumed to "split
the vertices into intervals of the degree order, a conjecture we have checked only by brute force on small hosts".

For every PC value, the minimum expected suspicion over ALL set partitions is compared with the minimum over partitions
into contiguous intervals of the h-order (ivdp.py). All set partitions are enumerated for small n; the weights are
distinct (continuous power law, random uniform, random lognormal). This tests the statement per PC value, which is
what the front needs; it does not test the stronger statement for every block-size profile.

  python sorting_check.py              # n = 7, ..., 11 (46 hosts; up to 678,570 partitions each): about 1 minute

Expected output: one line per host with "max |brute - interval| / Smax" of order 1e-16 (rounding), and the last line
"46 hosts, worst relative difference 1.21e-15".
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ivdp import ivdp

def partitions(n):
    """restricted growth strings"""
    a = [0] * n; m = [0] * n
    def rec(i, mx):
        if i == n: yield a; return
        for v in range(mx + 2):
            a[i] = v; yield from rec(i + 1, max(mx, v))
    a[0] = 0; yield from rec(1, 0)

def brute(h):
    n = len(h); c = 1 / h.max() ** 2; H = h.sum(); Q = (h * h).sum(); M = n * (n - 1) // 2
    best = np.full(M + 1, np.inf)
    for rgs in partitions(n):
        k = max(rgs) + 1; HB = np.zeros(k); QB = np.zeros(k); S = np.zeros(k, int)
        for v, b in enumerate(rgs): HB[b] += h[v]; QB[b] += h[v] ** 2; S[b] += 1
        pc = int((S * (S - 1) // 2).sum()); cost = float((0.5 * c * c * QB * ((H - HB) ** 2 - (Q - QB))).sum())
        if cost < best[pc]: best[pc] = cost
    return best

rng = np.random.default_rng(1); worst = 0.0; cases = 0
for n in (7, 8, 9, 10, 11):
    hosts = []
    for g in (0.1, 0.5, 1.0, 2.0):
        x = 0.1 + 0.9 * (np.arange(n) + 0.5) / n; hosts.append((f'power g={g}', x ** (-g)))
    for r in range(3 if n < 11 else 1):
        hosts.append(('uniform[0.2,1]', rng.uniform(0.2, 1, n))); hosts.append(('lognormal s=1', np.exp(rng.normal(0, 1, n))))
    for name, h in hosts:
        h = np.sort(h)[::-1].copy(); b = brute(h); d = ivdp(h); ok = np.isfinite(b)
        rel = np.abs(b[ok] - d[ok]).max() / max(b[ok].max(), 1e-12); worst = max(worst, rel); cases += 1
        print(f'n={n:2d} {name:16s} PC values {ok.sum():3d}  max |brute - interval| / Smax = {rel:.2e}  interval finite where brute finite: {np.isfinite(d[ok]).all()}', flush=True)
print(f'{cases} hosts, worst relative difference {worst:.2e}')
