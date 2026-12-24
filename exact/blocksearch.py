"""Round 7 (design7A.md), item 1: a dedicated reference solver for f(k) = k on large dense hosts.

For f(k) = k, Susp = sum over vertices w of C(dR(w), 2), where dR(w) is the number of red host edges at w (red = host edges
between different blocks). So Susp depends only on red degrees, and the change from moving one vertex costs O(deg).
On a dense host every block of a good attack is connected, so PC = sum over blocks of C(size, 2) depends only on the
block SIZES. The front is therefore traced by solving, for each size vector, min Susp over labellings with those sizes.

Size vectors (the shape of the K_N front, Theorem S and the scallops): k near-equal big blocks plus one block of size r,
r = 0 .. ceil(N/(k+1)), for each k in --ks (one job per host and k). k = 1 gives every two-block partition (N - r, r).

Search for one size vector: swap local search (exchanging two vertices keeps the sizes), from
  - a warm start: the best labelling of the previous size vector in the family, with one vertex moved to the small
    block (the cheapest such move), and
  - R random starts,
each followed by iterated local search (random swaps, then swap local search; keep if better).
Every returned point is re-evaluated from scratch with stealthsolve.susp_pc after splitting blocks into host
components, so (PC, Susp) are exact values of a real attack.
  python blocksearch.py --res ../results --ids 8 --ks 1 2 3 --R 3 --ils 8 --tag e2
"""
import argparse, json, os, time, numpy as np
from numba import njit


@njit(cache=True)
def _init(A, deg, lab, k):
    N = A.shape[0]; nb = np.zeros((N, k), np.int64)
    for v in range(N):
        for w in range(N):
            if A[v, w]: nb[v, lab[w]] += 1
    dR = np.empty(N, np.int64)
    for v in range(N): dR[v] = deg[v] - nb[v, lab[v]]
    s = 0
    for v in range(N): s += dR[v] * (dR[v] - 1) // 2
    return nb, dR, s


@njit(cache=True)
def _move(A, adj, deg, lab, nb, dR, v, b):
    """Move v to block b, update nb and dR; return the exact change of Susp (f = k)."""
    a = lab[v]
    if a == b: return 0
    d = 0
    nv = deg[v] - nb[v, b]                     # new red degree of v
    d += nv * (nv - 1) // 2 - dR[v] * (dR[v] - 1) // 2
    dR[v] = nv
    for i in range(deg[v]):
        w = adj[v, i]
        if lab[w] == a:                        # vw becomes red
            d += dR[w]; dR[w] += 1
        elif lab[w] == b:                      # vw becomes blue
            dR[w] -= 1; d -= dR[w]
        nb[w, a] -= 1; nb[w, b] += 1
    lab[v] = b
    return d


@njit(cache=True)
def _swap_ls(A, adj, deg, lab, nb, dR, s, seed, max_rounds):
    """First-improvement swap local search: exchange u and v in different blocks if Susp drops."""
    N = A.shape[0]; np.random.seed(seed)
    for rnd in range(max_rounds):
        improved = False
        order = np.random.permutation(N)
        for iu in range(N):
            u = order[iu]
            for v in range(N):
                a = lab[u]; b = lab[v]
                if a == b: continue
                d = _move(A, adj, deg, lab, nb, dR, u, b)
                d += _move(A, adj, deg, lab, nb, dR, v, a)
                if d < 0:
                    s += d; improved = True
                else:
                    _move(A, adj, deg, lab, nb, dR, v, b); _move(A, adj, deg, lab, nb, dR, u, a)
        if not improved: break
    return s


@njit(cache=True)
def _ils(A, adj, deg, lab, k, seed, ils, max_rounds):
    N = A.shape[0]; np.random.seed(seed)
    nb, dR, s = _init(A, deg, lab, k)
    s = _swap_ls(A, adj, deg, lab, nb, dR, s, seed, max_rounds)
    best = lab.copy(); bs = s
    for r in range(ils):
        cur = best.copy(); m = 2 + np.random.randint(max(2, N // 10))
        for t in range(m):                     # random swaps keep the sizes
            u = np.random.randint(N); v = np.random.randint(N)
            if cur[u] != cur[v]:
                x = cur[u]; cur[u] = cur[v]; cur[v] = x
        nb2, dR2, s2 = _init(A, deg, cur, k)
        s2 = _swap_ls(A, adj, deg, cur, nb2, dR2, s2, seed + 7 * r + 1, max_rounds)
        if s2 < bs: best = cur.copy(); bs = s2
    lab[:] = best
    return bs


@njit(cache=True)
def _grow_small(A, adj, deg, lab, k, small, src_big):
    """Move the cheapest vertex from block src_big into block 'small' (warm start for the next size vector)."""
    N = A.shape[0]; nb, dR, s = _init(A, deg, lab, k)
    bd = 1 << 60; bv = -1
    for v in range(N):
        if lab[v] != src_big: continue
        d = _move(A, adj, deg, lab, nb, dR, v, small); _move(A, adj, deg, lab, nb, dR, v, src_big)
        if d < bd: bd = d; bv = v
    lab[bv] = small


def sizes_vector(N, k, r):
    big = N - r; base, extra = divmod(big, k)
    return [base + (1 if i < extra else 0) for i in range(k)] + ([r] if r > 0 else [])


def random_labels(sizes, rng):
    lab = np.concatenate([np.full(sz, b, np.int64) for b, sz in enumerate(sizes)]); rng.shuffle(lab); return lab


def family_front(A, ks, R, ils, rng, max_rounds=30, log=None):
    """Return a list of (labels, sizes) over the family k in ks, r = 0..ceil(N/(k+1)) (one warm-start chain per k)."""
    N = A.shape[0]; adj = np.full((N, N), -1, np.int64); deg = A.sum(1).astype(np.int64)
    for v in range(N):
        nbr = np.nonzero(A[v])[0]; adj[v, :len(nbr)] = nbr
    out = []
    for k in ks:
        prev = None; t0 = time.time()
        for r in range(0, -(-N // (k + 1)) + 1):
            sz = sizes_vector(N, k, r)
            if min(sz) <= 0: break
            kk = len(sz); cands = []
            if prev is not None:                 # warm start: previous best with its cheapest vertex moved to the small block
                w = prev.copy(); cnt = np.bincount(w, minlength=kk); big = int(np.argmax(cnt[:k]))
                _grow_small(A, adj, deg, w, kk, kk - 1, big)
                if np.array_equal(np.sort(np.bincount(w, minlength=kk)), np.sort(np.array(sz))): cands.append(w)
            for i in range(R): cands.append(random_labels(sz, rng))
            best, bs = None, None
            for lab in cands:
                lab = lab.copy(); s = _ils(A, adj, deg, lab, kk, int(rng.integers(1 << 30)), ils, max_rounds)
                if bs is None or s < bs: best, bs = lab, s
            out.append((best.copy(), sz)); prev = best
        if log: log(f"  k={k}: {time.time() - t0:.0f}s")
    return out


def cmd_run(a):
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); import repo_paths   # src/repo_paths.py
    from stealthsolve import ftable, susp_pc, split_components
    from big_hosts import adjacency
    hs = json.load(open(os.path.join(a.res, "big_hosts.json")))
    for i in a.ids:
        h = hs[i]; A = adjacency(h); N = h["N"]; F = ftable("lin", N)
        for k in a.ks:
            rng = np.random.default_rng([h["seed"], 77, a.seed, k]); t0 = time.time()
            fam = family_front(A, [k], a.R, a.ils, rng, log=lambda s: print(s, flush=True))
            pts = []
            for lab, sz in fam:
                lab2 = split_components(A, lab); s, pc = susp_pc(A, lab2, F); pts.append((int(pc), float(s)))
            out = dict(id=i, k=k, secs=time.time() - t0, R=a.R, ils=a.ils, pts=pts)
            json.dump(out, open(os.path.join(a.res, f"big_block_{a.tag}_k{k}_{i}.json"), "w"))
            print(i, N, "k", k, f"{out['secs']:.0f}s", len(pts), "points", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join("..", "results"))
    ap.add_argument("--ids", type=int, nargs="+", required=True); ap.add_argument("--ks", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--R", type=int, default=4); ap.add_argument("--ils", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="b")
    cmd_run(ap.parse_args())
