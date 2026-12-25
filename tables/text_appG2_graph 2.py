"""In-text numbers of Appendix G.2 on graphs: "Squared service", "Training length and archive thinning" (the
sentence on the small graph hosts) and "Checkpoint selection". (The paragraph on large hosts against a stronger
reference is in table07_large_hosts.py, the two on real networks in text_sec7_6_real_networks.py.)

Regenerates
  - Squared service, f(k) = k^2, small set-up, 48 small hosts: unsupported share of the fronts, unsupported recall in
    the sel and archive views, worst r_st / r_dm in the sel view, the exact sweep's, seeds that beat the sweep;
  - Training length: points of unsupported recall added by five times longer training (budget-type modes, sel view);
  - Checkpoint selection: correlation, over the 20 (seed, checkpoint) pairs of an arm, between the validation score
    and the regret on K_200. The definition is not recorded with the results; the one used here (Pearson correlation
    of the mean of the stealth and damage validation scores at N = 96 with the larger of the two worst regrets of the
    archive, range over the eight arms of the large set-up) reproduces the printed range; either single N = 96
    score gives the same range within 0.01.

Reads
    results/graph_small_hosts/round01/ev_sq.json, ev_lin.json    small set-up, f(k) = k^2 and f(k) = k
    results/graph_small_hosts/round02/ev_lin.json                default training length (re-scored round-1 policies)
    results/graph_small_hosts/round02_long/ev_lin.json           five times longer training
    results/graph_kn_transfer/round03/kn3_N200_t*.json           large set-up on K_200, four checkpoints
    results/graph_kn_transfer/round03/diag3.json                 validation scores val_st_N96, val_dm_N96 per checkpoint

    python tables/text_appG2_graph.py [--results DIR] [--json FILE]
"""
import glob, json, os, re, sys, collections
import numpy as np
from _check import Check, options, load

MODES = ("ws", "tch", "bud", "pen")


def pool(rows, k):
    """One method over the hosts: recall pooled over all Pareto points, the other scores averaged over the hosts."""
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1))
    for m in rows[0][k]:
        if m not in ("n", "n_uns", "hit_sup", "hit_uns"): out[m] = float(np.mean([r[k][m] for r in rows]))
    return out


def groups(*parts):
    """{group name without the seed: [pooled scores, one per seed]} and the unsupported share of the fronts."""
    rows = load(*parts)["rows"]; g = collections.defaultdict(list)
    for k in rows[0]:
        if isinstance(rows[0][k], dict): g[re.sub(r"_s\d+(?=_|$)", "", k)].append(pool(rows, k))
    return g, sum(r["oracle_ws"]["n_uns"] for r in rows) / sum(r["oracle_ws"]["n"] for r in rows)


mean = lambda vs, m: float(np.mean([v[m] for v in vs]))
c = Check("Appendix G.2 on graphs: squared service, training length, checkpoint selection")

# ---------------------------------------------------------------- Squared service
Q, uq = groups("graph_small_hosts", "round01", "ev_sq.json"); L, ul = groups("graph_small_hosts", "round01", "ev_lin.json"); o = Q["oracle_ws"][0]
c.add("squared service: unsupported share of the Pareto points", "37%", 100 * uq, "{:.0f}%")
c.add("... with f(k) = k", "38%", 100 * ul, "{:.0f}%")
c.add("unsup. recall, sel: ws, tch, bud, pen", "12, 26, 29 and 32%", ", ".join(f"{100 * mean(Q[m + '_sel'], 'uns'):.0f}" for m in MODES[:3]) + f" and {100 * mean(Q['pen_sel'], 'uns'):.0f}%")
c.add("unsup. recall, arch: ws, tch, bud, pen", "34, 37, 44 and 45%", ", ".join(f"{100 * mean(Q[m + '_arch'], 'uns'):.0f}" for m in MODES[:3]) + f" and {100 * mean(Q['pen_arch'], 'uns'):.0f}%")
w = [f"{100 * mean(Q[m + '_sel'], 'st_max'):.1f}/{100 * mean(Q[m + '_sel'], 'dm_max'):.1f}" for m in MODES]
c.add("worst rst/rdm, sel: ws, tch, bud, pen", "12.8/13.9, 7.8/5.5, 6.3/5.3 and 5.5/4.6%", ", ".join(w[:3]) + f" and {w[3]}%")
c.add("exact sweep's worst rst/rdm", "11.7/5.7%", f"{100 * o['st_max']:.1f}/{100 * o['dm_max']:.1f}%")
beat = {m: sum(v["st_max"] < o["st_max"] and v["dm_max"] < o["dm_max"] for v in Q[m + "_sel"]) for m in MODES}
c.add("bud seeds beating the sweep in both directions (sel)", "every seed", "every seed" if beat["bud"] == len(Q["bud_sel"]) else str(beat["bud"]))
c.add("pen seeds beating the sweep in both directions (sel)", "every seed", "every seed" if beat["pen"] == len(Q["pen_sel"]) else str(beat["pen"]))
c.add("tch seeds beating the sweep (sel)", "three of five", {3: "three"}.get(beat["tch"], str(beat["tch"])) + " of " + {5: "five"}.get(len(Q["tch_sel"]), "?"))
c.add("ws seeds beating the sweep (sel)", "no ws seed", "no ws seed" if beat["ws"] == 0 else str(beat["ws"]))
order = lambda G: sorted(MODES, key=lambda m: mean(G[m + "_sel"], "uns"))
c.add("modes in the same order (sel recall) as for f(k) = k", "yes", "yes" if order(Q) == order(L) else "no", note=" < ".join(order(Q)))
c.add("recall lower than for f(k) = k for the conditioned modes (sel and arch)", "yes",
      "yes" if all(mean(Q[f"{m}_{v}"], "uns") < mean(L[f"{m}_{v}"], "uns") for m in ("tch", "bud", "pen") for v in ("sel", "arch")) else "no")

# ---------------------------------------------------------------- Training length (small graph hosts)
S, _ = groups("graph_small_hosts", "round02", "ev_lin.json"); T, _ = groups("graph_small_hosts", "round02_long", "ev_lin.json")
gain = {m: 100 * (mean(T[m + "_sel"], "uns") - mean(S[m + "_sel"], "uns")) for m in MODES}
c.add("five times longer training adds (points of unsup. recall, bud and pen, sel)", "5–9", f"{min(gain['bud'], gain['pen']):.0f}–{max(gain['bud'], gain['pen']):.0f}",
      note="sel view: " + ", ".join(f"{m} {gain[m]:+.1f}" for m in MODES))

# ---------------------------------------------------------------- Checkpoint selection
RES = options()[0]; kn = {}; files = sorted(glob.glob(os.path.join(RES, "graph_kn_transfer", "round03", "kn3_N200_t*.json")))
if not files: sys.exit("no graph_kn_transfer/round03/kn3_N200_t*.json under the results folder")
for f in files:
    for r in json.load(open(f)): kn.update({k: v for k, v in r.items() if k != "N"})
diag = load("graph_kn_transfer", "round03", "diag3.json")
val = {"mean": lambda d: (d["val_st_N96"] + d["val_dm_N96"]) / 2, "stealth": lambda d: d["val_st_N96"], "damage": lambda d: d["val_dm_N96"]}
corr = collections.defaultdict(dict)
for k, v in kn.items():
    mm = re.fullmatch(r"(\w+)-(\w+)-t(\d+)_s(\d+)_arch", k)
    if not mm: continue
    d = diag[f"g3_{mm.group(1)}_{mm.group(2)}_s{mm.group(4)}_t{mm.group(3)}"]
    for name, f in val.items(): corr[name].setdefault(f"{mm.group(1)}-{mm.group(2)}", []).append((f(d), max(v["st_max"], v["dm_max"])))
rho = {name: {arm: float(np.corrcoef(*zip(*xy))[0, 1]) for arm, xy in arms.items()} for name, arms in corr.items()}
x = rho["mean"]
c.add("correlation of the validation score with the N = 200 regret, range over arms", "−0.40 and +0.30",
      f"{min(x.values()):+.2f} and {max(x.values()):+.2f}".replace("-", "−"),
      note=f"{len(x)} arms, 20 pairs each; stealth score alone {min(rho['stealth'].values()):+.2f} to {max(rho['stealth'].values()):+.2f}, "
           f"damage score alone {min(rho['damage'].values()):+.2f} to {max(rho['damage'].values()):+.2f}")
o2 = kn["oracle_ws"]; per = collections.defaultdict(list)
for k, v in kn.items():
    mm = re.fullmatch(r"bigNF-bud-t(\d+)_s\d+_arch", k)
    if mm: per[int(mm.group(1))].append(v)
ok = all(v["st_max"] < o2["st_max"] and v["dm_max"] < o2["dm_max"] for vs in per.values() for v in vs)
c.add("without the size feature every checkpoint of bud beats the sweep on K_200 on every seed", "yes", "yes" if ok else "no",
      note="worst rst / rdm by checkpoint: " + ", ".join(f"{t // 1000}k {100 * mean(per[t], 'st_max'):.1f}/{100 * mean(per[t], 'dm_max'):.1f}" for t in sorted(per)))
sys.exit(c.done())
