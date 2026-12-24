"""Table 5 (small graph hosts with exact fronts) and the paragraph "Small hosts with exact fronts" of Section 7.2.

Regenerates
  - Table 5, columns of the small set-up (K = 16 labels, hosts with N <= 14, 4,000 steps): unsupported recall in the
    sel and archive views, worst r_st and r_dm and the hypervolume ratio in the sel view, each as the mean over the
    5 seeds with the seed range; the exact sweep's row; the caption's statements about seed ranges and beat counts;
  - Table 5, last column (large set-up: K = 256 labels, hosts with N <= 48, 12,000 steps): unsupported recall in the
    sel view, as the range over the arms of each mode (with / without the size input, with size-input dropout);
  - Section 7.2, "Small hosts with exact fronts": the weighted-sum learner's recall across set-ups, and how much the
    budget-type learners cut the sweep's worst regret.

Reads
    results/graph_small_hosts/round01/ev_lin.json           small set-up (Table 5, main columns)
    results/graph_small_hosts/round02/ev_linK.json          same set-up with K = 256 labels (text: number of labels)
    results/graph_small_hosts/round02_long/ev_lin.json, ev_linK.json   the same, five times longer (text: 20k steps)
    results/graph_small_hosts/round03/ev_g3_t*.json         large set-up at 2k, 4k, 8k and 12k steps

Each file has one row per host (48 hosts) and, per method and seed, the counts of Pareto points reached and the
regrets. Recall is pooled over the hosts; the regrets and the hypervolume ratio are averaged over the hosts.
Percentages are rounded as the paper prints them (integers for recall, one decimal for regret). A statement of the
form "about x" is counted as reproduced when every recomputed value lies within 15% of x; the values are printed.

    python tables/table05_small_hosts.py [--results DIR] [--json FILE]
"""
import re, sys, collections
import numpy as np
from _check import Check, load

MODES = ("ws", "tch", "bud", "pen")


def pool(rows, k):
    """One method over the hosts: recall pooled over all Pareto points, the other scores averaged over the hosts."""
    n = sum(r[k]["n"] for r in rows); nu = sum(r[k]["n_uns"] for r in rows)
    out = dict(sup=sum(r[k]["hit_sup"] for r in rows) / max(n - nu, 1), uns=sum(r[k]["hit_uns"] for r in rows) / max(nu, 1))
    for m in rows[0][k]:
        if m not in ("n", "n_uns", "hit_sup", "hit_uns"): out[m] = float(np.mean([r[k][m] for r in rows]))
    return out


def groups(*parts):
    """{group name without the seed: [pooled scores, one per seed]} of one result file."""
    rows = load(*parts)["rows"]; g = collections.defaultdict(list)
    for k in rows[0]:
        if isinstance(rows[0][k], dict): g[re.sub(r"_s\d+(?=_|$)", "", k)].append(pool(rows, k))
    return g


def mean_range(vs, m, scale, fmt):
    a = [scale * v[m] for v in vs]
    return fmt.format(np.mean(a)) + " [" + fmt.format(min(a)).rstrip("%") + ", " + fmt.format(max(a)).rstrip("%") + "]"


def disjoint(a, b):
    return max(a) < min(b) or max(b) < min(a)


def about(xs, target, rel=0.15):
    return all(abs(x - target) <= rel * target for x in xs)


c = Check("Table 5 and Section 7.2, small hosts with exact fronts")

# ---------------------------------------------------------------- small set-up (round01)
G = groups("graph_small_hosts", "round01", "ev_lin.json"); o = G["oracle_ws"][0]
c.add("exact sweep: unsup. recall, sel", "0%", 100 * o["uns"], "{:.0f}%")
c.add("exact sweep: unsup. recall, arch", "0%", 100 * o["uns"], "{:.0f}%")
c.add("exact sweep: worst rst", "15.5%", 100 * o["st_max"], "{:.1f}%")
c.add("exact sweep: worst rdm", "8.1%", 100 * o["dm_max"], "{:.1f}%")
c.add("exact sweep: HV ratio", "0.985", o["hv_ratio"], "{:.3f}")
PAPER = {  # mode: (unsup. recall sel, unsup. recall arch, worst rst sel, worst rdm sel, HV ratio sel), as printed
    "ws":  ("12% [11, 13]", "47% [43, 52]", "16.8% [14.9, 18.3]", "17.7% [17.0, 18.8]", "0.963 [0.960, 0.964]"),
    "tch": ("44% [39, 48]", "55% [50, 62]", "7.2% [5.9, 8.7]", "5.2% [4.6, 5.7]", "0.991 [0.989, 0.993]"),
    "bud": ("45% [41, 50]", "62% [56, 69]", "5.9% [4.6, 6.7]", "4.9% [4.0, 5.3]", "0.993 [0.992, 0.995]"),
    "pen": ("50% [46, 56]", "66% [58, 73]", "5.2% [4.2, 6.1]", "4.0% [3.5, 4.9]", "0.995 [0.993, 0.996]"),
}
for m in MODES:
    sel, arch = G[m + "_sel"], G[m + "_arch"]; p = PAPER[m]
    c.add(f"{m}: unsup. recall, sel", p[0], mean_range(sel, "uns", 100, "{:.0f}%"))
    c.add(f"{m}: unsup. recall, arch", p[1], mean_range(arch, "uns", 100, "{:.0f}%"))
    c.add(f"{m}: worst rst, sel", p[2], mean_range(sel, "st_max", 100, "{:.1f}%"))
    c.add(f"{m}: worst rdm, sel", p[3], mean_range(sel, "dm_max", 100, "{:.1f}%"))
    c.add(f"{m}: HV ratio, sel", p[4], mean_range(sel, "hv_ratio", 1, "{:.3f}"))

# caption
ok = all(disjoint([v[k] for v in G["ws_sel"]], [v[k] for v in G[m + "_sel"]])
         for k in ("uns", "st_max", "dm_max", "hv_ratio") for m in ("tch", "bud", "pen"))
c.add("caption: ws seed ranges disjoint from the other modes in every sel column", "yes", "yes" if ok else "no")
ov = [m for m in ("tch", "bud", "pen") if not disjoint([v["uns"] for v in G["ws_arch"]], [v["uns"] for v in G[m + "_arch"]])]
c.add("caption: modes whose archive-recall seed range overlaps that of ws", "tch", ", ".join(ov))
beat = lambda vs: sum(v["st_max"] < o["st_max"] and v["dm_max"] < o["dm_max"] for v in vs)
for m in ("tch", "bud", "pen"):
    for view in ("sel", "arch"):
        c.add(f"caption: {m} seeds beating the sweep in both directions, {view}", "5/5", f"{beat(G[f'{m}_{view}'])}/{len(G[f'{m}_{view}'])}")
c.add("caption: ws archives beating the sweep in both directions", "5/5", f"{beat(G['ws_arch'])}/{len(G['ws_arch'])}")

# ---------------------------------------------------------------- large set-up (round03)
STEPS = (2000, 4000, 8000, 12000)
L = {t: groups("graph_small_hosts", "round03", f"ev_g3_t{t}.json") for t in STEPS}
rec = lambda t, g: 100 * float(np.mean([v["uns"] for v in L[t][g + f"-t{t}_sel"]]))


def arm_range(mode, t=12000):
    a = [rec(t, arm + "-" + mode) for arm in ("big", "bigD", "bigNF") if f"{arm}-{mode}-t{t}_sel" in L[t]]
    return f"{min(a):.0f}–{max(a):.0f}%" if len(a) > 1 else f"{a[0]:.0f}%"


# ws and tch were trained in one arm only (with the size input); the paper prints a range for ws.
ws_ckpt = [rec(t, "big-ws") for t in STEPS]
ws12 = [100 * v["uns"] for v in L[12000]["big-ws-t12000_sel"]]
c.add("large set-up, ws: unsup. recall, sel (range over the 2k-12k checkpoints)", "10–13%", f"{min(ws_ckpt):.0f}–{max(ws_ckpt):.0f}%",
      note="seed means at 2k, 4k, 8k, 12k steps: " + ", ".join(f"{x:.1f}" for x in ws_ckpt)
           + f"; at 12k steps the seed range is {min(ws12):.1f}-{max(ws12):.1f}")
c.add("large set-up, tch: unsup. recall, sel (12k steps)", "42%", arm_range("tch"))
c.add("large set-up, bud: unsup. recall, sel (12k steps, range over arms)", "50–52%", arm_range("bud"))
c.add("large set-up, pen: unsup. recall, sel (12k steps, range over arms)", "53–59%", arm_range("pen"))

# ---------------------------------------------------------------- Section 7.2, "Small hosts with exact fronts"
c.add("text: number of test hosts", "48", str(len(load("graph_small_hosts", "round01", "ev_lin.json")["rows"])))
# "stuck at about 10% unsupported recall per condition, whatever the training length (4k to 20k steps), the number
#  of labels or the training hosts": every weighted-sum run we have, seed means of the sel view
ws_all = {"K=16, 4k": float(np.mean([v["uns"] for v in G["ws_sel"]])),
          "K=256, 4k": float(np.mean([v["uns"] for v in groups("graph_small_hosts", "round02", "ev_linK.json")["wsK256_sel"]])),
          "K=16, 20k": float(np.mean([v["uns"] for v in groups("graph_small_hosts", "round02_long", "ev_lin.json")["ws_sel"]])),
          "K=256, 20k": float(np.mean([v["uns"] for v in groups("graph_small_hosts", "round02_long", "ev_linK.json")["wsK256_sel"]]))}
ws_all.update({f"large, {t // 1000}k": x / 100 for t, x in zip(STEPS, ws_ckpt)})
lo, hi = 100 * min(ws_all.values()), 100 * max(ws_all.values())
c.add("text: ws unsup. recall per condition, every set-up and training length", "about 10%",
      "about 10%" if about([lo, hi], 10) else f"{lo:.0f}–{hi:.0f}%",
      note="; ".join(f"{k}: {100 * v:.1f}" for k, v in ws_all.items()))
sel = {m: (float(np.mean([v["st_max"] for v in G[m + "_sel"]])), float(np.mean([v["dm_max"] for v in G[m + "_sel"]])),
           float(np.mean([v["uns"] for v in G[m + "_sel"]]))) for m in MODES}
ratio = sel["ws"][1] / o["dm_max"]
c.add("text: ws worst rdm against the exact sweep's", "about twice", "about twice" if about([ratio], 2) else f"{ratio:.2f} times",
      note=f"ratio {ratio:.2f}")
c.add("text: ws worst rst is above the sweep's ('slightly above')", "yes", "yes" if sel["ws"][0] > o["st_max"] else "no",
      note=f"{100 * sel['ws'][0]:.1f} against {100 * o['st_max']:.1f}")
half = [100 * sel[m][2] for m in ("tch", "bud", "pen")]
c.add("text: unsupported points reached per condition by tch, bud, pen", "about half",
      "about half" if about(half, 50) else ", ".join(f"{x:.0f}%" for x in half), note="tch, bud, pen: " + ", ".join(f"{x:.1f}%" for x in half))
cut_dm = [100 * (1 - sel[m][1] / o["dm_max"]) for m in ("bud", "pen")]
cut_st = [100 * (1 - sel[m][0] / o["st_max"]) for m in ("bud", "pen")]
c.add("text: bud, pen cut the sweep's worst rdm by", "40–50%", f"{min(cut_dm):.0f}–{max(cut_dm):.0f}%",
      note="bud, pen: " + ", ".join(f"{x:.1f}%" for x in cut_dm))
c.add("text: bud, pen cut the sweep's worst rst by", "about 60%",
      "about 60%" if about(cut_st, 60) else f"{min(cut_st):.0f}–{max(cut_st):.0f}%",
      note="bud, pen: " + ", ".join(f"{x:.1f}%" for x in cut_st))
sys.exit(c.done())
