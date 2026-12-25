"""Figure 1: the exact front of K_200 (f(k) = k), supported and unsupported points, the gap between the
balanced partitions B3 and B2, and its scallop.

(a) all Pareto points, supported in blue, unsupported in orange, with the lower convex hull;
(b) the gap between B3 and B2, the worst stealth budget (just below the suspicion of B3) and the regret of
    the generous sweep there;
(c) the same gap as height above the hull edge B3-B2, with the limit curve eta* (dotted).
Drawn at the paper's text width with 7-9 pt type. The front comes from the block-size dynamic program
exact/kn_dp.py; nothing is read from disk.

Run:
    python figures/fig1_kn200_front_scallop.py [N] [out.pdf]      (default N = 200, out = kn200_front_scallop.pdf
                                                                   in the current directory; about 2 s)
Expected output (the numbers of the caption: 7,013 Pareto points, 96% unsupported, 16.7% of pairs,
at most 0.6% of S_max high; the limit curve peaks at 1/243 = 0.41%):
    7013 points, 95.7% unsupported, regret 16.74%, height 0.57%
"""
import sys, math
from math import comb
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exact"))
from kn_dp import kn_best_dp, pareto, classify

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT = sys.argv[2] if len(sys.argv) > 2 else "kn200_front_scallop.pdf"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.dpi": 400})
BLUE, ORANGE, INK, INK2 = "#1f6fc9", "#d2560f", "#191919", "#6B6B6B"

M = comb(N, 2); Smax = N * comb(N - 1, 2)
par = pareto(kn_best_dp(N)); sup, ext = classify(par)
P = np.array([pc / M for pc, _ in par]); E = np.array([s / Smax for _, s in par])
sup = np.array(sup); ext = np.array(ext)

def nb(k):
    m, j = divmod(N, k); return [m + 1] * j + [m] * (k - j)
def nu(sizes): return sum(comb(s, 2) for s in sizes) / M, sum(s * comb(N - s, 2) for s in sizes) / Smax
B2, B3, B4 = nu(nb(2)), nu(nb(3)), nu(nb(4))
sig = B3[1] - 1e-9
pb = P[np.where(E <= sig)[0][0]]
lo, hi = B3[0], B2[0]
chord = lambda x: B3[1] + (B2[1] - B3[1]) * (x - lo) / (hi - lo)
mm = (P >= lo - 1e-12) & (P <= hi + 1e-12)
H = 100 * (E - chord(P))

def g(q):  # limit curve eta*(q)
    if q <= 0: return 1.0
    if q >= 0.5: return (1 - q) / 2
    k = int(math.floor(1 / q))
    if abs(1 / q - k) < 1e-12: return (1 - 1 / k) ** 2
    A, B, C = k * (k + 1), -2 * k, 1 - q
    u = (-B + math.sqrt(B * B - 4 * A * C)) / (2 * A); v = 1 - k * u
    return 1 - 2 * q + k * u ** 3 + v ** 3

def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.75), gridspec_kw=dict(wspace=0.45))
XL = "connected pairs, PC/$\\binom{N}{2}$"; YS = "suspicion, Susp/$S_{\\max}$"

ax = axs[0]
ax.scatter(P[~sup], E[~sup], s=2.5, color=ORANGE, lw=0, zorder=2)
ax.scatter(P[sup], E[sup], s=7, color=BLUE, lw=0, zorder=3)
ax.plot(P[ext], E[ext], color=INK, lw=0.7, zorder=1)
for (x, y), nm, off in [(B2, "$B_2$", (4, 3)), (B3, "$B_3$", (-13, -10)), (B4, "$B_4$", (-13, -10))]:
    ax.annotate(nm, (x, y), xytext=off, textcoords="offset points", color=INK, fontsize=8)
x0, x1, y0, y1 = 0.28, 0.53, 0.22, 0.51
ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK2, lw=0.7, ls="--"))
ax.annotate("(b)", (x1, y1), xytext=(2, 1), textcoords="offset points", color=INK2, fontsize=7)
ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
ax.set_xlabel(XL); ax.set_ylabel(YS); ax.set_title(f"{100*(~sup).mean():.0f}% unsupported"); letter(ax, "a")

ax = axs[1]
m = (P >= x0) & (P <= x1)
qs = np.linspace(x0, x1, 600)
ax.plot(qs, [g(q) for q in qs], color=INK2, lw=0.8, ls=":", zorder=1)
ax.scatter(P[m & ~sup], E[m & ~sup], s=5, color=ORANGE, lw=0, zorder=2)
ax.scatter(P[m & sup], E[m & sup], s=14, color=BLUE, lw=0, zorder=3)
ax.plot([B3[0], B2[0]], [B3[1], B2[1]], color=INK, lw=0.7, zorder=1)
ax.annotate("$B_3$", B3, xytext=(-13, -13), textcoords="offset points", color=INK, fontsize=8)
ax.annotate("$B_2$", B2, xytext=(-16, -9), textcoords="offset points", color=INK, fontsize=8)
ax.axhline(sig, color=INK2, lw=0.6, ls="--", zorder=0)
ax.annotate("", xy=(B2[0], sig + 0.022), xytext=(pb, sig + 0.022),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
ax.text((pb + B2[0]) / 2, sig + 0.032, f"{100*(B2[0]-pb):.1f}% of pairs", ha="center", va="bottom", color=INK, fontsize=7)
ax.text(x1 - 0.004, sig - 0.008, "worst stealth\nbudget", ha="right", va="top", color=INK2, fontsize=7)
ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
ax.set_xlabel(XL); ax.set_ylabel(YS); ax.set_title("Sweep loses 1/6 here"); letter(ax, "b")

ax = axs[2]
qs = np.linspace(1 / 3, 0.5, 600)
ell = lambda q: 4 / 9 - (7 / 6) * (q - 1 / 3)
ax.plot(qs, [100 * (g(q) - ell(q)) for q in qs], color=INK2, lw=0.8, ls=":", zorder=1)
ax.scatter(P[mm & ~sup], H[mm & ~sup], s=4, color=ORANGE, lw=0, zorder=2)
ax.scatter(P[mm & sup], H[mm & sup], s=14, color=BLUE, lw=0, zorder=3)
ax.axhline(0, color=INK, lw=0.7)
ax.annotate("$B_3$", (lo, 0), xytext=(-3, -11), textcoords="offset points", color=INK, fontsize=8)
ax.annotate("$B_2$", (hi, 0), xytext=(-6, -11), textcoords="offset points", color=INK, fontsize=8)
ax.set_xlabel(XL); ax.set_ylabel("height above hull (% of $S_{\\max}$)")
ax.set_title(f"At most {H[mm].max():.1f}% high")
ax.set_xlim(lo - 0.012, hi + 0.012); ax.set_ylim(-0.13, max(0.6, H[mm].max() * 1.2)); letter(ax, "c")

handles = [Line2D([], [], ls="", marker="o", ms=4, mfc=BLUE, mec=BLUE, label="supported"),
           Line2D([], [], ls="", marker="o", ms=2.2, mfc=ORANGE, mec=ORANGE, label="unsupported"),
           Line2D([], [], color=INK, lw=0.7, label="lower convex hull"),
           Line2D([], [], color=INK2, lw=0.8, ls=":", label="limit curve ($N\\to\\infty$)")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=4,
           handletextpad=0.4, columnspacing=1.4)
fig.savefig(OUT)
print(f"{len(P)} points, {100*(~sup).mean():.1f}% unsupported, regret {100*(B2[0]-pb):.2f}%, height {H[mm].max():.2f}%")
