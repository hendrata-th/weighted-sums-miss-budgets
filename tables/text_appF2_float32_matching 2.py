"""In-text numbers of Appendix F.2, paragraph "Matching float32 values":
  "The single-precision error is at most 5 · 10^-6 at n = 50 and 3 · 10^-5 at n = 200, and the smallest gap between two
   Pareto values of any test instance is 1.9 · 10^-3, 1.2 · 10^-3 and 2.5 · 10^-4 at n = 50, 100 and 200, so the match
   is unambiguous. Without it, a Pareto value found exactly counts as a miss: for EMNH's returned set on KP50,
   supported recall is 55% unmatched and 82% matched."
(In the strings below '^' stands for the paper's superscript.)

How each number is recomputed.
- Smallest gap: over the 40 instances of data/kp/kp{50,100,200}_fronts.json, the smallest max-norm distance between
  two Pareto values of the same instance.
- Single-precision error: the result files of EMNH and NHDE-P store every raw (float32) answer. An answer within the
  matching tolerance 10^-4 (max-norm) of a Pareto value is taken to be that value; the error reported here is the
  largest distance of such an answer to its Pareto value, over both solvers and all views, per size. Files:
  results/published_solvers/round08/pub8_emnh_kp{50,100,200}.json, pub8_nhde_kp{50,100,200}.json (key 'answers').
- Supported recall of EMNH's returned set on KP50, unmatched and matched: re-scored here from the raw answers in
  results/published_solvers/round08/pub8_emnh_kp50.json (a Pareto value is found if some answer is at least as good
  in both objectives, tolerance 10^-9, as in the evaluation code), without and with the matching. Two cross-checks
  are printed as further rows: the matched recall stored in the same file, and the unmatched recall of the earlier
  evaluation in results/published_solvers/round07/pub_emnh_kp.json, which was scored without matching.

    python tables/text_appF2_float32_matching.py [--results DIR] [--json FILE]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, load, DATA

TOL = 1e-4                                                      # the matching tolerance of the evaluation code


def sci(x, nd):
    """x as 'm · 10^e' with nd decimals in the mantissa."""
    e = int(np.floor(np.log10(x))); m = f"{x / 10 ** e:.{nd}f}"
    if float(m) >= 10: e += 1; m = f"{x / 10 ** e:.{nd}f}"
    return f"{m} · 10^{e}"


def fronts(n):
    with open(os.path.join(DATA, "kp", f"kp{n}_fronts.json")) as f: D = json.load(f)[:40]
    return [np.array(h["pareto"], float) for h in D], [np.array(h["supported"], bool) for h in D]


def nearest(P, answers):
    """Max-norm distance of every answer to the nearest Pareto value, and that value's index."""
    A = np.array(answers, float).reshape(-1, 2)
    d = np.abs(A[:, None, :] - P[None, :, :]).max(-1)
    return d.min(1), d.argmin(1)


def sup_recall(P, sup, answers, match):
    """(supported Pareto values found, supported Pareto values) for one instance."""
    A = np.array(answers, float).reshape(-1, 2)
    if match and len(A):
        d, j = nearest(P, A); A = np.where((d <= TOL)[:, None], P[j], A)
    hit = np.array([bool(len(A)) and bool(np.any((A[:, 0] >= x - 1e-9) & (A[:, 1] >= y - 1e-9))) for x, y in P])
    return int((hit & sup).sum()), int(sup.sum())


def main():
    c = Check("Appendix F.2, matching float32 values")
    F = {n: fronts(n) for n in (50, 100, 200)}

    # ---- largest single-precision error among the matched answers
    err = {}
    for n in (50, 100, 200):
        worst = 0.0
        for m in ("emnh", "nhde"):
            ans = load("published_solvers", "round08", f"pub8_{m}_kp{n}.json")["answers"]
            for view in ans:
                for P, a in zip(F[n][0], ans[view]):
                    if len(a):
                        d, _ = nearest(P, a); d = d[d <= TOL]
                        if len(d): worst = max(worst, float(d.max()))
        err[n] = worst
    c.add("single-precision error, n = 50 (largest distance of a matched answer to its Pareto value)", "5 · 10^-6", sci(err[50], 0), note=f"{err[50]:.3g}")
    c.add("single-precision error, n = 200", "3 · 10^-5", sci(err[200], 0), note=f"{err[200]:.3g}; at n = 100: {err[100]:.3g}")

    # ---- smallest gap between two Pareto values of one instance
    gap = {}
    for n in (50, 100, 200):
        g = []
        for P in F[n][0]:
            d = np.abs(P[:, None, :] - P[None, :, :]).max(-1); d[np.diag_indices(len(P))] = np.inf; g.append(d.min())
        gap[n] = float(min(g))
    for n, p in ((50, "1.9 · 10^-3"), (100, "1.2 · 10^-3"), (200, "2.5 · 10^-4")):
        c.add(f"smallest gap between two Pareto values of an instance, n = {n}", p, sci(gap[n], 1), note=f"{gap[n]:.4g}")
    c.add("claim: the tolerance 10^-4 is above the largest error and below half the smallest gap, at every size", "yes",
          "yes" if all(err[n] < TOL < gap[n] / 2 for n in (50, 100, 200)) else "no")

    # ---- EMNH's returned set on KP50: supported recall without and with the matching
    d8 = load("published_solvers", "round08", "pub8_emnh_kp50.json")
    for match, p in ((False, "55%"), (True, "82%")):
        hs = [sup_recall(P, s, a, match) for P, s, a in zip(F[50][0], F[50][1], d8["answers"]["sel"])]
        c.add(f"EMNH returned set, KP50, supported recall, {'matched' if match else 'unmatched'} (re-scored from the raw answers)", p,
              100 * sum(h for h, _ in hs) / sum(t for _, t in hs), "{:.0f}%")
    rows = d8["rows"]; k = "EMNH_sel"
    c.add("same, matched, as stored in round08/pub8_emnh_kp50.json", "82%",
          100 * sum(r[k]["hit_sup"] for r in rows) / sum(r[k]["n"] - r[k]["n_uns"] for r in rows), "{:.0f}%")
    rows = load("published_solvers", "round07", "pub_emnh_kp.json")["rows"]
    c.add("same, unmatched, as stored in round07/pub_emnh_kp.json", "55%",
          100 * sum(r[k]["hit_sup"] for r in rows) / sum(r[k]["n"] - r[k]["n_uns"] for r in rows), "{:.0f}%")
    return c.done()


if __name__ == "__main__":
    sys.exit(main())
