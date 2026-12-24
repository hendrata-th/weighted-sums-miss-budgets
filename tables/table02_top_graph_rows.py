"""Table 2 (top), the two rows on our graph hosts: how many Pareto points the fronts have and what share of them
is unsupported.

    Graph test hosts (48 hosts G(N, rho), N = 10-13)             -          38%
    Large random and SBM hosts, N = 50-200 (best known)       182-706     80-94%

(The other rows of Table 2 - K_N at N = 1000, knapsack, TSP and the published solvers - have their own scripts.)
The 38% is also quoted in Section 7.1 and in Appendix G.2 ("Squared service").

Reads
    results/graph_small_hosts/round01/ev_lin.json           one row per small host: 'oracle_ws' holds the number of
                                                            Pareto points n and of unsupported ones n_uns
    results/graph_large_hosts/round07/e4ref_scores.json     the 20 large hosts; level '+e3' is the strongest reference
                                                            front: n_ref points, uns_share unsupported

    python tables/table02_top_graph_rows.py [--results DIR] [--json FILE]
"""
import sys
from _check import Check, load

c = Check("Table 2 (top), graph rows")
rows = load("graph_small_hosts", "round01", "ev_lin.json")["rows"]
c.add("graph test hosts: number of hosts", "48", str(len(rows)))
c.add("graph test hosts: sizes N", "10–13", f"{min(r['N'] for r in rows)}–{max(r['N'] for r in rows)}")
n = sum(r["oracle_ws"]["n"] for r in rows); nu = sum(r["oracle_ws"]["n_uns"] for r in rows)
c.add("graph test hosts: unsupported share", "38%", 100 * nu / n, "{:.0f}%", note=f"{nu} of {n} Pareto points")
big = [r["levels"]["+e3"] for r in load("graph_large_hosts", "round07", "e4ref_scores.json")]
c.add("large random and SBM hosts: Pareto points", "182–706", f"{min(t['n_ref'] for t in big)}–{max(t['n_ref'] for t in big)}", note=f"{len(big)} hosts")
c.add("large random and SBM hosts: unsupported share", "80–94%",
      f"{100 * min(t['uns_share'] for t in big):.0f}–{100 * max(t['uns_share'] for t in big):.0f}%")
sys.exit(c.done())
