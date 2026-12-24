# graph_real_networks

The weighted-sum gap and the learned attackers on real networks: five power grids (MATPOWER cases 30, 39, 57,
118, 300), Zachary's karate club and the Les Misérables co-appearance graph, plus ten sparse random graphs
G(N, M), two per grid with the grid's numbers of vertices and edges (the look-alikes `er_<grid>_<r>`, a
diagnostic). On the grids with exact fronts the generous sweep loses at most 1.4% of pairs; on the karate club it
loses a certified 23%. No learned attacker beats the generous sweep in both directions on any real network.

Paper: Table 12 and Section 7.6; Appendix G.2 (the paragraphs on real networks).

## Hosts and where the reference fronts come from

`data/graph/hosts6.json` holds the seven real networks as edge lists (vertices 0..N-1, parallel lines merged):
the branch tables of MATPOWER's `data/case30.m`, `case39.m`, `case57.m`, `case118.m`, `case300.m` with the buses
numbered in the order of the bus table, the karate club as in `networkx.karate_club_graph()`, and Les Misérables
as in `networkx.les_miserables_graph()` (weights dropped, vertices in that graph's node order).
`data/graph/hosts7.json` adds the ten look-alikes (`src/graph/make_hosts7.py`, seeded).

| Host | Reference front | Made by |
|---|---|---|
| case30, case39 | exact: mixed-integer program, every solve proved optimal | `exact/grid_exact.py`, computed before round 6 (13 and 7 minutes); part `exact` computes them again |
| case57 | exact, the same way | `exact/grid_exact.py` in part `r6` (115 minutes) |
| er_case30_*, er_case39_* | exact, the same way | `exact/grid_exact.py` in part `r7` (26-44 minutes each) |
| karate | best known: stealthsolve + all policy samples + the mixed-integer walk from the high-suspicion end, which its 6-hour limit stopped after the 99 values with Susp ≥ 56 (part `r6`) + the proved Pareto values with Susp ≤ 11 (`exact/karate/karate_low.json`, made by `exact/karate/karate_low.py`; part `r7` adds them) | |
| er_case57_* | best known: stealthsolve + policy samples + the part of the mixed-integer walk done within its 4-hour limit | part `r7` |
| case118, case300, lesmis, er_case118_*, er_case300_* | best known: stealthsolve + policy samples | parts `r6`, `r7` |

stealthsolve is the framework's solver (`ext/stealthsolve`, fetched by `src/fetch_third_party.sh`), called by
`src/graph/grid_hosts.py solve`: a penalised sweep over 20 prices, then up to 101 budget-constrained solves with
the budgets spread over the front's range. The block search of `graph_large_hosts` is not used here. Against a
best known front every regret is a lower bound, for the sweep too. A front counts as exact only when the file
says `"exact": true` and nothing found dominates one of its points.

`data/graph/anchors7.json` gives, per host, the largest PC on stealthsolve's penalised sweep (`pc_top`). The top
of the budget range is χ = min(1, 1.6 · pc_top / C(N,2)) (`grid_hosts.chi`). The entries equal the field `pc_top`
of the `grid_ref_<host>.json` files; `grid_hosts.py anchor` computes them alone.

## Parts

| Part | Round | Trained | Scored, result files |
|---|---|---|---|
| `r6` | 6, item 3 | the sparse arm: hosts G(N, d/(N−1)), d ~ U[2, 5], N = 8..48 log-uniform, 256 labels, no size input, 12000 steps, checkpoints at 4000 and 8000; modes `ws tch bud pen` × seeds 0-4 = 20 runs, `round06/g6_sparse_<mode>_s<seed>_t<step>.pt` | per real host: `grid_ref_<host>.json` (stealthsolve), `grid_exact_<host>.json` (case57 and karate computed; case30 and case39 copied from `results/`), `grid_pol_r6_<host>.json` (the 40 round-3 policies and the 20 sparse ones at 12000 steps, 41 budgets on [0, 1] × 64 samples, 32 for N > 100), `grid_scores.json`; all in `round06/` |
| `r7` | 7, item 2 | per-host training, 3000 steps of mode `bud` on one host (32 budgets × 32 samples a step, 4 × 32 for N > 100), checkpoints at 500, 1000, 2000: `scr` from scratch, `ftR3` from `g3_bigNF_bud_s<seed>_t12000.pt`, `ftR3nm` the same with budgets on [0, 1] (grids only), `ftR6` from `g6_sparse_bud_s<seed>_t12000.pt`; budgets on [0, χ] except in `ftR3nm`; × 7 hosts × seeds 0-4 = 130 runs, `round07/h7_<arm>_<host>_s<seed>_t<step>.pt` | the `r6` files of the real hosts copied into `round07/` (karate's exact file with the Susp ≤ 11 values added); per look-alike `grid_ref_er_*.json` and, for N ≤ 57, `grid_exact_er_*.json`; `grid_pol_r7m_<host>.json` (the 60 older policies, all 17 hosts, budgets on [0, χ]); `grid_pol_r6_er_*.json` (the same on the look-alikes, budgets on [0, 1]); `grid_pol_ft_<host>.json` and `grid_pol_ftu_<host>.json` (every per-host checkpoint on its host, budgets on [0, χ] and on [0, 1]); `grid_scores.json` |
| `exact` | – | – | `exact/grid_exact_case30.json`, `grid_exact_case39.json`, `karate_low.json`, `hosts7.json`, `grid_anchor_<host>.json`, and `check.txt`, which compares each with the copy the repository ships. Runs only when `PARTS` names it. |

`grid_scores.json` is written by `src/graph/grid_hosts.py score` from the files next to it. Its keys:
`<arm>-<mode>-t<step>_s<seed>_<view>` for the samples with tag `r6`, `...@<tag>_<view>` for the other tags;
`st_anc_max`, `dm_anc_max` are the anchored regrets of Table 12; keys ending in `_rng` use the front's PC range
instead of C(N,2).

Read by: `tables/table12_real_networks.py`, `tables/table01_graph_rows.py`, `tables/text_sec7_6_real_networks.py`
(`round07/grid_scores.json`, and for the last one also `round07/grid_exact_*`, `grid_ref_karate.json`,
`grid_pol_*_karate.json`, `grid_pol_r7m_<grid>.json`), `tables/text_appF7_compute.py` (the field `secs`), and the
round summaries `tables/summarise/summarise06.py` and `summarise07.py`.

## Run

    DEVICES="cuda:0 cuda:1" P=8 PCPU=8 experiments/graph_real_networks/run.sh
    SMOKE=1 experiments/graph_real_networks/run.sh                    # CPU, about 4 minutes
    PARTS="exact" PCPU=8 experiments/graph_real_networks/run.sh       # CPU only, about half an hour

`PCPU` is the number of solver jobs at a time (stealthsolve, mixed-integer program); they run beside the GPU
jobs. They need `numba` and `scipy` 1.9 or later (`scipy.optimize.milp`). The round-3 policies must be in
`$CKPT/round03/` first: run [`experiments/graph_small_hosts`](../graph_small_hosts/README.md) into the same `OUT`,
or unpack the release checkpoints.

From the release checkpoints (`ckpt_roundNN.tar`: the final step of every run, `g3_*_t12000.pt`,
`g6_sparse_*_t12000.pt`, `h7_*_t3000.pt`): point `CKPT` at the folder that holds `round03/`, `round06/` and `round07/`. Nothing is trained;
the solvers, the sampling and the scoring run.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 PCPU=8 experiments/graph_real_networks/run.sh

One difference then: `grid_pol_ft_<host>.json` and `grid_pol_ftu_<host>.json` of the original run hold every
per-host checkpoint, also steps 500, 1000 and 2000. From the release checkpoints they hold step 3000 only. The
tables use step 3000 only; the round summary lists the earlier steps, and on the hosts without an exact front
the samples of the earlier steps are part of the best known front. To get them, also unpack
`ckpt_round07_steps.tar`, or train here (leave `round07/` out of `CKPT`, or use a fresh `CKPT`).

## What a rerun reproduces

- `grid_ref_*.json` (stealthsolve) and `hosts7.json` are seeded and come out the same on every machine. An exact
  front that finishes is the same on every machine. A mixed-integer walk that is stopped by its time limit (karate,
  er_case57_*) ends where that machine got to; its points are valid attacks either way, and the proved karate
  values with Susp ≤ 11 are added from `exact/karate/karate_low.json`.
- Policy samples depend on the device and on the order of the checkpoints. The learned columns are worst-case
  regrets of sampled archives, averaged over five seeds, and they move with the draw: in CPU reruns of case30 with
  the original checkpoints the anchored damage regret of the sparse-trained policy came out between 11.6% and
  14.2% over six draws (stored GPU run: 10.8%), the stealth regret between 6.8% and 7.2% (stored: 7.1%).
- The scores are a function of the files next to them: `grid_hosts.py score` on the stored `round06/` or
  `round07/` files writes the stored `grid_scores.json` again.

Solver outputs that already exist in the output folder are kept, so an interrupted run can be started again.

## Original runs

3 GPUs; 8 solver jobs at a time in round 6, 16 in round 7.

| Round | What | Time |
|---|---|---|
| 6 | sparse arm, 20 runs | `ws`, `tch`, `bud` 3.2-4.9 minutes a run, `pen` 22-26 minutes; 3 GPU-hours in all |
| 6 | stealthsolve, 7 hosts | 1.1-8.1 minutes a host, case300 64 minutes |
| 6 | mixed-integer program | case57 115 minutes; karate stopped at its 6-hour limit, which set the wall-clock of the round (6.1 hours) |
| 6 | sampling, 7 jobs | 0.5-0.8 minute a job |
| 7 | per-host training, 130 runs | 1.4-4.2 minutes a run; 5.7 GPU-hours in all |
| 7 | stealthsolve, 10 look-alikes | 1.6-3.2 minutes (N ≤ 57), 18-19 minutes (N = 118), 70-71 minutes (N = 300) |
| 7 | mixed-integer program, 6 look-alikes | 26-44 minutes (N = 30, 39); the two at N = 57 stopped at their 4-hour limit, which set the wall-clock of the round (4.3 hours) |
| 7 | sampling, 41 jobs | 0.2-0.7 minute a job |
| before 6 and 7 | case30, case39 exact fronts; karate values with Susp ≤ 11 | 13 and 7 minutes; 26 minutes |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the designs written before each round:
[design6A.md](../../preregistration/design6A.md) (item 3), [design7A.md](../../preregistration/design7A.md) (item 2).
The karate certificate of Proposition 24 is in `exact/karate/`.
