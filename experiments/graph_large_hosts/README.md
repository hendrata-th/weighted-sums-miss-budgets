# graph_large_hosts

The learned graph attackers on twenty hosts with 50 to 200 vertices, never seen in training: twelve random hosts
G(N, ρ) (N = 50, 100, 200; ρ = 0.5, 0.8; two each, ids 0-11) and eight hosts with two equal communities (weak:
edge probabilities 0.6 inside, 0.4 across; strong: 0.8 and 0.2; N = 100, 200; two each, ids 12-19). The hosts are
fixed by seed and rebuilt on demand (`big_hosts.json` holds the specifications only).

These hosts are too large for an exact front, so every method is scored against the best known front: the
Pareto envelope of everything found on the host. The budget policy's archive beats the weighted-sum sweep in both
directions on all 10 (host, seed) pairs in 8 of the 10 cells of Table 7.

Paper: Table 7 and Section 7.2, "Large random and community hosts"; the sentence of Section 5 on the measured
loss of the sweep; Appendix G.2, "Large hosts against a stronger reference"; Appendix F.6 (the block search).

## Where the reference front comes from

No front here is exact, and none uses the mixed-integer program. The reference of a host is the envelope of

| Source | Tool | Part |
|---|---|---|
| a penalised sweep over 20 prices and 41 budget-constrained solves ("all 61 runs") | stealthsolve, `ext/stealthsolve` (fetched by `src/fetch_third_party.sh`), called by `src/graph/big_hosts.py solve` | `r4` |
| every sample of the 40 policies | `src/graph/big_hosts.py policy` | `r4` |
| a search over block-size vectors, k = 1..12 big blocks, three effort levels | `exact/blocksearch.py` (it also imports two functions of stealthsolve to evaluate its answers) | `r7` |
| the two trivial attacks (nothing removed; every host edge removed) | the scoring scripts | both |

Every learned attacker's regret against this reference is a lower bound on its true regret. The sweep's rows
(`oracle_ws`: every supported point of the reference; `oracle_ext`: its extreme points) are read off the reference
itself, so a stronger reference can move them either way; that is why round 7 added the block search.

## Parts

Nothing is trained here. Both parts use the 40 policies of the large set-up at their final step,
`round03/g3_<arm>_<mode>_s<seed>_t12000.pt` (arms `big`: `ws tch bud pen`; `bigNF`, `bigD`: `bud pen`; seeds 0-4),
trained by [`experiments/graph_small_hosts`](../graph_small_hosts/README.md). No earlier-step checkpoint is
needed, so the release checkpoints are enough.

| Part | Round | What runs | Result files |
|---|---|---|---|
| `r4` | 4, items 3-4 | the 20 host specifications; one stealthsolve front per host (CPU; `--G 41 --L 20 --ils 4`); the 40 policies sampled on every host, 41 budgets × 64 samples (32 for N > 100); scores against the envelope of both | `round04/big_hosts.json`, `big_ref_<id>.json`, `big_pol_t12000_<id>.json`, `big_scores.json` |
| `r7` | 7, item 1 | copies the `r4` files into `round07/`; block search per host, k and effort (20 × 12 × 3 = 720 CPU jobs; restarts and ILS rounds 1, 2 for `e1`; 3, 8 for `e2`; 6, 20 for `e3`); scores at four cumulative reference levels `r4`, `+e1`, `+e2`, `+e3` | `round07/big_block_<effort>_k<k>_<id>.json`, `e4ref_scores.json`, and the copies `big_hosts.json`, `big_ref_<id>.json`, `big_pol_t12000_<id>.json` |

`big_scores.json` is written by `src/graph/big_hosts.py score`, `e4ref_scores.json` by `src/graph/e4ref.py`.
Level `r4` of `e4ref_scores.json` equals `big_scores.json`; Table 7 uses level `+e3`.

Read by: `tables/table07_large_hosts.py` (`round07/e4ref_scores.json`, `round04/big_scores.json`),
`tables/table01_graph_rows.py` and `tables/table02_top_graph_rows.py` (`round07/e4ref_scores.json`),
`tables/text_appF7_compute.py` (the field `secs` of `big_ref_*` and `big_block_*`), and the round summaries
`tables/summarise/summarise04.py` and `summarise07.py`.

## Run

    DEVICES="cuda:0 cuda:1" P=8 PCPU=8 experiments/graph_large_hosts/run.sh
    SMOKE=1 experiments/graph_large_hosts/run.sh                      # CPU, about a minute
    PARTS="r7" PCPU=16 experiments/graph_large_hosts/run.sh           # CPU only

`PCPU` is the number of solver jobs at a time; they run beside the sampling jobs. stealthsolve and the block
search need `numba`.

From the release checkpoints: unpack them, point `CKPT` at the folder that holds `round03/`, and run the same
command. Only sampling, the solvers and scoring run.

    CKPT=/path/to/checkpoints DEVICES=cuda:0 PCPU=8 experiments/graph_large_hosts/run.sh

## What a rerun reproduces

- `big_hosts.json`, `big_ref_<id>.json` and `big_block_*.json` are seeded and come out the same on every machine
  (apart from the field `secs`).
- `big_pol_*.json` depends on the device and on the order of the checkpoints, so a rerun draws other samples. The
  reference envelope contains these samples, so `big_scores.json` and `e4ref_scores.json` move with them: seed
  means of the learned rows by a few tenths of a point, and single reference-dependent entries (number of points,
  the sweep's rows) slightly.
- The scores are a function of the files next to them. To score against the paper's own samples, copy
  `results/graph_large_hosts/round04/big_hosts.json`, `big_ref_*.json` and `big_pol_*.json` into
  `$OUT/graph_large_hosts/round04/` and run `PARTS=r7`: the block search and `e4ref_scores.json` then come out
  identical to the stored files.

Solver outputs that already exist in the output folder are kept, so an interrupted run can be started again.

## Original runs

| Round | What | Time |
|---|---|---|
| 4 | stealthsolve, 20 jobs, 8 at a time | 17 CPU-hours: 0.9-1.0 minute a host at N = 50, 6-10 minutes at N = 100, 78-159 minutes at N = 200; done 2.7 hours after the start |
| 4 | policy sampling, 20 jobs on 3 GPUs | 0.1-0.3 minute a job |
| 7 | block search, 720 jobs, 16 at a time | 23 CPU-hours: `e1` 1.3, `e2` 5.3, `e3` 16.8; one job at most 1.4, 7.1 and 22 minutes; the N = 200 hosts take 92% |
| 4, 7 | scoring | 12 seconds; 1 minute |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the designs written before each round:
[design4A.md](../../preregistration/design4A.md) (items 3-4), [design7A.md](../../preregistration/design7A.md) (item 1).
