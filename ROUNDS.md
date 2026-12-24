# Rounds, experiments and paper sections

The experiments of the paper ran in eleven batches, called rounds here and "batches" in Appendix F.7 of the paper.
This repository is organised by experiment, not by round: one experiment usually collects several rounds, and one
round usually fed several experiments. This file is the cross-reference.

- Each round has a design document written before it ran: `preregistration/designNA.md` (dates and sources of the
  dates are in `preregistration/README.md`).
- Each experiment has a run script, `experiments/<name>/run.sh`, with one part per round (`PARTS="r3 r4"`), and the
  predictions that concern it, quoted from the design documents, in `experiments/<name>/PREDICTIONS.md`.
- Result files keep the round in their path: `results/<experiment>/roundNN/<file>`. The summary each round printed
  is in `results/summaries/roundNN_*`, and `tables/summarise/summariseNN.py` recomputes it from the result files.

## Round → experiments → paper

| Round | Design document | Run | What it ran | Experiments (`experiments/<name>`) | Paper |
|---|---|---|---|---|---|
| 1 | `design1A.md` | 2 Dec 2026 | Four conditionings (ws, tch, bud, pen), five seeds: graph policies on small hosts with two detectors; the knapsack model; a first transfer test on K_N | `graph_small_hosts`, `knapsack_own_model`, `graph_kn_transfer` | Table 5 (small set-up); App. G.2 "Squared service" |
| 2 | `design2A.md` | 3 Dec 2026 | Anchored scoring; knapsack modes tchI and penX; 256-label graph policies; a run five times longer (`round02_long`) | `graph_small_hosts`, `knapsack_own_model`, `graph_kn_transfer` | Table 5 (small set-up), Table 8; App. G.2 "Anchoring", "Training length and archive thinning" |
| 3 | `design3A.md` | 5 Dec 2026 | Graph policies trained on hosts up to N = 48, with and without the size input; transfer to K_N; knapsack training length and entropy bonus; first PMOCO fine-tunes | `graph_small_hosts`, `graph_kn_transfer`, `knapsack_own_model`, `knapsack_pmoco_kp50` | Table 5 (large set-up), Table 6; App. G.2 |
| 4 | `design4A.md` | 7 Dec 2026 | PMOCO from scratch and long fine-tunes with budget losses; the knapsack model on PMOCO's instances; twenty large hosts against the solver's front; size input clamped on K_N; larger entropy bonuses | `knapsack_pmoco_kp50`, `graph_large_hosts`, `graph_kn_transfer`, `knapsack_own_model` | Table 9 (budgets on [0, U2]), Table 7, Table 6 (clamped rows); App. G.2 |
| 5 | `design5A.md` | 8 Dec 2026 | Knapsack budgets drawn from the front's range: old checkpoints re-scored, PMOCO and the knapsack model retrained | `knapsack_pmoco_kp50`, `knapsack_own_model` | Table 9 (front-range rows); App. G.2 "Budget range on PMOCO" |
| 6 | `design6A.md` | 8 Dec 2026 | Two more seeds for PMOCO's from-scratch controls and the joint evaluation; PMOCO on bi-objective TSP, n = 13; five power grids and two social networks | `knapsack_pmoco_kp50`, `tsp13`, `graph_real_networks` | Table 9, Table 11, Table 12; Secs. 7.5, 7.6; App. G.2 |
| 7 | `design7A.md` | 9 Dec 2026 | Block-search reference fronts for the large hosts; real networks with budgets on the front's range, per-host fine-tuning, sparse random controls; EMNH and NHDE-P against exact fronts | `graph_large_hosts`, `graph_real_networks`, `published_solvers` | Table 7, Table 12; Sec. 7.6; App. G.2 |
| 8 | `design8A.md` | 10 Dec 2026 | Knapsack with 100 and 200 items: published solvers, NSGA-II, fine-tuned fixes, zero-shot transfer; everything re-scored after the float32 matching fix | `published_solvers`, `knapsack_100_200`, `knapsack_pmoco_kp50` | Tables 2-4, Sec. 7.1; App. F.2; Table 13; the "Ours" rows of Table 9 |
| 9 | `design9A.md` | 11 Dec 2026 | 30k-step fine-tunes at 100 and 200 items; conditions packed near the ends of the front; other capacities | `knapsack_100_200` | Sec. 7.3 "At 100 and 200 items"; Table 14; App. G.1 |
| 10 | `design10A.md` | 19 Dec 2026 | Three objectives: exact Tchebycheff answers from two reference points; PMOCO widened to three objectives and fine-tuned | `knapsack_three_objectives` | Table 10; Sec. 7.4; App. F.4 |
| 11 | `design11A.md` | 21 Dec 2026 | Matched controls: a 2 x 2 design in which each pair of losses differs in the reference point only, with two and with three objectives | `matched_controls`, `knapsack_three_objectives` | App. F.5; the matched rows of Table 10; Secs. 7.3, 7.4 |

A twelfth round ran no experiment: it assembled this repository and compared every table and in-text number with
the result files (`tables/check_all.py`).

## Experiment → rounds → paper

| Experiment | Rounds | Paper |
|---|---|---|
| `graph_small_hosts` | 1, 2, 2 long, 3 | Table 5; Sec. 7.2; App. G.2 |
| `graph_kn_transfer` | 1, 2, 2 long, 3, 4 | Table 6; Sec. 7.2 |
| `graph_large_hosts` | 4, 7 | Table 7; Sec. 7.2; App. G.2 |
| `graph_real_networks` | 6, 7 | Table 12; Sec. 7.6; App. G.2 |
| `knapsack_own_model` | 1, 2, 2 long, 3, 4, 5 | Table 8; Sec. 7.3; App. G.2 |
| `knapsack_pmoco_kp50` | 3, 4, 5, 6, 8 | Table 9; Sec. 7.3; App. G.2 |
| `tsp13` | 6 | Table 11; Sec. 7.5; App. G.2 |
| `published_solvers` | 7, 8 | Tables 2, 3, 4; Sec. 7.1; App. F.2 |
| `knapsack_100_200` | 8, 9 | Tables 13, 14; Sec. 7.3; App. G.1 |
| `knapsack_three_objectives` | 10 (and the pooled re-scoring with round 11) | Table 10; Sec. 7.4; App. F.4 |
| `matched_controls` | 11 | App. F.5; Secs. 7.3, 7.4 |

Table 1 collects rows of Tables 5 to 12, and the top of Table 2 counts supported and unsupported points on the exact
fronts in `data/`. The map from every table, figure and in-text number to its script is in `README.md`.

## Checkpoints by round

The release archives (README, "Checkpoints") are named by round, `ckpt_roundNN.tar` for the final step of every run
and `ckpt_roundNN_steps.tar` for the earlier steps, and unpack to `ckpt/roundNN/`, which is where the run scripts look
for them: a round's part in a run script trains into `ckpt/roundNN/` and later rounds read from
there. Round 2 scored the round-1 graph and knapsack policies again; they are only in `ckpt/round01/`.
