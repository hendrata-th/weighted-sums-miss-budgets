# Weighted Sums Miss the Budgets That Matter: code and data

Code, data and results for the paper

> Sie Hendrata Dharmawan and Peter Chin, *Weighted Sums Miss the Budgets That Matter: Unsupported Pareto Points and
> Learned Solvers under Hard Budgets*, Dartmouth College, December 2026.

From a clone of this repository you can

1. recompute every table and every in-text number of the paper from the stored result files and see it next to the
   number printed in the paper (`tables/`, one minute);
2. check the theory numerically: the constants of Sections 2 and 4, the windows of Section 6, the certificate of
   Proposition 24 (`theory_checks/`, `exact/karate/`);
3. recompute the exact and reference fronts (`exact/`);
4. rerun every experiment, with the seeds and settings of the original runs (`experiments/<name>/run.sh`).

Contents of this file: [layout](#layout), [install](#install), [smoke test](#smoke-test),
[paper against results](#paper-against-results), [map from the paper to the scripts](#map-from-the-paper-to-the-scripts),
[rerunning the experiments](#rerunning-the-experiments), [data and reference fronts](#data-and-reference-fronts),
[checkpoints](#checkpoints), [third-party code and data](#third-party-code-and-data), [what is not here](#what-is-not-here),
[licence and citation](#licence-and-citation).

## Layout

| Folder | Content |
|---|---|
| `src/graph/` | The graph package: environment, policies, training for every mode (`ws`, `tch`, `bud`, `pen`), the `sel`, `arch` and `greedy` views, per-budget regret scoring in both directions |
| `src/kp/` | Our bi-objective knapsack model and the scoring shared by all knapsack and TSP experiments (`kp_learn.py`) |
| `src/pmoco/`, `src/tsp/` | Our patch to PMOCO (it changes only the scalarisation and the condition), for knapsack with two and three objectives and for TSP. PMOCO's model files are kept unchanged, with `PMOCO_LICENSE` next to them. `src/pmoco/legacy/` holds the evaluator as it was in rounds 3–6 (one instance at a time), which the KP50 experiment uses so that its sampling matches the original runs |
| `src/baselines/` | Evaluation wrappers for EMNH and NHDE-P (their code is fetched, not shipped) and NSGA-II |
| `exact/` | Exact-front tools: partition enumeration (`partitions/`), the K_N dynamic program (`kn_dp.py`), the mixed-integer programs (`grid_exact.py`, `kp3_exact*.py`, `karate/`), the block search (`blocksearch.py`), exact knapsack and TSP fronts (`kp_exact.py`, `tsp_exact.py`, `make_fronts*.py`) |
| `data/` | Instances and exact fronts: graph test hosts, real networks, knapsack with 50, 100 and 200 items, TSP with 10, 11 and 13 cities, the three-objective knapsack instances with their exact Tchebycheff answers. See `data/README.md` |
| `theory_checks/` | Scripts that check lemmas, theorems and constants numerically, each with its expected output |
| `experiments/<name>/` | One run script per experiment (`run.sh`), its `README.md` (grid, seeds, cost, what it needs) and the predictions stated before the runs (`PREDICTIONS.md`) |
| `results/` | The result files of the original runs, `results/<experiment>/roundNN/`, and the summary each round printed, `results/summaries/` |
| `tables/` | One script per table and per group of in-text numbers. Each recomputes its numbers from `results/` and compares them with the paper. `tables/summarise/` recomputes the round summaries |
| `figures/` | The script of Figure 1 and its output |
| `preregistration/` | The design document of each of the eleven rounds, dated, as written before the round ran |
| `ROUNDS.md` | Which round fed which experiment and which part of the paper |

The experiments ran in eleven rounds. The repository is organised by experiment; `ROUNDS.md` is the cross-reference.

## Install

Python 3.14 was used. The pinned versions in `requirements.txt` are the ones behind every number here.

```bash
git clone https://github.com/hendrata-th/weighted-sums-miss-budgets
cd weighted-sums-miss-budgets
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PY=$PWD/.venv/bin/python          # the scripts below use $PY, default python3
```

The table scripts and the theory checks need numpy, scipy, numba and sympy. Torch is needed for all training and
for six table scripts (Table 14, Appendix G.1 and the paragraph on 100 and 200 items of Section 7.3, which use the
scoring functions of `src/kp/kp_learn.py`). A GPU is needed only to rerun the training in reasonable time.

Third-party code is fetched at fixed commits into `ext/` (not tracked):

```bash
bash src/fetch_third_party.sh             # stealthsolve, PMOCO, EMNH, NHDE; or name the ones you want
```

Nothing in `tables/`, `theory_checks/`, `figures/` or `exact/` needs it, except `exact/blocksearch.py` and the
solver-based reference fronts (stealthsolve). The experiments say which clones they need.

## Smoke test

CPU only, about two minutes (under ten on a laptop):

```bash
bash smoke_test.sh
```

It runs two theory checks (the count of supported points of Theorem 8 on K_5 to K_200; the window geometry of
Section 6 on the 40 KP50 fronts) and compares them with their expected output; two exact-front computations (the
K_N dynamic program against partition enumeration; a mixed-integer walk on the karate club, compared with the stored
certificate data); and recomputes one table (Table 5 and the numbers of Section 7.2 that go with it) from `results/`.
Every step prints `PASS` or `FAIL`.

`bash smoke_test.sh --train` adds a tiny training-and-scoring run of the graph package (about a minute on CPU; needs
torch and `ext/stealthsolve`). Every experiment has such a run: `SMOKE=1 experiments/<name>/run.sh`.

## Paper against results

```bash
$PY tables/check_all.py                    # every table and in-text number, about one minute
$PY tables/check_all.py --only table09     # one script
$PY tables/table05_small_hosts.py          # the same, directly
$PY tables/check_all.py --report FILE.md   # also write the comparison as a Markdown file
```

Each script types the paper's numbers in as strings, recomputes them from the result files, rounds them as the paper
does and prints both. Nothing is adjusted to agree: where they differ the line says `MISMATCH` and shows the unrounded
value. The stored run of `check_all.py` is `tables/COMPARISON.md`: 45 scripts, about 1,450 values, of which about 40
differ, almost all in the last printed digit or in a quoted range. Timing numbers (Appendix F.7) are compared with
the job times in the run logs, `results/summaries/timings.json`.

Conventions. A number is rounded with Python's formatting, except in the scripts of Section 7.4 and Appendices F.4
and F.5, which round half up (`_check.half_up`); the one value that the two conventions round differently (37.25) is
listed in `COMPARISON.md`. In the graph scripts "about x" passes when the value is within 15% of x. Sentences are
checked as yes/no statements where they have no number ("no learned attacker beats the sweep").

To check a rerun instead of the stored results, see [rerunning the experiments](#rerunning-the-experiments).

## Map from the paper to the scripts

Result files are under `results/`; "summary" files are under `results/summaries/`. The last column names the
experiment whose `run.sh` writes the files.

### Tables and figure

| Paper | Script (`tables/`) | Result files | Experiment |
|---|---|---|---|
| Figure 1 | `figures/fig1_kn200_front_scallop.py` | none (computed by `exact/kn_dp.py`) | – |
| Table 1, graph rows | `table01_graph_rows.py` | as Tables 5, 6, 7, 12 | the four graph experiments |
| Table 1, knapsack (n ≤ 50) and TSP rows | `table01_knapsack_tsp_rows.py` | as Tables 8, 9, 11 | `knapsack_own_model`, `knapsack_pmoco_kp50`, `tsp13` |
| Table 1, knapsack n = 100, 200 rows | `table01_kp100_kp200_rows.py` | as Tables 13, 14 | `knapsack_100_200` |
| Table 2, top: graph hosts | `table02_top_graph_rows.py`; from scratch: `exact/partitions/make_testset.py`, `theory_checks/complete_graph/kn_front_counts.py` | `graph_small_hosts/round01`, `graph_large_hosts/round07`, `data/graph/testset.json` | `graph_small_hosts` |
| Table 2, top: knapsack and TSP | `table02_top_kp50_tsp13_rows.py`; all sizes: `theory_checks/benchmarks/unsupported_share.py`, `tsp_small_fronts.py` | `data/kp/kp*_fronts.json`, `data/tsp/tsp*_fronts.json` | – |
| Table 2, bottom: recall of published solvers | `table02_published_recall.py` | `published_solvers/round08`, `knapsack_pmoco_kp50/round04` | `published_solvers` |
| Table 3 | `table03_published_kp50_tsp13.py` | `published_solvers/round08`, `published_solvers/release_rerun`, `knapsack_pmoco_kp50/round04`, `tsp13/round06` | `published_solvers` |
| Table 4 | `table04_published_kp100_kp200.py` | `published_solvers/round08`, `knapsack_100_200/round08` | `published_solvers`, `knapsack_100_200` |
| Table 5 | `table05_small_hosts.py` | `graph_small_hosts/round01`, `round02`, `round02_long`, `round03` | `graph_small_hosts` |
| Table 6 | `table06_kn_transfer.py`; sweep rows from scratch: `theory_checks/complete_graph/generous_sweep_regret.py`, `thm16_practical_sweep.py` | `graph_kn_transfer/round03`, `round04` | `graph_kn_transfer` |
| Table 7 | `table07_large_hosts.py` | `graph_large_hosts/round07/e4ref_scores.json`, `round04/big_scores.json` | `graph_large_hosts` |
| Table 8 | `table08_knapsack_own_model.py` | `knapsack_own_model/round02`, summary `round02_summary*` | `knapsack_own_model` |
| Table 9 | `table09_pmoco_kp50.py` | `knapsack_pmoco_kp50/round04`, `round05`, `round06`, `round08` | `knapsack_pmoco_kp50` |
| Table 10 | `table10_three_objectives.py` | summaries `round11_summary11.json`, `rounds10_11_pooled_summary.json`, `data/kp3/` | `knapsack_three_objectives`, `matched_controls` |
| Table 11 | `table11_tsp13.py` | `tsp13/round06` | `tsp13` |
| Table 12 | `table12_real_networks.py`; the 23.0% of the karate row: `exact/karate/karate_cert.py` | `graph_real_networks/round07/grid_scores.json` | `graph_real_networks` |
| Table 13 | `table13_kp100_kp200_finetune.py` | `knapsack_100_200/round08` | `knapsack_100_200` |
| Table 14 | `table14_kp100_kp200_30k.py` | `knapsack_100_200/round09` | `knapsack_100_200` |
| Appendix F.4, table "All views" | `tableF4_all_views.py` | summaries `round10_summary10.json`, `rounds10_11_pooled_summary.json` | `knapsack_three_objectives`, `matched_controls` |
| Appendix F.5, table "Two objectives" | `tableF5_two_objectives.py` | `matched_controls/round11` | `matched_controls` |

### In-text numbers of the experiments

| Paper | Script (`tables/`) | Result files |
|---|---|---|
| Abstract, Sections 1 and 7.1 (published solvers; NSGA-II; exact-front times) | `text_sec7_1_published.py` | `published_solvers/round07`, `round08`, `knapsack_100_200/round08`, `knapsack_pmoco_kp50/round04`, `tsp13/round06` |
| Section 7.2 (small hosts; transfer to K_N; large hosts), Section 5 ("11–21% … 16.4%") | `table05_small_hosts.py`, `table06_kn_transfer.py`, `table07_large_hosts.py` | as Tables 5, 6, 7 |
| Section 7.3 (our model; PMOCO on KP50) | `text_sec7_3_knapsack.py` | `knapsack_own_model/round02`, `knapsack_pmoco_kp50/round04`–`round08` |
| Section 7.3 (at 100 and 200 items), Section 7.7 | `text_sec7_3_kp100_kp200.py` | `knapsack_100_200/round08`, `round09`, `published_solvers/round08` |
| Section 7.3 (matched control, two objectives) | `text_sec7_3_matched_controls.py` | `matched_controls/round11` |
| Section 7.4 (three objectives) | `text_sec7_4_three_objectives.py`, `text_sec7_4_reference_point_gain.py` | summaries of rounds 10 and 11, `matched_controls/round11`, `data/kp3/` |
| Section 7.5 (TSP) | `text_sec7_5_tsp.py`; the windows 34% and 13%: `theory_checks/coverage/window_on_instances.py` | `tsp13/round06` |
| Section 7.6 and Appendix G.2 (real networks) | `text_sec7_6_real_networks.py`, `table12_real_networks.py` | `graph_real_networks/round07`, `data/graph/hosts7.json`, `anchors7.json` |
| Appendix F.2 (matching float32 values) | `text_appF2_float32_matching.py` | `published_solvers/round07`, `round08` |
| Appendix F.4 | `text_appF4_instances_and_window.py`, `text_appF4_first_order_window.py`, `text_appF4_seed_ranges_and_training.py`, `text_appF4_controls_interior_answers.py`, `text_appF4_checks.py` | `knapsack_three_objectives/round10`, `matched_controls/round11`, summaries of rounds 10 and 11, `round10_stage1_scan.json`, `data/kp3/` |
| Appendix F.5 | `text_appF5_exact_solvers.py`, `text_appF5_two_objectives.py`, `text_appF5_three_objectives.py` | `matched_controls/round11`, `knapsack_three_objectives/round10`, `data/kp3/`, `data/kp/kp50_fronts.json` |
| Appendix F.6 (reference fronts of the large hosts) | `table07_large_hosts.py` | `graph_large_hosts/round07` |
| Appendix F.7 (compute) | `text_appF7_compute.py` | summary `timings.json` (job times of every round, extracted from the run logs by `tables/summarise/extract_timings.py`) |
| Appendix G.1 | `text_appG1_kp100_kp200.py`, `text_appG1_conditions.py`, `text_appG1_end_test.py`, `text_appG1_capacity.py`, `text_appG1_learning_curves.py`; window shares: `theory_checks/coverage/window_on_instances.py` | `knapsack_100_200/round08`, `round09`, `published_solvers/round08` |
| Appendix G.2 on graphs | `text_appG2_graph.py`, `table07_large_hosts.py`, `text_sec7_6_real_networks.py` | `graph_small_hosts/round01`–`round02_long`, `graph_kn_transfer/round03`, `graph_large_hosts`, `graph_real_networks` |
| Appendix G.2 on knapsack and TSP; the counts of predictions held in Section 7.7 | `text_appG2_knapsack_tsp.py`, `table03_published_kp50_tsp13.py` | `knapsack_own_model/round02`–`round05`, `knapsack_pmoco_kp50/round04`–`round06`, `tsp13/round06` |

### Theory and exact computations

Every folder below has a `README.md` with one line per statement of the paper (statement, script, command, what it
prints, run time) and an `expected_output/` folder.

| Paper | Folder | Main scripts |
|---|---|---|
| Section 2 and Appendix A.1: Proposition 2 (hypervolume identity), Remark 4, the numbers at N = 200 | `theory_checks/complete_graph/` | `prop2_hv_identity_exact.py`, `prop2_hv_identity_knapsack.py`, `remark4_other_indicators.py`, `generous_sweep_regret.py` |
| Section 4 and Appendices B, C: Theorems 7, 8, 9, 12, 14, 16, Propositions 11, 15, 37, Corollary 13, the lemmas and constants of the proofs; the counts on K_1000 | `theory_checks/complete_graph/` | one script per statement, named after it (`thm8_supported_count.py`, `thm14_hv_constant.py`, `thm16_practical_sweep.py`, `kn_front_counts.py`, …) |
| Sections 3 and 4: fronts of K_N and of small hosts by enumeration; the test hosts | `exact/partitions/` | `set_partitions.py`, `make_testset.py`, `kn_frontier.py`, `check_dp_vs_enumeration.py` |
| Section 5: two-block models (the 1/6, 28–50% and 4% of the ratio scan), stability (Lemma 18) | `theory_checks/hosts/` | `sbm_front.py`, `ratio_scan.py`, `kn_practical.py`, `check_stability.py` |
| Section 5: the knapsack curve (d·n, the regrets 15.3, 10.1, 7.4%, the √n scaling) | `theory_checks/knapsack_curve/` | `kp_fit_middle.py`, `kp_sweep_middle.py` |
| Section 6 and Appendix E: the Tchebycheff window (Lemma 20, Proposition 21, Corollary 22, Remark 58, Lemmas 59–61, Proposition 62); window shares quoted in Sections 7.5, G.1 and F.5 | `theory_checks/coverage/` | `kp50_geometry.py`, `window_m.py`, `window_exact.py`, `check_lemmas.py`, `window_on_instances.py` |
| Section 7.6 and Appendix A.3: Proposition 24, the karate-club certificate | `exact/karate/` | `karate_onesolve.py` (the proof's one solve and the attacks u, v, w), `karate_low.py`, `karate_cert.py` |
| Section 9: heterogeneous degrees (Chung–Lu classes), the interval conjecture | `theory_checks/hosts/` | `cl2.py`, `clm.py`, `ivdp.py`, `sorting_check.py` |
| Table 2 (top) and the exact sweep on the small hosts, from the stored fronts | `theory_checks/benchmarks/` | `unsupported_share.py`, `tsp_small_fronts.py`, `small_hosts_sweep.py` |

## Rerunning the experiments

One script per experiment, one part per round:

```bash
SMOKE=1 experiments/tsp13/run.sh                               # tiny sizes on CPU: does it run?
DEVICES="cuda:0 cuda:1" P=8 experiments/tsp13/run.sh           # the full experiment
PARTS="r8" DEVICES=auto experiments/knapsack_100_200/run.sh    # one round of it
CKPT=/path/to/ckpt experiments/tsp13/run.sh                    # score the release checkpoints, train nothing
```

Results go to `runs/<experiment>/roundNN/` (the layout of `results/`), checkpoints to `runs/ckpt/roundNN/`, logs to
`runs/<experiment>/logs/`. A training run whose final checkpoint exists is not repeated, so a script can be stopped and started
again, and with the release checkpoints in place only the evaluations run. `experiments/_lib.sh` documents the
variables (`PY`, `OUT`, `CKPT`, `DEVICES`, `P`, `PCPU`, `PARTS`, `SMOKE`). Each experiment's `README.md` gives the
grid, the seeds, the original wall-clock time and what must exist first.

| Experiment | Paper | Rounds | Needs first |
|---|---|---|---|
| `graph_small_hosts` | Table 5, Section 7.2 | 1, 2, 2 long, 3 | – (trains every graph policy of rounds 1–3) |
| `graph_kn_transfer` | Table 6 | 1–4 | `graph_small_hosts` |
| `graph_large_hosts` | Table 7 | 4, 7 | `graph_small_hosts` (round 3), stealthsolve |
| `graph_real_networks` | Table 12, Section 7.6 | 6, 7 | `graph_small_hosts` (round 3), stealthsolve |
| `knapsack_own_model` | Table 8 | 1–5 | – |
| `knapsack_pmoco_kp50` | Table 9 | 3–6, 8 | PMOCO; `knapsack_own_model` for the "Ours" rows |
| `tsp13` | Table 11, Section 7.5 | 6 | PMOCO |
| `published_solvers` | Tables 2–4, Section 7.1 | 7, 8 | EMNH, NHDE (PMOCO's rows of Tables 2–4 come from `knapsack_pmoco_kp50`, `tsp13` and `knapsack_100_200`) |
| `knapsack_100_200` | Tables 13, 14, Appendix G.1 | 8, 9 | PMOCO, NHDE (test instances); `knapsack_pmoco_kp50` for the zero-shot rows |
| `knapsack_three_objectives` | Table 10, Section 7.4, Appendix F.4 | 10 | PMOCO |
| `matched_controls` | Appendix F.5, Table 10 | 11 | PMOCO; `knapsack_three_objectives` for the pooled scoring |

After a rerun, recompute the round summaries and compare with the paper:

```bash
for n in 01 02 03 04 05 06 07 08 09 10 11; do $PY tables/summarise/summarise$n.py --results runs --out runs/summaries; done
$PY tables/check_all.py --results runs
```

(`tables/summarise/README.md` has the exact commands, including the pooled scoring of rounds 10 and 11.)

What a rerun reproduces exactly and what it does not:

- Exact fronts, solver fronts, the block search, NSGA-II, the scoring of stored answers, the greedy view and the
  exact-sweep rows are deterministic and reproduce the stored files.
- Sampled views (`sel`, `arch`) depend on the device and on the order of the checkpoints in a job. A rerun differs
  from the stored numbers by sampling noise: seed means move by up to about a point of recall or regret, and a
  count of seeds that beat the sweep can change for a method that sits within a point of the sweep (the
  experiments' READMEs give measured examples). Training on another GPU model gives other weights.
- The release checkpoints hold the final step of every run (and, in separate archives, the earlier steps). With only
  the final steps, an evaluation of an earlier step is skipped with a notice.

## Data and reference fronts

`data/README.md` lists every file, where the instances come from and the script that recomputes each front. In short:

| Fronts | Exact? | Tool |
|---|---|---|
| 48 small graph hosts (N = 10–13) | exact, by enumeration of all vertex partitions | `exact/partitions/make_testset.py` |
| K_N | exact, dynamic program over block sizes | `exact/kn_dp.py` |
| Power grids with 30, 39, 57 buses and their random look-alikes with 30, 39 | exact, mixed-integer program | `exact/grid_exact.py` |
| Karate club | exact for Susp ≤ 11 and Susp ≥ 56 (mixed-integer program), best known in between | `exact/karate/`, `exact/grid_exact.py` |
| Large hosts (Table 7), the larger real networks | best known: stealthsolve, block search, every learned sample | `src/graph/big_hosts.py`, `exact/blocksearch.py`, `src/graph/e4ref.py`, `src/graph/grid_hosts.py` |
| Knapsack, 50, 100, 200 items | exact, dynamic program | `exact/kp_exact.py`, `exact/make_fronts8.py`, `exact/make_fronts9.py` |
| TSP, 10, 11, 13 cities | exact, enumeration of all tours | `exact/tsp_exact.py`, `theory_checks/benchmarks/tsp_small_fronts.py` |
| Three-objective knapsack: exact Tchebycheff answers for 1,105 preferences and four scalarisations | exact, mixed-integer program | `exact/kp3_exact.py`, `exact/kp3_exact11.py` |

## Checkpoints

Checkpoints are not in the repository. They are assets of the GitHub release `v1.0`:

| Archive | Checkpoints | Size (MB) | md5 |
|---|---|---|---|
| `ckpt_round01.tar` | 60 | 57 | `9f574991cb8bf239e75a4fd68a1aecaa` |
| `ckpt_round02.tar` | 30 | 31 | `6e0af4ef3d7e49c78bd785e09691ecf6` |
| `ckpt_round02_long.tar` | 90 | 89 | `b41b9c5753b7bb6cca43302171bfe7dd` |
| `ckpt_round03.tar` | 90 | 179 | `4f47228cd364e7a090eaa1332058e4e5` |
| `ckpt_round03_steps.tar` | 230 | 312 | `b0e9a7401bbe54c0e2f220d03a5995d2` |
| `ckpt_round04.tar` | 58 | 126 | `7d8f93cd12952edd6ad24123dd2019d7` |
| `ckpt_round04_steps.tar` | 116 | 248 | `503893ecd18e93f38c1e5381b598a010` |
| `ckpt_round05.tar` | 40 | 125 | `85e7c803e9c5c6cf88a1fae0a72b2ab9` |
| `ckpt_round05_steps.tar` | 50 | 180 | `61b5c131c77e277b4393c0ffc3254a23` |
| `ckpt_round06.tar` | 74 | 338 | `9180e69da58116e26765c8803376f11b` |
| `ckpt_round06_steps.tar` | 98 | 382 | `c634ab4ccdcc39fbf35a0edd6b73eeed` |
| `ckpt_round07.tar` | 130 | 161 | `8713251e72cb1494da395f503ca53c74` |
| `ckpt_round07_steps.tar` | 390 | 483 | `5e62473e379eb4e2851581dd00bab742` |
| `ckpt_round08.tar` | 22 | 123 | `0af2c8498f916ff02cb0b64281a818af` |
| `ckpt_round08_steps.tar` | 35 | 196 | `2f334a338be6d64381748cbe7b8544a5` |
| `ckpt_round09.tar` | 28 | 157 | `625ccf2d4c6d845ca5d43f6c48c20523` |
| `ckpt_round09_steps.tar` | 84 | 470 | `75de94af5149c3d5c4cc6be34744ca39` |
| `ckpt_round10.tar` | 9 | 51 | `240d470e604e43aaad6702caa98dbf9e` |
| `ckpt_round10_steps.tar` | 18 | 101 | `14909ce43a67a05bb5a291e2b75d247a` |
| `ckpt_round11.tar` | 32 | 180 | `8eaa27899cd4928949d7fccc99efe1d3` |
| `ckpt_round11_steps.tar` | 64 | 359 | `4baa7c90de00de62918045f1c7609271` |

```bash
for r in 01 02 02_long 03 04 05 06 07 08 09 10 11; do
  curl -LO https://github.com/hendrata-th/weighted-sums-miss-budgets/releases/download/v1.0/ckpt_round$r.tar
  tar xf ckpt_round$r.tar            # unpacks to ckpt/round$r/
done
CKPT=$PWD/ckpt experiments/tsp13/run.sh
```

The md5 of every single checkpoint is in `ckpt_md5.json` (also a release asset). The archives `ckpt_roundNN.tar` hold
the final step of every training run; `ckpt_roundNN_steps.tar` hold the earlier steps that were stored, which some
evaluations score (Table 5, last column; Table 6; the training-length numbers of Section 7.5 and Appendices F.4,
G.1 and G.2). The weights are
those of the original runs; the run folder's paths and device names were removed from the stored arguments. The
published checkpoints of PMOCO, EMNH and NHDE-P are read from their clones in `ext/`.

## Third-party code and data

- **EMNH and NHDE-P** (Chen et al., 2023) are not redistributed. `src/fetch_third_party.sh` clones
  `github.com/bill-cjb/EMNH` and `github.com/bill-cjb/NHDE` at fixed commits, and `src/baselines/pub_eval.py` runs
  them unchanged, with their published checkpoints and their own test protocols.
- **PMOCO** (Lin et al., 2022; `github.com/Xi-L/PMOCO`, MIT licence) is cloned at a fixed commit for its published
  checkpoints and its environment files. `src/pmoco/MOKPModel.py` and `src/tsp/MOTSPModel.py` are PMOCO's files,
  unchanged, and `src/pmoco/pmoco_budget.py` (with its earlier version in `src/pmoco/legacy/`), `src/pmoco/pmoco3.py`
  and `src/tsp/pmoco_tsp.py` derive from PMOCO's training and test scripts; these keep PMOCO's licence
  (`PMOCO_LICENSE` in each of these folders).
- **stealthsolve** (Chin and Dharmawan, 2026; `github.com/hendrata-th/stealthsolve`, MIT licence) is cloned at a
  fixed commit. `exact/partitions/set_partitions.py` contains four of its functions, as its header says.
- The knapsack instances with 100 and 200 items are the first 40 of NHDE's test sets (`data/kp/NHDE_LICENSE`); the
  power grids are MATPOWER's cases; the two social networks are those shipped with networkx. `data/README.md` has
  the details.

The commits are in `src/fetch_third_party.sh`.

## What is not here

- Raw training logs. The job times taken from them are in `results/summaries/timings.json`; three "Diagnostics"
  lines of the round-6 and round-7 summaries, which were read from the logs, are not recomputed by
  `tables/summarise/`.
- One result file of the original runs: the NSGA-II row on TSP13 of Table 3 was computed outside the rounds and
  its file was not kept. `results/published_solvers/release_rerun/` holds a rerun with this repository's code and
  says so.
- A second, independently written model of the karate-club program (Appendix A.3 mentions two). The repository has
  one model, `exact/grid_exact.py`, used by all scripts of `exact/karate/`.
- The design documents were written before each round ran but were not deposited with a registry; their dates are
  file dates (`preregistration/README.md`).

## Licence and citation

Code: MIT (`LICENSE`), except the PMOCO-derived files, which keep PMOCO's MIT licence (`PMOCO_LICENSE`). Data and
result files: CC BY 4.0 (`LICENSE-DATA`); instances taken from other sources keep their own terms
(`data/README.md`). To cite, see `CITATION.cff`.
