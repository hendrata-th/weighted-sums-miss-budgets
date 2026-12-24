# published_solvers

Published multi-objective solvers, run as released and scored per budget against exact fronts. EMNH
(Chen et al., 2023a) and NHDE-P (Chen et al., 2023b) run their own code, published checkpoints and test protocols;
NSGA-II is pymoo's. The benchmarks are PMOCO's 40 KP50 test instances, the first 40 instances of NHDE's KP100 and
KP200 test sets, and 40 TSP13 instances. The neural solvers find supported Pareto points several times more often
than unsupported ones; NSGA-II, which never scalarises, shows no such bias. Nothing is trained here.

Paper: Section 7.1 and Tables 2, 3 and 4; Appendix F.2, "Matching float32 values". The PMOCO rows of those tables
are evaluations of PMOCO's published checkpoints made by `experiments/knapsack_pmoco_kp50` (KP50),
`experiments/tsp13` (TSP13) and `experiments/knapsack_100_200` (KP100, KP200).

## Parts

| Part | Round | Runs | Result files |
|---|---|---|---|
| `r7` | 7 | EMNH and NHDE-P on KP50 and TSP13 (the TSP models are the published n = 20 ones), scored without matching their float32 values to the exact front (`--snap 0`) | `round07/pub_emnh_kp.json`, `pub_emnh_tsp.json`, `pub_nhde_kp.json`, `pub_nhde_tsp.json` |
| `r8` | 8 | the same four runs with every raw answer stored and matched within 1e-4 (`--snap 1e-4`); both solvers' KP100 and KP200 checkpoints; NSGA-II on KP50, KP100, KP200 with population × generations 100 × 400, 200 × 1000, 200 × 5000 | `round08/pub8_{emnh,nhde}_{kp50,kp100,kp200,tsp}.json`, `round08/nsga8_kp{50,100,200}_p<pop>g<gen>.json` |
| `rerun` | – | NSGA-II on TSP13, 100 × 400. Not part of any round: the result file of this Table 3 row was missing from the batches and was re-run for the release (see `results/published_solvers/release_rerun/README.md`) | `release_rerun/nsga8_tsp13_p100g400.json` |

Settings: 40 instances per benchmark. EMNH: 101 weights and 6 levels of its hierarchical fine-tuning; a result
file holds the set it returns (`EMNH_sel`) and the Pareto envelope of every rollout (`EMNH_arch`). NHDE-P: its 40
preferences; `NHDE-P_sel` is the archive it returns. NSGA-II: binary encoding with greedy repair on knapsack,
permutations on TSP, seed = instance index. Every file also holds the exact sweep (`oracle_ws`).

Matching float32 values (Appendix F.2): EMNH and NHDE-P report single-precision objective values, the exact fronts
are double-precision sums. `src/kp/kp_learn.py`, `snap()`, replaces an answer by the Pareto value within the
tolerance in the max-norm; the tolerance is `--snap` of `src/baselines/pub_eval.py` (default 1e-4, the constant
`SNAP` of `kp_learn.py`), and `--snap 0` scores the raw values, as round 7 did. The comparisons inside
`kp_learn.metrics()` use 1e-9. NSGA-II values are double-precision sums and are not matched.

Tables that read these files: `tables/table02_published_recall.py`, `table03_published_kp50_tsp13.py`,
`table04_published_kp100_kp200.py`, `text_sec7_1_published.py`, `text_appF2_float32_matching.py`; NHDE-P's KP100 and
KP200 files are also read by `text_sec7_3_kp100_kp200.py` and `text_appG1_end_test.py`. Of the `round07/` files only
`pub_emnh_kp.json` is read (by `text_sec7_1_published.py` and `text_appF2_float32_matching.py`, as the scoring
without matching); the tables use the `round08/` files.

## Run

    src/fetch_third_party.sh EMNH NHDE        # the solvers' code and checkpoints, at fixed commits, into ext/
    DEVICES="cuda:0 cuda:1" P=8 PCPU=16 experiments/published_solvers/run.sh
    SMOKE=1 experiments/published_solvers/run.sh      # CPU, about three minutes
    PARTS="r8 rerun" DEVICE=cuda experiments/published_solvers/run.sh

The python needs `matplotlib`, `pytz` and `tqdm` (imported by the EMNH and NHDE-P code) and `pymoo` (NSGA-II).
`PCPU` is the number of processes of one NSGA-II run. There are no trained checkpoints, so `CKPT` plays no role:
the solvers' published checkpoints are read from the clones in `ext/` (or `$PAPER_EXT`). The smoke run leaves out
EMNH at n = 100 and 200, whose fine-tuning takes 7 GB and more than 15 GB on a CPU.

The exact fronts are shipped in `data/kp/` and `data/tsp/`; they are computed again by `PARTS=exact` of
`experiments/knapsack_100_200` (KP100, KP200), `experiments/knapsack_pmoco_kp50` (KP50) and `experiments/tsp13`.

Repeatability: NSGA-II is deterministic (a rerun of KP50, 100 × 400, gives the stored file). EMNH and NHDE-P are
seeded, but their answers depend on the device. NHDE-P on a CPU scores 14.9 / 12.1 on KP50 (worst r1 / r2, %)
where the stored GPU run has 14.2 / 11.8; EMNH's TSP13 runs of rounds 7 and 8 differ by under one point. The
`round08/` files store every raw answer (key `answers`), and scoring those answers again gives the stored rows.

## Original runs

The solver runs shared 3 GPUs with the other jobs of their round.

| Round | EMNH | NHDE-P | NSGA-II |
|---|---|---|---|
| 7 | 22 minutes (KP50), 6 (TSP13) | 10 minutes (KP50), 16 (TSP13) | – |
| 8 | 12 minutes (KP50), 23 (KP100), 22 (KP200), 2 (TSP13) | 2 to 5 minutes per benchmark | 13 minutes for the nine runs, one at a time on 16 processes (0.1 to 5.3 minutes each) |

## See also

[PREDICTIONS.md](PREDICTIONS.md); the designs written before each round:
[design7A.md](../../preregistration/design7A.md), [design8A.md](../../preregistration/design8A.md).
