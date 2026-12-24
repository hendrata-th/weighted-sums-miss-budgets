# Round summaries

Each round ended with a summary: one line per method (mean over seeds with the seed range, seeds beating the exact
weighted-sum sweep) and the verdict on each prediction stated before the round. The stored summaries are in
`results/summaries/`. The scripts here recompute them from the result files.

| Script | Stored output (`results/summaries/`) | Reads (`results/`) | Time |
|---|---|---|---|
| `summarise01.py` | `round01_summary.txt`, `round01_summary_all.json` | `graph_small_hosts`, `graph_kn_transfer`, `knapsack_own_model`, each `round01` | seconds |
| `summarise02.py [--round round02_long]` | `round02_summary*`, `round02_long_summary*` | the same experiments, `round02` or `round02_long` | seconds |
| `summarise03.py` | `round03_summary3*` | `graph_small_hosts`, `graph_kn_transfer`, `knapsack_own_model`, `knapsack_pmoco_kp50`, each `round03` | seconds |
| `summarise04.py` | `round04_summary4*` | `knapsack_pmoco_kp50`, `graph_large_hosts`, `graph_kn_transfer`, `knapsack_own_model`, each `round04` (and two `round03` folders for comparison) | seconds |
| `summarise05.py` | `round05_summary5*` | `knapsack_pmoco_kp50`, `knapsack_own_model`, each `round05` | seconds |
| `summarise06.py` | `round06_summary6*` | `knapsack_pmoco_kp50`, `tsp13`, `graph_real_networks`, each `round06` | seconds |
| `summarise07.py` | `round07_summary7*` | `graph_large_hosts`, `graph_real_networks`, `published_solvers`, each `round07`; PMOCO's rows from `knapsack_pmoco_kp50/round04` and `tsp13/round06` | a minute |
| `summarise08.py` | `round08_summary8.txt`, `round08_summary8_all.json` | `published_solvers`, `knapsack_100_200`, `knapsack_pmoco_kp50`, each `round08` | a minute; needs torch |
| `summarise09.py` | `round09_summary9.txt`, `round09_summary9_all.json` | `knapsack_100_200/round09` | a minute; needs torch |
| `summarise10.py` | `round10_summary10.txt`, `.json` | `knapsack_three_objectives/round10`, `data/kp3/` | 15 CPU-minutes |
| `summarise11.py` | `round11_summary11.txt`, `.json` | `matched_controls/round11`, `data/kp3/`, `data/kp/kp50_fronts.json` | 25 CPU-minutes |
| `summarise11.py --with-round10 --parts 3` | `rounds10_11_pooled_summary.txt`, `.json` | both of the above | 30 CPU-minutes |
| `stage1_scan.py` | `round10_stage1_scan.txt`, `.json` | `data/kp3/kp3_exact.json` | an hour of CPU time |
| `extract_timings.py --logs DIR` | `timings.json` | the raw logs of a run folder (not in the repository) | seconds |

Usage, the same for every script:

```bash
python tables/summarise/summarise06.py > summary6.txt                      # from results/, JSON into the current folder
python tables/summarise/summarise06.py --results runs --out runs/summaries  # from a rerun
```

Each script's docstring lists its options and what the lines mean.

What is and is not the original:

- For rounds 1 to 7 the printed text and the JSON equal the stored files, except three "Diagnostics" lines of
  rounds 6 and 7 (training minutes per run, error counts) that were read from the training logs; `--logs DIR` adds
  them when the logs of a run are at hand.
- Rounds 8 and 9 wrote no JSON summary. `round08_summary8_all.json` and `round09_summary9_all.json` were written
  by these scripts for this repository, as were `rounds10_11_pooled_summary.*`, `round10_stage1_scan.*` and
  `timings.json`. All other files in `results/summaries/` are the original runs' output.
- The verdicts ("HELD", "NOT HELD") are computed as each design document stated the prediction. Where the paper
  quotes another view of the same prediction, the table script says so.

Only the three-objective table scripts read summary files (`round10_summary10.json`, `round11_summary11.json`,
`rounds10_11_pooled_summary.json`, `round10_stage1_scan.json`), because those numbers need mixed-integer solves; all
other table scripts read the result files directly. To check a rerun of rounds 10 and 11:

```bash
python tables/summarise/summarise10.py --results runs --out runs/summaries
python tables/summarise/summarise11.py --results runs --out runs/summaries
python tables/summarise/summarise11.py --results runs --with-round10 --parts 3 --out runs/summaries
python tables/check_all.py --results runs
```
