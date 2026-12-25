# Paper versus recomputed

Written by `python tables/check_all.py --report`. Every number is recomputed from the files under `results/` and compared, after rounding as the paper rounds it, with the string printed in the paper.

45 scripts, 1447 values, 41 mismatches.

## Mismatches

| script | value | paper | recomputed | unrounded | note |
|---|---|---|---|---|---|
| `table01_knapsack_tsp_rows.py` | footnote b: the control's margin in r1 (points) | 0.1 | 0.2 | 0.183868 | the difference of the two rounded values, 18.5 - 18.4, is 0.1 |
| `table03_published_kp50_tsp13.py` | TSP13: NSGA-II, 40,000 evaluations, worst r1 / r2 | 1.0 / 1.1 | 0.9 / 1.1 | 0.945675 / 1.05407 |  |
| `table05_small_hosts.py` | large set-up, ws: unsup. recall, sel (range over the 2k-12k checkpoints) | 10–13% | 10–14% | 10–14% | seed means at 2k, 4k, 8k, 12k steps: 13.2, 13.9, 11.7, 10.0; at 12k steps the seed range is 8.8-13.2 |
| `table05_small_hosts.py` | text: ws unsup. recall per condition, every set-up and training length | about 10% | 9–14% | 9–14% | K=16, 4k: 12.4; K=256, 4k: 13.1; K=16, 20k: 9.7; K=256, 20k: 9.4; large, 2k: 13.2; large, 4k: 13.9; large, 8k: 11.7; large, 12k: 10.0 |
| `table05_small_hosts.py` | text: bud, pen cut the sweep's worst rdm by | 40–50% | 39–51% | 39–51% | bud, pen: 39.4%, 50.9% |
| `table10_three_objectives.py` | PMOCO's loss, LP ideal: distinct interior | 37.2 | 37.3 | 37.25 |  |
| `tableF4_all_views.py` | PMOCO's, LP ideal, greedy: distinct interior | 37.2 | 37.3 | 37.25 |  |
| `text_appF2_float32_matching.py` | single-precision error, n = 50 (largest distance of a matched answer to its Pareto value) | 5 · 10^-6 | 7 · 10^-6 | 7 · 10^-6 | 7.15e-06 |
| `text_appF4_controls_interior_answers.py` | F.4: control, PMOCO's sampler, interior among the preferences inside the estimated window | 30% | 32% | 31.5526 | the paper says 'about 30%' |
| `text_appF4_seed_ranges_and_training.py` | interior-answer share over seeds at 30k, our loss from the origin | 4.9–6.2% | 4.8–6.2% | 4.845, 6.1925 |  |
| `text_appF4_seed_ranges_and_training.py` | PMOCO's loss from the ideal point: distinct interior points | from 28.7 to 34.6 and 37.2 | from 28.7 to 34.6 and 37.3 | 28.6917, 34.6, 37.25 |  |
| `text_appF5_three_objectives.py` | distinct interior points, ideal-point losses (PMOCO's, ours) | 37.2 and 37.3 | 37.3 and 37.3 | 37.25, 37.2917 |  |
| `text_appF5_two_objectives.py` | archive uns. recall from the origin (PMOCO's, ours), as a range | 21–22% | 21–21% | 21.3149, 21.4671 |  |
| `text_appF7_compute.py` | GPU model | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | not determined by the logs | not determined by the logs | a description of the hardware: the logs name the GPUs by index only |
| `text_appF7_compute.py` | 10k-step fine-tune at n = 100, minutes (mean of 13 runs) | 34 | 33 | 33.0127 | range 27.9 to 33.7; the 12 runs that ran side by side: mean 33.4 (the last one started as they ended); run time of the jobs as printed in the round's log: mean 33.2, of those 12: 33.6 |
| `text_appF7_compute.py` | 30k-step follow-up (batch 9): hours of wall time | 5.0 | 5.1 | 5.13167 | the whole batch, as for the other batches; its 28 fine-tunes alone, first start to last end: 5.00 h; the 16 evaluations that follow and the summary take the rest |
| `text_appF7_compute.py` | PMOCO on KP50: minutes per 15k steps (all 62 training runs of rounds 3 to 6) | 30 | 26 | 26.2718 | round 3 (20 fine-tunes of 15k steps): 24.8; round 4 (12 from scratch, 6 fine-tunes of 60k steps): 31.6; round 5 (10 from scratch, 10 fine-tunes of 30k steps; eight GPUs): 19.4; round 6 (4 from scratch): 28.3 |
| `text_appF7_compute.py` | PMOCO on KP50: hours of a 160k-step run from scratch (mean of all 26 such runs) | 5.6 | 4.6 | 4.64366 | round 4: 5.60 (12 runs, 5.1 to 6.3); round 5: 3.33 (10 runs, 2.9 to 3.7); round 6: 5.03 (4 runs, 4.9 to 5.1) |
| `text_appF7_compute.py` | our knapsack model: minutes per 15k steps (all 150 training runs of rounds 1 to 5) | 18 | 27 | 27.0721 | round 1 (3k steps): 31.8; round 2 (3k steps): 18.3; round 2, longer run (15k): 13.0; round 3 (15k): 22.1; round 4, entropy runs (15k): 29.0; round 4, PMOCO's instances (15k): 53.4; round 5, PMOCO's instances (15k): 29.5; round 5 (3k): 18.1 |
| `text_appF7_compute.py` | block search: CPU-hours in all (720 jobs, three effort levels, 20 hosts) | 30 | 23 | 22.6848 | by effort level: 1.0, 5.1, 16.6 |
| `text_appF7_compute.py` | karate certificate: seconds of the one solve | 90 | not determined by the logs | not determined by the logs | the solve was not part of a round; exact/karate/karate_onesolve.py repeats it and prints its run time |
| `text_appF7_compute.py` | karate, walk of all Pareto values with Susp <= 11: minutes | 35 | not determined by the logs | not determined by the logs | not part of a round; exact/karate/karate_low.py --full repeats it; its stored output has the values, not the time |
| `text_appF7_compute.py` | TSP13 exact fronts (Appendix F.3): seconds per instance | 13 | not determined by the logs | not determined by the logs | the fronts were enumerated before round 6 and shipped with it; data/tsp/tsp13_fronts.json stores no run time |
| `text_appG1_conditions.py` | n=200, control, sel, 201 conditions: reaches both ends of the front | exactly | 0.03% / 0.03% short | 0.03% / 0.03% short | mean shortfall at the z1 / z2 end in % of the range; 0.0 / 0.0 at one decimal |
| `text_appG1_end_test.py` | n=200: pool's r1 against the lowest sel r1 of a single model, every stored checkpoint | lowest | not lowest | not lowest | pool 7.78; best single model 6.98 (tchIe-ftL t20000, a101) |
| `text_appG1_kp100_kp200.py` | n=200, sel: unsupported recall, budgets / control | 2.7-fold | 2.8-fold | 2.78437 | 5.248% / 1.885% |
| `text_appG1_kp100_kp200.py` | n=200, tchI and budgets: answers within 5% of an end (range over the two losses and the two ends) | 5 to 10 | 5 to 44 | 5 to 44 | z1 end / z2 end: tchI 9.4 / 8.2, budgets 43.9 / 4.9; without the budgets' z1 end: 5 to 9 |
| `text_appG1_kp100_kp200.py` | n=200, exact sweep: position of the worst budget (% of the range) | 90% | 90–91% | 90–91% | r1 / r2: 89.96 / 91.03, mean 90.49 |
| `text_appG1_learning_curves.py` | largest move of a worst regret between consecutive checkpoints (points) | 4 | 5 | 5.18902 | -5.19 (n=200 budgets r1 5k->10k); largest rise +3.93 (n=200 tchI, end-packed training r1 20k->30k) |
| `text_appG2_knapsack_tsp.py` | knapsack law of Section 7.3: Table 8's beat counts under the practical sweep | the same | not the same | not the same | tchI, sel, r2: 2/5 against the generous sweep, 3/5 against the practical one |
| `text_appG2_knapsack_tsp.py` | from scratch, sel: r2 of those seeds, both checkpoints | 26–37% | 26–38% | 26–38% | 30k: bud 37.53, pen 26.82, tchI 31.91; 100k: bud 26.01, pen 26.76, tchI - |
| `text_appG2_knapsack_tsp.py` | pre-stated TSP predictions that failed (T1-T4) | Two | Three | Three | not held: T1, T3, T4; T1: the published model and the ws arms stay at the sweep's level; T3: the reference point adds at least 10 points; T4: from scratch at 100k, tchI and bud beat the sweep on at least 4 of 5 seeds and ws on at most 1 (tchI 5/5, bud 4/5, ws 4/5) |
| `text_sec7_1_published.py` | exact front, seconds per instance, n = 200 (range of the stored times) | 20–50 | 24–155 | 24–155 | mean 65, median 58; run times depend on the machine and on how many instances ran in parallel |
| `text_sec7_1_published.py` | App. F.7: NSGA-II seconds per KP50 instance (40,000 evaluations) | 2.5 | 1.6 | 1.64813 | stored times were measured with 16 instances in parallel |
| `text_sec7_3_knapsack.py` | control, sel: margin to the sweep in r1 (points) | 0.1 | 0.2 | 0.183868 | the difference of the two rounded values, 18.5 - 18.4, is 0.1 |
| `text_sec7_3_kp100_kp200.py` | 7.7: n=100, tchI's archive behind NHDE-P's returned set (points, r1 and r2) | 1.1–1.4 | 1.2–1.4 | 1.2–1.4 | r1 9.25 - 8.10, r2 8.98 - 7.59 |
| `text_sec7_3_matched_controls.py` | sel, r1 below the sweep's: PMOCO's loss from the ideal point (points) | 3.6 | 3.7 | 3.66577 | the paper says 'about 3.6' for both ideal-point losses |
| `text_sec7_4_three_objectives.py` | controls' share over the exact solver's from the origin | ten to eleven times | ten to twelve times | 10.4, 11.55 | ratios of the unrounded shares |
| `text_sec7_4_three_objectives.py` | HV, nadir as reference: tchI minus the control | 0.06 | 0.07 | 0.0654056 | the paper says 'about 0.06' |
| `text_sec7_5_tsp.py` | weighted-sum loss, greedy and sel, all checkpoints: worst regret | 23–26% | 22–26% | 22–26% | 22.49 to 26.20; the lowest is r2 of ws from scratch at 100k, sel, 22.5 in Table 11 |
| `text_sec7_5_tsp.py` | archive view, every fine-tuned loss (30k): worst regret | 7–9% | 8–9% | 8–9% | 8.02 to 9.15; 10k checkpoints 7.53 to 9.09; zero-shot published model 8.2 / 7.0 |

## Scripts

| script | covers | values | mismatches |
|---|---|---|---|
| `table01_graph_rows.py` | Table 1, graph rows | 26 | 0 |
| `table01_knapsack_tsp_rows.py` | Table 1, knapsack (n <= 50) and TSP rows | 23 | 1 |
| `table01_kp100_kp200_rows.py` | Table 1, rows Knapsack n = 100 and n = 200 (PMOCO) | 15 | 0 |
| `table02_published_recall.py` | Table 2 (rows on published solvers) | 22 | 0 |
| `table02_top_graph_rows.py` | Table 2 (top), graph rows | 5 | 0 |
| `table02_top_kp50_tsp13_rows.py` | Table 2 (top), KP50 and TSP13 entries | 10 | 0 |
| `table03_published_kp50_tsp13.py` | Table 3 and Appendix G.2 (published checkpoints in three views) | 58 | 1 |
| `table04_published_kp100_kp200.py` | Table 4 | 64 | 0 |
| `table05_small_hosts.py` | Table 5 and Section 7.2, small hosts with exact fronts | 45 | 3 |
| `table06_kn_transfer.py` | Table 6 and Section 7.2, transfer to K_N | 64 | 0 |
| `table07_large_hosts.py` | Table 7, Sections 7.2 and 5, Appendices G.2 and F.6: large hosts | 93 | 0 |
| `table08_knapsack_own_model.py` | Table 8 (bi-objective knapsack, our model) | 28 | 0 |
| `table09_pmoco_kp50.py` | Table 9 (PMOCO on its own knapsack benchmark) | 61 | 0 |
| `table10_three_objectives.py` | Table 10: three-objective knapsack (greedy protocol, 30k steps, means over 3 seeds) | 35 | 1 |
| `table11_tsp13.py` | Table 11 (bi-objective TSP, n = 13) | 47 | 0 |
| `table12_real_networks.py` | Table 12, real networks | 56 | 0 |
| `table13_kp100_kp200_finetune.py` | Table 13: PMOCO's published KP100 / KP200 models, fine-tuned | 76 | 0 |
| `table14_kp100_kp200_30k.py` | Table 14: 30k-step fine-tunes of PMOCO's published KP200 / KP100 models | 59 | 0 |
| `tableF4_all_views.py` | Appendix F.4, table 'All views' (30k steps, means over 3 seeds; one best front for rounds 10 and 11) | 79 | 1 |
| `tableF5_two_objectives.py` | Appendix F.5, table 'Two objectives' (30k steps, means over 5 seeds) | 31 | 0 |
| `text_appF2_float32_matching.py` | Appendix F.2, matching float32 values | 10 | 1 |
| `text_appF4_checks.py` | Appendix F.4, 'Checks' | 12 | 0 |
| `text_appF4_controls_interior_answers.py` | Appendix F.4 / Section 7.4: the controls' interior answers (round 10, greedy, 30k steps, random preferences) | 27 | 1 |
| `text_appF4_first_order_window.py` | Appendix F.4: first-order window term from the origin (m = 3) | 3 | 0 |
| `text_appF4_instances_and_window.py` | Appendix F.4 / Section 7.4: instances, exact programs, box and estimated window | 22 | 0 |
| `text_appF4_seed_ranges_and_training.py` | Appendix F.4, text below 'All views': seed ranges and training course (greedy view) | 12 | 2 |
| `text_appF5_exact_solvers.py` | Appendix F.5, 'Exact solvers' | 19 | 0 |
| `text_appF5_three_objectives.py` | Appendix F.5, 'Three objectives' (greedy view, 30k steps) | 15 | 1 |
| `text_appF5_two_objectives.py` | Appendix F.5, text below the table 'Two objectives' (30k steps) | 17 | 1 |
| `text_appF7_compute.py` | Appendix F.7: compute | 54 | 10 |
| `text_appG1_capacity.py` | Appendix G.1: capacity test (zero-shot transfer of the KP50-trained models) | 4 | 0 |
| `text_appG1_conditions.py` | Appendix G.1 / F.2: evaluation conditions (101 uniform, 101 end-packed, 201 uniform) | 22 | 1 |
| `text_appG1_end_test.py` | Appendix G.1: the end test, the weight window and the pooled answers | 32 | 1 |
| `text_appG1_kp100_kp200.py` | Appendix G.1: fine-tunes at 100 and 200 items (10k / 5k steps) and zero-shot transfer | 25 | 3 |
| `text_appG1_learning_curves.py` | Appendix G.1: learning curves of the 30k-step fine-tunes (sel, 101 uniform conditions) | 9 | 1 |
| `text_appG2_graph.py` | Appendix G.2 on graphs: squared service, training length, checkpoint selection | 15 | 0 |
| `text_appG2_knapsack_tsp.py` | Appendix G.2 in-text numbers (knapsack n <= 50 and TSP) | 36 | 3 |
| `text_sec7_1_published.py` | Section 7.1 text (published solvers); restated in the abstract, Sections 1 and 7.7; NSGA-II times of App. F.7 | 53 | 2 |
| `text_sec7_3_knapsack.py` | Section 7.3 in-text numbers (knapsack: our model, and PMOCO on KP50) | 28 | 1 |
| `text_sec7_3_kp100_kp200.py` | Section 7.3 (At 100 and 200 items) and Section 7.7 | 22 | 1 |
| `text_sec7_3_matched_controls.py` | Section 7.3: matched control, two objectives (30k steps) | 8 | 1 |
| `text_sec7_4_reference_point_gain.py` | Section 7.4: interior-answer share of the matched losses (greedy, 30k steps, three objectives) | 11 | 0 |
| `text_sec7_4_three_objectives.py` | Section 7.4: three objectives, in-text numbers | 33 | 2 |
| `text_sec7_5_tsp.py` | Section 7.5 in-text numbers (bi-objective TSP, n = 13) | 19 | 2 |
| `text_sec7_6_real_networks.py` | Section 7.6 and Appendix G.2, real networks | 42 | 0 |
