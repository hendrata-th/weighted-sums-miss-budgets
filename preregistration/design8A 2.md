# design8A: Paper A, round 8. Knapsack at the sizes neural MOCO papers report, and a scoring fix

Shipped 10 Dec 2026. Package: `design8A.zip` (folder `scaled-run-8A/`). Smoke-tested from a clean unzip.

## 1. Why this round

1. **Scale.** Every published-solver number in the draft is on KP50 and TSP13. Neural MOCO papers report KP100 and KP200,
   and a reviewer will ask whether the gap survives there. Exact fronts at those sizes turned out to be cheap (section 2),
   so we can score the published models of those sizes, NSGA-II and our fixes against exact fronts.
2. **A scoring bug, found while packaging [removed: workflow note].** EMNH and NHDE-P report float32 objective values. Round 7 compared
   them with the float64 exact fronts at tolerance 1e-9, so a Pareto value found exactly usually counted as a miss (and
   could miss its own budget). The same holds for our own knapsack model on PMOCO's law (`kp_learn.py evalpm`).
   Item 1 re-scores all of it.

## 2. Facts found while packaging (not predictions)

**Exact fronts.** NHDE ships 200 test instances per size (`NHDE-P/MOKP/POMO/data/testdata_kp_size{100,200}.pt`, MIT; the
same law as PMOCO: weights and values U[0,1], capacity 25). The 3-D dominance DP (`kp_exact.py`) gives the exact front
of the first 40 in about 2 s (n = 100) and 20 to 50 s (n = 200) per instance. They are shipped as
`pmoco/kp100_fronts.json` and `pmoco/kp200_fronts.json`, and `run_all8.sh` checks them against NHDE's files.

| | Pareto values / instance | unsupported | exact sweep worst r1 / r2 | exact sweep HV ratio |
|---|---|---|---|---|
| KP50 (PMOCO's 40) | 46 | 77.8% | 18.5 / 20.1% | 0.973 |
| KP100 (NHDE's first 40) | 145 | 87.0% | 13.9 / 12.2% | 0.984 |
| KP200 (NHDE's first 40) | 334 | 91.4% | 9.8 / 9.7% | 0.988 |

More of the front is unsupported as n grows, but the exact sweep's worst regret, in units of the front's range, falls.
The gaps between supported points get narrower relative to the range. So the question at scale is whether the solvers
people use come anywhere near the exact sweep, not how large the sweep's own gap is.

**The float32 bug, measured (NHDE-P on CPU here, 40 instances).**

| | sup recall | uns recall | worst r1 / r2 |
|---|---|---|---|
| KP50, round-7 scoring | 50.2% | 14.2% | 16.4 / 13.3 |
| KP50, snapped | 76.0% | 23.7% | 14.9 / 12.1 |
| TSP13, round-7 scoring | 83.7% | 37.7% | 9.0 / 10.5 |
| TSP13, snapped | 99.7% | 61.5% | 7.9 / 7.4 |

The fix (`kp_learn.snap`) replaces an answer by the exact Pareto value within 1e-4 in max-norm. The float32 error is at
most 5e-6 at n = 50 and 3e-5 at n = 200, and the smallest gap between two Pareto values of any test instance is 1.9e-3
(n = 50), 1.2e-3 (n = 100) and 2.5e-4 (n = 200). So the rule is unambiguous. On the NHDE-P runs every answer was either
within 1e-5 of a Pareto value or more than 1e-3 away, except one answer that is genuinely 8.5e-4 below one.

**What the bug touches in the draft.** Affected: Table 1's EMNH, NHDE-P and EMNH-rollout rows; tab:E1b's EMNH and
NHDE-P rows; the E6 rows "Ours ..., PMOCO's law"; and the "4 to 9 times" sentence (NHDE-P's ratio goes from 3.6 to 3.2
on CPU). Not affected: every PMOCO row (values are recomputed in float64 from the chosen items), E8 TSP (same),
NSGA-II (float64), E5 (integer values) and every graph experiment (integer PC and Susp).

**Previews seen while packaging.**
- NHDE-P on KP100, snapped: supported 68%, unsupported 18%, worst 8.5 / 7.5 against the sweep's 13.9 / 12.2.
- PMOCO's published KP100 model, greedy, on 5 instances: worst 17.5 / 16.3 against the sweep's 13.7 / 11.1 on those 5.
- NSGA-II (run here, all 40 instances):

| settings | KP50 | KP100 | KP200 |
|---|---|---|---|
| pop 100 x 400 | 10.1 / 8.8 | 29.8 / 34.3 | 48.5 / 46.9 |
| pop 200 x 1000 | 1.6 / 2.2 | 18.3 / 21.2 | 37.5 / 34.5 |

  At n = 200, 40k evaluations do not reach the ends of the front. The pop 200 x 5000 runs had not been seen when the
  predictions were written.

## 3. Items

1. **Re-scoring (cheap).** EMNH and NHDE-P on KP50 and TSP13 again, exactly as round 7, now storing every raw answer;
   the summary scores each run both ways (round-7 scoring and snapped) from the same answers. Our PMOCO-law knapsack
   models (round 4 `kpm_{ws,tchI,bud,pen}`, round 5 `kpmR_{bud,pen}`, 15k steps, 5 seeds) re-evaluated with `--snap 1e-4`
   (the unsnapped scores are kept beside them, keys `~raw`).
2. **Published solvers at n = 100 and 200**, each with its own published model of that size and its own protocol:
   PMOCO (greedy = its protocol, 101 preferences; sel and arch over n samples per preference), EMNH (sel, arch), NHDE-P.
3. **NSGA-II** at n = 50, 100, 200 with pop 100 x 400, 200 x 1000 and 200 x 5000 (pymoo; skipped if the venv has no
   pymoo; [removed: workflow note]).
4. **The fixes at scale.** PMOCO's published KP100 and KP200 models fine-tuned with `tchI` (Tchebycheff from the ideal
   point) and `budR` (budgets over the front's range), plus the control `tch` (PMOCO's own loss, same steps).
   n = 100: 10k steps, batch 64, checkpoints at 2k and 5k; tchI and budR 5 seeds, tch 3 seeds.
   n = 200: 5k steps, batch 32, checkpoint at 2k; 3 seeds each. 100 rollouts per instance in training.
   Every checkpoint is scored on the exact fronts (greedy, sel, arch).
5. **Zero-shot transfer.** The KP50-trained PMOCO `tchI` (round 4 seeds 0-2 + round 6 seeds 3-4) and `budR` (round 5)
   from-scratch models at 160k steps, scored at n = 100 and 200.

Code changes (all marked "Round 8" in the docstrings): `pmoco_budget.py` gains `--n`, `--pretrained`, `--P` and a batched
evaluation (all 40 instances per condition; float64 values from the chosen items; raw answers stored).
`pub_eval.py` gains `--size` and `--snap` and stores raw answers. `kp_learn.py` gains `snap()` and `evalpm --snap`.
`nsga/nsga8.py` is round 7's NSGA-II script with sizes. `pmoco/make_fronts8.py` rebuilds the shipped fronts.

## 4. Run

```
R4=<project>/run4A R5=<project>/scaled-run-5A \
R6=<project>/run6A DEVICES="<gpu list>" P=12 PCPU=16 \
nohup ./run_all8.sh > run8A.log 2>&1 &
```

- `P` = parallel GPU jobs; about 4 per GPU. A training job at n = 200 should need roughly 3 to 5 GB (estimate).
- The script clones PMOCO (8e734c8), EMNH (f5740a8) and NHDE (f9bca1b) into `ext/` (or takes `PMOCO=`, `EMNH=`, `NHDE=`
  paths). It finds the venv's Python as before, or takes `PY=`.
- Switches `I1=0` ... `I5=0` skip an item. The step counts can be changed with `STEPS100=`, `STEPS200=`, `B100=`, `B200=`.
- Smoke test (CPU, about 15 minutes; numbers meaningless): `SMOKE=1 P=4 PCPU=2 ./run_all8.sh`.

**Cost (estimates, not measured on a GPU).** On KP50, a 30k-step PMOCO fine-tune took about 50 minutes on a shared GPU.
Per-step cost grows roughly with n^2 times the rollout width, so a guess is 1 to 3 h per n = 100 job and 2 to 5 h per
n = 200 job. EMNH's per-weight fine-tuning took 22 minutes at n = 50; at n = 200 perhaps 2 to 4 h. With 3 GPUs and P = 12
the whole run should take about 6 to 10 h. Every training log prints `secs` every 100 steps, so the first hour shows the
real rate.

**Output.** `results/summary8.txt` (tables for items 1-5 and the predictions below, HELD / NOT HELD) and
`results8A_<date>.tar.gz` (results + logs). [removed: workflow note]

## 5. How the summary scores

Worst = anchored worst per-budget regret averaged over the 40 instances (as in round 7 and tab:E1b). A model or seed
*beats* the exact sweep if its worst regret is lower in both directions. Recall = share of the front's supported or
unsupported values that some answer reaches. Fine-tuned rows are means over seeds, with the number of seeds that beat.

## 6. Predictions (stated before the run; checked by summarise8.py)

Item 1 (re-scoring, KP50 and TSP13):
- **R1a.** Snapping raises the KP50 supported recall of NHDE-P sel and EMNH sel by at least 15 points each.
- **R1b.** NHDE-P sel, snapped, beats the exact sweep in both directions on KP50 and on TSP13.
- **R1c.** EMNH sel: snapping lowers its KP50 worst regret by at least 1 point in both directions.
- **R1d.** Snapped, the supported/unsupported recall ratio is at least 3 for EMNH sel and NHDE-P sel on KP50.
- **R1e.** Our PMOCO-law models (tchI; bud over the front range), sel: snapping lowers worst regret by at least 1 point
  in at least one direction, for each.

Items 2-3 (published solvers and NSGA-II at scale):
- **S1.** PMOCO's published model, greedy (its own protocol), loses to the exact sweep in at least one direction at both
  n = 100 and n = 200.
- **S2.** The supported/unsupported recall ratio is at least 3 for PMOCO greedy, EMNH sel and NHDE-P sel at n = 100 and 200.
- **S3.** NHDE-P sel beats the exact sweep in both directions at n = 100 and 200.
- **S4.** EMNH sel does not beat the exact sweep in both directions at n = 200.
- **S5.** NSGA-II with pop 200 x 5000 loses to the exact sweep in at least one direction at n = 200.

Items 4-5 (fixes at scale):
- **F1.** tchI fine-tune, sel: beats the exact sweep in both directions on at least 4 of 5 seeds at n = 100.
- **F2.** tchI fine-tune, sel: at least 2 of 3 seeds at n = 200.
- **F3.** budR fine-tune, sel: at least 4 of 5 seeds at n = 100 and at least 2 of 3 at n = 200.
- **F4.** The control (PMOCO's own loss, same fine-tune), greedy: beats the sweep in both directions on at most 1 seed at
  each size, so the gain comes from the loss and not from extra training.
- **F5.** tchI fine-tune, greedy: at least twice the unsupported recall of PMOCO's published model (greedy) at both sizes.
- **F6.** tchI fine-tune, archive: within 1 point of NHDE-P sel, or better, in both directions at n = 100 and 200.
- **Z1.** KP50-trained tchI (from scratch), zero-shot at n = 100, greedy: beats PMOCO's published KP100 model (greedy) in
  both directions on at least 3 of its 5 seeds.

## 7. What the outcomes mean for the paper

- R1 held: Table 1, tab:E1b and the E6 "Ours" rows are replaced by the snapped numbers, and the "4 to 9 times" sentence
  becomes whatever the snapped ratios give (likely "3 to 9 times"). R1d failing would weaken that sentence and the
  abstract has to say it differently.
- S1 + S2 held: the measurement claim ("published solvers find supported points several times more often, and the
  standard yardstick hides it") holds at the sizes those papers report.
- S3 held: NHDE-P, which already conditions on the front's geometry, is the published method that closes the gap; the
  paper says so, and our contribution there is the explanation (coverage lemma), not a new method.
- F1-F4 held: the "one-line change" claim holds at n = 100 and 200, not only on KP50. F4 failing (the control also wins)
  would mean extra training alone closes the gap at scale, and the E6 claim must be limited to KP50.
- The sweep's own gap shrinks with n in range units (section 2). The paper should report this plainly: the unsupported
  share rises, the exact sweep's worst regret falls, and practical solvers sit far above both.
