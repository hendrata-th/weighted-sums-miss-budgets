# design5A: Paper A, round 5 — spread the knapsack budget over the front

8 Dec 2026. [removed: workflow note] One command runs everything, and [removed: workflow note]. The round is
knapsack only and has no graph runs. The real network (old item 7) is still deferred. Everything below is unrefereed
until the results are in.

## 0. Why this round

Round 4 (design4A, [removed: pointer to working notes]) found that budget training fails on
PMOCO's KP50 benchmark in one direction only: r1, where z2 is the budget and z1 is maximised.

- It fails in PMOCO's network whether trained from scratch or fine-tuned.
- It also fails in OUR network when that is trained on PMOCO's instance law. So the architecture is not the cause.
- The ideal-point Tchebycheff loss (tchI) works in both networks.

**Diagnosis**, checked on the instances. Until now the budget was z2 >= c * U2 for c in [0, 1], with U2 the LP bound on
z2. How much of that range lies on the front varies by instance law:

| instance law | z2 range of the front, in units of U2 | conditions that land on the front |
|---|---|---|
| PMOCO's (values and weights U[0,1], n = 50, capacity 12.5) | about [0.77, 1.00] | 23% |
| ours (rounds 1-4) | from 0.44 | 56% |
| graphs | the budget range is the front's PC range | 100% |

On PMOCO's law, the other 77% of conditions all collapse onto the max-z1 end. Training spends most of its samples
there, and evaluation (101 conditions) has only about 23 conditions for about 46 Pareto points.

**Fix.** Set the budget as z2 >= lo + c (hi - lo), using two LP (fractional-knapsack) solves:

- hi = U2;
- lo = the value of z2 at the LP optimum of z1, pulled 20% of the range lower.

No exact solver is involved. With this range, 81% of conditions land on the front on PMOCO's law (worst instance 50%)
and 72% on ours. On 3 of the 40 PMOCO instances the range starts slightly above the front's low end; anchoring covers
that end.

## 1. How to run

```bash
unzip design5A.zip && cd scaled-run-5A
SMOKE=1 P=4 ./run_all5.sh                 # about 1 minute on CPU; checks every code path (numbers meaningless)
rm -rf ckpt results logs smoke_r3 smoke_r4 results5A_*.tar.gz
R4=<project>/run4A R3=<project>/run3A \
  DEVICES="<gpu list>" P=24 nohup ./run_all5.sh > run5A.log 2>&1 &
```

- **GPUs.** `DEVICES` must name real GPUs, e.g. `DEVICES="cuda:0 cuda:1 cuda:2"` (jobs are spread over them
  round-robin), or be `DEVICES=auto` for every visible GPU. A full run without DEVICES, or with a device that does
  not exist, stops at once with a message. The second line of the log lists the devices used.
- **Python.** The scripts use the first of: `PY=/path/to/python` if you set it; an activated virtualenv; or a
  `venv/bin/python` in the launch folder, in the package folder, or up to 3 folders above it. Otherwise they use
  `python3`. They stop at once, with a message, if that Python cannot import torch. The first line of the log shows
  which Python was used.
- `R4` and `R3` are the round-4 and round-3 run folders (the paths in their logs). Part A re-scores their
  checkpoints; part B does not need them. If a folder is missing, its part-A jobs are skipped and nothing fails.
- `P` is the number of concurrent GPU jobs. There are 10 long PMOCO runs and about 50 short jobs; P = 24 starts the
  long runs and part A together.
- Switches: `A=0` skips part A, and `B=0` skips part B. Re-running the script skips finished training and redoes the
  evaluations.
- **Time.** The long pole is PMOCO from scratch: 160k steps, about 5.6 h each in round 4, and all 10 run in parallel.
  Everything else fits alongside, so the total is about 6.5 h at P = 24. Part A finishes in the first hour or so. For
  an early look, run `python3 summarise5.py` at any time; it summarises whatever files exist.
- [removed: workflow note] `results5A_<date>.tar.gz` (results/ and logs/). The summary is `results/summary5.txt`.

## 2. File map

```
scaled-run-5A/
  design5A.md        this file
  run_all5.sh        one command (section 1); builds the job queue
  job5.sh            one job (train or evaluate); called by run_all5.sh
  summarise5.py      results/summary5.txt: tables plus every prediction below with HELD / NOT HELD
  kp/kp_learn.py     our knapsack model. CHANGED: budget_range(), cond_pair(), train --brange unit|front,
                     eval/evalpm --remap (see the docstring, "Round 5")
  kp/kp_exact.py     exact bi-objective knapsack fronts (unchanged)
  pmoco/pmoco_budget.py  PMOCO (Lin et al., ICLR 2022; MIT). CHANGED: train --brange, eval --remap
  pmoco/MOKPModel.py, PMOCO_LICENSE, pmoco_kp50_pretrained.pt, kp50_fronts.json (40 exact KP50 fronts), kp_exact.py
```

## 3. Definitions (as in rounds 1-4 unless marked new)

- **Instances.** Both objectives are maximised. r1 is the regret when z2 >= b is the budget and z1 is maximised; r2
  is the reverse. A regret is the gap to the exact front at each Pareto point's level, as a share of the front's range
  in that objective.
- **Anchored worst regret.** The front's two lexicographic endpoints (two single-objective solves) are added to the
  method's answers, and the regret is the maximum over budgets. This is the headline metric.
- **Failure.** A budget with no answer inside it.
- **Oracle.** The tie-counting lambda-sweep: every supported point of the exact front. On these instances it equals
  the one-answer-per-price sweep (round 4).
- **Beat.** A seed whose anchored worst regret is below the oracle's. "Both" means r1 and r2 at once.
- **Views.**
  - greedy: PMOCO's own protocol, argmax decoding with one answer per condition.
  - sel: the best of 50 samples per condition, by the model's own rule.
  - arch: the Pareto envelope of all samples.
- **NEW condition kinds**, for bud and pen only. tchI, tch and ws are unchanged.
  - `unit` (rounds 1-4): the budget is z2 >= c * U2, and the network receives c.
  - `front` (trained this way, name suffix `R`, e.g. `budR-sc`, `pm-penR`): the budget is
    z2 >= lo + c (hi - lo), and the network receives c.
  - `remap` (a unit-trained model scored with the budgets spread over the range, suffix `+R`, e.g. `bud+R-sc`): same
    budgets as front, and the network receives the budget fraction it was trained on, (lo + c (hi - lo)) / U2.

## 4. Runs

**Part A: re-score old checkpoints, no training.** Each budget checkpoint is scored both as trained (`unit`) and
remapped (`+R`), with the same instances and protocol.

- PMOCO:
  - round-4 from scratch: bud and pen at 160k, plus the tchI control;
  - round-4 long fine-tune: bud and pen at 30k and 60k;
  - round-3 fine-tune: bud, pen and tchI at 15k;
  - the published model.
- Our model on PMOCO's law (round 4): bud and pen at 3k and 15k, plus the tchI control.
- Our model on our own law (round 3): bud and pen at 1.5k and 3k. This shows whether the remap helps or hurts where
  coverage was already 56%.

**Part B: retrain with the front range (`--brange front`).** All are scored on the same instances as part A.

| item | model | steps | seeds |
|---|---|---|---|
| B1 | PMOCO from scratch, budR and penR | 160k (checkpoints at 40k and 80k), as in round 4 | 5 |
| B2 | PMOCO fine-tuned from the published model, budR and penR | 30k (checkpoint at 15k) | 5 |
| B3 | our model on PMOCO's law, budR and penR | 15k (checkpoint at 3k), as in round 4 | 5 |
| B4 | our model on our own law, budR and penR | 3k (checkpoint at 1.5k; the default length) | 5 |

## 5. Pre-stated predictions

`summarise5.py` prints each one with HELD or NOT HELD. "Seeds" means at least 80% of seeds, i.e. 4/5.

- **A1 (PMOCO, remap only).** For every unit-trained bud and pen checkpoint, remapping at test time at least halves
  the r1 failures and lowers the anchored worst r1 (sel) by at least 2 points.
- **A2 (our model on PMOCO's law, remap only).** The same as A1.
- **A3 (our law, indicative).** The same check, reported but not pre-judged. Coverage was already 56% there, so the
  effect should be small.
- **B1.** PMOCO from scratch, budR and penR (sel, final step), beats the sweep in both directions on at least 4/5
  seeds.
- **B2.** PMOCO fine-tune, budR and penR (sel, final step), beats the sweep in both directions on at least 4/5 seeds.
- **B3.** Our model on PMOCO's law, budR and penR (sel, 15k), beats the sweep in both directions on at least 4/5
  seeds.
- **B4 (no harm on our law).** budR and penR (sel, 3k) still beat the sweep in both directions on 5/5 seeds. Against
  the unit-trained model at the same step, the worst per-condition regret is at most 1 point higher, and the archive
  unsupported recall at most 3 points lower.
- **C (indicative).** Our pm-budR and pm-penR come within 1 point of pm-tchI in both directions. This is reported,
  but it is not a pass/fail claim.

## 6. What the outcomes mean

| outcome | reading |
|---|---|
| A1/A2 hold | The failure was mostly evaluation resolution. Spreading the budget at test time fixes old models for free. |
| B1-B3 hold | The failure was the budget range. One deployable change, two LP solves per instance, makes budget training work on PMOCO's benchmark in both architectures. The paper's rule becomes: "condition on a parameter that spreads over the front". tchI (direction from the ideal point) and the front-range budget are two instances of it. |
| B fails but A partly helps | Coverage explains part of it. Something else is left in the r1 direction, for example the end of the z2 range, where the budget nearly equals the single-objective optimum of z2. The next step is to look at where the worst r1 budgets sit. |
| B4 fails | The new range trades off against what worked on our law. Keep `unit` there, and report the range as law-dependent. |

## 7. Not in this round

- Graph runs: the graph budget already covers the front.
- The real network.
- The entropy bonus (dropped after round 4).
