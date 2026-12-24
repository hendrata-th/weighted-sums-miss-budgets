# design9A: Paper A, round 9. Do the learned fixes reach the ends of the front at 200 items?

Shipped 10 Dec 2026. Package: `design9A.zip` (folder `scaled-run-9A/`). Smoke-tested from a clean unzip.

## 1. Why this round

Round 8 left one open cell: at n = 200 items, no fine-tune (tchI, budR; 5k steps) beat the exact weighted-sum sweep,
and the draft now says so in the scope sentence, in tab:E6b and in the limitations. The post-hoc diagnosis (in the
draft, labelled post hoc) was that the fine-tunes are fine in the middle of the front and fail at its ends: their
worst budget sits at 97 to 98% of the range, and over the first 95% of the range tchI sel scores 5.3 / 5.7 against the
sweep's 8.6 / 8.5. This round tests that diagnosis with stated predictions and tries the two obvious fixes:

1. **More training** (30k steps instead of 5k at n = 200; 30k instead of 10k at n = 100).
2. **End-weighted training conditions** (arcsine sampling, more training conditions near both ends of the front).

It also checks a third candidate that turns out not to be one (section 2): denser evaluation conditions near the ends.
And it tests round 8's other loose end: why the KP50-trained models collapse zero-shot at n = 200 but not at n = 100.

## 2. Facts found while packaging (not predictions)

**Where round 8's fine-tunes stop.** From round 8's stored answers (n = 200, 5k steps, sel view), each condition's answer
sits at some fraction of the front's z2 range. The answer closest to the z2 end always comes from the extreme
condition (c = 0 for tchI, budget fraction 1 for budR), and neighbouring conditions step only 0.2 to 1.0 points of
the range. What is missing is the last stretch:

| n = 200, 5k, sel | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| tchI: stops short of the z2 end by | 1.9% | 0.8% | 0.3% |
| tchI: worst r1 (budgets near the z2 end) | 20.5 | 12.4 | 10.4 |
| budR: stops short of the z2 end by | 1.7% | 1.8% | 1.4% |

Budgets in that last stretch can only be met by the anchor (the max-z2 endpoint), whose z1 is far lower, so across the
three tchI seeds a shortfall of 1.9% instead of 0.3% goes with 10 more points of worst regret. The archive (every one of the 20,200 sampled answers) stops
in the same place (tchI seed 0 arch: worst r1 20.4). The control (PMOCO's own loss) and the published model reach both
ends within 0.1 to 0.4%. At n = 100 (10k steps, seed 0) tchI stops 1.1% short and budR 0.4%.

So the problem is the extreme answer itself, not the gaps between conditions. Packing more conditions near the ends
should not help (predictions A1 and A2 say so). Item 1 checks this on round 8's checkpoints because it costs minutes.

**Same seeds, same first steps.** A round-9 tchI or budR run with seed s draws exactly the instances and conditions of
round 8's run with seed s, so its 5k checkpoint repeats round 8's up to GPU nondeterminism. The arcsine runs (tchIe,
budRe) draw the same instances with the conditions transformed, so each is paired with its uniform twin.

**Capacity-variant fronts (item 4).** The KP50-trained models collapse on KP200 (HV 0.75 to 0.84) but not on KP100
(HV 0.98). Both use capacity 25, which is half the expected total weight at n = 100 but a quarter at n = 200 (at
n = 50, 12.5 is also half). To separate item count from the capacity ratio, the same 40 test instances were solved
exactly at another capacity (`pmoco/make_fronts9.py`, same DP):

| | Pareto values / instance | unsupported | exact sweep worst r1 / r2 |
|---|---|---|---|
| KP100, capacity 25 (round 8) | 145 | 87.0% | 13.9 / 12.2 |
| KP100, capacity 12.5 (quarter) | 91 | 83.1% | 14.4 / 15.1 |
| KP200, capacity 25 (round 8) | 334 | 91.4% | 9.8 / 9.7 |
| KP200, capacity 50 (half) | 536 | 93.3% | 8.3 / 8.1 |

## 3. Items

1. **Spacing check (minutes).** Round 8's final fine-tunes (n = 100: 10k steps, tchI and budR 5 seeds, tch 3 seeds;
   n = 200: 5k steps, 3 seeds each) and PMOCO's published model re-scored under three condition sets: uniform 101
   (round 8's), arcsine 101 (t_j = sin^2(pi j / 200), same count, packed near both ends: 13 of the 101 conditions fall
   in the first 4% of the condition range instead of 5), and uniform 201.
2. **Long fine-tunes.** PMOCO's published model of each size fine-tuned for 30k steps (`ftL`), learning rate 1e-4,
   checkpoints at 5k, 10k and 20k, 100 rollouts per instance, as in round 8.
   - n = 200 (batch 32): tchI, budR, tchIe, budRe and the control tch, seeds 0-2 (15 runs).
   - n = 100 (batch 64): tchI and tchIe seeds 0-4, the control tch seeds 0-2 (13 runs). budR is left out at n = 100
     because it already beat the sweep on 5 of 5 seeds at 10k.
   - `tchIe` / `budRe` = tchI / budR with the training condition drawn as sin^2(pi U / 2), U uniform (the arcsine
     law, density 1 / (pi sqrt(c (1 - c)))): about 13% of training conditions fall within 0.04 of each end (26% in all), against 4% (8%).
3. **Learning curves.** Every round-9 checkpoint (5k, 10k, 20k, 30k) scored on the exact fronts with uniform 101 and
   arcsine 101 conditions (greedy, sel, arch).
4. **Capacity test.** The KP50-trained from-scratch models of round 8's zero-shot item (tchI: round 4 seeds 0-2 and
   round 6 seeds 3-4; budR: round 5 seeds 0-4; 160k steps) and PMOCO's published model of the same size, scored on KP100
   at capacity 12.5 and on KP200 at capacity 50 (uniform 101).

Code changes (all marked "Round 9" in the docstrings; everything is off by default, so every earlier command behaves as
before): `pmoco_budget.py train --csample arcsine`, `eval --spacing arcsine` and `eval --cap C` (the evaluator refuses
fronts made at another capacity than the one it uses); `pmoco/make_fronts9.py` rebuilds the capacity-variant fronts.
The summary adds three diagnostics to every row (section 5).

## 4. Run

```
R4=<project>/run4A R5=<project>/scaled-run-5A \
R6=<project>/run6A R8=<project>/run8A \
DEVICES="<gpu list>" P=12 nohup ./run_all9.sh > run9A.log 2>&1 &
```

- Unzip next to `run8A` (for example as `<project>/run9A`). The venv is found as before
  (or `PY=`). The script clones PMOCO (8e734c8) into `ext/`; `PMOCO=<project>/run8A/ext/PMOCO`
  re-uses round 8's clone instead.
- Order: items 1 and 4 (a few minutes) start first, then the 28 training runs (n = 200 first), then item 3.
  Re-running the script skips finished training runs.
- Switches: `I1=0` ... `I4=0` skip an item; `STEPS9=`, `CK9=`, `MODES200=`, `MODES100=`, `SEEDS200=`, `SEEDS100=` change
  the training grid.
- Smoke test (CPU, about 25 minutes on 4 cores; numbers meaningless): `SMOKE=1 P=4 ./run_all9.sh`.

**Cost (from round 8's logs, same GPUs, P = 12).** Round 8 ran at 0.20 s per step at n = 100 (batch 64) and 0.25 s per
step at n = 200 (batch 32) with 12 jobs on 3 GPUs. A 30k-step run then takes about 1.7 h (n = 100) and 2.1 h
(n = 200). 28 runs in slots of 12 come to about 5 to 5.5 h; the evaluations add about 20 minutes. Round 8 used the
same memory per job, so P = 12 is known to fit.

**Output.** `results/summary9.txt` (tables for items 1-4 and the predictions below, HELD / NOT HELD) and
`results9A_<date>.tar.gz` (results + logs). [removed: workflow note]

## 5. How the summary scores

As in round 8: worst = anchored worst per-budget regret, % of the front's range, averaged over the 40 instances, then
over seeds; a seed *beats* the exact sweep if its worst regret is lower in both directions. New columns, all computed
from the stored answers:
- **in95**: the same worst regret over budgets in the first 95% of the range only (r1: budgets below 95% of the z2
  range; r2: likewise for z1). This is round 8's post-hoc interior number, now in every row.
- **short**: how far the answers stop short of the z1 end and of the z2 end, % of the range (0 = the end is reached).
- **ends**: distinct answers within 5% of each end (the sweep line gives the exact front's count there: 41 and 41 of
  334 at n = 200).

## 6. Predictions (stated before the run; checked by summarise9.py)

Item 1 (spacing, round 8's checkpoints):
- **A1.** Spacing alone does not fix the end: arcsine 101 changes the worst regret of round 8's tchI and budR fine-tunes
  (sel, n = 200) by less than 2 points in each direction, compared with uniform 101.
- **A2.** Nor do more conditions: uniform 201 changes them by less than 2 points in each direction.
- **A3.** Arcsine spacing does not hurt the middle: in95 rises by at most 1 point (tchI and budR sel, n = 200, both
  directions).
- **A4.** With arcsine spacing, PMOCO's published model (greedy and sel) still loses to the sweep, and the control (tch)
  beats it on at most 1 seed, at n = 100 and 200.

Items 2-3 (long and end-weighted fine-tunes; uniform 101 unless stated):
- **L1.** tchI at 30k, sel: beats the exact sweep in both directions on at least 2 of 3 seeds at n = 200.
- **L2.** budR at 30k, sel: at least 2 of 3 seeds at n = 200.
- **L3.** The control tch at 30k (greedy and sel) beats the sweep on at most 1 seed at n = 100 and at n = 200.
- **L4.** tchIe beats tchI at n = 200 (30k, sel) on worst regret in both directions, with in95 within 1 point of tchI's.
- **L4b.** budRe lowers budR's worst r1 at n = 200 (30k, sel) by at least 2 points, with r2 not worse by more than 1.
- **L5.** tchI at 30k, sel: beats the sweep on at least 4 of 5 seeds at n = 100 (round 8 at 10k: 3 of 5).
- **L6.** The better of the tchI and tchIe archives at 30k is within 1 point of NHDE-P sel at n = 200 (3.7 / 4.3), or
  better, in both directions.
- **L7.** tchI sel worst r1 at n = 200 falls by at least 3 points from 5k to 30k steps.
- **M1.** End coverage drives the worst regret at n = 200: over every tchI / tchIe / budR / budRe seed and checkpoint
  (sel, uniform 101, round 8's included), the Spearman correlation of worst r1 with the z2-end shortfall is at least
  0.6, and likewise for worst r2 with the z1-end shortfall.

Item 4 (capacity):
- **Z2a.** KP50-trained tchI (greedy) collapses on KP100 at capacity 12.5: HV ratio below 0.9 on at least 3 of 5 seeds.
- **Z2b.** It does not collapse on KP200 at capacity 50: HV ratio at least 0.97 on at least 3 of 5 seeds.

## 7. What the outcomes mean for the paper

- **M1 held**: the end-coverage diagnosis in the E6 paragraph at 100 and 200 items stops being post hoc. The draft can
  say that the learned fixes fail at n = 200 only at the ends of the front, with the pre-stated test as evidence.
- **A1-A3 held**: a reviewer's first suggestion (evaluate at more or better-placed preferences) is answered in one
  sentence: the extreme answers themselves stop short, so spacing does not help.
- **L1 or L2 held** (with L3): the fixes hold at n = 200 given longer training. tab:E6b gets the 30k rows, the scope
  sentence and the n = 200 limitation shrink, and the "loss, not compute" argument (L3) carries over.
- **L1 and L2 fail, L4 or L4b holds**: end-weighted training is the missing ingredient, which the method section
  should then use at every size (a cheap change). We would re-run n = 50/100 with it later.
- **All of L1, L2, L4, L4b fail**: n = 200 stays open in the paper, as now. We report the in95 result as the honest
  middle-of-the-front statement and keep the limitation.
- **L6 held**: our archive matches the strongest published solver at n = 200, which strengthens the E6 n = 200 paragraph.
- **Z2a and Z2b held**: zero-shot transfer across sizes fails when the capacity ratio changes, not because of the item
  count. One sentence in E6 (and a caution in the limitations: these models do not transfer across constraint
  tightness). If Z2a fails and Z2b holds, item count and ratio both matter; if Z2b fails, the ratio story is wrong.
  PMOCO's published model of the same size is scored at the new capacity too: if it also drops, no model of this kind
  transfers across constraint tightness, and the sentence is about the architecture, not about our training.
