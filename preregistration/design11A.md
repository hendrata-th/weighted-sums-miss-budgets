# design11A: Paper A, round 11. Is it the reference point?

Drafted 21 Dec 2026. Package: `design11A.zip` (folder `scaled-run-11A/`). Smoke-tested from a clean unzip.
Round 10 (design10A) was the last round that ran, so this is round 11.

## 1. Why this round

Paper A's strongest fix on knapsack is a one-line change to PMOCO's loss: measure the Tchebycheff scalarisation from an
LP estimate of the ideal point instead of from the origin (`tchI`). The theory behind it (prop:window, lem:idealside)
is about the reference point alone: from a far reference only a narrow window of preferences can reach the interior of
the front, and from the ideal side almost all of them can. But `tchI` changes three things at once against PMOCO's loss
`tch`: the reference point, the scaling (every objective divided by its LP bound U_i) and a 1e-3 augmentation term. At
two objectives it also draws its training conditions differently (c ~ U[0,1] instead of PMOCO's normalised U[0,1]^2).
So no experiment so far isolates the reference point, and the paper now says so [removed: internal remark]. design10A.md even
claimed that tch and tchI "differ only in the reference point"; that was wrong.

This round runs the missing corners of a 2 x 2 design, so that each pair differs in the reference point ONLY:

| | reference 0 (far, PMOCO's) | reference U (ideal side, LP-estimated) |
|---|---|---|
| raw values, no augmentation | `tch` = min_i p_i z_i (PMOCO's loss) | **`tchU`** = -max_i p_i (U_i - z_i) |
| values divided by U, augmentation 1e-3 sum z_i/U_i | **`tchS`** = min_i p_i z_i/U_i + aug | `tchI` = -max_i p_i (1 - z_i/U_i) + aug |

(Bold = new. Since -max_i p_i (r_i - z_i) = min_i p_i (z_i - r_i), each row is one formula with r = 0 or r = U.)
Pair A (`tch`, `tchU`) is PMOCO's recipe with only the reference moved; pair B (`tchS`, `tchI`) is our recipe with only
the reference moved. Within a pair the preference sampler is the same too.

The theory makes a prediction that can fail. For an exact solver the reference point sets everything and the scaling
changes almost nothing (section 2, computed). If training follows the theory, a far reference stays poor whether or not
it is scaled and augmented, and the ideal side wins in both pairs. If instead `tchS` closes most of the gap, the gain
comes from the scaling or the augmentation, and the window explains exact solvers only.

It is run twice: at three objectives (round 10's benchmark, where the window is 2.3% against 94%) and at two
objectives (PMOCO's own KP50 benchmark with 40 exact fronts, where the paper's main fix result lives).

## 2. Facts from exact solvers (computed before any learned run; not predictions)

**Two objectives** (PMOCO's 40 KP50 instances, 46.4 Pareto points each, 36.1 unsupported; PMOCO's 101 conditions,
solved exactly on the exact fronts; worst = anchored worst per-budget regret, % of range; exact weighted-sum sweep:
18.5 / 20.1):

| exact solver of | window share | distinct answers | unsupported recall | worst r1 / r2 |
|---|---|---|---|---|
| `tch` (0, raw) | 12.6% | 14.0 | 18.9% | 10.0 / 9.7 |
| `tchS` (0, scaled) | 12.7% | 14.1 | 19.6% | 9.9 / 9.6 |
| `tchU` (U, raw) | 95.6% | 39.2 | 80.6% | 3.6 / 2.9 |
| `tchI` (U, scaled) | 95.6% | 39.2 | 80.1% | 3.3 / 2.9 |

No exact answer outside its window is off the endpoints (0 violations in all four).

**Three objectives** (round 10's 40 instances, 1,105 preferences; `exact3/kp3_exact.json` for tch/tchI and the new
`exact3/kp3_exact11.json` for tchS/tchU: 88,400 more exact MIPs, same solver at transformed weights, see
`kp3_exact11.py`):

| exact solver of | estimated window | interior answers | interior answers inside the window | distinct interior points, 105 grid prefs | distinct interior points, all 1,105 |
|---|---|---|---|---|---|
| `tch` (0, raw) | 2.31% | 0.32% | 21% | 0.6 | 3.8 |
| `tchS` (0, scaled) | 2.32% | 0.31% | 23% | 0.3 | 3.4 |
| `tchU` (U, raw) | 94.19% | 27.16% | 29% | 23.2 | 145.1 |
| `tchI` (U, scaled) | 94.24% | 27.13% | 29% | 22.9 | 144.0 |

(Per instance, means over the 40 instances. Window = Monte Carlo share of the simplex, 200,000 Dirichlet draws per
instance, in each scalarisation's own coordinates. Interior answers = share of the 1,000 random preferences whose exact
answer is off the boundary of the front; the next column is the same share among the random preferences inside the
window. Computed by `summarise11.py --parts 3` with no learned results.)

F1 holds for all four: no exact interior answer lies outside its estimated window, and none comes from a preference
with a zero component. F3: no exact answer of the new files is beaten by any point found; round 10's file still holds
its two known tie-break drifts (ideal solver, instance 2, preferences 151 and 572; design10A), which `summarise11.py`
names and sets aside. `kp3_exact11.py` solves with the guard that round 10 added, so the new files have none.

So for exact solvers the reference point is the whole story: rescaling moves the window by at most 0.05 points at three
objectives and 0.1 points at two, and the exact interior share by at most 0.03 points at three objectives (unsupported
recall by at most 0.7 points at two).

Learned networks are not exact. In round 10 the far-reference controls returned interior points ten times as often as
an exact far solver (3.3-3.6% against 0.32%) by approximation, and tchI matched the exact ideal rate (27.8% against
27.1%). The open question is what the learned networks do when only the reference point moves.

## 3. Items

1. **Training (GPU), 32 runs.** All start from PMOCO's published KP50 checkpoint (`pmoco3/pmoco_kp50_pretrained.pt`,
   as in rounds 3-10) and fine-tune for 30k steps, learning rate 1e-4, 64 instances per step, 50 rollouts per instance,
   advantage divided by its standard deviation, checkpoints at 10k and 20k (all as in rounds 9-10).
   - Three objectives: the model widened as in round 10 (`pmoco3/pmoco3.py`), losses `tch tchS tchU tchI`, seeds
     0-2 (12 runs). Preferences uniform on the simplex for all four (round 10's `tch` and `tchI`, rerun here so that
     all four arms come from one run; their numbers double as a replication of round 10).
   - Two objectives: PMOCO's model unchanged (`pmoco2/pmoco_budget.py`), losses `tch tchS tchU tchI`, seeds 0-4
     (20 runs). `tch` and `tchU` use PMOCO's preference sampler and evaluation preferences (1 - t, t); `tchS` and `tchI`
     use c ~ U[0,1] and evaluation conditions c = t. So within each pair the sampler is the same; between the pairs it
     is not (the PMOCO-recipe pair keeps PMOCO's sampler).
2. **Evaluation (GPU, minutes per checkpoint).** Three objectives: every checkpoint on round 10's 40 instances and 1,105
   preferences, greedy / sel / arch (as round 10). Two objectives: every checkpoint of a step in one joint evaluation
   on PMOCO's 40 exact fronts with PMOCO's 101 conditions, greedy / sel / arch, plus the published model (as rounds 5-9).
3. **Scoring (CPU).** `summarise11.py`: at three objectives the round-10 scoring for all four exact scalarisations and
   every learned checkpoint (exact boundary test, exact Pareto check of every interior answer, window per scalarisation
   in its own coordinates); at two objectives unsupported recall, HV ratio, anchored worst regrets and wins against the
   exact sweep, and the exact facts of section 2.

## 4. Run

```
DEVICES="<gpu list>" P=9 nohup ./run_all11.sh > run11A.log 2>&1 &
```

- Unzip anywhere next to the earlier runs (for example `<project>/run11A`). The venv is
  found as before (or `PY=`). It needs torch, numpy, scipy with `scipy.optimize.milp` (scipy >= 1.9) and numba.
  Nothing is cloned: PMOCO's model file and published KP50 checkpoint ship in `pmoco3/`.
- Order: the 32 training runs, then the evaluations, then the CPU scoring. Re-running the script skips finished
  training runs and finished evaluations.
- Switches: `PARTS="3"` or `PARTS="2"` runs one part only (default both); `SEEDS3=`, `SEEDS2=`, `MODES=`, `STEPS11=`,
  `CK11=` change the training grid; `WORKERS=` (default 8) sets the CPU processes for the scoring; `EXACT=1` recomputes
  both exact files (about two hours on 4 cores; leave it off, the shipped files are the ones section 2 was computed from).
- Smoke test (CPU, a few minutes; numbers meaningless): `SMOKE=1 P=3 ./run_all11.sh`.

**Cost.** In round 10 the 9 fine-tunes ran in parallel on 3 GPUs and took 33-40 minutes each (52 minutes wall for the
whole round). This round has 32 fine-tunes of the same size. At about 3 jobs per GPU: on 3 GPUs (P = 9) about four
waves, roughly 2.5 hours; on 8 GPUs (P = 24) two waves, roughly 1.5 hours. Evaluation adds 10-30 minutes and the CPU
scoring 10-30 minutes with 8 workers. `PARTS="3"` alone is round 10's size (about an hour on 3 GPUs).

**Output.** `results/summary11.txt` (exact facts, every checkpoint, the arms at 30k, predictions HELD / NOT HELD),
`results/summary11.json`, and `results11A_<date>.tar.gz` (results + logs, small). [removed: workflow note]

## 5. How the summary scores

Three objectives: exactly as round 10 (design10A.md section 5), for each of the four scalarisations with its own
effective weights (tch, tchU: w = p; tchS, tchI: w = p / U). The window is the estimated window (the nadir estimate can
only be too high, so the estimated window lies inside the true one). The main number is the **interior-answer share**:
the share of the 1,000 random preferences whose greedy answer is a Pareto-optimal point off the boundary of the front
(exact checks). Two objectives: as rounds 5-9: unsupported recall, HV ratio, anchored worst regrets r1 / r2 against
the exact front, and **beats** = seeds whose r1 and r2 are both below the exact weighted-sum sweep's.

## 6. Predictions (stated before the run; checked by summarise11.py)

All at 30k steps, greedy view (PMOCO's protocol), mean over seeds.

Three objectives:
- **T0 (sanity, not a claim).** Every arm's HV0 is at least 0.97. If not, that arm is undertrained.
- **T1 (main test, pair B).** tchI's interior-answer share is at least 5 times tchS's. (Round 10: tchI 7.7 times tch.)
- **T2 (pair A).** tchU's interior-answer share is at least 5 times tch's.
- **T3.** Same reference, other treatment: tchS within a factor 2 of tch, and tchU within a factor 2 of tchI.
- **T4 (replication).** tch and tchI within 25% (relative) of round 10's shares (3.6% and 27.8%).

Two objectives:
- **M0 (sanity).** Every arm's HV ratio is at least 0.94 (the published model: 0.949).
- **M1 (main test, pair B).** tchI's unsupported recall is at least 1.5 times tchS's. (Round 5, from scratch: tchI
  16.0% against the control's 7.9%.)
- **M2 (pair A).** tchU's unsupported recall is at least 1.5 times tch's.
- **M3.** tchS within a factor 1.5 of tch, and tchU within a factor 1.5 of tchI.
- **M4.** tchI and tchU beat the exact sweep in both directions on at least 4 of 5 seeds; tch and tchS on at most 1.

Also reported, without predictions: the sel and arch views, 10k and 20k steps, HV with the nadir as reference at three
objectives, and every exact fact of section 2 re-checked (F1 no exact interior answer outside its estimated window,
F3 no point found by anything beats an exact answer, apart from round 10's two known drifts, F4 the exact interior share is set by the reference point).

## 7. What the outcomes mean for the paper

- **T1, T2, M1, M2 and T3, M3 hold.** The reference point is the active ingredient, for trained networks as for exact
  solvers. The limitations sentence "no experiment changes the reference point alone" goes, Finding C and Section 7 can
  say "moving the reference point" again, and the 2 x 2 becomes a small table (appendix, one line in 7.3 and 7.4).
- **T1/M1 fail with T3/M3 failing because tchS is far above tch.** Scaling and augmentation let a far-reference network
  reach the interior: the fix works, but not for the reason the window gives. The paper then says the window explains
  exact solvers and the fix's gain in training comes from scaling and augmentation, and the theory section loses its
  link to the learned fix.
- **Pair A holds, pair B fails (or the reverse).** The reference point matters without augmentation but not with it
  (or the reverse); the paper reports both pairs and names the interaction.
- **Only one of the two benchmarks agrees.** Reported as is; the three-objective result carries the window's
  m-scaling, the two-objective one the paper's main fix.
- **T4 fails.** Round 10 does not replicate within 25%; the round-10 numbers in Section 7.4 are then reported with
  this round's as a range.

## 8. Files

| file | what |
|---|---|
| `run_all11.sh`, `job11.sh` | the run (venv detection, device check, queues) |
| `exact3/kp3_exact.py`, `exact3/kp_exact.py`, `exact3/kp3_exact.json` | round 10's exact part, unchanged (tch and tchI scalarisations) |
| `exact3/kp3_exact11.py`, `exact3/kp3_exact11.json` | round 11's exact part: the tchS and tchU scalarisations on the same instances and preferences |
| `pmoco3/pmoco3.py` | three objectives: round 10's widened PMOCO model with the losses tchS and tchU added |
| `pmoco2/pmoco_budget.py` | two objectives: round 9's PMOCO script with the losses tchS and tchU added |
| `pmoco2/kp50_fronts.json` | PMOCO's 40 KP50 instances with exact fronts (as rounds 3-9) |
| `kp/kp_learn.py`, `kp/kp_exact.py` | scoring helpers used by pmoco_budget.py (unchanged from round 9) |
| `pmoco3/MOKPModel.py`, `PMOCO_LICENSE`, `pmoco3/pmoco_kp50_pretrained.pt` | PMOCO's knapsack model (MIT licence, commit 8e734c8) and published KP50 checkpoint |
| `summarise11.py` | scoring, tables, predictions |
