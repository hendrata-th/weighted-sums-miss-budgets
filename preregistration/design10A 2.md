# design10A: Paper A, round 10. Does the coverage window hold at three objectives?

Shipped 19 Dec 2026. Package: `design10A.zip` (folder `scaled-run-10A/`). Smoke-tested from a clean unzip.
Round 9 (design9A) was the last round that ran, so this is round 10.

## 1. Why this round

[removed: internal remark] the preference-coverage result as the most valuable one in Paper A, and specifically its scaling
with the number of objectives. Today the paper supports that scaling with a proposition (prop:window, checked) and a
Monte Carlo number at a borrowed geometry: PMOCO's two-objective knapsack box carried over to m objectives, which gives
13%, 1.5%, 0.17% and 0.018% for m = 2, 3, 4, 5. Every measurement is at m = 2. An [removed: internal remark] reviewer will ask whether the
window is real at m = 3, for an exact solver and for a trained network, and whether the ideal-side loss fixes it there.

This round answers that on a three-objective knapsack: PMOCO's KP50 law (50 items, weight and values U[0,1], capacity
12.5) with a third value column. It has two parts.

1. **Exact part (done here, shipped).** On 40 fixed instances, every Tchebycheff problem is solved exactly (MIP) for
   1,105 preferences (the 105-weight Das-Dennis grid with H = 13, which is PMOCO's three-objective grid size, plus 1,000
   uniform random weights), from PMOCO's reference (the origin) and from the ideal side (the LP bound). Each answer is
   classified exactly as on or off the boundary of the front. Section 2 has the numbers.
2. **Learned part (your GPUs).** PMOCO publishes no three-objective knapsack model, so its published KP50 model is
   widened to three objectives and fine-tuned for 30k steps under PMOCO's own loss (two preference samplers) or the
   ideal-side loss, 3 seeds each. Every checkpoint answers the same 1,105 preferences on the same 40 instances, and
   `summarise10.py` scores the answers against the exact part.

## 2. Facts from the exact part (computed before any learned run; not predictions)

Over the 40 instances (`exact3/kp3_exact.json`; all 88,400 Tchebycheff problems, 40 instances x 1,105 preferences x 2
references, solved exactly):

| | far reference (PMOCO's, the origin) | ideal side (the LP bound) |
|---|---|---|
| window share Pr(W) of the preference simplex | 2.3% | 94.2% |
| random preferences whose exact answer is off the boundary | 0.32% | 27.1% |
| 105-weight grid: weights in the window | 2.0 | 66.0 |
| 105-weight grid: distinct interior points returned, per instance | 0.6 | 22.9 |
| all 1,105 preferences: distinct interior points, per instance | 3.8 | 144.0 |
| HV0 of the answers (origin reference), share of the best known | 0.9987 | 0.9999 |
| HVnad (estimated nadir as reference) | 0.9385 | 0.9996 |
| exact off-boundary answers outside the window (must be 0) | 0 | 0 |
| exact answers beaten by any point found (checks the MIPs; must be 0) | 0 | 0 |

What this says:

1. **The window holds, and at m = 3 it is a loose bound.** No exact answer leaves its window (the proposition, checked
   on 88,400 exact solves). But only 0.32% of random preferences give an interior point from PMOCO's
   reference, against a window of 2.3%. Being in the window is necessary, not sufficient: the proposition says that
   outside the window the maximiser must be on the boundary, and inside the window it still usually is.
2. **The box is wider than the paper's borrowed one.** In units of the LP bound the nadir sits at
   0.73 / 0.72 / 0.73 and the ranges are 0.27 / 0.28 / 0.26 (two-objective KP50: 0.77 and 0.23). So the paper's
   "1.5% at m = 3" is the two-objective box carried to three objectives, not this benchmark; here the window is
   2.3% and the first-order formula at these ranges gives 3.4% (offsets unequal, indicative only).
3. **From the ideal side the window is nearly everything, but the usable share is not.** 94.2% of
   preferences are in the window, and 27.1% return an interior point. That is
   86 times PMOCO's reference, but the paper's "keeps almost all of the simplex usable"
   should read "can reach" or give the measured share.
4. **Hypervolume does not see it.** The two answer sets differ by a factor of 38 in distinct interior points,
   yet their HV0 differ by 0.0012. With the nadir as reference the gap is 0.061.
5. **On PMOCO's three-objective grid size**, solved exactly, the far reference returns 0.6 distinct interior
   points per instance and the ideal side 22.9 (cor:grid in action).

## 3. Items

1. **Training (GPU).** PMOCO's published KP50 checkpoint (`pmoco3/pmoco_kp50_pretrained.pt`, the one rounds 3-9
   used), widened to three objectives:
   - encoder input `Linear(3 -> 128)` becomes `Linear(4 -> 128)`; the new column (v3) starts as the mean of the v1 and
     v2 columns;
   - hypernetwork input `Linear(2 -> 256)` becomes `Linear(3 -> 256)`; the new column (pref_3) starts as the mean of the
     two old ones, so the preference (1/3, 1/3, 1/3) starts exactly where (1/2, 1/2) was.

   Then 30k steps of fine-tuning, learning rate 1e-4, 64 instances per step, 50 rollouts per instance, advantage
   divided by its standard deviation (all as in rounds 3-9), checkpoints at 10k and 20k. Three arms, seeds 0-2 (9 runs):
   - `tch`: PMOCO's loss unchanged, maximise min_i pref_i z_i (Tchebycheff from the origin), preference uniform on the
     simplex;
   - `tchP`: the same loss with PMOCO's own preference sampler (U[0,1]^3 normalised, which is not uniform on the
     simplex). This is the control closest to PMOCO's published recipe;
   - `tchI`: the ideal-side loss, maximise -max_i pref_i (1 - z_i/U_i) + 1e-3 sum_i z_i/U_i with U_i the LP bound,
     preference uniform on the simplex.

   So `tch` and `tchI` differ only in the reference point.
2. **Evaluation (GPU, minutes per checkpoint).** All 27 checkpoints (3 arms, 3 seeds, 10k/20k/30k) on the 40 instances
   and 1,105 preferences of the exact part, in three views: greedy (argmax decoding, PMOCO's protocol), sel (50 sampled
   rollouts, the best under the model's own loss) and arch (the 3-D Pareto envelope of everything the model produced on
   the instance). Answers are stored as item sets.
3. **Scoring (CPU).** `summarise10.py` decides for every answer whether it is on the boundary (exact test via the three
   bi-objective fronts) and whether it is Pareto optimal (exact MIP), and computes the metrics of section 5.

## 4. Run

```
DEVICES="<gpu list>" P=9 nohup ./run_all10.sh > run10A.log 2>&1 &
```

- Unzip anywhere next to the earlier runs (for example `<project>/run10A`). The venv is
  found as before (or `PY=`). It needs torch, numpy, scipy with `scipy.optimize.milp` (scipy >= 1.9) and numba.
  Nothing is cloned this time: the PMOCO model file and the published KP50 checkpoint ship in `pmoco3/`.
- Order: the 9 training runs, then the 27 evaluations, then the CPU scoring. Re-running the script skips finished
  training runs and finished evaluations.
- Switches: `SEEDS=`, `MODES=`, `STEPS10=`, `CK10=` change the training grid; `WORKERS=` (default 8) sets the CPU
  processes for the scoring; `EXACT=1` recomputes the exact part (about an hour on 4 cores; leave it off, the shipped
  file is the one the predictions were written from).
- Smoke test (CPU, about 5 to 10 minutes on 4 cores; numbers meaningless): `SMOKE=1 P=3 ./run_all10.sh`.

**Cost.** Round 9 ran at 0.20 s per step at n = 100 (batch 64) with 12 jobs on 3 GPUs. At n = 50 a
step should cost at most that, so a 30k-step run takes up to about 1.7 h, and the 9 runs in parallel (P = 9) take about
that long in all. Each evaluation is 1,105 preferences times 2 rollouts on 40 instances, a few minutes per checkpoint
(27 checkpoints, about 20 to 30 minutes at P = 9). The CPU scoring (exact MIP checks of the learned answers) should take
10 to 30 minutes with 8 workers. About 2.5 hours in all.

**Output.** `results/summary10.txt` (exact part, every checkpoint, the arms at 30k and the predictions below, HELD /
NOT HELD), `results/summary10.json`, and `results10A_<date>.tar.gz` (results + logs, small: answers are stored as item
sets). [removed: workflow note]

## 5. How the summary scores

Definitions are the paper's (prop:window, lem:windowparts, lem:idealside).
- **Boundary.** A point is on the boundary of the front if it stays weakly Pareto optimal when one objective is
  dropped. This is decided exactly from the three bi-objective fronts (one per pair of objectives, exact DP).
- **Box.** b_i = the exact single-objective optimum; a_i = the smallest z_i over the Pareto points found (the
  Tchebycheff answers plus, for every point of every bi-objective front, the best third objective above it). This can
  only overestimate the true nadir, which makes the window below too small, never too large.
- **Window.** Far side (reference 0, PMOCO's): w_j a_j <= min over i != j of w_i b_i for every j. Ideal side
  (reference U, weights pref_i / U_i): w_j (U_j - a_j) >= max over i != j of w_i (U_i - b_i) for every j. Outside its
  window every exact maximiser lies on the boundary (proved). Pr(W) is its share of the simplex (Monte Carlo, 200k
  uniform weights per instance).
- **Off-boundary share.** The share of the 1,000 random preferences whose answer is off the boundary. For an exact
  solver every answer is Pareto optimal. A learned answer can be off the boundary because it is dominated, so for
  learned models the main number is the next one.
- **Interior-answer share.** The share of the 1,000 random preferences whose answer is a Pareto-optimal point off the
  boundary (exact MIP). This is directly comparable with the exact solver's off-boundary share.
- **Interior hits.** Distinct Pareto-optimal off-boundary points per instance, over all 1,105 preferences.
  **Interior recall** divides by the union over everything found (exact and learned).
- **HV ratio.** Hypervolume of the answers over that of the best-known envelope (all exact answers and every learned
  archive), with the origin as reference (HV0) and with the estimated nadir (HVnad).
- **Exactness checks (F1-F3, printed on every run).** F1: no exact off-boundary answer lies outside its window (the
  proposition). F2: the ideal side's exact off-boundary share is at least 10 times the far side's. F3: no point found by
  anything, exact or learned, has a better Tchebycheff value than an exact answer (to 1e-8 relative). F3 matters
  because HiGHS stops at an absolute gap of 1e-6, and a Tchebycheff value can be as small as 1e-4 when a preference
  has a tiny component; a first pass without rescaling had about 50 of 88,400 answers off by that tolerance. The
  shipped solver rescales (see `tcheb` in `exact3/kp3_exact.py`), and F3 rechecks it against your learned archives.

## 6. Predictions (stated before the run; checked by summarise10.py)

All at 30k steps, mean over the 3 seeds, greedy view (PMOCO's protocol) unless stated. "Controls" are the two
far-reference arms, `tch` and `tchP`.

- **L0 (sanity, not a claim).** Every arm learns the three-objective problem: greedy HV0 at least 0.97. If this fails
  for an arm, that arm is undertrained and L1-L6 say little about it.
- **L1 (the main test).** The ideal side fixes coverage for a trained network too: tchI's interior-answer share is at
  least 5 times the better control's. (Exact solvers: 86 times.)
- **L2.** A trained far-reference network does not escape the window: each control's interior-answer share is at most
  the far window share Pr(W) (2.3% on these instances). The window bounds exact maximisers only, so this is a genuine
  prediction about the networks, not a consequence of the proposition.
- **L3.** tchI returns at least 5 times as many distinct interior Pareto points per instance as the better control
  (exact solvers: 144 against 3.8).
- **L4.** Hypervolume barely sees it: the greedy HV0 of tchI and of each control differ by at most 0.01, although L1
  separates them. (Exact solvers: HV0 0.9987 against 0.9999.)
- **L5.** Generate-then-select at three objectives: each control's archive holds at least 3 times as many interior
  hits as its greedy answers.
- **L6.** The preference sampler does not matter: tch and tchP have interior-answer shares within a factor of 2.

Also reported, without a prediction: every number at 10k and 20k steps (does coverage still change late in training?),
the sel view, and HV with the nadir as reference (HVnad), which is far more sensitive to coverage than HV0
(exact solvers: 0.9385 against 0.9996).

## 7. What the outcomes mean for the paper

- **L0-L3 held.** The m-scaling claim stops resting on a proposition and a borrowed geometry: at three objectives,
  on a real three-objective benchmark, PMOCO's reference returns an interior point for at most a few percent of
  preferences (exact solver: 0.32%), for a trained network as well as for an exact solver, and the ideal-side loss
  recovers much of what exact solving can reach. This becomes a short table (main text or appendix) and one sentence
  where the paper states the m-scaling ("measured at m = 3").
- **L1 held, L2 not held.** The trained far-reference network returns more interior points than its window allows an
  exact solver, because its answers are approximate. The window then explains exact and near-exact solvers, and the
  text must say so; the fix (L1) still stands.
- **L1 not held.** If L0 holds, the ideal-side loss does not transfer to three objectives in 30k steps from a
  two-objective start, and we report the exact part only (which already shows the window at m = 3). If L0 fails,
  training is the problem; the next round would train longer or from scratch.
- **L4 held.** The hypervolume blind spot (result 1) holds at three objectives: two solvers whose interior coverage
  differs by L1's factor have the same HV0. One sentence in the HV section.
- **L5 held.** Result 5 (samples better than what the selection rule returns) holds at three objectives.
- Whatever happens, the exact part changes two sentences of the paper (section 2, last paragraph).

## 8. Files

| file | what |
|---|---|
| `run_all10.sh`, `job10.sh` | the run (venv detection, device check, queues) |
| `exact3/kp3_exact.py` | exact part: instances, preferences, exact Tchebycheff MIPs, pair fronts, boundary test, box |
| `exact3/kp_exact.py` | exact bi-objective knapsack fronts (DP with dominance pruning; also the 3-D envelope sweep) |
| `exact3/kp3_exact.json` | the exact part's output (40 instances, 1,105 preferences, both references) |
| `pmoco3/pmoco3.py` | the widened PMOCO model, training (`train`) and evaluation (`eval`) |
| `pmoco3/MOKPModel.py`, `PMOCO_LICENSE` | PMOCO's knapsack model (MIT licence, commit 8e734c8), unchanged |
| `pmoco3/pmoco_kp50_pretrained.pt` | PMOCO's published KP50 checkpoint (as in rounds 3-9) |
| `summarise10.py` | scoring against the exact part, tables, predictions |
