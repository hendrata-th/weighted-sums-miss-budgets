#!/usr/bin/env bash
# knapsack_own_model: our small knapsack policy on the instance law of Charkhgard et al. (2025), exact fronts.
#
# Bi-objective 0/1 knapsack, n = 25..50 items (values U{1..100}, weight = value 1 + 10, capacity 25-50% of the total
# weight). One small pointer-network policy (src/kp/kp_learn.py), conditioned on one scalar, is trained with a weighted
# sum (ws), far-reference Tchebycheff (tch), ideal-reference Tchebycheff (tchI), a hard budget (bud) or an adaptive
# penalty (pen, penX), and scored on 60 test instances (10 per size n = 25, 30, ..., 50) against their exact fronts.
# The test instances are drawn inside the evaluation (CPU generator, seed 12345, restarted for every size) and their
# fronts are computed on the spot by exact/kp_exact.py, so this experiment has no data file.
# Paper: Table 8 and Section 7.3, "Our model"; Appendix G.2, "Anchoring", "Training length and archive thinning"
# (the knapsack half) and the last sentence of "Budget range on PMOCO".
#
# Parts, in round order (PARTS="r1 r2" runs only those). Seeds 0-4 everywhere; training batch 16 instances x 32 samples.
#   r1      round 1: modes ws bud pen tch, 3000 steps = 20 policies k_<mode>_s<seed>.      -> round01/ev_kp_<n>.json
#   r2      round 2: modes tchI and penX added, 3000 steps = 10 policies; the 20 round-1 policies are scored again in
#           the same job (round 2 added the metrics *_fail, *_feas_max, *_anc_*). Table 8. -> round02/ev_kp_<n>.json
#   r2long  round 2, long: all six modes trained again for 15000 steps = 30 policies.      -> round02_long/ev_kp_<n>.json
#   r3      round 3: 15000 steps with checkpoints at 1500, 3000, 6000, 15000; ws tchI bud pen without entropy bonus
#           and bud pen with bonus 0.01 (budE, penE) = 30 runs, 120 checkpoints k3_*.      -> round03/ev_kp3_<n>.json
#   r4      round 4, item 8: bud pen with entropy bonus 0.1 and 0.3, same schedule = 20 runs, 80 checkpoints k4_*,
#           scored together with the round-3 bud/pen/budE/penE checkpoints.                -> round04/ev_kp4_<n>.json
#   r5      round 5: (A) the round-3 bud and pen checkpoints at 1500 and 3000 steps scored as trained and with their
#           budgets spread over the front's range (--remap);                               -> round05/ev_kp5_A_<n>.json
#           (B) bud pen trained with budgets drawn from that range (--brange front), 3000 steps, checkpoint at 1500
#           = 10 runs, 20 checkpoints k5R_*.                                               -> round05/ev_kp5_B_<n>.json
# Every evaluation: one job per size n, 10 instances, 41 conditions x 64 samples per instance and policy.
# round04/diag4.json and round05/diag5.json (entropy and distinct-sample fractions read from the training logs inside
# the checkpoints) are written by those rounds' summaries (tables/summarise/), not here.
#
# Usage:
#   DEVICES="cuda:0 cuda:1" P=8 experiments/knapsack_own_model/run.sh
#   SMOKE=1 experiments/knapsack_own_model/run.sh                     # CPU, about a minute; the numbers mean nothing
#   PARTS="r1 r2" DEVICES=auto P=8 experiments/knapsack_own_model/run.sh
#   CKPT=/path/to/checkpoints experiments/knapsack_own_model/run.sh   # evaluation only, from the release checkpoints
# The release archives ckpt_roundNN.tar hold the final step of every run. With them alone, r3, r4 and part B of r5
# score the final steps only (the stored files hold every step), and part A of r5, which needs round-3 checkpoints at
# 1500 and 3000 steps, is skipped with a notice. The earlier steps are in ckpt_roundNN_steps.tar; training here
# (PARTS="r3 r5" without the release checkpoints) also gives all of them.
#
# Original runs. Wall-clock is for the whole round, which also held that round's graph and PMOCO jobs:
#   round 1        17 minutes, 3 GPUs, 12 jobs at a time; one training run 4-9 minutes
#   round 2        12 minutes, 3 GPUs, 12 jobs at a time; one training run 2-6 minutes
#   round 2, long  63 minutes, 4 GPUs, 12 jobs at a time; one training run 9-16 minutes
#   round 3        93 minutes, 5 GPUs, 20 jobs at a time; one training run 11-32 minutes
#   round 4        6.8 hours, 3 GPUs, 18 jobs at a time (set by its PMOCO runs); one training run here 18-50 minutes
#   round 5        4.0 hours, 8 GPUs (set by its PMOCO runs); one training run here 3-5 minutes
# One evaluation job took 0.2-2 minutes on a GPU (20 to 160 checkpoints). Samples depend on the device and on the order
# of the checkpoints in a job, so a rerun differs from the stored numbers by sampling noise; the oracle rows are exact.
source "$(dirname "$0")/../_lib.sh"
export LC_ALL=C     # checkpoint lists in plain byte order, as in the original runs (the order fixes the sampling stream)

SEEDS="0 1 2 3 4"
MODES1="ws bud pen tch"; MODES2="tchI penX"                 # round 1; added in round 2
STEPS=3000; STEPS_LONG=15000                                # rounds 1, 2 and 5; round 2 long
MODES3="ws tchI bud pen"; MODES3E="bud pen"                 # round 3: no entropy bonus; bonus 0.01 (names get E)
MODES4="bud pen"; ENTS4="0.1 0.3"                           # round 4: larger bonuses
STEPS3=15000; CK3="1500,3000,6000"                          # rounds 3 and 4: length and checkpoints
MODES5="bud pen"; CK5="1500"; TA5="1500 3000"               # round 5: checkpoint of part B; round-3 steps scored in part A
SIZES="25 30 35 40 45 50"; KG=41; KS=64; KPER=10            # evaluation: sizes, conditions, samples, instances per size
if [ "$SMOKE" = 1 ]; then                                   # the shrink values of the rounds' own smoke runs
  SEEDS=0; STEPS=10; STEPS_LONG=10; STEPS3=4; CK3="2,3"; CK5="5"; TA5="2 3"; SIZES="25"; KG=5; KS=8; KPER=1
fi
KP=$SRC/kp/kp_learn.py

# train_kp PART FOLDER NAME STEPS CKPT_AT FLAGS...   one policy: FOLDER/NAME.pt, or, with checkpoints along the way
#                                                    (CKPT_AT not empty), FOLDER/NAME_t<step>.pt for each of them
train_kp() {
  local part=$1 dir=$2 name=$3 steps=$4 at=$5; shift 5
  if [ -z "$at" ]; then
    train "$dir/$name.pt" "${part}_train_$name" "$PY" "$KP" train "$@" --steps "$steps" --device DEV --threads 1 --out "$dir/$name.pt"
  else
    train "$dir/${name}_t$steps.pt" "${part}_train_$name" "$PY" "$KP" train "$@" --steps "$steps" --ckpt_at "$at" --device DEV --threads 1 --out "$dir/$name.pt"
  fi
}
# score PART OUTFOLDER STEM FLAGS CKPT...            the checkpoints on the 60 test instances, one job per size
#                                                    -> OUTFOLDER/STEM_<n>.json   (FLAGS: "" or "--remap");
#                                                    skipped with a notice when there is no checkpoint to score
score() {
  local part=$1 out=$2 stem=$3 flags=$4 n; shift 4
  have "$(basename "$out")/${stem}_<n>.json" "$@" || return 0
  for n in $SIZES; do
    job "${part}_${stem}_$n" "$PY" "$KP" eval $flags --ckpts "$@" --sizes "$n" --G "$KG" --S "$KS" --per "$KPER" --device DEV --out "$out/${stem}_$n.json"
  done
}

# ---- round 1: ws, bud, pen, tch at 3000 steps ----
if part r1; then
  C=$(cdir round01); O=$(rdir round01)
  for s in $SEEDS; do for m in $MODES1; do train_kp r1 "$C" "k_${m}_s$s" "$STEPS" "" --mode "$m" --seed "$s"; done; done
  wait
  score r1 "$O" ev_kp "" $(ckpts "$C/k_*.pt")
  wait
fi

# ---- round 2: tchI and penX added; all six modes scored with the anchored metrics (Table 8) ----
if part r2; then
  C1=$CKPT/round01; C=$(cdir round02); O=$(rdir round02)
  for s in $SEEDS; do for m in $MODES1; do need "run PARTS=r1 of this script first, or unpack the release checkpoints into \$CKPT" "$C1/k_${m}_s$s.pt"; done; done
  for s in $SEEDS; do for m in $MODES2; do train_kp r2 "$C" "k_${m}_s$s" "$STEPS" "" --mode "$m" --seed "$s"; done; done
  wait
  # the original run had the 30 checkpoints in one folder; this is its order (byte order of the names)
  score r2 "$O" ev_kp "" $(ckpts "$C1/k_bud_s*.pt" "$C/k_penX_s*.pt" "$C1/k_pen_s*.pt" "$C/k_tchI_s*.pt" "$C1/k_tch_s*.pt" "$C1/k_ws_s*.pt")
  wait
fi

# ---- round 2, long: the six modes trained again for five times as many steps (Appendix G.2, training length) ----
if part r2long; then
  C=$(cdir round02_long); O=$(rdir round02_long)
  for s in $SEEDS; do for m in $MODES1 $MODES2; do train_kp r2long "$C" "k_${m}_s$s" "$STEPS_LONG" "" --mode "$m" --seed "$s"; done; done
  wait
  score r2long "$O" ev_kp "" $(ckpts "$C/k_*.pt")
  wait
fi

# ---- round 3: length curve (checkpoints along 15000 steps) and entropy bonus 0.01 ----
if part r3; then
  C=$(cdir round03); O=$(rdir round03)
  for s in $SEEDS; do
    for m in $MODES3;  do train_kp r3 "$C" "k3_${m}_s$s"  "$STEPS3" "$CK3" --mode "$m" --ent 0    --seed "$s"; done
    for m in $MODES3E; do train_kp r3 "$C" "k3_${m}E_s$s" "$STEPS3" "$CK3" --mode "$m" --ent 0.01 --seed "$s"; done
  done
  wait
  score r3 "$O" ev_kp3 "" $(ckpts "$C/k3_*_t*.pt")
  wait
fi

# ---- round 4, item 8: entropy bonus 0.1 and 0.3, scored next to the round-3 bud/pen checkpoints ----
if part r4; then
  C3=$CKPT/round03; C=$(cdir round04); O=$(rdir round04)
  for s in $SEEDS; do for m in $MODES4; do for x in $ENTS4; do
    train_kp r4 "$C" "k4_${m}E${x}_s$s" "$STEPS3" "$CK3" --mode "$m" --ent "$x" --seed "$s"
  done; done; done
  wait
  score r4 "$O" ev_kp4 "" $(ckpts "$C/k4_*_t*.pt" "$C3/k3_bud*_t*.pt" "$C3/k3_pen*_t*.pt")
  wait
fi

# ---- round 5: budgets spread over the front's range. A: round-3 checkpoints re-scored; B: trained that way ----
if part r5; then
  C3=$CKPT/round03; C=$(cdir round05); O=$(rdir round05)
  for s in $SEEDS; do for m in $MODES5; do train_kp r5 "$C" "k5R_${m}_s$s" "$STEPS" "$CK5" --mode "$m" --brange front --seed "$s"; done; done
  score r5 "$O" ev_kp5_A --remap $(for t in $TA5; do ckpts "$C3/k3_bud_s*_t$t.pt" "$C3/k3_pen_s*_t$t.pt"; done)
  wait
  score r5 "$O" ev_kp5_B --remap $(ckpts "$C/k5R_*_t*.pt")
  wait
fi

finish
