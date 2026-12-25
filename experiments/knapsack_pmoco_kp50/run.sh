#!/usr/bin/env bash
# knapsack_pmoco_kp50: PMOCO (Lin et al., 2022) on its own bi-objective knapsack benchmark, n = 50, exact fronts.
#
# PMOCO's published KP50 model, fine-tunes of it and retrains of PMOCO's network from scratch under five training
# losses (tch = PMOCO's own, the control; tchI = Tchebycheff from the LP-estimated ideal point; bud, pen = budgets),
# with budgets drawn from [0, U2] (rounds 3-4) or from the front's range (round 5); and our own small knapsack model
# (src/kp/kp_learn.py) trained on PMOCO's instance law. All are scored on the same 40 instances (items U[0,1]^3,
# capacity 12.5) against exact fronts, data/kp/kp50_fronts.json, with 101 conditions: 'greedy' (PMOCO's protocol),
# 'sel' (best of 50 samples per condition) and 'arch' (Pareto envelope of all samples).
# Paper: Table 9 and Section 7.3, "A published solver: PMOCO"; Appendix G.2, "Budget range on PMOCO"; the published
# model's rows of Tables 2 and 3.
#
# Parts, in round order (PARTS="r3 r4" runs only those). PMOCO runs: batch 64 instances x 50 rollouts, lr 1e-4.
#   r3      round 3: the published model fine-tuned for 15000 steps (checkpoint at 5000), modes tch tchI bud pen,
#           seeds 0-4 = 20 runs p_*.                              -> round03/ev_pmoco_<mode>_t<step>.json
#   r4      round 4, item 1: PMOCO from scratch, 160000 steps (checkpoints at 40000, 80000), modes tch tchI bud pen,
#           seeds 0-2 = 12 runs psc_*; long fine-tune, 60000 steps (checkpoints at 15000, 30000), bud pen, seeds 0-2
#           = 6 runs pftL_*.                                      -> round04/ev_pm4_sc_*.json, ev_pm4_ftL_*.json
#           item 2: our model on PMOCO's instance law, 15000 steps (checkpoint at 3000), ws tchI bud pen, seeds 0-4
#           = 20 runs kpm_*; and the round-3 tchI fine-tunes again. -> round04/ev_kpm_t<step>.json, ev_pm4_ft3_tchI_t15000.json
#   r5      round 5, part A: the bud, pen and tchI checkpoints of rounds 3-4 scored as trained and with their budgets
#           spread over the front's range (--remap).              -> round05/ev_pm5_orig.json, ev_pm5_A_*.json, ev_kpm5_A_*.json
#           part B: budgets drawn from the front's range in training (--brange front), bud pen, seeds 0-4: PMOCO from
#           scratch (pRsc_*, 160000 steps), PMOCO fine-tuned (pRft_*, 30000 steps, checkpoint at 15000), our model on
#           PMOCO's law (kpmR_*, 15000 steps).                    -> round05/ev_pm5_B_*.json, ev_kpm5_B_*.json
#   r6      round 6, item 1: the two missing from-scratch seeds 3 and 4 of tch and tchI (psc_*), then ONE joint
#           evaluation of the published model and the 20 from-scratch runs tch, tchI (rounds 4 and 6), bud and pen over
#           the front range (round 5) at 160000 steps. Table 9.   -> round06/ev_pm6_parity.json
#   r8      round 8, item 1: our model on PMOCO's law (kpm_*, kpmR_* at 15000 steps) scored again with its float32
#           answers matched to the exact front (--snap 1e-4).     -> round08/ev8_kpm_r4.json, ev8_kpm_r5.json
#   exact   only when PARTS names it: the 40 test instances and their exact fronts, made again and compared with
#           data/kp/kp50_fronts.json (under a minute).            -> exact/kp50_fronts.json
# The diagnostics round04/diag4.json and round05/diag5.json of experiments/knapsack_own_model also cover this script's
# checkpoints; those rounds' summaries write them (tables/summarise/), not this script.
#
# Code versions. Training uses src/pmoco/pmoco_budget.py (the latest version trains exactly as rounds 3-6 did). PMOCO
# checkpoints are scored with src/pmoco/legacy/pmoco_budget_round06.py, the evaluator of rounds 5 and 6, which is the
# one rounds 3-6 ran (rounds 3 and 4 lacked only the row oracle_ext and the options of round 5): it walks the test
# instances one by one. The latest evaluator batches all instances of a condition, which changes the sampling stream
# (sel and arch differ by sampling noise, greedy is identical), and it has no --remap.
#
# Usage:
#   src/fetch_third_party.sh PMOCO                                     # PMOCO's code and published checkpoints, once
#   DEVICES="cuda:0 cuda:1" P=8 experiments/knapsack_pmoco_kp50/run.sh
#   SMOKE=1 experiments/knapsack_pmoco_kp50/run.sh                     # CPU, about a minute; the numbers mean nothing
#   PARTS="r6" DEVICES=auto P=8 experiments/knapsack_pmoco_kp50/run.sh
#   CKPT=/path/to/checkpoints experiments/knapsack_pmoco_kp50/run.sh   # evaluation only, from the release checkpoints
# The release archives ckpt_roundNN.tar hold the final step of every run (ckpt_roundNN_steps.tar the earlier steps).
# With the final steps alone the evaluations of earlier steps are skipped with a notice (r3: t5000; r4: sc t40000, t80000, ftL t15000, t30000, ev_kpm_t3000; r5: ev_pm5_A_ftL_*_t30000,
# ev_kpm5_A_t3000 and the earlier steps of part B); r6 and r8 use final steps only. The two jobs that also score the
# published model (round03/ev_pmoco_tch_t5000.json, round04/ev_pm4_sc_tch_t40000.json) always run, then with the
# published model alone. Training here also gives every step.
#
# Original runs. Wall-clock is for the whole round, which also held that round's other jobs:
#   round 3   93 minutes, 5 GPUs, 20 jobs at a time; one fine-tune 17-31 minutes; one evaluation (5 nets) 11-18 minutes
#   round 4   6.8 hours, 3 GPUs, 18 jobs at a time; one from-scratch run 5.1-6.3 hours, one long fine-tune 2.0-2.4
#             hours, one run of our model 0.5-1.8 hours; one evaluation (3 nets) 15-23 minutes
#   round 5   4.0 hours, 8 GPUs; one from-scratch run 2.9-3.7 hours, one fine-tune 41-51 minutes, one run of our model
#             22-41 minutes
#   round 6   6.1 hours, 3 GPUs, 24 jobs at a time; one from-scratch run 4.9-5.1 hours; the joint evaluation 52 minutes
#   round 8   71 minutes, 3 GPUs; the two evaluations here 1-2 minutes each
# Samples depend on the device and on the order of the checkpoints in a job, so a rerun differs from the stored numbers
# by sampling noise; the oracle rows are exact and the greedy rows are deterministic.
source "$(dirname "$0")/../_lib.sh"
export LC_ALL=C     # checkpoint lists in plain byte order, as in the original runs (the order fixes the sampling stream)
need "run src/fetch_third_party.sh PMOCO" "$PAPER_EXT/PMOCO/MOKP/POMO/result/saved_kp50_model/checkpoint_mokp-200.pt"

SEEDS="0 1 2 3 4"; SEEDS_SC4="0 1 2"; SEEDS_SC6="3 4"       # from scratch: seeds 0-2 in round 4, 3-4 added in round 6
MODES="tch tchI bud pen"; MODES_B="bud pen"                 # PMOCO's modes; the budget modes
MODES_KM="ws tchI bud pen"                                  # our model on PMOCO's law (round 4)
STEPS_FT=15000;  CK_FT="5000"                               # round 3: fine-tune
STEPS_SC=160000; CK_SC="40000,80000"                        # rounds 4-6: from scratch (the published model: 164k steps)
STEPS_FTL=60000; CK_FTL="15000,30000"; TA_FTL="30000 60000" # round 4: long fine-tune; its steps re-scored in round 5
STEPS_RFT=30000; CK_RFT="15000"                             # round 5: fine-tune over the front range
STEPS_KM=15000;  CK_KM="3000"                               # rounds 4-5: our model
PB=64; PINST=40; PG=101; PS=50                              # batch; evaluation: instances, conditions, samples
if [ "$SMOKE" = 1 ]; then                                   # the shrink values of the rounds' own smoke runs
  SEEDS=0; SEEDS_SC4=0; SEEDS_SC6=3; PB=4; PINST=2; PG=3
  STEPS_FT=4; CK_FT=2; STEPS_SC=4; CK_SC=2; STEPS_FTL=4; CK_FTL=2; TA_FTL="2 4"; STEPS_RFT=4; CK_RFT=2; STEPS_KM=4; CK_KM=2
fi
PM=$SRC/pmoco/pmoco_budget.py; PMEV=$SRC/pmoco/legacy/pmoco_budget_round06.py; KP=$SRC/kp/kp_learn.py
FRONTS=$DATA/kp/kp50_fronts.json

# train_pm PART FOLDER NAME STEPS CKPT_AT FLAGS...    one PMOCO run: FOLDER/NAME_t<step>.pt at CKPT_AT and at the end
train_pm() {
  local part=$1 dir=$2 name=$3 steps=$4 at=$5; shift 5
  train "$dir/${name}_t$steps.pt" "${part}_train_$name" "$PY" "$PM" train "$@" --steps "$steps" --B "$PB" --ckpt_at "$at" \
    --device DEV --threads 1 --out "$dir/$name.pt"
}
# train_km PART FOLDER NAME FLAGS...                  one run of our model on PMOCO's instance law
train_km() {
  local part=$1 dir=$2 name=$3; shift 3
  train "$dir/${name}_t$STEPS_KM.pt" "${part}_train_$name" "$PY" "$KP" train "$@" --dist pmoco --steps "$STEPS_KM" --ckpt_at "$CK_KM" \
    --device DEV --threads 1 --out "$dir/$name.pt"
}
# score_pm PART OUTFILE FLAGS CKPT...                 PMOCO checkpoints on the 40 instances (FLAGS: "", "--remap", and
#                                                     "--orig" = also the published model). Skipped with a notice when
#                                                     there is no checkpoint to score; a job with --orig always runs.
score_pm() {
  local part=$1 out=$2 flags=$3 name; shift 3; name=$(basename "$out" .json)
  case "$flags" in *--orig*) ;; *) have "$(basename "$(dirname "$out")")/$name.json" "$@" || return 0 ;; esac
  job "${part}_$name" "$PY" "$PMEV" eval $flags --ckpts "$@" --inst "$PINST" --G "$PG" --S "$PS" --device DEV --out "$out"
}
# score_km PART OUTFILE FLAGS CKPT...                 checkpoints of our model on the same 40 instances, same protocol
score_km() {
  local part=$1 out=$2 flags=$3 name; shift 3; name=$(basename "$out" .json)
  have "$(basename "$(dirname "$out")")/$name.json" "$@" || return 0
  job "${part}_$name" "$PY" "$KP" evalpm $flags --ckpts "$@" --fronts "$FRONTS" --inst "$PINST" --G "$PG" --S "$PS" --device DEV --out "$out"
}
steps() { echo "${1//,/ } $2"; }                      # steps "40000,80000" 160000 -> 40000 80000 160000

# ---- round 3: the published model fine-tuned under four losses ----
if part r3; then
  C=$(cdir round03); O=$(rdir round03)
  for s in $SEEDS; do for m in $MODES; do train_pm r3 "$C" "p_${m}_s$s" "$STEPS_FT" "$CK_FT" --mode "$m" --seed "$s"; done; done
  wait
  orig=--orig                                         # the published model is scored once, in the first job (it always runs)
  for m in $MODES; do for t in $(steps "$CK_FT" "$STEPS_FT"); do
    score_pm r3 "$O/ev_pmoco_${m}_t$t.json" "$orig" $(ckpts "$C/p_${m}_s*_t$t.pt"); orig=""
  done; done
  wait
fi

# ---- round 4: PMOCO from scratch and long fine-tune (item 1); our model on PMOCO's instance law (item 2) ----
if part r4; then
  C3=$CKPT/round03; C=$(cdir round04); O=$(rdir round04)
  for s in $SEEDS_SC4; do for m in $MODES;   do train_pm r4 "$C" "psc_${m}_s$s"  "$STEPS_SC"  "$CK_SC"  --mode "$m" --init scratch --name sc --seed "$s"; done; done
  for s in $SEEDS_SC4; do for m in $MODES_B; do train_pm r4 "$C" "pftL_${m}_s$s" "$STEPS_FTL" "$CK_FTL" --mode "$m" --init pretrained --name ftL --seed "$s"; done; done
  for s in $SEEDS; do for m in $MODES_KM; do train_km r4 "$C" "kpm_${m}_s$s" --mode "$m" --seed "$s"; done; done
  wait
  orig=--orig
  for m in $MODES;   do for t in $(steps "$CK_SC" "$STEPS_SC");   do score_pm r4 "$O/ev_pm4_sc_${m}_t$t.json"  "$orig" $(ckpts "$C/psc_${m}_s*_t$t.pt"); orig=""; done; done
  for m in $MODES_B; do for t in $(steps "$CK_FTL" "$STEPS_FTL"); do score_pm r4 "$O/ev_pm4_ftL_${m}_t$t.json" "" $(ckpts "$C/pftL_${m}_s*_t$t.pt"); done; done
  for t in $(steps "$CK_KM" "$STEPS_KM"); do score_km r4 "$O/ev_kpm_t$t.json" "" $(ckpts "$C/kpm_*_t$t.pt"); done
  score_pm r4 "$O/ev_pm4_ft3_tchI_t$STEPS_FT.json" "" $(ckpts "$C3/p_tchI_s*_t$STEPS_FT.pt")
  wait
fi

# ---- round 5: budgets over the front's range. A: old checkpoints re-scored (--remap); B: trained that way ----
if part r5; then
  C3=$CKPT/round03; C4=$CKPT/round04; C=$(cdir round05); O=$(rdir round05)
  # part B training; the from-scratch runs are the long ones and start first
  for s in $SEEDS; do for m in $MODES_B; do train_pm r5 "$C" "pRsc_${m}_s$s" "$STEPS_SC" "$CK_SC" --mode "$m" --brange front --init scratch --name sc --seed "$s"; done; done
  # part A (each evaluation runs on the checkpoints of rounds 3-4 that exist)
  score_pm r5 "$O/ev_pm5_orig.json" "--remap --orig"
  for m in bud pen tchI; do
    score_pm r5 "$O/ev_pm5_A_sc_$m.json"  --remap $(ckpts "$C4/psc_${m}_s*_t$STEPS_SC.pt")
    score_pm r5 "$O/ev_pm5_A_ft3_$m.json" --remap $(ckpts "$C3/p_${m}_s*_t$STEPS_FT.pt")
  done
  for m in $MODES_B; do for t in $TA_FTL; do score_pm r5 "$O/ev_pm5_A_ftL_${m}_t$t.json" --remap $(ckpts "$C4/pftL_${m}_s*_t$t.pt"); done; done
  for t in $(steps "$CK_KM" "$STEPS_KM"); do
    score_km r5 "$O/ev_kpm5_A_t$t.json" --remap $(ckpts "$C4/kpm_bud_s*_t$t.pt" "$C4/kpm_pen_s*_t$t.pt" "$C4/kpm_tchI_s*_t$t.pt")
  done
  # part B, the shorter runs
  for s in $SEEDS; do for m in $MODES_B; do train_pm r5 "$C" "pRft_${m}_s$s" "$STEPS_RFT" "$CK_RFT" --mode "$m" --brange front --init pretrained --name ft --seed "$s"; done; done
  for s in $SEEDS; do for m in $MODES_B; do train_km r5 "$C" "kpmR_${m}_s$s" --mode "$m" --brange front --seed "$s"; done; done
  wait
  for m in $MODES_B; do for t in $(steps "$CK_SC" "$STEPS_SC");   do score_pm r5 "$O/ev_pm5_B_pRsc_${m}_t$t.json" --remap $(ckpts "$C/pRsc_${m}_s*_t$t.pt"); done; done
  for m in $MODES_B; do for t in $(steps "$CK_RFT" "$STEPS_RFT"); do score_pm r5 "$O/ev_pm5_B_pRft_${m}_t$t.json" --remap $(ckpts "$C/pRft_${m}_s*_t$t.pt"); done; done
  for t in $(steps "$CK_KM" "$STEPS_KM"); do score_km r5 "$O/ev_kpm5_B_t$t.json" --remap $(ckpts "$C/kpmR_*_t$t.pt"); done
  wait
fi

# ---- round 6, item 1: seeds 3 and 4 of the tch and tchI from-scratch runs; the joint evaluation of Table 9 ----
if part r6; then
  C4=$CKPT/round04; C5=$CKPT/round05; C=$(cdir round06); O=$(rdir round06); HINT="or unpack the release checkpoints into \$CKPT"
  # the joint evaluation is the point of this part: it needs the from-scratch runs of rounds 4 and 5
  for s in $SEEDS_SC4; do need "run PARTS=r4 of this script first, $HINT" "$C4/psc_tch_s${s}_t$STEPS_SC.pt" "$C4/psc_tchI_s${s}_t$STEPS_SC.pt"; done
  for s in $SEEDS; do need "run PARTS=r5 of this script first, $HINT" "$C5/pRsc_bud_s${s}_t$STEPS_SC.pt" "$C5/pRsc_pen_s${s}_t$STEPS_SC.pt"; done
  for s in $SEEDS_SC6; do for m in tch tchI; do train_pm r6 "$C" "psc_${m}_s$s" "$STEPS_SC" "$CK_SC" --mode "$m" --init scratch --name sc --seed "$s"; done; done
  wait
  score_pm r6 "$O/ev_pm6_parity.json" --orig $(ckpts "$C4/psc_tch_s*_t$STEPS_SC.pt" "$C4/psc_tchI_s*_t$STEPS_SC.pt" "$C/psc_*_t$STEPS_SC.pt" \
    "$C5/pRsc_bud_s*_t$STEPS_SC.pt" "$C5/pRsc_pen_s*_t$STEPS_SC.pt")
  wait
fi

# ---- round 8, item 1: our model on PMOCO's law, float32 answers matched to the exact front (Table 9, last rows) ----
if part r8; then
  C4=$CKPT/round04; C5=$CKPT/round05; O=$(rdir round08)
  score_km r8 "$O/ev8_kpm_r4.json" "--snap 1e-4" $(ckpts "$C4/kpm_*_s*_t$STEPS_KM.pt")
  score_km r8 "$O/ev8_kpm_r5.json" "--snap 1e-4" $(ckpts "$C5/kpmR_*_s*_t$STEPS_KM.pt")
  wait
fi

# ---- exact (not part of the default run): the 40 test instances (CPU generator, seed 4242) and their exact fronts ----
case " ${PARTS:-} " in *" exact "*)
  X=$(rdir exact)/kp50_fronts.json
  job exact_kp50_fronts "$PY" "$PM" fronts --inst "$PINST" --out "$X"
  wait
  if [ -f "$X" ]; then
    "$PY" -c "import json, sys; a, b = (json.load(open(f)) for f in sys.argv[1:3]); print('exact/kp50_fronts.json:', len(a), 'instances,', 'identical to' if a == b[:len(a)] else 'DIFFERENT from', 'data/kp/kp50_fronts.json')" "$X" "$FRONTS"
  fi ;;
esac

finish
