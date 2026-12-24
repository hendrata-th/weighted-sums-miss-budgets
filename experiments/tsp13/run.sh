#!/usr/bin/env bash
# tsp13: PMOCO (Lin et al., 2022) on its bi-objective TSP at n = 13, against exact fronts.
#
# PMOCO's TSP benchmark: n cities with four coordinates U[0,1]; objective 1 is the Euclidean tour length in the first
# two coordinates, objective 2 in the last two. At n = 13 the exact front of an instance is found by enumerating every
# tour (exact/tsp_exact.py); the 40 test instances and their fronts are data/tsp/tsp13_fronts.json. PMOCO's published
# TSP20 model is scored zero-shot, fine-tuned, and PMOCO's network is trained from scratch, under five training losses:
# ws (weighted sum, what PMOCO's released TSP trainer optimises), tch (Tchebycheff from the origin, what its paper
# states), tchI (Tchebycheff from the ideal point), bud and pen (budget on objective 2). The ideal point and the budget
# range come from 2-opt tours; no exact solver is used in training.
# Paper: Table 11 and Section 7.5; the published TSP20 model's rows of Table 3.
#
# Parts (PARTS="r6" is the default run):
#   r6      round 6, item 2: modes ws tch tchI bud pen x seeds 0-4, batch 64 instances x 13 rollouts, lr 1e-4;
#           fine-tuned from the published TSP20 model for 30000 steps (checkpoint at 10000) = 25 runs t_ft_*;
#           from scratch for 100000 steps (checkpoint at 30000) = 25 runs t_sc_*.
#           Scored on the 40 instances with 101 conditions: 'greedy' (PMOCO's protocol), 'sel' (best of 52 samples
#           per condition) and 'arch' (Pareto envelope of all samples); one job per (init, mode, step), five seeds
#           each, and one job for the published model.
#                                    -> round06/ev_tsp6_orig.json, ev_tsp6_ft_<mode>_t<step>.json, ev_tsp6_sc_<mode>_t<step>.json
#   exact   only when PARTS names it: the 40 test instances and their exact fronts, made again and compared with
#           data/tsp/tsp13_fronts.json (239.5 million tours per instance; about 4 minutes on one core).
#                                    -> exact/tsp13_fronts.json
#
# Usage:
#   src/fetch_third_party.sh PMOCO                       # PMOCO's code and published checkpoints, once
#   DEVICES="cuda:0 cuda:1" P=8 experiments/tsp13/run.sh
#   SMOKE=1 experiments/tsp13/run.sh                     # CPU, under a minute; the numbers mean nothing
#   PARTS="exact" experiments/tsp13/run.sh
#   CKPT=/path/to/checkpoints experiments/tsp13/run.sh   # evaluation only, from the release checkpoints
# The release archive ckpt_round06.tar holds the final step of every run (t_ft_*_t30000, t_sc_*_t100000). With it alone
# the evaluations of the earlier steps (ev_tsp6_ft_*_t10000, ev_tsp6_sc_*_t30000) are skipped with a notice; they need
# ckpt_round06_steps.tar as well, or the training to be run here.
#
# Original run (round 6): 6.1 hours for the whole round on 3 GPUs, 24 jobs at a time; the round also held four
# PMOCO knapsack runs of 5 hours and the real-network jobs. One training run: from scratch 49-66 minutes (ws, tch) or
# 3.0-3.6 hours (tchI, bud, pen, which run 2-opt on every batch); fine-tune 15-18 minutes (ws, tch) or 42-65 minutes.
# One evaluation job (5 nets) 15-16 minutes, the published model 4 minutes. Samples depend on the device and on the
# order of the checkpoints in a job, so a rerun differs from the stored numbers by sampling noise; the oracle rows are
# exact and the greedy rows are deterministic.
source "$(dirname "$0")/../_lib.sh"
export LC_ALL=C     # checkpoint lists in plain byte order, as in the original run (the order fixes the sampling stream)
need "run src/fetch_third_party.sh PMOCO" "$PAPER_EXT/PMOCO/MOTSP/POMO/result/saved_TSP20_model/checkpoint_motsp-200.pt"

SEEDS="0 1 2 3 4"; MODES="ws tch tchI bud pen"
STEPS_FT=30000;  CK_FT="10000"                              # fine-tune from the published TSP20 model
STEPS_SC=100000; CK_SC="30000"                              # from scratch
TN=13; PB=64; TINST=40; TG=101; TS=52                       # cities, batch; evaluation: instances, conditions, samples
if [ "$SMOKE" = 1 ]; then                                   # the shrink values of the round's own smoke run
  SEEDS=0; STEPS_FT=4; CK_FT=2; STEPS_SC=4; CK_SC=2; PB=4; TINST=2; TG=3; TS=13
fi
TSP=$SRC/tsp/pmoco_tsp.py; FRONTS=$DATA/tsp/tsp13_fronts.json

# score OUTFILE FLAGS CKPT...   checkpoints on the 40 instances (FLAGS: "" or "--orig" = the published model);
#                               skipped with a notice when there is no checkpoint to score
score() {
  local out=$1 flags=$2 name; shift 2; name=$(basename "$out" .json)
  if [ "$flags" != --orig ]; then have "round06/$name.json" "$@" || return 0; fi
  job "r6_$name" "$PY" "$TSP" eval $flags --ckpts "$@" --inst "$TINST" --G "$TG" --S "$TS" --device DEV --out "$out"
}

# ---- round 6, item 2: from scratch and fine-tuned, five losses, five seeds (Table 11) ----
if part r6; then
  C=$(cdir round06); O=$(rdir round06)
  for init in sc ft; do
    if [ "$init" = ft ]; then st=$STEPS_FT; ck=$CK_FT; ini=pretrained; else st=$STEPS_SC; ck=$CK_SC; ini=scratch; fi
    for s in $SEEDS; do for m in $MODES; do
      train "$C/t_${init}_${m}_s${s}_t$st.pt" "r6_train_t_${init}_${m}_s$s" "$PY" "$TSP" train --mode "$m" --init "$ini" --name "$init" \
        --seed "$s" --n "$TN" --steps "$st" --B "$PB" --ckpt_at "$ck" --device DEV --threads 1 --out "$C/t_${init}_${m}_s$s.pt"
    done; done
  done
  wait
  score "$O/ev_tsp6_orig.json" --orig
  for init in sc ft; do
    if [ "$init" = ft ]; then ts="$CK_FT $STEPS_FT"; else ts="$CK_SC $STEPS_SC"; fi
    for m in $MODES; do for t in $ts; do
      score "$O/ev_tsp6_${init}_${m}_t$t.json" "" $(ckpts "$C/t_${init}_${m}_s*_t$t.pt")
    done; done
  done
  wait
fi

# ---- exact (not part of the default run): the 40 test instances (CPU generator, seed 4243), every tour enumerated ----
case " ${PARTS:-} " in *" exact "*)
  X=$(rdir exact)/tsp13_fronts.json
  job exact_tsp13_fronts "$PY" "$TSP" fronts --inst "$TINST" --n "$TN" --out "$X"
  wait
  if [ -f "$X" ]; then
    "$PY" -c "import json, sys; a, b = (json.load(open(f)) for f in sys.argv[1:3]); print('exact/tsp13_fronts.json:', len(a), 'instances,', 'identical to' if a == b[:len(a)] else 'DIFFERENT from', 'data/tsp/tsp13_fronts.json')" "$X" "$FRONTS"
  fi ;;
esac

finish
