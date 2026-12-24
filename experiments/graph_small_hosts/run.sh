#!/usr/bin/env bash
# graph_small_hosts: learned attackers on the 48 small graph hosts that have exact fronts.
#
# The stealthy-attack graph problem (minimise Susp and PC). A policy is trained with one of four conditionings
# (ws, tch, bud, pen) on fresh random hosts and scored on 48 test hosts G(N, rho), N = 10..13, whose exact fronts
# come from enumerating every vertex partition (data/graph/testset.json).
# Paper: Table 5 and Section 7.2, "Small hosts with exact fronts"; Appendix G.2, "Squared service" and "Training
# length and archive thinning" (the graph half); the set-up is Appendix F.1.
#
# This script also trains every graph policy of rounds 1-3 (g_* and g3_*). The experiments that score those
# policies elsewhere (graph_kn_transfer and others) need this script first, or the release checkpoints.
#
# Parts, in round order (PARTS="r1 r3" runs only those):
#   r1      round 1, the small set-up: 16 labels, hosts N = 8..14, 4000 steps. Modes ws bud pen tch x detectors
#           f = k (lin) and f = k^2 (sq) x seeds 0-4 = 40 policies.      -> round01/ev_lin.json, ev_sq.json
#   r2      round 2: the 40 round-1 policies scored again (same command; round 2 added the metrics *_fail,
#           *_feas_max and *_anc_*), and 256-label policies on f = k, 4 modes x seeds 0-4 = 20 policies.
#                                                                        -> round02/ev_lin.json, ev_sq.json, ev_linK.json
#   r2long  round 2, long: all 60 policies of r1 and r2 trained again for 20000 steps.
#                                                                        -> round02_long/ev_lin.json, ev_sq.json, ev_linK.json
#   r3      round 3, the large set-up: 256 labels, hosts N = 8..48 (log-uniform), 12000 steps, checkpoints at 2000,
#           4000, 8000 and 12000. Arms big (ws tch bud pen), bigNF (no size input; bud pen) and bigD (rho up to 1;
#           bud pen) x seeds 0-4 = 40 runs, 160 checkpoints.             -> round03/ev_g3_t<step>.json
#   exact   only when PARTS names it: the 48 test hosts and their exact fronts, computed again and compared with
#           data/graph/testset.json (about 4 minutes with 4 processes).  -> exact/testset.json
# Every evaluation: 79 conditions x 128 samples per host, all 48 hosts. An evaluation with no checkpoint in $CKPT
# is skipped with a notice: the release archives ckpt_roundNN.tar hold only the final step of every run, so from them
# alone r3 writes ev_g3_t12000.json only; the files of steps 2000, 4000 and 8000 need ckpt_round03_steps.tar as well,
# or the round-3 training to be run here.
#
# Usage:
#   DEVICES="cuda:0 cuda:1" P=8 experiments/graph_small_hosts/run.sh
#   SMOKE=1 experiments/graph_small_hosts/run.sh                     # CPU, about a minute; the numbers mean nothing
#   PARTS="r3" DEVICES=auto P=8 experiments/graph_small_hosts/run.sh
#   CKPT=/path/to/checkpoints experiments/graph_small_hosts/run.sh   # evaluation only, from the release checkpoints
#   PARTS=exact PCPU=4 experiments/graph_small_hosts/run.sh          # the test set again, PCPU worker processes
#
# Original runs. Wall-clock is for the whole round, which also held that round's knapsack jobs:
#   round 1        17 minutes, 3 GPUs, 12 jobs at a time; one training run 0.5-1.9 minutes
#   round 2        12 minutes, 3 GPUs, 12 jobs at a time; one 256-label run 0.7-4.0 minutes
#   round 2, long  63 minutes, 4 GPUs, 12 jobs at a time; one training run 2.4-10.6 minutes
#   round 3        93 minutes, 5 GPUs, 20 jobs at a time; one training run 1.9-2.7 minutes (pen: 7.2-10.2)
# One evaluation took 0.4-1.0 minute on a GPU. Samples depend on the device and on the order of the checkpoints,
# so a rerun differs from the stored numbers by sampling noise; the oracle rows are exact.
source "$(dirname "$0")/../_lib.sh"
export LC_ALL=C     # checkpoint lists in plain byte order, as in the original runs (the order fixes the sampling stream)

SEEDS="0 1 2 3 4"
MODES="ws bud pen tch"            # 16 labels, detectors lin and sq
MODES_K="ws bud pen tch"          # 256 labels, detector lin
STEPS=4000; STEPS_LONG=20000
ARMS=("big||ws tch bud pen" "bigNF|--nofeatN|bud pen" "bigD|--pmax 1.0|bud pen")   # round 3: arm|extra flags|modes
STEPS3=12000; CK3="2000,4000,8000"; NMAX=48; VALS="48,96"; VALP=8
GE=79; SE=128; TEST=$DATA/graph/testset.json
EXACT_ARGS=(--compare "$DATA/graph/testset.json")
if [ "$SMOKE" = 1 ]; then         # the shrink values of the rounds' own smoke runs
  SEEDS=0; MODES="ws pen"; MODES_K="pen"; STEPS=20; STEPS_LONG=20
  ARMS=("big||ws pen" "bigNF|--nofeatN|pen" "bigD|--pmax 1.0|pen"); STEPS3=6; CK3="3"; NMAX=16; VALS="12"; VALP=2
  GE=5; SE=8; TEST=$RES/smoke_testset.json; EXACT_ARGS=(--sizes 8 9 --per 2)
  "$PY" -c "import json, sys; json.dump(json.load(open(sys.argv[1]))[:2], open(sys.argv[2], 'w'))" "$DATA/graph/testset.json" "$TEST"
fi

# train_small PART FOLDER MODE F K SEED STEPS   one policy of the small set-up (rounds 1-2):
#                                               g_<mode>_<f>_s<seed>.pt, or g_<mode>_<f>_K<K>_s<seed>.pt when K is not 16
train_small() {
  local name=g_$3_$4_s$6; if [ "$5" != 16 ]; then name=g_$3_$4_K$5_s$6; fi
  train "$2/$name.pt" "$1_train_$name" "$PY" "$SRC/graph/train.py" --mode "$3" --f "$4" --K "$5" --seed "$6" \
    --steps "$7" --device DEV --threads 1 --out "$2/$name.pt"
}
# score PART NAME F OUTFOLDER CKPT...           the checkpoints on the 48 test hosts -> OUTFOLDER/NAME.json;
#                                               skipped with a notice when there is no checkpoint to score
score() {
  local log=$1_$2 name=$2 f=$3 out=$4; shift 4
  have "$name" "$@" || return 0
  job "$log" "$PY" "$SRC/graph/evaluate2.py" --test "$TEST" --G "$GE" --S "$SE" --f "$f" --ckpts "$@" --device DEV --out "$out/$name.json"
}

# ---- round 1: small set-up, 16 labels, both detectors (Table 5, small set-up; Appendix G.2, squared service) ----
if part r1; then
  C=$(cdir round01); O=$(rdir round01)
  for s in $SEEDS; do for m in $MODES; do for f in lin sq; do train_small r1 "$C" "$m" "$f" 16 "$s" "$STEPS"; done; done; done
  wait
  for f in lin sq; do score r1 "ev_$f" "$f" "$O" $(ckpts "$C/g_*_${f}_s*.pt"); done
  wait
fi

# ---- round 2: the round-1 policies scored again, and 256-label policies on f = k ----
if part r2; then
  C1=$CKPT/round01; C=$(cdir round02); O=$(rdir round02)
  for s in $SEEDS; do for m in $MODES; do
    need "run PARTS=r1 of this script first, or unpack the release checkpoints into \$CKPT" "$C1/g_${m}_lin_s$s.pt" "$C1/g_${m}_sq_s$s.pt"
  done; done
  for s in $SEEDS; do for m in $MODES_K; do train_small r2 "$C" "$m" lin 256 "$s" "$STEPS"; done; done
  wait
  score r2 ev_lin  lin "$O" $(ckpts "$C1/g_*_lin_s*.pt")
  score r2 ev_sq   sq  "$O" $(ckpts "$C1/g_*_sq_s*.pt")
  score r2 ev_linK lin "$O" $(ckpts "$C/g_*_lin_K*_s*.pt")
  wait
fi

# ---- round 2, long: everything of rounds 1-2 trained from scratch for five times as many steps ----
if part r2long; then
  C=$(cdir round02_long); O=$(rdir round02_long)
  for s in $SEEDS; do
    for m in $MODES;   do for f in lin sq; do train_small r2long "$C" "$m" "$f" 16 "$s" "$STEPS_LONG"; done; done
    for m in $MODES_K; do train_small r2long "$C" "$m" lin 256 "$s" "$STEPS_LONG"; done
  done
  wait
  score r2long ev_lin  lin "$O" $(ckpts "$C/g_*_lin_s*.pt")
  score r2long ev_sq   sq  "$O" $(ckpts "$C/g_*_sq_s*.pt")
  score r2long ev_linK lin "$O" $(ckpts "$C/g_*_lin_K*_s*.pt")
  wait
fi

# ---- round 3: large set-up, 256 labels, hosts up to N = 48, checkpoints along the way (Table 5, large set-up) ----
if part r3; then
  C=$(cdir round03); O=$(rdir round03)
  for s in $SEEDS; do for spec in "${ARMS[@]}"; do IFS='|' read -r arm flags modes <<< "$spec"
    for m in $modes; do
      train "$C/g3_${arm}_${m}_s${s}_t$STEPS3.pt" "r3_train_g3_${arm}_${m}_s$s" "$PY" "$SRC/graph/train3.py" --arm "$arm" --mode "$m" \
        --seed "$s" --K 256 --Nmax "$NMAX" --Ndist loguniform --steps "$STEPS3" --ckpt_at "$CK3" --val_sizes "$VALS" \
        --val_per "$VALP" --device DEV --threads 1 $flags --out "$C/g3_${arm}_${m}_s$s.pt"
    done
  done; done
  wait
  for t in ${CK3//,/ } $STEPS3; do score r3 "ev_g3_t$t" lin "$O" $(ckpts "$C/g3_*_t$t.pt"); done
  wait
fi

# ---- exact (not part of the default run): the test set itself, every vertex partition of every host ----
case " ${PARTS:-} " in *" exact "*)
  job exact_testset "$PY" "$EXACT/partitions/make_testset.py" --workers "$PCPU" "${EXACT_ARGS[@]}" --out "$(rdir exact)/testset.json"
  wait ;;
esac

finish
