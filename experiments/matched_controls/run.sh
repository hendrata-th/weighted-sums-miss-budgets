#!/usr/bin/env bash
# Matched controls: is it the reference point? (Appendix F.5; the matched rows of Table 10 and the matched-control
# paragraphs of Sections 7.3 and 7.4.)
# A 2 x 2 design on PMOCO's knapsack, reference point x (scaling + augmentation), so that within each loss the two arms
# differ in the reference point only:
#   tch   PMOCO's loss from the origin               tchU  PMOCO's loss from the LP-estimated ideal point
#   tchS  our loss from the origin                   tchI  our loss from the LP-estimated ideal point
# Three objectives (the benchmark of experiments/knapsack_three_objectives): PMOCO's published KP50 model widened to
# three objectives, 4 losses x 3 seeds, every checkpoint answering the 1,105 preferences on the 40 instances.
# Two objectives (PMOCO's KP50 benchmark, 40 exact fronts): the published model, 4 losses x 5 seeds, 101 conditions.
# The exact answers of the two new scalarisations at three objectives are shipped in data/kp3/kp3_exact11.json.
# Merges: round 11 (part r11).
#
#   DEVICES="cuda:0 cuda:1" P=8 experiments/matched_controls/run.sh
#   SMOKE=1 experiments/matched_controls/run.sh        # CPU, under a minute; the numbers mean nothing
#   PARTS=exact experiments/matched_controls/run.sh    # recompute data/kp3/kp3_exact11.json (CPU, about an hour on 4 cores)
#   CKPT=/path/to/checkpoints experiments/matched_controls/run.sh    # evaluation only, from the release checkpoints
#     (ckpt_roundNN.tar holds the final step of every run; without ckpt_roundNN_steps.tar the evaluations of steps
#     10,000 and 20,000 are skipped with a notice)
# Parts: r11 (default); exact (only when PARTS names it).
# Seeds: 0 1 2 at three objectives, 0 1 2 3 4 at two. 30,000 steps, checkpoints kept at 10,000 and 20,000 steps.
# Original run: 2.0 hours on 5 GPUs with 15 jobs at once (32 fine-tunes of 32 to 48 minutes, 39 evaluations of 1 to 2
# minutes, and 4.2 minutes of scoring on 8 CPU processes, which tables/ now does).
source "$(dirname "$0")/../_lib.sh"
KP50=$PAPER_EXT/PMOCO/MOKP/POMO/result/saved_kp50_model/checkpoint_mokp-200.pt    # PMOCO's published KP50 checkpoint
named() { case " ${PARTS:-} " in *" $1 "*) return 0 ;; esac; return 1; }   # a part that runs only when PARTS names it

SEEDS3="0 1 2"; SEEDS2="0 1 2 3 4"; MODES="tch tchS tchU tchI"
STEPS=30000; CKS="10000 20000"; B=64; PTRAIN=50      # training: steps, earlier checkpoints, instances per step, rollouts per instance
INST=40; PS=50                                       # evaluation: instances, sampled rollouts per preference or condition
MAXPREF=0; G2=101                                    # preferences at three objectives (0 = all 1,105), conditions at two
EXACT_SIZE="--inst 40"                               # exact part: all 40 instances, all preferences
if [ "$SMOKE" = 1 ]; then                            # round 11's own smoke settings
  SEEDS3="0"; SEEDS2="0"; STEPS=6; CKS="3"; B=2; PTRAIN=8; INST=2; PS=8; MAXPREF=155; G2=11; EXACT_SIZE="--inst 2 --maxpref 20"
fi

# ---------------- exact: the exact part of round 11 (shipped as data/kp3/kp3_exact11.json) ----------------
# The two new Tchebycheff scalarisations (farS: origin, values divided by the LP bound; idealR: LP bound, raw values)
# solved exactly on the instances, preferences and pair fronts of data/kp3/kp3_exact.json. Written to $OUT, never into data/.
if named exact; then
  job exact11 "$PY" -I "$EXACT/kp3_exact11.py" --exact "$DATA/kp3/kp3_exact.json" $EXACT_SIZE --workers "$PCPU" \
    --out "$(rdir exact)/kp3_exact11.json"
  wait
fi

# ---------------- r11: round 11, both parts ----------------
if part r11; then
  need "run src/fetch_third_party.sh PMOCO" "$KP50"       # every fine-tune starts from it; scored as "orig" at two objectives
  C=$(cdir round11); O=$(rdir round11)
  # training, three objectives: the widened published model (checkpoints p11m3_<loss>_s<seed>_t<step>.pt)
  for s in $SEEDS3; do for m in $MODES; do
    train "$C/p11m3_${m}_s${s}_t$STEPS.pt" "train_p11m3_${m}_s$s" "$PY" "$SRC/pmoco/pmoco3.py" train --mode "$m" --seed "$s" \
      --steps "$STEPS" --ckpt_at "${CKS// /,}" --B "$B" --P "$PTRAIN" --lr 1e-4 --device DEV --threads 1 --out "$C/p11m3_${m}_s$s.pt"
  done; done
  # training, two objectives: the published model (checkpoints p11m2_<loss>_s<seed>_t<step>.pt)
  for s in $SEEDS2; do for m in $MODES; do
    train "$C/p11m2_${m}_s${s}_t$STEPS.pt" "train_p11m2_${m}_s$s" "$PY" "$SRC/pmoco/pmoco_budget.py" train --mode "$m" --name ft \
      --seed "$s" --steps "$STEPS" --ckpt_at "${CKS// /,}" --pretrained "$KP50" --B "$B" --P "$PTRAIN" --lr 1e-4 --device DEV \
      --threads 1 --out "$C/p11m2_${m}_s$s.pt"
  done; done
  wait
  # evaluation, three objectives: one file per checkpoint (greedy answer and selected sample per preference, archive
  # per instance, as item sets). The instances and preferences are those of data/kp3/kp3_exact.json. A checkpoint that
  # is not there is skipped with a notice (the release archives ckpt_roundNN.tar hold the final step only).
  for t in $CKS $STEPS; do for s in $SEEDS3; do for m in $MODES; do
    c=$(ckpts "$C/p11m3_${m}_s${s}_t$t.pt")
    have "ev11m3_p11m3_${m}_s${s}_t$t" $c && job "ev11m3_p11m3_${m}_s${s}_t$t" "$PY" "$SRC/pmoco/pmoco3.py" eval --ckpts $c \
      --exact "$DATA/kp3/kp3_exact.json" --inst "$INST" --S "$PS" --maxpref "$MAXPREF" --device DEV --threads 2 \
      --out "$O/ev11m3_p11m3_${m}_s${s}_t$t.json"
  done; done; done
  # evaluation, two objectives: one file per step, holding the published model ("orig") and every checkpoint of that
  # step. All networks of a file draw their samples from one random stream, so their order is kept as in the round
  # (sorted file names: tchI, tchS, tchU, tch). A step without checkpoints is skipped with a notice.
  for t in $CKS $STEPS; do
    cs=""; for m in tchI tchS tchU tch; do for s in $SEEDS2; do cs="$cs$(ckpts "$C/p11m2_${m}_s${s}_t$t.pt")"; done; done
    have "ev11m2_t$t" $cs && job "ev11m2_t$t" "$PY" "$SRC/pmoco/pmoco_budget.py" eval --fronts kp50_fronts.json --G "$G2" \
      --orig --pretrained "$KP50" --ckpts $cs --inst "$INST" --S "$PS" --device DEV --threads 2 --out "$O/ev11m2_t$t.json"
  done
fi
finish
