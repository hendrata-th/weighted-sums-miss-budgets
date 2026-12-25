#!/usr/bin/env bash
# knapsack_100_200: the bi-objective knapsack at 100 and 200 items.
#
# PMOCO's published KP100 and KP200 models (Lin et al., 2022) and fine-tunes of them with the paper's scalarisations,
# scored per budget against exact fronts on the first 40 instances of NHDE's KP100 and KP200 test sets (PMOCO's
# instance law, capacity 25; data/kp/kp100_fronts.json, kp200_fronts.json).
# Paper: Section 7.3, "At 100 and 200 items"; Appendix G.1 with Tables 13 and 14; the PMOCO rows of Table 4; the
# KP100 / KP200 rows of Tables 1 and 2.
#
# Arms (checkpoints p8_<n>_<arm>_s<seed>_t<step>.pt in round 8, p9_... in round 9):
#   tchI    Tchebycheff from the ideal point, conditions c ~ U[0, 1]
#   budR    budgets spread over the front's range
#   tch     PMOCO's own loss, fine-tuned the same way (the control)
#   tchIe, budRe   as tchI and budR, with training conditions drawn from the arcsine law (denser near both ends)
#
# Parts, in round order (PARTS="r9" runs only that one):
#   r8     round 8 (Table 13, Table 4's PMOCO rows): fine-tunes of the published models, learning rate 1e-4,
#          100 rollouts per instance. n = 100: 10,000 steps, batch 64, checkpoints at 2,000 and 5,000; tchI and budR
#          seeds 0-4, tch seeds 0-2. n = 200: 5,000 steps, batch 32, checkpoint at 2,000; tchI, budR, tch seeds 0-2.
#          Scored: the published models; every checkpoint step; the KP50-trained tchI and budR models of
#          experiments/knapsack_pmoco_kp50 (160,000 steps) zero-shot at n = 100 and 200.
#            -> round08/ev8_pm<n>_orig.json, ev8_pm<n>_ft_t<step>.json, ev8_pm<n>_zs.json
#   r9     round 9 (Table 14 and the rest of Appendix G.1): round 8's final checkpoints and the published models
#          scored again under 101 uniform, 101 arcsine-spaced and 201 uniform conditions; the KP50-trained models
#          on the same instances at another capacity (n = 100 at 12.5, n = 200 at 50); longer fine-tunes, 30,000
#          steps with checkpoints at 5,000, 10,000 and 20,000 (n = 200: tchI budR tchIe budRe tch, seeds 0-2;
#          n = 100: tchI tchIe seeds 0-4, tch seeds 0-2), every checkpoint step scored under both spacings.
#            -> round09/ev9_r8_<n>_{u101,a101,u201}.json, ev9_cap100_12.5.json, ev9_cap200_50.json,
#               ev9_p9_<n>_t<step>_{u101,a101}.json
#   exact  only when PARTS names it: the four exact-front files computed again from NHDE's test instances and
#          compared with data/kp/ (CPU; about 2 seconds per KP100 instance, 0.5 to 4 minutes per KP200 instance).
#            -> exact/kp100_fronts.json, kp200_fronts.json, kp100c12.5_fronts.json, kp200c50_fronts.json
# Every evaluation: 40 instances, the greedy answer and n sampled rollouts per condition.
#
# Usage (first: src/fetch_third_party.sh PMOCO; for PARTS=exact also NHDE):
#   DEVICES="cuda:0 cuda:1" P=8 experiments/knapsack_100_200/run.sh
#   SMOKE=1 experiments/knapsack_100_200/run.sh                    # CPU, about two minutes; the numbers mean nothing
#   PARTS=exact PCPU=4 experiments/knapsack_100_200/run.sh
#   CKPT=/path/to/checkpoints experiments/knapsack_100_200/run.sh  # evaluation only, from the release checkpoints
# An evaluation whose checkpoints are not in $CKPT is skipped with a notice. The release archives ckpt_roundNN.tar hold
# the final step of every run, so with them alone the files of earlier steps (ev8_pm100_ft_t2000, _t5000,
# ev8_pm200_ft_t2000, ev9_p9_<n>_t5000, _t10000, _t20000) are skipped; ckpt_roundNN_steps.tar holds those steps, and
# training here writes them too. The zero-shot and capacity
# evaluations (ev8_pm<n>_zs, ev9_cap*) score checkpoints of experiments/knapsack_pmoco_kp50: round04/psc_tchI_s{0,1,2},
# round06/psc_tchI_s{3,4} and round05/pRsc_bud_s{0..4}, all at step 160,000 (step 4 in a smoke run): run parts
# "r4 r5 r6" of that script first, with the same SMOKE setting, or these evaluations are skipped too.
#
# Original runs, each on 3 GPUs with 12 jobs at a time:
#   round 8   71 minutes for the whole round, which also held the published solvers: 22 fine-tunes of 18 to 34
#             minutes each, then 9 evaluations of 0.4 to 3 minutes
#   round 9   5.1 hours: 8 evaluations of older checkpoints (3 to 12 minutes each), 28 fine-tunes (n = 200: 2.0 to
#             2.3 hours each; n = 100: 0.9 to 1.7 hours), then 16 evaluations of 3 to 7 minutes
# The greedy answers do not depend on sampling. The sampled views (sel, arch) depend on the device and on the order
# of the checkpoints in a file, so a rerun differs from the stored numbers by sampling noise.
source "$(dirname "$0")/../_lib.sh"
export LC_ALL=C     # checkpoint lists in plain byte order, as in the original runs (the order fixes the sampling stream)
named() { case " ${PARTS:-} " in *" $1 "*) return 0 ;; esac; return 1; }   # a part that runs only when PARTS names it
published() { echo "$PAPER_EXT/PMOCO/MOKP/POMO/result/saved_kp$1_model/checkpoint_mokp-200.pt"; }   # PMOCO's model of size $1
need "run src/fetch_third_party.sh PMOCO" "$(published 100)" "$(published 200)"

SEEDS100="0 1 2 3 4"; SEEDS100C="0 1 2"; SEEDS200="0 1 2"      # n = 100; its control tch; n = 200
STEPS100=10000; CK100="2000,5000"; STEPS200=5000; CK200="2000"  # round 8
STEPS9=30000; CK9="5000,10000,20000"                            # round 9
B100=64; B200=32; PTRAIN=0                                      # instances per step; rollouts per instance (0 = min(n, 100))
INST=40; PS=50; G8=101; G9=101; G9B=201                         # evaluation: instances, --S, conditions
PSC=160000                                                      # final step of the KP50-trained models (knapsack_pmoco_kp50)
XI=40                                                           # exact part: instances
if [ "$SMOKE" = 1 ]; then                                       # the shrink values of the rounds' own smoke runs
  SEEDS100=0; SEEDS100C=0; SEEDS200=0; STEPS100=4; CK100="2"; STEPS200=4; CK200="2"; STEPS9=6; CK9="2,4"
  B100=2; B200=2; PTRAIN=8; INST=2; PS=8; G8=3; G9=5; G9B=9; PSC=4; XI=1
fi
# the KP50-trained tchI and budR models, in the order the rounds listed them (seeds 0-2 of round 4, 3-4 of round 6; round 5)
ZS=$(ckpts "$CKPT/round04/psc_tchI_s*_t$PSC.pt" "$CKPT/round06/psc_tchI_s*_t$PSC.pt" "$CKPT/round05/pRsc_bud_s*_t$PSC.pt")

# finetune FOLDER STEM N ARM SEED STEPS CKPT_AT NAME   one fine-tune of PMOCO's published size-N model
#   -> FOLDER/STEM_N_ARM_sSEED_t<step>.pt at every step of CKPT_AT and at STEPS
finetune() {
  local c=$1 stem=$2 n=$3 arm=$4 s=$5 steps=$6 cks=$7 name=$8 B=$B100 flags
  if [ "$n" = 200 ]; then B=$B200; fi
  case $arm in
    tch)   flags="--mode tch" ;;
    tchI)  flags="--mode tchI" ;;
    budR)  flags="--mode bud --brange front" ;;
    tchIe) flags="--mode tchI --csample arcsine" ;;
    budRe) flags="--mode bud --brange front --csample arcsine" ;;
  esac
  train "$c/${stem}_${n}_${arm}_s${s}_t$steps.pt" "train_${stem}_${n}_${arm}_s$s" "$PY" "$SRC/pmoco/pmoco_budget.py" train --n "$n" \
    --pretrained "$(published "$n")" $flags --name "$name" --seed "$s" --steps "$steps" --ckpt_at "$cks" --B "$B" --P "$PTRAIN" \
    --lr 1e-4 --device DEV --threads 1 --out "$c/${stem}_${n}_${arm}_s$s.pt"
}
# score OUT N FLAGS... [--ckpts FILE...]   PMOCO-law checkpoints at size N: greedy (PMOCO's protocol), sel and arch -> OUT
score() {
  local out=$1 n=$2; shift 2
  job "$(basename "$out" .json)" "$PY" "$SRC/pmoco/pmoco_budget.py" eval --n "$n" "$@" --inst "$INST" --S "$PS" --device DEV \
    --threads 2 --out "$out"
}

# ---- round 8: fine-tunes at 10k (n = 100) and 5k (n = 200) steps; Table 13 and the PMOCO rows of Table 4 ----
if part r8; then
  C=$(cdir round08); O=$(rdir round08)
  for s in $SEEDS100;  do for m in tchI budR; do finetune "$C" p8 100 "$m" "$s" "$STEPS100" "$CK100" ft; done; done
  for s in $SEEDS100C; do finetune "$C" p8 100 tch "$s" "$STEPS100" "$CK100" ft; done
  for s in $SEEDS200;  do for m in tchI budR tch; do finetune "$C" p8 200 "$m" "$s" "$STEPS200" "$CK200" ft; done; done
  wait
  for n in 100 200; do
    fr="--fronts kp${n}_fronts.json --G $G8"
    score "$O/ev8_pm${n}_orig.json" "$n" $fr --orig --pretrained "$(published "$n")" --ckpts          # the published model
    st=$STEPS100; ck=$CK100; if [ "$n" = 200 ]; then st=$STEPS200; ck=$CK200; fi
    for t in ${ck//,/ } $st; do                                                                       # the fine-tunes, step by step
      c=$(ckpts "$C/p8_${n}_*_t$t.pt"); have "ev8_pm${n}_ft_t$t.json" $c && score "$O/ev8_pm${n}_ft_t$t.json" "$n" $fr --ckpts $c
    done
    have "ev8_pm${n}_zs.json" $ZS && score "$O/ev8_pm${n}_zs.json" "$n" $fr --ckpts $ZS               # KP50-trained, zero-shot
  done
  wait
fi

# ---- round 9: spacing of the evaluation conditions, capacity test, 30k-step fine-tunes; Table 14, Appendix G.1 ----
if part r9; then
  C=$(cdir round09); O=$(rdir round09)
  # round 8's final checkpoints and the published models: 101 uniform, 101 arcsine, 201 uniform conditions
  for n in 100 200; do
    st=$STEPS100; if [ "$n" = 200 ]; then st=$STEPS200; fi
    c=$(ckpts "$CKPT/round08/p8_${n}_*_t$st.pt")
    for sc in uniform:$G9:u101 arcsine:$G9:a101 uniform:$G9B:u201; do IFS=: read -r sp g lab <<< "$sc"
      have "ev9_r8_${n}_$lab.json" $c && score "$O/ev9_r8_${n}_$lab.json" "$n" --fronts "kp${n}_fronts.json" --cap 0 \
        --spacing "$sp" --G "$g" --orig --pretrained "$(published "$n")" --ckpts $c
    done
  done
  # capacity test: the KP50-trained models and the published ones on the same instances at another capacity
  have ev9_cap100_12.5.json $ZS && score "$O/ev9_cap100_12.5.json" 100 --fronts kp100c12.5_fronts.json --cap 12.5 \
    --spacing uniform --G "$G9" --orig --pretrained "$(published 100)" --ckpts $ZS
  have ev9_cap200_50.json $ZS && score "$O/ev9_cap200_50.json" 200 --fronts kp200c50_fronts.json --cap 50 \
    --spacing uniform --G "$G9" --orig --pretrained "$(published 200)" --ckpts $ZS
  # 30k-step fine-tunes, uniform or arcsine training conditions
  for s in $SEEDS200;  do for m in tchI budR tchIe budRe tch; do finetune "$C" p9 200 "$m" "$s" "$STEPS9" "$CK9" ftL; done; done
  for s in $SEEDS100;  do for m in tchI tchIe; do finetune "$C" p9 100 "$m" "$s" "$STEPS9" "$CK9" ftL; done; done
  for s in $SEEDS100C; do finetune "$C" p9 100 tch "$s" "$STEPS9" "$CK9" ftL; done
  wait
  # every checkpoint step under both spacings
  for n in 200 100; do for t in ${CK9//,/ } $STEPS9; do
    c=$(ckpts "$C/p9_${n}_*_t$t.pt")
    for sc in uniform:$G9:u101 arcsine:$G9:a101; do IFS=: read -r sp g lab <<< "$sc"
      have "ev9_p9_${n}_t${t}_$lab.json" $c && score "$O/ev9_p9_${n}_t${t}_$lab.json" "$n" --fronts "kp${n}_fronts.json" \
        --cap 0 --spacing "$sp" --G "$g" --ckpts $c
    done
  done; done
  wait
fi

# ---- exact (not part of the default run): the exact fronts shipped in data/kp/, from NHDE's test instances ----
# kp100_fronts.json, kp200_fronts.json: the first 40 instances of NHDE-P/MOKP/POMO/data/testdata_kp_size{100,200}.pt
# in NHDE's repository, at capacity 25 (computed while packaging round 8). kp100c12.5_fronts.json, kp200c50_fronts.json:
# the same instances at capacity 12.5 and 50 (round 9). Written to $OUT, never into data/.
if named exact; then
  TESTDATA=$PAPER_EXT/NHDE/NHDE-P/MOKP/POMO/data; X=$(rdir exact)
  need "run src/fetch_third_party.sh NHDE" "$TESTDATA/testdata_kp_size100.pt" "$TESTDATA/testdata_kp_size200.pt"
  for n in 100 200; do
    job "exact_kp$n" "$PY" "$EXACT/make_fronts8.py" --data "$TESTDATA/testdata_kp_size$n.pt" --n "$n" --inst "$XI" --procs "$PCPU" \
      --out "$X/kp${n}_fronts.json"
    wait
  done
  job exact_kp100c12.5 "$PY" "$EXACT/make_fronts9.py" --src "$X/kp100_fronts.json" --cap 12.5 --inst "$XI" --procs "$PCPU" \
    --out "$X/kp100c12.5_fronts.json"
  wait
  job exact_kp200c50 "$PY" "$EXACT/make_fronts9.py" --src "$X/kp200_fronts.json" --cap 50 --inst "$XI" --procs "$PCPU" \
    --out "$X/kp200c50_fronts.json"
  wait
  # compare with the shipped files: instances, Pareto values, supported flags (the stored run times differ)
  job exact_compare "$PY" -c "
import json, sys
for f in sys.argv[3:]:
    new = json.load(open(sys.argv[1] + '/' + f)); old = json.load(open(sys.argv[2] + '/' + f))
    same = all(a[k] == b[k] for a, b in zip(new, old) for k in ('X', 'pareto', 'supported'))
    print(f, 'first', len(new), 'instances:', 'identical to data/kp' if same else 'DIFFERENT from data/kp')
    assert same, f" "$X" "$DATA/kp" kp100_fronts.json kp200_fronts.json kp100c12.5_fronts.json kp200c50_fronts.json
  wait; cat "$LOGS/exact_compare.log"
fi
finish
