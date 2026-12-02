#!/bin/bash
# Agent-in-the-loop rounds on PushT (runs detached; every step logs to logs/loop/).
#   r0 practice (already launched) -> kappa_r1 -> lambda sweep on TRAIN-split tasks
#   -> held-out eval with kappa_r1 -> r1 practice with kappa_r1 -> kappa_r2 -> held-out eval
#   + dynamics-only baseline: L1 fine-tune on r0 data -> held-out eval (no kappa)
set -u
W=${LAPA_ROOT:?set LAPA_ROOT}
PYB=${LEWM_PY:-python}
HL=$W/runs/pusht/hl/hl_k5_u8_m3/hl_final.pt
L=$W/logs/loop
mkdir -p $L
cd $W/src/pusht
log() { echo "$(date -Is) $*" | tee -a $L/pipeline.log; }

# job runner: each arg is "gpu|logfile|command..."; runs all in parallel, waits for all
run_all() {
  local pids=()
  for spec in "$@"; do
    IFS='|' read -r gpu lf cmd <<< "$spec"
    CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$lf" 2>&1 < /dev/null &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
}

wait_done() {  # wait until N log files matching glob contain EVAL_DONE
  local glob=$1 n=$2
  while [ "$(grep -l EVAL_DONE $glob 2>/dev/null | wc -l)" -lt "$n" ]; do sleep 20; done
}

log "waiting for r0 practice (12 runs)"
wait_done "$W/logs/practice/r0_hier_G*_s*.log" 12
R0=$(for G in 50 100 150; do for s in 1001 1002 1003 1004; do echo -n "hier_G${G}_full_s${s}_train "; done; done)

log "train kappa_r1 (hindsight) and kappa_r1_nohs"
run_all "0|$L/kappa_r1.log|$PYB train_kappa.py --name kappa_r1 --hindsight --runs $R0" \
        "1|$L/kappa_r1_nohs.log|$PYB train_kappa.py --name kappa_r1_nohs --runs $R0" \
        "2|$L/l1ft_r0.log|$PYB finetune_l1.py --name l1ft_r0 --runs $R0"
K1=$W/runs/pusht/kappa/kappa_r1/kappa.pt
grep KAPPA_DONE $L/kappa_r1.log | tee -a $L/pipeline.log
grep KAPPA_DONE $L/kappa_r1_nohs.log | tee -a $L/pipeline.log

log "lambda sweep on TRAIN-split tasks (G=100, seeds 2001/2002)"
specs=(); i=0
for lam in 0.3 1 3; do for s in 2001 2002; do
  specs+=("$((i % 8))|$L/sweep_lam${lam}_s${s}.log|$PYB run_eval.py --mode hier --split train --goal-offset 100 --episodes 50 --eval-seed $s --hl $HL --kappa $K1 --kappa-weight $lam --tag sweep_k1_lam${lam}_G100_s${s}_train")
  i=$((i+1)); done; done
specs+=("6|$L/sweep_lam0_s2001.log|$PYB run_eval.py --mode hier --split train --goal-offset 100 --episodes 50 --eval-seed 2001 --hl $HL --tag sweep_k1_lam0_G100_s2001_train")
specs+=("7|$L/sweep_lam0_s2002.log|$PYB run_eval.py --mode hier --split train --goal-offset 100 --episodes 50 --eval-seed 2002 --hl $HL --tag sweep_k1_lam0_G100_s2002_train")
run_all "${specs[@]}"
BEST=$($PYB - <<'EOF'
import json, glob, collections
W="${LAPA_ROOT:?set LAPA_ROOT}/runs/pusht/eval"
acc=collections.defaultdict(list)
for f in glob.glob(W+"/sweep_k1_lam*_G100_s*_train/result.json"):
    d=json.load(open(f))["summary"]; lam=d["name"].split("lam")[1].split("_")[0]
    acc[lam].append(d["success_rate"])
res={k:sum(v)/len(v) for k,v in acc.items()}
best=max((k for k in res if k!="0"), key=lambda k: res[k])
print(best)
import sys; print(json.dumps(res), file=sys.stderr)
EOF
)
log "lambda sweep result: best=$BEST ($(cat $L/pipeline.log | tail -0))"

log "held-out eval: hier + kappa_r1 (lambda=$BEST), and hier + L1-ft (dynamics-only)"
specs=(); i=0
for G in 50 100 150; do for s in 111 123 222; do
  specs+=("$((i % 8))|$L/eval_k1_G${G}_s${s}.log|$PYB run_eval.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --kappa $K1 --kappa-weight $BEST --tag hierK1_G${G}_full_s${s}")
  i=$((i+1))
  specs+=("$((i % 8))|$L/eval_l1ft_G${G}_s${s}.log|$PYB run_eval.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --wm-dir $W/runs/pusht/l1ft/l1ft_r0 --tag hierL1ft_G${G}_full_s${s}")
  i=$((i+1))
done; done
run_all "${specs[@]}"

log "r1 practice with kappa_r1"
specs=(); i=0
for G in 50 100 150; do for s in 1101 1102 1103 1104; do
  specs+=("$((i % 8))|$L/r1_G${G}_s${s}.log|$PYB run_eval.py --mode hier --split train --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --kappa $K1 --kappa-weight $BEST --tag r1_hierK1_G${G}_full_s${s}_train")
  i=$((i+1)); done; done
run_all "${specs[@]}"
R1=$(for G in 50 100 150; do for s in 1101 1102 1103 1104; do echo -n "r1_hierK1_G${G}_full_s${s}_train "; done; done)

log "train kappa_r2 on r0+r1"
run_all "0|$L/kappa_r2.log|$PYB train_kappa.py --name kappa_r2 --hindsight --runs $R0 $R1"
K2=$W/runs/pusht/kappa/kappa_r2/kappa.pt
grep KAPPA_DONE $L/kappa_r2.log | tee -a $L/pipeline.log

log "held-out eval: hier + kappa_r2"
specs=(); i=0
for G in 50 100 150; do for s in 111 123 222; do
  specs+=("$((i % 8))|$L/eval_k2_G${G}_s${s}.log|$PYB run_eval.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --kappa $K2 --kappa-weight $BEST --tag hierK2_G${G}_full_s${s}")
  i=$((i+1)); done; done
run_all "${specs[@]}"
log "PIPELINE_DONE"
