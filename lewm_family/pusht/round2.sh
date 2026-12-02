#!/bin/bash
# Round 2 (DAgger-style for the high level): practice WITH Phi_r0 in the loop, so the new data
# covers the subgoals the Phi-planner itself proposes; aggregate r0+r2, retrain Phi, evaluate.
set -u
W=${LAPA_ROOT:?set LAPA_ROOT}
PYB=${LEWM_PY:-python}
HL=$W/runs/pusht/hl/hl_k5_u8_m3/hl_final.pt
P=$W/runs/pusht/phi
L=$W/logs/r2
mkdir -p $L
cd $W/src/pusht
log() { echo "$(date -Is) $*" | tee -a $L/round2.log; }
run_all() {
  local pids=()
  for spec in "$@"; do
    IFS='|' read -r gpu lf cmd <<< "$spec"
    CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$lf" 2>&1 < /dev/null &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
}
log "r2 practice with Phi_r0 in the loop"
specs=(); i=0
for G in 50 100 150; do for s in 1201 1202 1203 1204; do
  specs+=("$((i % 8))|$L/r2_G${G}_s${s}.log|$PYB run_eval.py --mode hier --split train --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --phi $P/phi_r0/phi.pt --tag r2_hierPhi_G${G}_full_s${s}_train")
  i=$((i+1)); done; done
run_all "${specs[@]}"
R0=$(for G in 50 100 150; do for s in 1001 1002 1003 1004; do echo -n "hier_G${G}_full_s${s}_train "; done; done)
R2=$(for G in 50 100 150; do for s in 1201 1202 1203 1204; do echo -n "r2_hierPhi_G${G}_full_s${s}_train "; done; done)
X=$(for G in 50 100 150; do for s in 111 123 222; do echo -n "hier_G${G}_full_s${s} "; done; done)
log "train Phi_r02 (r0+r2 aggregated) and Phi_r2only"
run_all "0|$L/phi_r02.log|$PYB train_phi.py --name phi_r02 --hindsight --runs $R0 $R2 --xeval-runs $X" \
        "1|$L/phi_r2only.log|$PYB train_phi.py --name phi_r2only --hindsight --runs $R2 --xeval-runs $X"
grep PHI_DONE $L/phi_r02.log $L/phi_r2only.log | sed 's/{"args".*"n_pairs"/n_pairs/' | tee -a $L/round2.log
log "held-out evals"
specs=(); i=0
for G in 100 150; do for s in 111 123 222; do
  specs+=("$((i % 8))|$L/eval_phi02_G${G}_s${s}.log|$PYB run_eval.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --phi $P/phi_r02/phi.pt --tag hierPhi02_G${G}_full_s${s}")
  i=$((i+1))
  specs+=("$((i % 8))|$L/eval_phi2_G${G}_s${s}.log|$PYB run_eval.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --phi $P/phi_r2only/phi.pt --tag hierPhi2only_G${G}_full_s${s}")
  i=$((i+1))
done; done
run_all "${specs[@]}"
log "ROUND2_DONE"
