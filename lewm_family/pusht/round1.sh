#!/bin/bash
# Round 1 of the agent-in-the-loop loop (after the low level was adapted with r0 data):
#   r1 practice (hier + L1ft_r0, launched separately) -> Phi_r1 on matched r1 data
#   -> held-out: hier + L1ft_r0 + Phi_r1            (both loop components, matched)
#   -> held-out: hier + L1ft_r0 + Phi_r0            (stale Phi: competence changed with the low level)
set -u
W=${LAPA_ROOT:?set LAPA_ROOT}
PYB=${LEWM_PY:-python}
HL=$W/runs/pusht/hl/hl_k5_u8_m3/hl_final.pt
L=$W/logs/r1
cd $W/src/pusht
log() { echo "$(date -Is) $*" | tee -a $L/round1.log; }
run_all() {
  local pids=()
  for spec in "$@"; do
    IFS='|' read -r gpu lf cmd <<< "$spec"
    CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$lf" 2>&1 < /dev/null &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
}
log "waiting for r1 practice (12 runs)"
while [ "$(ls $W/runs/pusht/eval/r1_hierL1ft_G*_full_s*_train/result.json 2>/dev/null | wc -l)" -lt 12 ]; do sleep 30; done
R1=$(for G in 50 100 150; do for s in 1101 1102 1103 1104; do echo -n "r1_hierL1ft_G${G}_full_s${s}_train "; done; done)
log "train phi_r1 on matched r1 data"
run_all "0|$L/phi_r1.log|$PYB train_phi.py --name phi_r1 --hindsight --runs $R1"
grep PHI_DONE $L/phi_r1.log | sed 's/.*"n_pairs"/n_pairs/' | tee -a $L/round1.log
log "held-out evals"
specs=(); i=0
for G in 25 50 100 150; do for s in 111 123 222; do
  specs+=("$((i % 8))|$L/eval_L1ftPhi1_G${G}_s${s}.log|$PYB run_eval.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --wm-dir $W/runs/pusht/l1ft/l1ft_r0 --phi $W/runs/pusht/phi/phi_r1/phi.pt --tag hierL1ftPhi1_G${G}_full_s${s}")
  i=$((i+1)); done; done
for G in 50 100 150; do for s in 111 123 222; do
  specs+=("$((i % 8))|$L/eval_L1ftPhi0_G${G}_s${s}.log|$PYB run_eval.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --wm-dir $W/runs/pusht/l1ft/l1ft_r0 --phi $W/runs/pusht/phi/phi_r0/phi.pt --tag hierL1ftPhi0_G${G}_full_s${s}")
  i=$((i+1)); done; done
for s in 111 123 222; do
  specs+=("$((i % 8))|$L/eval_L1ft_G25_s${s}.log|$PYB run_eval.py --mode hier --goal-offset 25 --episodes 50 --eval-seed $s --hl $HL --wm-dir $W/runs/pusht/l1ft/l1ft_r0 --tag hierL1ft_G25_full_s${s}")
  i=$((i+1)); done
run_all "${specs[@]}"
log "ROUND1_DONE"
