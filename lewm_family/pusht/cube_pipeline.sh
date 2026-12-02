#!/bin/bash
# OGBench Cube: same pipeline as PushT (frozen LeWM-Cube, HWM-style high level, agent-in-the-loop Phi).
set -u
W=${LAPA_ROOT:?set LAPA_ROOT}
PY=$W/envs/ail/bin/python
export AIL_DOMAIN=cube MUJOCO_GL=egl
R=$W/runs/cube
L=$W/logs/cube
mkdir -p $L
cd $W/src/pusht
log() { echo "$(date -Is) $*" | tee -a $L/pipeline.log; }
run_all() {
  local pids=()
  for spec in "$@"; do
    IFS='|' read -r gpu lf cmd <<< "$spec"
    CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$lf" 2>&1 < /dev/null &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
}
log "waiting for 8 cache shards"
while [ "$(ls $W/data/cube/cache/shard_*.npz 2>/dev/null | wc -l)" -lt 8 ]; do sleep 20; done
log "train high level"
run_all "0|$L/hl.log|$PY train_hl.py --name hl_k5_u8_m3 --steps 10000"
cp $R/hl/hl_k5_u8_m3/hl.pt $R/hl/hl_k5_u8_m3/hl_final.pt
grep -o "{.step.: [0-9]*, .train_loss.: [0-9.]*, .eval_loss.: [0-9.]*, .eval_per_m.: [^]]*\], .copy_per_m.: [^]]*\]" $L/hl.log | tail -3 | tee -a $L/pipeline.log
HL=$R/hl/hl_k5_u8_m3/hl_final.pt
log "held-out hier evals + r0 practice (train split)"
specs=(); i=0
for G in 25 50 100 150; do for s in 111 123 222; do
  specs+=("$((i % 8))|$L/hier_G${G}_s${s}.log|$PY run_eval_cube.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL")
  i=$((i+1)); done; done
for G in 50 100 150; do for s in 1001 1002 1003 1004; do
  specs+=("$((i % 8))|$L/r0_G${G}_s${s}.log|$PY run_eval_cube.py --mode hier --split train --goal-offset $G --episodes 50 --eval-seed $s --hl $HL")
  i=$((i+1)); done; done
run_all "${specs[@]}"
R0=$(for G in 50 100 150; do for s in 1001 1002 1003 1004; do echo -n "hier_G${G}_full_s${s}_train "; done; done)
X=$(for G in 50 100 150; do for s in 111 123 222; do echo -n "hier_G${G}_full_s${s} "; done; done)
log "train Phi_agent and Phi_expert (100k)"
run_all "0|$L/phi_r0.log|$PY train_phi.py --name phi_r0 --hindsight --runs $R0 --xeval-runs $X" \
        "1|$L/phiExp.log|$PY train_phi.py --name phiExp_n100k --source expert --n-expert 100000 --hindsight --xeval-runs $X"
grep PHI_DONE $L/phi_r0.log $L/phiExp.log | sed 's/{"args".*"n_pairs"/n_pairs/' | tee -a $L/pipeline.log
log "held-out evals with Phi"
specs=(); i=0
for G in 50 100 150; do for s in 111 123 222; do
  specs+=("$((i % 8))|$L/hierPhi_G${G}_s${s}.log|$PY run_eval_cube.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --phi $R/phi/phi_r0/phi.pt --tag hierPhi_G${G}_full_s${s}")
  i=$((i+1))
  specs+=("$((i % 8))|$L/hierPhiExp_G${G}_s${s}.log|$PY run_eval_cube.py --mode hier --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --phi $R/phi/phiExp_n100k/phi.pt --tag hierPhiExp100k_G${G}_full_s${s}")
  i=$((i+1))
done; done
run_all "${specs[@]}"
log "CUBE_DONE"
