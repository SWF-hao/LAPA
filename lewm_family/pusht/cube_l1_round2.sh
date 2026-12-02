#!/bin/bash
# Cube round 2 for the LOW level (DAgger for dynamics): the planner with the round-1 model finds new
# exploitable model errors, so collect data WITH that planner, aggregate r0+r1, refit, re-evaluate.
set -u
W=${LAPA_ROOT:?set LAPA_ROOT}
PY=$W/envs/ail/bin/python
export AIL_DOMAIN=cube MUJOCO_GL=egl
R=$W/runs/cube
L=$W/logs/cube_l1r2
mkdir -p $L
cd $W/src/pusht
HL=$R/hl/hl_k5_u8_m3/hl_final.pt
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
log "r1 practice with the round-1 low level (train split, non-trivial)"
specs=(); i=0
for G in 50 100 150; do for s in 1101 1102 1103 1104; do
  specs+=("$((i % 8))|$L/r1h_G${G}_s${s}.log|$PY run_eval_cube.py --mode hier --split train --min-move 0.05 --goal-offset $G --episodes 50 --eval-seed $s --hl $HL --wm-dir $R/l1ft/l1ft_r0 --tag r1_hierL1ft_G${G}_full_s${s}_train"); i=$((i+1))
done; done
for G in 25 50; do for s in 1101 1102; do
  specs+=("$((i % 8))|$L/r1f_G${G}_s${s}.log|$PY run_eval_cube.py --mode flat --split train --min-move 0.05 --goal-offset $G --episodes 50 --eval-seed $s --wm-dir $R/l1ft/l1ft_r0 --tag r1_flatL1ft_G${G}_full_s${s}_train"); i=$((i+1))
done; done
run_all "${specs[@]}"
R0=$(for G in 50 100 150; do for s in 1001 1002 1003 1004; do echo -n "hier_G${G}_full_s${s}_train "; done; done)
R1=$(for G in 50 100 150; do for s in 1101 1102 1103 1104; do echo -n "r1_hierL1ft_G${G}_full_s${s}_train "; done; done; for G in 25 50; do for s in 1101 1102; do echo -n "r1_flatL1ft_G${G}_full_s${s}_train "; done; done)
log "refit L1 on aggregated r0+r1 agent data"
run_all "0|$L/l1ft_r01.log|$PY finetune_l1.py --name l1ft_r01 --runs $R0 $R1"
XN=$(for G in 50 100 150; do for s in 111 123 222; do echo -n "nthierL1ft_G${G}_full_s${s} "; done; done)
run_all "1|$L/model_err.log|$PY eval_model_err.py --wm-dirs base l1ft_r0 l1ft_r01 --runs $XN --out $R/analysis/model_err_r1planner.json"
grep -E "^(base|l1ft)" $L/model_err.log | tee -a $L/pipeline.log
log "non-trivial evals with the round-2 low level"
specs=(); i=0
for G in 25 50 100 150; do for s in 111 123 222; do
  C="$PY run_eval_cube.py --goal-offset $G --episodes 50 --eval-seed $s --min-move 0.05 --wm-dir $R/l1ft/l1ft_r01"
  specs+=("$((i % 8))|$L/flat_G${G}_s${s}.log|$C --mode flat --tag ntflatL1ft01_G${G}_full_s${s}"); i=$((i+1))
  specs+=("$((i % 8))|$L/hier_G${G}_s${s}.log|$C --mode hier --hl $HL --tag nthierL1ft01_G${G}_full_s${s}"); i=$((i+1))
done; done
run_all "${specs[@]}"
log "L1R2_DONE"
