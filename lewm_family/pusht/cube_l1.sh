#!/bin/bash
# Cube: attribution says failures are LOW-LEVEL dynamics errors -> route agent data to L1.
# L1 fine-tune on agent practice data (+expert replay) vs expert-only control; model-error check;
# non-trivial evals for flat / hier with each low level.
set -u
W=${LAPA_ROOT:?set LAPA_ROOT}
PY=$W/envs/ail/bin/python
export AIL_DOMAIN=cube MUJOCO_GL=egl
R=$W/runs/cube
L=$W/logs/cube_l1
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
R0=$(for G in 50 100 150; do for s in 1001 1002 1003 1004; do echo -n "hier_G${G}_full_s${s}_train "; done; done)
X=$(for G in 50 100 150; do for s in 111 123 222; do echo -n "nthier_G${G}_full_s${s} "; done; done)
log "L1 fine-tunes"
run_all "0|$L/l1ft_r0.log|$PY finetune_l1.py --name l1ft_r0 --runs $R0" \
        "1|$L/l1ft_exp.log|$PY finetune_l1.py --name l1ft_expert_only --agent-frac 0.0 --runs $R0"
log "held-out model error (agent segments from non-trivial hier runs; expert windows from eval split)"
run_all "2|$L/model_err.log|$PY eval_model_err.py --wm-dirs base l1ft_r0 l1ft_expert_only --runs $X --out $R/analysis/model_err.json"
grep -E "^(base|l1ft)" $L/model_err.log | tee -a $L/pipeline.log
log "non-trivial evals with adapted low levels"
specs=(); i=0
for G in 25 50 100 150; do for s in 111 123 222; do
  C="$PY run_eval_cube.py --goal-offset $G --episodes 50 --eval-seed $s --min-move 0.05"
  specs+=("$((i % 8))|$L/flatL1ft_G${G}_s${s}.log|$C --mode flat --wm-dir $R/l1ft/l1ft_r0 --tag ntflatL1ft_G${G}_full_s${s}"); i=$((i+1))
  specs+=("$((i % 8))|$L/flatL1ftExp_G${G}_s${s}.log|$C --mode flat --wm-dir $R/l1ft/l1ft_expert_only --tag ntflatL1ftExp_G${G}_full_s${s}"); i=$((i+1))
  specs+=("$((i % 8))|$L/hierL1ft_G${G}_s${s}.log|$C --mode hier --hl $HL --wm-dir $R/l1ft/l1ft_r0 --tag nthierL1ft_G${G}_full_s${s}"); i=$((i+1))
done; done
run_all "${specs[@]}"
log "L1_DONE"
