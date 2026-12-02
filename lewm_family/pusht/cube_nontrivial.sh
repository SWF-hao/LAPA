#!/bin/bash
# Cube on NON-TRIVIAL tasks only (expert moved the cube > 5 cm between start and goal):
# flat vs hierarchical vs + Phi(agent) vs + Phi(expert, 100k).
set -u
W=${LAPA_ROOT:?set LAPA_ROOT}
PY=$W/envs/ail/bin/python
export AIL_DOMAIN=cube MUJOCO_GL=egl
R=$W/runs/cube
L=$W/logs/cube_nt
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
log "non-trivial suite (min_move=0.05)"
specs=(); i=0
for G in 25 50 100 150; do for s in 111 123 222; do
  C="$PY run_eval_cube.py --goal-offset $G --episodes 50 --eval-seed $s --min-move 0.05"
  specs+=("$((i % 8))|$L/flat_G${G}_s${s}.log|$C --mode flat --tag ntflat_G${G}_full_s${s}"); i=$((i+1))
  specs+=("$((i % 8))|$L/hier_G${G}_s${s}.log|$C --mode hier --hl $HL --tag nthier_G${G}_full_s${s}"); i=$((i+1))
  specs+=("$((i % 8))|$L/phi_G${G}_s${s}.log|$C --mode hier --hl $HL --phi $R/phi/phi_r0/phi.pt --tag nthierPhi_G${G}_full_s${s}"); i=$((i+1))
  specs+=("$((i % 8))|$L/phiexp_G${G}_s${s}.log|$C --mode hier --hl $HL --phi $R/phi/phiExp_n100k/phi.pt --tag nthierPhiExp100k_G${G}_full_s${s}"); i=$((i+1))
done; done
run_all "${specs[@]}"
log "NT_DONE"
