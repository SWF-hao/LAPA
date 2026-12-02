#!/bin/bash
# quick end-to-end checks of job types that have not run yet in the batched protocol (2 tasks / 20 steps)
A=${LAPA_RELEASED_ROOT:?set LAPA_RELEASED_ROOT}
source $A/env.sh
cd $REPO/h_jepa
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$G
echo "SMOKE gpu $G $(date -u +%T)"
rm -rf $A/runs_b/smoke
$PY -u $A/src/ail_run_b.py --tasks $A/tasks/E75/shard_00.pt --start 0 --end 2 --seed-model 42 --budget 40 --solver-seed 42 --solver-batch 5 \
  --out $A/runs_b/smoke/final --final $A/runs/models/h42/final_r1.json > $A/logs/b/smoke_final.log 2>&1
echo "SMOKE final rc=$? $(date -u +%T) $(grep RUN_DONE $A/logs/b/smoke_final.log)"
$PY -u eval.py --config-name fourroom_flat eval.num_eval=25 +eval.chunk_size=25 solver.batch_size=5 eval.eval_budget=40 \
  policy=$A/dl/fourroom_lewm/seed42/fourroom_lewm_object.ckpt load_eval_trajs_path=$A/tasks/E75/shard_00.pt \
  output.dir=$A/runs_b/smoke/flat solver.seed=42 > $A/logs/b/smoke_flat.log 2>&1
echo "SMOKE flat rc=$? $(date -u +%T)"; ls $A/runs_b/smoke/flat 2>/dev/null
