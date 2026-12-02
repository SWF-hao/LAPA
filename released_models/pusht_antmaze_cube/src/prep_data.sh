#!/bin/bash
# server C: decompress datasets and generate held-out / practice tasks for Push-T and Cube (runs in background)
source ${LAPA_RELEASED_ROOT:?set LAPA_RELEASED_ROOT}/env.sh
set -u
L=$GS/logs/prep.log
H=$HJEPA_HOME
OFF=$REPO/h_jepa/assets/eval_trajs
cd $REPO/h_jepa
log(){ echo "$(date -u +%H:%M:%S) $*" >> $L; }
# ---- Push-T
until grep -q PUSHT_DL_DONE $GS/logs/dl_pusht.log; do sleep 30; done
if [ ! -f $H/pusht_expert_train.h5 ]; then log "unzstd pusht"; zstd -d -T16 -q $H/pusht_expert_train.h5.zst -o $H/pusht_expert_train.h5 && log "pusht unzstd done"; fi
mkdir -p $GS/tasks/pusht
if [ ! -f $GS/tasks/pusht/E/shard_03.pt ]; then
  $PY -u eval.py --config-name pusht_flat policy=random load_eval_trajs_path=null eval.goal_offset_steps=75 \
    eval.dataset_name=pusht_expert_val eval.num_eval=120 seed=1000 dump_eval_trajs_path=$GS/tasks/pusht/E_all.pt >> $GS/logs/gen_pusht_E.log 2>&1
  $PY -u $GS/src/split_tasks.py $GS/tasks/pusht/E_all.pt $GS/tasks/pusht/E 25 --skip-official $OFF/pusht/goal_offset_75_val.pt --max-shards 4 >> $L 2>&1
fi
if [ ! -f $GS/tasks/pusht/P/shard_47.pt ]; then
  $PY -u eval.py --config-name pusht_flat policy=random load_eval_trajs_path=null eval.goal_offset_steps=75 \
    eval.dataset_name=pusht_expert_train eval.num_eval=1200 seed=2000 dump_eval_trajs_path=$GS/tasks/pusht/P_all.pt >> $GS/logs/gen_pusht_P.log 2>&1
  $PY -u $GS/src/split_tasks.py $GS/tasks/pusht/P_all.pt $GS/tasks/pusht/P 25 >> $L 2>&1
fi
log "PUSHT_TASKS_DONE"
# ---- Cube
until grep -q CUBE_DL_DONE $GS/logs/dl_cube.log; do sleep 30; done
if [ ! -f $H/cube_single_expert_val.h5 ]; then
  log "extract cube"; tar -I "zstd -d -T16" -xf $H/cube_single_expert.tar.zst -C $H && log "cube extracted"
  (cd $REPO && $PY -u scripts/data/split_cube.py >> $L 2>&1) && log "cube split done"
fi
mkdir -p $GS/tasks/cube
if [ ! -f $GS/tasks/cube/E/shard_03.pt ]; then
  $PY -u scripts/generate_dataset_eval_trajs.py --config-name cube_flat --dataset-name cube_single_expert_val \
    --traj-sampling-mode cube_pickup_centered --goal-offset-steps 20 --eval-budget 50 --num-episodes 150 --seed 1000 \
    --output-path $GS/tasks/cube/E_all.pt >> $GS/logs/gen_cube_E.log 2>&1
  $PY -u $GS/src/split_tasks.py $GS/tasks/cube/E_all.pt $GS/tasks/cube/E 25 --skip-official $OFF/ogbench/goal_offset_20_pickup_val.pt --max-shards 4 >> $L 2>&1
fi
if [ ! -f $GS/tasks/cube/P/shard_71.pt ]; then
  $PY -u scripts/generate_dataset_eval_trajs.py --config-name cube_flat --dataset-name cube_single_expert_train \
    --traj-sampling-mode cube_pickup_centered --goal-offset-steps 20 --eval-budget 50 --num-episodes 1800 --seed 2000 \
    --output-path $GS/tasks/cube/P_all.pt >> $GS/logs/gen_cube_P.log 2>&1
  $PY -u $GS/src/split_tasks.py $GS/tasks/cube/P_all.pt $GS/tasks/cube/P 25 >> $L 2>&1
fi
log "CUBE_TASKS_DONE"
