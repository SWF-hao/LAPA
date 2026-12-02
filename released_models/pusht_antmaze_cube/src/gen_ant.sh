#!/bin/bash
# server C: AntMaze tasks from the released expert-grid generator (start/goal cells 3 apart, reached by the OGBench expert)
source ${LAPA_RELEASED_ROOT:?set LAPA_RELEASED_ROOT}/env.sh
set -u
L=$GS/logs/prep.log
OFF=$REPO/h_jepa/assets/eval_trajs
cd $REPO/h_jepa
mkdir -p $GS/tasks/ant
if [ ! -f $GS/tasks/ant/E/shard_03.pt ]; then
  $PY -u $GS/src/run_jaxcompat.py scripts/generate_maze_expert_grid_eval_tasks.py --config-name ant_flat --output-path $GS/tasks/ant/E_all.pt \
    --d-low 3 --d-high 3 --num-episodes 110 --rollout-budget 125 --seed 1000 >> $GS/logs/gen_ant_E.log 2>&1
  $PY -u $GS/src/split_tasks.py $GS/tasks/ant/E_all.pt $GS/tasks/ant/E 25 --max-shards 4 >> $L 2>&1
fi
if [ ! -f $GS/tasks/ant/P/shard_23.pt ]; then
  $PY -u $GS/src/run_jaxcompat.py scripts/generate_maze_expert_grid_eval_tasks.py --config-name ant_flat --output-path $GS/tasks/ant/P_all.pt \
    --d-low 3 --d-high 3 --num-episodes 600 --rollout-budget 125 --seed 2000 >> $GS/logs/gen_ant_P.log 2>&1
  $PY -u $GS/src/split_tasks.py $GS/tasks/ant/P_all.pt $GS/tasks/ant/P 25 >> $L 2>&1
fi
echo "$(date -u +%H:%M:%S) ANT_TASKS_DONE" >> $L
