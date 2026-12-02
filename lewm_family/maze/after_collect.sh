#!/bin/bash
# After the 40 PointMaze shards are written: merge them into data/pointmaze/pointmaze.h5, then train LeWM (official
# recipe, 60k steps, as for Scene) on GPU 7 while hold_gpus.sh pauses the planner processes there; resume them after.
W=${LAPA_ROOT:?set LAPA_ROOT}
PY=$W/envs/ail/bin/python
LOG=$W/logs/maze_collect/after_collect.log
exec >> $LOG 2>&1
echo "$(date) waiting for shards"
while [ "$(grep -l COLLECT_DONE $W/logs/maze_collect/shard_*.log 2>/dev/null | wc -l)" -lt 40 ]; do sleep 30; done
echo "$(date) merging"
mkdir -p $W/data/pointmaze $W/logs/lewm
$PY $W/src/scene/merge_h5.py --out $W/data/pointmaze/pointmaze.h5 --rm $W/data/maze/raw/shard_*.h5 > $W/logs/maze_collect/merge.log 2>&1
grep -q MERGE_DONE $W/logs/maze_collect/merge.log || { echo "$(date) MERGE FAILED"; exit 1; }
echo "$(date) merged; training LeWM on GPU 7"
echo "7" > $W/logs/hold_gpus
setsid nohup bash $W/src/hold_gpus.sh > $W/logs/hold_gpus.out 2>&1 < /dev/null &
sleep 40
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=8 $PY $W/src/scene/train_lewm.py --h5 $W/data/pointmaze/pointmaze.h5 \
  --out $W/data/pointmaze/hf_pointmaze --action-dim 2 --steps 60000 > $W/logs/lewm/pointmaze.log 2>&1
echo "$(date) LeWM finished rc=$?"
rm -f $W/logs/hold_gpus
sleep 35
bash $W/src/resume_gpus.sh 7
echo "$(date) AFTER_COLLECT_DONE"
