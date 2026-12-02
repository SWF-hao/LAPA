#!/bin/bash
# PointMaze v2 (render mode $1, default follow): wait for the 40 shards (40 x 50 episodes) in data/maze/raw_$MODE, archive the v1 (global-view)
# dataset/world model/runs under *_v1global, merge into data/pointmaze/pointmaze.h5, train LeWM 60k steps on held GPU 7,
# then restart the PointMaze study runner (its first jobs are recal_bn, action stats, caches, high levels, ...).
MODE=${1:-follow}
W=${LAPA_ROOT:?set LAPA_ROOT}
PY=$W/envs/ail/bin/python
RAW=$W/data/maze/raw_$MODE
LOG=$W/logs/maze_collect/raw_$MODE
echo "$(date -u +%T) waiting for 40 shards ($MODE)"
while :; do
  n=$(cat $LOG/shard_*.log 2>/dev/null | grep -c COLLECT_DONE)
  [ "$n" -ge 40 ] && break
  for f in $(grep -l "Traceback" $LOG/shard_*.log 2>/dev/null); do
    grep -q COLLECT_DONE $f || { echo "COLLECT_FAILED $f"; exit 1; }
  done
  sleep 30
done
echo "$(date -u +%T) collected; waiting for logs/maze_pilot/GO_$MODE (set after reviewing the pilot)"
while [ ! -f $W/logs/maze_pilot/GO_$MODE ]; do
  [ -f $W/logs/maze_pilot/STOP_$MODE ] && { echo "STOPPED by pilot review"; exit 0; }
  sleep 30
done
echo "$(date -u +%T) archive v1"
cd $W
[ -d data/pointmaze_v1global ] || { mkdir -p data/pointmaze_v1global && mv data/pointmaze/* data/pointmaze_v1global/; }
[ -d runs/pointmaze_v1global ] || { [ -d runs/pointmaze ] && mv runs/pointmaze runs/pointmaze_v1global; }
mkdir -p data/pointmaze runs/pointmaze
[ -f logs/lewm/pointmaze.log ] && mv logs/lewm/pointmaze.log logs/lewm/pointmaze_v1global.log
echo "$(date -u +%T) merge"
$PY src/scene/merge_h5.py --out data/pointmaze/pointmaze.h5 --rm --copy-chunks $RAW/shard_*.h5 > logs/maze_collect/merge_$MODE.log 2>&1 || { echo MERGE_FAILED; exit 1; }
grep -q MERGE_DONE logs/maze_collect/merge_$MODE.log || { echo MERGE_FAILED; exit 1; }
tail -1 logs/maze_collect/merge_$MODE.log
while [ -f logs/hold_gpus ]; do sleep 30; done           # another training (the pilot) holds GPUs
echo "7" > logs/hold_gpus
(setsid nohup bash src/hold_gpus.sh > /dev/null 2>&1 < /dev/null &)
sleep 40
echo "$(date -u +%T) train LeWM"
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=8 $PY src/scene/train_lewm.py --h5 data/pointmaze/pointmaze.h5 \
  --out data/pointmaze/hf_pointmaze --action-dim 2 --steps 60000 > logs/lewm/pointmaze.log 2>&1
rc=$?
rm -f logs/hold_gpus
bash src/resume_gpus.sh 7
echo "$(date -u +%T) train rc=$rc"
grep VAL logs/lewm/pointmaze.log | tail -3
[ $rc -eq 0 ] || exit 1
echo "$(date -u +%T) restart study runner"
cd src/pusht
# keep the archived v1 runner logs; park any later runner state next to them instead of deleting
[ -d $W/logs/dag_icml_pointmaze ] && mv $W/logs/dag_icml_pointmaze $W/logs/dag_icml_pointmaze_old_$(date -u +%m%d%H%M)
mkdir -p $W/logs/dag_icml_pointmaze
echo 3 > $W/logs/dag_icml_pointmaze/per_gpu
(setsid nohup python3 dag.py ../../logs/plan_icml_pointmaze.json > $W/logs/dag_icml_pointmaze/runner.out 2>&1 < /dev/null &)
echo "$(date -u +%T) AFTER_COLLECT_V2_DONE"
