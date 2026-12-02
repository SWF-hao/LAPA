#!/bin/bash
# Launch N detached PointMaze collection shards (EGL rendering spread over the 8 GPUs); merge with src/scene/merge_h5.py.
W=${LAPA_ROOT:?set LAPA_ROOT}
N=${1:-40}; EPS=${2:-75}; STEPS=${3:-501}; MAZE=${4:-medium}; RENDER=${5:-global}; OUT=${6:-$W/data/maze/raw}
LOG=$W/logs/maze_collect/$(basename $OUT)
mkdir -p $OUT $LOG
cd $W/src/maze
for i in $(seq 0 $((N-1))); do
  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$((i%8)) OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  setsid nohup $W/envs/ail/bin/python $W/src/maze/collect_maze.py --out $OUT/shard_$(printf %02d $i).h5 \
    --episodes $EPS --steps $STEPS --seed $((100000*(i+1))) --maze $MAZE --render $RENDER \
    > $LOG/shard_$i.log 2>&1 < /dev/null &
done
echo launched $N
