#!/bin/bash
# Launch N detached Scene collection shards (EGL rendering spread over the 8 GPUs).
W=${LAPA_ROOT:?set LAPA_ROOT}
N=${1:-40}; EPS=${2:-125}; STEPS=${3:-301}; ENV=${4:-swm/OGBScene-v0}; ETYPE=${5:-scene}; NAME=${6:-scene}
mkdir -p $W/data/$NAME/raw $W/logs/${NAME}_collect
cd $W
for i in $(seq 0 $((N-1))); do
  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$((i%8)) OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  setsid nohup $W/envs/ail/bin/python $W/src/scene/collect_scene.py --out $W/data/$NAME/raw/shard_$(printf %02d $i).h5 \
    --episodes $EPS --steps $STEPS --seed $((100000*(i+1))) --env $ENV --env-type $ETYPE \
    > $W/logs/${NAME}_collect/shard_$i.log 2>&1 < /dev/null &
done
echo launched $N
