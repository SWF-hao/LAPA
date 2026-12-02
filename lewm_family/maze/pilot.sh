#!/bin/bash
# PointMaze observation pilot: identical trajectories (same seeds) under three renderers (global / bigball / follow),
# a short LeWM training on each (GPUs 5-7 held), BatchNorm recalibration, then world-model checks only:
# latent geometry and flat CEM on TRAINING-split tasks (no held-out task, no method comparison).
W=${LAPA_ROOT:?set LAPA_ROOT}
PY=$W/envs/ail/bin/python
P=$W/data/maze_pilot
L=$W/logs/maze_pilot
STEPS=${STEPS:-15000}
VARS=(global bigball follow)
GPUS=(5 6 7)
mkdir -p $P $L
echo "$(date -u +%T) collect"
for v in ${VARS[@]}; do bash $W/src/maze/launch_collect.sh 10 30 501 medium $v $P/$v > /dev/null; done
while :; do
  n=$(cat $W/logs/maze_collect/{global,bigball,follow}/shard_*.log 2>/dev/null | grep -c COLLECT_DONE)
  [ "$n" -ge 30 ] && break
  for f in $(grep -l "Traceback" $W/logs/maze_collect/{global,bigball,follow}/shard_*.log 2>/dev/null); do
    grep -q COLLECT_DONE $f || { echo "COLLECT_FAILED $f"; exit 1; }
  done
  sleep 20
done
echo "$(date -u +%T) merge"
for v in ${VARS[@]}; do $PY $W/src/scene/merge_h5.py --out $P/$v/pm.h5 --rm --copy-chunks $P/$v/shard_*.h5 > $L/merge_$v.log 2>&1 & done
wait
for v in ${VARS[@]}; do grep -q MERGE_DONE $L/merge_$v.log || { echo "MERGE_FAILED $v"; tail -3 $L/merge_$v.log; exit 1; }; done
df -B1G "$W" | tail -1
echo "5 6 7" > $W/logs/hold_gpus
(setsid nohup bash $W/src/hold_gpus.sh > /dev/null 2>&1 < /dev/null &)
sleep 40
echo "$(date -u +%T) train $STEPS steps"
for i in 0 1 2; do
  v=${VARS[$i]}; g=${GPUS[$i]}
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 $PY $W/src/scene/train_lewm.py --h5 $P/$v/pm.h5 --out $P/$v/hf \
    --action-dim 2 --steps $STEPS --val-every 5000 --workers 8 > $L/train_$v.log 2>&1 &
done
wait
rm -f $W/logs/hold_gpus
bash $W/src/resume_gpus.sh 5 6 7
echo "$(date -u +%T) recal"
for i in 0 1 2; do
  v=${VARS[$i]}; g=${GPUS[$i]}
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY $W/src/maze/recal_bn.py --h5 $P/$v/pm.h5 --ckpt $P/$v/hf --batches 300 \
    > $L/recal_$v.log 2>&1 &
done
wait
echo "$(date -u +%T) checks"
cd $W/src/pusht
for i in 0 1 2; do
  v=${VARS[$i]}; g=${GPUS[$i]}
  ENVV="AIL_DOMAIN=pointmaze MUJOCO_GL=egl OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$g AIL_HDF5=$P/$v/pm.h5 AIL_HF_DIR=$P/$v/hf"
  env $ENVV $PY ../maze/latent_geom.py observation $P/$v/hf > $L/geom_$v.log 2>&1 &
  for G in 25 50; do
    env $ENVV $PY run_eval_pointmaze.py --mode flat --goal-offset $G --episodes 20 --split train --nontrivial \
      --wm-dir $P/$v/hf --tag pilot_${v}_flat_G${G}_train > $L/flat_${v}_G$G.log 2>&1 &
  done
done
wait
echo "$(date -u +%T) PILOT_DONE"
