#!/bin/bash
W=${LAPA_ROOT:?set LAPA_ROOT}
PY=${LEWM_PY:-python}
mkdir -p $W/data/libero/raw $W/logs/libero_convert
for i in $(seq 0 9); do
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$((i%8)) OMP_NUM_THREADS=1 \
  setsid nohup $PY $W/src/libero/convert_libero.py --task-idx $i --out $W/data/libero/raw/shard_$(printf %02d $i).h5 --noisy 2 \
    > $W/logs/libero_convert/task_$i.log 2>&1 < /dev/null &
done
echo launched
