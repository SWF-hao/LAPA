#!/bin/bash
set -ex
W=${LAPA_ROOT:?set LAPA_ROOT}
E=$W/envs/hwm
export MUJOCO_PY_MUJOCO_PATH=${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}/bin:/usr/lib/nvidia
export D4RL_SUPPRESS_IMPORT_ERROR=1
cd $W/external/HWM_PLDM
D=pldm_envs/diverse_maze/datasets
$E/bin/python $W/src/maze/render_maze_npy.py --data_path $D/maze2d_large_diverse_probe --workers 32
$E/bin/python $W/src/maze/render_maze_npy.py --data_path $D/maze2d_large_diverse_25maps --workers 48
ls -la $D/*/images.npy
echo RENDER_ALL_DONE
