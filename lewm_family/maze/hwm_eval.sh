#!/bin/bash
set -u
export MUJOCO_PY_MUJOCO_PATH=${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}/bin:/usr/lib/nvidia
export D4RL_SUPPRESS_IMPORT_ERROR=1
E=${LAPA_ROOT:?set LAPA_ROOT}/envs/hwm/bin/python
L=${LAPA_ROOT:?set LAPA_ROOT}/logs/maze
mkdir -p $L
echo "$(date -Is) waiting for 25maps images.npy" >> $L/hwm_eval.log
while [ ! -f ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm_envs/diverse_maze/datasets/maze2d_large_diverse_25maps/images.npy ]; do sleep 60; done
echo "$(date -Is) start official evals" >> $L/hwm_eval.log
cd ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm
CUDA_VISIBLE_DEVICES=6 $E train.py --config configs/diverse_maze/icml/large_diverse_25maps_l2_local.yaml --values eval_only=true load_l1_only=false load_checkpoint_path=${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm/pretrained/load_from_l1248-seed248_epoch=5_sample_step=10789632.ckpt > $L/hwm_l2_eval.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=7 $E train.py --config configs/diverse_maze/icml/large_diverse_25maps_local.yaml --values eval_only=true load_checkpoint_path=${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm/pretrained/3-9-1-seed248_epoch=3_sample_step=15465472.ckpt > $L/pldm_flat_eval.log 2>&1 &
P2=$!
wait $P1 $P2
echo "$(date -Is) HWM_EVAL_DONE" >> $L/hwm_eval.log
