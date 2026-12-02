#!/bin/bash
# Official HWM hierarchical MPC on Diverse Maze, re-run with the level-1 location prober loaded so that the
# low-level plan positions (pred_locations) are decoded correctly (needed for failure attribution).
export MUJOCO_PY_MUJOCO_PATH=${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}/bin:/usr/lib/nvidia
export D4RL_SUPPRESS_IMPORT_ERROR=1
cd ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm
echo "$(date -Is) start" >> ${LAPA_ROOT:?set LAPA_ROOT}/logs/maze/hmpc_l1probe.status
CUDA_VISIBLE_DEVICES=3 ${LAPA_ROOT:?set LAPA_ROOT}/envs/hwm/bin/python train.py --config configs/diverse_maze/icml/large_diverse_25maps_l2_local.yaml --values eval_only=true load_l1_only=false load_checkpoint_path=${LAPA_ROOT:?set LAPA_ROOT}/runs/maze/hmpc_l1probe/ckpt/load_from_l1248-seed248_epoch=5_sample_step=10789632.ckpt eval_cfg.probing.load_prober=true eval_cfg.probing.load_prober_l2=true output_root=${LAPA_ROOT:?set LAPA_ROOT}/runs/maze/hmpc_l1probe > ${LAPA_ROOT:?set LAPA_ROOT}/logs/maze/hmpc_l1probe.log 2>&1
echo "$(date -Is) HMPC_L1PROBE_DONE rc=$?" >> ${LAPA_ROOT:?set LAPA_ROOT}/logs/maze/hmpc_l1probe.status
