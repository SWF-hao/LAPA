#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
cd ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm && ${PY:-python} download_ckpt_from_hf.py --out-dir ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm/pretrained && echo CKPT_OK
cd ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM && ${PY:-python} pldm_envs/diverse_maze/data_generation/download_ds_from_hf.py --out-dir ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm_envs/diverse_maze/datasets && echo DS_OK
ls -la ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm/pretrained ${LAPA_ROOT:?set LAPA_ROOT}/external/HWM_PLDM/pldm_envs/diverse_maze/datasets/*
echo DL_DONE
