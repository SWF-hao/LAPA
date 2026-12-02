#!/bin/bash
set -ex
W=${LAPA_ROOT:?set LAPA_ROOT}
E=$W/envs/hwm
date
conda create -y -p $E --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main python=3.9
echo CONDA_OK
P=$E/bin/python
$P -m pip install -q --upgrade "pip<24.1"
$P -m pip install -q -r $W/external/HWM_PLDM/requirements.txt
echo REQ_OK
$P -m pip install -q huggingface_hub==0.26.5
cd $W/external/HWM_PLDM && $P -m pip install -q -e .
echo EDITABLE_OK
export MUJOCO_PY_MUJOCO_PATH=${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}/bin:/usr/lib/nvidia
export D4RL_SUPPRESS_IMPORT_ERROR=1
$P -c "import mujoco_py; print(\"MUJOCO_PY_OK\", mujoco_py.__file__)"
$P -c "import d4rl, torch; print(\"D4RL_OK\", torch.__version__, torch.cuda.is_available())"
date
echo SETUP_DONE
