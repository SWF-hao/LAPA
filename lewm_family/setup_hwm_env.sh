#!/bin/bash
set -x
W=${LAPA_ROOT:?set LAPA_ROOT}
source "$(conda info --base)/etc/profile.d/conda.sh"
date
df -h / | tail -1
DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libosmesa6-dev libgl1-mesa-dev libglew-dev patchelf libglfw3 >/dev/null && echo APT_OK
df -h / | tail -1
conda create -y -p $W/envs/hwm python=3.9 && echo CONDA_OK
conda activate $W/envs/hwm
python -m pip install -q --upgrade "pip<24.1" && echo PIP_UP
python -m pip install -q -r $W/external/HWM_PLDM/requirements.txt && echo REQ_OK
python -m pip install -q huggingface_hub==0.26.5 && echo HFHUB_OK
cd $W/external/HWM_PLDM && python -m pip install -q -e . && echo EDITABLE_OK
export MUJOCO_PY_MUJOCO_PATH=${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}/bin:/usr/lib/nvidia
export D4RL_SUPPRESS_IMPORT_ERROR=1
python -c "import mujoco_py; print(\"MUJOCO_PY_OK\", mujoco_py.__file__)"
python -c "import d4rl, torch; print(\"D4RL_OK\", torch.__version__, torch.cuda.is_available())"
date
echo SETUP_DONE
