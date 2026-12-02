#!/bin/bash
set -ex
W=${LAPA_ROOT:?set LAPA_ROOT}
E=$W/envs/hwm
P=$E/bin/python
IDX="-i https://mirrors.ivolces.com/pypi/simple/ --trusted-host mirrors.ivolces.com --progress-bar off --timeout 60 --retries 5"
$P -m pip install $IDX "pip<24.1"
$P -m pip install $IDX torch==2.5.1 torchvision==0.20.1
echo TORCH_OK
$P -m pip install $IDX -r $W/external/HWM_PLDM/requirements.txt
echo REQ_OK
$P -m pip install $IDX huggingface_hub==0.26.5
cd $W/external/HWM_PLDM && $P -m pip install $IDX -e .
echo EDITABLE_OK
export MUJOCO_PY_MUJOCO_PATH=${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:${MUJOCO_DIR:-$HOME/.mujoco/mujoco210}/bin:/usr/lib/nvidia
export D4RL_SUPPRESS_IMPORT_ERROR=1
$P -c "import mujoco_py; print(\"MUJOCO_PY_OK\", mujoco_py.__file__)"
$P -c "import d4rl, torch; print(\"D4RL_OK\", torch.__version__, torch.cuda.is_available())"
echo SETUP_DONE
