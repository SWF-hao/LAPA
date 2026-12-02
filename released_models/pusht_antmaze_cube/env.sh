export GS=${LAPA_RELEASED_ROOT:?set LAPA_RELEASED_ROOT}
export ROOT=$GS
export AIL=$GS
export REPO=$GS/H-JEPA
export HJEPA_HOME=$GS/home
export PY=${PY:-python}
export PYTHONPATH="$REPO:$REPO/h_jepa:$GS/src"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES:-0}
