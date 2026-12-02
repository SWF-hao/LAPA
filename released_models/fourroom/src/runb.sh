#!/bin/bash
# runb.sh <gpu> <log> <args to ail_run_b.py...>
source ${LAPA_RELEASED_ROOT:?set LAPA_RELEASED_ROOT}/env.sh
G=$1; L=$2; shift 2
cd $REPO/h_jepa
CUDA_VISIBLE_DEVICES=$G $PY -u $AIL/src/ail_run_b.py "$@" > $L 2>&1
