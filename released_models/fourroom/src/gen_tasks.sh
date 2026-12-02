#!/bin/bash
# Generate fresh FourRoom tasks with the official generator (deterministic expert, 1 active distractor).
# Usage: gen_tasks.sh <set> <cross> <goal> <shard> <seed>; keeps only the d1 file as tasks/<set>/shard_<shard>.pt
source ${LAPA_RELEASED_ROOT:?set LAPA_RELEASED_ROOT}/env.sh
set -e
S=$1; C=$2; G=$3; K=$4; SEED=$5
D=$AIL/tasks/$S/tmp_$K; mkdir -p $D
cd $REPO/h_jepa
$PY scripts/generate_fourroom_eval_tasks.py --data-config-path ../scripts/data/config/fourroom_tp35_d0to5.yaml \
  --output-dir $D --output-stem s --cross-n-rooms $C --max-steps $G --num-episodes 25 --seed $SEED --max-attempts 20000 > $D/gen.log 2>&1
mv $D/s_cross${C}_goal${G}_n25_d1.pt $AIL/tasks/$S/shard_$(printf %02d $K).pt
rm -rf $D
echo "GEN_DONE $S $K"
