#!/bin/bash
# PointMaze v2 with the enlarged-ball global view (chosen by the render pilot): collect 40 x 50 episodes (same seeds as v1/follow, so
# identical trajectories), then after_collect_v2.sh bigball (merge, 60k LeWM on GPU 7, restart the study runner). GO_bigball is set.
W=${LAPA_ROOT:?set LAPA_ROOT}
bash $W/src/maze/launch_collect.sh 40 50 501 medium bigball $W/data/maze/raw_bigball
bash $W/src/maze/after_collect_v2.sh bigball
