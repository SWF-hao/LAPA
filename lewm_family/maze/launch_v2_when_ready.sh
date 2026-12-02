#!/bin/bash
# Start the full PointMaze v2 collection (40 shards x 50 episodes = 2000; the first 50 episodes of each v1 shard) once the pilot's own collection
# is finished (CPU), then run after_collect_v2.sh, which waits for the GO file from the pilot review.
MODE=${1:-follow}
W=${LAPA_ROOT:?set LAPA_ROOT}
while ! grep -q " merge" $W/logs/maze_pilot/pilot.log; do
  grep -q COLLECT_FAILED $W/logs/maze_pilot/pilot.log && { echo "pilot collection failed"; exit 1; }
  sleep 30
done
bash $W/src/maze/launch_collect.sh 40 50 501 medium $MODE $W/data/maze/raw_$MODE
bash $W/src/maze/after_collect_v2.sh $MODE
