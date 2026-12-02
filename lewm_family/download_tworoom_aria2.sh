#!/bin/bash
cd ${LAPA_ROOT:?set LAPA_ROOT}/data/tworoom/raw
aria2c -x 16 -s 16 -k 20M -c --auto-file-renaming=false -o tworoom.tar.zst https://hf-mirror.com/datasets/quentinll/lewm-tworooms/resolve/main/tworoom.tar.zst > ${LAPA_ROOT:?set LAPA_ROOT}/logs/aria2_tworoom.log 2>&1 || { echo DL_FAILED >> ${LAPA_ROOT:?set LAPA_ROOT}/logs/aria2_tworoom.log; exit 1; }
tar -I zstd -xf tworoom.tar.zst && echo EXTRACT_OK >> ${LAPA_ROOT:?set LAPA_ROOT}/logs/aria2_tworoom.log
ls -la >> ${LAPA_ROOT:?set LAPA_ROOT}/logs/aria2_tworoom.log
echo DL_TWOROOM_DONE >> ${LAPA_ROOT:?set LAPA_ROOT}/logs/aria2_tworoom.log
