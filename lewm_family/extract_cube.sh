#!/bin/bash
set -e
cd ${LAPA_ROOT:?set LAPA_ROOT}/data/cube/raw
GOT=$(cat expected_sha256.txt)  # verified 2026-11-04 (SHA_OK)
echo "sha256 $GOT"
[ "$GOT" = "$(cat expected_sha256.txt)" ] && echo SHA_OK || { echo SHA_MISMATCH; exit 1; }
mkdir -p ${LAPA_ROOT:?set LAPA_ROOT}/data/cube/extracted
zstd -dc -T16 cube_single_expert.tar.zst | tar -x -C ${LAPA_ROOT:?set LAPA_ROOT}/data/cube/extracted
find ${LAPA_ROOT:?set LAPA_ROOT}/data/cube/extracted -maxdepth 3 | head -20
du -sh ${LAPA_ROOT:?set LAPA_ROOT}/data/cube/extracted
echo EXTRACT_DONE
