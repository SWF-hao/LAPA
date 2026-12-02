#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
${LEWM_PY:-python} -c "
from huggingface_hub import hf_hub_download
for f in [\"config.json\", \"weights.pt\", \"README.md\"]:
    print(hf_hub_download(\"quentinll/lewm-tworooms\", f, local_dir=\"${LAPA_ROOT:?set LAPA_ROOT}/data/tworoom/hf_tworoom\"))
print(\"WEIGHTS_OK\", flush=True)
for f in [\"README.md\", \"tworoom.tar.zst\"]:
    print(hf_hub_download(\"quentinll/lewm-tworooms\", f, repo_type=\"dataset\", local_dir=\"${LAPA_ROOT:?set LAPA_ROOT}/data/tworoom/raw\"))
print(\"DATA_OK\", flush=True)
"
cd ${LAPA_ROOT:?set LAPA_ROOT}/data/tworoom/raw && tar -I zstd -xf tworoom.tar.zst && echo EXTRACT_OK && ls -la ${LAPA_ROOT:?set LAPA_ROOT}/data/tworoom/raw
echo DL_TWOROOM_DONE
