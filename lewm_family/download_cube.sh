#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
${LEWM_PY:-python} -c "
from huggingface_hub import hf_hub_download
for f in [\"config.json\", \"weights.pt\", \"README.md\"]:
    print(hf_hub_download(\"quentinll/lewm-cube\", f, local_dir=\"${LAPA_ROOT:?set LAPA_ROOT}/data/cube/hf_cube\"))
print(\"WEIGHTS_OK\", flush=True)
for f in [\"README.md\", \"cube_single_expert.tar.zst\"]:
    print(hf_hub_download(\"quentinll/lewm-cube\", f, repo_type=\"dataset\", local_dir=\"${LAPA_ROOT:?set LAPA_ROOT}/data/cube/raw\"))
print(\"DATA_OK\", flush=True)
"
echo DL_CUBE_DONE
