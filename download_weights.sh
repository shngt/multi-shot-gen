#!/usr/bin/env bash
# Sequentially download the three Wan2.2 weight bundles into ./Wan2.2/weights/.
# We disable hf_xet (it OOMs on login nodes) and cap concurrent workers low.
set -euo pipefail

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=120

cd "$(dirname "$0")/Wan2.2/weights"

download() {
    local repo="$1"
    local dest="$2"
    echo "=== $(date -Is) START $repo -> $dest ==="
    # --max-workers keeps memory bounded; resumes any .incomplete files automatically
    huggingface-cli download "$repo" --local-dir "./$dest" --max-workers 2
    echo "=== $(date -Is) DONE  $repo ==="
}

download Wan-AI/Wan2.2-TI2V-5B   Wan2.2-TI2V-5B
download Wan-AI/Wan2.2-T2V-A14B  Wan2.2-T2V-A14B
download Wan-AI/Wan2.2-I2V-A14B  Wan2.2-I2V-A14B

echo "ALL DONE $(date -Is)"
