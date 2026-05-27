#!/usr/bin/env bash
# Thin wrapper around Wan2.2/generate.py that knows where the local weights live
# and applies sensible memory-saving defaults per variant.
#
# Usage:
#   ./run_inference.sh ti2v   "a prompt here"  [extra generate.py args...]
#   ./run_inference.sh t2v    "a prompt here"  [extra args...]
#   ./run_inference.sh i2v    "a prompt here"  --image path/to/image.jpg [extra args...]
#
# Examples:
#   ./run_inference.sh ti2v "Two cats boxing on a spotlit stage."
#   ./run_inference.sh t2v  "A cinematic shot of a dragon flying over mountains."
#   ./run_inference.sh i2v  "The cat starts surfing." --image Wan2.2/examples/i2v_input.JPG
#
# Multi-GPU (T2V/I2V-A14B need ~80GB single-GPU; with 8 GPUs use torchrun directly):
#   torchrun --nproc_per_node=8 Wan2.2/generate.py --task t2v-A14B --size 1280*720 \
#       --ckpt_dir $WEIGHTS/Wan2.2-T2V-A14B --dit_fsdp --t5_fsdp --ulysses_size 8 \
#       --prompt "..."
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$HERE/Wan2.2"
WEIGHTS="$REPO/weights"

if [[ $# -lt 1 ]]; then
    sed -n '2,18p' "$0"
    exit 1
fi

variant="$1"; shift
prompt="${1:-}"; [[ $# -gt 0 ]] && shift || true

mkdir -p "$HERE/outputs"
stamp="$(date +%Y%m%d_%H%M%S)"

case "$variant" in
    ti2v|ti2v-5B)
        # 24GB-friendly: offload model + dtype convert + T5 on CPU
        save="$HERE/outputs/ti2v_${stamp}.mp4"
        exec python "$REPO/generate.py" \
            --task ti2v-5B \
            --size '1280*704' \
            --ckpt_dir "$WEIGHTS/Wan2.2-TI2V-5B" \
            --offload_model True \
            --convert_model_dtype \
            --t5_cpu \
            --save_file "$save" \
            --prompt "$prompt" \
            "$@"
        ;;
    t2v|t2v-A14B)
        save="$HERE/outputs/t2v_${stamp}.mp4"
        exec python "$REPO/generate.py" \
            --task t2v-A14B \
            --size '1280*720' \
            --ckpt_dir "$WEIGHTS/Wan2.2-T2V-A14B" \
            --offload_model True \
            --convert_model_dtype \
            --t5_cpu \
            --save_file "$save" \
            --prompt "$prompt" \
            "$@"
        ;;
    i2v|i2v-A14B)
        save="$HERE/outputs/i2v_${stamp}.mp4"
        # Need --image; pass it through via "$@"
        exec python "$REPO/generate.py" \
            --task i2v-A14B \
            --size '1280*720' \
            --ckpt_dir "$WEIGHTS/Wan2.2-I2V-A14B" \
            --offload_model True \
            --convert_model_dtype \
            --t5_cpu \
            --save_file "$save" \
            --prompt "$prompt" \
            "$@"
        ;;
    *)
        echo "Unknown variant '$variant'. Use one of: ti2v | t2v | i2v" >&2
        exit 2
        ;;
esac
