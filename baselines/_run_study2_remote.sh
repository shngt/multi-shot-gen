#!/bin/bash
# Full Study 2 matrix (resumable: skips drift case already done) on a GPU dev node.
cd /scratch/09030/shngt/multi-shot-video/baselines
rm -f study2_full.done
echo "host=$(hostname) start=$(date -Is)" > study2_full.log
nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader >> study2_full.log
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home1/09030/shngt/work/miniconda3/envs/cfg/bin/python -u run_matrix.py \
    --config configs/matrix_study2.yaml \
    --run-id wan2.2_t2v-A14B_study2 \
    --yes >> study2_full.log 2>&1
echo "EXIT=$?" > study2_full.done
echo "end=$(date -Is)" >> study2_full.log
