#!/bin/bash
cd /scratch/09030/shngt/multi-shot-video/baselines
rm -f study2_facing.done
echo "host=$(hostname) start=$(date -Is)" > study2_facing.log
nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader >> study2_facing.log
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home1/09030/shngt/work/miniconda3/envs/cfg/bin/python -u run_matrix.py \
    --config configs/matrix_study2_facing.yaml \
    --run-id wan2.2_t2v-A14B_study2 \
    --only facing --yes >> study2_facing.log 2>&1
echo "EXIT=$?" > study2_facing.done
echo "end=$(date -Is)" >> study2_facing.log
