#!/bin/bash
# Study 2 matrix as a batch job (resumable: re-submit to continue; --only <group> via args).
# Submit from a login node:  sbatch run_matrix_study2.sbatch [--only <group>]
#SBATCH -J wan_study2
#SBATCH -o /scratch/09030/shngt/multi-shot-video/baselines/study2_%j.out
#SBATCH -e /scratch/09030/shngt/multi-shot-video/baselines/study2_%j.out
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A ASC25062

cd /scratch/09030/shngt/multi-shot-video/baselines
echo "host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home1/09030/shngt/work/miniconda3/envs/cfg/bin/python -u run_matrix.py \
    --config configs/matrix_study2.yaml \
    --run-id wan2.2_t2v-A14B_study2 \
    --yes "$@"
echo "end=$(date -Is)"
