#!/bin/bash
# Full baseline matrix as a batch job (resumable: re-submit to continue).
# Submit from a LOGIN node:  sbatch baselines/run_matrix.sbatch [--only <group>]
#SBATCH -J wan_matrix
#SBATCH -o /scratch/09030/shngt/multi-shot-video/baselines/matrix_%j.out
#SBATCH -e /scratch/09030/shngt/multi-shot-video/baselines/matrix_%j.out
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 16:00:00
#SBATCH -A ASC25062

cd /scratch/09030/shngt/multi-shot-video/baselines
echo "host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/home1/09030/shngt/work/miniconda3/envs/cfg/bin/python -u run_matrix.py --yes "$@"
echo "end=$(date -Is)"
