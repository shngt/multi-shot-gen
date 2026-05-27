#!/bin/bash
#SBATCH -J wan_cmp
#SBATCH -o /scratch/09030/shngt/multi-shot-video/cmp_%j.out
#SBATCH -e /scratch/09030/shngt/multi-shot-video/cmp_%j.out
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A ASC25062

cd /scratch/09030/shngt/multi-shot-video
echo "host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/home1/09030/shngt/work/miniconda3/envs/cfg/bin/python -u compare_frames.py
echo "end=$(date -Is)"
