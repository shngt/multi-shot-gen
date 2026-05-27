#!/bin/bash
# Remote launcher for the 81-frame comparison (run on a GH200 dev node).
cd /scratch/09030/shngt/multi-shot-video
rm -f compare_frames.log compare_frames.done
echo "host=$(hostname) start=$(date -Is)" > compare_frames.log
/home1/09030/shngt/work/miniconda3/envs/cfg/bin/python -u compare_frames.py >> compare_frames.log 2>&1
echo "EXIT=$?" > compare_frames.done
echo "end=$(date -Is)" >> compare_frames.log
