#!/bin/bash
# Runs the 13 experiments with identical settings, the feature fusion and Grad-CAM.
# Usage:  bash run_all.sh            (add e.g. --epochs 30 --batch_size 32 to change)
set -e
python src/train.py --model scratch "$@"
for m in efficientnetv2 mobilenetv4 convnextv2 senet; do
  for s in fe partial full; do
    python src/train.py --model $m --strategy $s "$@"
  done
done
python src/summarize.py --runs results/runs
python src/fusion.py "$@"
python src/summarize.py --runs results/runs
python src/gradcam.py
