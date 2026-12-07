#!/bin/bash

#SBATCH --job-name=tem_dino_eval
#SBATCH --account=cbrown
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/dinov2_eval_%j.out
#SBATCH --error=logs/dinov2_eval_%j.err

set -euo pipefail

cd "$HOME/tem-segmentation-multidomain-gpu"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHON="$HOME/.conda/envs/tem-gpu/bin/python"

EXP="experiments/dinov2_segmentation"

MODE="${1:-pilot}"

case "$MODE" in
    pilot|full) ;;
    *) echo "Invalid evaluation mode"; exit 1 ;;
esac

echo "===== DINOV2 EVALUATION ====="
echo "Mode: $MODE"
date

test -s "$EXP/runs/full/summary.json"
test -s "$EXP/runs/full/best_model.pt"

sha256sum -c "$EXP/provenance/protected_checkpoints.sha256"

sha256sum -c "$EXP/provenance/pretrained_weights.sha256"

"$PYTHON" src/evaluate_dinov2.py --mode "$MODE"

sha256sum -c "$EXP/provenance/protected_checkpoints.sha256"

sha256sum -c "$EXP/provenance/pretrained_weights.sha256"

date

echo "===== DINOV2 GPU EVALUATION PASSED ====="
