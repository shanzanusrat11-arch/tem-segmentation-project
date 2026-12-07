#!/bin/bash
#SBATCH --job-name=tem_dino_full
#SBATCH --account=cbrown
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=09:00:00
#SBATCH --output=logs/dinov2_%x_%j.out
#SBATCH --error=logs/dinov2_%x_%j.err

set -euo pipefail

cd "$HOME/tem-segmentation-multidomain-gpu"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHON="$HOME/.conda/envs/tem-gpu/bin/python"

EXP="experiments/dinov2_segmentation"

echo "===== DINOV2 FULL GPU TRAINING ====="

date
hostname
nvidia-smi

sha256sum -c "$EXP/provenance/protected_checkpoints.sha256"

sha256sum -c "$EXP/provenance/pretrained_weights.sha256"

"$PYTHON" -u src/train_dinov2.py \
    --epochs 100 \
    --learning-rate 0.0001 \
    --max-hours 8

sha256sum -c "$EXP/provenance/protected_checkpoints.sha256"

sha256sum -c "$EXP/provenance/pretrained_weights.sha256"

echo "===== DINOV2 FULL GPU TRAINING PASSED ====="

date
