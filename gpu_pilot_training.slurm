#!/bin/bash
#SBATCH --job-name=tem_gpu_pilot
#SBATCH --account=cbrown
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/gpu_pilot_%j.out
#SBATCH --error=logs/gpu_pilot_%j.err

set -euo pipefail

cd "$HOME/tem-segmentation-multidomain-gpu"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHON="$HOME/.conda/envs/tem-gpu/bin/python"

echo "===== GPU PILOT TRAINING ====="
date
hostname
nvidia-smi

echo "===== ORIGINAL CHECKPOINT VERIFICATION ====="

CHECKPOINT="experiments/gpu_100_epochs_checkpoint/artifacts/best_model.pt"

echo "9cc32a686193ac69a00effff8743f0e46439c1da57a5445db3386ea888dfb14d  $CHECKPOINT" | sha256sum -c -

echo "===== STARTING TWO-EPOCH GPU PILOT ====="

"$PYTHON" -u src/train_multidomain.py \
    --mode pilot \
    --device cuda \
    --epochs 2 \
    --learning-rate 0.0001 \
    --training-domain multidomain

echo "===== GPU PILOT TRAINING COMPLETED ====="

echo "===== TESTING CHECKPOINT RELOADING ====="

"$PYTHON" -u src/train_multidomain.py \
    --mode pilot \
    --device cuda \
    --epochs 2 \
    --learning-rate 0.0001 \
    --training-domain multidomain \
    --resume

echo "===== CHECKPOINT RELOADING COMPLETED ====="

echo "===== FINAL ORIGINAL CHECKPOINT VERIFICATION ====="

echo "9cc32a686193ac69a00effff8743f0e46439c1da57a5445db3386ea888dfb14d  $CHECKPOINT" | sha256sum -c -

echo "===== ALL GPU PILOT CHECKS PASSED ====="
date
