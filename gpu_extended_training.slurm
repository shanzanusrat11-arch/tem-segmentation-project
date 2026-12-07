#!/bin/bash
#SBATCH --job-name=tem_full
#SBATCH --account=cbrown
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/full_%x_%j.out
#SBATCH --error=logs/full_%x_%j.err

set -euo pipefail

cd "$HOME/tem-segmentation-multidomain-gpu"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHON="$HOME/.conda/envs/tem-gpu/bin/python"

DOMAIN="${1:?Specify multidomain or emps-only}"
shift

case "$DOMAIN" in
    multidomain|emps-only)
        ;;
    *)
        echo "Invalid training domain: $DOMAIN"
        exit 1
        ;;
esac

echo "===== FULL GPU TRAINING ====="
echo "Training domain: $DOMAIN"
echo "Job ID: $SLURM_JOB_ID"
date
hostname
nvidia-smi

CHECKPOINT="experiments/gpu_100_epochs_checkpoint/artifacts/best_model.pt"

echo "===== ORIGINAL CHECKPOINT VERIFICATION ====="

echo "9cc32a686193ac69a00effff8743f0e46439c1da57a5445db3386ea888dfb14d  $CHECKPOINT" | sha256sum -c -

"$PYTHON" -u src/train_multidomain.py \
    --mode full \
    --device cuda \
    --epochs 100 \
    --learning-rate 0.0001 \
    --training-domain "$DOMAIN" \
    "$@"

echo "===== FINAL ORIGINAL CHECKPOINT VERIFICATION ====="

echo "9cc32a686193ac69a00effff8743f0e46439c1da57a5445db3386ea888dfb14d  $CHECKPOINT" | sha256sum -c -

echo "===== FULL GPU TRAINING COMPLETED ====="
date
