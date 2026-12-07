#!/bin/bash
#SBATCH --account=cbrown
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/evaluation_%x_%j.out
#SBATCH --error=logs/evaluation_%x_%j.err

set -euo pipefail

cd "$HOME/tem-segmentation-multidomain-gpu"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHON="$HOME/.conda/envs/tem-gpu/bin/python"

MODE="${1:?Specify pilot or full}"

case "$MODE" in
    pilot|full) ;;
    *) echo "Invalid evaluation mode"; exit 1 ;;
esac

nvidia-smi

"$PYTHON" -u src/evaluate_multidomain.py --mode "$MODE"

echo "===== GPU EVALUATION JOB PASSED ====="
