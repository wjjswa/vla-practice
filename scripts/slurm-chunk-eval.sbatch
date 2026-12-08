#!/usr/bin/env bash
# Step 5 of docs/plan.md (optional): same trained checkpoint, fewer actions executed per chunk.
# Usage: sbatch --export=ALL,VLA_COUNT=all,VLA_NSTEPS=5 scripts/slurm-chunk-eval.sbatch
#SBATCH --job-name=vla-chunk-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/chunk-eval-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/environment.sh
count="${VLA_COUNT:-all}"
nsteps="${VLA_NSTEPS:-5}"
train_seed="${VLA_SEED:-42}"
python -m vla_lab evaluate \
  --checkpoint "outputs/train/demos-$count-seed-$train_seed/checkpoints/last/pretrained_model" \
  --output "outputs/eval-chunk/demos-$count-train-$train_seed-nsteps-$nsteps-eval-1000" \
  --seed 1000 --n-action-steps "$nsteps"
