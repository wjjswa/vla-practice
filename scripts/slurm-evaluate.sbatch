#!/usr/bin/env bash
#SBATCH --job-name=vla-evaluate
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-8%1
#SBATCH --output=logs/eval-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/environment.sh
counts=(10 25 all)
seeds=(1000 2000 3000)
index="${SLURM_ARRAY_TASK_ID:?}"
count="${counts[$((index / 3))]}"
seed="${seeds[$((index % 3))]}"
train_seed="${VLA_SEED:-42}"
python -m vla_lab evaluate --checkpoint "outputs/train/demos-$count-seed-$train_seed/checkpoints/last/pretrained_model" --output "outputs/eval/demos-$count-train-$train_seed-eval-$seed" --seed "$seed"
