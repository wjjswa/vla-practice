#!/usr/bin/env bash
#SBATCH --job-name=vla-data-study
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/train-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/environment.sh
counts=(10 25 all)
count="${counts[${SLURM_ARRAY_TASK_ID:?}]}"
seed="${VLA_SEED:-42}"
output="outputs/train/demos-$count-seed-$seed"
args=()
if test -f "$output/checkpoints/last/pretrained_model/train_config.json"; then
  args+=(--resume)
fi
python -m vla_lab train --manifest "data/manifests/demos-$count.json" --output "$output" --seed "$seed" "${args[@]}"
