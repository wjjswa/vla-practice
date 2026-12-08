#!/usr/bin/env bash
# Step 2 of docs/plan.md: sanity-check an intermediate checkpoint before the full evaluation.
# Usage: sbatch --export=ALL,VLA_COUNT=all,VLA_STEP=005000 scripts/slurm-early-eval.sbatch
#SBATCH --job-name=vla-early-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/early-eval-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/environment.sh
count="${VLA_COUNT:-all}"
step="${VLA_STEP:-005000}"
train_seed="${VLA_SEED:-42}"
checkpoint="outputs/train/demos-$count-seed-$train_seed/checkpoints/$step/pretrained_model"
output="outputs/eval-early/demos-$count-step-$step-eval-1000"
# 5 episodes x 10 tasks = 50 rollouts: enough to tell "learning" from "broken", not a final number.
python -m vla_lab evaluate --checkpoint "$checkpoint" --output "$output" --seed 1000 --episodes 5
python -m vla_lab report --root "$output" --output "$output/report"
cat "$output/report/results.md"
