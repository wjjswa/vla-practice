#!/usr/bin/env bash
#SBATCH --job-name=vla-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/environment.sh
run="outputs/smoke/${SLURM_JOB_ID}"
python -m vla_lab doctor --gpu --output "$run/doctor.json"
python -m vla_lab train --manifest data/manifests/demos-10.json --output "$run/train" --steps 5 --batch-size 2
python -m vla_lab evaluate --checkpoint "$run/train/checkpoints/last/pretrained_model" --output "$run/eval" --episodes 1 --task-ids 0
python -m vla_lab report --root "$run/eval" --output "$run/report"
