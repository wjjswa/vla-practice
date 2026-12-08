#!/usr/bin/env bash
#SBATCH --job-name=vla-prefetch
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/prefetch-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/environment.sh
python -m vla_lab prepare
python -m vla_lab prefetch
