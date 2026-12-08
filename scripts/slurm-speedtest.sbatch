#!/usr/bin/env bash
# Step 1 of docs/plan.md: measure seconds per training step before committing to 20k steps.
#SBATCH --job-name=vla-speedtest
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/speedtest-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/environment.sh
steps="${VLA_SPEED_STEPS:-300}"
output="outputs/speedtest/${SLURM_JOB_ID}"
python -m vla_lab train --manifest data/manifests/demos-10.json --output "$output" --steps "$steps"
python - "$output/run.json" "$steps" <<'PY'
import json, sys
run, steps = json.load(open(sys.argv[1])), int(sys.argv[2])
per_step = run["wall_seconds"] / steps          # includes model loading, so slightly pessimistic
print(f"seconds/step (incl. loading): {per_step:.3f}")
for target in (10000, 20000):
    print(f"estimated hours for {target} steps: {per_step * target / 3600:.1f}")
print(f"peak allocated GiB: {run['peak_cuda_allocated_bytes'] / 2**30:.2f}")
PY
