# Plan to finish the study (8–13 Dec 2026)

Goal: real LIBERO-Spatial success rates for SmolVLA fine-tuned on 10 / 25 / all demonstrations per task,
before the Telexistence technical interview (week of 14 Dec). Extra training seeds (43, 44) are out of scope;
they are the stated next step.

All commands run on Artemis from `/mnt/lustre/users/engdes/jw840/vla-data-lab` after `git pull`.

| Day | Step | Command | Done when |
|---|---|---|---|
| Tue 8 | 0. Update code | `git pull` (first time: see "Switching to this repo" below) | `git log` shows the plan commit |
| Tue 8 | 1. Speed test (300 steps) | `sbatch scripts/slurm-speedtest.sbatch` | Log prints estimated hours for 10k / 20k steps |
| Tue 8 | 2. Train all three arms in parallel | `sbatch scripts/slurm-train.sbatch` | `squeue -u jw840` shows array tasks 0, 1, 2 |
| Wed 9 | 3. Early check at 5k steps | `sbatch --export=ALL,VLA_COUNT=all,VLA_STEP=005000 scripts/slurm-early-eval.sbatch` | Success clearly above 0 on 50 rollouts |
| Thu 10 | 4. Full evaluation (9 jobs in parallel) | `sbatch scripts/slurm-evaluate.sbatch` | 9 folders in `outputs/eval/` with `evaluation.json` status `completed` |
| Fri 11 | 5. Report + failure review | `source scripts/environment.sh && python -m vla_lab report` | `outputs/report/results.md`; 10–20 failures annotated in a copy of `docs/failure-log-template.csv` |
| Sat 12 | 6. Optional: chunk-length test | `sbatch --export=ALL,VLA_COUNT=all,VLA_NSTEPS=5 scripts/slurm-chunk-eval.sbatch` | One extra result: 5 vs 10 actions executed per chunk |
| Sun 13 | 7. Interview answer | — | 2-minute answer + one-page summary with the real numbers |

## Decision points

- **After step 1:** if 20,000 steps is estimated at more than ~30 h, set `"steps": 10000` in `configs/study.json`
  **before** step 2 and keep it identical for all three arms. Changing the config changes `study_sha256`,
  so do it before any training starts.
- **If three A40s are not available at once:** `sbatch --array=0,2 scripts/slurm-train.sbatch` (10 vs all) first,
  then `--array=1` later.
- **After step 3:** if success is ~0%, stop and watch `outputs/eval-early/.../videos` before spending more GPU time.
  Check gripper open/close sign, camera order (external vs wrist), and whether the arm moves toward the bowl at all.
- **If training is not finished by Thursday:** evaluate the latest saved checkpoint (saved every 5,000 steps)
  and report the step count honestly.
- **If evaluation is slow:** run one evaluation seed per arm (`sbatch --array=0,3,6 scripts/slurm-evaluate.sbatch`).

## What changed for this plan

- `slurm-train.sbatch`: the three arms run in parallel (was one at a time) with a 36 h limit (was 12 h).
  Resubmitting still resumes from the last checkpoint.
- `slurm-evaluate.sbatch`: the nine evaluations run in parallel.
- New `slurm-speedtest.sbatch`, `slurm-early-eval.sbatch`, `slurm-chunk-eval.sbatch`.
- `vla_lab evaluate --n-action-steps N`: evaluation-time override of how many actions from each predicted
  chunk are executed (1 to the model's chunk size); the value is saved in `evaluation.json`.

## Switching to this repo on Artemis

The existing Artemis folder was copied there, not cloned. To make it a clone of this repo without losing
the downloaded data, outputs or environment (all ignored by git):

```bash
cd /mnt/lustre/users/engdes/jw840/vla-data-lab
git init -q 2>/dev/null; git remote remove origin 2>/dev/null
git remote add origin https://github.com/wjjswa/vla-practice.git
git fetch origin main && git checkout -f -B main origin/main
git log --oneline -3
```
