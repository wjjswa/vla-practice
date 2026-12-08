# Verified first run — 16 November 2026

The project is installed at `/mnt/lustre/users/engdes/jw840/vla-data-lab` on Sussex Artemis and in the local `vla` workspace. Slurm job **11715882 completed successfully**, with exit code `0:0`, on an NVIDIA A40. It took two minutes including startup, training, checkpoint loading, and simulation.

## What ran

| Check | Observed result |
|---|---|
| Automated tests on Artemis | 9 passed |
| Local data/report tests | 8 passed; GPU-runtime config test skipped because LeRobot is not installed locally |
| Real dataset validation | 1,693 episodes, 273,465 frames |
| Spatial training subsets | 100 / 250 / 382 episodes |
| Shared held-out demonstrations | 50 episodes |
| SmolVLA training | 5 optimizer steps, batch size 2, BF16 |
| Parameters | 450,046,176 total; 99,880,992 trainable |
| Training wall time, including loading | 26.87 seconds |
| Peak allocated CUDA memory | 2,090,818,048 bytes (1.95 GiB) |
| Peak reserved CUDA memory | 2,248,146,944 bytes (2.09 GiB) |
| Saved checkpoint reloaded | Yes |
| LIBERO Spatial rollout | Task 0, seed 1000, one episode |
| Task completion | 0 / 1 |
| Action-chunk latency, after warmup | Median 233.2 ms; p95 234.9 ms; 25 measured chunks |
| Video and reports | Saved and copied back to the laptop |

These measurements validate the integration. Five optimization steps are insufficient to establish useful manipulation performance. The 20,000-step comparisons, repeated training seeds, and failure-remedy experiment have not been run.

The reserved demonstration holdout is excluded from training and normalization. This version uses a fixed final checkpoint and does not yet compute held-out imitation loss or select checkpoints with it.

## Evidence

- [Actual rollout video](../artifacts/smoke/rollout.mp4)
- [Training record](../artifacts/smoke/training.json)
- [Evaluation settings](../artifacts/smoke/evaluation.json)
- [Episode outcomes](../artifacts/smoke/eval_info.json)
- [Raw action-chunk timings](../artifacts/smoke/latency.json)
- [Installed Artemis package versions](../requirements-artemis.txt)

The checkpoint remains on Artemis at:

```text
/mnt/lustre/users/engdes/jw840/vla-data-lab/outputs/smoke/11715882/train/checkpoints/000005/pretrained_model
```

The raw log is `logs/smoke-11715882.log`. LeRobot 0.4.4 emits a misleading “no pretrained path” warning when its evaluation config is supplied directly as a Python object. The adapter explicitly sets `policy.pretrained_path`, and the evaluator loads the saved checkpoint named above. The base config regression test verifies that serialized policy types are decoded through the correct registry.

## Start the research runs

In your Artemis terminal:

```bash
cd /mnt/lustre/users/engdes/jw840/vla-data-lab
sbatch scripts/slurm-train.sbatch
```

This starts the three 20,000-step training experiments sequentially. Once the array finishes successfully, run `sbatch scripts/slurm-evaluate.sbatch`, then `source scripts/environment.sh` and `python -m vla_lab report` after evaluation. Keep the smoke outputs separate from the research results.
