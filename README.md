# VLA Data Lab

A reproducible SmolVLA + LIBERO project for studying how demonstration data affects robot manipulation. The robot receives two camera images, its state, and a language instruction, then predicts arm/gripper actions. Start with the ten bowl-placement tasks in LIBERO Spatial.

This repository contains real dataset preparation, fine-tuning, simulator evaluation, rollout videos, and result reporting. Training uses LeRobot 0.4.4, pinned to an inspected integration rather than the moving main branch. The lightweight data tools run on Windows; simulation and training run on Linux.

**Current plan:** [finish the study by 13 Dec](docs/plan.md).

**Verified on Artemis:** nine tests passed, five training steps completed, and a saved checkpoint ran one simulated episode with video. The smoke policy scored 0/1; the full study is ready to launch. See [validation and evidence](docs/validation.md).

## Start on this laptop

The local `.venv` is already prepared. From PowerShell in this folder:

```powershell
.\.venv\Scripts\python.exe -m vla_lab doctor
.\.venv\Scripts\python.exe -m vla_lab plan
.\.venv\Scripts\python.exe -m pytest -q
```

For a fresh checkout, use Python 3.11 or 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m vla_lab prepare
```

Preparation downloads about 20 MB of numeric records plus metadata, validates every episode, and writes `data/manifests/`. Videos and model weights are downloaded separately. The default study uses 100, 250, and 382 training episodes, with the same 50 held-out episodes. The all-data arm has 30–42 demonstrations per task after the holdout; it is not 50 per task.

## Artemis quick start

The target is Sussex Artemis, Slurm partition `gpu`, one A40, one process, explicit CPU/RAM/time limits. Work from a project directory on Lustre. Existing Conda environments and startup files do not need changing.

```bash
# One-time installation. Set VLA_PYTHON if Python 3.11 is not on PATH.
VLA_PYTHON="$HOME/.conda/envs/dl124/bin/python" bash scripts/bootstrap-linux.sh
source scripts/environment.sh
mkdir -p logs
prefetch_job=$(sbatch --parsable scripts/slurm-prefetch.sbatch)
sbatch --dependency=afterok:"$prefetch_job" scripts/slurm-smoke.sbatch
```

The CPU prefetch job downloads numeric data, videos and model assets, requiring several GB. The GPU smoke job starts only after that succeeds. If compute nodes cannot access the Hub, run `python -m vla_lab prepare` and `python -m vla_lab prefetch` from an approved transfer/login node instead. GPU computation happens only inside Slurm allocations. Check the smoke log and `outputs/smoke/<job-id>/report/results.md` before the full study.

```bash
sbatch scripts/slurm-train.sbatch
# After all three training tasks complete:
sbatch scripts/slurm-evaluate.sbatch
# After evaluations complete:
python -m vla_lab report
```

The training array runs 10/25/all in parallel (three A40s, 36 h limit each). Each run saves every 5,000 steps and at completion (about 2–3 GB per checkpoint). Resubmitting the same array resumes any saved checkpoint. If a job failed before its first checkpoint, use a new output directory after inspecting its log. Evaluation refuses to overwrite existing results.

For another training seed:

```bash
sbatch --export=ALL,VLA_SEED=43 scripts/slurm-train.sbatch
sbatch --export=ALL,VLA_SEED=43 scripts/slurm-evaluate.sbatch
```

The scripts reflect the default study's three counts and three evaluation seeds. Update the arrays if you change those lists in the config. Batch size, steps, save frequency and other training settings are read from the study file.

## Run one experiment manually inside a GPU allocation

```bash
source scripts/environment.sh
python -m vla_lab train --manifest data/manifests/demos-10.json \
  --output outputs/train/demos-10-seed-42
python -m vla_lab evaluate \
  --checkpoint outputs/train/demos-10-seed-42/checkpoints/last/pretrained_model \
  --output outputs/eval/demos-10-train-42-eval-1000 --seed 1000
python -m vla_lab report
```

Each training run records the model/dataset revisions, split checksum, parameter counts, peak CUDA memory, seed, wall time, and software versions. Each evaluation preserves per-episode outcomes, videos, seeds, environment settings, and action-chunk timings. Reports are built only from recorded simulator outcomes; there are no synthetic benchmark results.

Read [the experiment protocol](docs/experiment-protocol.md) before interpreting results. In particular, the base checkpoint needs LIBERO fine-tuning, five smoke steps do not train a useful policy, repeated evaluation seeds reuse the fixed initial scenes, and the reserved holdout is not yet used for checkpoint selection.

## Main files

| File | Purpose |
|---|---|
| `configs/study.json` | Fixed data/model revisions and experiment settings |
| `src/vla_lab/data.py` | Frame validation, whole-episode splits, training-only statistics |
| `src/vla_lab/runtime.py` | LIBERO adaptation and the real LeRobot training/evaluation integration |
| `src/vla_lab/report.py` | Recorded success counts, confidence intervals and latency summaries |
| `scripts/slurm-*.sbatch` | Artemis smoke, training and evaluation jobs |
| `docs/failure-log-template.csv` | Evidence-based failure annotations |

## Troubleshooting

- **CUDA unavailable:** request a GPU allocation; login nodes are not training nodes.
- **Out of memory:** reduce `training.batch_size` consistently for all comparison arms and start new runs; `--batch-size` is convenient for smoke checks. Do not silently change only one experiment.
- **EGL/rendering error:** check `MUJOCO_GL=egl` and NVIDIA drivers inside the job. The smoke test checks real rendering before longer experiments.
- **Manifest checksum mismatch:** regenerate the manifest; do not hand-edit episode lists.
- **Changed dependencies:** use the saved `environment.freeze.txt` and the same Python version. New LeRobot releases require adapter revalidation.
- **Reproducing the Artemis environment:** `requirements-artemis.txt` records the installed package versions for Python 3.11. Install CMake first as in the bootstrap script, install the frozen requirements, then install this project with `pip install --no-deps -e .`.
- **Hugging Face rate limit:** the environment script uses an existing token at `~/.cache/huggingface/token` through `HF_TOKEN_PATH`, while keeping downloaded assets in the project cache. Authenticate with `hf auth login` in your terminal if necessary; never place a token in a config or job file.
- **SSH requires a password:** authenticate in your terminal. Never put credentials in this repository or job scripts.
