# Study: how many demonstrations does SmolVLA need?

**Question:** At a fixed optimization budget, how does the number of demonstrations per task affect LIBERO Spatial success?

Use one pretrained SmolVLA checkpoint, one versioned dataset, ten Spatial tasks, and nested 10/25/all training subsets. Reserve five complete demonstrations per task before selecting any training data. Here, “all” means all remaining training demonstrations, not the entire dataset. Each larger subset contains the smaller subset.

The primary comparison fixes 20,000 optimizer steps and batch size 8. Smaller datasets are consequently revisited more often. This measures data size at fixed optimization compute, not at fixed epochs. Record both steps and approximate dataset passes (steps × batch size / training frames). Use the final checkpoint to avoid selecting on test success. The held-out demonstrations are reserved for subsequent diagnostic validation; this first implementation does not select checkpoints using held-out imitation loss.

## Model and observation contract

- SmolVLA base weights are loaded from the immutable revision in `configs/study.json`.
- The base checkpoint is not a LIBERO-trained baseline. Its SO100 state/action interface is adapted before fine-tuning: state 8, action 7, two cameras. SmolVLA's padded projection dimensions remain 32, so the learned tensors retain their shapes.
- Input cameras: `observation.images.image` (external) and `observation.images.image2` (wrist), 256 × 256 RGB. LeRobot performs tensor layout conversion and the model's image preprocessing.
- State: end-effector position, axis-angle orientation, two gripper positions. Actions: six normalized relative end-effector control components plus gripper, in [-1, 1]. Do not reinterpret these as meters/radians directly or rescale them a second time.
- The dataset is recorded at 10 Hz; the simulator's own controller settings determine rollout timing. Video playback rate is not evidence of real-robot control frequency.
- State/action population mean and standard deviation are recomputed from only the selected training frames. Global dataset statistics and base-robot statistics are replaced. Images use the policy's identity normalization.
- The upstream training loop remains responsible for temporal action chunks and episode-boundary padding. Record validation checks task consistency, frame continuity, timestamp alignment, shapes, finite values, and action bounds.

## Evaluation

Use the same task IDs, fixed LIBERO initial-state protocol, seeds, batch size 1, 256-pixel cameras, relative control, action horizon 10, and task horizons for every checkpoint. Keep concurrency at one task because the policy has stateful action queues. Evaluate seeds 1000, 2000, and 3000 with ten episodes per task. LIBERO's fixed initial-state sequence repeats across these seeds; they measure stochastic variability on the same scenes, not 30 distinct initial states. Do not pool repeated scenes to imply a larger independent sample.

Report each task and seed, raw success counts, Wilson intervals, action-chunk latency, training time, trainable parameters, and peak allocated/reserved CUDA memory. Chunk latency excludes camera preprocessing and simulator time, synchronizes CUDA, and excludes three warmup chunks. Timing instrumentation adds synchronization overhead.

One training seed is an initial study. Before making strong claims, repeat the entire training comparison with seeds 43 and 44 using `VLA_SEED`, keeping the split seed fixed. Separately varying the split seed tests sensitivity to which demonstrations are chosen.

## Failure analysis

Copy `docs/failure-log-template.csv` and annotate actual videos. Suggested categories: wrong target, approach, grasp, transport/drop, placement, timeout. Record the video timestamp and an observable description before proposing a cause.

Choose one remedy after reviewing failures, such as a shorter action horizon. Change one factor; rerun the same seeds and tasks and label the new experiment separately. Keep the original result. A plausible explanation is not a verified cause until the intervention supports it.

The five-step smoke job tests loading, gradient updates, checkpoint reload, rendering, action execution, and report generation. Its task success is not a trained-policy benchmark. No real-robot capability or novel-task generalization is established by this study.

## Primary references

- [Pinned LeRobot LIBERO guide](https://huggingface.co/docs/lerobot/v0.4.4/en/libero)
- [Pinned SmolVLA implementation](https://github.com/huggingface/lerobot/tree/v0.4.4/src/lerobot/policies/smolvla)
- [Dataset and provenance](https://huggingface.co/datasets/lerobot/libero)
- [LIBERO benchmark](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [SmolVLA base model](https://huggingface.co/lerobot/smolvla_base)
