"""Version-gated LeRobot integration. Heavy imports happen only on GPU hosts."""

import importlib.metadata
import importlib.util
import os
import platform
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from vla_lab.io import digest, read_json, source_digest, verify, write_json
from vla_lab.tasks import suite_tasks


def configure_libero(assets=None):
    """Create a project-local LIBERO config before its interactive first import."""
    import yaml

    spec = importlib.util.find_spec("libero")
    if spec is None or spec.origin is None:
        raise RuntimeError("LIBERO is missing; install .[robot] on Linux.")
    root = Path(spec.origin).parent / "libero"
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", ".cache/libero")).resolve()
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    file = config_dir / "config.yaml"
    if not file.exists() or assets is not None:
        file.write_text(
            yaml.safe_dump(
                {
                    "benchmark_root": str(root),
                    "bddl_files": str(root / "bddl_files"),
                    "init_states": str(root / "init_files"),
                    "datasets": str(Path("data/libero").resolve()),
                    "assets": str(assets or root / "assets"),
                }
            ),
            encoding="utf-8",
        )
    if assets is not None:
        # hf-libero otherwise downloads unversioned assets into the user's home cache.
        importlib.import_module("libero.libero")._assets_path_cache = str(assets)


def require_runtime():
    if platform.system() != "Linux":
        raise RuntimeError("Run robot training/evaluation on Linux (Artemis or WSL).")
    if importlib.metadata.version("lerobot") != "0.4.4":
        raise RuntimeError("This adapter requires lerobot==0.4.4. Install .[robot].")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Request an Artemis GPU allocation before running.")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_libero()
    return torch


def model_snapshot(config):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        config["model"]["repo_id"],
        revision=config["model"]["revision"],
        allow_patterns=["*.json", "*.safetensors"],
    )


def load_policy_config(checkpoint):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    # The saved JSON has a `type` discriminator. Decode through the registry base.
    policy = PreTrainedConfig.from_pretrained(checkpoint)
    if not isinstance(policy, SmolVLAConfig):
        raise ValueError("Expected a SmolVLA checkpoint.")
    return policy


def backbone_snapshot(config):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        config["backbone"]["repo_id"],
        revision=config["backbone"]["revision"],
        allow_patterns=["*.json", "*.txt", "*.model"],
        ignore_patterns=["onnx/*"],
    )


def assets_snapshot(config):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        config["assets"]["repo_id"], revision=config["assets"]["revision"], repo_type="dataset"
    )


def prefetch(config, data_root):
    from vla_lab.data import download_data

    download_data(config, data_root, videos=True)
    checkpoint = model_snapshot(config)
    assets = assets_snapshot(config)
    configure_libero(assets)
    # Only config/tokenizer are needed: the full policy checkpoint contains VLM weights.
    return {"model": checkpoint, "backbone": backbone_snapshot(config), "libero_assets": assets}


def environment_record(torch):
    versions = {}
    for name in (
        "lerobot",
        "torch",
        "torchvision",
        "transformers",
        "hf-libero",
        "mujoco",
        "robosuite",
        "numpy",
    ):
        versions[name] = importlib.metadata.version(name)
    return {
        "python": platform.python_version(),
        "source_sha256": source_digest(),
        "packages": versions,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def train(
    config, manifest_path, output, data_root, seed=42, steps=None, batch_size=None, resume=False
):
    torch = require_runtime()
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.scripts import lerobot_train as upstream

    manifest = verify(read_json(manifest_path))
    if manifest["dataset"] != config["dataset"] or manifest["suite"] != config["suite"]:
        raise ValueError("Manifest does not match the study dataset/suite.")
    output = Path(output).resolve()
    settings = config["training"]
    if resume:
        if steps is not None or batch_size is not None:
            raise ValueError(
                "Resume preserves the original settings; omit steps/batch-size overrides."
            )
        prior = read_json(output / "run.json")
        if prior["manifest_sha256"] != manifest["sha256"] or prior["study_sha256"] != digest(
            config
        ):
            raise ValueError("Cannot resume with a changed split or study configuration.")
        config_path = output / "checkpoints/last/pretrained_model/train_config.json"
        cfg = TrainPipelineConfig.from_pretrained(config_path, cli_args=[])
        cfg.resume = True
        cfg.dataset.root = str(Path(data_root).resolve())
        cli_args = ["vla-lab", f"--config_path={config_path}"]
    else:
        if output.exists():
            raise FileExistsError(f"{output} exists. Choose a new output or use --resume.")
        snapshot = model_snapshot(config)
        policy = load_policy_config(snapshot)
        policy.pretrained_path = Path(snapshot)
        # Projection tensors are padded to 32 dimensions in SmolVLA, so the learned
        # weights transfer while the exposed state/action dimensions change to 8/7.
        policy.input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.images.image2": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, 256, 256)
            ),
        }
        policy.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
        policy.empty_cameras = 0
        policy.device = "cuda"
        policy.use_amp = settings["use_amp"]
        policy.push_to_hub = False
        policy.load_vlm_weights = False  # Full policy weights are restored by from_pretrained.
        policy.vlm_model_name = backbone_snapshot(config)
        policy.n_action_steps = settings["n_action_steps"]
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(
                repo_id=manifest["dataset"]["repo_id"],
                revision=manifest["dataset"]["revision"],
                root=str(Path(data_root).resolve()),
                episodes=manifest["train"],
                video_backend="pyav",
                use_imagenet_stats=False,
            ),
            policy=policy,
            output_dir=output,
            seed=seed,
            steps=steps if steps is not None else settings["steps"],
            batch_size=batch_size if batch_size is not None else settings["batch_size"],
            num_workers=settings["num_workers"],
            save_freq=settings["save_freq"],
            log_freq=settings["log_freq"],
            eval_freq=0,
        )
        cli_args = ["vla-lab"]
    if cfg.steps < 1 or cfg.batch_size < 1:
        raise ValueError("Steps and batch size must be positive.")
    record = {
        "status": "running",
        "study_sha256": digest(config),
        "manifest_sha256": manifest["sha256"],
        "demo_count": manifest["demo_count"],
        "model": config["model"],
        "backbone": config["backbone"],
        "dataset": config["dataset"],
        "seed": cfg.seed,
        "steps": cfg.steps,
        "batch_size": cfg.batch_size,
        "resume": resume,
        "checkpoint_selection": "final fixed-step checkpoint; no test-success selection",
        "environment": environment_record(torch),
    }
    original_dataset = upstream.make_dataset
    original_policy = upstream.make_policy
    original_processors = upstream.make_pre_post_processors

    def make_dataset(cfg):
        dataset = original_dataset(cfg)
        if set(dataset.episodes) != set(manifest["train"]):
            raise ValueError("LeRobot loaded different episodes from the manifest.")
        # Replace global dataset stats, which otherwise leak held-out demonstrations.
        dataset.meta.stats = {
            k: {s: torch.tensor(v) for s, v in values.items()}
            for k, values in manifest["stats"].items()
        }
        return dataset

    def make_policy(*args, **kwargs):
        policy = original_policy(*args, **kwargs)
        record["total_parameters"] = sum(p.numel() for p in policy.parameters())
        record["trainable_parameters"] = sum(
            p.numel() for p in policy.parameters() if p.requires_grad
        )
        return policy

    def make_processors(*args, **kwargs):
        if not resume:
            # Build fresh LIBERO processors; SO100 normalizers/camera names must not survive.
            kwargs["pretrained_path"] = None
            kwargs.pop("preprocessor_overrides", None)
            kwargs.pop("postprocessor_overrides", None)
        return original_processors(*args, **kwargs)

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", cli_args))
            stack.enter_context(patch.object(upstream, "make_dataset", make_dataset))
            stack.enter_context(patch.object(upstream, "make_policy", make_policy))
            stack.enter_context(patch.object(upstream, "make_pre_post_processors", make_processors))
            from accelerate import Accelerator

            precision = "bf16" if cfg.policy.use_amp else "no"
            record["mixed_precision"] = precision
            accelerator = Accelerator(
                mixed_precision=precision, step_scheduler_with_optimizer=False
            )
            upstream.train(cfg, accelerator=accelerator)
        record["status"] = "completed"
    except BaseException as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["wall_seconds"] = time.perf_counter() - started
        record["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        record["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
        record_path = output / "run.json"
        if resume and record_path.exists():
            history = output / "attempts" / f"{time.time_ns()}.json"
            write_json(history, read_json(record_path))
        write_json(record_path, record)
        write_json(output / "manifest.json", manifest)
        write_json(output / "study.json", config)
    return record


def evaluate(
    config, checkpoint, output, seed=1000, episodes=None, task_ids=None, n_action_steps=None
):
    torch = require_runtime()
    configure_libero(assets_snapshot(config))
    from lerobot.configs.default import EvalConfig
    from lerobot.configs.eval import EvalPipelineConfig
    from lerobot.envs.configs import LiberoEnv
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.scripts import lerobot_eval as upstream
    from libero.libero import benchmark

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    checkpoint = Path(checkpoint).resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError("Provide a saved pretrained_model directory containing model.safetensors.")
    suite = benchmark.get_benchmark_dict()[config["suite"]]()
    if [suite.get_task(i).language for i in range(suite.n_tasks)] != suite_tasks(config["suite"]):
        raise ValueError("Installed LIBERO task order differs from the study mapping.")
    policy = load_policy_config(checkpoint)
    policy.pretrained_path = checkpoint
    policy.device = "cuda"
    policy.load_vlm_weights = False
    policy.vlm_model_name = backbone_snapshot(config)
    if n_action_steps is not None:
        # Evaluation-time change only: execute fewer/more actions from each predicted chunk.
        if not 1 <= n_action_steps <= policy.chunk_size:
            raise ValueError(f"--n-action-steps must be between 1 and {policy.chunk_size}.")
        policy.n_action_steps = n_action_steps
    if policy.input_features["observation.state"].shape != (8,) or policy.output_features[
        "action"
    ].shape != (7,):
        raise ValueError("Checkpoint is not adapted to LIBERO's 8-state/7-action interface.")
    n = episodes if episodes is not None else config["evaluation"]["episodes_per_task"]
    if n < 1:
        raise ValueError("Evaluation episode count must be positive.")
    cfg = EvalPipelineConfig(
        policy=policy,
        seed=seed,
        output_dir=output,
        env=LiberoEnv(
            task=config["suite"],
            task_ids=task_ids,
            init_states=True,
            observation_height=256,
            observation_width=256,
            control_mode="relative",
            max_parallel_tasks=1,
        ),
        eval=EvalConfig(n_episodes=n, batch_size=min(n, config["evaluation"]["batch_size"])),
    )
    timings = []
    original_chunk = SmolVLAPolicy._get_action_chunk

    def timed_chunk(self, *args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = original_chunk(self, *args, **kwargs)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
        return result

    record = {
        "status": "running",
        "checkpoint": str(checkpoint),
        "seed": seed,
        "suite": config["suite"],
        "task_ids": task_ids or list(range(10)),
        "episodes_per_task": n,
        "batch_size": cfg.eval.batch_size,
        "init_states": True,
        "control_mode": "relative",
        "resolution": [256, 256],
        "n_action_steps": policy.n_action_steps,
        "environment": environment_record(torch),
        "study_sha256": digest(config),
    }
    output.mkdir(parents=True)
    try:
        with (
            patch.object(sys, "argv", ["vla-lab"]),
            patch.object(SmolVLAPolicy, "_get_action_chunk", timed_chunk),
        ):
            upstream.eval_main(cfg)
        record["status"] = "completed"
    except BaseException as error:
        record["status"], record["error"] = "failed", f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(output / "evaluation.json", record)
        write_json(
            output / "latency.json",
            {
                "definition": "CUDA-synchronized action-chunk inference; excludes simulator and preprocessing",
                "warmup_samples": min(3, len(timings)),
                "milliseconds": timings[3:],
            },
        )
    return record
