import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

from vla_lab.io import read_json, verify, write_json


def doctor(gpu=False):
    result = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "packages": {},
    }
    for name in ("vla-data-lab", "numpy", "pyarrow", "lerobot", "torch", "hf-libero"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        result["nvidia_smi"] = proc.stdout.strip() or proc.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        result["nvidia_smi"] = str(error)
    if gpu:
        from vla_lab.runtime import environment_record, require_runtime

        result["runtime"] = environment_record(require_runtime())
    return result


def main():
    parser = argparse.ArgumentParser(
        description="SmolVLA + LIBERO demonstration-efficiency experiments"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "doctor", help="Check Python/packages; --gpu requires the robot environment and CUDA"
    )
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--output")
    p = sub.add_parser(
        "prepare", help="Download numeric records, validate every episode, make nested splits"
    )
    p.add_argument("--config", default="configs/study.json")
    p.add_argument("--data-root", default="data/libero")
    p.add_argument("--output", default="data/manifests")
    p.add_argument("--offline", action="store_true")
    p = sub.add_parser("prefetch", help="Download videos and pretrained assets ahead of a GPU job")
    p.add_argument("--config", default="configs/study.json")
    p.add_argument("--data-root", default="data/libero")
    p = sub.add_parser("plan", help="Print experiment definitions without launching any jobs")
    p.add_argument("--config", default="configs/study.json")
    p.add_argument("--manifests", default="data/manifests")
    p = sub.add_parser("train", help="Train the actual SmolVLA policy using one verified manifest")
    p.add_argument("--config", default="configs/study.json")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--data-root", default="data/libero")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser(
        "evaluate", help="Roll out a saved LIBERO-compatible checkpoint and record videos"
    )
    p.add_argument("--config", default="configs/study.json")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--episodes", type=int)
    p.add_argument("--task-ids", type=int, nargs="+")
    p.add_argument(
        "--n-action-steps",
        type=int,
        help="Actions executed per predicted chunk (default: value saved in the checkpoint)",
    )
    p = sub.add_parser("report", help="Collect real evaluation records into CSV/Markdown tables")
    p.add_argument("--root", default="outputs/eval")
    p.add_argument("--output", default="outputs/report")
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            result = doctor(args.gpu)
            if args.output:
                write_json(args.output, result)
        elif args.command == "prepare":
            from vla_lab.data import prepare

            result = prepare(read_json(args.config), args.data_root, args.output, not args.offline)
        elif args.command == "prefetch":
            from vla_lab.runtime import prefetch

            result = prefetch(read_json(args.config), args.data_root)
        elif args.command == "plan":
            config = read_json(args.config)
            result = []
            for count in config["demo_counts"]:
                path = Path(args.manifests) / f"demos-{count}.json"
                manifest = verify(read_json(path))
                for seed in config["training"]["seeds"]:
                    result.append(
                        {
                            "demo_count": count,
                            "seed": seed,
                            "train_episodes": len(manifest["train"]),
                            "holdout_episodes": len(manifest["holdout"]),
                            "output": f"outputs/train/demos-{count}-seed-{seed}",
                            "manifest_sha256": manifest["sha256"],
                            **config["training"],
                        }
                    )
        elif args.command == "train":
            from vla_lab.runtime import train

            result = train(
                read_json(args.config),
                args.manifest,
                args.output,
                args.data_root,
                args.seed,
                args.steps,
                args.batch_size,
                args.resume,
            )
        elif args.command == "evaluate":
            from vla_lab.runtime import evaluate

            result = evaluate(
                read_json(args.config),
                args.checkpoint,
                args.output,
                args.seed,
                args.episodes,
                args.task_ids,
                args.n_action_steps,
            )
        elif args.command == "report":
            from vla_lab.report import build_report

            result = build_report(args.root, args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        importlib.metadata.PackageNotFoundError,
    ) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
