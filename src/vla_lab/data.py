"""Read real LeRobot v3 records, validate alignment, and split whole episodes."""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vla_lab.io import digest, read_json, sealed, write_json
from vla_lab.tasks import suite_tasks


def download_data(config, root, videos=False):
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import logging

    logging.set_verbosity_error()
    patterns = ["meta/*", "data/*"]
    if videos:
        patterns.append("videos/*")
    return Path(
        snapshot_download(
            repo_id=config["dataset"]["repo_id"],
            revision=config["dataset"]["revision"],
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=root,
            max_workers=8,
        )
    )


def read_records(root):
    root = Path(root)
    info = read_json(root / "meta/info.json")
    if info["codebase_version"] != "v3.0":
        raise ValueError("Expected LeRobot dataset v3.0.")
    expected = {"observation.state": [8], "action": [7]}
    for key, shape in expected.items():
        if info["features"].get(key, {}).get("shape") != shape:
            raise ValueError(f"Unexpected {key} shape; expected {shape}.")
    for key in ("observation.images.image", "observation.images.image2"):
        if info["features"].get(key, {}).get("shape") != [256, 256, 3]:
            raise ValueError(f"Unexpected or missing camera: {key}")
    task_rows = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    task_names = {r["task_index"]: r.get("task", r.get("__index_level_0__")) for r in task_rows}
    if any(not isinstance(t, str) for t in task_names.values()):
        raise ValueError("Task table must contain instruction strings.")
    columns = [
        "episode_index",
        "frame_index",
        "task_index",
        "timestamp",
        "observation.state",
        "action",
    ]
    paths = sorted((root / "data").rglob("*.parquet"))
    if not paths:
        raise ValueError("No frame parquet files found. Run prepare with download enabled.")
    table = pa.concat_tables([pq.read_table(p, columns=columns) for p in paths])
    groups = defaultdict(list)
    for row in table.to_pylist():
        groups[int(row["episode_index"])].append(row)
    meta_rows = [
        r
        for p in sorted((root / "meta/episodes").rglob("*.parquet"))
        for r in pq.read_table(p).to_pylist()
    ]
    meta = {int(r["episode_index"]): r for r in meta_rows}
    if len(meta) != len(meta_rows) or set(meta) != set(groups):
        raise ValueError("Episode metadata and frame records disagree.")
    if len(groups) != info["total_episodes"] or len(table) != info["total_frames"]:
        raise ValueError(
            "Dataset is incomplete; episode/frame counts disagree with meta/info.json."
        )
    episodes = []
    for episode_id, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["frame_index"])
        n = len(rows)
        if n != meta[episode_id]["length"] or [r["frame_index"] for r in rows] != list(range(n)):
            raise ValueError(
                f"Missing/duplicate frames or incorrect length in episode {episode_id}."
            )
        task_ids = {r["task_index"] for r in rows}
        if len(task_ids) != 1:
            raise ValueError(f"Multiple tasks in episode {episode_id}; split policy needs review.")
        task_id = task_ids.pop()
        timestamps = np.asarray([r["timestamp"] for r in rows])
        if not np.allclose(timestamps, np.arange(n) / info["fps"], atol=1e-4, rtol=0):
            raise ValueError(f"Timestamp/frame alignment failed in episode {episode_id}.")
        arrays = {key: np.asarray([r[key] for r in rows], dtype=np.float64) for key in expected}
        if any(
            a.shape != (n, expected[k][0]) or not np.isfinite(a).all() for k, a in arrays.items()
        ):
            raise ValueError(f"Invalid state/action values in episode {episode_id}.")
        if np.max(np.abs(arrays["action"])) > 1.001:
            raise ValueError(
                f"Actions outside LIBERO relative control range in episode {episode_id}."
            )
        episodes.append(
            {
                "episode_index": episode_id,
                "task_index": task_id,
                "instruction": task_names[task_id],
                "length": n,
                "arrays": arrays,
            }
        )
    return info, episodes


def make_splits(episodes, instructions, counts, holdout, seed):
    if holdout < 1 or not counts:
        raise ValueError("Use a nonempty holdout and at least one training size.")
    if len(set(map(str, counts))) != len(counts):
        raise ValueError("Duplicate demonstration counts.")
    if any(c != "all" and (type(c) is not int or c < 1) for c in counts):
        raise ValueError("Demonstration counts must be positive integers or 'all'.")
    if len({e["episode_index"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate episode IDs.")
    by_task = defaultdict(list)
    for episode in episodes:
        by_task[episode["instruction"]].append(episode["episode_index"])
    result = {str(c): {"train": [], "holdout": [], "per_task": []} for c in counts}
    for task_id, instruction in enumerate(instructions):
        ids = sorted(by_task[instruction])
        random.Random(f"{seed}:{instruction}").shuffle(ids)
        if len(ids) <= holdout:
            raise ValueError(f"Not enough demonstrations for task {task_id}: {len(ids)}.")
        held, pool = sorted(ids[:holdout]), ids[holdout:]
        for count in counts:
            n = len(pool) if count == "all" else count
            if n > len(pool):
                raise ValueError(
                    f"Task {task_id} has {len(pool)} training episodes; cannot select {n}."
                )
            split = result[str(count)]
            selected = sorted(pool[:n])
            split["train"].extend(selected)
            split["holdout"].extend(held)
            split["per_task"].append(
                {
                    "task_id": task_id,
                    "instruction": instruction,
                    "available": len(ids),
                    "train": selected,
                    "holdout": held,
                }
            )
    for split in result.values():
        split["train"].sort()
        split["holdout"].sort()
    return result


def training_stats(episodes, selected):
    selected = set(selected)
    chosen = [e for e in episodes if e["episode_index"] in selected]
    if not chosen or len(chosen) != len(selected):
        raise ValueError("Unknown or empty training episodes.")
    result = {}
    for key in ("observation.state", "action"):
        values = np.concatenate([e["arrays"][key] for e in chosen], axis=0)
        result[key] = {
            "min": values.min(0).tolist(),
            "max": values.max(0).tolist(),
            "mean": values.mean(0).tolist(),
            "std": values.std(0).tolist(),
            "count": [len(values)],
        }
    return result


def prepare(config, root, output, download=True):
    if download:
        download_data(config, root)
    info, episodes = read_records(root)
    splits = make_splits(
        episodes,
        suite_tasks(config["suite"]),
        config["demo_counts"],
        config["holdout_per_task"],
        config["split_seed"],
    )
    summary = {
        "dataset": config["dataset"],
        "suite": config["suite"],
        "total_episodes": len(episodes),
        "total_frames": info["total_frames"],
        "fps": info["fps"],
        "features": info["features"],
        "experiments": {},
    }
    for count, split in splits.items():
        stats = training_stats(episodes, split["train"])
        manifest = sealed(
            {
                "schema_version": 1,
                "dataset": config["dataset"],
                "suite": config["suite"],
                "split_seed": config["split_seed"],
                "demo_count": count,
                **split,
                "stats": stats,
                "normalization": "training episodes only; population mean/std",
                "features": info["features"],
                "fps": info["fps"],
            }
        )
        write_json(Path(output) / f"demos-{count}.json", manifest)
        summary["experiments"][count] = {
            "train_episodes": len(split["train"]),
            "holdout_episodes": len(split["holdout"]),
            "training_frames": stats["action"]["count"][0],
            "sha256": manifest["sha256"],
            "per_task_counts": [len(t["train"]) for t in split["per_task"]],
        }
    summary["config_sha256"] = digest(config)
    write_json(Path(output) / "summary.json", summary)
    return summary
