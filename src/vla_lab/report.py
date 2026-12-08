"""Summarize recorded successes; never synthesize benchmark results."""

import csv
import math
from pathlib import Path

import numpy as np

from vla_lab.io import read_json, write_json


def wilson(successes, total):
    if not 0 <= successes <= total or total <= 0:
        raise ValueError("Wilson interval needs 0 <= successes <= total and total > 0.")
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0, center - half), min(1, center + half)


def read_evaluation(path):
    path = Path(path)
    context = read_json(path.parent / "evaluation.json")
    if context["status"] != "completed":
        raise ValueError(f"Incomplete evaluation: {path.parent}")
    raw = read_json(path)
    rows = []
    seen = set()
    for item in raw["per_task"]:
        key = (item["task_group"], item["task_id"])
        if key in seen:
            raise ValueError(f"Duplicate task in {path}: {key}")
        seen.add(key)
        results = item["metrics"]["successes"]
        if len(results) != context["episodes_per_task"] or any(
            type(s) is not bool for s in results
        ):
            raise ValueError(f"Missing or non-boolean episode results in {path}.")
        successes = sum(results)
        low, high = wilson(successes, len(results))
        rows.append(
            {
                "checkpoint": context["checkpoint"],
                "seed": context["seed"],
                "suite": key[0],
                "task_id": key[1],
                "successes": successes,
                "episodes": len(results),
                "success_rate": successes / len(results),
                "wilson_low": low,
                "wilson_high": high,
                "source": str(path.resolve()),
            }
        )
    if {r["task_id"] for r in rows} != set(context["task_ids"]):
        raise ValueError(f"Missing/extra tasks in {path}.")
    return rows


def build_report(root, output):
    paths = sorted(Path(root).rglob("eval_info.json"))
    if not paths:
        raise ValueError("No real eval_info.json files found. Run evaluation first.")
    rows, seen = [], set()
    for path in paths:
        for row in read_evaluation(path):
            key = tuple(row[k] for k in ("checkpoint", "seed", "suite", "task_id"))
            if key in seen:
                raise ValueError(
                    f"Duplicate checkpoint/seed/task result: {key}. Select a narrower root."
                )
            seen.add(key)
            rows.append(row)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Recorded LIBERO results",
        "",
        "Each row is one checkpoint, evaluation seed, and task. No training-seed pooling.",
        "Wilson intervals describe rollout sampling only, not variation from training.",
        "Fixed LIBERO initial states repeat across evaluation seeds; do not treat those repeats as new scenes.",
        "",
        "| Checkpoint | Seed | Task | Success | 95% Wilson interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        label = r["checkpoint"].replace("|", "\\|")
        lines.append(
            f"| `{label}` | {r['seed']} | {r['suite']}:{r['task_id']} | "
            f"{r['successes']}/{r['episodes']} ({r['success_rate']:.1%}) | "
            f"{r['wilson_low']:.1%}–{r['wilson_high']:.1%} |"
        )
    lines += [
        "",
        "## Action-chunk latency",
        "",
        "CUDA-synchronized wall time; first three chunks excluded. This is not end-to-end control latency.",
        "",
    ]
    latency = []
    for path in paths:
        file = path.parent / "latency.json"
        if file.exists():
            samples = read_json(file)["milliseconds"]
            if samples:
                values = np.asarray(samples)
                stats = {
                    "run": str(path.parent),
                    "chunks": len(samples),
                    "median_ms": float(np.median(values)),
                    "p95_ms": float(np.quantile(values, 0.95)),
                }
                latency.append(stats)
                lines.append(
                    f"- `{path.parent}`: median {stats['median_ms']:.1f} ms; p95 {stats['p95_ms']:.1f} ms ({len(samples)} chunks)."
                )
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "results.json", {"per_task": rows, "latency": latency})
    return {"evaluations": len(paths), "task_rows": len(rows), "report": str(output / "results.md")}
