import pytest

from vla_lab.io import write_json
from vla_lab.report import build_report, read_evaluation, wilson


def make_evaluation(root, successes):
    write_json(
        root / "evaluation.json",
        {
            "status": "completed",
            "checkpoint": "/models/example",
            "seed": 1000,
            "episodes_per_task": len(successes),
            "task_ids": [0],
        },
    )
    write_json(
        root / "eval_info.json",
        {
            "per_task": [
                {"task_group": "libero_spatial", "task_id": 0, "metrics": {"successes": successes}}
            ]
        },
    )
    return root / "eval_info.json"


def test_reports_use_episode_outcomes_not_rounded_percentages(tmp_path):
    path = make_evaluation(tmp_path / "eval", [True, False, True])
    rows = read_evaluation(path)
    assert rows[0]["successes"] == 2
    assert rows[0]["success_rate"] == pytest.approx(2 / 3)
    report = build_report(tmp_path / "eval", tmp_path / "report")
    assert report["task_rows"] == 1
    assert "2/3 (66.7%)" in (tmp_path / "report/results.md").read_text(encoding="utf-8")


def test_duplicate_experiments_are_not_double_counted(tmp_path):
    make_evaluation(tmp_path / "a", [True])
    make_evaluation(tmp_path / "b", [False])
    with pytest.raises(ValueError, match="Duplicate checkpoint"):
        build_report(tmp_path, tmp_path / "report")


def test_missing_or_invalid_results_fail_loudly(tmp_path):
    path = make_evaluation(tmp_path, [1, 0])
    with pytest.raises(ValueError, match="non-boolean"):
        read_evaluation(path)


def test_wilson_edge_cases():
    low, high = wilson(0, 10)
    assert low == pytest.approx(0)
    assert high == pytest.approx(0.2775328, abs=1e-6)
    low, high = wilson(10, 10)
    assert low == pytest.approx(0.7224672, abs=1e-6)
    assert high == pytest.approx(1)
    with pytest.raises(ValueError):
        wilson(0, 0)
