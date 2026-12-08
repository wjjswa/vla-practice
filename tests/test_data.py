import numpy as np
import pytest

from vla_lab.data import make_splits, training_stats
from vla_lab.io import sealed, verify


def episodes():
    return [
        {
            "episode_index": task * 100 + episode,
            "instruction": f"task {task}",
            "arrays": {
                "observation.state": np.full((episode + 1, 8), episode, dtype=float),
                "action": np.full((episode + 1, 7), episode, dtype=float),
            },
        }
        for task in range(2)
        for episode in range(40)
    ]


def test_splits_are_nested_disjoint_and_independent_of_row_order():
    data = episodes()
    splits = make_splits(data, ["task 0", "task 1"], [10, 25, "all"], 5, 2026)
    assert splits == make_splits(
        list(reversed(data)), ["task 0", "task 1"], [10, 25, "all"], 5, 2026
    )
    assert set(splits["10"]["train"]) < set(splits["25"]["train"]) < set(splits["all"]["train"])
    assert len(splits["10"]["train"]) == 20
    assert len(splits["25"]["train"]) == 50
    assert len(splits["all"]["train"]) == 70
    for split in splits.values():
        assert not set(split["train"]) & set(split["holdout"])
        assert split["holdout"] == splits["10"]["holdout"]
        assert len(split["holdout"]) == 10


def test_insufficient_data_is_not_silently_clipped():
    with pytest.raises(ValueError, match="cannot select"):
        make_splits(episodes(), ["task 0"], [36], 5, 2026)


def test_stats_weight_frames_and_exclude_other_episodes():
    data = episodes()
    stats = training_stats(data, [0, 1])
    expected = np.concatenate([data[0]["arrays"]["action"], data[1]["arrays"]["action"]])
    assert stats["action"]["count"] == [3]
    np.testing.assert_allclose(stats["action"]["mean"], expected.mean(0))
    np.testing.assert_allclose(stats["action"]["std"], expected.std(0))
    assert stats["action"]["max"] == [1] * 7


def test_manifest_tampering_is_detected():
    value = sealed({"train": [1, 2], "holdout": [3]})
    verify(value)
    value["train"].append(3)
    with pytest.raises(ValueError, match="checksum"):
        verify(value)
