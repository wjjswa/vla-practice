import pytest

from vla_lab.io import write_json


def test_saved_policy_type_is_decoded_through_registry(tmp_path):
    pytest.importorskip("lerobot")
    from vla_lab.runtime import load_policy_config

    write_json(tmp_path / "config.json", {"type": "smolvla", "device": "cpu"})
    config = load_policy_config(tmp_path)
    assert config.type == "smolvla"
    assert config.device == "cpu"
