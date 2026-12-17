"""Tests for leaving already-scored battles out of the final test split."""

import json

from src.evaluation.evaluate_test import battle_ids, without_battles


def _write(path, battles):
    path.write_text("".join(json.dumps({"battle_id": b, "turn_number": t}) + "\n" for b in battles for t in (1, 2)))


def test_without_battles_filters_only_the_test_split(tmp_path):
    data, scratch, old = tmp_path / "data", tmp_path / "scratch", tmp_path / "old.jsonl"
    data.mkdir()
    scratch.mkdir()
    _write(data / "val.jsonl", ["v1", "a"])
    _write(data / "test.jsonl", ["a", "b", "c"])
    _write(old, ["a", "z"])

    out, info = without_battles(data, battle_ids(old), scratch)

    assert info == {"test_battles_kept": 2, "test_battles_excluded": 1}
    assert battle_ids(out / "test.jsonl") == {"b", "c"}
    assert battle_ids(out / "val.jsonl") == {"v1", "a"}  # validation untouched
