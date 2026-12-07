"""Tests for building the train/validation/test files from raw replays."""

import json

from src.data.parse_logs import parse_battle
from src.data.prepare_dataset import prepare_dataset
from tests.test_parse_logs import REPLAY


def _record(battle_id):
    return {"id": battle_id, "formatid": "gen8ou", "rating": 1425, "log": REPLAY}


def _write(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def _all_examples(output_dir):
    return [
        json.loads(line)
        for split in ("train", "val", "test")
        for line in (output_dir / f"{split}.jsonl").read_text().splitlines()
    ]


def test_repeated_battle_ids_are_kept_once(tmp_path):
    raw = tmp_path / "raw.jsonl"
    _write(raw, [_record("a"), _record("b"), _record("a"), _record("a")])

    metadata = prepare_dataset(raw, tmp_path / "processed")

    assert sum(metadata["battle_counts"].values()) == 2
    assert metadata["duplicate_battles_skipped"] == 2
    per_battle = len(parse_battle(_record("a")))
    examples = _all_examples(tmp_path / "processed")
    assert len(examples) == 2 * per_battle
    assert sorted({row["battle_id"] for row in examples}) == ["a", "b"]


def test_distinct_battles_are_all_kept(tmp_path):
    raw = tmp_path / "raw.jsonl"
    _write(raw, [_record(f"battle-{i}") for i in range(5)])

    metadata = prepare_dataset(raw, tmp_path / "processed")

    assert sum(metadata["battle_counts"].values()) == 5
    assert metadata["duplicate_battles_skipped"] == 0
