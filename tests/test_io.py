"""结果 CSV 增量合并的行为测试。"""
from pathlib import Path

from litead.utils import coerce_numeric, read_csv, write_csv_merged


def test_write_csv_merged_keeps_other_keys(tmp_path: Path) -> None:
    path = tmp_path / "entity_level.csv"
    cols = ["dataset", "method", "entity", "seed", "point_f1"]

    write_csv_merged(
        path,
        [{"dataset": "smd", "method": "LiteAD", "entity": "machine-1-1", "seed": 2024, "point_f1": 0.4}],
        cols,
        key_fields=("dataset", "method", "entity", "seed"),
    )
    write_csv_merged(
        path,
        [{"dataset": "smd", "method": "LiteAD", "entity": "machine-1-1", "seed": 2025, "point_f1": 0.5}],
        cols,
        key_fields=("dataset", "method", "entity", "seed"),
    )

    rows = read_csv(path)
    assert len(rows) == 2
    assert sorted(r["seed"] for r in rows) == ["2024", "2025"]


def test_write_csv_merged_replaces_same_key(tmp_path: Path) -> None:
    path = tmp_path / "detection.csv"
    key = {"dataset": "smd", "method": "LiteAD", "entity": "machine-1-1", "seed": 2024}
    write_csv_merged(path, [{**key, "point_f1": 0.1}], key_fields=("dataset", "method", "entity", "seed"))
    write_csv_merged(path, [{**key, "point_f1": 0.9}], key_fields=("dataset", "method", "entity", "seed"))

    rows = read_csv(path)
    assert len(rows) == 1
    assert float(rows[0]["point_f1"]) == 0.9


def test_coerce_numeric_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    write_csv_merged(path, [{"dataset": "smd", "entity": "m", "seed": 1, "f1": 0.25}], key_fields=("dataset", "entity", "seed"))
    rows = coerce_numeric(read_csv(path))
    assert rows[0]["seed"] == 1.0
    assert abs(rows[0]["f1"] - 0.25) < 1e-9
    assert rows[0]["dataset"] == "smd"
