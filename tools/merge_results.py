"""结果合并：合并多个并行运行的结果目录。"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from litead.pipeline import (  # noqa: E402
    DETECTION_COLUMNS, DETECTION_METRICS, aggregate,
)
from litead.utils import coerce_numeric, write_csv  # noqa: E402


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def dedupe(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    out: dict[tuple, dict] = {}
    for r in rows:
        k = tuple(str(r.get(x, "")) for x in keys)
        out[k] = r
    return list(out.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="results_v2")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    det = []
    for d in args.dirs:
        det += read(Path(d) / "entity_level.csv")
    det = dedupe(det, ("dataset", "method", "entity", "seed"))
    if det:
        with open(out / "entity_level.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=DETECTION_COLUMNS)
            w.writeheader()
            for r in det:
                w.writerow({k: r.get(k, "") for k in DETECTION_COLUMNS})
        numeric = []
        for r in det:
            row = dict(r)
            for k in DETECTION_METRICS + ("tau",):
                try:
                    row[k] = float(row.get(k, "nan"))
                except (TypeError, ValueError):
                    row[k] = float("nan")
            numeric.append(row)
        write_csv(out / "detection.csv",
                  aggregate(numeric, ("dataset", "method"), DETECTION_METRICS))

    alert = []
    for d in args.dirs:
        alert += read(Path(d) / "alert_quality_entity.csv")
    alert = dedupe(alert, ("dataset", "method", "stage", "entity", "seed"))
    if alert:
        keys = list(alert[0].keys())
        with open(out / "alert_quality_entity.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(alert)
        write_csv(out / "alert_quality.csv", aggregate(
            coerce_numeric(alert), ("dataset", "method", "stage"),
            ("AP", "AR", "CR", "FARR", "MTTD_s", "daily_alarms",
             "output_alerts", "raw_points"),
        ))

    for f in ("efficiency.csv", "dataset_stats.csv"):
        rows = []
        for d in args.dirs:
            rows += read(Path(d) / f)
        if rows:
            keys = list(rows[0].keys())
            with open(out / f, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    print(f"merged -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
