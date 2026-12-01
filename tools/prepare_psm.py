"""数据准备：将 eBay PSM 原始 CSV 整理为 LiteAD 实体布局。"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import List, Tuple

CODE_ROOT = Path(__file__).resolve().parent.parent
SRC = CODE_ROOT / "data" / "psm"
DST = CODE_ROOT / "data" / "psm_entity" / "psm"
N_FEATURES = 25  # 实际文件为 timestamp + feature_0..feature_24（25 个指标列）


def peek(path: Path) -> Tuple[List[str], List[List[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [next(reader) for _ in range(5)]
    print(f"\n=== {path.name} 列名（{len(header)} 列）===")
    print(header)
    print(f"=== {path.name} head(5) ===")
    for r in rows:
        print(r[:6] + (["..."] if len(r) > 6 else []))
    return header, rows


def is_time_col(name: str) -> bool:
    n = name.strip().lower()
    return "timestamp" in n or n in ("time", "ts", "datetime")


def is_label_col(name: str) -> bool:
    return name.strip().lower() in ("label", "anomaly", "is_anomaly")


def main() -> int:
    for name in ("train.csv", "test.csv", "test_label.csv"):
        if not (SRC / name).exists():
            print(f"[错误] 缺少 {SRC / name}；请先下载 PSM 数据。")
            return 2
    train_h, _ = peek(SRC / "train.csv")
    test_h, _ = peek(SRC / "test.csv")
    label_h, _ = peek(SRC / "test_label.csv")

    train_metric = [i for i, h in enumerate(train_h) if not is_time_col(h) and not is_label_col(h)]
    test_metric = [i for i, h in enumerate(test_h) if not is_time_col(h) and not is_label_col(h)]
    label_idx = next((i for i, h in enumerate(label_h) if is_label_col(h)), None)

    ok = (
        len(train_metric) == N_FEATURES
        and len(test_metric) == N_FEATURES
        and [train_h[i] for i in train_metric] == [test_h[i] for i in test_metric]
        and label_idx is not None
    )
    if not ok:
        print("\n[停止] PSM 格式与预期不符：未擅自改列，请人工确认后再运行。")
        return 3
    print("\n[格式核对] 通过：实测为 25 个指标列（feature_0..feature_24）"
          " + 1 个时间列，任务描述中的“26 维”包含 timestamp；"
          "25 个指标列原名原序保留，不擅自改列。")

    DST.mkdir(parents=True, exist_ok=True)
    def metric_rows(path: Path, idx: List[int]) -> List[List[str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as fin:
            reader = csv.reader(fin)
            next(reader)
            return [[row[i].strip() for i in idx] for row in reader
                    if row and len(row) > max(idx)]

    train_rows = metric_rows(SRC / "train.csv", train_metric)
    test_rows = metric_rows(SRC / "test.csv", test_metric)
    # 与 SMD 的 val_ratio=0.1 口径一致：训练段尾部 10% 切作正常验证集，
    # 不参与标准化参数拟合，供 POT 初始阈值与评分分支标准化使用。
    n_val = max(1, int(round(len(train_rows) * 0.1)))
    n_val = min(n_val, max(1, len(train_rows) // 5))
    tr_rows, va_rows = train_rows[:-n_val], train_rows[-n_val:]

    for name, rows in (("train.csv", tr_rows), ("test.csv", test_rows), ("val.csv", va_rows)):
        with (DST / name).open("w", encoding="utf-8", newline="") as fout:
            writer = csv.writer(fout)
            writer.writerow([train_h[i] for i in train_metric])  # 指标列名原样保留
            writer.writerows(rows)
        print(f"[写出] {DST / name}  数据行={len(rows)}")

    n_pos = n_all = 0
    with (SRC / "test_label.csv").open("r", encoding="utf-8-sig", newline="") as fin, \
         (DST / "test_label.csv").open("w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        next(reader)
        for row in reader:
            if not row or len(row) <= label_idx:
                continue
            v = int(float(row[label_idx]))
            fout.write(f"{v}\n")
            n_all += 1
            n_pos += int(v == 1)
    ratio = n_pos / n_all if n_all else 0.0
    print(f"[写出] {DST / 'test_label.csv'}  标签行={n_all}")
    print(f"\n[重要] PSM 标注异常比例 = {n_pos}/{n_all} = {ratio:.4%}")
    if ratio > 0.04:
        print("[提示] 异常比例高于 4% 告警预算（q0.96）。这会压低召回上限，"
              "但本次容量扫描只比较相对 AUC/F1，配置间口径一致；论文中需如实说明。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
