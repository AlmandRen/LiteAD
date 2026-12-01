#!/usr/bin/env python
"""数据校验：检查 SMD 目录结构、实体清单、列数与标签一致性。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_ROOT = Path("D:/OmniAnomaly/ServerMachineDataset")
DIRS = ("train", "test", "test_label", "interpretation_label")
LINE_RE = re.compile(r"^(\d+)-(\d+):(\d+(?:,\d+)*)$")


def _read_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", dtype=float, ndmin=2)


def _read_labels(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=int, ndmin=1).reshape(-1)


def check_entity(root: Path, name: str, expected_dims: int) -> Tuple[bool, Dict[str, object]]:
    info: Dict[str, object] = {"entity": name}
    errors: List[str] = []

    try:
        train = _read_matrix(root / "train" / f"{name}.txt")
        test = _read_matrix(root / "test" / f"{name}.txt")
        label = _read_labels(root / "test_label" / f"{name}.txt")
    except Exception as exc:
        return False, {"entity": name, "error": f"读取失败：{exc}"}

    info.update({
        "train_shape": train.shape,
        "test_shape": test.shape,
        "label_len": int(label.size),
        "anomaly_ratio": float(label.mean()) if label.size else 0.0,
    })
    if train.shape[1] != expected_dims:
        errors.append(f"训练列数 {train.shape[1]} ≠ {expected_dims}")
    if test.shape[1] != expected_dims:
        errors.append(f"测试列数 {test.shape[1]} ≠ {expected_dims}")
    if test.shape[0] != label.size:
        errors.append(f"测试行数 {test.shape[0]} ≠ 标签长度 {label.size}")
    if not np.isfinite(train).all():
        errors.append("训练集含 NaN/Inf（官方数据应为已归一化数值）")
    if not np.isfinite(test).all():
        errors.append("测试集含 NaN/Inf")
    if set(np.unique(label)) - {0, 1}:
        errors.append(f"标签取值异常：{sorted(set(np.unique(label)) - {0, 1})}")

    # interpretation_label
    interp = root / "interpretation_label" / f"{name}.txt"
    events = 0
    dim_ok = True
    if interp.exists():
        for line in interp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            match = LINE_RE.match(line)
            if not match:
                errors.append(f"异常区间格式不合法：{line[:40]}")
                continue
            start, end, dims_text = int(match.group(1)), int(match.group(2)), match.group(3)
            events += 1
            if not (1 <= start <= end <= test.shape[0]):
                errors.append(f"区间越界：{start}-{end}（测试长度 {test.shape[0]}）")
            for dim in dims_text.split(","):
                if not (1 <= int(dim) <= expected_dims):
                    dim_ok = False
        if not dim_ok:
            errors.append("interpretation_label 的维度下标超出 1..38")
    else:
        errors.append("缺少 interpretation_label 文件")

    info["interpretation_events"] = events
    info["errors"] = errors
    return (not errors), info


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="校验 SMD 数据集")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--expected-dims", type=int, default=38)
    parser.add_argument("--entity", default="", help="只校验某一台机器")
    parser.add_argument("--expected-ratio", type=float, default=0.0416,
                        help="论文给出的全局异常比例（4.16%%），用于对照")
    args = parser.parse_args(argv)

    root = Path(args.root)
    print(f"SMD 根目录：{root}")
    missing_dirs = [d for d in DIRS if not (root / d).exists()]
    if missing_dirs:
        print(f"[错误] 缺少目录：{missing_dirs}")
        print("恢复命令（在 D:\\OmniAnomaly 下执行）：git checkout -- ServerMachineDataset")
        return 2

    names = {
        d: sorted(p.stem for p in (root / d).glob("*.txt"))
        for d in DIRS
    }
    base = set(names["train"])
    print(f"实体数：train={len(base)} test={len(names['test'])} "
          f"label={len(names['test_label'])} interp={len(names['interpretation_label'])}")
    for d in DIRS[1:]:
        diff = base.symmetric_difference(set(names[d]))
        if diff:
            print(f"[错误] {d} 与 train 的实体清单不一致：{sorted(diff)[:5]}")

    targets = [args.entity] if args.entity else sorted(base)
    failures: List[Dict[str, object]] = []
    total_points = 0
    total_anomaly = 0
    for name in targets:
        ok, info = check_entity(root, name, args.expected_dims)
        if info.get("test_shape"):
            total_points += int(info["test_shape"][0])          # type: ignore[index]
            total_anomaly += int(round(float(info["anomaly_ratio"]) * int(info["label_len"])))
        if not ok:
            failures.append(info)
        print(f"  {name:<14} train={info.get('train_shape')} test={info.get('test_shape')} "
              f"异常={float(info.get('anomaly_ratio') or 0):.2%} "
              f"区间={info.get('interpretation_events')} "
              f"{'OK' if ok else 'FAIL'}")

    if total_points:
        print(f"\n合计测试点 {total_points}，异常点 {total_anomaly}，"
              f"异常比例 {total_anomaly / total_points:.2%}（论文给出 {args.expected_ratio:.2%}）")
    if failures:
        print(f"\n[失败] {len(failures)} 个实体存在问题：")
        for info in failures:
            print(f"  - {info['entity']}: {info.get('errors', info.get('error'))}")
        return 1

    print("\n全部检查通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
