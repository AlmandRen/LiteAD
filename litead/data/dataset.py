"""数据集读取：SMD、SMAP/MSL（可选）、Prometheus、PSM 与 ASD 的实体级加载。"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# 实体容器
# --------------------------------------------------------------------------- #
@dataclass
class EntityData:
    """单个监控实体（一台 SMD 机器，或一个微服务）的数据。"""

    name: str
    train: np.ndarray
    test: np.ndarray
    test_label: np.ndarray
    val: Optional[np.ndarray] = None
    timestamps_train: Optional[np.ndarray] = None
    timestamps_test: Optional[np.ndarray] = None
    dim_names: List[str] = field(default_factory=list)
    interpretation: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    svc: str = ""
    inst: str = ""
    dataset: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.train = np.asarray(self.train, dtype=float)
        self.test = np.asarray(self.test, dtype=float)
        self.test_label = np.asarray(self.test_label).astype(int).reshape(-1)
        if self.test.shape[0] != self.test_label.size:
            raise ValueError(
                f"{self.name}: test 行数 {self.test.shape[0]} 与标签长度 {self.test_label.size} 不一致"
            )
        if not self.svc:
            self.svc = self.name
        if not self.inst:
            self.inst = self.name
        if not self.dim_names:
            self.dim_names = [f"dim{i}" for i in range(self.train.shape[1])]

    @property
    def n_features(self) -> int:
        return int(self.train.shape[1])

    @property
    def anomaly_ratio(self) -> float:
        return float(self.test_label.mean()) if self.test_label.size else 0.0

    def stats(self) -> Dict[str, Any]:
        return {
            "entity": self.name,
            "train_points": int(self.train.shape[0]),
            "test_points": int(self.test.shape[0]),
            "n_features": self.n_features,
            "anomaly_ratio": self.anomaly_ratio,
            "n_interpretation_events": len(self.interpretation),
        }

    def description(self) -> str:
        return (
            f"{self.dataset}:{self.name} | train={self.train.shape[0]}×{self.n_features} | "
            f"test={self.test.shape[0]} | 异常比例={self.anomaly_ratio:.2%}"
        )


# --------------------------------------------------------------------------- #
# SMD
# --------------------------------------------------------------------------- #
_SMD_DIRS = ("train", "test", "test_label", "interpretation_label")


def smd_available(root: str | Path) -> bool:
    root = Path(root)
    return all((root / d).exists() for d in _SMD_DIRS)


def list_smd_entities(root: str | Path) -> List[str]:
    root = Path(root)
    train_dir = root / "train"
    if not train_dir.exists():
        return []
    return sorted(p.stem for p in train_dir.glob("*.txt"))


def parse_interpretation(path: str | Path) -> List[Tuple[int, int, List[int]]]:
    """解析 ``interpretation_label``：``起始-结束:维度1,维度2,...``（维度 1-based）。

    返回 ``[(start0, end0, dims_0based), ...]``，区间为左闭右闭（按 OmniAnomaly
    官方评估脚本的习惯）。
    """
    events: List[Tuple[int, int, List[int]]] = []
    p = Path(path)
    if not p.exists():
        return events
    pattern = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*:\s*(.+?)\s*$")
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        match = pattern.match(line)
        if not match:
            continue
        start, end, dims_text = match.group(1), match.group(2), match.group(3)
        dims = [int(x) - 1 for x in re.split(r"[,\s]+", dims_text) if x.strip().isdigit()]
        events.append((int(start), int(end), dims))
    return events


def _read_matrix(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在：{path}")
    return np.loadtxt(path, delimiter=",", dtype=float, ndmin=2)


def _read_labels(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"标签文件不存在：{path}")
    arr = np.loadtxt(path, delimiter=",", dtype=float, ndmin=2)
    if arr.ndim == 2 and arr.shape[1] > 1:
        return (arr.max(axis=1) > 0).astype(int)
    return (arr.reshape(-1) > 0).astype(int)


def load_smd_entity(root: str | Path, name: str, val_ratio: float = 0.1) -> EntityData:
    """读取单个 SMD 实例。

    ``val_ratio > 0`` 时从训练段尾部切出正常验证集（用于 POT 阈值与早停），
    训练段只用剩余部分，避免验证数据参与标准化参数拟合。
    """
    root = Path(root)
    train = _read_matrix(root / "train" / f"{name}.txt")
    test = _read_matrix(root / "test" / f"{name}.txt")
    label = _read_labels(root / "test_label" / f"{name}.txt")

    val = None
    if val_ratio and val_ratio > 0:
        n_val = max(1, int(round(train.shape[0] * float(val_ratio)))
                    if train.shape[0] * float(val_ratio) >= 1 else 1)
        n_val = min(n_val, max(1, train.shape[0] // 5))
        if train.shape[0] - n_val > 64:
            val = train[-n_val:]
            train = train[:-n_val]

    interpretation = parse_interpretation(root / "interpretation_label" / f"{name}.txt")

    return EntityData(
        name=name,
        train=train,
        test=test,
        test_label=label,
        val=val,
        dim_names=[f"m{i}" for i in range(train.shape[1])],
        interpretation=interpretation,
        svc=name,
        inst=name,
        dataset="smd",
        meta={"source": str(root), "split": "official", "val_ratio": val_ratio},
    )


# --------------------------------------------------------------------------- #
# Prometheus（自建 / 合成 / 公开替代数据）
# --------------------------------------------------------------------------- #
def _read_csv_matrix(
    path: Path, drop_columns: Sequence[str] = ("timestamp", "time", "ts", "label", "anomaly")
) -> Tuple[np.ndarray, List[str], Optional[np.ndarray]]:
    """读 CSV 指标矩阵：返回 ``(values, header, labels_or_None)``。"""
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [r for r in reader if r and any(x.strip() for x in r)]
    if not rows:
        raise ValueError(f"{path} 没有数据行")

    header_norm = [h.strip() for h in header]
    lower = [h.lower() for h in header_norm]
    label_col = next((i for i, h in enumerate(lower) if h in {"label", "anomaly", "is_anomaly"}), None)
    time_col = next((i for i, h in enumerate(lower) if h in {"timestamp", "time", "ts", "datetime"}), None)

    metric_cols = [
        i for i, h in enumerate(lower)
        if i not in (label_col, time_col) and h not in drop_columns
    ]
    values = np.array(
        [[float(r[i]) if r[i].strip() else np.nan for i in metric_cols] for r in rows], dtype=float
    )
    labels = None
    if label_col is not None:
        labels = np.array([int(float(r[label_col])) if r[label_col].strip() else 0 for r in rows], dtype=int)
    return values, [header_norm[i] for i in metric_cols], labels


def load_prometheus_entity(
    root: str | Path,
    name: str,
    step_seconds: float = 15.0,
    dataset: str = "prometheus",
) -> EntityData:
    """读取一个服务的 Prometheus 指标。

    支持两种布局::

        <root>/<name>.npz           键：train, test, test_label[, val, timestamps_*]
        <root>/<name>/train.csv     test.csv, test_label.csv, val.csv(可选)
    """
    root = Path(root)
    npz_path = root / f"{name}.npz"
    if npz_path.exists():
        data = np.load(npz_path, allow_pickle=True)
        train = np.asarray(data["train"], dtype=float)
        test = np.asarray(data["test"], dtype=float)
        label = np.asarray(data["test_label"], dtype=int).reshape(-1)
        val = np.asarray(data["val"], dtype=float) if "val" in data.files else None
        dim_names = (
            [str(x) for x in data["dim_names"]] if "dim_names" in data.files else
            [f"dim{i}" for i in range(train.shape[1])]
        )
        return EntityData(
            name=name,
            train=train,
            test=test,
            test_label=label,
            val=val,
            dim_names=dim_names,
            svc=str(data["svc"]) if "svc" in data.files else name,
            inst=str(data["inst"]) if "inst" in data.files else name,
            dataset=dataset,
            timestamps_test=(
                np.asarray(data["timestamps_test"], dtype=float) if "timestamps_test" in data.files else None
            ),
            meta={
                "source": str(npz_path),
                "faults": json.loads(str(data["faults"])) if "faults" in data.files else [],
            },
        )

    entity_dir = root / name
    train_path = entity_dir / "train.csv"
    test_path = entity_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"找不到 {name} 的 Prometheus 数据：既无 {npz_path}，也无 "
            f"{train_path} / {test_path}"
        )

    train, dim_names, _ = _read_csv_matrix(train_path)
    test, test_names, label_inline = _read_csv_matrix(test_path)
    if len(test_names) != len(dim_names):
        raise ValueError(f"{name}: 训练与测试的指标列数不一致")

    label_path = entity_dir / "test_label.csv"
    if label_path.exists():
        label = _read_labels(label_path)
    elif label_inline is not None:
        label = label_inline
    else:
        raise FileNotFoundError(f"{name}: 缺少测试标签（test_label.csv 或 test.csv 的 label 列）")

    val = None
    val_path = entity_dir / "val.csv"
    if val_path.exists():
        val, _, _ = _read_csv_matrix(val_path)

    return EntityData(
        name=name,
        train=train,
        test=test,
        test_label=label,
        val=val,
        dim_names=dim_names,
        svc=name,
        inst=name,
        dataset=dataset,
        meta={"source": str(entity_dir), "step_seconds": step_seconds},
    )


# --------------------------------------------------------------------------- #
# SMAP / MSL（可选补充实验）
# --------------------------------------------------------------------------- #
def load_nasa_entity(
    root: str | Path,
    name: str,
    label_file: str | Path,
    val_ratio: float = 0.1,
) -> EntityData:
    """读取 telemanom 风格的 SMAP/MSL：``train/<name>.npy``、``test/<name>.npy``。

    telemanom 的 npy 是二维矩阵：第一列为遥测值，其后若干列为命令 one-hot。
    按异常检测领域惯例（OmniAnomaly/AnomalyTransformer 等）只取第一列作为
    单变量遥测序列，不能 ``reshape(-1, 1)``（会把多列拉直成一个超长单列）。

    标签来自 ``labeled_anomalies.csv``（anomaly_sequences 为 ``[start, end]``
    闭区间列表，0-based）。验证集切分口径与 :func:`load_smd_entity` 一致：
    从纯正常训练段尾部切出 ``val_ratio``，不参与标准化参数拟合。
    """
    root = Path(root)
    train_raw = np.load(root / "train" / f"{name}.npy").astype(float)
    test_raw = np.load(root / "test" / f"{name}.npy").astype(float)
    # 第一列 = 遥测值；兼容已被处理成 1 维的 npy
    train = train_raw[:, 0:1] if train_raw.ndim == 2 else train_raw.reshape(-1, 1)
    test = test_raw[:, 0:1] if test_raw.ndim == 2 else test_raw.reshape(-1, 1)

    label = np.zeros(test.shape[0], dtype=int)
    with open(label_file, "r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row.get("chan_id") != name:
                continue
            seq = row.get("anomaly_sequences", "")
            for start, end in re.findall(r"\[(\d+),\s*(\d+)\]", seq):
                s = int(start)
                e = int(end) + 1  # 闭区间 -> Python 左闭右开
                label[s : min(e, test.shape[0])] = 1

    val = None
    if val_ratio and val_ratio > 0:
        n_val = max(1, int(round(train.shape[0] * float(val_ratio))))
        n_val = min(n_val, max(1, train.shape[0] // 5))
        if train.shape[0] - n_val > 64:
            val = train[-n_val:]
            train = train[:-n_val]

    return EntityData(
        name=name,
        train=train,
        test=test,
        test_label=label,
        val=val,
        dim_names=["telemetry"],
        svc=name,
        inst=name,
        dataset="nasa",
        meta={
            "source": str(root),
            "split": "official",
            "val_ratio": val_ratio,
            "n_command_cols": int(train_raw.shape[1] - 1) if train_raw.ndim == 2 else 0,
        },
    )


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def available_entities(cfg: Any) -> List[str]:
    """按配置列出可用实体名。"""
    dataset = str(cfg.data.dataset).lower()
    if dataset == "smd":
        return list_smd_entities(cfg.paths.smd_root)
    if dataset == "nasa":
        root = Path(cfg.paths.nasa_root)
        if not root.is_absolute():
            root = cfg.paths.resolve(str(root))
        if not (root / "train").is_dir():
            return []
        # 与 labeled_anomalies.csv 的 chan_id 对齐，按文件 stem 枚举
        return sorted(
            p.stem for p in (root / "train").glob("*.npy")
            if (root / "test" / p.name).exists()
        )
    root = Path(
        cfg.paths.prometheus_root if dataset == "prometheus" else cfg.paths.synthetic_root
    )
    if not root.is_absolute():
        root = cfg.paths.resolve(str(root))
    if not root.exists():
        return []
    # npz 直接用文件名，csv 布局用子目录名
    names = [p.stem for p in root.glob("*.npz")]
    names += [p.name for p in root.iterdir() if p.is_dir() and (p / "train.csv").exists()]
    return sorted(set(names))


def load_entity(cfg: Any, name: str) -> EntityData:
    dataset = str(cfg.data.dataset).lower()
    if dataset == "smd":
        return load_smd_entity(cfg.paths.smd_root, name, val_ratio=cfg.data.val_ratio)
    if dataset == "nasa":
        root = Path(cfg.paths.nasa_root)
        if not root.is_absolute():
            root = cfg.paths.resolve(str(root))
        label_file = Path(cfg.paths.nasa_label_file)
        if not label_file.is_absolute():
            label_file = cfg.paths.resolve(str(label_file))
        return load_nasa_entity(
            root, name, label_file, val_ratio=cfg.data.val_ratio
        )
    if dataset == "prometheus":
        root = Path(cfg.paths.prometheus_root)
        if not root.is_absolute():
            root = cfg.paths.resolve(str(root))
        return load_prometheus_entity(
            root, name, step_seconds=cfg.data.step_seconds, dataset="prometheus"
        )
    if dataset == "synthetic":
        root = Path(cfg.paths.synthetic_root)
        if not root.is_absolute():
            root = cfg.paths.resolve(str(root))
        return load_prometheus_entity(
            root, name, step_seconds=cfg.data.step_seconds, dataset="synthetic"
        )
    raise ValueError(f"未知 dataset={dataset!r}，可选 smd / nasa / prometheus / synthetic")


def load_entities(cfg: Any, names: Optional[Sequence[str]] = None) -> List[EntityData]:
    """按配置读取实体列表；未指定时读全部。"""
    names = list(names) if names else list(cfg.data.entities or [])
    if not names:
        names = available_entities(cfg)
    if not names:
        raise FileNotFoundError(
            f"数据集 {cfg.data.dataset} 下没有找到实体，请检查 data 路径配置"
            f"（smd_root={cfg.paths.smd_root}，nasa_root={cfg.paths.nasa_root}，"
            f"prometheus_root={cfg.paths.prometheus_root}）"
        )
    return [load_entity(cfg, name) for name in names]


# --------------------------------------------------------------------------- #
# 标签 → 事件
# --------------------------------------------------------------------------- #
def labels_to_events(labels: np.ndarray, merge_gap_steps: int = 0) -> List[Tuple[int, int]]:
    """把逐点标签转成左闭右闭的事件区间列表。

    ``merge_gap_steps > 0`` 时，间隔不超过该点数的相邻事件会合并：
    SMD 的 ``interpretation_label`` 中同一故障常有多个子区间，合并后代表一次故障。
    """
    labels = np.asarray(labels).astype(int).reshape(-1)
    if labels.size == 0:
        return []
    edges = np.diff(np.concatenate(([0], (labels > 0).astype(np.int8), [0])))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    events = [[int(s), int(e)] for s, e in zip(starts, ends)]
    if merge_gap_steps > 0 and len(events) > 1:
        merged = [events[0]]
        for s, e in events[1:]:
            if s - merged[-1][1] - 1 <= merge_gap_steps:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        events = merged
    return [(int(s), int(e)) for s, e in events]


def interpretation_to_events(
    interpretation: Sequence[Tuple[int, int, List[int]]]
) -> List[Tuple[int, int]]:
    """把 ``interpretation_label`` 解析结果转成事件区间（用于案例解释）。"""
    return [(int(s), int(e)) for s, e, _ in interpretation]


def dataset_summary(entities: Sequence[EntityData]) -> List[Dict[str, Any]]:
    """表 2 所需的数据集统计（样本数、异常比例）。"""
    rows: List[Dict[str, Any]] = []
    for entity in entities:
        row = entity.stats()
        row.update({"svc": entity.svc, "inst": entity.inst})
        rows.append(row)
    return rows
