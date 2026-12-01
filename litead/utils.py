"""通用工具：日志、随机种子、目录、JSON/CSV 读写与计时。"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

_LOGGERS: Dict[str, logging.Logger] = {}


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
def get_logger(
    name: str = "litead",
    log_file: Optional[str | os.PathLike[str]] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """返回配置好的 logger；同名只初始化一次，避免重复 Handler。"""
    key = f"{name}:{log_file}"
    if key in _LOGGERS:
        return _LOGGERS[key]

    logger = logging.getLogger(key)
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    stream = logging.StreamHandler(stream=sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(p, encoding="utf-8")
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    _LOGGERS[key] = logger
    return logger


def banner(logger: logging.Logger, title: str) -> None:
    logger.info("=" * 72)
    logger.info(title)
    logger.info("=" * 72)


# --------------------------------------------------------------------------- #
# 随机性
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """固定 numpy / random / torch（若可用）的随机种子。"""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch  # noqa: WPS433

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# 目录与文件
# --------------------------------------------------------------------------- #
def ensure_dir(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: str | os.PathLike[str], obj: Any) -> Path:
    """原子写 JSON，避免中断产生半个文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")
    tmp.replace(p)
    return p


def load_json(path: str | os.PathLike[str]) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"不可序列化类型：{type(obj)!r}")


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def write_csv(
    path: str | os.PathLike[str],
    rows: Sequence[Dict[str, Any]],
    fieldnames: Optional[Sequence[str]] = None,
    append: bool = False,
) -> Path:
    """写 CSV。列顺序由 ``fieldnames`` 决定，缺省取所有行 key 的并集。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows and append and p.exists():
        return p

    if fieldnames is None:
        seen: List[str] = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.append(key)
        fieldnames = seen

    exists = p.exists() and p.stat().st_size > 0
    mode = "a" if (append and exists) else "w"
    with open(p, mode, newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
        for row in rows:
            writer.writerow({k: _format_cell(row.get(k)) for k in fieldnames})
    return p


def read_csv(path: str | os.PathLike[str]) -> List[Dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv_merged(
    path: str | os.PathLike[str],
    rows: Sequence[Dict[str, Any]],
    fieldnames: Optional[Sequence[str]] = None,
    key_fields: Sequence[str] = ("dataset", "method"),
) -> Path:
    """按 ``key_fields`` 合并写 CSV：同键的新行覆盖旧行，其余旧行保留。

    用于“分多次跑实验”：先跑 2024 种子、再跑 2025 种子时，
    不会把上一次的 ``detection.csv`` / ``entity_level.csv`` 整表覆盖掉。
    """
    p = Path(path)
    old: List[Dict[str, Any]] = read_csv(p) if p.exists() and p.stat().st_size > 0 else []

    def _key(row: Dict[str, Any]) -> tuple:
        return tuple(str(row.get(k, "")) for k in key_fields)

    merged: Dict[tuple, Dict[str, Any]] = {_key(r): r for r in old}
    for row in rows:
        merged[_key(row)] = row
    return write_csv(p, list(merged.values()), fieldnames)


def coerce_numeric(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把从 CSV 读回来的字符串尽量还原成数值，供再次聚合使用。"""
    out: List[Dict[str, Any]] = []
    for row in rows:
        parsed: Dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, str):
                text = value.strip()
                if text == "":
                    parsed[key] = value
                else:
                    try:
                        parsed[key] = float(text)
                    except ValueError:
                        parsed[key] = value
            else:
                parsed[key] = value
        out.append(parsed)
    return out


def _format_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        if not np.isfinite(value):
            return "nan"
        return f"{value:.6g}"
    if isinstance(value, (np.floating,)):
        return _format_cell(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (list, tuple, set)):
        return ";".join(str(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return value


# --------------------------------------------------------------------------- #
# 计时
# --------------------------------------------------------------------------- #
@contextmanager
def timer(name: str = "task", logger: Optional[logging.Logger] = None) -> Iterator[Dict[str, float]]:
    box: Dict[str, float] = {"seconds": 0.0}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - t0
        if logger is not None:
            logger.info("%s 完成，耗时 %.2f s", name, box["seconds"])


def human_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.2f}h"


# --------------------------------------------------------------------------- #
# 杂项
# --------------------------------------------------------------------------- #
def fmt(value: Any, digits: int = 4) -> str:
    """指标格式化，供控制台表格使用。"""
    if isinstance(value, float):
        return "nan" if not np.isfinite(value) else f"{value:.{digits}f}"
    return str(value)


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    """返回均值与样本标准差（n<2 时标准差记 0，便于单实体调试）。"""
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def chunks(seq: Iterable[Any], size: int) -> Iterator[List[Any]]:
    buf: List[Any] = []
    for item in seq:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator is None or denominator == 0 or not np.isfinite(denominator):
        return default
    return float(numerator) / float(denominator)


def jsonable(obj: Any) -> Any:
    """递归转换为可 JSON 序列化的结构。"""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj
