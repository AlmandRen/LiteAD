"""数据预处理：时间对齐、缺失值填充、log1p、Z-score 标准化与滑动窗口。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# 时间对齐与缺失值
# --------------------------------------------------------------------------- #
def resample_to_grid(
    timestamps: Sequence[float],
    values: np.ndarray,
    step_seconds: float,
    agg: str = "mean",
) -> Tuple[np.ndarray, np.ndarray]:
    """把不规则采样重采样到统一时间网格（Prometheus 指标毫秒级抖动）。

    Parameters
    ----------
    timestamps:
        秒级时间戳（可为 float，允许乱序，内部排序）。
    values:
        形状 ``(T, M)`` 的原始指标矩阵，与 timestamps 一一对应。
    step_seconds:
        目标步长，默认 15 s。
    agg:
        ``mean`` 或 ``last``；同一网格内多个采样点的聚合方式。

    Returns
    -------
    (grid_ts, grid_values):
        ``grid_ts`` 为等间隔时间戳，``grid_values`` 中无采样的网格位置填 ``NaN``，
        交由 :func:`fill_short_gaps` 处理。
    """
    ts = np.asarray(timestamps, dtype=float)
    X = np.asarray(values, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"values 需为二维 (T, M)，得到 {X.shape}")
    if ts.size != X.shape[0]:
        raise ValueError(f"timestamps 长度 {ts.size} 与 values 行数 {X.shape[0]} 不一致")
    if ts.size == 0:
        return ts, X

    order = np.argsort(ts)
    ts, X = ts[order], X[order]

    step = float(step_seconds)
    t0 = float(ts[0])
    idx = np.floor((ts - t0) / step + 1e-9).astype(np.int64)
    n_grid = int(idx[-1]) + 1
    m = X.shape[1]

    if agg == "last":
        # 同一网格取最后一条采样
        grid = np.full((n_grid, m), np.nan, dtype=float)
        grid[idx] = X
    elif agg == "mean":
        sums = np.zeros((n_grid, m), dtype=float)
        counts = np.zeros((n_grid, 1), dtype=float)
        for col in range(m):
            sums[:, col] = np.bincount(idx, weights=X[:, col], minlength=n_grid)
        counts[:, 0] = np.bincount(idx, minlength=n_grid)
        with np.errstate(invalid="ignore", divide="ignore"):
            grid = sums / np.where(counts == 0, np.nan, counts)
    else:
        raise ValueError(f"未知聚合方式 agg={agg!r}，可选 mean / last")

    grid_ts = t0 + np.arange(n_grid, dtype=float) * step
    return grid_ts, grid


def missing_ratio(X: np.ndarray) -> np.ndarray:
    """每个序列（列）的缺失比例。"""
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return np.zeros(X.shape[1] if X.ndim == 2 else 0, dtype=float)
    return np.mean(~np.isfinite(X), axis=0)


def fill_short_gaps(X: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """前向填充连续缺失长度 ≤ ``max_gap`` 的位置。

    更长的缺失保持 ``NaN``：长时间填充会掩盖真实故障（论文 3.2 节）。
    """
    X = np.array(X, dtype=float, copy=True)
    if max_gap <= 0 or X.size == 0:
        return X
    n, m = X.shape
    for col in range(m):
        series = X[:, col]
        is_na = ~np.isfinite(series)
        if not is_na.any():
            continue
        # 连续缺失区间
        edges = np.diff(np.concatenate(([0], is_na.astype(np.int8), [0])))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]  # 不含端点
        last_valid = np.nan
        for start, end in zip(starts, ends):
            length = end - start
            if start > 0:
                last_valid = series[start - 1]
            else:
                last_valid = np.nan
            if length <= max_gap and np.isfinite(last_valid):
                series[start:end] = last_valid
    return X


def fill_remaining(X: np.ndarray) -> np.ndarray:
    """把剩余长缺失用最近有效值补齐（仅在长缺失序列已被保留时兜底）。"""
    X = np.array(X, dtype=float, copy=True)
    for col in range(X.shape[1]):
        series = X[:, col]
        is_na = ~np.isfinite(series)
        if not is_na.any():
            continue
        good = np.where(~is_na)[0]
        if good.size == 0:
            series[:] = 0.0
            continue
        # 前向 + 后向填充
        idx = np.searchsorted(good, np.arange(series.size), side="right") - 1
        idx[idx < 0] = 0
        X[:, col] = series[good[idx]]
    return X


def select_valid_dims(
    X_train: np.ndarray,
    max_missing_ratio: float = 0.10,
    min_std: float = 1e-12,
    drop_zero_var: bool = True,
) -> np.ndarray:
    """剔除缺失比例过高（以及可选的方差为零）的序列，返回保留的维度下标。

    SMD 官方口径是 38 维：部分列在单机训练段内为常量（如某些 memory 指标），
    若一律剔除会改变维度数、与论文表 1 的参数口径不一致，也会让 family_map
    的原始列号错位，因此 SMD 配置显式 ``drop_zero_var: false``。
    """
    X = np.asarray(X_train, dtype=float)
    keep = np.arange(X.shape[1])
    if X.size == 0:
        return keep

    miss = missing_ratio(X)
    keep = keep[miss <= max_missing_ratio]

    if keep.size and drop_zero_var:
        filled = fill_remaining(X[:, keep])
        std = np.nanstd(filled, axis=0)
        keep = keep[std > min_std]
    if keep.size == 0:  # 全部退化时不静默返回空表
        raise ValueError("所有序列缺失比例过高或方差为零，无法构造训练集")
    return keep


# --------------------------------------------------------------------------- #
# 重尾处理
# --------------------------------------------------------------------------- #
def skewness(X: np.ndarray) -> np.ndarray:
    """列方向偏度（Fisher 定义，样本估计）。"""
    X = np.asarray(X, dtype=float)
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    safe = np.where(sd > 0, sd, np.nan)
    return np.nanmean(((X - mu) / safe) ** 3, axis=0)


def select_log1p_dims(
    X: np.ndarray, skew_threshold: float = 1.0, require_nonnegative: bool = True
) -> List[int]:
    """选出需要做 ``log(1+x)`` 的重尾维度（偏度 > 阈值且取值非负）。"""
    X = np.asarray(X, dtype=float)
    skew = skewness(X)
    dims: List[int] = []
    for col in range(X.shape[1]):
        s = skew[col]
        if not np.isfinite(s) or s <= skew_threshold:
            continue
        if require_nonnegative and np.nanmin(X[:, col]) < 0:
            continue
        dims.append(col)
    return dims


# --------------------------------------------------------------------------- #
# 标准化
# --------------------------------------------------------------------------- #
@dataclass
class Standardizer:
    """Z-score 标准化参数容器（仅由训练集拟合）。"""

    mean: np.ndarray
    std: np.ndarray
    eps: float = 1e-8

    @classmethod
    def fit(cls, X: np.ndarray, eps: float = 1e-8) -> "Standardizer":
        X = np.asarray(X, dtype=float)
        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        # 方差为零的列在预处理阶段应已被剔除；这里再兜底一次，避免除零
        std = np.where(std > eps, std, 1.0)
        return cls(mean=mean, std=std, eps=eps)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean) / (self.std + self.eps)

    def inverse_transform(self, Xn: np.ndarray) -> np.ndarray:
        return np.asarray(Xn, dtype=float) * (self.std + self.eps) + self.mean

    def to_dict(self) -> Dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "eps": self.eps}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Standardizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=float),
            std=np.asarray(d["std"], dtype=float),
            eps=float(d.get("eps", 1e-8)),
        )


# --------------------------------------------------------------------------- #
# 滑窗
# --------------------------------------------------------------------------- #
def window_count(n_points: int, window: int, stride: int = 1) -> int:
    if n_points < window:
        return 0
    return 1 + (n_points - window) // max(1, int(stride))


def window_ends(n_points: int, window: int, stride: int = 1, offset: int = 0) -> np.ndarray:
    """每个窗口的最后一个采样点下标（相对整段数据的绝对下标）。"""
    if n_points < window:
        return np.zeros(0, dtype=np.int64)
    starts = np.arange(0, n_points - window + 1, max(1, int(stride)), dtype=np.int64)
    return starts + window - 1 + int(offset)


def build_windows(raw: np.ndarray, window: int, stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """构造滑窗视图。

    Returns
    -------
    (windows, ends):
        ``windows`` 形状 ``(n, window, M)``，是 ``raw`` 的只读视图（不复制内存，
        SMD 708k 点上按步长 1 展开也不会爆内存）；``ends`` 为每个窗口末端下标。
    """
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2:
        raise ValueError(f"raw 需为二维 (T, M)，得到 {raw.shape}")
    n_points, m = raw.shape
    if n_points < window:
        return np.zeros((0, window, m), dtype=float), np.zeros(0, dtype=np.int64)

    sw = np.lib.stride_tricks.sliding_window_view(raw, window_shape=window, axis=0)
    # sw: (T-W+1, M, W) -> (n, W, M)
    sw = sw[:: max(1, int(stride))]
    windows = np.transpose(sw, (0, 2, 1))
    ends = window_ends(n_points, window, stride)
    return windows, ends


def iter_batches(array: np.ndarray, batch_size: int) -> Any:
    """按批遍历二维/多维数组的第一维。"""
    n = len(array)
    for start in range(0, n, batch_size):
        yield array[start : start + batch_size]


# --------------------------------------------------------------------------- #
# 预处理流水线
# --------------------------------------------------------------------------- #
@dataclass
class Preprocessor:
    """与配置绑定的预处理流水线，可序列化以便测试集复用训练期参数。"""

    window: int = 60
    train_stride: int = 5
    eval_stride: int = 1
    max_missing_ratio: float = 0.10
    drop_zero_var: bool = True
    forward_fill_max_gap: int = 2
    log1p: Any = "auto"
    log1p_skew_threshold: float = 1.0
    eps: float = 1e-8
    step_seconds: float = 15.0

    # 拟合得到的参数
    kept_dims: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    log1p_dims: List[int] = field(default_factory=list)
    scaler: Optional[Standardizer] = None

    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg: Any) -> "Preprocessor":
        d = cfg.data
        return cls(
            window=int(d.window),
            train_stride=int(d.train_stride),
            eval_stride=int(d.eval_stride),
            max_missing_ratio=float(d.max_missing_ratio),
            drop_zero_var=bool(getattr(d, "drop_zero_var", True)),
            forward_fill_max_gap=int(d.forward_fill_max_gap),
            log1p=d.log1p,
            log1p_skew_threshold=float(d.log1p_skew_threshold),
            eps=float(d.eps),
            step_seconds=float(d.step_seconds),
        )

    # ------------------------------------------------------------------ #
    def fit(self, X_raw: np.ndarray, timestamps: Optional[np.ndarray] = None) -> "Preprocessor":
        """仅用训练数据拟合：剔维、选 log1p 维度、计算均值方差。"""
        X = np.asarray(X_raw, dtype=float)
        if timestamps is not None and len(timestamps) == len(X):
            _, X = resample_to_grid(timestamps, X, self.step_seconds)

        self.kept_dims = select_valid_dims(
            X, self.max_missing_ratio, drop_zero_var=self.drop_zero_var
        )
        X = X[:, self.kept_dims]
        X = fill_short_gaps(X, self.forward_fill_max_gap)
        remaining_na = ~np.isfinite(X)
        if remaining_na.any():
            X = fill_remaining(X)

        # 重尾维度选择
        if self.log1p is True or str(self.log1p).lower() == "true":
            self.log1p_dims = list(range(X.shape[1]))
        elif self.log1p is False or str(self.log1p).lower() == "false":
            self.log1p_dims = []
        else:
            self.log1p_dims = select_log1p_dims(X, self.log1p_skew_threshold)

        X = self._apply_log1p(X)
        self.scaler = Standardizer.fit(X, eps=self.eps)
        return self

    def transform(self, X_raw: np.ndarray, timestamps: Optional[np.ndarray] = None) -> np.ndarray:
        """应用训练期参数，返回标准化后的矩阵 ``(T, M')``。"""
        if self.scaler is None:
            raise RuntimeError("Preprocessor 尚未 fit，不能调用 transform")
        X = np.asarray(X_raw, dtype=float)
        if timestamps is not None and len(timestamps) == len(X):
            _, X = resample_to_grid(timestamps, X, self.step_seconds)

        X = X[:, self.kept_dims]
        X = fill_short_gaps(X, self.forward_fill_max_gap)
        if (~np.isfinite(X)).any():
            X = fill_remaining(X)
        X = self._apply_log1p(X)
        return self.scaler.transform(X)

    def inverse_transform(self, Xn: np.ndarray) -> np.ndarray:
        """还原到原始量纲（用于案例图与可解释性输出）。"""
        if self.scaler is None:
            raise RuntimeError("Preprocessor 尚未 fit，不能调用 inverse_transform")
        X = self.scaler.inverse_transform(Xn)
        if self.log1p_dims:
            X = np.array(X, copy=True)
            X[:, self.log1p_dims] = np.expm1(X[:, self.log1p_dims])
        return X

    def _apply_log1p(self, X: np.ndarray) -> np.ndarray:
        if not self.log1p_dims:
            return X
        X = np.array(X, copy=True)
        X[:, self.log1p_dims] = np.log1p(np.maximum(X[:, self.log1p_dims], 0.0))
        return X

    # ------------------------------------------------------------------ #
    def windows(self, normalized: np.ndarray, stride: int) -> Tuple[np.ndarray, np.ndarray]:
        """在标准化矩阵上构造滑窗，返回 ``(windows, ends)``（均为视图）。"""
        return build_windows(normalized, self.window, stride)

    @property
    def mean(self) -> np.ndarray:
        assert self.scaler is not None
        return self.scaler.mean

    @property
    def std(self) -> np.ndarray:
        assert self.scaler is not None
        return self.scaler.std

    @property
    def n_features(self) -> int:
        return int(self.kept_dims.size)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window": self.window,
            "train_stride": self.train_stride,
            "eval_stride": self.eval_stride,
            "max_missing_ratio": self.max_missing_ratio,
            "forward_fill_max_gap": self.forward_fill_max_gap,
            "log1p": self.log1p,
            "log1p_skew_threshold": self.log1p_skew_threshold,
            "eps": self.eps,
            "step_seconds": self.step_seconds,
            "kept_dims": self.kept_dims.tolist(),
            "log1p_dims": list(self.log1p_dims),
            "scaler": self.scaler.to_dict() if self.scaler is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Preprocessor":
        obj = cls(
            window=int(d["window"]),
            train_stride=int(d.get("train_stride", 5)),
            eval_stride=int(d.get("eval_stride", 1)),
            max_missing_ratio=float(d.get("max_missing_ratio", 0.10)),
            forward_fill_max_gap=int(d.get("forward_fill_max_gap", 2)),
            log1p=d.get("log1p", "auto"),
            log1p_skew_threshold=float(d.get("log1p_skew_threshold", 1.0)),
            eps=float(d.get("eps", 1e-8)),
            step_seconds=float(d.get("step_seconds", 15.0)),
        )
        obj.kept_dims = np.asarray(d.get("kept_dims", []), dtype=np.int64)
        obj.log1p_dims = list(d.get("log1p_dims", []))
        obj.scaler = Standardizer.from_dict(d["scaler"]) if d.get("scaler") else None
        return obj

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# 评估用分数回填
# --------------------------------------------------------------------------- #
def expand_scores(
    scores: np.ndarray,
    ends: np.ndarray,
    length: int,
    fill: str = "ffill",
) -> np.ndarray:
    """把「每窗口一个分数」还原成逐点序列。

    窗口分数归属其最后一个采样点（与 OmniAnomaly 的预测输出对齐方式一致）。
    ``stride > 1`` 时未被覆盖的点用前向填充（``fill="ffill"``）或线性插值。
    """
    out = np.full(int(length), np.nan, dtype=float)
    idx = np.asarray(ends, dtype=np.int64)
    idx = idx[(idx >= 0) & (idx < length)]
    out[idx] = np.asarray(scores, dtype=float)[: idx.size]

    if np.all(np.isfinite(out)):
        return out

    if fill == "ffill":
        last = np.nan
        for i in range(out.size):
            if np.isfinite(out[i]):
                last = out[i]
            elif np.isfinite(last):
                out[i] = last
        # 头部无覆盖时用首个有效值回填
        first = out[np.where(np.isfinite(out))[0][0]] if np.isfinite(out).any() else 0.0
        out[~np.isfinite(out)] = first
    elif fill == "linear":
        good = np.where(np.isfinite(out))[0]
        if good.size == 0:
            out[:] = 0.0
        else:
            out = np.interp(np.arange(out.size), good, out[good])
    else:
        raise ValueError(f"未知 fill={fill!r}")
    return out
