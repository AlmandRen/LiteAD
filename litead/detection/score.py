"""异常评分：按指标标准化的重构误差及多尺度分数融合。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..models.batching import TORCH_AVAILABLE, iter_window_batches, to_torch

if TORCH_AVAILABLE:  # pragma: no cover
    import torch


# --------------------------------------------------------------------------- #
# 纯 numpy 计算
# --------------------------------------------------------------------------- #
def standardized_score(
    recon: np.ndarray,
    target: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    eps: float = 1e-8,
    reduce: str = "mean",
) -> np.ndarray:
    """按 3.3 节公式计算逐窗口异常分数。

    Parameters
    ----------
    recon, target:
        同形状数组，最后一个维度为指标维。
    sigma:
        可选，训练集各指标标准差 ``σ_m``；为 ``None`` 时视为输入已在标准化空间。
    reduce:
        ``mean``（论文口径）或 ``max``（可选更敏感的聚合方式）。
    """
    recon = np.asarray(recon, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    residual = target - recon
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=np.float64)
        residual = residual / (np.sqrt(sigma ** 2 + eps))
    residual_sq = residual ** 2
    if reduce == "mean":
        return residual_sq.mean(axis=-1)
    if reduce == "max":
        return residual_sq.max(axis=-1)
    raise ValueError(f"未知 reduce={reduce!r}")


# --------------------------------------------------------------------------- #
# 模型推理打分
# --------------------------------------------------------------------------- #
def score_stream(
    model: Any,
    raw: np.ndarray,
    ends: np.ndarray,
    window: int,
    batch_size: int = 256,
    device: str = "cpu",
    collect_dims: bool = True,
    sigma: Optional[np.ndarray] = None,
    eps: float = 1e-8,
    reduce: str = "mean",
    predict_fn: Optional[Any] = None,
) -> Dict[str, np.ndarray]:
    """对整段数据逐窗口打分。

    Parameters
    ----------
    model:
        学生模型（也可是教师，用于强基线对比）。
    raw:
        标准化后的矩阵 ``(T, M)``。
    ends:
        窗口末端下标（通常由 ``window_ends(T, W, stride)`` 得到）。
    collect_dims:
        是否额外返回逐维度残差贡献 ``(n, M)``，供同源合并判定主导指标族。

    Returns
    -------
    dict:
        ``scores`` ``(n,)``；``dim_residual`` ``(n, M)``（可选）。
    """
    if not TORCH_AVAILABLE:
        raise ImportError("模型打分需要 PyTorch")
    if predict_fn is None:
        def predict_fn(model: Any, x: Any) -> Any:
            return model(x)

    raw = np.asarray(raw, dtype=np.float32)
    ends = np.asarray(ends, dtype=np.int64)
    n = len(ends)
    scores = np.zeros(n, dtype=np.float64)
    scores_peak = np.zeros(n, dtype=np.float64)
    dim_residual = np.zeros((n, raw.shape[1]), dtype=np.float32) if collect_dims else None

    model.eval()
    with torch.no_grad():
        offset = 0
        for batch, _ in iter_window_batches(raw, ends, window, batch_size):
            x = to_torch(batch, device=device)
            recon = predict_fn(model, x)
            if isinstance(recon, dict):
                recon = recon["recon"]
            resid = (x - recon).detach().cpu().numpy()
            if sigma is not None:
                resid = resid / np.sqrt(np.asarray(sigma, dtype=np.float64) ** 2 + eps)
            r2 = resid ** 2
            # 逐窗口分数
            if reduce == "mean":
                batch_scores = np.mean(r2, axis=(1, 2))
            elif reduce == "max":
                batch_scores = np.max(r2, axis=(1, 2))
            else:
                raise ValueError(f"未知 reduce={reduce!r}")
            # 峰值分支：先对时间取最大，再对指标取平均（短时异常不被窗口平均稀释）
            batch_peak = np.mean(np.max(r2, axis=1), axis=1)
            scores[offset : offset + len(batch_scores)] = batch_scores
            scores_peak[offset : offset + len(batch_scores)] = batch_peak
            if collect_dims:
                # 时间维平均后的逐指标残差贡献
                dim_residual[offset : offset + len(batch_scores)] = np.mean(r2, axis=1)
            offset += len(batch_scores)

    out: Dict[str, np.ndarray] = {"scores": scores, "scores_peak": scores_peak}
    if collect_dims and dim_residual is not None:
        out["dim_residual"] = dim_residual
    return out


def score_matrix(
    recon: np.ndarray,
    target: np.ndarray,
    sigma: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """离线（已有重构结果）版本的打分，便于单元测试。"""
    recon = np.asarray(recon)
    target = np.asarray(target)
    residual_sq = (target - recon) ** 2
    if sigma is not None:
        residual_sq = residual_sq / (np.asarray(sigma) ** 2 + 1e-8)
    return {
        "scores": residual_sq.mean(axis=tuple(range(1, residual_sq.ndim))),
        "dim_residual": residual_sq.mean(axis=1) if residual_sq.ndim >= 3 else residual_sq,
    }


@dataclass
class ScorePack:
    """打分结果容器：逐窗口分数 + 窗口末端下标 + 可选维度贡献。"""

    scores: np.ndarray
    ends: np.ndarray
    dim_residual: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(self.scores.size)


@dataclass
class ScoreFusion:
    """多尺度重构分数的稳健融合。

    两条分支：

    * ``win``：窗口内所有时间步的平均重构误差（对持续异常敏感）；
    * ``peak``：窗口内逐指标最大重构误差，再对指标取平均（对短时/尖峰异常敏感）。

    两条分支量纲不同，先用**正常验证集**的中位数/MAD 做稳健标准化，再等权相加。
    融合参数只由验证集拟合，不使用测试标签；测试阈值仍按 q96 无标签分位数重校准。
    """

    win_median: float = 0.0
    win_scale: float = 1.0
    peak_median: float = 0.0
    peak_scale: float = 1.0
    peak_weight: float = 1.0

    @staticmethod
    def _median_mad(x: np.ndarray) -> tuple[float, float]:
        x = np.asarray(x, dtype=float).reshape(-1)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return 0.0, 1.0
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med))) * 1.4826
        return med, max(mad, 1e-9)

    @classmethod
    def fit(cls, win: np.ndarray, peak: np.ndarray,
            peak_weight: float = 1.0) -> "ScoreFusion":
        wm, ws = cls._median_mad(win)
        pm, ps = cls._median_mad(peak)
        return cls(win_median=wm, win_scale=ws, peak_median=pm,
                   peak_scale=ps, peak_weight=float(peak_weight))

    def transform(self, win: np.ndarray, peak: np.ndarray) -> np.ndarray:
        win = np.asarray(win, dtype=float)
        peak = np.asarray(peak, dtype=float)
        return ((win - self.win_median) / self.win_scale
                + self.peak_weight * (peak - self.peak_median) / self.peak_scale)

    def to_dict(self) -> Dict[str, float]:
        return {
            "win_median": self.win_median,
            "win_scale": self.win_scale,
            "peak_median": self.peak_median,
            "peak_scale": self.peak_scale,
            "peak_weight": self.peak_weight,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScoreFusion":
        return cls(**{k: float(d[k]) for k in (
            "win_median", "win_scale", "peak_median", "peak_scale", "peak_weight"
        ) if k in d})


def top_dims(dim_residual_row: np.ndarray, k: int = 1) -> Sequence[int]:
    """取残差贡献最大的 ``k`` 个指标维度。"""
    row = np.asarray(dim_residual_row, dtype=float).reshape(-1)
    if row.size == 0:
        return []
    order = np.argsort(row)[::-1]
    return [int(i) for i in order[: max(1, int(k))]]


__all__ = ["ScoreFusion", "ScorePack", "score_matrix", "score_stream",
           "standardized_score", "top_dims"]
