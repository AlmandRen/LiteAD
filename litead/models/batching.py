"""滑窗批处理工具：按需从原始矩阵切片组 batch，避免物化全部窗口。"""

from __future__ import annotations

from typing import Iterator, Optional, Sequence, Tuple

import numpy as np

TORCH_AVAILABLE = False
try:  # pragma: no cover
    import torch

    TORCH_AVAILABLE = True
except Exception:
    pass


def gather_windows(raw: np.ndarray, ends: np.ndarray, window: int) -> np.ndarray:
    """按窗口末端下标取窗口，返回 ``(B, W, M)``。"""
    raw = np.asarray(raw, dtype=np.float32)
    out = np.empty((len(ends), int(window), raw.shape[1]), dtype=np.float32)
    for i, end in enumerate(np.asarray(ends, dtype=np.int64)):
        if end + 1 < window:
            raise ValueError(f"窗口末端下标 {end} 小于窗口长度 {window}")
        out[i] = raw[end - window + 1 : end + 1]
    return out


def iter_window_batches(
    raw: np.ndarray,
    ends: np.ndarray,
    window: int,
    batch_size: int,
    shuffle: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """按批产出 ``(batch_windows, batch_ends)``。"""
    ends = np.asarray(ends, dtype=np.int64)
    if shuffle:
        rng = rng or np.random.default_rng(0)
        ends = ends[rng.permutation(ends.size)]
    bs = max(1, int(batch_size))
    for start in range(0, ends.size, bs):
        chunk = ends[start : start + bs]
        yield gather_windows(raw, chunk, window), chunk


def to_torch(x: np.ndarray, device: str = "cpu") -> "torch.Tensor":
    if not TORCH_AVAILABLE:
        raise ImportError("需要 PyTorch")
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)


def flatten(windows: np.ndarray) -> np.ndarray:
    """``(B, W, M) -> (B, W*M)``，供 iForest / USAD 等按窗口展开特征的方法使用。"""
    return np.asarray(windows, dtype=np.float64).reshape(len(windows), -1)


def count_params_of_module(module: object) -> int:
    if not TORCH_AVAILABLE:
        return 0
    return int(sum(p.numel() for p in module.parameters()))
