"""基线检测器的统一接口：fit/score 约定与统一阈值口径。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from ..models.batching import TORCH_AVAILABLE, iter_window_batches, to_torch


@dataclass
class DetectorMeta:
    name: str
    kind: str = "torch"           # torch | sklearn | external
    params: int = 0
    macs_per_window: float = 0.0
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseDetector:
    """基线接口。"""

    name: str = "base"
    kind: str = "torch"
    needs_torch: bool = True

    def __init__(self, cfg: Any, n_features: int, window: int, device: str = "cpu") -> None:
        self.cfg = cfg
        self.n_features = int(n_features)
        self.window = int(window)
        self.device = str(device)
        self.model: Any = None
        self.meta = DetectorMeta(name=self.name, kind=self.kind)
        self.history: Dict[str, Any] = {}

    @property
    def display_name(self) -> str:
        """方法在结果表中的显示名称。"""
        return str(self.name)

    # ------------------------------------------------------------------ #
    def fit(
        self,
        raw_train: np.ndarray,
        ends_train: np.ndarray,
        raw_val: Optional[np.ndarray] = None,
        ends_val: Optional[np.ndarray] = None,
        logger: Optional[Any] = None,
    ) -> "BaseDetector":
        raise NotImplementedError

    def score(
        self,
        raw: np.ndarray,
        ends: np.ndarray,
        batch_size: int = 256,
    ) -> np.ndarray:
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    def complexity(self) -> Dict[str, float]:
        return {
            "params": int(self.meta.params),
            "macs_per_window": float(self.meta.macs_per_window),
        }

    def describe(self) -> Dict[str, Any]:
        return {
            "method": self.name,
            "kind": self.kind,
            "params": int(self.meta.params),
            "macs_per_window": float(self.meta.macs_per_window),
            "notes": self.meta.notes,
            **self.meta.extra,
        }

    # ------------------------------------------------------------------ #
    def _require_torch(self) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError(
                f"{self.name} 需要 PyTorch：pip install torch "
                "（CPU 版：--index-url https://download.pytorch.org/whl/cpu）"
            )


def count_torch_params(model: Any) -> int:
    if not TORCH_AVAILABLE or model is None:
        return 0
    return int(sum(p.numel() for p in model.parameters()))


def batch_flatten(raw: np.ndarray, ends: np.ndarray, window: int, batch_size: int) -> Any:
    """按批产出展平窗口 ``(B, W*M)``。"""
    for batch, chunk in iter_window_batches(raw, ends, window, batch_size):
        yield batch.reshape(len(batch), -1), chunk


__all__ = ["BaseDetector", "DetectorMeta", "batch_flatten", "count_torch_params"]
