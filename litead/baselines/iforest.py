"""孤立森林基线：使用与 LiteAD 相同的窗口展开特征打分。"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .base import BaseDetector, DetectorMeta, batch_flatten


class IForestDetector(BaseDetector):
    name = "iForest"
    kind = "sklearn"
    needs_torch = False

    def __init__(self, cfg: Any, n_features: int, window: int, device: str = "cpu") -> None:
        super().__init__(cfg, n_features, window, device)
        self.params_cfg = dict(cfg.baselines.get("iforest", {}))
        self.meta = DetectorMeta(name=self.name, kind=self.kind, notes="窗口展开 + 孤立森林")

    def fit(
        self,
        raw_train: np.ndarray,
        ends_train: np.ndarray,
        raw_val: Optional[np.ndarray] = None,
        ends_val: Optional[np.ndarray] = None,
        logger: Optional[Any] = None,
    ) -> "IForestDetector":
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError as exc:  # pragma: no cover
            raise ImportError("iForest 需要 scikit-learn：pip install scikit-learn") from exc

        X = np.concatenate(
            [flat for flat, _ in batch_flatten(raw_train, ends_train, self.window, 4096)], axis=0
        )
        self.model = IsolationForest(
            n_estimators=int(self.params_cfg.get("n_estimators", 200)),
            max_samples=self.params_cfg.get("max_samples", 256),
            contamination="auto",
            random_state=int(self.params_cfg.get("random_state", 2024)),
            n_jobs=-1,
        )
        self.model.fit(X)

        n_nodes = int(sum(est.tree_.node_count for est in self.model.estimators_))
        self.meta.params = n_nodes
        self.meta.macs_per_window = float(n_nodes * np.log2(max(2, self.window * self.n_features)) * 2)
        self.meta.extra = {
            "n_estimators": int(self.params_cfg.get("n_estimators", 200)),
            "max_samples": self.params_cfg.get("max_samples", 256),
            "n_nodes": n_nodes,
        }
        if logger:
            logger.info("[iForest] 训练完成：%d 棵树，%d 节点", len(self.model.estimators_), n_nodes)
        return self

    def score(self, raw: np.ndarray, ends: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("iForest 尚未 fit")
        scores = []
        for flat, _ in batch_flatten(raw, ends, self.window, batch_size):
            scores.append(-self.model.score_samples(flat))
        return np.concatenate(scores) if scores else np.zeros(0)


__all__ = ["IForestDetector"]
