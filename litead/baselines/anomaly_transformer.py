"""Anomaly Transformer 基线的 PyTorch 复现：以关联差异作为异常判据。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..models.batching import TORCH_AVAILABLE, iter_window_batches, to_torch
from .base import BaseDetector, DetectorMeta, count_torch_params

if TORCH_AVAILABLE:  # pragma: no cover
    import torch
    from torch import nn


if TORCH_AVAILABLE:

    class _AnomalyAttention(nn.Module):
        """序列关联 + 高斯先验关联。"""

        def __init__(self, d_model: int, n_heads: int, window: int) -> None:
            super().__init__()
            self.n_heads = int(n_heads)
            self.d_model = int(d_model)
            self.window = int(window)
            self.q = nn.Linear(d_model, d_model)
            self.k = nn.Linear(d_model, d_model)
            self.v = nn.Linear(d_model, d_model)
            self.out = nn.Linear(d_model, d_model)
            self.sigma = nn.Parameter(torch.tensor(1.0))

            # 相对距离矩阵（窗口内下标差）
            idx = torch.arange(window, dtype=torch.float32)
            dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
            self.register_buffer("dist", dist, persistent=False)

        def _prior(self) -> "torch.Tensor":
            sigma = torch.clamp(self.sigma, min=1e-3)
            prior = torch.exp(-(self.dist ** 2) / (2.0 * sigma ** 2))
            return prior / prior.sum(dim=-1, keepdim=True)

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            b, w, _ = x.shape
            q = self.q(x).view(b, w, self.n_heads, -1).transpose(1, 2)
            k = self.k(x).view(b, w, self.n_heads, -1).transpose(1, 2)
            v = self.v(x).view(b, w, self.n_heads, -1).transpose(1, 2)
            series = torch.softmax(q @ k.transpose(-2, -1) / (k.shape[-1] ** 0.5), dim=-1)
            prior = self._prior().unsqueeze(0).unsqueeze(0).expand(b, self.n_heads, w, w)
            out = (series @ v).transpose(1, 2).reshape(b, w, self.d_model)
            return self.out(out), series, prior

    class _EncoderLayer(nn.Module):
        def __init__(self, d_model: int, n_heads: int, window: int, dropout: float) -> None:
            super().__init__()
            self.attn = _AnomalyAttention(d_model, n_heads, window)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
            )
            self.drop = nn.Dropout(dropout)

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            attn_out, series, prior = self.attn(self.norm1(x))
            x = x + self.drop(attn_out)
            x = x + self.drop(self.ffn(self.norm2(x)))
            return x, series, prior

    class _AnomalyTransformerNet(nn.Module):
        def __init__(self, n_features: int, d_model: int, n_heads: int, layers: int, window: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.embed = nn.Linear(n_features, d_model)
            self.layers = nn.ModuleList(
                [_EncoderLayer(d_model, n_heads, window, dropout) for _ in range(layers)]
            )
            self.head = nn.Linear(d_model, n_features)

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", List["torch.Tensor"], List["torch.Tensor"]]:
            h = self.embed(x)
            series_all, prior_all = [], []
            for layer in self.layers:
                h, series, prior = layer(h)
                series_all.append(series)
                prior_all.append(prior)
            return self.head(h), series_all, prior_all

    def _kl(p: "torch.Tensor", q: "torch.Tensor", eps: float = 1e-8) -> "torch.Tensor":
        """逐时间步 KL 散度（对最后一维求和后取 batch/head 平均）。"""
        res = torch.sum(p * (torch.log(p + eps) - torch.log(q + eps)), dim=-1)
        return torch.mean(res)


class AnomalyTransformerDetector(BaseDetector):
    name = "AnomalyTransformer"

    @property
    def display_name(self) -> str:
        return "Anomaly Transformer"

    def __init__(self, cfg: Any, n_features: int, window: int, device: str = "cpu") -> None:
        super().__init__(cfg, n_features, window, device)
        self.params_cfg = dict(cfg.baselines.get("anomaly_transformer", {}))
        self.meta = DetectorMeta(
            name=self.name, kind="torch", notes="关联差异（minimax）+ 重构误差联合打分",
            extra={"temperature": float(self.params_cfg.get("temperature", 50.0))},
        )

    # ------------------------------------------------------------------ #
    def fit(
        self,
        raw_train: np.ndarray,
        ends_train: np.ndarray,
        raw_val: Optional[np.ndarray] = None,
        ends_val: Optional[np.ndarray] = None,
        logger: Optional[Any] = None,
    ) -> "AnomalyTransformerDetector":
        self._require_torch()
        epochs = int(self.params_cfg.get("epochs", 20))
        lr = float(self.params_cfg.get("lr", 1e-4))
        k = float(self.params_cfg.get("k", 3.0))
        batch_size = int(min(int(self.cfg.train.batch_size), 32))  # 关联矩阵 W×W，显存/内存敏感
        d_model = int(self.params_cfg.get("d_model", 64))

        self.model = _AnomalyTransformerNet(
            n_features=self.n_features,
            d_model=d_model,
            n_heads=int(self.params_cfg.get("n_heads", 4)),
            layers=int(self.params_cfg.get("layers", 2)),
            window=self.window,
            dropout=float(self.cfg.model.dropout),
        ).to(self.device)

        optim_min = torch.optim.Adam(self.model.parameters(), lr=lr)
        optim_max = torch.optim.Adam(self.model.parameters(), lr=lr)
        rng = np.random.default_rng(int(self.cfg.train.seed))

        for epoch in range(epochs):
            self.model.train()
            rec_sum = 0.0
            n = 0
            for batch, _ in iter_window_batches(
                raw_train, ends_train, self.window, batch_size, shuffle=True, rng=rng
            ):
                x = to_torch(batch, self.device)
                # 三步放大差异、一步缩小差异（官方 3:1）
                for step in range(3):
                    recon, series_all, prior_all = self.model(x)
                    rec = nn.functional.mse_loss(recon, x)
                    series_loss = 0.0
                    prior_loss = 0.0
                    for series, prior in zip(series_all, prior_all):
                        prior_norm = prior / (prior.sum(dim=-1, keepdim=True) + 1e-8)
                        series_norm = series / (series.sum(dim=-1, keepdim=True) + 1e-8)
                        series_loss = series_loss + _kl(series_norm, prior_norm.detach())
                        prior_loss = prior_loss + _kl(prior_norm, series_norm.detach())
                    if step < 2:
                        loss = rec + k * prior_loss
                        optim_max.zero_grad(set_to_none=True)
                        loss.backward(retain_graph=step < 1)
                        optim_max.step()
                    else:
                        loss = rec - k * series_loss
                        optim_min.zero_grad(set_to_none=True)
                        loss.backward()
                        optim_min.step()
                    rec_sum += float(rec) * x.shape[0]
                    n += int(x.shape[0])
            if logger and (epoch % 5 == 0 or epoch == epochs - 1):
                logger.info("[AnomalyTransformer] epoch %3d/%d | rec %.6f", epoch + 1, epochs, rec_sum / max(1, n * 3))

        self.meta.params = count_torch_params(self.model)
        self.meta.extra.update({"epochs": epochs, "k": k, "d_model": d_model})
        return self

    # ------------------------------------------------------------------ #
    def score(self, raw: np.ndarray, ends: np.ndarray, batch_size: int = 32) -> np.ndarray:
        self._require_torch()
        if self.model is None:
            raise RuntimeError("AnomalyTransformer 尚未 fit")
        self.model.eval()
        temperature = float(self.params_cfg.get("temperature", 50.0))
        eps = 1e-8
        out = []
        with torch.no_grad():
            for batch, _ in iter_window_batches(raw, ends, self.window, batch_size):
                x = to_torch(batch, self.device)
                recon, series_all, prior_all = self.model(x)
                err = (x - recon) ** 2                     # (B, W, M)
                discrepancy = torch.zeros(x.shape[0], x.shape[1], device=x.device)
                for series, prior in zip(series_all, prior_all):
                    series_norm = series / (series.sum(dim=-1, keepdim=True) + eps)
                    prior_norm = prior / (prior.sum(dim=-1, keepdim=True) + eps)
                    d1 = torch.sum(series_norm * (torch.log(series_norm + eps) - torch.log(prior_norm + eps)), dim=-1)
                    d2 = torch.sum(prior_norm * (torch.log(prior_norm + eps) - torch.log(series_norm + eps)), dim=-1)
                    discrepancy += (d1 + d2).mean(dim=1)
                # 异常点的关联差异更大，权重应随差异增大（早期用 -discrepancy 会
                # 反过来压制异常点，导致事件精确率只有 0.04）。
                weight = torch.softmax(discrepancy / temperature, dim=-1)  # (B, W)
                # 逐时间步打分后再取窗口末步：直接对整窗取加权平均会把
                # 单点异常摊薄（早期实现因此阈值只有 1e-4、事件级 F1 仅 0.07）。
                # 乘 W 只是把 softmax 的 1/W 量纲还原，不改变排序。
                w_last = weight[:, -1] * float(x.shape[1])
                score = w_last * err[:, -1, :].mean(dim=1)
                out.append(score.cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


__all__ = ["AnomalyTransformerDetector"]
