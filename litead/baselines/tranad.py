"""TranAD 基线的 PyTorch 复现：两阶段对抗式训练与焦点加权重构。"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from ..models.batching import TORCH_AVAILABLE, iter_window_batches, to_torch
from .base import BaseDetector, DetectorMeta, count_torch_params

if TORCH_AVAILABLE:  # pragma: no cover
    import torch
    from torch import nn


if TORCH_AVAILABLE:

    class _PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 2048) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                            * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div)
            pe[:, 1::2] = torch.cos(position * div[: pe[:, 1::2].shape[1]])
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return x + self.pe[:, : x.shape[1]]

    class _TranADNet(nn.Module):
        def __init__(self, n_features: int, d_model: int = 64, n_heads: int = 4, dropout: float = 0.1) -> None:
            super().__init__()
            self.embed = nn.Linear(n_features, d_model)
            self.pos = _PositionalEncoding(d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=dropout, batch_first=True, activation="gelu",
            )
            dec_layer = nn.TransformerDecoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=dropout, batch_first=True, activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
            self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
            self.head = nn.Linear(d_model, n_features)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            memory = self.encoder(self.pos(self.embed(x)))
            out = self.decoder(self.pos(self.embed(x)), memory)
            return self.head(out)


class TranADDetector(BaseDetector):
    name = "TranAD"

    def __init__(self, cfg: Any, n_features: int, window: int, device: str = "cpu") -> None:
        super().__init__(cfg, n_features, window, device)
        self.params_cfg = dict(cfg.baselines.get("tranad", {}))
        self.meta = DetectorMeta(name=self.name, kind="torch", notes="Transformer 自编码器 + 两阶段焦点训练")

    def fit(
        self,
        raw_train: np.ndarray,
        ends_train: np.ndarray,
        raw_val: Optional[np.ndarray] = None,
        ends_val: Optional[np.ndarray] = None,
        logger: Optional[Any] = None,
    ) -> "TranADDetector":
        self._require_torch()
        epochs = int(self.params_cfg.get("epochs", 30))
        lr = float(self.params_cfg.get("lr", 1e-3))
        phase1 = int(max(1, round(epochs * float(self.params_cfg.get("phase1_ratio", 0.3)))))
        batch_size = int(self.cfg.train.batch_size)

        self.model = _TranADNet(
            n_features=self.n_features,
            d_model=int(self.params_cfg.get("d_model", 64)),
            n_heads=int(self.params_cfg.get("n_heads", 4)),
            dropout=float(self.cfg.model.dropout),
        ).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        rng = np.random.default_rng(int(self.cfg.train.seed))

        for epoch in range(epochs):
            self.model.train()
            loss_sum = 0.0
            n = 0
            for batch, _ in iter_window_batches(
                raw_train, ends_train, self.window, batch_size, shuffle=True, rng=rng
            ):
                x = to_torch(batch, self.device)
                recon = self.model(x)
                err = (x - recon) ** 2
                if epoch < phase1:
                    loss = err.mean()
                else:
                    with torch.no_grad():
                        focus = err / (err.sum(dim=(1, 2), keepdim=True) + 1e-9)
                    loss = (err * (1.0 + focus)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.train.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg.train.grad_clip))
                optimizer.step()
                loss_sum += float(loss) * x.shape[0]
                n += int(x.shape[0])
            if logger and (epoch % 5 == 0 or epoch == epochs - 1):
                logger.info("[TranAD] epoch %3d/%d | loss %.6f", epoch + 1, epochs, loss_sum / max(1, n))

        self.meta.params = count_torch_params(self.model)
        self.meta.extra = {"d_model": int(self.params_cfg.get("d_model", 64)), "epochs": epochs}
        return self

    def score(self, raw: np.ndarray, ends: np.ndarray, batch_size: int = 128) -> np.ndarray:
        self._require_torch()
        if self.model is None:
            raise RuntimeError("TranAD 尚未 fit")
        self.model.eval()
        out = []
        with torch.no_grad():
            for batch, _ in iter_window_batches(raw, ends, self.window, batch_size):
                x = to_torch(batch, self.device)
                recon = self.model(x)
                err = (x - recon) ** 2
                focus = err / (err.sum(dim=(1, 2), keepdim=True) + 1e-9)
                out.append(((1.0 + focus) * err).mean(dim=(1, 2)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


__all__ = ["TranADDetector"]
