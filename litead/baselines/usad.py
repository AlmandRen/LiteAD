"""USAD 基线的 PyTorch 复现：共享编码器的双自编码器对抗训练。"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ..models.batching import TORCH_AVAILABLE, iter_window_batches, to_torch
from .base import BaseDetector, DetectorMeta, count_torch_params

if TORCH_AVAILABLE:  # pragma: no cover
    import torch
    from torch import nn


if TORCH_AVAILABLE:

    class _USADNet(nn.Module):
        def __init__(self, in_size: int, latent: int = 40, dropout: float = 0.0) -> None:
            super().__init__()
            h1 = max(8, in_size // 2)
            h2 = max(4, in_size // 4)
            self.w1 = nn.Linear(in_size, h1)
            self.w2 = nn.Linear(h1, h2)
            self.w3 = nn.Linear(h2, latent)
            self.w4 = nn.Linear(latent, h2)
            self.w5 = nn.Linear(h2, h1)
            self.w6 = nn.Linear(h1, in_size)   # AE1 输出
            self.w7 = nn.Linear(h1, in_size)   # AE2 输出（共享 w4/w5）
            self.act = nn.ReLU()
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        def encode(self, x: "torch.Tensor") -> "torch.Tensor":
            z = self.drop(self.act(self.w1(x)))
            z = self.drop(self.act(self.w2(z)))
            return self.drop(self.act(self.w3(z)))

        def decode1(self, z: "torch.Tensor") -> "torch.Tensor":
            h = self.drop(self.act(self.w4(z)))
            h = self.drop(self.act(self.w5(h)))
            return self.w6(h)

        def decode2(self, z: "torch.Tensor") -> "torch.Tensor":
            h = self.drop(self.act(self.w4(z)))
            h = self.drop(self.act(self.w5(h)))
            return self.w7(h)

        def forward(self, x: "torch.Tensor") -> Any:
            z = self.encode(x)
            x1 = self.decode1(z)
            z1 = self.encode(x1)
            x2 = self.decode2(z)          # AE2(x)
            x3 = self.decode2(z1)         # AE2(AE1(x))
            return x1, x2, x3


class USADDetector(BaseDetector):
    name = "USAD"

    def __init__(self, cfg: Any, n_features: int, window: int, device: str = "cpu") -> None:
        super().__init__(cfg, n_features, window, device)
        self.params_cfg = dict(cfg.baselines.get("usad", {}))
        self.w_size = int(window) * int(n_features)
        self.z_size = int(self.params_cfg.get("z_size", 40))
        self.alpha = float(self.params_cfg.get("alpha", 0.5))
        self.beta = float(self.params_cfg.get("beta", 0.5))
        self.meta = DetectorMeta(
            name=self.name, kind="torch",
            notes="窗口展平 + 双 AE 对抗训练；线性输出替代 sigmoid（Z-score 输入）",
        )

    # ------------------------------------------------------------------ #
    def fit(
        self,
        raw_train: np.ndarray,
        ends_train: np.ndarray,
        raw_val: Optional[np.ndarray] = None,
        ends_val: Optional[np.ndarray] = None,
        logger: Optional[Any] = None,
    ) -> "USADDetector":
        self._require_torch()
        epochs = int(self.params_cfg.get("epochs", 30))
        lr = float(self.params_cfg.get("lr", 1e-3))
        batch_size = int(self.cfg.train.batch_size)

        self.model = _USADNet(self.w_size, self.z_size).to(self.device)
        opt1 = torch.optim.Adam(
            list(self.model.w1.parameters()) + list(self.model.w2.parameters())
            + list(self.model.w3.parameters()) + list(self.model.w4.parameters())
            + list(self.model.w5.parameters()) + list(self.model.w6.parameters()),
            lr=lr,
        )
        opt2 = torch.optim.Adam(
            list(self.model.w1.parameters()) + list(self.model.w2.parameters())
            + list(self.model.w3.parameters()) + list(self.model.w4.parameters())
            + list(self.model.w5.parameters()) + list(self.model.w7.parameters()),
            lr=lr,
        )
        mse = nn.functional.mse_loss
        rng = np.random.default_rng(int(self.cfg.train.seed))

        for epoch in range(epochs):
            self.model.train()
            loss1_sum = loss2_sum = 0.0
            n = 0
            for batch, _ in iter_window_batches(
                raw_train, ends_train, self.window, batch_size, shuffle=True, rng=rng
            ):
                x = to_torch(batch.reshape(len(batch), -1), self.device)
                x1, x2, x3 = self.model(x)
                if epoch < epochs // 3:
                    loss1 = mse(x1, x) + mse(x3, x)
                    opt1.zero_grad(set_to_none=True)
                    opt2.zero_grad(set_to_none=True)
                    loss1.backward()
                    opt1.step()
                    opt2.step()
                    loss1_sum += float(loss1) * x.shape[0]
                else:
                    # 对抗阶段：两个损失共享计算图，必须都反传后再更新参数，
                    # 否则 optimizer.step() 的原地更新会让第二张图失效（version counter 报错）。
                    loss1 = mse(x1, x) + mse(x3, x)
                    loss2 = mse(x2, x) - mse(x3, x)
                    opt1.zero_grad(set_to_none=True)
                    opt2.zero_grad(set_to_none=True)
                    loss1.backward(retain_graph=True)
                    loss2.backward()
                    opt1.step()
                    opt2.step()
                    loss1_sum += float(loss1) * x.shape[0]
                    loss2_sum += float(loss2) * x.shape[0]
                n += int(x.shape[0])
            if logger and (epoch % 5 == 0 or epoch == epochs - 1):
                logger.info(
                    "[USAD] epoch %3d/%d | L1 %.6f | L2 %.6f",
                    epoch + 1, epochs, loss1_sum / max(1, n), loss2_sum / max(1, n),
                )

        self.meta.params = count_torch_params(self.model)
        self.meta.macs_per_window = float(self.meta.params * 2)
        self.meta.extra = {"z_size": self.z_size, "epochs": epochs, "w_size": self.w_size}
        return self

    # ------------------------------------------------------------------ #
    def score(self, raw: np.ndarray, ends: np.ndarray, batch_size: int = 256) -> np.ndarray:
        self._require_torch()
        if self.model is None:
            raise RuntimeError("USAD 尚未 fit")
        self.model.eval()
        out = []
        with torch.no_grad():
            for batch, _ in iter_window_batches(raw, ends, self.window, batch_size):
                x = to_torch(batch.reshape(len(batch), -1), self.device)
                x1, x2, x3 = self.model(x)
                err1 = ((x - x1) ** 2).mean(dim=1)
                err3 = ((x - x3) ** 2).mean(dim=1)
                out.append((self.alpha * err1 + self.beta * err3).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


__all__ = ["USADDetector"]
