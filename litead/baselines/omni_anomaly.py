"""OmniAnomaly 基线的 PyTorch 复现：变分自编码器与平面流，以重构概率打分。"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..models.batching import TORCH_AVAILABLE, iter_window_batches, to_torch
from .base import BaseDetector, DetectorMeta, count_torch_params

if TORCH_AVAILABLE:  # pragma: no cover
    import torch
    from torch import nn


# --------------------------------------------------------------------------- #
# 平面流
# --------------------------------------------------------------------------- #
if TORCH_AVAILABLE:

    class _PlanarFlow(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.u = nn.Parameter(torch.randn(dim) * 0.1)
            self.w = nn.Parameter(torch.randn(dim) * 0.1)
            self.b = nn.Parameter(torch.zeros(1))

        def forward(self, z: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            # 保证可逆：w·u > -1 的常用参数化
            wu = self.w @ self.u
            if wu < -1.0:
                self.u.data = self.u.data + (math.log(1 + math.exp(wu)) - 1 - wu) / (self.w.norm() ** 2 + 1e-8) * self.w.data
            act = torch.tanh(z @ self.w + self.b).unsqueeze(-1)   # (B,1)，逐样本标量
            z_new = z + self.u * act
            psi = (1 - act ** 2) * self.w                          # (B, latent)
            log_det = torch.log(torch.abs(1 + psi @ self.u) + 1e-8)
            return z_new, log_det

    class _OmniAnomalyNet(nn.Module):
        def __init__(self, n_features: int, hidden: int, latent: int, flows: int) -> None:
            super().__init__()
            self.n_features = int(n_features)
            self.latent = int(latent)
            self.encoder = nn.GRU(n_features, hidden, num_layers=2, batch_first=True)
            self.fc_mean = nn.Linear(hidden, latent)
            self.fc_std = nn.Linear(hidden, latent)
            self.flows = nn.ModuleList([_PlanarFlow(latent) for _ in range(int(flows))])
            self.decoder = nn.GRU(latent, hidden, num_layers=2, batch_first=True)
            self.fc_mu = nn.Linear(hidden, n_features)
            self.fc_sigma = nn.Linear(hidden, n_features)

        def encode(self, x: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            outputs, _ = self.encoder(x)
            h = outputs[:, -1]
            mean = self.fc_mean(h)
            std = torch.nn.functional.softplus(self.fc_std(h)) + 1e-4
            return mean, std

        def reparameterize(self, mean: "torch.Tensor", std: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            eps = torch.randn_like(std)
            z0 = mean + std * eps
            log_det = torch.zeros(z0.shape[0], device=z0.device)
            z = z0
            for flow in self.flows:
                z, ld = flow(z)
                log_det = log_det + ld
            return z, log_det

        def decode(self, x: "torch.Tensor", z: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            b, w, _ = x.shape
            z_rep = z.unsqueeze(1).expand(b, w, self.latent)
            # 解码器只吃隐变量 z，不能把 x 拼进来：否则网络可走“恒等复制”捷径，
            # 重构误差处处很小，异常分不开（OmniAnomaly 官方解码器同样只条件于 z）。
            outputs, _ = self.decoder(z_rep)
            mu = self.fc_mu(outputs)
            sigma = torch.nn.functional.softplus(self.fc_sigma(outputs)) + 1e-3
            return mu, sigma

    def _gaussian_nll(x: "torch.Tensor", mu: "torch.Tensor", sigma: "torch.Tensor") -> "torch.Tensor":
        return (0.5 * ((x - mu) / sigma) ** 2 + torch.log(sigma) + 0.5 * math.log(2 * math.pi)).mean()


class OmniAnomalyDetector(BaseDetector):
    name = "OmniAnomaly"

    def __init__(self, cfg: Any, n_features: int, window: int, device: str = "cpu") -> None:
        super().__init__(cfg, n_features, window, device)
        self.params_cfg = dict(cfg.baselines.get("omni_anomaly", {}))
        self.meta = DetectorMeta(
            name=self.name, kind="torch",
            notes="GRU-VAE + planar flow 的 PyTorch 移植；先验简化为 N(0,I)",
            extra={"external": bool(self.params_cfg.get("external_csv"))},
        )

    # ------------------------------------------------------------------ #
    def fit(
        self,
        raw_train: np.ndarray,
        ends_train: np.ndarray,
        raw_val: Optional[np.ndarray] = None,
        ends_val: Optional[np.ndarray] = None,
        logger: Optional[Any] = None,
    ) -> "OmniAnomalyDetector":
        self._require_torch()
        epochs = int(self.params_cfg.get("epochs", 30))
        lr = float(self.params_cfg.get("lr", 1e-3))
        batch_size = int(self.cfg.train.batch_size)
        hidden = int(self.params_cfg.get("hidden", 100))
        latent = int(self.params_cfg.get("latent", 16))
        flows = int(self.params_cfg.get("flows", 4))

        self.model = _OmniAnomalyNet(self.n_features, hidden, latent, flows).to(self.device)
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
                mean, std = self.model.encode(x)
                z, log_det = self.model.reparameterize(mean, std)
                mu, sigma = self.model.decode(x, z)
                nll = _gaussian_nll(x, mu, sigma)
                kl = (-0.5 * torch.sum(1 + 2 * torch.log(std) - mean ** 2 - std ** 2, dim=-1)).mean()
                # 变分下界：重构 NLL + 后验 KL - 平面流 log-det（log-det 不能乘 0，
                # 否则流只加噪声、不参与优化，这正是早期 loss 一路变负的原因之一）
                loss = nll + (kl - log_det.mean()) / self.n_features
                recon_mse = torch.mean((x - mu) ** 2)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.train.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg.train.grad_clip))
                optimizer.step()
                loss_sum += float(recon_mse.detach()) * x.shape[0]
                n += int(x.shape[0])
            if logger and (epoch % 5 == 0 or epoch == epochs - 1):
                logger.info("[OmniAnomaly] epoch %3d/%d | 重构MSE %.6f", epoch + 1, epochs, loss_sum / max(1, n))

        self.meta.params = count_torch_params(self.model)
        self.meta.macs_per_window = float(self.meta.params * 2 * self.window)
        self.meta.extra.update({"hidden": hidden, "latent": latent, "flows": flows, "epochs": epochs})
        return self

    # ------------------------------------------------------------------ #
    def score(self, raw: np.ndarray, ends: np.ndarray, batch_size: int = 256) -> np.ndarray:
        self._require_torch()
        if self.model is None:
            raise RuntimeError("OmniAnomaly 尚未 fit")
        samples = int(self.params_cfg.get("samples", 5))
        self.model.eval()
        out = []
        with torch.no_grad():
            for batch, _ in iter_window_batches(raw, ends, self.window, batch_size):
                x = to_torch(batch, self.device)
                mean, std = self.model.encode(x)
                dist_sum = torch.zeros(x.shape[0], device=x.device)
                for _ in range(max(1, samples)):
                    eps = torch.randn_like(std)
                    z0 = mean + std * eps
                    z = z0
                    for flow in self.model.flows:
                        z, _ = flow(z)
                    mu, sigma = self.model.decode(x, z)
                    # 重构概率口径：标准化残差平方（越大越异常）。sigma 下界 0.1，
                    # 防止训练中 sigma 塌缩到 1e-3 后把正常点也判成异常。
                    # 只取窗口最后一步的残差：窗口打分的标签落在末端点，
                    # 对整窗取均值会把单点异常稀释掉（官方也是逐时间步打分）。
                    sigma_safe = sigma.clamp(min=0.1, max=10.0)
                    dist = (((x - mu) / sigma_safe) ** 2)[:, -1, :].mean(dim=1)
                    dist_sum = dist_sum + dist
                out.append((dist_sum / max(1, samples)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


# --------------------------------------------------------------------------- #
# 外部结果（复现失败时的合法替代）
# --------------------------------------------------------------------------- #
def load_external_results(path: str | Path) -> Dict[str, Dict[str, float]]:
    """读取「引自文献」的结果表，按实体名索引。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"外部结果文件不存在：{p}")
    rows: Dict[str, Dict[str, float]] = {}
    with open(p, "r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            entity = row.get("entity") or row.get("machine") or row.get("name")
            if not entity:
                continue
            rows[entity] = {
                key: float(value) for key, value in row.items()
                if key not in ("entity", "machine", "name", "source", "note") and value not in (None, "")
            }
    return rows


__all__ = ["OmniAnomalyDetector", "load_external_results"]
