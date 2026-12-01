"""双通道知识蒸馏探针：损失、训练循环、早停与检查点；仅用于离线验证，不参与部署。"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..utils import get_logger
from .batching import TORCH_AVAILABLE, iter_window_batches, to_torch

if TORCH_AVAILABLE:  # pragma: no cover
    import torch
    from torch import nn


# --------------------------------------------------------------------------- #
# 蒸馏变体
# --------------------------------------------------------------------------- #
MODE_TEACHER = "teacher"
MODE_NODISTILL = "student_nodistill"
MODE_OUT = "student_out"
MODE_LAT = "student_lat"
MODE_DUAL = "student_dual"

STUDENT_MODES = (MODE_NODISTILL, MODE_OUT, MODE_LAT, MODE_DUAL)
ALL_MODES = (MODE_TEACHER, *STUDENT_MODES)

MODE_LABELS = {
    MODE_TEACHER: "LSTM-AE（教师）",
    MODE_NODISTILL: "LSTM-AE（学生，无蒸馏）",
    MODE_OUT: "学生+仅输出蒸馏",
    MODE_LAT: "学生+仅潜在蒸馏",
    MODE_DUAL: "LiteAD（双通道蒸馏）",
}


def mode_weights(mode: str, alpha: float, beta: float) -> Tuple[float, float]:
    """返回 ``(α, β)`` 实际使用的权重；教师/无蒸馏为 ``(0, 0)``。"""
    if mode in (MODE_TEACHER, MODE_NODISTILL):
        return 0.0, 0.0
    if mode == MODE_OUT:
        return float(alpha), 0.0
    if mode == MODE_LAT:
        return 0.0, float(beta)
    if mode == MODE_DUAL:
        return float(alpha), float(beta)
    raise ValueError(f"未知蒸馏变体 mode={mode!r}，可选：{ALL_MODES}")


def requires_teacher(mode: str) -> bool:
    return mode in (MODE_OUT, MODE_LAT, MODE_DUAL)


# --------------------------------------------------------------------------- #
# 损失
# --------------------------------------------------------------------------- #
def distillation_losses(
    student_full: Dict[str, Any],
    x: Any,
    teacher_full: Optional[Dict[str, Any]] = None,
    projection: Optional[Any] = None,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> Dict[str, Any]:
    """计算三项损失与加权总损失。"""
    if not TORCH_AVAILABLE:
        raise ImportError("蒸馏损失需要 PyTorch")
    mse = nn.functional.mse_loss

    rec = mse(student_full["recon"], x)
    zero = rec.new_zeros(())
    out = zero
    lat = zero

    if teacher_full is not None and alpha > 0:
        out = mse(student_full["recon"], teacher_full["recon"].detach())
    if teacher_full is not None and beta > 0:
        target = teacher_full["latent"].detach()
        if projection is not None:
            # P 可训练，教师潜在表示只作为目标
            pred = projection(target)
        else:  # 维度相同时直接对齐
            pred = student_full["latent"]
        lat = nn.functional.mse_loss(student_full["latent"], pred)

    total = rec + float(alpha) * out + float(beta) * lat
    return {"total": total, "rec": rec, "out": out, "lat": lat}


# --------------------------------------------------------------------------- #
# 训练历史
# --------------------------------------------------------------------------- #
@dataclass
class TrainHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_rec: List[float] = field(default_factory=list)
    val_rec_median: List[float] = field(default_factory=list)
    best_epoch: int = -1
    best_val_loss: float = float("inf")
    stopped_epoch: int = -1
    seconds: float = 0.0
    mode: str = MODE_TEACHER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_rec": self.val_rec,
            "val_rec_median": self.val_rec_median,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "stopped_epoch": self.stopped_epoch,
            "seconds": round(self.seconds, 2),
            "mode": self.mode,
        }


class EarlyStopper:
    """早停：验证损失连续 ``patience`` 轮无改善则停止。"""

    def __init__(self, patience: int = 10, min_delta: float = 1e-6) -> None:
        self.patience = int(max(1, patience))
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.bad_epochs = 0
        self.best_epoch = -1

    def step(self, value: float, epoch: int) -> Tuple[bool, bool]:
        """返回 ``(is_best, should_stop)``。"""
        if value < self.best - self.min_delta:
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def _batch_loss(
    model: Any,
    x: Any,
    teacher: Optional[Any],
    projection: Optional[Any],
    weights: Tuple[float, float],
) -> Dict[str, Any]:
    student_full = model.forward_full(x)
    teacher_full = None
    if teacher is not None and (weights[0] > 0 or weights[1] > 0):
        with torch.no_grad():
            teacher_full = teacher.forward_full(x)
    losses = distillation_losses(
        student_full,
        x,
        teacher_full=teacher_full,
        projection=projection,
        alpha=weights[0],
        beta=weights[1],
    )
    # 逐窗口重构误差，供稳健早停（中位数）使用；不参与反向传播
    with torch.no_grad():
        losses["rec_per_sample"] = (
            (student_full["recon"] - x).pow(2).mean(dim=(1, 2))
        )
    return losses


def evaluate_loss(
    model: Any,
    raw: np.ndarray,
    ends: np.ndarray,
    window: int,
    batch_size: int,
    teacher: Optional[Any] = None,
    projection: Optional[Any] = None,
    weights: Tuple[float, float] = (0.0, 0.0),
    device: str = "cpu",
) -> Dict[str, float]:
    """在给定数据集上计算平均重构损失与蒸馏总损失。"""
    if not TORCH_AVAILABLE:
        raise ImportError("评估损失需要 PyTorch")
    model.eval()
    total_sum = rec_sum = 0.0
    n_samples = 0
    per_sample: List[np.ndarray] = []
    with torch.no_grad():
        for batch, _ in iter_window_batches(raw, ends, window, batch_size):
            x = to_torch(batch, device=device)
            losses = _batch_loss(model, x, teacher, projection, weights)
            total_sum += float(losses["total"]) * x.shape[0]
            rec_sum += float(losses["rec"]) * x.shape[0]
            n_samples += int(x.shape[0])
            if "rec_per_sample" in losses:
                per_sample.append(losses["rec_per_sample"].detach().cpu().numpy())
    if n_samples == 0:
        return {"total": float("nan"), "rec": float("nan"),
                "rec_median": float("nan"), "n": 0}
    rec_all = np.concatenate(per_sample) if per_sample else np.zeros(0)
    return {
        "total": total_sum / n_samples,
        "rec": rec_sum / n_samples,
        "rec_median": float(np.median(rec_all)) if rec_all.size else float("nan"),
        "n": n_samples,
    }


def fit(
    model: Any,
    raw_train: np.ndarray,
    ends_train: np.ndarray,
    cfg: Any,
    mode: str = MODE_TEACHER,
    raw_val: Optional[np.ndarray] = None,
    ends_val: Optional[np.ndarray] = None,
    teacher: Optional[Any] = None,
    projection: Optional[Any] = None,
    logger: Optional[Any] = None,
) -> Tuple[Any, Optional[Any], TrainHistory]:
    """训练一个模型（教师 / 学生各变体），返回最佳权重与训练历史。

    Parameters
    ----------
    model:
        待训练模型；教师模式传入教师模型，学生模式传入学生模型。
    teacher:
        学生模式下冻结的教师（``requires_grad=False`` 已在内部设置）。
    projection:
        ``nn.Linear(d_T, d_S, bias=False)``，教师/无蒸馏模式可为 ``None``。
    """
    if not TORCH_AVAILABLE:
        raise ImportError("训练需要 PyTorch，请先安装 torch")
    logger = logger or get_logger("litead.train")
    device = str(cfg.train.device)
    epochs = int(cfg.train.epochs)
    batch_size = int(cfg.train.batch_size)
    patience = int(cfg.train.patience)
    grad_clip = float(cfg.train.grad_clip)
    lr = float(cfg.train.lr)
    wd = float(cfg.train.weight_decay)
    alpha, beta = mode_weights(mode, cfg.distill.alpha, cfg.distill.beta)

    model = model.to(device)
    if teacher is not None:
        teacher.to(device)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)

    params = list(model.parameters())
    if projection is not None:
        projection = projection.to(device)
        params += list(projection.parameters())

    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    stopper = EarlyStopper(patience=patience)
    history = TrainHistory(mode=mode)
    best_state = copy.deepcopy(model.state_dict())
    best_proj = copy.deepcopy(projection.state_dict()) if projection is not None else None

    window = int(cfg.data.window)
    rng = np.random.default_rng(int(cfg.train.seed))
    t0 = time.time()

    if ends_train.size == 0:
        raise ValueError("训练集窗口数为 0：请检查 window 与数据长度")

    for epoch in range(epochs):
        model.train()
        if teacher is not None:
            teacher.eval()
        total_sum = rec_sum = 0.0
        n_samples = 0
        for batch, _ in iter_window_batches(
            raw_train, ends_train, window, batch_size, shuffle=True, rng=rng
        ):
            x = to_torch(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            losses = _batch_loss(model, x, teacher, projection, (alpha, beta))
            losses["total"].backward()
            if grad_clip and grad_clip > 0:
                params_all = params
                torch.nn.utils.clip_grad_norm_(params_all, max_norm=grad_clip)
            optimizer.step()
            total_sum += float(losses["total"].detach()) * x.shape[0]
            rec_sum += float(losses["rec"].detach()) * x.shape[0]
            n_samples += int(x.shape[0])

        train_loss = total_sum / max(1, n_samples)
        history.train_loss.append(train_loss)

        if raw_val is not None and ends_val is not None and ends_val.size > 0:
            val = evaluate_loss(
                model, raw_val, ends_val, window, batch_size,
                teacher=teacher, projection=projection, weights=(alpha, beta), device=device,
            )
            val_loss, val_rec = val["total"], val["rec"]
            val_rec_median = float(val.get("rec_median", val_rec))
        else:  # 无验证集时用训练损失做早停
            val_loss, val_rec = train_loss, rec_sum / max(1, n_samples)
            val_rec_median = val_rec
        history.val_loss.append(val_loss)
        history.val_rec.append(val_rec)
        history.val_rec_median.append(val_rec_median)

        # 早停口径：SMD 少数机器（如 machine-3-2）的验证段含极端尖峰，
        # 平均损失会被 5 个窗口拉到 28+，导致模型在第 17 轮就早停；
        # 中位数损失只反映典型窗口，避免被离群点绑架。
        stop_metric = str(getattr(cfg.train, "early_stop_metric", "mean_total")).lower()
        stop_value = val_rec_median if stop_metric in ("median_rec", "median") else val_loss
        is_best, should_stop = stopper.step(stop_value, epoch)
        if is_best:
            history.best_epoch = epoch
            history.best_val_loss = stop_value
            best_state = copy.deepcopy(model.state_dict())
            if projection is not None:
                best_proj = copy.deepcopy(projection.state_dict())
        if epoch % 5 == 0 or epoch == epochs - 1:
            logger.info(
                "[%s] epoch %3d/%d | train %.6f | val %.6f | rec %.6f | rec_med %.6f",
                mode, epoch + 1, epochs, train_loss, val_loss, val_rec, val_rec_median,
            )
        if should_stop:
            history.stopped_epoch = epoch
            logger.info("[%s] 早停于 epoch %d（best epoch %d）", mode, epoch + 1, stopper.best_epoch + 1)
            break

    model.load_state_dict(best_state)
    if projection is not None and best_proj is not None:
        projection.load_state_dict(best_proj)
    history.seconds = time.time() - t0
    return model, projection, history


def build_projection(cfg: Any, d_s: Optional[int] = None) -> Optional[Any]:
    """构造训练期投影矩阵 ``P: d_T → d_S``（无偏置）。

    ``d_s`` 显式传入时以它为准；敏感性实验会在同一进程里训练不同 hidden 的学生，
    不能依赖 cfg.model.student_hidden 的固定值。
    """
    if not TORCH_AVAILABLE:
        return None
    d_t = int(cfg.model.teacher_hidden)
    d_s = int(d_s if d_s is not None else cfg.model.student_hidden)
    return nn.Linear(d_t, d_s, bias=False)


__all__ = [
    "ALL_MODES",
    "MODE_DUAL",
    "MODE_LABELS",
    "MODE_LAT",
    "MODE_NODISTILL",
    "MODE_OUT",
    "MODE_TEACHER",
    "STUDENT_MODES",
    "TrainHistory",
    "build_projection",
    "distillation_losses",
    "evaluate_loss",
    "fit",
    "mode_weights",
    "requires_teacher",
]
