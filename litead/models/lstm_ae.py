"""教师与学生共用的 LSTM 自编码器：结构定义、参数量与 MACs 估算、检查点读写。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

TORCH_AVAILABLE = False
torch = None
nn = None

try:  # pragma: no cover - 环境相关
    import torch
    from torch import nn

    TORCH_AVAILABLE = True
except Exception:
    pass


# --------------------------------------------------------------------------- #
# 理论开销（纯 numpy，可在无 PyTorch 环境调用）
# --------------------------------------------------------------------------- #
def lstm_layer_parameters(d_in: int, d_h: int) -> int:
    """按理论公式计算单层 LSTM 参数量。"""
    return 4 * (int(d_in) * int(d_h) + int(d_h) ** 2 + int(d_h))


def count_parameters_theory(n_features: int, hidden: int, layers: int) -> int:
    """LSTM-AE 的理论参数量（编码器 + 解码器 + 输出层）。

    教师 ``n_features=16, hidden=128, layers=2`` → 471,056；
    学生 ``n_features=16, hidden=32, layers=1`` → 15,120，与表 1 一致。
    """
    n_features, hidden, layers = int(n_features), int(hidden), int(layers)
    params = 0
    # 编码器：第一层输入维度为 n_features，其余层为 hidden
    for layer in range(layers):
        d_in = n_features if layer == 0 else hidden
        params += lstm_layer_parameters(d_in, hidden)
    # 解码器：每层输入都是 hidden（z 逐步重复）
    for _ in range(layers):
        params += lstm_layer_parameters(hidden, hidden)
    # 输出层：hidden -> n_features（权重 + 偏置）
    params += hidden * n_features + n_features
    return params


def estimate_macs(n_features: int, hidden: int, layers: int, window: int) -> float:
    """单窗口乘加次数（MACs）。

    只统计矩阵乘法（LSTM 四个门、输出层），忽略门内逐元素运算，
    与表 1 的 28.14 M / 0.89 M 一致。
    """
    n_features, hidden, layers, window = int(n_features), int(hidden), int(layers), int(window)
    per_step = 0
    for layer in range(layers):
        d_in = n_features if layer == 0 else hidden
        per_step += 4 * (d_in * hidden + hidden * hidden)
    for _ in range(layers):
        per_step += 4 * (hidden * hidden + hidden * hidden)
    per_step += hidden * n_features
    return float(per_step * window)


def model_size_mb(n_parameters: int, bytes_per_param: int = 4) -> float:
    """模型文件大小（FP32 默认）。"""
    return float(n_parameters * bytes_per_param) / (1024.0 ** 2)


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
if TORCH_AVAILABLE:

    class LSTMAE(nn.Module):
        """LSTM 自编码器（教师与学生共用实现）。"""

        def __init__(
            self,
            n_features: int,
            hidden: int = 128,
            layers: int = 2,
            dropout: float = 0.1,
            batch_first: bool = True,
        ) -> None:
            super().__init__()
            self.n_features = int(n_features)
            self.hidden = int(hidden)
            self.layers = int(layers)
            self.dropout = float(dropout)
            self.batch_first = bool(batch_first)

            self.encoder = nn.LSTM(
                input_size=self.n_features,
                hidden_size=self.hidden,
                num_layers=self.layers,
                dropout=self.dropout if self.layers > 1 else 0.0,
                batch_first=self.batch_first,
            )
            self.decoder = nn.LSTM(
                input_size=self.hidden,
                hidden_size=self.hidden,
                num_layers=self.layers,
                dropout=self.dropout if self.layers > 1 else 0.0,
                batch_first=self.batch_first,
            )
            self.output_layer = nn.Linear(self.hidden, self.n_features)

        # ----------------------------------------------------------------- #
        def encode(self, x: "torch.Tensor") -> "torch.Tensor":
            """``(B, W, M) -> (B, d_h)``，取最后一层最后一步隐藏状态。"""
            outputs, (h_n, _) = self.encoder(x)
            # h_n: (layers, B, d_h)，取最后一层
            return h_n[-1]

        def decode(self, z: "torch.Tensor", window: int) -> "torch.Tensor":
            """``(B, d_h) -> (B, W, M)``。"""
            repeated = z.unsqueeze(1).repeat(1, int(window), 1)
            outputs, _ = self.decoder(repeated)
            return self.output_layer(outputs)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            """仅返回重构序列，便于 ONNX 导出（单输出、无投影矩阵）。"""
            z = self.encode(x)
            return self.decode(z, x.shape[1])

        def forward_full(self, x: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            """返回 ``{"recon", "latent"}``，供双通道蒸馏使用。"""
            z = self.encode(x)
            return {"recon": self.decode(z, x.shape[1]), "latent": z}

else:  # pragma: no cover - 无 PyTorch 时的占位

    class LSTMAE:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "LSTM-AE 需要 PyTorch。请先安装：pip install torch "
                "（CPU 版可用 --index-url https://download.pytorch.org/whl/cpu）"
            )


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def build_teacher(cfg: Any, n_features: int) -> "LSTMAE":
    return LSTMAE(
        n_features=n_features,
        hidden=int(cfg.model.teacher_hidden),
        layers=int(cfg.model.teacher_layers),
        dropout=float(cfg.model.dropout),
    )


def build_student(cfg: Any, n_features: int, hidden: Optional[int] = None, layers: Optional[int] = None) -> "LSTMAE":
    return LSTMAE(
        n_features=n_features,
        hidden=int(hidden if hidden is not None else cfg.model.student_hidden),
        layers=int(layers if layers is not None else cfg.model.student_layers),
        dropout=float(cfg.model.dropout),
    )


def count_parameters_module(model: Any) -> int:
    """统计 ``nn.Module`` 的实际参数量。

    注意不能只看 ``requires_grad``：蒸馏训练会冻结教师（``requires_grad=False``），
    但冻结不改变部署时的权重体积，表 1/表 5 应按全部参数计。
    """
    if not TORCH_AVAILABLE:
        raise ImportError("统计参数需要 PyTorch")
    return int(sum(p.numel() for p in model.parameters()))


def set_threads(num_threads: int) -> None:
    """固定推理/训练线程数。"""
    if not TORCH_AVAILABLE:
        return
    n = max(1, int(num_threads))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# 检查点与导出
# --------------------------------------------------------------------------- #
def save_checkpoint(path: str | Path, model: Any, meta: Optional[Dict[str, Any]] = None) -> Path:
    if not TORCH_AVAILABLE:
        raise ImportError("保存检查点需要 PyTorch")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "n_features": int(model.n_features),
        "hidden": int(model.hidden),
        "layers": int(model.layers),
        "dropout": float(model.dropout),
        "meta": meta or {},
    }
    torch.save(payload, p)
    return p


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Tuple["LSTMAE", Dict[str, Any]]:
    if not TORCH_AVAILABLE:
        raise ImportError("加载检查点需要 PyTorch")
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    model = LSTMAE(
        n_features=payload["n_features"],
        hidden=payload["hidden"],
        layers=payload["layers"],
        dropout=payload.get("dropout", 0.0),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("meta", {})


def export_onnx(
    model: Any,
    path: str | Path,
    window: int,
    n_features: int,
    opset: int = 17,
    dynamic_batch: bool = True,
    verify: bool = True,
) -> Path:
    """导出学生模型为 ONNX。

    只序列化 ``forward``（输入 ``(B, W, M)`` → 输出重构 ``(B, W, M)``），
    因此训练期的投影矩阵 ``P`` 不会进入导出图（论文 3.4 节要求）。
    """
    if not TORCH_AVAILABLE:
        raise ImportError("导出 ONNX 需要 PyTorch")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    model = model.eval()
    dummy = torch.zeros(1, int(window), int(n_features), dtype=torch.float32)
    dynamic_axes = {"input": {0: "batch"}, "recon": {0: "batch"}} if dynamic_batch else None
    torch.onnx.export(
        model,
        dummy,
        str(p),
        input_names=["input"],
        output_names=["recon"],
        dynamic_axes=dynamic_axes,
        opset_version=int(opset),
        do_constant_folding=True,
        verbose=False,
    )

    if verify:
        try:
            import onnx  # noqa: F401

            onnx_model = onnx.load(str(p))
            onnx.checker.check_model(onnx_model)
        except ImportError:
            pass
    return p


__all__ = [
    "LSTMAE",
    "TORCH_AVAILABLE",
    "build_student",
    "build_teacher",
    "count_parameters_module",
    "count_parameters_theory",
    "estimate_macs",
    "export_onnx",
    "load_checkpoint",
    "model_size_mb",
    "save_checkpoint",
    "set_threads",
]
