"""部署开销测量：参数量、模型大小、MACs、推理延迟与内存占用。"""

from __future__ import annotations

import ctypes
import os
import platform
import statistics
import sys
import time
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from ..models.batching import TORCH_AVAILABLE
from ..models.lstm_ae import (
    count_parameters_module,
    count_parameters_theory,
    estimate_macs,
    model_size_mb,
)

if TORCH_AVAILABLE:  # pragma: no cover
    import torch


# --------------------------------------------------------------------------- #
# 内存
# --------------------------------------------------------------------------- #
def rss_mb() -> Dict[str, float]:
    """返回当前进程的常驻内存与峰值内存（MB）。"""
    out = {"rss_mb": float("nan"), "peak_rss_mb": float("nan")}
    if platform.system() == "Windows":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PMC()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            if ok:
                out["rss_mb"] = counters.WorkingSetSize / (1024.0 ** 2)
                out["peak_rss_mb"] = counters.PeakWorkingSetSize / (1024.0 ** 2)
        except Exception:
            pass
    else:
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        out["rss_mb"] = float(line.split()[1]) / 1024.0
                    elif line.startswith("VmHWM:"):
                        out["peak_rss_mb"] = float(line.split()[1]) / 1024.0
        except Exception:
            pass
    return out


# --------------------------------------------------------------------------- #
# 延迟
# --------------------------------------------------------------------------- #
def percentile(values: Sequence[float], q: float) -> float:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, q * 100.0))


def measure_callable(
    fn: Callable[[], Any],
    warmup: int = 100,
    iters: int = 1000,
) -> Dict[str, float]:
    """测量一个无参可调用对象的延迟分布。"""
    for _ in range(int(max(0, warmup))):
        fn()
    timings = np.empty(int(max(1, iters)), dtype=float)
    t_all = time.perf_counter()
    for i in range(iters):
        t0 = time.perf_counter()
        fn()
        timings[i] = (time.perf_counter() - t0) * 1000.0  # ms
    elapsed = time.perf_counter() - t_all
    return {
        "latency_p50_ms": float(np.percentile(timings, 50)),
        "latency_p95_ms": float(np.percentile(timings, 95)),
        "latency_mean_ms": float(timings.mean()),
        "latency_std_ms": float(timings.std(ddof=1)) if timings.size > 1 else 0.0,
        "throughput_per_s": float(iters / elapsed) if elapsed > 0 else float("nan"),
        "iters": int(iters),
        "warmup": int(warmup),
    }


def measure_latency_torch(
    model: Any,
    window: int,
    n_features: int,
    batch_size: int = 1,
    warmup: int = 100,
    iters: int = 1000,
    device: str = "cpu",
    num_threads: Optional[int] = None,
) -> Dict[str, float]:
    """torch 模型的单窗口推理延迟。"""
    if not TORCH_AVAILABLE:
        raise ImportError("延迟测量需要 PyTorch")
    if num_threads:
        torch.set_num_threads(int(num_threads))
    model = model.to(device).eval()
    sample = torch.zeros(int(batch_size), int(window), int(n_features), dtype=torch.float32, device=device)

    with torch.inference_mode():
        def _run() -> None:
            model(sample)

        stats = measure_callable(_run, warmup=warmup, iters=iters)
    stats["device"] = device
    stats["threads"] = int(num_threads or torch.get_num_threads())
    stats["batch_size"] = int(batch_size)
    return stats


def measure_latency_onnx(
    onnx_path: str | os.PathLike[str],
    window: int,
    n_features: int,
    batch_size: int = 1,
    warmup: int = 100,
    iters: int = 1000,
    num_threads: int = 4,
) -> Dict[str, float]:
    """ONNX Runtime 推理延迟。"""
    try:
        import onnxruntime as ort
    except ImportError:
        return {"onnx_latency_p50_ms": float("nan"), "onnx_latency_p95_ms": float("nan")}

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(num_threads)
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    sample = np.zeros((int(batch_size), int(window), int(n_features)), dtype=np.float32)

    def _run() -> None:
        sess.run(None, {input_name: sample})

    stats = measure_callable(_run, warmup=warmup, iters=iters)
    stats["onnxruntime_version"] = getattr(ort, "__version__", "unknown")
    stats["onnx_providers"] = ";".join(sess.get_providers())
    return {
        "onnx_latency_p50_ms": stats["latency_p50_ms"],
        "onnx_latency_p95_ms": stats["latency_p95_ms"],
        "onnx_latency_mean_ms": stats["latency_mean_ms"],
        "onnx_throughput_per_s": stats["throughput_per_s"],
        "onnxruntime_version": stats["onnxruntime_version"],
        "onnx_providers": stats["onnx_providers"],
    }


def single_core_capacity(latency_p95_ms: float, sample_interval_seconds: float = 15.0) -> float:
    """单核可顺序承载的时间序列数。"""
    if not np.isfinite(latency_p95_ms) or latency_p95_ms <= 0:
        return float("nan")
    return float(sample_interval_seconds) * 1000.0 / float(latency_p95_ms)


# --------------------------------------------------------------------------- #
# 汇总行
# --------------------------------------------------------------------------- #
def model_complexity(
    model: Any,
    n_features: int,
    window: int,
    hidden: Optional[int] = None,
    layers: Optional[int] = None,
) -> Dict[str, float]:
    """参数量 / 模型大小 / MACs。"""
    hidden = int(hidden if hidden is not None else getattr(model, "hidden", 0))
    layers = int(layers if layers is not None else getattr(model, "layers", 0))
    params_theory = count_parameters_theory(n_features, hidden, layers) if hidden and layers else 0
    params_actual = count_parameters_module(model) if TORCH_AVAILABLE else 0
    macs = estimate_macs(n_features, hidden, layers, window) if hidden and layers else 0.0
    return {
        "params": int(params_theory),
        "params_actual": int(params_actual),
        "model_size_mb": model_size_mb(params_theory),
        "model_size_mb_actual": model_size_mb(params_actual),
        "macs_per_window": float(macs),
        "macs_per_window_m": float(macs / 1e6),
    }


def efficiency_report(
    model: Any,
    n_features: int,
    window: int,
    method: str,
    warmup: int = 100,
    iters: int = 1000,
    batch_size: int = 1,
    num_threads: int = 4,
    device: str = "cpu",
    onnx_path: Optional[str] = None,
    measure_onnx_flag: bool = True,
    hidden: Optional[int] = None,
    layers: Optional[int] = None,
    memory_baseline_mb: Optional[float] = None,
    sample_interval_seconds: float = 15.0,
) -> Dict[str, Any]:
    """生成表 5 的一行。"""
    row: Dict[str, Any] = {"method": method}
    row.update(model_complexity(model, n_features, window, hidden=hidden, layers=layers))

    if TORCH_AVAILABLE and model is not None:
        try:
            row.update(
                measure_latency_torch(
                    model, window, n_features, batch_size=batch_size,
                    warmup=warmup, iters=iters, device=device, num_threads=num_threads,
                )
            )
        except Exception as exc:  # 测量失败不应中断实验
            row.update({"latency_p50_ms": float("nan"), "latency_p95_ms": float("nan"), "error": str(exc)})

    if measure_onnx_flag and onnx_path is not None:
        try:
            row.update(
                measure_latency_onnx(
                    onnx_path, window, n_features, batch_size=batch_size,
                    warmup=warmup, iters=iters, num_threads=num_threads,
                )
            )
        except Exception as exc:
            row["onnx_error"] = str(exc)

    mem = rss_mb()
    row["memory_mb"] = mem["peak_rss_mb"]
    if memory_baseline_mb is not None and np.isfinite(mem["peak_rss_mb"]):
        row["memory_delta_mb"] = float(mem["peak_rss_mb"] - memory_baseline_mb)
    row["threads"] = int(num_threads)
    row["device"] = str(device)
    row["single_core_series"] = single_core_capacity(
        row.get("latency_p95_ms", float("nan")), sample_interval_seconds=sample_interval_seconds
    )
    row["platform"] = f"{platform.system()}-{platform.machine()}"
    row["python"] = sys.version.split()[0]
    if TORCH_AVAILABLE:
        row["torch"] = torch.__version__
    return row


def compare_latency_flags(latency_p95_ms: float, sample_interval_seconds: float = 15.0) -> Dict[str, Any]:
    """判断 p95 延迟能否满足采集周期。"""
    ratio = float(latency_p95_ms) / float(sample_interval_seconds * 1000.0) if np.isfinite(latency_p95_ms) else float("nan")
    return {
        "latency_to_interval_ratio": ratio,
        "meets_realtime": bool(ratio < 1.0) if np.isfinite(ratio) else False,
    }


__all__ = [
    "compare_latency_flags",
    "efficiency_report",
    "measure_callable",
    "measure_latency_onnx",
    "measure_latency_torch",
    "model_complexity",
    "percentile",
    "rss_mb",
    "single_core_capacity",
]
