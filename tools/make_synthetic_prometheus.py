#!/usr/bin/env python
"""合成 Prometheus 微服务指标数据生成：用于无真实集群时跑通流程。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

STEP_SECONDS = 15.0
T0 = 1_700_000_000.0


# 指标定义：(名字, 指标族, 基线, 波动幅度, 下限, 上限)
DIMS: List[Tuple[str, str, float, float, float, float]] = [
    ("cpu_usage",        "cpu",      0.55,  0.06, 0.0,  1.0),
    ("cpu_steal",        "cpu",      0.02,  0.01, 0.0,  1.0),
    ("mem_used",         "memory",   0.45,  0.05, 0.0,  1.0),
    ("mem_cache",        "memory",   0.35,  0.04, 0.0,  1.0),
    ("net_rx_kbps",      "network",  1200., 180., 0.0, None),
    ("net_tx_kbps",      "network",   900., 150., 0.0, None),
    ("net_conn",         "network",   320.,  40., 0.0, None),
    ("disk_read_iops",   "disk",      420.,  70., 0.0, None),
    ("disk_write_iops",  "disk",      260.,  50., 0.0, None),
    ("latency_p50_ms",   "latency",    18.,   3., 1.0, None),
    ("latency_p95_ms",   "latency",    46.,   8., 2.0, None),
    ("http_5xx_rate",    "error",    0.004, 0.002, 0.0, 1.0),
    ("timeout_rate",     "error",    0.002, 0.001, 0.0, 1.0),
    ("qps",              "qps",      2100., 260., 0.0, None),
    ("sql_qps",          "qps",       640., 110., 0.0, None),
    ("pod_replicas",     "replicas",    3.,  0.4, 1.0, None),
]

FAULT_TYPES = {
    "cpu_saturation": "CPU 饱和",
    "memory_leak": "内存泄漏",
    "network_delay": "网络延迟",
    "pod_kill": "Pod 故障",
    "disk_io_pressure": "磁盘 I/O 压力",
}


# --------------------------------------------------------------------------- #
def _base_series(n: int, rng: np.random.Generator) -> np.ndarray:
    """生成一条正常曲线：慢变正弦 + AR(1) 噪声 + 偶发小波动。"""
    t = np.arange(n)
    out = np.zeros((n, len(DIMS)), dtype=float)
    for j, (_, _, base, scale, lo, hi) in enumerate(DIMS):
        daily = 0.10 * scale * np.sin(2 * np.pi * t / (24 * 3600 / STEP_SECONDS) + j * 0.7)
        slow = 0.05 * scale * np.sin(2 * np.pi * t / (max(8, n // 3)) + j)
        noise = np.zeros(n)
        rho, sigma = 0.85, scale * 0.35
        for i in range(1, n):
            noise[i] = rho * noise[i - 1] + sigma * rng.normal()
        series = base + daily + slow + noise
        if lo is not None:
            series = np.maximum(series, lo)
        if hi is not None:
            series = np.minimum(series, hi)
        out[:, j] = series
    return out


def _inject(
    x: np.ndarray,
    t0: int,
    t1: int,
    dims: List[int],
    mode: str,
    factor: float,
    rng: np.random.Generator,
) -> None:
    """在 [t0, t1) 上按 mode 修改指定维度。"""
    length = max(1, t1 - t0)
    for j in dims:
        _, _, base, scale, lo, hi = DIMS[j]
        if mode == "scale":
            x[t0:t1, j] *= factor
        elif mode == "add":
            ramp = np.linspace(0, factor * max(scale, 0.05), length)
            x[t0:t1, j] += ramp
        elif mode == "spike":
            idx = t0 + rng.choice(length, size=min(3, length), replace=False)
            x[idx, j] += factor * max(scale, 0.05)
        elif mode == "floor":
            x[t0:t1, j] = 0.05 * base
        if lo is not None:
            x[t0:t1, j] = np.maximum(x[t0:t1, j], 0.0 if mode == "floor" else lo)
        if hi is not None and mode != "floor":
            x[t0:t1, j] = np.minimum(x[t0:t1, j], hi * 1.5)


def _faults_for_entity(rng: np.random.Generator, n_test: int, window: int) -> List[Dict[str, Any]]:
    """注入 5 类故障，每类至少一次。

    CPU 压力 / 内存泄漏 / 网络延迟 / Pod 故障 / 磁盘 I/O 压力，
    区间按测试段均分后各加一点随机偏移，避免同类故障总在同一位置。
    """
    faults: List[Dict[str, Any]] = []
    margin = window + 10
    usable = n_test - 2 * margin
    if usable <= 50:
        raise ValueError("测试段太短，无法注入 5 类故障；请增大 --points")

    span = usable // 5
    starts = [margin + span * i + int(rng.integers(0, max(1, span // 3))) for i in range(5)]
    types = ["cpu_saturation", "memory_leak", "network_delay", "pod_kill", "disk_io_pressure"]

    for kind, start in zip(types, starts):
        if kind == "cpu_saturation":
            dur = int(rng.integers(20, 40))
            faults.append({
                "type": kind, "label": FAULT_TYPES[kind], "start": int(start), "end": int(start + dur),
                "dims": [0, 1], "mode": "cpu", "severity": 0.8,
            })
        elif kind == "memory_leak":
            dur = int(rng.integers(40, 70))
            faults.append({
                "type": kind, "label": FAULT_TYPES[kind], "start": int(start), "end": int(start + dur),
                "dims": [2, 3], "mode": "leak", "severity": 0.9,
            })
        elif kind == "network_delay":
            dur = int(rng.integers(15, 30))
            faults.append({
                "type": kind, "label": FAULT_TYPES[kind], "start": int(start), "end": int(start + dur),
                "dims": [9, 10, 11], "mode": "net", "severity": 0.6,
            })
        elif kind == "pod_kill":
            dur = int(rng.integers(3, 6))
            faults.append({
                "type": kind, "label": FAULT_TYPES[kind], "start": int(start), "end": int(start + dur),
                "dims": [15, 13, 14, 11, 12], "mode": "pod_kill", "severity": 1.0,
            })
        else:
            dur = int(rng.integers(20, 40))
            faults.append({
                "type": kind, "label": FAULT_TYPES[kind], "start": int(start), "end": int(start + dur),
                "dims": [7, 8], "mode": "disk", "severity": 0.7,
            })
    return faults


def _apply_faults(x_test: np.ndarray, faults: List[Dict[str, Any]], rng: np.random.Generator) -> np.ndarray:
    label = np.zeros(x_test.shape[0], dtype=int)
    for fault in faults:
        s, e = int(fault["start"]), int(fault["end"])
        label[s:e] = 1
        kind = fault["mode"]
        severity = float(fault["severity"])
        if kind == "cpu":
            # CPU 压力：CPU 利用率抬升，请求延迟小幅上升
            _inject(x_test, s, e, [0, 1], "scale", 1 + 2.0 * severity, rng)
            _inject(x_test, s, e, [9], "scale", 1 + 0.4 * severity, rng)
        elif kind == "leak":
            _inject(x_test, s, e, [2], "add", severity, rng)
            _inject(x_test, s, e, [3], "add", severity * 0.5, rng)
            # 泄漏末端触发重启，内存骤降（真实场景常见）
            x_test[e - 2:e, 2] *= 0.45
            _inject(x_test, s, e, [9], "scale", 1 + 0.5 * severity, rng)
        elif kind == "net":
            # 网络延迟：p95/p99 抬升，5xx 与超时增加
            _inject(x_test, s, e, [9, 10], "scale", 1 + 2.5 * severity, rng)
            _inject(x_test, s, e, [11, 12], "scale", 1 + 4.0 * severity, rng)
        elif kind == "pod_kill":
            # Pod 故障：副本数骤降到 1，QPS 下跌，错误率与超时上升
            reps = DIMS[15]
            x_test[s:e, 15] = max(1.0, 0.33 * reps[2])
            _inject(x_test, s, e, [13, 14], "scale", 0.45, rng)
            _inject(x_test, s, e, [11, 12], "spike", 4.0 * severity, rng)
        elif kind == "disk":
            # 磁盘 I/O 压力：磁盘读写上升，延迟略微抬升
            _inject(x_test, s, e, [7, 8], "add", 1.5 * severity, rng)
            _inject(x_test, s, e, [10], "scale", 1 + 0.5 * severity, rng)
    return label


def generate_entity(
    name: str,
    svc: str,
    inst: str,
    n_train: int,
    n_val: int,
    n_test: int,
    window: int,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    train = _base_series(n_train, rng)
    val = _base_series(n_val, rng)
    test = _base_series(n_test, rng)

    # 让 test 的基线略有漂移（真实数据的日漂移），避免「训练/测试同分布」的过于理想
    drift = 1.0 + 0.02 * np.sin(np.arange(n_test) / max(1.0, n_test / 2.0))
    test = test * drift[:, None]

    faults = _faults_for_entity(rng, n_test, window)
    label = _apply_faults(test, faults, rng)

    return {
        "train": train.astype(np.float32),
        "val": val.astype(np.float32),
        "test": test.astype(np.float32),
        "test_label": label,
        "dim_names": np.array([d[0] for d in DIMS]),
        "svc": np.array(svc),
        "inst": np.array(inst),
        "timestamps_test": T0 + np.arange(n_test) * STEP_SECONDS,
        "faults": np.array(json.dumps(faults, ensure_ascii=False)),
    }


def generate_dataset(
    root: str | Path,
    entities: int = 6,
    points: int = 3600,
    seed: int = 7,
    window: int = 60,
    verbose: bool = False,
) -> List[str]:
    """生成 ``entities`` 个实体；``points`` 为测试段长度，训练/验证按 6:2 配比。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    n_test = max(int(points), window * 4)
    n_train = int(n_test * 3)
    n_val = int(n_test * 0.9)

    names: List[str] = []
    catalog: Dict[str, Any] = {}
    for i in range(int(entities)):
        svc = f"svc-{chr(ord('a') + i % 8)}"
        inst = f"{svc}-{i // 8 + 1}"
        name = f"{svc}-{i // 8 + 1}-{i % 8 + 1}"
        payload = generate_entity(name, svc, inst, n_train, n_val, n_test, window, seed + i * 17)
        np.savez_compressed(root / f"{name}.npz", **payload)
        catalog[name] = {
            "svc": svc,
            "inst": inst,
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "anomaly_ratio": float(payload["test_label"].mean()),
            "faults": json.loads(str(payload["faults"])) ,
        }
        names.append(name)
        if verbose:
            print(f"[合成] {name}: train={n_train} val={n_val} test={n_test} "
                  f"异常比例={payload['test_label'].mean():.2%}")

    with open(root / "meta.json", "w", encoding="utf-8") as fh:
        json.dump({
            "note": "合成/替代数据：由 tools/make_synthetic_prometheus.py 生成，不可声称为真实集群采集",
            "step_seconds": STEP_SECONDS,
            "entities": catalog,
            "fault_types": FAULT_TYPES,
        }, fh, ensure_ascii=False, indent=2)
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description="生成合成 Prometheus 指标数据")
    parser.add_argument("--root", default="data/synthetic", help="输出目录")
    parser.add_argument("--entities", type=int, default=6, help="实体个数")
    parser.add_argument("--points", type=int, default=3600, help="测试段点数")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window", type=int, default=60, help="窗口 W，用于保证故障段不贴边")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_absolute():
        root = (Path(__file__).resolve().parent.parent / root).resolve()
    names = generate_dataset(root, args.entities, args.points, args.seed, args.window, verbose=True)
    print(f"已生成 {len(names)} 个实体 → {root}")
    print("提示：论文中必须标注这批数据为合成/替代数据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
