"""对比方法基线：统一接口下的孤立森林与四种 PyTorch 复现方法，以及检测器工厂。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

from ..utils import get_logger
from .anomaly_transformer import AnomalyTransformerDetector
from .base import BaseDetector, DetectorMeta
from .iforest import IForestDetector
from .omni_anomaly import OmniAnomalyDetector, load_external_results
from .tranad import TranADDetector
from .usad import USADDetector

REGISTRY: Dict[str, Type[BaseDetector]] = {
    "iForest": IForestDetector,
    "USAD": USADDetector,
    "TranAD": TranADDetector,
    "AnomalyTransformer": AnomalyTransformerDetector,
    "OmniAnomaly": OmniAnomalyDetector,
}

DISPLAY_NAMES: Dict[str, str] = {
    "iForest": "iForest",
    "USAD": "USAD",
    "TranAD": "TranAD",
    "AnomalyTransformer": "Anomaly Transformer",
    "OmniAnomaly": "OmniAnomaly",
}

ALL_BASELINES: List[str] = ["iForest", "USAD", "TranAD", "AnomalyTransformer", "OmniAnomaly"]


def build_detector(
    name: str,
    cfg: Any,
    n_features: int,
    window: int,
    device: Optional[str] = None,
) -> BaseDetector:
    """按名字构造基线检测器。"""
    key = _normalize(name)
    if key not in REGISTRY:
        raise ValueError(f"未知基线 {name!r}，可选：{ALL_BASELINES}")
    return REGISTRY[key](
        cfg=cfg,
        n_features=n_features,
        window=window,
        device=device or str(cfg.train.device),
    )


def _normalize(name: str) -> str:
    cleaned = str(name).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    mapping = {
        "iforest": "iForest",
        "isolationforest": "iForest",
        "usad": "USAD",
        "tranad": "TranAD",
        "anomalytransformer": "AnomalyTransformer",
        "omni": "OmniAnomaly",
        "omnianomaly": "OmniAnomaly",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    raise ValueError(f"未知基线 {name!r}，可选：{ALL_BASELINES}")


def display_name(name: str) -> str:
    try:
        return DISPLAY_NAMES[_normalize(name)]
    except Exception:
        return str(name)


def selected_baselines(cfg: Any) -> List[str]:
    """返回配置中启用的基线列表。"""
    enabled = cfg.baselines.get("enabled", []) or []
    keys = [_normalize(x) for x in enabled]
    order = {name: i for i, name in enumerate(ALL_BASELINES)}
    return sorted(set(keys), key=lambda n: order.get(n, 99))


def external_results_if_any(cfg: Any) -> Optional[Dict[str, Dict[str, float]]]:
    """若配置了 OmniAnomaly 外部结果表，则加载并按实体索引返回。"""
    path = (cfg.baselines.get("omni_anomaly", {}) or {}).get("external_csv") or ""
    if not path:
        return None
    resolved = cfg.paths.resolve(path) if hasattr(cfg, "paths") else path
    logger = get_logger("litead.baselines")
    logger.info("OmniAnomaly 使用「引自文献」结果：%s", resolved)
    return load_external_results(resolved)


__all__ = [
    "ALL_BASELINES",
    "DISPLAY_NAMES",
    "REGISTRY",
    "AnomalyTransformerDetector",
    "BaseDetector",
    "DetectorMeta",
    "IForestDetector",
    "OmniAnomalyDetector",
    "TranADDetector",
    "USADDetector",
    "build_detector",
    "display_name",
    "external_results_if_any",
    "load_external_results",
    "selected_baselines",
]
