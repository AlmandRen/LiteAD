"""POT / SPOT 阈值校准：GPD 尾部拟合、退化回退与滚动重校准。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # 可选依赖
    from scipy import stats as _scipy_stats
except Exception:  # pragma: no cover
    _scipy_stats = None


# --------------------------------------------------------------------------- #
# GPD 拟合
# --------------------------------------------------------------------------- #
def fit_gpd_moments(excess: np.ndarray) -> Tuple[float, float]:
    """矩估计：由 GPD 均值与方差反解 ``(ξ, σ)``。"""
    excess = np.asarray(excess, dtype=float)
    mean = float(np.mean(excess))
    var = float(np.var(excess, ddof=1)) if excess.size > 1 else 0.0
    if mean <= 0 or var <= 0:
        return 0.0, max(mean, 1e-12)
    xi = 0.5 * (1.0 - mean ** 2 / var)
    sigma = mean * (1.0 - xi)
    return float(xi), float(max(sigma, 1e-12))


def fit_gpd(excess: np.ndarray, method: str = "auto") -> Tuple[float, float, str]:
    """拟合广义帕累托分布，返回 ``(ξ, σ, 使用的方法)``。"""
    excess = np.asarray(excess, dtype=float)
    excess = excess[np.isfinite(excess) & (excess > 0)]
    if excess.size < 10:
        return 0.0, max(float(np.mean(excess)) if excess.size else 1.0, 1e-12), "insufficient"

    if method in ("auto", "mle") and _scipy_stats is not None:
        try:
            xi, _, sigma = _scipy_stats.genpareto.fit(excess, floc=0.0)
            if np.isfinite(xi) and np.isfinite(sigma) and sigma > 0 and xi < 0.5:
                return float(xi), float(sigma), "mle"
        except Exception:
            pass

    xi, sigma = fit_gpd_moments(excess)
    if not np.isfinite(xi) or not np.isfinite(sigma) or sigma <= 0 or xi >= 0.5:
        return 0.0, max(float(np.std(excess)), 1e-12), "mom_unstable"
    return xi, sigma, "mom"


def gpd_quantile(u: float, xi: float, sigma: float, ratio: float) -> float:
    """按 3.5 节公式由尾部概率反解阈值。"""
    ratio = float(ratio)
    if ratio <= 0:
        raise ValueError("q n / N_u 必须为正")
    if abs(xi) < 1e-8:
        return float(u - sigma * math.log(ratio))
    return float(u + (sigma / xi) * (ratio ** (-xi) - 1.0))


# --------------------------------------------------------------------------- #
# 阈值对象
# --------------------------------------------------------------------------- #
@dataclass
class POTThreshold:
    """POT 阈值结果（可序列化，便于在线阶段只做比较）。"""

    tau: float
    u: float
    q: float
    xi: float = 0.0
    sigma: float = 0.0
    n: int = 0
    nu: int = 0
    method: str = "peaks_over_threshold"
    fallback: bool = False
    note: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    @classmethod
    def fit(
        cls,
        scores: Sequence[float] | np.ndarray,
        init_quantile: float = 0.95,
        q: float = 1e-3,
        min_exceedances: int = 50,
        fallback_quantile: float = 0.99,
    ) -> "POTThreshold":
        """在正常验证分数上拟合阈值。"""
        s = np.asarray(scores, dtype=float).reshape(-1)
        s = s[np.isfinite(s)]
        n = int(s.size)
        if n == 0:
            raise ValueError("拟合 POT 需要非空分数序列")

        u = float(np.quantile(s, float(init_quantile)))
        excess = s[s > u] - u
        nu = int(excess.size)

        def _fallback(reason: str) -> "POTThreshold":
            tau = float(np.quantile(s, float(fallback_quantile)))
            # 极端情况下分位数与 u 重合，抬一点保证可用
            if tau <= u:
                tau = float(np.quantile(s, min(0.999, float(fallback_quantile) + 0.005)))
            return cls(
                tau=tau,
                u=u,
                q=float(q),
                n=n,
                nu=nu,
                method="empirical_quantile",
                fallback=True,
                note=reason,
                meta={"quantile": float(fallback_quantile)},
            )

        if nu < int(min_exceedances):
            return _fallback(f"N_u={nu} < min_exceedances={min_exceedances}，退化为经验分位数")
        ratio = float(q) * n / float(nu)
        if ratio >= 1.0:
            return _fallback(f"q·n/N_u={ratio:.3f} ≥ 1，GPD 外推不稳定，退化为经验分位数")

        xi, sigma, method = fit_gpd(excess)
        if method == "insufficient":
            return _fallback("超额量样本过少，GPD 参数不可靠")

        try:
            tau = gpd_quantile(u, xi, sigma, ratio)
        except Exception:
            return _fallback("GPD 分位数计算失败")

        if not np.isfinite(tau) or tau <= u:
            return _fallback(f"GPD 给出非法阈值 τ={tau}，退化为经验分位数")
        if tau > float(np.max(s)) * 3.0:
            return _fallback("GPD 外推超出分数上界 3 倍，判定为不稳定")

        return cls(
            tau=float(tau),
            u=u,
            q=float(q),
            xi=float(xi),
            sigma=float(sigma),
            n=n,
            nu=nu,
            method=f"pot_{method}",
            fallback=False,
            note="",
            meta={"ratio": ratio, "init_quantile": float(init_quantile)},
        )

    # ------------------------------------------------------------------ #
    def predict(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """返回布尔数组：``s_t > τ`` 即候选告警点。"""
        return np.asarray(scores, dtype=float).reshape(-1) > self.tau

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tau": self.tau,
            "u": self.u,
            "q": self.q,
            "xi": self.xi,
            "sigma": self.sigma,
            "n": self.n,
            "nu": self.nu,
            "method": self.method,
            "fallback": self.fallback,
            "note": self.note,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "POTThreshold":
        return cls(**{k: d[k] for k in d if k in cls.__dataclass_fields__})


# --------------------------------------------------------------------------- #
# 流式 SPOT
# --------------------------------------------------------------------------- #
class StreamingSPOT:
    """流式阈值校准：滚动用最近 ``memory`` 个正常分数重估 τ。

    用于「按天/按周重校准」与在线部署；重估只用分数本身（无标签），
    因此不构成阈值泄漏。
    """

    def __init__(
        self,
        base: POTThreshold,
        memory: int = 2000,
        recalibrate_every: int = 500,
        init_quantile: float = 0.95,
        q: float = 1e-3,
        min_exceedances: int = 50,
    ) -> None:
        self.tau_obj = base
        self.tau = float(base.tau)
        self.memory = int(max(50, memory))
        self.recalibrate_every = int(max(10, recalibrate_every))
        self.init_quantile = float(init_quantile)
        self.q = float(q)
        self.min_exceedances = int(min_exceedances)
        self._buffer: List[float] = []
        self._count = 0
        self.history: List[float] = [self.tau]

    def push(self, score: float) -> bool:
        """输入一个分数，返回是否为候选告警点。"""
        score = float(score)
        alarm = score > self.tau
        # 超过阈值的点不进入正常参考集，避免把异常抬进基线
        if not alarm:
            self._buffer.append(score)
            if len(self._buffer) > self.memory:
                self._buffer.pop(0)
        self._count += 1
        if self._count % self.recalibrate_every == 0 and len(self._buffer) >= 100:
            try:
                obj = POTThreshold.fit(
                    np.asarray(self._buffer),
                    init_quantile=self.init_quantile,
                    q=self.q,
                    min_exceedances=self.min_exceedances,
                )
                self.tau_obj = obj
                self.tau = float(obj.tau)
            except Exception:
                pass
            self.history.append(self.tau)
        return alarm


def rolling_threshold(
    scores: Sequence[float] | np.ndarray,
    base: POTThreshold,
    block_size: int,
    init_quantile: float = 0.95,
    q: float = 1e-3,
    min_exceedances: int = 50,
    max_ratio: float = 3.0,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """按块（天/周）滚动重校准，返回逐点阈值与每块记录。

    第 ``k`` 块的阈值由第 ``k-1`` 块的无标签分数拟合；第 0 块使用
    训练/验证集得到的 ``base.tau``。这样在线阶段永远不需要未来数据。
    """
    s = np.asarray(scores, dtype=float).reshape(-1)
    n = s.size
    block = max(1, int(block_size))
    taus = np.full(n, float(base.tau), dtype=float)
    records: List[Dict[str, Any]] = [
        {"block": 0, "start": int(0), "end": int(min(block, n)), "tau": float(base.tau), "source": "val_base"}
    ]
    prev_tau = float(base.tau)
    for k, start in enumerate(range(block, n, block)):
        end = min(start + block, n)
        prev_slice = s[max(0, start - block) : start]
        tau = prev_tau
        source = "keep_prev"
        if prev_slice.size >= 100:
            try:
                obj = POTThreshold.fit(
                    prev_slice,
                    init_quantile=init_quantile,
                    q=q,
                    min_exceedances=min_exceedances,
                )
                candidate = float(obj.tau)
                # 避免单块噪声导致阈值剧烈跳变
                if np.isfinite(candidate) and candidate > 0:
                    candidate = float(np.clip(candidate, prev_tau / max_ratio, prev_tau * max_ratio))
                    tau, source = candidate, f"pot_{obj.method}"
            except Exception:
                pass
        taus[start:end] = tau
        records.append({"block": k + 1, "start": int(start), "end": int(end), "tau": tau, "source": source})
        prev_tau = tau
    return taus, records


def threshold_summary(thresholds: Sequence[POTThreshold]) -> Dict[str, float]:
    """多次运行的阈值稳定性统计。"""
    taus = np.asarray([t.tau for t in thresholds], dtype=float)
    if taus.size == 0:
        return {}
    return {
        "tau_mean": float(taus.mean()),
        "tau_std": float(taus.std(ddof=1)) if taus.size > 1 else 0.0,
        "tau_min": float(taus.min()),
        "tau_max": float(taus.max()),
        "fallback_rate": float(np.mean([bool(t.fallback) for t in thresholds])),
    }


__all__ = [
    "POTThreshold",
    "StreamingSPOT",
    "fit_gpd",
    "fit_gpd_moments",
    "gpd_quantile",
    "rolling_threshold",
    "threshold_summary",
]
