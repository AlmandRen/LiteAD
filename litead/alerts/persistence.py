"""K-of-L 持续时长过滤：最近 L 点中至少 K 点超阈值才确认告警。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np


def rolling_counts(flags: np.ndarray, L: int) -> np.ndarray:
    """最近 ``L`` 点（含当前点）内 ``flags`` 为真的个数。"""
    flags = np.asarray(flags, dtype=np.int64).reshape(-1)
    L = int(max(1, L))
    cs = np.concatenate(([0], np.cumsum(flags)))
    t = np.arange(flags.size)
    left = np.maximum(0, t - L + 1)
    return cs[t + 1] - cs[left]


def k_of_l_flags(
    candidate_flags: np.ndarray,
    K: int,
    L: int,
    require_current: bool = False,
) -> np.ndarray:
    """返回确认后的逐点告警标志 ``b_t``。"""
    flags = np.asarray(candidate_flags).astype(bool).reshape(-1)
    if flags.size == 0:
        return flags.copy()
    confirmed = rolling_counts(flags.astype(np.int64), L) >= int(K)
    if require_current:
        confirmed &= flags
    return confirmed


def confirmation_delay_seconds(K: int, step_seconds: float) -> float:
    """确认延迟 ``(K-1)Δt``；最坏不超过 ``(L-1)Δt``。"""
    return float(max(0, int(K) - 1) * float(step_seconds))


def worst_delay_seconds(L: int, step_seconds: float) -> float:
    return float(max(0, int(L) - 1) * float(step_seconds))


@dataclass
class KOfLState:
    """在线版本：逐点喂入分数，返回 ``b_t``。"""

    K: int = 3
    L: int = 5
    require_current: bool = False

    def __post_init__(self) -> None:
        self._buffer: list[int] = []

    def update(self, is_candidate: bool) -> bool:
        self._buffer.append(1 if is_candidate else 0)
        if len(self._buffer) > int(self.L):
            self._buffer.pop(0)
        if sum(self._buffer) < int(self.K):
            return False
        if self.require_current and not is_candidate:
            return False
        return True

    def reset(self) -> None:
        self._buffer.clear()


def persistence_stats(candidate_flags: np.ndarray, confirmed_flags: np.ndarray) -> Dict[str, Any]:
    """过滤前后的候选点数统计。"""
    cand = np.asarray(candidate_flags).astype(bool)
    conf = np.asarray(confirmed_flags).astype(bool)
    return {
        "raw_points": int(cand.sum()),
        "confirmed_points": int(conf.sum()),
        "suppressed_points": int(cand.sum() - (cand & conf).sum()),
    }


__all__ = [
    "KOfLState",
    "confirmation_delay_seconds",
    "k_of_l_flags",
    "persistence_stats",
    "rolling_counts",
    "worst_delay_seconds",
]
