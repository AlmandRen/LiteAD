"""同源告警合并：按服务、时间与指标族判定同源，提供离线批量与在线流式两种实现。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class CandidateAlert:
    """候选告警 ``a_i = (t_i, e_i, m_i, s_i)``。"""

    t: int                 # 采样点下标
    ts: float              # 秒级时间戳
    svc: str
    inst: str
    family: str
    dim: int = -1
    score: float = 0.0

    def key(self) -> Tuple[str, str, str]:
        return (self.svc, self.inst, self.family)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t": self.t, "ts": self.ts, "svc": self.svc, "inst": self.inst,
            "family": self.family, "dim": self.dim, "score": self.score,
        }


@dataclass
class AlertGroup:
    """聚合告警 ``G = (svc, I, F, t_start, t_end, s_max, n_raw)``。"""

    gid: int
    svc: str
    insts: Set[str] = field(default_factory=set)
    families: Set[str] = field(default_factory=set)
    t_start: int = 0
    t_end: int = 0
    ts_start: float = 0.0
    ts_end: float = 0.0
    s_max: float = 0.0
    n_raw: int = 0
    primary_family: str = ""
    suppressed: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    def add(self, alert: CandidateAlert) -> None:
        if not self.insts:
            self.t_start, self.ts_start = alert.t, alert.ts
            self.primary_family = alert.family
        self.insts.add(alert.inst)
        self.families.add(alert.family)
        if alert.t < self.t_start or self.n_raw == 0:
            self.t_start, self.ts_start = min(self.t_start, alert.t), min(self.ts_start, alert.ts)
        if alert.t >= self.t_end:
            self.t_end, self.ts_end = alert.t, alert.ts
        self.s_max = max(self.s_max, float(alert.score))
        self.n_raw += 1

    def absorb(self, other: "AlertGroup") -> None:
        """把同源的另一个组并入本组。"""
        self.insts |= other.insts
        self.families |= other.families
        if other.t_start < self.t_start:
            self.t_start, self.ts_start = other.t_start, other.ts_start
        if other.t_end > self.t_end:
            self.t_end, self.ts_end = other.t_end, other.ts_end
        self.s_max = max(self.s_max, other.s_max)
        self.n_raw += other.n_raw
        self.suppressed = self.suppressed or other.suppressed

    def interval(self) -> Tuple[int, int]:
        return (int(self.t_start), int(self.t_end))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gid": self.gid,
            "svc": self.svc,
            "insts": sorted(self.insts),
            "families": sorted(self.families),
            "t_start": self.t_start,
            "t_end": self.t_end,
            "ts_start": self.ts_start,
            "ts_end": self.ts_end,
            "s_max": self.s_max,
            "n_raw": self.n_raw,
            "primary_family": self.primary_family,
            "suppressed": self.suppressed,
        }

    @property
    def duration_steps(self) -> int:
        return int(self.t_end - self.t_start + 1)


# --------------------------------------------------------------------------- #
# 同源判定
# --------------------------------------------------------------------------- #
def same_source(a: CandidateAlert, b: CandidateAlert, T_m_steps: int) -> bool:
    if a.svc != b.svc:
        return False
    if abs(int(a.t) - int(b.t)) > int(T_m_steps):
        return False
    return (a.inst == b.inst) or (a.family == b.family)


# --------------------------------------------------------------------------- #
# 并查集
# --------------------------------------------------------------------------- #
class _DSU:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return ra


# --------------------------------------------------------------------------- #
# 批量合并
# --------------------------------------------------------------------------- #
def merge_alerts(
    alerts: Sequence[CandidateAlert],
    T_m_steps: int,
    same_service_only: bool = True,
) -> List[AlertGroup]:
    """批量同源合并（离线评估用）。"""
    if not alerts:
        return []

    T = int(max(0, T_m_steps))
    ordered = sorted(alerts, key=lambda a: (a.t, a.svc, a.inst, a.family))
    dsu = _DSU(len(ordered))

    inst_bucket: Dict[Tuple[str, str], Deque[Tuple[int, int]]] = {}
    family_bucket: Dict[Tuple[str, str], Deque[Tuple[int, int]]] = {}
    svc_bucket: Dict[str, Deque[Tuple[int, int]]] = {}

    def _prune(bucket: Deque[Tuple[int, int]], t: int) -> None:
        while bucket and t - bucket[0][0] > T:
            bucket.popleft()

    for idx, alert in enumerate(ordered):
        inst_key = (alert.svc, alert.inst)
        family_key = (alert.svc, alert.family)
        neighbors: List[int] = []

        for bucket in (inst_bucket.get(inst_key), family_bucket.get(family_key)):
            if bucket is None:
                continue
            _prune(bucket, alert.t)
            neighbors.extend(i for _, i in bucket)

        if not same_service_only:
            bucket = svc_bucket.get(alert.svc)
            if bucket is not None:
                _prune(bucket, alert.t)
                neighbors.extend(i for _, i in bucket)

        for nb in neighbors:
            dsu.union(idx, nb)

        inst_bucket.setdefault(inst_key, deque()).append((alert.t, idx))
        family_bucket.setdefault(family_key, deque()).append((alert.t, idx))
        svc_bucket.setdefault(alert.svc, deque()).append((alert.t, idx))

    # 按连通分量聚合
    components: Dict[int, List[int]] = {}
    for idx in range(len(ordered)):
        components.setdefault(dsu.find(idx), []).append(idx)

    groups: List[AlertGroup] = []
    for gid, (_, members) in enumerate(sorted(components.items(), key=lambda kv: ordered[kv[1][0]].t)):
        first = ordered[members[0]]
        group = AlertGroup(gid=gid, svc=first.svc, primary_family=first.family)
        for idx in members:
            group.add(ordered[idx])
        groups.append(group)
    return groups


# --------------------------------------------------------------------------- #
# 在线合并
# --------------------------------------------------------------------------- #
class OnlineMerger:
    """在线同源合并：新增候选告警立即判定是「新建组」还是「并入已有组」。"""

    def __init__(self, T_m_steps: int, max_groups: int = 4096) -> None:
        self.T_m_steps = int(max(0, T_m_steps))
        self.max_groups = int(max_groups)
        self._active: List[AlertGroup] = []
        self._next_gid = 0
        self.closed: List[AlertGroup] = []
        self._last_t = -1

    # ------------------------------------------------------------------ #
    def _expire(self, t: int) -> None:
        """把超过 ``T_m`` 没有新告警的组标记结束。"""
        keep: List[AlertGroup] = []
        for group in self._active:
            if t - group.t_end > self.T_m_steps:
                group.meta["closed_at"] = int(t)
                self.closed.append(group)
            else:
                keep.append(group)
        self._active = keep

    def add(self, alert: CandidateAlert) -> Tuple[Optional[AlertGroup], bool]:
        """返回 ``(受影响的组, 是否新建)``；调用方可据此决定是否立刻输出告警。"""
        self._last_t = max(self._last_t, alert.t)
        self._expire(alert.t)

        matches = [
            g for g in self._active
            if g.svc == alert.svc
            and abs(alert.t - g.t_end) <= self.T_m_steps
            and (alert.inst in g.insts or alert.family in g.families)
        ]

        if not matches:
            group = AlertGroup(gid=self._next_gid, svc=alert.svc)
            self._next_gid += 1
            group.add(alert)
            self._active.append(group)
            return group, True

        # 多个组可能同时匹配，合并为一个（故障扩散）
        target = matches[0]
        target.add(alert)
        for other in matches[1:]:
            target.absorb(other)
            self._active.remove(other)
        return target, False

    def flush(self) -> List[AlertGroup]:
        """结束时把所有活跃组归档。"""
        self.closed.extend(self._active)
        self._active = []
        return self.closed

    @property
    def groups(self) -> List[AlertGroup]:
        return list(self.closed) + list(self._active)


def group_from_segment(
    gid: int,
    stream: Any,
    start: int,
    end: int,
    dim_residual: Optional[Any] = None,
    family_of: Optional[Any] = None,
) -> AlertGroup:
    """把一段连续候选告警点转成一个「降噪前」的聚合告警。

    仅用于表 6 的“仅 POT 阈值”基线（未做同源合并时，
    连续候选点本就应视为一次告警，否则 CR 会被人为抬高）。
    """
    import numpy as np

    scores = np.asarray(stream.scores)
    group = AlertGroup(gid=gid, svc=stream.svc, primary_family="all")
    group.insts.add(stream.inst)
    group.families.add("all")
    group.t_start, group.t_end = int(start), int(end)
    group.ts_start = float(stream.timestamps[start])
    group.ts_end = float(stream.timestamps[end])
    piece = scores[start : end + 1]
    group.s_max = float(np.max(piece)) if piece.size else 0.0
    group.n_raw = int(end - start + 1)
    if dim_residual is not None and family_of is not None:
        dims = np.asarray(dim_residual[start : end + 1]).mean(axis=0)
        dim = int(np.argmax(dims))
        group.primary_family = family_of(dim)
        group.meta["dominant_dim"] = dim
    return group


__all__ = [
    "AlertGroup",
    "CandidateAlert",
    "OnlineMerger",
    "group_from_segment",
    "merge_alerts",
    "same_source",
]
