"""告警降噪流水线：候选告警 → K-of-L → 同源合并 → 冷却抑制，逐级产出结果供对比。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cooldown import apply_cooldown
from .merge import AlertGroup, CandidateAlert, group_from_segment, merge_alerts
from .persistence import k_of_l_flags


# --------------------------------------------------------------------------- #
# 输入流
# --------------------------------------------------------------------------- #
@dataclass
class StreamSpec:
    """单个监控实体的分数流。"""

    svc: str
    inst: str
    scores: np.ndarray
    timestamps: Optional[np.ndarray] = None
    dim_residual: Optional[np.ndarray] = None
    name: str = ""
    step_seconds: float = 15.0

    def __post_init__(self) -> None:
        self.scores = np.asarray(self.scores, dtype=float).reshape(-1)
        if self.timestamps is None:
            self.timestamps = np.arange(self.scores.size, dtype=float) * float(self.step_seconds)
        else:
            self.timestamps = np.asarray(self.timestamps, dtype=float).reshape(-1)
        if self.timestamps.size != self.scores.size:
            raise ValueError(
                f"{self.name or self.inst}: 分数长度 {self.scores.size} 与时间戳 "
                f"{self.timestamps.size} 不一致"
            )
        if self.dim_residual is not None:
            self.dim_residual = np.asarray(self.dim_residual)
            if self.dim_residual.shape[0] != self.scores.size:
                raise ValueError(f"{self.inst}: dim_residual 行数与分数长度不一致")
        if not self.name:
            self.name = self.inst


@dataclass
class AlertRun:
    """一次降噪运行的结果。"""

    raw_points: int = 0
    confirmed_points: int = 0
    candidate_segments: List[Tuple[str, str, int, int]] = field(default_factory=list)
    groups: List[AlertGroup] = field(default_factory=list)
    tau: float = float("nan")
    config: Dict[str, Any] = field(default_factory=dict)
    candidates: List[CandidateAlert] = field(default_factory=list)

    @property
    def output_alerts(self) -> int:
        return len(self.groups)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_points": int(self.raw_points),
            "confirmed_points": int(self.confirmed_points),
            "candidate_segments": int(len(self.candidate_segments)),
            "output_alerts": int(self.output_alerts),
            "tau": float(self.tau),
            **self.config,
        }


# --------------------------------------------------------------------------- #
# 流水线
# --------------------------------------------------------------------------- #
class AlertPipeline:
    """三级告警降噪（各组件可通过配置开关关闭，用于消融实验）。"""

    def __init__(
        self,
        K: int = 3,
        L: int = 5,
        T_m_steps: int = 20,
        T_c_steps: int = 40,
        family_of: Optional[Any] = None,
        family_map: Optional[Dict[str, List[int]]] = None,
        family_fallback: str = "misc",
        dims: int = 0,
        enable_persistence: bool = True,
        enable_merge: bool = True,
        enable_cooldown: bool = True,
    ) -> None:
        self.K = int(K)
        self.L = int(L)
        self.T_m_steps = int(T_m_steps)
        self.T_c_steps = int(T_c_steps)
        self.enable_persistence = bool(enable_persistence)
        self.enable_merge = bool(enable_merge)
        self.enable_cooldown = bool(enable_cooldown)
        self._last_tau: float = float("nan")
        self.family_map = {
            str(k): [int(x) for x in v] for k, v in (family_map or {}).items()
        }
        self.family_fallback = str(family_fallback)
        if callable(family_of):
            self.family_of = family_of
        elif self.family_map:
            lookup = {d: name for name, dims_ in self.family_map.items() for d in dims_}
            self.family_of = lambda d: lookup.get(int(d), self.family_fallback)  # noqa: E731
        else:
            self.family_of = lambda d: (self.family_fallback if int(d) >= 0 else "all")  # noqa: E731

    @classmethod
    def from_config(cls, cfg: Any, dims: int = 0) -> "AlertPipeline":
        return cls(
            K=cfg.alerts.K,
            L=cfg.alerts.L,
            T_m_steps=cfg.T_m_steps,
            T_c_steps=cfg.T_c_steps,
            family_map=cfg.alerts.family_map,
            family_fallback=cfg.alerts.family_fallback,
            dims=dims,
            enable_persistence=cfg.alerts.use_persistence,
            enable_merge=cfg.alerts.use_merge,
            enable_cooldown=cfg.alerts.use_cooldown,
        )

    # ------------------------------------------------------------------ #
    # 阶段 1：阈值判定
    # ------------------------------------------------------------------ #
    @staticmethod
    def candidate_flags(stream: StreamSpec, tau: float) -> np.ndarray:
        return np.asarray(stream.scores) > float(tau)

    def candidates(
        self,
        streams: Sequence[StreamSpec],
        tau: float,
        use_persistence: bool = True,
    ) -> Tuple[List[CandidateAlert], np.ndarray, Dict[str, int]]:
        """返回候选告警列表、原始候选标志（按流拼接）与统计。"""
        alerts: List[CandidateAlert] = []
        raw_total = 0
        confirmed_total = 0
        for stream in streams:
            flags = self.candidate_flags(stream, tau)
            raw_total += int(flags.sum())
            confirmed = k_of_l_flags(flags, self.K, self.L) if use_persistence else flags
            confirmed_total += int(confirmed.sum())
            for t in np.where(confirmed)[0]:
                dim = -1
                if stream.dim_residual is not None:
                    dim = int(np.argmax(stream.dim_residual[t]))
                alerts.append(
                    CandidateAlert(
                        t=int(t),
                        ts=float(stream.timestamps[t]),
                        svc=str(stream.svc),
                        inst=str(stream.inst),
                        family=self.family_of(dim) if dim >= 0 else "all",
                        dim=dim,
                        score=float(stream.scores[t]),
                    )
                )
        stats = {"raw_points": int(raw_total), "confirmed_points": int(confirmed_total)}
        return alerts, flags, stats

    # ------------------------------------------------------------------ #
    @staticmethod
    def segments(streams: Sequence[StreamSpec], tau: float, use_persistence: bool, K: int, L: int) -> List[Tuple[str, str, int, int]]:
        """把候选点按流聚成连续段。"""
        flags_list = []
        for stream in streams:
            flags = np.asarray(stream.scores) > float(tau)
            if use_persistence:
                flags = k_of_l_flags(flags, K, L)
            flags_list.append(flags)
        return _segments_from_flags(streams, flags_list)

    # ------------------------------------------------------------------ #
    def run_with_flags(
        self,
        streams: Sequence[StreamSpec],
        flag_list: Sequence[np.ndarray],
        use_merge: Optional[bool] = None,
        use_cooldown: Optional[bool] = None,
        build_segments: bool = True,
        tau: Optional[float] = None,
    ) -> AlertRun:
        """用**已给定的确认标志**运行降噪。

        敏感性实验（K 值、阈值重校准）需要把「确认标志」换成别的判定方式，
        但后续合并/冷却流程保持一致，因此单独提供这个入口。
        """
        if tau is not None:
            self._last_tau = float(tau)
        use_merge = self._default(use_merge, self.enable_merge)
        use_cooldown = self._default(use_cooldown, self.enable_cooldown)

        alerts: List[CandidateAlert] = []
        raw_points = 0
        confirmed_points = 0
        for stream, flags in zip(streams, flag_list):
            flags = np.asarray(flags, dtype=bool).reshape(-1)
            if flags.size != stream.scores.size:
                raise ValueError(f"{stream.name}: 标志长度 {flags.size} 与分数长度 {stream.scores.size} 不一致")
            raw_points += int(flags.sum())
            confirmed_points += int(flags.sum())
            for t in np.where(flags)[0]:
                dim = int(np.argmax(stream.dim_residual[t])) if stream.dim_residual is not None else -1
                alerts.append(
                    CandidateAlert(
                        t=int(t), ts=float(stream.timestamps[t]), svc=str(stream.svc),
                        inst=str(stream.inst),
                        family=self.family_of(dim) if dim >= 0 else "all",
                        dim=dim, score=float(stream.scores[t]),
                    )
                )

        if use_merge:
            groups = merge_alerts(alerts, self.T_m_steps)
        else:
            groups = []
            for gid, (svc, inst, s, e) in enumerate(_segments_from_flags(streams, flag_list)):
                stream = next(s_ for s_ in streams if str(s_.inst) == inst and str(s_.svc) == svc)
                groups.append(group_from_segment(gid, stream, s, e, stream.dim_residual, self.family_of))

        if use_cooldown:
            groups = apply_cooldown(groups, self.T_c_steps)
        for gid, group in enumerate(groups):
            group.gid = gid

        segments = _segments_from_flags(streams, flag_list) if build_segments else []
        return AlertRun(
            raw_points=int(raw_points),
            confirmed_points=int(confirmed_points),
            candidate_segments=list(segments),
            groups=list(groups),
            tau=float(self._last_tau),
            config={
                "K": self.K, "L": self.L, "T_m_steps": self.T_m_steps, "T_c_steps": self.T_c_steps,
                "use_persistence": False, "use_merge": bool(use_merge), "use_cooldown": bool(use_cooldown),
            },
            candidates=alerts,
        )

    def run(
        self,
        streams: Sequence[StreamSpec],
        tau: float,
        use_persistence: Optional[bool] = None,
        use_merge: Optional[bool] = None,
        use_cooldown: Optional[bool] = None,
    ) -> AlertRun:
        """执行一次完整降噪（缺省开关由构造参数决定）。"""
        use_persistence = self._default(use_persistence, self.enable_persistence)
        self._last_tau = float(tau)

        flags = []
        for stream in streams:
            candidate = self.candidate_flags(stream, tau)
            flags.append(
                k_of_l_flags(candidate, self.K, self.L) if use_persistence else candidate
            )

        run = self.run_with_flags(
            streams, flags, use_merge=use_merge, use_cooldown=use_cooldown, build_segments=True
        )
        # raw_points 统计的是「降噪前候选告警点」，与是否做 K-of-L 无关
        run.raw_points = int(sum(int(self.candidate_flags(s, tau).sum()) for s in streams))
        run.config["use_persistence"] = bool(use_persistence)
        run.tau = float(tau)
        return run

    def run_stages(self, streams: Sequence[StreamSpec], tau: float) -> Dict[str, AlertRun]:
        """表 6 的四行结果：逐级打开降噪组件。"""
        stages = {
            "仅POT阈值": dict(use_persistence=False, use_merge=False, use_cooldown=False),
            "+K-of-L过滤": dict(use_persistence=True, use_merge=False, use_cooldown=False),
            "+同源合并": dict(use_persistence=True, use_merge=True, use_cooldown=False),
            "+冷却抑制（LiteAD）": dict(use_persistence=True, use_merge=True, use_cooldown=True),
        }
        return {name: self.run(streams, tau, **kwargs) for name, kwargs in stages.items()}

    # ------------------------------------------------------------------ #
    @staticmethod
    def _default(value: Optional[bool], fallback: bool) -> bool:
        return bool(fallback if value is None else value)


def _segments_from_flags(
    streams: Sequence[StreamSpec], flag_list: Sequence[np.ndarray]
) -> List[Tuple[str, str, int, int]]:
    """把每个流的布尔序列转成连续段 ``(svc, inst, start, end)``。"""
    out: List[Tuple[str, str, int, int]] = []
    for stream, flags in zip(streams, flag_list):
        flags = np.asarray(flags, dtype=np.int8).reshape(-1)
        edges = np.diff(np.concatenate(([0], flags, [0])))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0] - 1
        for s, e in zip(starts, ends):
            out.append((str(stream.svc), str(stream.inst), int(s), int(e)))
    return out


__all__ = ["AlertPipeline", "AlertRun", "StreamSpec"]
