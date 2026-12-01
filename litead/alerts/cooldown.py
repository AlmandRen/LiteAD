"""冷却抑制：同一服务—指标族在冷却期内不重复生成告警。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .merge import AlertGroup


def cooldown_key(group: AlertGroup) -> Tuple[str, str]:
    """冷却键：服务 + 主导指标族。"""
    family = group.primary_family or (sorted(group.families)[0] if group.families else "all")
    return (group.svc, family)


@dataclass
class CooldownSuppressor:
    """在线冷却抑制器。"""

    T_c_steps: int = 40
    _emitted: Dict[Tuple[str, str], AlertGroup] = field(default_factory=dict)
    _stats: Dict[str, int] = field(default_factory=lambda: {"passed": 0, "suppressed": 0})

    def push(self, group: AlertGroup) -> Tuple[AlertGroup, bool]:
        """返回 ``(输出组, 是否作为新告警输出)``。"""
        key = cooldown_key(group)
        last = self._emitted.get(key)
        if last is not None and group.t_start <= last.t_end + int(self.T_c_steps):
            # 冷却期内：并入已有告警，不再单独输出
            last.absorb(group)
            last.suppressed = True
            self._stats["suppressed"] += 1
            return last, False
        self._emitted[key] = group
        self._stats["passed"] += 1
        return group, True

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)


def apply_cooldown(groups: Sequence[AlertGroup], T_c_steps: int) -> List[AlertGroup]:
    """批量冷却抑制，返回实际输出的告警列表（保持时间顺序）。"""
    suppressor = CooldownSuppressor(T_c_steps=int(T_c_steps))
    output: List[AlertGroup] = []
    for group in sorted(groups, key=lambda g: (g.t_start, g.gid)):
        merged, emitted = suppressor.push(group)
        if emitted:
            output.append(merged)
    return output


def cooldown_summary(groups: Sequence[AlertGroup], T_c_steps: int) -> Dict[str, Any]:
    """统计冷却带来的告警压缩。"""
    suppressed = [g for g in groups if g.suppressed]
    return {
        "groups_in": len(groups),
        "groups_out": len(apply_cooldown(groups, T_c_steps)),
        "suppressed_groups": len(suppressed),
        "T_c_steps": int(T_c_steps),
    }


__all__ = ["CooldownSuppressor", "apply_cooldown", "cooldown_key", "cooldown_summary"]
