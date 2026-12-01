"""告警质量指标：AP、AR、压缩率、虚假告警降低率与平均检测时延。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .detection_metrics import events_overlap, flags_to_events


# --------------------------------------------------------------------------- #
# 区间工具
# --------------------------------------------------------------------------- #
def segments_from_points(indices: Sequence[int]) -> List[Tuple[int, int]]:
    """把候选点下标集合转成连续段。"""
    idx = np.asarray(sorted(set(int(i) for i in indices)), dtype=np.int64)
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [idx.size - 1]))
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends)]


def segments_from_flags(flags: np.ndarray) -> List[Tuple[int, int]]:
    return flags_to_events(flags, merge_gap_steps=0)


def _count_false_alarms(
    intervals: Sequence[Tuple[float, float]],
    gt_events: Sequence[Tuple[int, int]],
    delta: int,
) -> int:
    """不与任何真实事件（容差 δ）重叠的区间数。"""
    if not intervals:
        return 0
    n_fp = 0
    for start, end in intervals:
        s, e = int(round(start)), int(round(end))
        if not any(events_overlap((s, e), ge, delta) for ge in gt_events):
            n_fp += 1
    return n_fp


def _first_detection(
    group_intervals: Sequence[Tuple[float, float]],
    event: Tuple[int, int],
    delta: int,
) -> Optional[float]:
    """覆盖该事件的最早告警起始时刻（秒）。"""
    candidates = [
        float(start) for start, end in group_intervals
        if events_overlap((int(round(start)), int(round(end))), event, delta)
    ]
    return min(candidates) if candidates else None


# --------------------------------------------------------------------------- #
# 主评估
# --------------------------------------------------------------------------- #
def evaluate_alerts(
    group_intervals: Sequence[Tuple[float, float]],
    gt_events: Sequence[Tuple[int, int]],
    delta_steps: int = 4,
    raw_segments: Optional[Sequence[Tuple[int, int]]] = None,
    raw_points: Optional[int] = None,
    step_seconds: float = 15.0,
    n_points: Optional[int] = None,
    clamp_mttd: bool = True,
) -> Dict[str, float]:
    """计算 AP / AR / CR / FARR / MTTD 与日均告警量。

    Parameters
    ----------
    group_intervals:
        输出聚合告警的区间（以**采样点下标**表示的 ``(t_start, t_end)``）。
    gt_events:
        真实异常事件区间（采样点下标，左闭右闭）。
    raw_segments:
        降噪前的候选告警段（连续候选点合并后的区间），用于 ``FP_raw``。
    raw_points:
        降噪前的候选告警点数 ``N_raw``，用于 CR。
    """
    gt_events = [tuple(map(int, e)) for e in gt_events]
    intervals = [(float(s), float(e)) for s, e in group_intervals]

    n_groups = len(intervals)
    gt_covered = sum(
        1 for ge in gt_events
        if any(events_overlap((int(round(s)), int(round(e))), ge, delta_steps) for s, e in intervals)
    )
    group_true = sum(
        1 for s, e in intervals
        if any(events_overlap((int(round(s)), int(round(e))), ge, delta_steps) for ge in gt_events)
    )

    ap = group_true / n_groups if n_groups else 0.0
    ar = gt_covered / len(gt_events) if gt_events else 0.0
    if raw_segments is not None:
        raw_count = int(raw_points) if raw_points is not None else int(
            sum(e - s + 1 for s, e in raw_segments)
        )
        fp_raw = _count_false_alarms(raw_segments, gt_events, delta_steps)
    else:
        raw_count = int(raw_points or n_groups)
        fp_raw = 0
    cr = raw_count / n_groups if n_groups else float("nan")
    fp_post = _count_false_alarms(intervals, gt_events, delta_steps)
    farr = (fp_raw - fp_post) / fp_raw if fp_raw > 0 else 0.0

    # MTTD：仅统计被检出的事件
    times = []
    for ge in gt_events:
        start_ts = _first_detection(intervals, ge, delta_steps)
        if start_ts is None:
            continue
        delay = (start_ts - float(ge[0])) * float(step_seconds)
        if clamp_mttd:
            delay = max(0.0, delay)
        times.append(delay)
    mttd = float(np.mean(times)) if times else float("nan")

    days = None
    if n_points is not None and n_points > 0:
        days = float(n_points) * float(step_seconds) / 86400.0
    daily = float(n_groups) / days if days else float("nan")

    return {
        "output_alerts": int(n_groups),
        "raw_points": int(raw_count),
        "gt_events": int(len(gt_events)),
        "gt_covered": int(gt_covered),
        "AP": float(ap),
        "AR": float(ar),
        "CR": float(cr),
        "FARR": float(farr),
        "MTTD_s": float(mttd),
        "FP_raw": int(fp_raw),
        "FP_post": int(fp_post),
        "daily_alarms": float(daily),
        "mttd_samples": int(len(times)),
    }


def evaluate_alert_stages(
    stage_runs: Dict[str, Any],
    gt_events: Sequence[Tuple[int, int]],
    delta_steps: int,
    step_seconds: float,
    n_points: int,
) -> List[Dict[str, Any]]:
    """把 ``AlertPipeline.run_stages`` 的结果转成表 6 的行。"""
    rows: List[Dict[str, Any]] = []
    for stage_name, run in stage_runs.items():
        metrics = evaluate_alerts(
            group_intervals=[(g.t_start, g.t_end) for g in run.groups],
            gt_events=gt_events,
            delta_steps=delta_steps,
            raw_segments=[(s, e) for _, _, s, e in run.candidate_segments],
            raw_points=run.raw_points,
            step_seconds=step_seconds,
            n_points=n_points,
        )
        metrics["stage"] = stage_name
        metrics["tau"] = float(run.tau)
        metrics["confirmed_points"] = int(run.confirmed_points)
        rows.append(metrics)
    return rows


def alert_rows_table(rows: Sequence[Dict[str, Any]]) -> str:
    """生成控制台用的简易 Markdown 表。"""
    header = ["配置", "原始告警点", "输出告警数", "AP", "AR", "CR", "FARR", "MTTD/s"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append(
            "| {} | {} | {} | {:.4f} | {:.4f} | {:.2f} | {:.4f} | {:.1f} |".format(
                row.get("stage", "-"),
                row.get("raw_points", 0),
                row.get("output_alerts", 0),
                row.get("AP", 0.0),
                row.get("AR", 0.0),
                row.get("CR", 0.0) if np.isfinite(row.get("CR", 0.0)) else 0.0,
                row.get("FARR", 0.0),
                row.get("MTTD_s", 0.0) if np.isfinite(row.get("MTTD_s", 0.0)) else 0.0,
            )
        )
    return "\n".join(lines)


__all__ = [
    "alert_rows_table",
    "evaluate_alert_stages",
    "evaluate_alerts",
    "segments_from_flags",
    "segments_from_points",
]
