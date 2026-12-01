"""检测精度指标：点级 P/R/F1、事件级 F1 与 AUC-ROC/PR。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# 基础
# --------------------------------------------------------------------------- #
def _as_binary(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x).reshape(-1) > 0).astype(np.int8)


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """逐点精确率/召回率/F1。"""
    t = _as_binary(y_true)
    p = _as_binary(y_pred)
    tp = float(np.sum((t == 1) & (p == 1)))
    fp = float(np.sum((t == 0) & (p == 1)))
    fn = float(np.sum((t == 1) & (p == 0)))
    tn = float(np.sum((t == 0) & (p == 0)))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "point_precision": precision,
        "point_recall": recall,
        "point_f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def point_adjust(y_true: np.ndarray, y_pred: np.ndarray, strict: bool = False) -> np.ndarray:
    """OmniAnomaly 官方评估里的 point-adjust：异常段内命中一点即整段算对。

    仅作为补充指标（执行清单 6.1 明确提示它会虚高 F1）。
    """
    t = _as_binary(y_true)
    p = _as_binary(y_pred).copy()
    if t.sum() == 0:
        return p
    edges = np.diff(np.concatenate(([0], t, [0])))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    for start, end in zip(starts, ends):
        segment_pred = p[start : end + 1]
        if segment_pred.sum() > 0:
            p[start : end + 1] = 1
        elif strict:
            p[start : end + 1] = 0
    return p


def point_metrics_adjusted(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    adjusted = point_adjust(y_true, y_pred)
    out = point_metrics(y_true, adjusted)
    return {f"point_{k}": v for k, v in out.items() if k in ("precision", "recall", "f1")}


# --------------------------------------------------------------------------- #
# AUC
# --------------------------------------------------------------------------- #
def _rankdata(values: np.ndarray) -> np.ndarray:
    """平均秩（与 scipy.stats.rankdata 的 'average' 一致）。"""
    values = np.asarray(values, dtype=float).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    i = 0
    while i < values.size:
        j = i + 1
        while j < values.size and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0  # 秩从 1 开始
        i = j
    return ranks


def auc_roc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUC-ROC（Mann-Whitney U 形式，处理并列值）。"""
    y = _as_binary(y_true)
    s = np.asarray(scores, dtype=float).reshape(-1)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(s)
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def auc_pr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUC-PR（平均精度，按 sklearn 的阶梯式积分）。"""
    y = _as_binary(y_true)
    s = np.asarray(scores, dtype=float).reshape(-1)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    # 只在分数变化处取值，避免并列分数造成虚假提升
    s_sorted = s[order]
    keep = np.where(np.diff(s_sorted, append=-np.inf) != 0)[0]
    precision, recall = precision[keep], recall[keep]
    ap = 0.0
    prev_recall = 0.0
    for prec, rec in zip(precision, recall):
        ap += float(prec) * (float(rec) - prev_recall)
        prev_recall = float(rec)
    return float(ap)


# --------------------------------------------------------------------------- #
# 事件级
# --------------------------------------------------------------------------- #
def flags_to_events(flags: np.ndarray, merge_gap_steps: int = 0, min_duration: int = 1) -> List[Tuple[int, int]]:
    """把逐点 0/1 序列转成左闭右闭的连续事件区间。"""
    f = _as_binary(flags)
    if f.size == 0:
        return []
    edges = np.diff(np.concatenate(([0], f, [0])))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    events = [[int(s), int(e)] for s, e in zip(starts, ends) if (e - s + 1) >= int(min_duration)]
    if merge_gap_steps > 0 and len(events) > 1:
        merged = [events[0]]
        for s, e in events[1:]:
            if s - merged[-1][1] - 1 <= int(merge_gap_steps):
                merged[-1][1] = e
            else:
                merged.append([s, e])
        events = merged
    return [(int(s), int(e)) for s, e in events]


def events_overlap(a: Tuple[int, int], b: Tuple[int, int], delta: int = 0) -> bool:
    """区间 a、b 在容差 ``delta`` 内是否重叠。"""
    return a[0] <= b[1] + int(delta) and b[0] <= a[1] + int(delta)


def match_events(
    gt_events: Sequence[Tuple[int, int]],
    pred_events: Sequence[Tuple[int, int]],
    delta: int = 0,
    matching: str = "set",
) -> Dict[str, Any]:
    """事件匹配。

    ``set``：只要存在重叠即认为命中（论文 3.6.4 的集合式定义）；
    ``one_to_one``：贪心一对一匹配，避免一条长告警覆盖多个真实事件时虚高召回。
    """
    gt_events = [tuple(map(int, e)) for e in gt_events]
    pred_events = [tuple(map(int, e)) for e in pred_events]
    matched_pred: List[int] = []
    matched_gt: List[int] = []

    if matching == "set":
        for i, pe in enumerate(pred_events):
            if any(events_overlap(pe, ge, delta) for ge in gt_events):
                matched_pred.append(i)
        for j, ge in enumerate(gt_events):
            if any(events_overlap(pe, ge, delta) for pe in pred_events):
                matched_gt.append(j)
    elif matching == "one_to_one":
        used_gt: set[int] = set()
        pairs: List[Tuple[int, int, float]] = []
        for i, pe in enumerate(pred_events):
            for j, ge in enumerate(gt_events):
                if events_overlap(pe, ge, delta):
                    overlap = min(pe[1], ge[1]) - max(pe[0], ge[0]) + 1
                    pairs.append((i, j, float(overlap)))
        pairs.sort(key=lambda x: (-x[2], x[0], x[1]))
        used_pred: set[int] = set()
        for i, j, _ in pairs:
            if i in used_pred or j in used_gt:
                continue
            used_pred.add(i)
            used_gt.add(j)
            matched_pred.append(i)
            matched_gt.append(j)
    else:
        raise ValueError(f"未知 matching={matching!r}，可选 set / one_to_one")

    return {
        "gt_events": len(gt_events),
        "pred_events": len(pred_events),
        "gt_matched": len(matched_gt),
        "pred_matched": len(matched_pred),
        "matched_pred_ids": matched_pred,
        "matched_gt_ids": matched_gt,
    }


def event_metrics(
    gt_events: Sequence[Tuple[int, int]],
    pred_events: Sequence[Tuple[int, int]],
    delta: int = 0,
    matching: str = "set",
) -> Dict[str, float]:
    m = match_events(gt_events, pred_events, delta, matching)
    precision = m["pred_matched"] / m["pred_events"] if m["pred_events"] else 0.0
    recall = m["gt_matched"] / m["gt_events"] if m["gt_events"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "gt_events": int(m["gt_events"]),
        "pred_events": int(m["pred_events"]),
    }


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def evaluate_detection(
    y_true: np.ndarray,
    scores: np.ndarray,
    pred_flags: np.ndarray,
    delta_steps: int = 4,
    event_matching: str = "set",
    merge_gap_steps: int = 0,
    point_adjust_f1: bool = False,
) -> Dict[str, float]:
    """一次性给出表 4 所需全部指标。"""
    y = _as_binary(y_true)
    out: Dict[str, float] = {}
    out.update(point_metrics(y, pred_flags))
    out["auc_roc"] = auc_roc(y, scores)
    out["auc_pr"] = auc_pr(y, scores)

    if point_adjust_f1:
        adjusted = point_adjust(y, pred_flags)
        adj = point_metrics(y, adjusted)
        out["point_f1_adjust"] = adj["point_f1"]
        out["point_p_adjust"] = adj["point_precision"]
        out["point_r_adjust"] = adj["point_recall"]

    gt_events = flags_to_events(y, merge_gap_steps=merge_gap_steps)
    pred_events = flags_to_events(pred_flags, merge_gap_steps=merge_gap_steps)
    out.update(event_metrics(gt_events, pred_events, delta_steps, event_matching))
    out["predicted_events"] = int(len(pred_events))
    return out


def best_f1_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_steps: int = 200,
) -> Dict[str, float]:
    """在给定分数上搜索最优 F1 阈值。

    **只允许在验证集上调用**；用于报告「若允许调阈值，性能上界多少」，
    不能用于测试集选阈值（执行清单 6.2 的阈值泄漏警告）。
    """
    y = _as_binary(y_true)
    s = np.asarray(scores, dtype=float).reshape(-1)
    candidates = np.quantile(s, np.linspace(0.5, 0.999, int(n_steps)))
    best = {"tau": float("nan"), "f1": -1.0}
    for tau in candidates:
        metrics = point_metrics(y, s > tau)
        if metrics["point_f1"] > best["f1"]:
            best = {"tau": float(tau), "f1": float(metrics["point_f1"])}
    return best


__all__ = [
    "auc_pr",
    "auc_roc",
    "best_f1_threshold",
    "evaluate_detection",
    "event_metrics",
    "events_overlap",
    "flags_to_events",
    "match_events",
    "point_adjust",
    "point_metrics",
    "point_metrics_adjusted",
]
