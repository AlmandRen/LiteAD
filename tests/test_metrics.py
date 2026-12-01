"""检测与告警指标单元测试。"""

import numpy as np
import pytest

from litead.eval.alert_metrics import evaluate_alerts
from litead.eval.detection_metrics import (
    auc_pr,
    auc_roc,
    evaluate_detection,
    event_metrics,
    flags_to_events,
    point_metrics,
)


# --------------------------------------------------------------------------- #
def test_point_metrics_perfect_and_empty():
    y = np.array([0, 1, 1, 0, 0])
    perfect = point_metrics(y, y.copy())
    assert perfect["point_precision"] == pytest.approx(1.0)
    assert perfect["point_recall"] == pytest.approx(1.0)
    assert perfect["point_f1"] == pytest.approx(1.0)

    none = point_metrics(y, np.zeros_like(y))
    assert none["point_f1"] == 0.0


def test_auc_roc_ranks_scores_correctly():
    y = np.array([0, 0, 1, 1])
    good = np.array([0.1, 0.2, 0.8, 0.9])
    bad = np.array([0.9, 0.8, 0.2, 0.1])
    assert auc_roc(y, good) == pytest.approx(1.0)
    assert auc_roc(y, bad) == pytest.approx(0.0)
    assert 0.0 <= auc_pr(y, good) <= 1.0


def test_auc_handles_single_class():
    assert np.isnan(auc_roc(np.zeros(5), np.random.rand(5))) or auc_roc(np.zeros(5), np.random.rand(5)) == 0.0


def test_flags_to_events_basic():
    flags = np.array([0, 1, 1, 0, 0, 1, 0])
    events = flags_to_events(flags)
    assert events == [(1, 2), (5, 5)]


def test_flags_to_events_merge_gap():
    flags = np.array([0, 1, 1, 0, 1, 1, 0])
    assert flags_to_events(flags, merge_gap_steps=1) == [(1, 5)]


# --------------------------------------------------------------------------- #
def test_event_metrics_with_tolerance():
    gt = [(10, 20), (40, 50)]
    pred = [(11, 19), (60, 70)]          # 第一个命中（容差内），第二个是误报
    metrics = event_metrics(gt, pred, delta=2)
    assert metrics["event_recall"] == pytest.approx(0.5)
    assert metrics["event_precision"] == pytest.approx(0.5)
    assert metrics["event_f1"] == pytest.approx(0.5)


def test_event_metrics_without_tolerance_misses():
    gt = [(10, 20)]
    pred = [(22, 30)]                     # 无容差时相邻不重叠
    assert event_metrics(gt, pred, delta=0)["event_recall"] == 0.0


def test_evaluate_detection_returns_all_keys():
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.1).astype(int)
    scores = rng.random(200) + y * 0.5
    out = evaluate_detection(y_true=y, scores=scores, pred_flags=scores > 0.8, delta_steps=2)
    for key in ("point_precision", "point_recall", "point_f1", "event_f1", "auc_roc", "auc_pr"):
        assert key in out


# --------------------------------------------------------------------------- #
def test_alert_metrics_cr_and_farr():
    gt = [(10, 20), (40, 50)]
    # 原始候选：两段，各 5 个点
    raw_segments = [(5, 9), (10, 20), (30, 34), (40, 50)]
    groups = [(10, 20), (31, 33)]        # 输出 2 条告警，1 条命中
    out = evaluate_alerts(
        group_intervals=groups, gt_events=gt, delta_steps=1,
        raw_segments=raw_segments, raw_points=19, step_seconds=60.0, n_points=100,
    )
    assert out["AP"] == pytest.approx(0.5)
    assert out["AR"] == pytest.approx(0.5)
    assert out["CR"] == pytest.approx(19 / 2)
    assert 0.0 <= out["FARR"] <= 1.0
    assert np.isfinite(out["MTTD_s"])


def test_alert_metrics_perfect_case():
    gt = [(10, 20)]
    out = evaluate_alerts(
        group_intervals=[(10, 20)], gt_events=gt, delta_steps=1,
        raw_segments=[(10, 20)], raw_points=11, step_seconds=60.0, n_points=100,
    )
    assert out["AP"] == 1.0 and out["AR"] == 1.0
    assert out["MTTD_s"] == 0.0
    assert out["daily_alarms"] > 0
