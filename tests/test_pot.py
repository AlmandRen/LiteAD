"""POT 阈值单元测试：GPD 拟合、退化回退与滚动重校准。"""

import numpy as np

from litead.detection.pot import POTThreshold, gpd_quantile, rolling_threshold
from litead.utils import mean_std


def _tail_scores(n=2000, seed=3):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n)
    # 制造重尾：往尾部注入极值
    idx = rng.choice(n, size=40, replace=False)
    base[idx] += rng.uniform(2.0, 6.0, size=40)
    return base


def test_pot_fit_gpd_gives_tail_threshold():
    scores = _tail_scores()
    th = POTThreshold.fit(scores, init_quantile=0.95, q=1e-3, min_exceedances=50)
    assert th.tau > np.quantile(scores, 0.95)
    assert th.fallback is False
    assert th.nu >= 50
    # 超过阈值的点应远少于 1%
    assert (scores > th.tau).mean() < 0.01


def test_pot_serialization_roundtrip():
    th = POTThreshold.fit(_tail_scores(), q=1e-3)
    clone = POTThreshold.from_dict(th.to_dict())
    assert abs(clone.tau - th.tau) < 1e-9
    assert abs(clone.u - th.u) < 1e-9


def test_pot_fallback_when_too_few_exceedances():
    rng = np.random.default_rng(4)
    scores = rng.normal(size=60)          # N_u = 3 < 50
    th = POTThreshold.fit(scores, init_quantile=0.95, q=1e-3, min_exceedances=50)
    assert th.fallback is True
    assert "退化为经验分位" in (th.note or "")
    assert np.isfinite(th.tau)


def test_pot_fallback_when_q_too_small():
    rng = np.random.default_rng(5)
    scores = rng.normal(size=200)
    # q*n/N_u ≥ 1（q=0.05, n=200, N_u≈10）→ 无法外推，应退化
    th = POTThreshold.fit(scores, q=0.05, min_exceedances=10)
    assert th.fallback is True


def test_gpd_quantile_monotonic_in_ratio():
    # ratio = q·n/N_u 越小，外推出的阈值越高；ratio→1 时阈值回落到 u
    values = [gpd_quantile(2.0, 0.2, 1.0, r) for r in (0.01, 0.1, 0.5, 1.0)]
    assert values[0] > values[1] > values[2] > values[3]
    assert values[0] > 2.0 and values[-1] == 2.0


def test_rolling_threshold_no_lookahead():
    rng = np.random.default_rng(6)
    scores = rng.normal(size=400)
    scores[200:] += 3.0                  # 分布漂移
    base = POTThreshold.fit(scores[:200], q=1e-3, min_exceedances=20)
    thresholds, meta = rolling_threshold(
        scores, base, block_size=100, init_quantile=0.95, q=1e-3, min_exceedances=20
    )
    assert thresholds.size == scores.size
    assert np.isfinite(thresholds).all()
    # 漂移后阈值应上升（用上一块正常分数拟合，不含未来）
    assert thresholds[200:].mean() > thresholds[:100].mean()
    assert isinstance(meta, list) and len(meta) >= 2


def test_threshold_shrinks_false_positives_on_clean_stream():
    rng = np.random.default_rng(7)
    clean = rng.normal(size=1500)
    th = POTThreshold.fit(clean, q=1e-3, min_exceedances=50)
    stats = mean_std(clean[clean > th.tau])
    assert stats["mean"] > th.tau


def test_drift_guard_clips_mismatched_threshold():
    from litead.config import LiteADConfig
    from litead.pipeline import apply_drift_guard

    cfg = LiteADConfig()
    test_scores = np.linspace(0.0, 10.0, 1000)
    th = POTThreshold.fit(np.linspace(0.0, 1.0, 500), q=1e-3, min_exceedances=50)
    # 手工制造“验证集 τ 远高于测试分数”的失配
    th.tau = 100.0
    adjusted = apply_drift_guard(th, test_scores, cfg, "demo")
    assert adjusted.tau < 100.0
    assert abs(adjusted.tau - np.quantile(test_scores, cfg.pot.guard_under_quantile)) < 1e-9
    assert "drift_guard" in adjusted.method

    # τ 在正常范围内时不应改动
    th.tau = float(np.quantile(test_scores, 0.95))
    same = apply_drift_guard(th, test_scores, cfg, "demo")
    assert same.tau == th.tau

    # 严重过报（τ 低于全部测试分数）应回退到 q0.85
    th.tau = -1.0
    severe = apply_drift_guard(th, test_scores, cfg, "demo")
    assert abs(severe.tau - np.quantile(test_scores, cfg.pot.guard_severe_quantile)) < 1e-9
