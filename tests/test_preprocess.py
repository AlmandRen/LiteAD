"""预处理模块单元测试：清洗、标准化与滑动窗口。"""

import numpy as np
import pytest

from litead.config import config_from_dict
from litead.data.preprocess import (
    Preprocessor,
    Standardizer,
    expand_scores,
    fill_short_gaps,
    select_valid_dims,
    window_count,
    window_ends,
)


def test_window_count_and_ends():
    assert window_count(100, 10, 1) == 91
    ends = window_ends(100, 10, 1)
    assert ends[0] == 9 and ends[-1] == 99 and ends.size == 91
    # 步长为 2 时窗口数为 ceil((n - W + 1)/stride)
    assert window_ends(100, 10, 2).size == 46


def test_fill_short_gaps_only_fills_short_runs():
    X = np.array([
        [1.0, np.nan],
        [np.nan, 2.0],
        [3.0, 3.0],
        [np.nan, np.nan],
        [np.nan, np.nan],
        [6.0, 6.0],
    ])
    out = fill_short_gaps(X, max_gap=2)
    # 第 0 列只有 1 个连续缺失 → 被填充
    assert np.isfinite(out[1, 0])
    # 第 1 列第 3-4 行是 2 个连续缺失，max_gap=2 时也应填充
    assert np.isfinite(out[3, 1]) and np.isfinite(out[4, 1])
    # 首行的 NaN 属于「前向填充无法覆盖」的边界情况，留给 fill_remaining
    assert np.isnan(out[0, 1])


def test_fill_short_gaps_leaves_long_gaps():
    X = np.full((6, 1), np.nan)
    X[0, 0] = 1.0
    X[5, 0] = 2.0
    out = fill_short_gaps(X, max_gap=1)
    assert np.isnan(out[3, 0])


def test_select_valid_dims_drops_high_missing_and_zero_variance():
    rng = np.random.default_rng(0)
    good = rng.normal(size=(100, 1))
    mostly_missing = rng.normal(size=(100, 1))
    mostly_missing[:30] = np.nan              # 30% 缺失 > 10%
    constant = np.ones((100, 1))              # 方差为零
    X = np.hstack([good, mostly_missing, constant])
    kept = select_valid_dims(X, max_missing_ratio=0.1)
    assert kept.tolist() == [0]


def test_standardizer_fit_only_on_train():
    train = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    std = Standardizer.fit(train)
    out = std.transform(train)
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(out.std(axis=0), 1.0, atol=1e-6)
    # 逆变换可还原
    assert np.allclose(std.inverse_transform(out), train, atol=1e-9)


def test_preprocessor_fit_transform_consistency():
    cfg = config_from_dict({"data": {"window": 10, "log1p": False}})
    rng = np.random.default_rng(1)
    train = rng.normal(size=(200, 3))
    test = rng.normal(size=(100, 3)) * 2 + 5
    pre = Preprocessor.from_config(cfg).fit(train)
    train_n = pre.transform(train)
    test_n = pre.transform(test)

    # 标准化参数来自训练集：训练集均值≈0，测试集均值不必为 0
    assert np.allclose(train_n.mean(axis=0), 0.0, atol=1e-8)
    assert not np.allclose(test_n.mean(axis=0), 0.0, atol=1e-3)
    # 参数可序列化并复现
    clone = Preprocessor.from_dict(pre.to_dict())
    assert np.allclose(clone.transform(test), test_n)


def test_expand_scores_aligns_window_end():
    scores = np.array([0.1, 0.2, 0.3])
    ends = np.array([2, 3, 4])
    out = expand_scores(scores, ends, length=5)
    assert out.size == 5
    assert np.allclose(out[[2, 3, 4]], scores)
    # 头部用首个有效值回填，不留 NaN
    assert np.isfinite(out).all()


def test_expand_scores_stride_gap_forward_fill():
    out = expand_scores(np.array([1.0, 2.0]), np.array([2, 5]), length=6)
    assert np.allclose(out, [1.0, 1.0, 1.0, 1.0, 1.0, 2.0])


def test_preprocessor_rejects_constant_dims():
    cfg = config_from_dict({"data": {"window": 8, "log1p": False}})
    X = np.hstack([np.random.default_rng(2).normal(size=(120, 1)), np.zeros((120, 1))])
    pre = Preprocessor.from_config(cfg).fit(X)
    assert pre.kept_dims.tolist() == [0]
    assert pre.transform(X).shape == (120, 1)
