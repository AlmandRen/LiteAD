"""模型与蒸馏单元测试：参数量/MACs 与双通道损失。"""

import numpy as np
import pytest

from litead.config import config_from_dict, load_config
from litead.models.distill import (
    MODE_DUAL,
    MODE_LAT,
    MODE_NODISTILL,
    MODE_OUT,
    MODE_TEACHER,
    mode_weights,
    requires_teacher,
)
from litead.models.lstm_ae import (
    TORCH_AVAILABLE,
    build_student,
    build_teacher,
    count_parameters_theory,
    estimate_macs,
    model_size_mb,
)


def test_table1_parameter_counts():
    """表 1 复现值按 16 维 Prometheus 口径：教师 471,056；学生 15,120。

    SMD 为 38 维，参数量随输入维线性增加（教师 485,158 / 学生 18,662），
    论文表 1 报的是 16 维口径，实验代码会按实际维度打印，二者不矛盾。
    """
    assert count_parameters_theory(16, 128, 2) == 471_056
    assert count_parameters_theory(16, 32, 1) == 15_120
    assert count_parameters_theory(38, 128, 2) == 485_158
    assert count_parameters_theory(38, 32, 1) == 18_662


def test_table1_macs_and_size():
    teacher_macs = estimate_macs(16, 128, 2, 60)
    student_macs = estimate_macs(16, 32, 1, 60)
    assert teacher_macs / 1e6 == pytest.approx(28.14, abs=0.01)
    assert student_macs / 1e6 == pytest.approx(0.89, abs=0.01)
    assert model_size_mb(471_056) == pytest.approx(1.80, abs=0.01)
    assert model_size_mb(15_120) == pytest.approx(0.058, abs=0.001)
    # 压缩比符合理论估算
    assert 471_056 / 15_120 == pytest.approx(31.15, abs=0.01)
    assert teacher_macs / student_macs == pytest.approx(31.59, abs=0.05)


def test_mode_weights_and_teacher_dependency():
    assert mode_weights(MODE_NODISTILL, 0.3, 0.5) == (0.0, 0.0)
    assert mode_weights(MODE_OUT, 0.3, 0.5) == (0.3, 0.0)
    assert mode_weights(MODE_LAT, 0.3, 0.5) == (0.0, 0.5)
    assert mode_weights(MODE_DUAL, 0.3, 0.5) == (0.3, 0.5)
    assert requires_teacher(MODE_DUAL) and not requires_teacher(MODE_NODISTILL)
    assert requires_teacher(MODE_TEACHER) is False


# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not TORCH_AVAILABLE, reason="未安装 torch，跳过模型前向测试")
def test_lstmae_forward_and_latent_shapes():
    import torch

    cfg = config_from_dict({})
    teacher = build_teacher(cfg, 38)
    student = build_student(cfg, 38)
    x = torch.randn(8, 60, 38)

    recon = teacher(x)
    assert tuple(recon.shape) == (8, 60, 38)

    out = teacher.forward_full(x)
    assert tuple(out["recon"].shape) == (8, 60, 38)
    assert tuple(out["latent"].shape) == (8, 128)

    s_out = student.forward_full(x)
    assert tuple(s_out["latent"].shape) == (8, 32)

    # 输出与标准化空间同量纲，不应被 sigmoid 压缩到 (0,1)
    out_min = float(recon.detach().min())
    out_max = float(recon.detach().max())
    assert out_max > 1.0 or out_min < 0.0


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="未安装 torch")
def test_projection_shape_and_no_bias():
    cfg = config_from_dict({})
    from litead.models.distill import build_projection

    proj = build_projection(cfg)
    assert proj.in_features == 128 and proj.out_features == 32
    assert proj.bias is None


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="未安装 torch")
def test_actual_parameter_count_close_to_theory():
    from litead.models.lstm_ae import count_parameters_module

    cfg = config_from_dict({})
    # 每个 LSTM 门还各有一组 bias_hh，实参比理论公式多 4·h/layer
    teacher16 = build_teacher(cfg, 16)
    assert count_parameters_module(teacher16) == 473_104      # 16 维
    teacher38 = build_teacher(cfg, 38)
    assert count_parameters_module(teacher38) == 487_206      # SMD 38 维
    student16 = build_student(cfg, 16)
    assert count_parameters_module(student16) == 15_376       # 15,120 + 2 层 × 4·32


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="未安装 torch")
def test_omni_anomaly_score_is_nonnegative_and_aligned():
    """OmniAnomaly 打分必须是「越大越异常」的非负数，且长度与窗口末端一致。

    回归背景：早期版本用 -log p(x|z) 打分，sigma 塌缩后分数整体变成负数，
    POT 阈值被外推到 -0.77，几乎报不出事件（machine-1-1 事件级 F1 只有 0.028）。
    """
    from litead.baselines.omni_anomaly import OmniAnomalyDetector

    cfg = config_from_dict({
        "baselines": {"omni_anomaly": {"epochs": 1, "hidden": 8, "latent": 4, "flows": 2}},
        "train": {"batch_size": 8},
    })
    rng = np.random.default_rng(0)
    window = 10
    raw = rng.normal(size=(200, 5)).astype(np.float32)
    ends = np.arange(window, raw.shape[0])

    det = OmniAnomalyDetector(cfg, n_features=5, window=window)
    det.fit(raw, ends)
    scores = det.score(raw, ends)

    assert scores.shape == ends.shape
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()
