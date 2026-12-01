"""配置系统单元测试：默认值、深合并、点号覆盖与派生量。"""

from pathlib import Path

import pytest

from litead.config import config_from_dict, load_config

CODE_ROOT = Path(__file__).resolve().parent.parent


def test_defaults_match_paper():
    cfg = config_from_dict({})
    assert cfg.data.window == 60
    assert cfg.model.teacher_layers == 2 and cfg.model.teacher_hidden == 128
    assert cfg.model.student_layers == 1 and cfg.model.student_hidden == 32
    assert cfg.distill.alpha == 0.3 and cfg.distill.beta == 0.5
    assert cfg.pot.q == 1e-3 and cfg.pot.init_quantile == 0.95
    assert cfg.alerts.K == 3 and cfg.alerts.L == 5
    assert cfg.alerts.T_m_min == 5.0 and cfg.alerts.T_c_min == 10.0
    assert cfg.eval.delta_min == 1.0
    assert cfg.efficiency.warmup == 100 and cfg.efficiency.iters == 1000


def test_derived_steps():
    cfg = config_from_dict({"data": {"step_seconds": 60.0}})
    assert cfg.T_m_steps == 5
    assert cfg.T_c_steps == 10
    assert cfg.delta_steps == 1
    cfg15 = config_from_dict({"data": {"step_seconds": 15.0}})
    assert cfg15.T_m_steps == 20 and cfg15.T_c_steps == 40 and cfg15.delta_steps == 4


def test_override_and_sensitivity_section():
    cfg = load_config(CODE_ROOT / "configs" / "base.yaml",
                      ["train.epochs=2", "data.window=30", "sensitivity.run_alpha_beta_grid=false"])
    assert cfg.train.epochs == 2
    assert cfg.data.window == 30
    assert cfg.sensitivity["run_alpha_beta_grid"] is False
    assert "k_values" in cfg.sensitivity


def test_smd_config_step_and_family_map():
    cfg = load_config(CODE_ROOT / "configs" / "smd.yaml")
    assert cfg.data.dataset == "smd"
    assert cfg.data.step_seconds == 60.0
    assert cfg.T_m_steps == 5
    dims = [d for dims in cfg.alerts.family_map.values() for d in dims]
    assert len(set(dims)) == 38, "38 维必须被 family_map 完整划分且不重叠"
    assert cfg.family_of(0) == "cpu"
    assert cfg.family_of(37) == "misc"


def test_smd_stage3_configs_match_main_38d():
    """stage3 的消融/敏感性配置必须与主表一样保留 38 维和 38 维族表。"""
    for name in ("ablation.yaml", "sensitivity.yaml"):
        cfg = load_config(CODE_ROOT / "configs" / name)
        assert cfg.data.dataset == "smd"
        assert cfg.data.drop_zero_var is False, f"{name} 必须 drop_zero_var: false"
        dims = [d for dims in cfg.alerts.family_map.values() for d in dims]
        assert len(set(dims)) == 38, f"{name} 必须使用 38 维 family_map"


def test_family_of_fallback():
    cfg = config_from_dict({})
    assert cfg.family_of(15) == "replicas"
    assert cfg.family_of(99) == "misc"


def test_unknown_override_scalar_types():
    cfg = load_config(CODE_ROOT / "configs" / "base.yaml", ["pot.q=0.01", "eval.point_adjust=true"])
    assert cfg.pot.q == 0.01
    assert cfg.eval.point_adjust is True
