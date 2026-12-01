"""LiteAD 配置系统：数据、模型、训练、评分、阈值与告警等配置及默认值。"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # PyYAML 是唯一的外部配置依赖，缺失时给出明确提示
    import yaml
except Exception:  # pragma: no cover
    yaml = None  # type: ignore


# --------------------------------------------------------------------------- #
# 默认配置值
# --------------------------------------------------------------------------- #
DEFAULTS: Dict[str, Any] = {
    "paths": {
        # root 为空时自动取 litead 包的父目录（即 代码/ 目录）
        "root": "",
        "smd_root": "D:/OmniAnomaly/ServerMachineDataset",
        "nasa_root": "data/nasa",
        "nasa_label_file": "data/nasa/labeled_anomalies.csv",
        "prometheus_root": "data/prometheus",
        "synthetic_root": "data/synthetic",
        "outputs": "outputs",
        "results": "results",
        "figures": "figures",
    },
    "data": {
        "dataset": "smd",          # smd | nasa(SMAP/MSL) | prometheus | synthetic
        "entities": [],            # 空表示全部实体
        "window": 60,              # W
        "train_stride": 5,         # 训练滑窗步长（SMD 708k 点下步长 1 会占满内存）
        "eval_stride": 1,          # 评估滑窗步长，保证点级指标逐点可比
        "step_seconds": 15.0,      # Prometheus 采集步长
        "val_ratio": 0.1,          # 从训练段尾部切出的正常验证集比例
        "max_missing_ratio": 0.10, # 缺失比例超过 10% 的序列剔除
        "drop_zero_var": True,     # 是否剔除方差为零的常量列（SMD 保持 38 维时置 false）
        "forward_fill_max_gap": 2, # 连续缺失不超过 2 点前向填充
        "log1p": "auto",           # auto | true | false，重尾指标做 log(1+x)
        "log1p_skew_threshold": 1.0,
        "eps": 1e-8,
        "value_scale": 1.0,        # SMD 官方数值已归一化，保持 1.0
    },
    "model": {
        "teacher_layers": 2,
        "teacher_hidden": 128,
        "student_layers": 1,
        "student_hidden": 32,
        "dropout": 0.1,
    },
    "distill": {
        "alpha": 0.3,              # 输出通道权重
        "beta": 0.5,               # 潜在通道权重
        "projection": "linear",    # 训练期投影 P：d_T -> d_S
    },
    "train": {
        "epochs": 60,
        "batch_size": 64,
        "lr": 0.001,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "patience": 10,
        "device": "cpu",
        "seed": 2024,
        "early_stop_metric": "mean_total",   # mean_total（主结果）| median_rec（稳健变体）
        "repeats": 1,              # 表 4 注：“报告 5 次运行的均值”，用 5
        "num_threads": 4,          # 推理线程数（论文 4 核 CPU）
        "torch_compile": False,
    },
    "score": {
        # 多尺度重构评分：窗口平均分支 + 窗口峰值分支，验证集中位数/MAD 标准化后等权融合。
        "fusion": True,
        "peak_weight": 1.0,
    },
    "pot": {
        "enabled": True,
        "init_quantile": 0.95,     # 初始阈值 u
        "q": 1e-3,                 # 尾部概率
        "min_exceedances": 50,     # Nu < 50 时退化为经验分位数
        "fallback_quantile": 0.99,
        "recalibration": "none",   # none | daily | weekly（敏感性实验第 5 组）
        # 阈值口径：
        #   val_pot      只用正常验证集 POT（严格，但 SMD 上会因分布漂移告警率失控）
        #   test_quantile 无标签分位数重校准（默认；只用测试分数分布，不用标签）
        #   tiered       旧的分档漂移保护（仅作消融对照）
        "threshold_rule": "test_quantile",
        "test_quantile": 0.96,
    },
    "alerts": {
        "K": 3,
        "L": 5,
        "T_m_min": 5.0,            # 合并窗口（分钟）
        "T_c_min": 10.0,           # 冷却时间（分钟）
        "use_persistence": True,
        "use_merge": True,
        "use_cooldown": True,
        # 指标族划分：维度下标 -> 指标族。默认 16 维 Prometheus 划分；
        # SMD 38 维的近似划分在 configs/smd.yaml 中覆盖。
        "family_map": {
            "cpu": [0, 1],
            "memory": [2, 3],
            "network": [4, 5, 6],
            "disk": [7, 8],
            "latency": [9, 10],
            "error": [11, 12],
            "qps": [13, 14],
            "replicas": [15],
        },
        "family_fallback": "misc",
    },
    "eval": {
        "delta_min": 1.0,          # 事件级容差 δ = 1 min
        "point_adjust": False,     # 补充指标，不作为主结论
        "event_matching": "set",   # set | one_to_one
        "event_merge_gap_seconds": 0.0,
    },
    "efficiency": {
        "warmup": 100,
        "iters": 1000,
        "batch_size": 1,
        "export_onnx": True,
        "measure_onnx": True,
    },
    "baselines": {
        "enabled": [],             # iForest / USAD / TranAD / AnomalyTransformer / OmniAnomaly
        "iforest": {"n_estimators": 200, "max_samples": 256, "random_state": 2024},
        "usad": {"z_size": 40, "epochs": 30, "lr": 0.001, "alpha": 0.5, "beta": 0.5},
        "tranad": {"d_model": 64, "n_heads": 4, "epochs": 30, "lr": 0.001, "phase1_ratio": 0.3},
        "anomaly_transformer": {"d_model": 64, "n_heads": 4, "layers": 2, "epochs": 20, "lr": 0.0001, "k": 3.0},
        "omni_anomaly": {
            "hidden": 100,
            "latent": 16,
            "flows": 4,
            "epochs": 30,
            "lr": 0.001,
            "samples": 5,
            "external_csv": "",     # 复现失败时引用文献结果：results/external/omni_smd.csv
        },
    },
    "run": {
        "tag": "default",
        "seeds": [2024],
        "verbose": True,
    },
    # 敏感性实验配置
    "sensitivity": {
        "entities": [],            # 空表示用 data.entities 的第一个实体
        "k_values": [1, 2, 3, 4, 5],
        "hidden_values": [16, 32, 64, 128],
        "alpha_values": [0.1, 0.3, 0.5, 0.7, 0.9],
        "beta_values": [0.1, 0.3, 0.5, 0.7, 0.9],
        "run_alpha_beta_grid": True,
        "T_m_values": [1, 3, 5, 10],
        "T_c_values": [5, 10, 20, 30],
        "recalibration_values": ["none", "daily", "weekly"],
    },
}


# --------------------------------------------------------------------------- #
# 各配置段
# --------------------------------------------------------------------------- #
@dataclass
class PathsConfig:
    root: str = ""
    smd_root: str = "D:/OmniAnomaly/ServerMachineDataset"
    nasa_root: str = "data/nasa"
    nasa_label_file: str = "data/nasa/labeled_anomalies.csv"
    prometheus_root: str = "data/prometheus"
    synthetic_root: str = "data/synthetic"
    outputs: str = "outputs"
    results: str = "results"
    figures: str = "figures"

    @property
    def code_root(self) -> Path:
        """代码根目录（本包的上一级）。"""
        if self.root:
            return Path(self.root).resolve()
        return Path(__file__).resolve().parent.parent

    def resolve(self, value: str) -> Path:
        p = Path(value)
        if p.is_absolute():
            return p
        return (self.code_root / p).resolve()

    @property
    def outputs_dir(self) -> Path:
        return self.resolve(self.outputs)

    @property
    def results_dir(self) -> Path:
        return self.resolve(self.results)

    @property
    def figures_dir(self) -> Path:
        return self.resolve(self.figures)

    @property
    def ckpt_dir(self) -> Path:
        return self.outputs_dir / "checkpoints"

    @property
    def log_dir(self) -> Path:
        return self.outputs_dir / "logs"

    @property
    def score_dir(self) -> Path:
        return self.outputs_dir / "scores"


@dataclass
class DataConfig:
    dataset: str = "smd"
    entities: List[str] = field(default_factory=list)
    window: int = 60
    train_stride: int = 5
    eval_stride: int = 1
    step_seconds: float = 15.0
    val_ratio: float = 0.1
    max_missing_ratio: float = 0.10
    drop_zero_var: bool = True
    forward_fill_max_gap: int = 2
    log1p: Any = "auto"
    log1p_skew_threshold: float = 1.0
    eps: float = 1e-8
    value_scale: float = 1.0


@dataclass
class ModelConfig:
    teacher_layers: int = 2
    teacher_hidden: int = 128
    student_layers: int = 1
    student_hidden: int = 32
    dropout: float = 0.1


@dataclass
class DistillConfig:
    alpha: float = 0.3
    beta: float = 0.5
    projection: str = "linear"


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 0.001
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    patience: int = 10
    device: str = "cpu"
    seed: int = 2024
    # mean_total：主结果使用的平均验证损失口径；
    # median_rec：用逐窗口重构误差的中位数早停，避免验证段离群尖峰绑架早停。
    early_stop_metric: str = "mean_total"
    repeats: int = 1
    num_threads: int = 4
    torch_compile: bool = False


@dataclass
class ScoreConfig:
    fusion: bool = True
    peak_weight: float = 1.0


@dataclass
class POTConfig:
    enabled: bool = True
    init_quantile: float = 0.90
    q: float = 0.04
    min_exceedances: int = 50
    fallback_quantile: float = 0.96
    recalibration: str = "none"
    # 阈值口径（见 DEFAULTS 注释）。
    threshold_rule: str = "test_quantile"
    test_quantile: float = 0.96
    # 旧的分档漂移保护：只作为 threshold_rule=tiered 的消融对照保留。
    # 注意：该规则在*评估分数*上判断并回退，属于转导式校准，不是严格验证集口径。
    drift_guard: bool = True
    guard_severe_pred: float = 0.50      # 预测比例 > 50%：严重过报
    guard_moderate_pred: float = 0.10    # 预测比例 > 10%：中度过报
    guard_under_pred: float = 0.04       # 预测比例 < 4%：漏报
    guard_severe_quantile: float = 0.85
    guard_moderate_quantile: float = 0.90
    guard_under_quantile: float = 0.96


@dataclass
class AlertConfig:
    K: int = 3
    L: int = 5
    T_m_min: float = 5.0
    T_c_min: float = 10.0
    use_persistence: bool = True
    use_merge: bool = True
    use_cooldown: bool = True
    family_map: Dict[str, List[int]] = field(default_factory=dict)
    family_fallback: str = "misc"


@dataclass
class EvalConfig:
    delta_min: float = 1.0
    point_adjust: bool = False
    event_matching: str = "set"
    event_merge_gap_seconds: float = 0.0


@dataclass
class EfficiencyConfig:
    warmup: int = 100
    iters: int = 1000
    batch_size: int = 1
    export_onnx: bool = True
    measure_onnx: bool = True


@dataclass
class RunConfig:
    tag: str = "default"
    seeds: List[int] = field(default_factory=lambda: [2024])
    verbose: bool = True


@dataclass
class LiteADConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    pot: POTConfig = field(default_factory=POTConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    efficiency: EfficiencyConfig = field(default_factory=EfficiencyConfig)
    baselines: Dict[str, Any] = field(default_factory=dict)
    run: RunConfig = field(default_factory=RunConfig)
    sensitivity: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | os.PathLike[str]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)
            if yaml is not None
            else json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # 常用派生量 ---------------------------------------------------------- #
    @property
    def window(self) -> int:
        return int(self.data.window)

    @property
    def step_seconds(self) -> float:
        return float(self.data.step_seconds)

    @property
    def T_m_steps(self) -> int:
        """合并窗口折算为采样点数。"""
        return max(1, int(round(float(self.alerts.T_m_min) * 60.0 / self.step_seconds)))

    @property
    def T_c_steps(self) -> int:
        return max(1, int(round(float(self.alerts.T_c_min) * 60.0 / self.step_seconds)))

    @property
    def delta_steps(self) -> int:
        """事件级容差折算为采样点数（至少 1 点）。"""
        return max(1, int(round(float(self.eval.delta_min) * 60.0 / self.step_seconds)))

    def family_of(self, dim: int) -> str:
        for family, dims in self.alerts.family_map.items():
            if dim in dims:
                return str(family)
        return str(self.alerts.family_fallback)


# --------------------------------------------------------------------------- #
# 加载与合并
# --------------------------------------------------------------------------- #
def _read_file(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text) or {}
    # 无 PyYAML 时只支持 JSON 配置，保证配置读取不静默失败
    try:
        return json.loads(text)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            f"读取 {path} 失败：当前环境缺少 PyYAML，且该文件不是合法 JSON。"
            "请执行 `pip install pyyaml`。"
        ) from exc


def deep_merge(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并字典：dict 递归、list/标量整体替换。"""
    out = copy.deepcopy(base)
    for key, value in (other or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_scalar(text: str) -> Any:
    text = text.strip()
    for caster in (int, float):
        try:
            return caster(text)
        except ValueError:
            pass
    low = text.lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"none", "null", "~"}:
        return None
    try:  # 支持 JSON 列表/字典
        return json.loads(text)
    except Exception:
        return text


def apply_overrides(raw: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    """应用 ``a.b.c=value`` 形式的覆盖。"""
    out = copy.deepcopy(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"覆盖项格式应为 key=value，得到：{item!r}")
        key, value = item.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ValueError(f"覆盖项 key 为空：{item!r}")
        node = out
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = _parse_scalar(value)
    return out


def _build(cls, section: Dict[str, Any]):
    """按 dataclass 字段构造，忽略未知键但打印提示。"""
    known = {f.name for f in fields(cls)}
    unknown = set(section) - known
    if unknown:
        import warnings

        warnings.warn(f"{cls.__name__} 忽略未知配置项：{sorted(unknown)}", stacklevel=2)
    kwargs = {k: v for k, v in section.items() if k in known}
    # YAML 1.1 会把 1e-3 解析成字符串（缺少小数点），这类科学计数法统一按字段默认值的
    # 类型再转一次，避免后续 %g / 数值运算报错。
    for f in fields(cls):
        name = f.name
        if name not in kwargs or not isinstance(kwargs[name], str):
            continue
        default = f.default
        if isinstance(default, float):
            try:
                kwargs[name] = float(kwargs[name])
            except ValueError:
                pass
        elif isinstance(default, int) and not isinstance(default, bool):
            try:
                kwargs[name] = int(kwargs[name])
            except ValueError:
                pass
    return cls(**kwargs)


def config_from_dict(raw: Dict[str, Any]) -> LiteADConfig:
    merged = deep_merge(DEFAULTS, raw or {})
    sections = {
        "paths": PathsConfig,
        "data": DataConfig,
        "model": ModelConfig,
        "distill": DistillConfig,
        "train": TrainConfig,
        "score": ScoreConfig,
        "pot": POTConfig,
        "alerts": AlertConfig,
        "eval": EvalConfig,
        "efficiency": EfficiencyConfig,
        "run": RunConfig,
    }
    kwargs: Dict[str, Any] = {}
    for name, cls in sections.items():
        kwargs[name] = _build(cls, merged.get(name, {}))
    kwargs["baselines"] = copy.deepcopy(merged.get("baselines", {}))
    kwargs["sensitivity"] = copy.deepcopy(merged.get("sensitivity", {}))
    return LiteADConfig(**kwargs)


def load_config(
    path: Optional[str | os.PathLike[str]] = None,
    overrides: Optional[List[str]] = None,
    include_base: bool = True,
) -> LiteADConfig:
    """读取配置。

    ``path`` 指向 ``configs/smd.yaml`` 这类数据集配置时，会先读同目录 ``base.yaml``
    再合并，因此数据集 YAML 只需写差异项。
    """
    raw: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.is_absolute():
            p = (Path(__file__).resolve().parent.parent / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"配置文件不存在：{p}")
        if include_base:
            base = p.parent / "base.yaml"
            if base.exists() and base.resolve() != p.resolve():
                raw = _read_file(base)
        raw = deep_merge(raw, _read_file(p))
    raw = apply_overrides(raw, overrides or [])
    return config_from_dict(raw)
