"""实验编排：单实体全流程、数据集聚合、消融、敏感性与案例导出。"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .alerts import AlertPipeline, StreamSpec
from .baselines import build_detector, display_name as baseline_display_name, external_results_if_any, selected_baselines
from .config import LiteADConfig
from .data import EntityData, Preprocessor, expand_scores, labels_to_events, load_entities, window_ends
from .detection.pot import POTThreshold, rolling_threshold
from .detection.score import ScoreFusion, score_stream
from .eval.alert_metrics import evaluate_alert_stages, evaluate_alerts
from .eval.detection_metrics import evaluate_detection, flags_to_events
from .eval.efficiency import (
    efficiency_report,
    measure_callable,
    rss_mb,
    single_core_capacity,
)
from .models.distill import (
    MODE_DUAL,
    MODE_LABELS,
    MODE_LAT,
    MODE_NODISTILL,
    MODE_OUT,
    MODE_TEACHER,
    STUDENT_MODES,
    build_projection,
    fit,
    mode_weights,
    requires_teacher,
)
from .models.lstm_ae import (
    build_student,
    build_teacher,
    count_parameters_module,
    count_parameters_theory,
    estimate_macs,
    export_onnx,
    load_checkpoint,
    model_size_mb,
    save_checkpoint,
    set_threads,
)
from .utils import (
    coerce_numeric,
    ensure_dir,
    get_logger,
    mean_std,
    read_csv,
    save_json,
    write_csv,
    write_csv_merged,
)


# --------------------------------------------------------------------------- #
# 结果表结构
# --------------------------------------------------------------------------- #
DETECTION_METRICS = (
    "point_precision", "point_recall", "point_f1", "point_f1_adjust",
    "event_precision", "event_recall", "event_f1",
    "auc_roc", "auc_pr", "pred_rate",
)

DETECTION_COLUMNS = (
    "dataset", "method", "entity", "seed", "n_points", "window",
    *DETECTION_METRICS,
    "tau", "tau_method", "tau_fallback", "params", "hidden", "layers",
)

EFFICIENCY_COLUMNS = (
    "dataset", "method", "entity", "seed", "params", "params_actual",
    "model_size_mb", "macs_per_window", "macs_per_window_m",
    "latency_p50_ms", "latency_p95_ms", "latency_mean_ms", "throughput_per_s",
    "onnx_latency_p50_ms", "onnx_latency_p95_ms", "onnxruntime_version",
    "memory_mb", "threads", "device", "torch", "platform",
)

ALERT_COLUMNS = (
    "dataset", "method", "stage", "entity", "seed", "raw_points", "confirmed_points",
    "output_alerts", "AP", "AR", "CR", "FARR", "MTTD_s", "daily_alarms",
    "FP_raw", "FP_post", "gt_events", "gt_covered", "tau",
)

ABLATION_COLUMNS = (
    "dataset", "variant", "entity", "seed", "event_f1", "point_f1",
    "params", "AP", "CR", "output_alerts", "raw_points", "event_precision", "event_recall",
)

SENSITIVITY_COLUMNS = (
    "dataset", "group", "param", "value", "entity", "seed",
    "event_f1", "point_f1", "point_f1_adjust",
    "event_precision", "event_recall",
    "auc_roc", "auc_pr", "AP", "AR", "CR", "MTTD_s", "params", "tau",
)


# --------------------------------------------------------------------------- #
# 数据Bundle
# --------------------------------------------------------------------------- #
@dataclass
class Bundle:
    """一个实体的全部预处理结果。"""

    entity: str
    svc: str
    inst: str
    dataset: str
    pre: Preprocessor
    train_raw: np.ndarray
    val_raw: Optional[np.ndarray]
    test_raw: np.ndarray
    test_label: np.ndarray
    ends_train: np.ndarray
    ends_val: Optional[np.ndarray]
    ends_test: np.ndarray
    timestamps_test: np.ndarray
    interpretation: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        return int(self.train_raw.shape[1])

    @property
    def window(self) -> int:
        return int(self.pre.window)

    @property
    def region_start(self) -> int:
        return int(self.ends_test[0]) if self.ends_test.size else 0

    def summary(self) -> Dict[str, Any]:
        return {
            "entity": self.entity,
            "dataset": self.dataset,
            "n_features": self.n_features,
            "kept_dims": int(self.pre.kept_dims.size),
            "log1p_dims": len(self.pre.log1p_dims),
            "train_points": int(self.train_raw.shape[0]),
            "val_points": int(self.val_raw.shape[0]) if self.val_raw is not None else 0,
            "test_points": int(self.test_raw.shape[0]),
            "train_windows": int(self.ends_train.size),
            "val_windows": int(self.ends_val.size) if self.ends_val is not None else 0,
            "test_windows": int(self.ends_test.size),
            "anomaly_ratio": float(self.test_label.mean()) if self.test_label.size else 0.0,
        }


def build_bundle(cfg: LiteADConfig, data: EntityData, logger: Optional[Any] = None) -> Bundle:
    """预处理一个实体：只在训练段拟合标准化参数，验证/测试复用。"""
    window = int(cfg.data.window)
    pre = Preprocessor.from_config(cfg)
    pre.fit(data.train)

    train_raw = pre.transform(data.train)
    test_raw = pre.transform(data.test)

    val_raw = None
    val_source = "given"
    if data.val is not None and len(data.val) >= window:
        val_raw = pre.transform(data.val)
    else:
        # 没有独立验证段时，从训练段尾部切 10%（仅在训练段内部切，不碰测试集）
        n_val = max(window, int(round(train_raw.shape[0] * float(cfg.data.val_ratio))))
        n_val = min(n_val, train_raw.shape[0] // 5)
        if train_raw.shape[0] - n_val > window:
            val_raw = train_raw[-n_val:]
            train_raw = train_raw[:-n_val]
            val_source = "carved_from_train"

    ends_train = window_ends(train_raw.shape[0], window, int(cfg.data.train_stride))
    ends_val = window_ends(val_raw.shape[0], window, 1) if val_raw is not None else None
    ends_test = window_ends(test_raw.shape[0], window, int(cfg.data.eval_stride))

    if ends_test.size == 0:
        raise ValueError(f"{data.name}: 测试序列长度 {test_raw.shape[0]} 小于窗口 {window}")

    timestamps_test = (
        np.asarray(data.timestamps_test, dtype=float)
        if data.timestamps_test is not None
        else np.arange(test_raw.shape[0], dtype=float) * float(cfg.data.step_seconds)
    )

    bundle = Bundle(
        entity=data.name,
        svc=data.svc,
        inst=data.inst,
        dataset=data.dataset,
        pre=pre,
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        test_label=data.test_label,
        ends_train=ends_train,
        ends_val=ends_val,
        ends_test=ends_test,
        timestamps_test=timestamps_test,
        interpretation=list(data.interpretation),
        meta={**data.meta, "val_source": val_source},
    )
    if logger:
        logger.info("[预处理] %s", json.dumps(bundle.summary(), ensure_ascii=False))
    return bundle


# --------------------------------------------------------------------------- #
# 模型训练
# --------------------------------------------------------------------------- #
@dataclass
class TrainedModel:
    mode: str
    model: Any
    hidden: int
    layers: int
    history: Dict[str, Any] = field(default_factory=dict)
    ckpt: Optional[str] = None

    @property
    def display(self) -> str:
        return MODE_LABELS.get(self.mode, self.mode)

    @property
    def params_theory(self) -> int:
        return count_parameters_theory(int(self.model.n_features), self.hidden, self.layers)

    @property
    def params_actual(self) -> int:
        return count_parameters_module(self.model)


def train_variants(
    cfg: LiteADConfig,
    bundle: Bundle,
    modes: Sequence[str],
    logger: Optional[Any] = None,
    save_dir: Optional[Path] = None,
) -> Dict[str, TrainedModel]:
    """训练教师与若干学生变体，教师只训练一次并复用。"""
    logger = logger or get_logger("litead.pipeline")
    window = bundle.window
    trained: Dict[str, TrainedModel] = {}
    need_teacher_model = any(m in modes for m in (MODE_TEACHER,)) or any(
        requires_teacher(m) for m in modes
    )

    teacher_model = None
    teacher_proj = None
    if need_teacher_model:
        teacher_model = build_teacher(cfg, bundle.n_features)
        teacher_model, _, hist = fit(
            teacher_model, bundle.train_raw, bundle.ends_train, cfg,
            mode=MODE_TEACHER, raw_val=bundle.val_raw, ends_val=bundle.ends_val, logger=logger,
        )
        trained[MODE_TEACHER] = TrainedModel(
            mode=MODE_TEACHER, model=teacher_model,
            hidden=int(cfg.model.teacher_hidden), layers=int(cfg.model.teacher_layers),
            history=hist.to_dict(),
        )
        if save_dir is not None:
            ckpt = save_checkpoint(save_dir / f"{bundle.entity}_teacher.pt", teacher_model, bundle.summary())
            trained[MODE_TEACHER].ckpt = str(ckpt)

    student_modes = [m for m in modes if m in STUDENT_MODES]
    for mode in student_modes:
        student = build_student(cfg, bundle.n_features)
        projection = build_projection(cfg) if requires_teacher(mode) else None
        student, projection, hist = fit(
            student, bundle.train_raw, bundle.ends_train, cfg,
            mode=mode, raw_val=bundle.val_raw, ends_val=bundle.ends_val,
            teacher=teacher_model if requires_teacher(mode) else None,
            projection=projection, logger=logger,
        )
        trained[mode] = TrainedModel(
            mode=mode, model=student,
            hidden=int(cfg.model.student_hidden), layers=int(cfg.model.student_layers),
            history=hist.to_dict(),
            ckpt=str(save_dir / f"{bundle.entity}_{mode}.pt") if save_dir else None,
        )
        if save_dir is not None:
            save_checkpoint(
                save_dir / f"{bundle.entity}_{mode}.pt", student,
                {**bundle.summary(), "mode": mode, "alpha": cfg.distill.alpha, "beta": cfg.distill.beta},
            )

    if window <= 0:  # 理论上不会触发，防止静默错误
        raise ValueError("window 必须为正")
    return trained


# --------------------------------------------------------------------------- #
# 打分与阈值
# --------------------------------------------------------------------------- #
def calibrate_threshold(
    cfg: LiteADConfig,
    model: Any,
    bundle: Bundle,
    batch_size: int = 256,
    logger: Optional[Any] = None,
) -> Tuple[POTThreshold, Dict[str, Any]]:
    """在正常验证集上拟合 POT 阈值（绝不使用测试标签）。"""
    if bundle.val_raw is None or bundle.ends_val is None or bundle.ends_val.size == 0:
        raise ValueError(f"{bundle.entity}: 缺少正常验证集，无法校准阈值")
    pack = score_stream(
        model, bundle.val_raw, bundle.ends_val, bundle.window,
        batch_size=batch_size, device=str(cfg.train.device), collect_dims=False,
    )
    fusion = None
    val_scores = np.asarray(pack["scores"], dtype=float)
    if bool(getattr(cfg.score, "fusion", True)):
        fusion = ScoreFusion.fit(
            pack["scores"], pack["scores_peak"],
            peak_weight=float(getattr(cfg.score, "peak_weight", 1.0)),
        )
        val_scores = fusion.transform(pack["scores"], pack["scores_peak"])
    threshold = POTThreshold.fit(
        val_scores,
        init_quantile=cfg.pot.init_quantile,
        q=cfg.pot.q,
        min_exceedances=cfg.pot.min_exceedances,
        fallback_quantile=cfg.pot.fallback_quantile,
    )
    if logger:
        logger.info(
            "[阈值] %s | τ=%.4f (u=%.4f, ξ=%.4f, N_u=%d, n=%d, %s)%s",
            bundle.entity, threshold.tau, threshold.u, threshold.xi, threshold.nu,
            threshold.n, threshold.method, f" | {threshold.note}" if threshold.note else "",
        )
        if fusion is not None:
            logger.info(
                "[评分融合] %s | win(m=%.4g,s=%.4g) + %.2f×peak(m=%.4g,s=%.4g)",
                bundle.entity, fusion.win_median, fusion.win_scale,
                fusion.peak_weight, fusion.peak_median, fusion.peak_scale,
            )
    return threshold, {"val_scores": val_scores, "fusion": fusion}


def score_entity(
    cfg: LiteADConfig,
    model: Any,
    bundle: Bundle,
    fusion: Optional[ScoreFusion] = None,
    batch_size: int = 256,
) -> Dict[str, np.ndarray]:
    """测试段逐窗口打分（含逐维度残差，供同源合并判定）。

    ``fusion`` 来自 :func:`calibrate_threshold`，参数只用正常验证集拟合；
    传入时把窗口平均与窗口峰值两分支融合为最终分数。
    """
    pack = score_stream(
        model, bundle.test_raw, bundle.ends_test, bundle.window,
        batch_size=batch_size, device=str(cfg.train.device), collect_dims=True,
    )
    if fusion is not None:
        pack["scores_win"] = np.asarray(pack["scores"], dtype=float)
        pack["scores"] = fusion.transform(pack["scores"], pack["scores_peak"])
    return pack


def region_scores(bundle: Bundle, scores: np.ndarray) -> np.ndarray:
    """把窗口级分数展开为逐点分数，并裁到评估区间。

    阈值分位数、预测和指标必须在同一段逐点分数上计算，避免窗口级与逐点级
    分位数相差一个窗口长度。
    """
    full = expand_scores(
        np.asarray(scores, dtype=float), bundle.ends_test,
        int(bundle.test_raw.shape[0]),
    )
    return full[int(bundle.region_start):]


def build_stream(
    cfg: LiteADConfig,
    bundle: Bundle,
    scores_full: np.ndarray,
    dim_full: Optional[np.ndarray],
) -> Tuple[StreamSpec, int]:
    """把逐点评分裁剪到评估区间并封装为告警流。"""
    start = bundle.region_start
    region_ts = bundle.timestamps_test[start:]
    stream = StreamSpec(
        svc=bundle.svc,
        inst=bundle.inst,
        scores=scores_full[start:],
        timestamps=region_ts,
        dim_residual=dim_full[start:] if dim_full is not None else None,
        name=bundle.entity,
        step_seconds=float(cfg.data.step_seconds),
    )
    return stream, start


def evaluate_mode(
    cfg: LiteADConfig,
    bundle: Bundle,
    trained: TrainedModel,
    threshold: POTThreshold,
    scores_pack: Dict[str, np.ndarray],
    with_efficiency: bool = False,
    onnx_path: Optional[Path] = None,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """算一个方法的全部表格行（检测 / 告警 / 开销）。"""
    window = bundle.window
    n_test = int(bundle.test_raw.shape[0])
    scores_full = expand_scores(scores_pack["scores"], bundle.ends_test, n_test)
    # 逐维度残差：窗口分数按末端下标对齐，直接放置即可
    dim_full = None
    if scores_pack.get("dim_residual") is not None:
        dim_full = np.zeros((n_test, bundle.n_features), dtype=np.float32)
        dim_full[bundle.ends_test] = scores_pack["dim_residual"]

    start = bundle.region_start
    y = bundle.test_label[start:]
    s = scores_full[start:]
    pred = s > float(threshold.tau)

    merge_gap = int(round(float(cfg.eval.event_merge_gap_seconds) / float(cfg.data.step_seconds)))
    metrics = evaluate_detection(
        y_true=y,
        scores=s,
        pred_flags=pred,
        delta_steps=max(1, int(cfg.delta_steps)),
        event_matching=str(cfg.eval.event_matching),
        merge_gap_steps=merge_gap,
        point_adjust_f1=bool(cfg.eval.point_adjust),
    )

    detection_row: Dict[str, Any] = {
        "dataset": bundle.dataset,
        "method": trained.display,
        "entity": bundle.entity,
        "seed": int(cfg.train.seed),
        "n_points": int(y.size),
        "window": window,
        "tau": float(threshold.tau),
        "tau_method": threshold.method,
        "tau_fallback": bool(threshold.fallback),
        "params": int(trained.params_theory),
        "hidden": int(trained.hidden),
        "layers": int(trained.layers),
    }
    detection_row.update({k: float(metrics.get(k, float("nan"))) for k in DETECTION_METRICS})
    # 实际告警比例（评估区间内预测为异常的点占比），用于核对告警预算
    detection_row["pred_rate"] = float(np.mean(pred))

    # ---- 告警质量（逐级降噪，表 6）----
    stream, _ = build_stream(cfg, bundle, scores_full, dim_full)
    pipeline = AlertPipeline.from_config(cfg, dims=bundle.n_features)
    gt_events = flags_to_events(y, merge_gap_steps=merge_gap)
    stage_runs = {
        "仅POT阈值": pipeline.run(streams=[stream], tau=threshold.tau, use_persistence=False, use_merge=False, use_cooldown=False),
        "+K-of-L过滤": pipeline.run(streams=[stream], tau=threshold.tau, use_persistence=True, use_merge=False, use_cooldown=False),
        "+同源合并": pipeline.run(streams=[stream], tau=threshold.tau, use_persistence=True, use_merge=True, use_cooldown=False),
        "+冷却抑制（LiteAD）": pipeline.run(streams=[stream], tau=threshold.tau, use_persistence=True, use_merge=True, use_cooldown=True),
    }
    alert_rows = evaluate_alert_stages(
        stage_runs, gt_events, delta_steps=max(1, int(cfg.delta_steps)),
        step_seconds=float(cfg.data.step_seconds), n_points=int(y.size),
    )
    for row in alert_rows:
        row.update({
            "dataset": bundle.dataset,
            "method": trained.display,
            "entity": bundle.entity,
            "seed": int(cfg.train.seed),
        })

    result: Dict[str, Any] = {
        "detection": detection_row,
        "alerts": alert_rows,
        "stage_runs": stage_runs,
        "stream": stream,
        "gt_events": gt_events,
        "scores": {
            "scores_region": s,
            "dim_region": dim_full[start:] if dim_full is not None else None,
            "labels_region": y,
            "timestamps_region": stream.timestamps,
            "tau": float(threshold.tau),
        },
        "scores_full": scores_full,
        "dim_full": dim_full,
        "history": trained.history,
    }

    # ---- 部署开销（表 5）----
    if with_efficiency:
        base_mem = rss_mb()["peak_rss_mb"]
        row = efficiency_report(
            trained.model, bundle.n_features, window, method=trained.display,
            warmup=int(cfg.efficiency.warmup), iters=int(cfg.efficiency.iters),
            batch_size=int(cfg.efficiency.batch_size), num_threads=int(cfg.train.num_threads),
            device=str(cfg.train.device), onnx_path=str(onnx_path) if onnx_path else None,
            measure_onnx_flag=bool(cfg.efficiency.measure_onnx and onnx_path),
            hidden=trained.hidden, layers=trained.layers,
            memory_baseline_mb=base_mem if np.isfinite(base_mem) else None,
            sample_interval_seconds=float(cfg.data.step_seconds),
        )
        row.update({
            "dataset": bundle.dataset, "entity": bundle.entity, "seed": int(cfg.train.seed),
        })
        result["efficiency"] = row

    return result


# --------------------------------------------------------------------------- #
# 基线接入（表 4 / 表 5 / 表 6 的对比方法）
# --------------------------------------------------------------------------- #
@dataclass
class BaselineEntry:
    """把基线包装成 ``evaluate_mode`` 认识的结构（与 TrainedModel 同接口）。"""

    method: str
    model: Any
    params: int = 0
    history: Dict[str, Any] = field(default_factory=dict)
    hidden: int = 0
    layers: int = 0

    @property
    def display(self) -> str:
        return self.method

    @property
    def params_theory(self) -> int:
        return int(self.params)


def calibrate_baseline_threshold(
    cfg: LiteADConfig,
    bundle: Bundle,
    detector: Any,
    logger: Optional[Any] = None,
) -> POTThreshold:
    """基线阈值同样只在正常验证段拟合，保证与 LiteAD 同口径。"""
    if bundle.val_raw is None or bundle.ends_val is None or bundle.ends_val.size == 0:
        raise ValueError(f"{bundle.entity}: 缺少正常验证集，无法为基线校准阈值")
    val_scores = np.asarray(detector.score(bundle.val_raw, bundle.ends_val), dtype=float).reshape(-1)
    threshold = POTThreshold.fit(
        val_scores,
        init_quantile=cfg.pot.init_quantile,
        q=cfg.pot.q,
        min_exceedances=cfg.pot.min_exceedances,
        fallback_quantile=cfg.pot.fallback_quantile,
    )
    if logger:
        logger.info(
            "[阈值] %s | %s | τ=%.4f (u=%.4f, N_u=%d, n=%d, %s)%s",
            bundle.entity, detector.name, threshold.tau, threshold.u,
            threshold.nu, threshold.n, threshold.method,
            f" | {threshold.note}" if threshold.note else "",
        )
    return threshold, {"val_scores": val_scores}


def apply_drift_guard(
    threshold: POTThreshold,
    ref_scores: Sequence[float] | np.ndarray,
    cfg: LiteADConfig,
    entity: str,
    method: str = "",
    logger: Optional[Any] = None,
) -> POTThreshold:
    """旧的分档阈值保护（仅作消融对照，不建议作为主口径）。

    早期版本把它当作“POT + 漂移保护”，但在 SMD 上它有两个问题：

    1. 判断与回退都依赖 ``ref_scores`` 的分位数；若传入测试分数，就属于
       **转导式校准**（不使用标签，但阈值依赖测试分布），不能写成“只用验证集”；
    2. 分档边界（50%/10%/4%）是在 3 台预实验上确定的经验参数，28 台上
       平均效果不如固定的 q96 分位数（见 ``tools/eval_protocol.py``）。

    因此主口径改用 :func:`resolve_threshold` 的 ``test_quantile``，本函数只在
    ``pot.threshold_rule=tiered`` 时用于消融对照。传入的 ``ref_scores`` 就是
    要校准的那段无标签分数，测试标签仍不得参与。
    """
    if not cfg.pot.drift_guard:
        return threshold
    s = np.asarray(ref_scores, dtype=float).reshape(-1)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return threshold
    tau = float(threshold.tau)
    pred_rate = float(np.mean(s > tau))
    if pred_rate > float(cfg.pot.guard_severe_pred):
        fallback_q = float(cfg.pot.guard_severe_quantile)
        level = "严重过报"
    elif pred_rate > float(cfg.pot.guard_moderate_pred):
        fallback_q = float(cfg.pot.guard_moderate_quantile)
        level = "中度过报"
    elif pred_rate < float(cfg.pot.guard_under_pred):
        fallback_q = float(cfg.pot.guard_under_quantile)
        level = "漏报"
    else:
        return threshold
    fallback = float(np.quantile(s, fallback_q))
    reason = (
        f"{level}：原 τ={tau:.4g} 在验证分数上预测 {pred_rate:.1%} 的点为异常，"
        f"回退到 q{fallback_q:.2f}={fallback:.4g}"
    )
    adjusted = replace(
        threshold,
        tau=fallback,
        method=f"{threshold.method}+drift_guard",
        note=(threshold.note + "；" + reason) if threshold.note else reason,
        meta={**threshold.meta, "drift_guard": {
            "original_tau": tau, "original_pred_rate": pred_rate,
            "fallback": fallback, "fallback_quantile": fallback_q, "level": level,
        }},
    )
    if logger:
        logger.warning(
            "[阈值保护] %s%s | %s：原 τ=%.4g 在验证集上预测 %.1f%%，回退 τ=%.4g（q%.0f%%）",
            entity, f" | {method}" if method else "", level, tau,
            pred_rate * 100, fallback, fallback_q * 100,
        )
    return adjusted


def resolve_threshold(
    threshold: POTThreshold,
    ref_scores: Sequence[float] | np.ndarray,
    eval_scores: Sequence[float] | np.ndarray,
    cfg: LiteADConfig,
    entity: str,
    method: str = "",
    logger: Optional[Any] = None,
) -> POTThreshold:
    """按配置把验证集 POT 阈值解析为最终阈值。

    ``pot.threshold_rule`` 三种口径：

    * ``test_quantile``（默认）：τ = 评估分数 q96。只使用无标签分数，
      不使用测试标签；属于**转导式/离线无标签校准**，论文中必须如实说明
      “阈值依赖评估流的分数分布”，不能写成“仅用验证集”。
    * ``val_pot``：返回验证集 POT 原阈值。严格不使用任何测试分数，
      但在 SMD 的 train/test 分布漂移下告警率会失控（约 26%），仅作对照。
    * ``tiered``：旧的分档漂移保护，仅作消融。
    """
    rule = str(getattr(cfg.pot, "threshold_rule", "val_pot")).lower()
    s = np.asarray(eval_scores, dtype=float).reshape(-1)
    s = s[np.isfinite(s)]
    if rule in ("test_quantile", "quantile", "transductive_quantile"):
        if s.size == 0:
            return threshold
        q = float(getattr(cfg.pot, "test_quantile", 0.96))
        tau = float(np.quantile(s, q))
        adjusted = replace(
            threshold,
            tau=tau,
            method=f"test_quantile_q{q:g}",
            fallback=False,
            note=f"无标签分位数重校准：评估分数 q{q:g}（不使用测试标签）",
            meta={
                **threshold.meta,
                "rule": "test_quantile",
                "quantile": q,
                "n_eval": int(s.size),
                "eval_pred_rate": float(np.mean(s > tau)),
            },
        )
        if logger:
            logger.info(
                "[阈值] %s%s | 无标签分位数重校准 q%s → τ=%.4g（告警比例 %.2f%%）",
                entity, f" | {method}" if method else "", f"{q:g}",
                tau, 100.0 * float(np.mean(s > tau)),
            )
        return adjusted
    if rule == "tiered":
        return apply_drift_guard(threshold, s, cfg, entity, method, logger)
    # val_pot：保持验证集拟合值
    return threshold


def baseline_efficiency_row(
    cfg: LiteADConfig,
    bundle: Bundle,
    detector: Any,
    method: str,
) -> Dict[str, Any]:
    """表 5 的基线行：参数量/MACs 来自基线自报，延迟实测单窗口打分开销。"""
    comp = detector.complexity()
    params = int(comp.get("params", 0) or 0)
    macs = float(comp.get("macs_per_window", 0.0) or 0.0)
    row: Dict[str, Any] = {
        "dataset": bundle.dataset,
        "entity": bundle.entity,
        "method": method,
        "params": params,
        "params_actual": params,
        "model_size_mb": model_size_mb(params),
        "macs_per_window": macs,
        "macs_per_window_m": macs / 1e6,
    }
    sample = bundle.test_raw[: bundle.window]
    ends = np.asarray([bundle.window - 1], dtype=int)
    try:
        stats = measure_callable(
            lambda: detector.score(sample, ends, batch_size=1),
            warmup=int(cfg.efficiency.warmup),
            iters=int(cfg.efficiency.iters),
        )
        row.update(stats)
    except Exception as exc:  # 测量失败不影响主流程
        row.update({"latency_p50_ms": float("nan"), "latency_p95_ms": float("nan"), "error": str(exc)})
    row["memory_mb"] = rss_mb()["peak_rss_mb"]
    row["threads"] = int(cfg.train.num_threads)
    row["device"] = str(cfg.train.device)
    row["platform"] = f"{platform.system()}-{platform.machine()}"
    row["python"] = sys.version.split()[0]
    row["single_core_series"] = single_core_capacity(
        row.get("latency_p95_ms", float("nan")), sample_interval_seconds=float(cfg.data.step_seconds)
    )
    return row


def evaluate_baseline(
    cfg: LiteADConfig,
    bundle: Bundle,
    detector: Any,
    method: str,
    with_efficiency: bool = False,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """训练 → 阈值 → 测试打分 → 表 4/表 6 行，流程与 LiteAD 完全一致。"""
    detector.fit(
        bundle.train_raw, bundle.ends_train,
        raw_val=bundle.val_raw, ends_val=bundle.ends_val, logger=logger,
    )
    threshold, ref = calibrate_baseline_threshold(cfg, bundle, detector, logger=logger)
    test_scores = np.asarray(detector.score(bundle.test_raw, bundle.ends_test), dtype=float).reshape(-1)
    threshold = resolve_threshold(
        threshold, ref["val_scores"], region_scores(bundle, test_scores),
        cfg, bundle.entity, method, logger=logger,
    )
    entry = BaselineEntry(method=method, model=detector, params=int(detector.meta.params))
    result = evaluate_mode(
        cfg, bundle, entry, threshold,
        {"scores": test_scores, "dim_residual": None},
        with_efficiency=False, logger=logger,
    )
    result["threshold"] = threshold.to_dict()
    result["baseline_meta"] = detector.describe()
    if with_efficiency:
        result["efficiency"] = baseline_efficiency_row(cfg, bundle, detector, method)
    logger.info(
        "[结果] %s | %s | 点级F1=%.4f | 事件级F1=%.4f | AUC=%.4f | τ=%.4f",
        bundle.entity, method,
        result["detection"]["point_f1"], result["detection"]["event_f1"],
        result["detection"]["auc_roc"], threshold.tau,
    )
    return result


def _external_detection_result(
    cfg: LiteADConfig,
    bundle: Bundle,
    method: str,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """把外部（如 OmniAnomaly 官方仓库）跑出的指标包成表 4 的一行。

    只有检测指标，没有逐点分数，因此不参与告警质量（表 6）与开销（表 5）统计。
    """
    y = bundle.test_label[bundle.region_start:]
    row: Dict[str, Any] = {
        "dataset": bundle.dataset,
        "method": method,
        "entity": bundle.entity,
        "seed": int(cfg.train.seed),
        "n_points": int(y.size),
        "window": bundle.window,
        "tau": float("nan"),
        "tau_method": "external_csv",
        "tau_fallback": False,
        "params": 0,
        "hidden": 0,
        "layers": 0,
    }
    row.update({k: float(metrics.get(k, float("nan")) or float("nan")) for k in DETECTION_METRICS})
    return {
        "detection": row,
        "alerts": [],
        "scores": {},
        "threshold": {},
        "external": True,
    }


# --------------------------------------------------------------------------- #
# 单实体主流程
# --------------------------------------------------------------------------- #
def run_entity(
    cfg: LiteADConfig,
    data: EntityData,
    modes: Sequence[str] = (MODE_TEACHER, MODE_NODISTILL, MODE_DUAL),
    with_efficiency: bool = False,
    baseline_efficiency: bool = False,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """一个实体的完整流程，返回所有方法的行与可复用的分数。"""
    logger = logger or get_logger("litead.pipeline")
    set_threads(int(cfg.train.num_threads))
    bundle = build_bundle(cfg, data, logger)

    ckpt_dir = ensure_dir(cfg.paths.ckpt_dir)
    trained = train_variants(cfg, bundle, modes, logger=logger, save_dir=ckpt_dir)

    results: Dict[str, Any] = {"bundle": bundle.summary(), "modes": {}}
    for mode in modes:
        model_info = trained[mode]
        threshold, ref = calibrate_threshold(cfg, model_info.model, bundle, logger=logger)
        pack = score_entity(cfg, model_info.model, bundle, fusion=ref.get("fusion"))
        threshold = resolve_threshold(
            threshold, ref["val_scores"], region_scores(bundle, pack["scores"]), cfg,
            bundle.entity, model_info.display, logger=logger,
        )
        onnx_path = None
        if with_efficiency and cfg.efficiency.export_onnx and mode in (MODE_DUAL, MODE_NODISTILL):
            try:
                onnx_path = export_onnx(
                    model_info.model,
                    cfg.paths.ckpt_dir / f"{bundle.entity}_{mode}.onnx",
                    bundle.window, bundle.n_features,
                )
            except Exception as exc:
                logger.warning("[ONNX] 导出失败（%s）：%s", mode, exc)
        result = evaluate_mode(
            cfg, bundle, model_info, threshold, pack,
            with_efficiency=with_efficiency, onnx_path=onnx_path, logger=logger,
        )
        result["threshold"] = threshold.to_dict()
        result["onnx"] = str(onnx_path) if onnx_path else ""
        results["modes"][mode] = result
        logger.info(
            "[结果] %s | %s | 点级F1=%.4f | 事件级F1=%.4f | AUC=%.4f | τ=%.4f",
            bundle.entity, model_info.display,
            result["detection"]["point_f1"], result["detection"]["event_f1"],
            result["detection"]["auc_roc"], threshold.tau,
        )

    # ---- 对比基线（表 4 / 表 6；阈值与降噪流程与 LiteAD 完全一致）----
    external = external_results_if_any(cfg) or {}
    for method in selected_baselines(cfg):
        label = baseline_display_name(method)
        try:
            if method == "OmniAnomaly" and external and bundle.entity in external:
                result = _external_detection_result(cfg, bundle, label, external[bundle.entity])
                logger.info("[结果] %s | %s | 外部结果（%s）", bundle.entity, label,
                            result["detection"].get("tau_method", "external"))
            else:
                detector = build_detector(
                    method, cfg, bundle.n_features, bundle.window, device=str(cfg.train.device)
                )
                result = evaluate_baseline(
                    cfg, bundle, detector, label,
                    with_efficiency=baseline_efficiency, logger=logger,
                )
            results["modes"][f"baseline:{method}"] = result
        except Exception as exc:  # 单个基线失败不应拖垮整轮实验
            logger.error("[基线跳过] %s | %s：%s", bundle.entity, label, exc)
    return results


# -----------------------------------------------------------------------------------------------------------------#
# 聚合
# -----------------------------------------------------------------------------------------------------------------#
def aggregate(
    rows: Sequence[Dict[str, Any]],
    group_keys: Sequence[str],
    metric_keys: Sequence[str],
    count_key: str = "n_runs",
) -> List[Dict[str, Any]]:
    """按 ``group_keys`` 聚合 ``metric_keys`` 的均值与标准差。"""
    buckets: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in group_keys)
        buckets.setdefault(key, []).append(row)

    out: List[Dict[str, Any]] = []
    for key, group in sorted(buckets.items(), key=lambda kv: [str(x) for x in kv[0]]):
        record: Dict[str, Any] = {k: v for k, v in zip(group_keys, key)}
        record[count_key] = len(group)
        for metric in metric_keys:
            values = [row.get(metric) for row in group]
            stats = mean_std([v for v in values if isinstance(v, (int, float))])
            record[f"{metric}_mean"] = stats["mean"]
            record[f"{metric}_std"] = stats["std"]
        record["entities"] = ";".join(sorted({str(row.get("entity")) for row in group}))
        out.append(record)
    return out


# --------------------------------------------------------------------------- #
# 第二阶段：全数据集
# --------------------------------------------------------------------------- #
def run_dataset(
    cfg: LiteADConfig,
    modes: Sequence[str] = (MODE_TEACHER, MODE_NODISTILL, MODE_DUAL),
    entities: Optional[Sequence[str]] = None,
    with_efficiency: bool = False,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """在同一数据集的所有实体上运行，写 CSV。"""
    logger = logger or get_logger("litead.pipeline")
    data_list = load_entities(cfg, entities)

    detection_rows: List[Dict[str, Any]] = []
    efficiency_rows: List[Dict[str, Any]] = []
    alert_rows: List[Dict[str, Any]] = []
    entity_rows: List[Dict[str, Any]] = []
    score_store: Dict[str, Any] = {}
    t0 = time.time()

    seeds = [int(s) for s in (cfg.run.seeds or [cfg.train.seed])]
    for seed_idx, seed in enumerate(seeds):
        cfg.train.seed = seed
        for ent_idx, data in enumerate(data_list):
            try:
                res = run_entity(
                    cfg, data, modes=modes, with_efficiency=with_efficiency,
                    baseline_efficiency=bool(with_efficiency and seed_idx == 0 and ent_idx == 0),
                    logger=logger,
                )
            except Exception as exc:
                logger.error("[跳过] %s：%s", data.name, exc)
                continue
            bundle_sum = res["bundle"]
            entity_rows.append({**bundle_sum, "seed": seed})
            for mode, result in res["modes"].items():
                detection_rows.append(result["detection"])
                alert_rows.extend(result.get("alerts", []))
                if result.get("efficiency"):
                    efficiency_rows.append(result["efficiency"])
                if result.get("scores"):
                    score_store[f"{data.name}|{mode}|{seed}"] = result["scores"]

    dataset = data_list[0].dataset if data_list else str(cfg.data.dataset)
    results_dir = ensure_dir(cfg.paths.results_dir)

    if detection_rows:
        ent_path = results_dir / "entity_level.csv"
        write_csv_merged(
            ent_path, detection_rows, DETECTION_COLUMNS,
            key_fields=("dataset", "method", "entity", "seed"),
        )
        write_csv_merged(
            results_dir / "dataset_stats.csv", entity_rows,
            key_fields=("dataset", "entity", "seed"),
        )
        # 用“合并后的全部明细”重新聚合，分多次跑种子时 n_runs 与均值才是全量的
        agg_rows = coerce_numeric(read_csv(ent_path)) if ent_path.exists() else detection_rows
        agg = aggregate(agg_rows, ("dataset", "method"), DETECTION_METRICS)
        write_csv(results_dir / "detection.csv", agg)

    if alert_rows:
        alert_ent_path = results_dir / "alert_quality_entity.csv"
        write_csv_merged(
            alert_ent_path, alert_rows, ALERT_COLUMNS,
            key_fields=("dataset", "method", "stage", "entity", "seed"),
        )
        alert_all = coerce_numeric(read_csv(alert_ent_path)) if alert_ent_path.exists() else alert_rows
        alert_agg = aggregate(
            alert_all,
            ("dataset", "method", "stage"),
            ("AP", "AR", "CR", "FARR", "MTTD_s", "daily_alarms", "output_alerts", "raw_points"),
        )
        write_csv(results_dir / "alert_quality.csv", alert_agg)

    if efficiency_rows:
        write_csv_merged(
            results_dir / "efficiency.csv", efficiency_rows, EFFICIENCY_COLUMNS,
            key_fields=("dataset", "method", "entity", "seed"),
        )

    # 保存分数谱，供绘图与案例复用
    score_dir = ensure_dir(cfg.paths.score_dir)
    np.savez_compressed(
        score_dir / f"{dataset}_scores.npz",
        **{k: v["scores_region"] for k, v in score_store.items() if v.get("scores_region") is not None},
    )
    save_json(score_dir / f"{dataset}_meta.json", {
        "dataset": dataset,
        "entity_summary": entity_rows,
        "elapsed_seconds": round(time.time() - t0, 1),
        "config": {
            "window": cfg.data.window,
            "train_stride": cfg.data.train_stride,
            "eval_stride": cfg.data.eval_stride,
            "alpha": cfg.distill.alpha,
            "beta": cfg.distill.beta,
            "q": cfg.pot.q,
            "threshold_rule": str(cfg.pot.threshold_rule),
            "test_quantile": float(cfg.pot.test_quantile),
            "K": cfg.alerts.K,
            "L": cfg.alerts.L,
            "T_m_min": cfg.alerts.T_m_min,
            "T_c_min": cfg.alerts.T_c_min,
            "delta_min": cfg.eval.delta_min,
        },
    })

    logger.info("数据集 %s 完成：%d 个实体，耗时 %.1f s", dataset, len(data_list), time.time() - t0)
    return {
        "detection_rows": detection_rows,
        "efficiency_rows": efficiency_rows,
        "alert_rows": alert_rows,
        "entity_rows": entity_rows,
        "detection_agg": aggregate(detection_rows, ("dataset", "method"), DETECTION_METRICS) if detection_rows else [],
    }


# --------------------------------------------------------------------------- #
# 第三阶段：消融
# --------------------------------------------------------------------------- #
ABLATION_VARIANTS = (
    ("教师LSTM-AE", MODE_TEACHER, {}),
    ("学生，无蒸馏", MODE_NODISTILL, {}),
    ("学生+仅输出蒸馏", MODE_OUT, {}),
    ("学生+仅潜在蒸馏", MODE_LAT, {}),
    ("LiteAD完整模型", MODE_DUAL, {}),
    ("裸学生-去K-of-L", MODE_NODISTILL, {"use_persistence": False}),
    ("裸学生-去合并", MODE_NODISTILL, {"use_merge": False}),
    ("裸学生-去冷却", MODE_NODISTILL, {"use_cooldown": False}),
)


def run_ablation(
    cfg: LiteADConfig,
    entities: Optional[Sequence[str]] = None,
    logger: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """表 7 的 8 个消融变体（SMD 上统计）。"""
    logger = logger or get_logger("litead.pipeline")
    data_list = load_entities(cfg, entities)
    rows: List[Dict[str, Any]] = []

    for data in data_list:
        bundle = build_bundle(cfg, data, logger)
        trained = train_variants(
            cfg, bundle, (MODE_TEACHER, MODE_NODISTILL, MODE_OUT, MODE_LAT, MODE_DUAL),
            logger=logger, save_dir=ensure_dir(cfg.paths.ckpt_dir),
        )
        for mode in (MODE_TEACHER, MODE_NODISTILL, MODE_OUT, MODE_LAT, MODE_DUAL):
            info = trained[mode]
            threshold, ref = calibrate_threshold(cfg, info.model, bundle, logger=None)
            pack = score_entity(cfg, info.model, bundle, fusion=ref.get("fusion"))
            threshold = resolve_threshold(
                threshold, ref["val_scores"], region_scores(bundle, pack["scores"]), cfg,
                bundle.entity, MODE_LABELS.get(mode, mode),
            )
            base = evaluate_mode(cfg, bundle, info, threshold, pack, with_efficiency=False)
            label = "LiteAD完整模型" if mode == MODE_DUAL else MODE_LABELS[mode]
            rows.append(_ablation_row(cfg, bundle, label, mode, base["detection"], base["alerts"][-1]))
            if mode != MODE_NODISTILL:
                continue
            # 降噪三件套的逐项移除（复用最终部署的裸学生分数，与部署口径一致）
            for name, kwargs in (
                ("裸学生-去K-of-L", dict(use_persistence=False)),
                ("裸学生-去合并", dict(use_merge=False)),
                ("裸学生-去冷却", dict(use_cooldown=False)),
            ):
                pipeline = AlertPipeline.from_config(cfg, dims=bundle.n_features)
                run = pipeline.run(
                    streams=[base["stream"]], tau=threshold.tau,
                    use_persistence=kwargs.get("use_persistence", True),
                    use_merge=kwargs.get("use_merge", True),
                    use_cooldown=kwargs.get("use_cooldown", True),
                )
                alert_row = evaluate_alert_stages(
                    {"x": run}, base["gt_events"], delta_steps=max(1, cfg.delta_steps),
                    step_seconds=cfg.data.step_seconds, n_points=base["scores"]["labels_region"].size,
                )[0]
                rows.append(_ablation_row(cfg, bundle, name, MODE_NODISTILL, base["detection"], alert_row))

    results_dir = ensure_dir(cfg.paths.results_dir)
    write_csv_merged(
        results_dir / "ablation_entity.csv", rows, ABLATION_COLUMNS,
        key_fields=("dataset", "variant", "entity", "seed"),
    )
    all_rows = coerce_numeric(read_csv(results_dir / "ablation_entity.csv"))
    agg = aggregate(all_rows, ("dataset", "variant"), ("event_f1", "point_f1", "params", "AP", "CR", "output_alerts", "raw_points", "event_precision", "event_recall"))
    write_csv(results_dir / "ablation.csv", agg)
    logger.info("消融完成：%d 行明细（累计 %d 行）", len(rows), len(all_rows))
    return rows


def _ablation_row(
    cfg: LiteADConfig,
    bundle: Bundle,
    variant: str,
    mode: str,
    detection: Dict[str, Any],
    alert_row: Dict[str, Any],
) -> Dict[str, Any]:
    hidden = int(cfg.model.teacher_hidden if mode == MODE_TEACHER else cfg.model.student_hidden)
    layers = int(cfg.model.teacher_layers if mode == MODE_TEACHER else cfg.model.student_layers)
    return {
        "dataset": bundle.dataset,
        "variant": variant,
        "entity": bundle.entity,
        "seed": int(cfg.train.seed),
        "event_f1": detection.get("event_f1"),
        "point_f1": detection.get("point_f1"),
        "params": count_parameters_theory(bundle.n_features, hidden, layers),
        "AP": alert_row.get("AP"),
        "CR": alert_row.get("CR"),
        "output_alerts": alert_row.get("output_alerts"),
        "raw_points": alert_row.get("raw_points"),
        "event_precision": detection.get("event_precision"),
        "event_recall": detection.get("event_recall"),
    }


# ------------------------------------------------------------------------- #
# 第三阶段：敏感性
# ------------------------------------------------------------------------- #
def run_sensitivity(
    cfg: LiteADConfig,
    entities: Optional[Sequence[str]] = None,
    logger: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """5 组参数敏感性分析。

    第 1、4、5 组只改后处理与阈值重校准，复用已训练的 LiteAD 学生，成本低；
    第 2 组（学生隐藏维）与第 3 组（α、β 网格）需要重新训练学生，成本高，
    默认在配置的实体子集上运行（``sensitivity.entities``）。
    """
    logger = logger or get_logger("litead.pipeline")
    spec = dict(getattr(cfg, "sensitivity", {}) or {})
    sens_entities = list(entities or spec.get("entities", []) or (cfg.data.entities[:1] if cfg.data.entities else []))
    data_list = load_entities(cfg, sens_entities)
    rows: List[Dict[str, Any]] = []

    k_values = [int(x) for x in spec.get("k_values", [1, 2, 3, 4, 5])]
    hidden_values = [int(x) for x in spec.get("hidden_values", [16, 32, 64, 128])]
    alpha_values = [float(x) for x in spec.get("alpha_values", [0.1, 0.3, 0.5, 0.7, 0.9])]
    beta_values = [float(x) for x in spec.get("beta_values", [0.1, 0.3, 0.5, 0.7, 0.9])]
    T_m_values = [float(x) for x in spec.get("T_m_values", [1, 3, 5, 10])]
    T_c_values = [float(x) for x in spec.get("T_c_values", [5, 10, 20, 30])]
    recal_values = list(spec.get("recalibration_values", ["none", "daily", "weekly"]))
    run_ab_grid = bool(spec.get("run_alpha_beta_grid", True))
    # 只跑指定组（路线 B 只跑 hidden，避免把 K/αβ/T/重校准也跑一遍）
    selected_groups = {str(g).strip().lower() for g in (spec.get("groups") or [])}
    if selected_groups:
        if "k" not in selected_groups:
            k_values = []
        if "hidden" not in selected_groups:
            hidden_values = []
        if "alpha_beta" not in selected_groups:
            alpha_values, beta_values = [], []
        if "t_m" not in selected_groups:
            T_m_values = []
        if "t_c" not in selected_groups:
            T_c_values = []
        if "recalibration" not in selected_groups:
            recal_values = []

    for data in data_list:
        bundle = build_bundle(cfg, data, logger=logger)
        trained = train_variants(
            cfg, bundle, (MODE_TEACHER, MODE_DUAL), logger=logger,
            save_dir=ensure_dir(cfg.paths.ckpt_dir),
        )
        litead = trained[MODE_DUAL]
        threshold, ref = calibrate_threshold(cfg, litead.model, bundle, logger=None)
        pack = score_entity(cfg, litead.model, bundle, fusion=ref.get("fusion"))
        threshold = resolve_threshold(
            threshold, ref["val_scores"], region_scores(bundle, pack["scores"]), cfg,
            bundle.entity, MODE_LABELS[MODE_DUAL], logger=logger,
        )
        n_test = bundle.test_raw.shape[0]
        scores_full = expand_scores(pack["scores"], bundle.ends_test, n_test)
        dim_full = np.zeros((n_test, bundle.n_features), dtype=np.float32)
        if pack.get("dim_residual") is not None:
            dim_full[bundle.ends_test] = pack["dim_residual"]
        stream, _ = build_stream(cfg, bundle, scores_full, dim_full)
        base = evaluate_mode(cfg, bundle, litead, threshold, pack, with_efficiency=False)
        y = base["scores"]["labels_region"]
        gt_events = base["gt_events"]

        def _metrics(flags_pred: np.ndarray, tau_value: float) -> Dict[str, Any]:
            """给定确认标志 → 检测指标 + 告警质量（合并/冷却沿用当前配置）。"""
            det = evaluate_detection(
                y_true=y, scores=base["scores"]["scores_region"], pred_flags=flags_pred,
                delta_steps=max(1, cfg.delta_steps), event_matching=str(cfg.eval.event_matching),
            )
            pipeline = AlertPipeline.from_config(cfg, dims=bundle.n_features)
            raw_segments = AlertPipeline.segments([stream], tau_value, False, pipeline.K, pipeline.L)
            raw_points = int(pipeline.candidate_flags(stream, tau_value).sum())
            run = pipeline.run_with_flags([stream], [flags_pred], tau=tau_value)
            alert = evaluate_alerts(
                group_intervals=[(g.t_start, g.t_end) for g in run.groups],
                gt_events=gt_events, delta_steps=max(1, cfg.delta_steps),
                raw_segments=[(s, e) for _, _, s, e in raw_segments],
                raw_points=raw_points, step_seconds=cfg.data.step_seconds,
                n_points=int(y.size),
            )
            return {**det, **alert, "tau": tau_value}

        def _metrics_for_run(pred_run: Any, tau_value: float) -> Dict[str, Any]:
            """只改后处理参数的实验（T_m / T_c）：检测指标不变，仅重算告警质量。"""
            alert = evaluate_alerts(
                group_intervals=[(g.t_start, g.t_end) for g in pred_run.groups],
                gt_events=gt_events, delta_steps=max(1, cfg.delta_steps),
                raw_segments=[(s, e) for _, _, s, e in pred_run.candidate_segments],
                raw_points=pred_run.raw_points, step_seconds=cfg.data.step_seconds,
                n_points=int(y.size),
            )
            det = {k: base["detection"][k] for k in DETECTION_METRICS}
            return {**det, **alert, "tau": tau_value}

        # ---- 组 1：K（固定 L=5）----
        for K in k_values:
            flags_pred = _confirmed_flags(stream.scores, threshold.tau, K, int(cfg.alerts.L))
            rows.append(_sens_row(cfg, bundle, "K", "K", K, _metrics(flags_pred, threshold.tau), litead.params_theory))

        # ---- 组 2：学生隐藏维（重新训练）----
        # 每个 d_S 同时训练「无蒸馏」与「双通道蒸馏」两个学生，才能画出
        # 「压缩比 ↑ → 教师-学生差距 ↑ → 蒸馏补回多少」的曲线（路线 B）。
        # param=d_S 为无蒸馏学生，param=d_S_distill 为同尺寸的 LiteAD。
        teacher_model = trained[MODE_TEACHER].model
        for hidden in hidden_values:
            for mode, param_name in ((MODE_NODISTILL, "d_S"), (MODE_DUAL, "d_S_distill")):
                student = build_student(cfg, bundle.n_features, hidden=hidden)
                proj = build_projection(cfg, hidden) if mode == MODE_DUAL else None
                student, _, hist = fit(
                    student, bundle.train_raw, bundle.ends_train, cfg,
                    mode=mode, raw_val=bundle.val_raw, ends_val=bundle.ends_val,
                    teacher=teacher_model if mode == MODE_DUAL else None,
                    projection=proj, logger=None,
                )
                thr, ref = calibrate_threshold(cfg, student, bundle, logger=None)
                pk = score_entity(cfg, student, bundle, fusion=ref.get("fusion"))
                # 与主表同一套阈值口径（默认 test_quantile；不使用测试标签）
                thr = resolve_threshold(
                    thr, ref["val_scores"], region_scores(bundle, pk["scores"]), cfg,
                    bundle.entity, MODE_LABELS[mode], logger=None,
                )
                info = TrainedModel(mode=mode, model=student, hidden=hidden, layers=int(cfg.model.student_layers))
                res = evaluate_mode(cfg, bundle, info, thr, pk, with_efficiency=False)
                det = res["detection"]
                alert = res["alerts"][-1]
                rows.append(_sens_row(cfg, bundle, "hidden", param_name, hidden, {**det, **alert, "tau": thr.tau}, info.params_theory))

        # ---- 组 3：α、β 网格（重新训练）----
        grid = [(a, b) for a in alpha_values for b in beta_values] if run_ab_grid else list(zip(alpha_values, beta_values))
        for alpha, beta in grid:
            cfg.distill.alpha, cfg.distill.beta = float(alpha), float(beta)
            student = build_student(cfg, bundle.n_features)
            teacher = trained[MODE_TEACHER].model
            proj = build_projection(cfg)
            student, _, hist = fit(
                student, bundle.train_raw, bundle.ends_train, cfg, mode=MODE_DUAL,
                raw_val=bundle.val_raw, ends_val=bundle.ends_val, teacher=teacher, projection=proj, logger=None,
            )
            thr, ref = calibrate_threshold(cfg, student, bundle, logger=None)
            pk = score_entity(cfg, student, bundle, fusion=ref.get("fusion"))
            thr = resolve_threshold(
                thr, ref["val_scores"], region_scores(bundle, pk["scores"]), cfg,
                bundle.entity, MODE_LABELS[MODE_DUAL], logger=None,
            )
            info = TrainedModel(mode=MODE_DUAL, model=student, hidden=int(cfg.model.student_hidden), layers=int(cfg.model.student_layers))
            res = evaluate_mode(cfg, bundle, info, thr, pk, with_efficiency=False)
            m = {**res["detection"], **res["alerts"][-1], "tau": thr.tau}
            row = _sens_row(cfg, bundle, "alpha_beta", f"alpha={alpha:.2f},beta={beta:.2f}", float(alpha), m, info.params_theory)
            row["alpha"], row["beta"] = float(alpha), float(beta)
            rows.append(row)
        cfg.distill.alpha, cfg.distill.beta = 0.3, 0.5

        # ---- 组 4：T_m / T_c（只改后处理）----
        for T_m in T_m_values:
            pipe = AlertPipeline(
                K=int(cfg.alerts.K), L=int(cfg.alerts.L),
                T_m_steps=max(1, int(round(float(T_m) * 60 / cfg.data.step_seconds))),
                T_c_steps=cfg.T_c_steps, family_map=cfg.alerts.family_map,
            )
            run = pipe.run(streams=[stream], tau=threshold.tau)
            rows.append(_sens_row(cfg, bundle, "T_m", "T_m_min", T_m, _metrics_for_run(run, threshold.tau), litead.params_theory))

        for T_c in T_c_values:
            pipe = AlertPipeline(
                K=int(cfg.alerts.K), L=int(cfg.alerts.L), T_m_steps=cfg.T_m_steps,
                T_c_steps=max(1, int(round(float(T_c) * 60 / cfg.data.step_seconds))),
                family_map=cfg.alerts.family_map,
            )
            run = pipe.run(streams=[stream], tau=threshold.tau)
            rows.append(_sens_row(cfg, bundle, "T_c", "T_c_min", T_c, _metrics_for_run(run, threshold.tau), litead.params_theory))

        # ---- 组 5：阈值重校准周期 ----
        for mode in recal_values:
            if mode == "none":
                thresholds = np.full(y.size, float(threshold.tau))
            else:
                block = int(round((1 if mode == "daily" else 7) * 86400 / cfg.data.step_seconds))
                thresholds, _ = rolling_threshold(
                    base["scores"]["scores_region"], threshold, block_size=max(block, 32),
                    init_quantile=cfg.pot.init_quantile, q=cfg.pot.q, min_exceedances=cfg.pot.min_exceedances,
                )
            flags_pred = base["scores"]["scores_region"] > thresholds
            rows.append(_sens_row(cfg, bundle, "recalibration", "策略", mode, _metrics(flags_pred, float(np.mean(thresholds))), litead.params_theory))

    results_dir = ensure_dir(cfg.paths.results_dir)
    write_csv_merged(
        results_dir / "sensitivity_entity.csv", rows, SENSITIVITY_COLUMNS,
        key_fields=("dataset", "group", "param", "value", "entity", "seed"),
    )
    all_rows = coerce_numeric(read_csv(results_dir / "sensitivity_entity.csv"))
    agg = aggregate(
        all_rows, ("dataset", "group", "param", "value"),
        ("event_f1", "point_f1", "AP", "AR", "CR", "MTTD_s", "params", "tau"),
    )
    write_csv(results_dir / "sensitivity.csv", agg)
    logger.info("敏感性完成：%d 行（累计 %d 行）", len(rows), len(all_rows))
    return rows


def _confirmed_flags(scores: np.ndarray, tau: float, K: int, L: int) -> np.ndarray:
    from .alerts.persistence import k_of_l_flags

    return k_of_l_flags(np.asarray(scores) > float(tau), K, L)


def _sens_row(
    cfg: LiteADConfig,
    bundle: Bundle,
    group: str,
    param: str,
    value: Any,
    metrics: Dict[str, Any],
    params: int,
) -> Dict[str, Any]:
    return {
        "dataset": bundle.dataset,
        "group": group,
        "param": param,
        "value": value,
        "entity": bundle.entity,
        "seed": int(cfg.train.seed),
        "event_f1": metrics.get("event_f1"),
        "point_f1": metrics.get("point_f1"),
        "point_f1_adjust": metrics.get("point_f1_adjust"),
        "event_precision": metrics.get("event_precision"),
        "event_recall": metrics.get("event_recall"),
        "auc_roc": metrics.get("auc_roc"),
        "auc_pr": metrics.get("auc_pr"),
        "AP": metrics.get("AP"),
        "AR": metrics.get("AR"),
        "CR": metrics.get("CR"),
        "MTTD_s": metrics.get("MTTD_s"),
        "params": params,
        "tau": metrics.get("tau"),
    }


# --------------------------------------------------------------------------- #
# 第四阶段：案例导出（图 7）
# --------------------------------------------------------------------------- #
CASE_COLUMNS = (
    "dataset", "entity", "t", "timestamp", "score", "tau",
    "label", "raw_flag", "confirmed_flag", "group_id",
)


def run_cases(
    cfg: LiteADConfig,
    entities: Optional[Sequence[str]] = None,
    logger: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """导出三类案例的时间线数据（分数曲线 + 阈值 + 候选点 + 聚合区间）。

    论文 4.5.6 需要「瞬时抖动 / 内存泄漏 / 滚动发布异常」三条时间线；
    具体取哪几个实体由 ``entities`` 指定（合成数据里可以用故障类型挑）。
    """
    logger = logger or get_logger("litead.pipeline")
    data_list = load_entities(cfg, entities)
    out_dir = ensure_dir(cfg.paths.results_dir / "cases")
    rows_all: List[Dict[str, Any]] = []
    summary: List[Dict[str, Any]] = []

    for data in data_list:
        res = run_entity(
            cfg, data, modes=(MODE_TEACHER, MODE_DUAL), with_efficiency=False, logger=logger
        )
        mode_res = res["modes"].get(MODE_DUAL) or next(iter(res["modes"].values()))
        stream = mode_res["stream"]
        tau = float(mode_res["scores"]["tau"])
        scores = np.asarray(stream.scores, dtype=float)
        raw_flags = scores > tau
        confirmed = _confirmed_flags(scores, tau, int(cfg.alerts.K), int(cfg.alerts.L))

        group_ids = np.full(scores.size, -1, dtype=int)
        final_run = mode_res["stage_runs"]["+冷却抑制（LiteAD）"]
        for gid, group in enumerate(final_run.groups):
            mask = (stream.timestamps >= group.t_start) & (stream.timestamps <= group.t_end)
            group_ids[mask] = gid

        labels = mode_res["scores"]["labels_region"]
        rows = []
        for t in range(scores.size):
            rows.append({
                "dataset": data.dataset,
                "entity": data.name,
                "t": int(t),
                "timestamp": float(stream.timestamps[t]),
                "score": float(scores[t]),
                "tau": tau,
                "label": int(labels[t]) if t < labels.size else 0,
                "raw_flag": bool(raw_flags[t]),
                "confirmed_flag": bool(confirmed[t]),
                "group_id": int(group_ids[t]),
            })
        write_csv(out_dir / f"{data.name}_timeline.csv", rows, CASE_COLUMNS)
        rows_all.extend(rows)

        summary.append({
            "entity": data.name,
            "dataset": data.dataset,
            "tau": tau,
            "n_points": int(scores.size),
            "raw_points": int(raw_flags.sum()),
            "confirmed_points": int(confirmed.sum()),
            "groups": [
                {"gid": gid, "t_start": float(g.ts_start), "t_end": float(g.ts_end),
                 "members": int(g.n_raw), "family": str(g.primary_family),
                 "insts": sorted(g.insts)}
                for gid, g in enumerate(final_run.groups)
            ],
            "gt_events": [[int(s), int(e)] for s, e in mode_res["gt_events"]],
            "faults": data.meta.get("faults", []),
        })

    save_json(out_dir / "cases_summary.json", {"cases": summary})
    logger.info("案例导出完成：%d 个实体 → %s", len(data_list), out_dir)
    return rows_all
