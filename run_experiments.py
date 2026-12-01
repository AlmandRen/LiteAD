#!/usr/bin/env python
"""实验主入口：按阶段运行环境自检、冒烟测试与各阶段实验。"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

CODE_ROOT = Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import numpy as np  # noqa: E402

from litead.config import LiteADConfig, load_config  # noqa: E402
from litead.models.distill import MODE_DUAL, MODE_NODISTILL, MODE_TEACHER  # noqa: E402
from litead.pipeline import run_ablation, run_cases, run_dataset, run_sensitivity  # noqa: E402
from litead.utils import ensure_dir, fmt, get_logger  # noqa: E402


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
def setup_logging(cfg: LiteADConfig, tag: str, quiet: bool = False) -> Any:
    logger = get_logger("litead", level=logging.WARNING if quiet else logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    logger.setLevel(logging.WARNING if quiet else logging.INFO)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
    logger.addHandler(console)

    log_dir = ensure_dir(cfg.paths.log_dir)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(log_dir / f"{tag}_{stamp}.log", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    logger.addHandler(file_handler)
    return logger


def banner(logger: Any, cfg: LiteADConfig, stage: str) -> None:
    logger.info("=" * 78)
    logger.info("LiteAD 实验 | 阶段=%s | 数据集=%s | 实体=%s",
                stage, cfg.data.dataset,
                ",".join(cfg.data.entities) if cfg.data.entities else "全部")
    logger.info("W=%d | 教师 %d×%d | 学生 %d×%d | α=%.2f β=%.2f | 阈值=%s q=%g | K=%d L=%d | T_m=%g T_c=%g min",
                cfg.data.window, cfg.model.teacher_layers, cfg.model.teacher_hidden,
                cfg.model.student_layers, cfg.model.student_hidden,
                cfg.distill.alpha, cfg.distill.beta, cfg.pot.threshold_rule,
                cfg.pot.test_quantile if str(cfg.pot.threshold_rule) == "test_quantile" else cfg.pot.q,
                cfg.alerts.K, cfg.alerts.L, cfg.alerts.T_m_min, cfg.alerts.T_c_min)
    logger.info("Python %s | %s", platform.python_version(), platform.platform())
    logger.info("=" * 78)


# --------------------------------------------------------------------------- #
# 合成数据（smoke 用）
# --------------------------------------------------------------------------- #
def ensure_synthetic(cfg: LiteADConfig, logger: Any) -> None:
    """smoke 前确保合成数据存在（不存在则现场生成 3 个小实体）。"""
    root = cfg.paths.resolve(cfg.paths.synthetic_root)
    if list(root.glob("*.npz")):
        return
    logger.info("未找到合成数据，调用 tools/make_synthetic_prometheus.py 生成")
    sys.path.insert(0, str(CODE_ROOT / "tools"))
    from make_synthetic_prometheus import generate_dataset  # type: ignore

    generate_dataset(root, entities=3, points=2400, seed=7, verbose=True)
    if not cfg.data.entities:
        cfg.data.entities = [p.stem for p in sorted(root.glob("*.npz"))]


# --------------------------------------------------------------------------- #
# 各阶段
# --------------------------------------------------------------------------- #
def stage_check(cfg: LiteADConfig, logger: Any, args: argparse.Namespace) -> None:
    import importlib.util

    logger.info("代码根目录：%s", CODE_ROOT)
    for mod in ("numpy", "scipy", "sklearn", "torch", "onnx", "onnxruntime", "matplotlib", "yaml"):
        found = importlib.util.find_spec(mod) is not None
        logger.info("  %-14s %s", mod, "OK" if found else "缺失")
    logger.info("SMD 根目录：%s（存在=%s）", cfg.paths.smd_root, Path(cfg.paths.smd_root).exists())

    from litead.data import available_entities

    for dataset in ("smd", "nasa", "prometheus", "synthetic"):
        cfg.data.dataset = dataset
        try:
            names = available_entities(cfg)
            logger.info("  %-11s %d 个实体 %s", dataset, len(names), names[:3])
        except Exception as exc:
            logger.info("  %-11s 不可用：%s", dataset, exc)


def stage_smoke(cfg: LiteADConfig, logger: Any, args: argparse.Namespace) -> None:
    """端到端自检：小数据、少 epoch、单实体，只验证流程能跑通。

    注意：smoke 结果写到独立的 ``results_smoke/``，不能污染论文主表
    ``results/``（1 epoch 的合成数据结果绝不能混进 SMD 表）。
    """
    ensure_synthetic(cfg, logger)
    cfg.paths.results = "results_smoke"
    cfg.paths.outputs = "outputs_smoke"
    cfg.data.dataset = "synthetic"
    cfg.data.window = min(int(cfg.data.window), 30)
    cfg.data.train_stride = 2
    cfg.data.eval_stride = 1
    cfg.train.epochs = min(int(cfg.train.epochs), 3)
    cfg.train.patience = 2
    cfg.pot.min_exceedances = min(int(cfg.pot.min_exceedances), 20)
    cfg.alerts.T_m_min = 2.0
    cfg.alerts.T_c_min = 4.0
    if not cfg.data.entities:
        cfg.data.entities = sorted(p.stem for p in cfg.paths.resolve(cfg.paths.synthetic_root).glob("*.npz"))[:1]

    logger.info("冒烟配置：W=%d epochs=%d entities=%s", cfg.data.window, cfg.train.epochs, cfg.data.entities)
    out = run_dataset(
        cfg, modes=(MODE_TEACHER, MODE_NODISTILL, MODE_DUAL),
        entities=cfg.data.entities, with_efficiency=False, logger=logger,
    )
    _report_detection(out, logger)

    rows = run_cases(cfg, entities=cfg.data.entities, logger=logger)
    logger.info("冒烟案例行数：%d", len(rows))
    logger.info("冒烟通过：结果目录 %s", cfg.paths.results_dir)


def stage_one(cfg: LiteADConfig, logger: Any, args: argparse.Namespace) -> None:
    """单机/双机小规模：默认取数据集前两个实体，验证“读数据→训练→打分→告警”整条链路。"""
    from litead.data import available_entities

    entities = cfg.data.entities[:2] if cfg.data.entities else available_entities(cfg)[:2]
    logger.info("stage1 实体：%s", entities)
    out = run_dataset(
        cfg, modes=(MODE_TEACHER, MODE_NODISTILL, MODE_DUAL),
        entities=entities, with_efficiency=False, logger=logger,
    )
    _report_detection(out, logger)


def stage_two(cfg: LiteADConfig, logger: Any, args: argparse.Namespace) -> None:
    out = run_dataset(
        cfg, modes=(MODE_TEACHER, MODE_NODISTILL, MODE_DUAL),
        entities=cfg.data.entities or None, with_efficiency=False, logger=logger,
    )
    _report_detection(out, logger)


def stage_baselines(cfg: LiteADConfig, logger: Any, args: argparse.Namespace) -> None:
    """只跑对比基线（不重训教师/学生），用于统一阈值口径后的表 4 重算。"""
    out = run_dataset(
        cfg, modes=(), entities=cfg.data.entities or None,
        with_efficiency=False, logger=logger,
    )
    _report_detection(out, logger)


def _assert_smd_dims(cfg: LiteADConfig, label: str) -> None:
    """SMD 主实验必须保留 38 维；否则 stage3 的维度与主表不可比。"""
    if str(cfg.data.dataset).lower() == "smd" and bool(cfg.data.drop_zero_var):
        raise ValueError(
            f"{label} 配置使用 SMD 时必须 data.drop_zero_var=false。"
            "默认 true 会把常量列剔除，每台机器变成 30–34 维，"
            "与主表 38 维不可比。请在配置中加 drop_zero_var: false，"
            "或使用 --set data.drop_zero_var=false。"
        )


def stage_three(cfg: LiteADConfig, logger: Any, args: argparse.Namespace) -> None:
    # 消融与敏感性用各自配置（实体子集/参数网格不同），但共享同一套 --set 覆盖
    ablation_cfg = cfg
    sens_cfg = cfg
    ab_path = getattr(args, "ablation_config", "")
    se_path = getattr(args, "sensitivity_config", "")
    if ab_path:
        ablation_cfg = load_config(Path(ab_path), args.overrides)
        _assert_smd_dims(ablation_cfg, "ablation")
        banner(logger, ablation_cfg, "stage3/消融")
    if se_path:
        sens_cfg = load_config(Path(se_path), args.overrides)
        _assert_smd_dims(sens_cfg, "sensitivity")
        banner(logger, sens_cfg, "stage3/敏感性")
    cli_entities = cfg.data.entities or None
    ablation_cfg.run.seeds = cfg.run.seeds
    if not getattr(args, "skip_ablation", False):
        run_ablation(ablation_cfg, entities=cli_entities, logger=logger)
    if not getattr(args, "skip_sensitivity", False):
        run_sensitivity(sens_cfg, entities=cli_entities, logger=logger)


def stage_four(cfg: LiteADConfig, logger: Any, args: argparse.Namespace) -> None:
    entities = cfg.data.entities or None
    out = run_dataset(
        cfg, modes=(MODE_TEACHER, MODE_NODISTILL, MODE_DUAL),
        entities=entities, with_efficiency=True, logger=logger,
    )
    for row in out["efficiency_rows"][:6]:
        logger.info(
            "[开销] %-14s | 参数 %8s | %5.2f ms(p50) | %6.1f 序列/核",
            row.get("method"), fmt(row.get("params")), row.get("latency_p50_ms") or float("nan"),
            row.get("single_core_series") or float("nan"),
        )
    run_cases(cfg, entities=entities, logger=logger)


STAGES: Dict[str, Any] = {
    "check": stage_check,
    "smoke": stage_smoke,
    "stage1": stage_one,
    "stage2": stage_two,
    "baselines": stage_baselines,
    "stage3": stage_three,
    "stage4": stage_four,
}


def _report_detection(out: Dict[str, Any], logger: Any) -> None:
    for row in out.get("detection_agg", []):
        logger.info(
            "%-12s %-16s 点F1=%.4f 事件F1=%.4f AUC=%.4f (%d 次)",
            row.get("dataset"), row.get("method"),
            row.get("point_f1_mean", float("nan")),
            row.get("event_f1_mean", float("nan")),
            row.get("auc_roc_mean", float("nan")),
            row.get("n_runs", 0),
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LiteAD 实验入口（论文第 4 章）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("stage", choices=sorted(STAGES.keys()) + ["all"],
                        help="实验阶段；all = stage2 + stage3 + stage4")
    parser.add_argument("--config", default=str(CODE_ROOT / "configs" / "base.yaml"),
                        help="YAML 配置路径（会与包内默认值深合并）")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="点号覆盖，可重复，如 --set train.epochs=2")
    parser.add_argument("--entities", default="", help="逗号分隔的实体名，覆盖配置")
    parser.add_argument("--seeds", default="", help="逗号分隔的随机种子，覆盖 run.seeds")
    parser.add_argument("--tag", default="", help="日志与结果标签")
    parser.add_argument(
        "--ablation-config",
        default=str(CODE_ROOT / "configs" / "ablation.yaml"),
        help="stage3 消融所用配置（默认 configs/ablation.yaml）",
    )
    parser.add_argument(
        "--sensitivity-config",
        default=str(CODE_ROOT / "configs" / "sensitivity.yaml"),
        help="stage3 敏感性所用配置（默认 configs/sensitivity.yaml）",
    )
    parser.add_argument("--quiet", action="store_true", help="只打警告与最终表")
    parser.add_argument(
        "--skip-sensitivity", action="store_true",
        help="stage3 只跑消融、跳过敏感性网格（路线 1 的轻量消融用）",
    )
    parser.add_argument(
        "--skip-ablation", action="store_true",
        help="stage3 只跑敏感性、跳过消融（画图 3–图 6 时用）",
    )
    return parser


def parse_entities(text: str) -> list[str]:
    """把 ``--entities machine-1-1,machine-2-1`` 解析成实体名列表。

    SMD 实体名自带连字符（``machine-1-1``），因此只能按逗号切分；
    旧实现直接 ``list(text)`` 会把名字拆成单字符，导致去读 ``train/m.txt``。
    """
    return [x.strip() for x in str(text).split(",") if x.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    if args.entities:
        cfg.data.entities = parse_entities(args.entities)
    if args.seeds:
        cfg.run.seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.tag:
        cfg.run.tag = args.tag

    tag = cfg.run.tag or args.stage
    logger = setup_logging(cfg, tag, quiet=args.quiet)
    ensure_dir(cfg.paths.results_dir)
    ensure_dir(cfg.paths.figures_dir)

    if args.stage == "all":
        banner(logger, cfg, "all")
        stage_two(cfg, logger, args)
        stage_three(cfg, logger, args)
        stage_four(cfg, logger, args)
    else:
        banner(logger, cfg, args.stage)
        STAGES[args.stage](cfg, logger, args)

    logger.info("完成。结果：%s", cfg.paths.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
