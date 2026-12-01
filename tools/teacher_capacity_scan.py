"""教师容量扫描：评估教师规模对检测判别力的影响。"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from litead.config import load_config  # noqa: E402
from litead.pipeline import run_dataset  # noqa: E402
from litead.models.distill import MODE_TEACHER  # noqa: E402
from litead.models.lstm_ae import count_parameters_theory  # noqa: E402
from run_experiments import banner, setup_logging  # noqa: E402

# --------------------------------------------------------------------------- #
# 启动自检：必须在装好 PyTorch 的 venv 里运行。
# 若直接用系统 python（未装 torch），run_entity 会静默跳过所有实体，
# 导致跑到最后才报 "未找到教师检测结果"，且浪费时间。这里提前拦住。
# --------------------------------------------------------------------------- #
try:
    import torch as _torch  # noqa: F401
except ImportError:
    print("=" * 64)
    print("[环境错误] 当前 Python 没有安装 PyTorch，无法训练模型。")
    print(f"当前解释器：{sys.executable}")
    print("正确做法：双击 run_capacity_scan.bat（它会自动用装好依赖的 venv）。")
    print("不要手动敲 python 命令，也不要用系统 Python / IDE 自带的 Python。")
    print("=" * 64)
    raise SystemExit(2)

# 消融用的同一批 8 台机器（与 EI 稿表 4 口径一致）
ENTITIES_8 = [
    "machine-1-1", "machine-1-2", "machine-1-3",
    "machine-2-1", "machine-2-2",
    "machine-3-1", "machine-3-2", "machine-3-3",
]

# 教师 hidden × layers 组合。128×2 就是当前教师本身（作参照点）。
HIDDEN_VALUES = [8, 16, 32, 64, 128]
LAYER_VALUES = [1, 2]
N_FEATURES = 38  # SMD 全 38 维（drop_zero_var=false），与主表一致

# 三个随机种子：验证结论不是单次初始化的运气
SEEDS = [2024, 2025, 2026]

# 要汇总的指标（detection.csv 里的列名）
METRIC_KEYS = ["auc_roc", "auc_pr", "point_f1", "point_f1_adjust", "event_f1"]

RESULT_COLS = [
    "hidden", "layers", "params", "n_entities", "n_seeds",
    "auc_roc", "auc_roc_std", "auc_pr", "point_f1", "point_f1_adjust",
    "event_f1", "event_f1_std", "seconds",
]


def _result_root(args: argparse.Namespace) -> str:
    return "results_capacity_smoke" if args.smoke else "results_capacity"


def _read_detection_agg(path: Path) -> Optional[Dict[str, str]]:
    """从 detection.csv 里取教师那一行（聚合行：entity 列为 - 或空）。"""
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r.get("method") == "LSTM-AE（教师）":
            return r
    return None


def _num(row: Dict[str, str], base: str, default: float = 0.0) -> float:
    """兼容 xxx_mean 与裸列名两种写法。"""
    for key in (f"{base}_mean", base):
        if key in row and row[key] not in ("", None):
            try:
                return float(row[key])
            except (TypeError, ValueError):
                pass
    return default


def scan_one_seed(
    hidden: int, layers: int, seed: int, entities: List[str], args: argparse.Namespace
) -> Dict[str, Any]:
    """跑单个 (配置, seed)，返回该 seed 下 8 台机器的指标均值。"""
    tag = f"h{hidden}L{layers}"
    root = _result_root(args)
    out_root = "outputs_capacity_smoke" if args.smoke else "outputs_capacity"
    overrides = [
        f"model.teacher_hidden={hidden}",
        f"model.teacher_layers={layers}",
        f"paths.results={root}/{tag}/seed{seed}",
        f"paths.outputs={out_root}/{tag}/seed{seed}",
    ]
    if args.smoke:
        overrides += [
            "train.epochs=2",
            "train.patience=2",
            "pot.min_exceedances=20",
        ]

    cfg = load_config(CODE_ROOT / "configs" / "smd.yaml", overrides)
    cfg.data.entities = list(entities)
    cfg.run.seeds = [seed]
    # baselines 是普通 dict；modes=(MODE_TEACHER,) 已保证不跑任何基线
    if isinstance(cfg.baselines, dict):
        cfg.baselines["enabled"] = []

    det_path = cfg.paths.results_dir / "detection.csv"
    # 断点续跑：正式模式下若该 seed 已跑完，直接读结果，不重复训练
    if not args.smoke:
        existing = _read_detection_agg(det_path)
        if existing is not None:
            out = {k: _num(existing, k) for k in METRIC_KEYS}
            out["seconds"] = 0.0
            out["_cached"] = True
            return out

    logger = setup_logging(cfg, f"capacity_{tag}_s{seed}", quiet=args.quiet)
    banner(logger, cfg, f"capacity_scan/{tag}/seed{seed}")
    params = count_parameters_theory(N_FEATURES, hidden, layers)
    logger.info("教师容量扫描：hidden=%d layers=%d seed=%d 理论参数量=%d 实体=%d",
                hidden, layers, seed, params, len(entities))

    t0 = time.time()
    run_dataset(
        cfg,
        modes=(MODE_TEACHER,),
        entities=entities,
        with_efficiency=False,
        logger=logger,
    )
    elapsed = time.time() - t0

    det = _read_detection_agg(det_path)
    if det is None:
        raise RuntimeError(f"未找到教师检测结果：{det_path}")

    out = {k: _num(det, k) for k in METRIC_KEYS}
    out["seconds"] = round(elapsed, 1)
    out["_cached"] = False
    return out


def scan_one(hidden: int, layers: int, entities: List[str], args: argparse.Namespace) -> Dict[str, Any]:
    """跨 3 个 seed 跑同一配置，汇总均值 ± 样本标准差。"""
    per_seed: List[Dict[str, Any]] = []
    for seed in SEEDS:
        row_seed = scan_one_seed(hidden, layers, seed, entities, args)
        per_seed.append(row_seed)
        flag = "缓存" if row_seed.get("_cached") else f"{row_seed['seconds']}s"
        print(f"    seed {seed}: AUC={row_seed['auc_roc']:.4f}  "
              f"事件F1={row_seed['event_f1']:.4f}  [{flag}]")

    row: Dict[str, Any] = {
        "hidden": hidden,
        "layers": layers,
        "params": count_parameters_theory(N_FEATURES, hidden, layers),
        "n_entities": len(entities),
        "n_seeds": len(SEEDS),
    }
    for key in METRIC_KEYS:
        vals = [s[key] for s in per_seed]
        row[key] = round(statistics.mean(vals), 6)
        row[key + "_std"] = round(statistics.stdev(vals), 6) if len(vals) >= 2 else 0.0
    row["seconds"] = round(sum(s["seconds"] for s in per_seed), 1)
    return row


def write_outputs(rows: List[Dict[str, Any]], out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "capacity_scan.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in RESULT_COLS})

    # Markdown 表，核心指标带 ± 标准差
    md = [
        "| hidden | layers | 参数量 | AUC-ROC (mean±std) | PA-F1 | 事件F1 (mean±std) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['hidden']} | {r['layers']} | {r['params']:,} | "
            f"{r['auc_roc']:.4f}±{r['auc_roc_std']:.4f} | "
            f"{r['point_f1_adjust']:.4f} | "
            f"{r['event_f1']:.4f}±{r['event_f1_std']:.4f} |"
        )
    (out_dir / "capacity_scan.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # 曲线图（matplotlib 缺失不影响主流程），误差棒 = 跨 seed 标准差
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # Windows 中文字体，避免图上中文变方块
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False

        xs = [r["params"] for r in rows]
        fig, ax1 = plt.subplots(figsize=(7.6, 4.4))
        l1 = ax1.errorbar(
            xs, [r["auc_roc"] for r in rows], yerr=[r["auc_roc_std"] for r in rows],
            fmt="o-", color="#1D9E75", capsize=4, label="AUC-ROC",
        )
        ax1.set_xscale("log")
        ax1.set_xlabel("教师参数量（对数坐标）")
        ax1.set_ylabel("AUC-ROC", color="#0F6E56")
        ax1.tick_params(axis="y", labelcolor="#0F6E56")
        ax2 = ax1.twinx()
        l2 = ax2.errorbar(
            xs, [r["event_f1"] for r in rows], yerr=[r["event_f1_std"] for r in rows],
            fmt="s--", color="#BA7517", capsize=4, label="事件级F1",
        )
        ax2.set_ylabel("事件级 F1", color="#854F0B")
        ax2.tick_params(axis="y", labelcolor="#854F0B")
        ax1.legend(handles=[l1, l2], loc="center right", frameon=False)
        ax1.set_title("SMD 教师容量 vs 检测能力（3 seed 均值±标准差）")
        fig.tight_layout()
        fig_dir = CODE_ROOT / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig_name = "fig_capacity_scan_smoke.png" if args.smoke else "fig_capacity_scan.png"
        fig.savefig(fig_dir / fig_name, dpi=200)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"[提示] 画图跳过（matplotlib 不可用）：{exc}")

    # 自动判读：两个条件都满足才算"走平且稳定"
    aucs = [r["auc_roc"] for r in rows]
    auc_stds = [r["auc_roc_std"] for r in rows]
    if len(aucs) >= 2:
        span = max(aucs) - min(aucs)
        std_max = max(auc_stds)
        std_mean = statistics.mean(auc_stds)
        if span < 0.02 and std_max < 0.03:
            verdict = (
                f"跨容量跨度 {span:.4f}（<0.02）且跨 seed 标准差最大 {std_max:.4f}（<0.03）"
                " —— 走平且稳定，强支持容量饱和结论"
            )
        elif span < 0.02:
            verdict = (
                f"跨容量跨度 {span:.4f}（走平）但跨 seed 标准差达 {std_max:.4f}"
                " —— seed 波动偏大，需结合曲线谨慎表述"
            )
        else:
            verdict = f"跨容量跨度 {span:.4f} —— 仍有明显变化，需看具体走向"
        print("\n[自动判读] " + verdict)
        print(f"[补充] 跨 seed 平均标准差 {std_mean:.4f}，最大值 {std_max:.4f}")
    print(f"[完成] 汇总表：{csv_path}")
    print(f"[完成] markdown 表：{out_dir / 'capacity_scan.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="教师容量扫描（3 seed）")
    ap.add_argument("--full", action="store_true", help="全量：8 台 × 全部 hidden/layers 组合 × 3 seed")
    ap.add_argument("--smoke", action="store_true", help="冒烟：1 台 × 2 组 × 3 seed × 2 epoch，验证流程")
    ap.add_argument("--quiet", action="store_true", help="只写日志文件，不在屏幕刷屏")
    args = ap.parse_args()
    if not args.full and not args.smoke:
        ap.error("请指定 --smoke 或 --full（详见文件顶部用法）")

    if args.smoke:
        entities = ENTITIES_8[:1]
        combos = [(32, 1), (128, 2)]
        print(f"[冒烟模式] 1 台机器、2 组配置、{len(SEEDS)} seed × 2 epoch，约 2-3 分钟。")
    else:
        entities = ENTITIES_8
        combos = [(h, l) for h in HIDDEN_VALUES for l in LAYER_VALUES]
        print(f"[全量模式] {len(entities)} 台机器 × {len(combos)} 组配置 × {len(SEEDS)} seed"
              f"（{','.join(str(s) for s in SEEDS)}）。")
        print("纯 CPU 预计 6~12 小时；可随时中断，已完成的 seed 会自动跳过（断点续跑）。")

    rows: List[Dict[str, Any]] = []
    for i, (hidden, layers) in enumerate(combos, 1):
        print(f"\n>>> [{i}/{len(combos)}] hidden={hidden} layers={layers}")
        row = scan_one(hidden, layers, entities, args)
        rows.append(row)
        print(f"    >>> 汇总 params={row['params']:,}  AUC={row['auc_roc']:.4f}"
              f"±{row['auc_roc_std']:.4f}  事件F1={row['event_f1']:.4f}±{row['event_f1_std']:.4f}"
              f"  耗时={row['seconds']}s")

    out_dir = CODE_ROOT / _result_root(args)
    write_outputs(rows, out_dir, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
