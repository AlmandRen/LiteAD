"""SMD 小容量端下探扫描：补充低容量配置以定位饱和区间。"""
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

try:
    import torch as _torch  # noqa: F401
except ImportError:
    print("[环境错误] 当前 Python 无 PyTorch。")
    raise SystemExit(2)

ENTITIES_8 = [
    "machine-1-1", "machine-1-2", "machine-1-3",
    "machine-2-1", "machine-2-2",
    "machine-3-1", "machine-3-2", "machine-3-3",
]
SMALL_HIDDEN = [1, 2, 3, 4, 6]
LAYER_VALUES = [1, 2]
SEEDS = [2024, 2025, 2026]
N_FEATURES = 38
METRIC_KEYS = ["auc_roc", "auc_pr", "point_f1_adjust", "event_f1"]
RESULT_COLS = [
    "hidden", "layers", "params", "n_entities", "n_seeds",
    "auc_roc", "auc_roc_std", "auc_pr", "point_f1_adjust",
    "event_f1", "event_f1_std", "seconds",
]


def result_root(args) -> str:
    return "results_capacity_knee_smoke" if args.smoke else "results_capacity_knee"


def read_detection(path: Path) -> Optional[Dict[str, str]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("method") == "LSTM-AE（教师）":
                return row
    return None


def num(row: Dict[str, str], base: str, default: float = 0.0) -> float:
    for key in (f"{base}_mean", base):
        if key in row and row[key] not in ("", None):
            try:
                return float(row[key])
            except (TypeError, ValueError):
                pass
    return default


def scan_one_seed(hidden, layers, seed, entities, args):
    tag = f"h{hidden}L{layers}"
    root = result_root(args)
    out_root = "outputs_capacity_knee_smoke" if args.smoke else "outputs_capacity_knee"
    overrides = [
        f"model.teacher_hidden={hidden}",
        f"model.teacher_layers={layers}",
        f"paths.results={root}/{tag}/seed{seed}",
        f"paths.outputs={out_root}/{tag}/seed{seed}",
    ]
    if args.smoke:
        overrides += ["train.epochs=2", "train.patience=2", "pot.min_exceedances=20"]

    cfg = load_config(CODE_ROOT / "configs" / "smd.yaml", overrides)
    cfg.data.entities = list(entities)
    cfg.run.seeds = [seed]
    if isinstance(cfg.baselines, dict):
        cfg.baselines["enabled"] = []

    det_path = cfg.paths.results_dir / "detection.csv"
    if not args.smoke:
        existing = read_detection(det_path)
        if existing is not None:
            out = {k: num(existing, k) for k in METRIC_KEYS}
            out["seconds"] = 0.0
            out["_cached"] = True
            return out

    logger = setup_logging(cfg, f"knee_{tag}_s{seed}", quiet=args.quiet)
    banner(logger, cfg, f"knee_scan/{tag}/seed{seed}")
    params = count_parameters_theory(N_FEATURES, hidden, layers)
    logger.info("小容量下扫：hidden=%d layers=%d seed=%d 参数=%d 实体=%d",
                hidden, layers, seed, params, len(entities))

    t0 = time.time()
    run_dataset(cfg, modes=(MODE_TEACHER,), entities=entities,
                with_efficiency=False, logger=logger)
    elapsed = time.time() - t0

    det = read_detection(det_path)
    if det is None:
        raise RuntimeError(f"未找到教师检测结果：{det_path}")
    out = {k: num(det, k) for k in METRIC_KEYS}
    out["seconds"] = round(elapsed, 1)
    out["_cached"] = False
    return out


def scan_one(hidden, layers, entities, args):
    per_seed = []
    for seed in SEEDS:
        r = scan_one_seed(hidden, layers, seed, entities, args)
        per_seed.append(r)
        flag = "缓存" if r.get("_cached") else f"{r['seconds']}s"
        print(f"    seed {seed}: AUC={r['auc_roc']:.4f} 事件F1={r['event_f1']:.4f} [{flag}]")
    row: Dict[str, Any] = {
        "hidden": hidden, "layers": layers,
        "params": count_parameters_theory(N_FEATURES, hidden, layers),
        "n_entities": len(entities), "n_seeds": len(SEEDS),
    }
    for key in METRIC_KEYS:
        vals = [s[key] for s in per_seed]
        row[key] = round(statistics.mean(vals), 6)
        row[key + "_std"] = round(statistics.stdev(vals), 6) if len(vals) >= 2 else 0.0
    row["seconds"] = round(sum(s["seconds"] for s in per_seed), 1)
    return row


def write_small(rows, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "capacity_scan_small.csv"
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in RESULT_COLS})
    print(f"[完成] 小容量结果：{p}")
    return p


def load_existing_big() -> List[Dict[str, Any]]:
    """读已有 hidden>=8 的汇总（results_capacity/capacity_scan.csv）。"""
    p = CODE_ROOT / "results_capacity" / "capacity_scan.csv"
    rows: List[Dict[str, Any]] = []
    if not p.exists():
        return rows
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({
                    "hidden": int(r["hidden"]), "layers": int(r["layers"]),
                    "params": int(r["params"]), "n_entities": int(r["n_entities"]),
                    "n_seeds": int(r["n_seeds"]),
                    "auc_roc": float(r["auc_roc"]), "auc_roc_std": float(r["auc_roc_std"]),
                    "auc_pr": float(r["auc_pr"]),
                    "point_f1_adjust": float(r["point_f1_adjust"]),
                    "event_f1": float(r["event_f1"]), "event_f1_std": float(r["event_f1_std"]),
                    "seconds": 0.0,
                })
            except (ValueError, KeyError):
                continue
    return rows


def merge_and_report(args):
    small_dir = CODE_ROOT / result_root(args)
    small_p = small_dir / "capacity_scan_small.csv"
    rows: List[Dict[str, Any]] = []
    if small_p.exists():
        with small_p.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows.append({
                    "hidden": int(r["hidden"]), "layers": int(r["layers"]),
                    "params": int(r["params"]), "n_entities": int(r["n_entities"]),
                    "n_seeds": int(r["n_seeds"]),
                    "auc_roc": float(r["auc_roc"]), "auc_roc_std": float(r["auc_roc_std"]),
                    "auc_pr": float(r["auc_pr"]),
                    "point_f1_adjust": float(r["point_f1_adjust"]),
                    "event_f1": float(r["event_f1"]), "event_f1_std": float(r["event_f1_std"]),
                    "seconds": float(r["seconds"]),
                })
    big = load_existing_big()
    combined = {(r["hidden"], r["layers"]): r for r in big}
    for r in rows:
        combined[(r["hidden"], r["layers"])] = r
    full = sorted(combined.values(), key=lambda x: x["params"])

    out_dir = CODE_ROOT / "results_capacity_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "capacity_scan_full.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        w.writeheader()
        for r in full:
            w.writerow({k: r.get(k, "") for k in RESULT_COLS})

    md = ["| hidden | layers | 参数量 | AUC-ROC (mean±std) | PA-F1 | 事件F1 (mean±std) |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in full:
        md.append(f"| {r['hidden']} | {r['layers']} | {r['params']:,} | "
                  f"{r['auc_roc']:.4f}±{r['auc_roc_std']:.4f} | "
                  f"{r['point_f1_adjust']:.4f} | "
                  f"{r['event_f1']:.4f}±{r['event_f1_std']:.4f} |")
    (out_dir / "capacity_scan_full.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # 拐点判读：AUC 随参数量单调分段，找"从小容量低点升到平台"的转折
    print("\n===== 完整曲线（按参数量递增）=====")
    print(f"{'hidden':>6} {'L':>2} {'params':>9} {'AUC-ROC':>16} {'事件F1':>16}")
    for r in full:
        print(f"{r['hidden']:>6} {r['layers']:>2} {r['params']:>9,} "
              f"{r['auc_roc']:.4f}±{r['auc_roc_std']:.4f}  "
              f"{r['event_f1']:.4f}±{r['event_f1_std']:.4f}")

    aucs = [r["auc_roc"] for r in full]
    span = max(aucs) - min(aucs)
    print(f"\n[全曲线] 配置数={len(full)} 参数范围={full[0]['params']:,}→{full[-1]['params']:,} "
          f"AUC跨度={span:.4f}")
    # 分层：L=1 与 L=2 分开看（避免层数混淆拐点）
    for L in (1, 2):
        sub = [r for r in full if r["layers"] == L]
        if len(sub) < 2:
            continue
        print(f"\n--- layers={L}（hidden 递增）---")
        prev = None
        for r in sub:
            delta = "" if prev is None else f"  Δ={r['auc_roc']-prev:+.4f}"
            print(f"  h={r['hidden']:>3} params={r['params']:>8,} AUC={r['auc_roc']:.4f}{delta}")
            prev = r["auc_roc"]
        a = [r["auc_roc"] for r in sub]
        print(f"  该层 AUC 跨度={max(a)-min(a):.4f}；最大={max(a):.4f}(h={sub[a.index(max(a))]['hidden']}) "
              f"最小={min(a):.4f}(h={sub[a.index(min(a))]['hidden']})")

    # 画图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax1 = plt.subplots(figsize=(8.4, 4.8))
        for L, color, style in [(1, "#1D9E75", "o-"), (2, "#BA7517", "s--")]:
            sub = [r for r in full if r["layers"] == L]
            xs = [r["params"] for r in sub]
            ax1.errorbar(xs, [r["auc_roc"] for r in sub],
                         yerr=[r["auc_roc_std"] for r in sub],
                         fmt=style, color=color, capsize=3, label=f"AUC-ROC L={L}")
        ax1.set_xscale("log")
        ax1.set_xlabel("教师参数量（对数坐标）")
        ax1.set_ylabel("AUC-ROC", color="#0F6E56")
        ax1.legend(loc="lower right", frameon=False)
        ax1.set_title("SMD 教师容量下扫：小容量端到饱和拐点（3 seed）")
        fig.tight_layout()
        fig_dir = CODE_ROOT / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "fig_capacity_knee.png", dpi=200)
        plt.close(fig)
        print(f"[图] {fig_dir / 'fig_capacity_knee.png'}")
    except Exception as exc:
        print(f"[提示] 画图跳过：{exc}")

    print(f"[完成] 完整表：{out_dir / 'capacity_scan_full.csv'}")
    return full


def main():
    ap = argparse.ArgumentParser(description="SMD 小容量下扫定位饱和拐点")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true", help="只汇总出完整曲线与拐点判读")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.merge:
        merge_and_report(args)
        return 0
    if not args.full and not args.smoke:
        ap.error("请指定 --full / --smoke / --merge")

    if args.smoke:
        entities = ENTITIES_8[:1]
        combos = [(1, 1), (8, 1)]
    else:
        entities = ENTITIES_8
        combos = [(h, l) for h in SMALL_HIDDEN for l in LAYER_VALUES]
    print(f"[{'冒烟' if args.smoke else '全量'}] {len(entities)}台 × {len(combos)}配置 × "
          f"{len(SEEDS)}seed = {len(entities)*len(combos)*len(SEEDS)} 次")

    rows = []
    for i, (h, l) in enumerate(combos, 1):
        print(f"\n>>> [{i}/{len(combos)}] hidden={h} layers={l}")
        r = scan_one(h, l, entities, args)
        rows.append(r)
        print(f"    >>> params={r['params']:,} AUC={r['auc_roc']:.4f}±{r['auc_roc_std']:.4f} "
              f"耗时={r['seconds']}s")

    write_small(rows, CODE_ROOT / result_root(args))
    print("\n提示：接着运行 --merge 合并已有大配置、输出完整曲线与拐点判读。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
