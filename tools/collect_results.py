#!/usr/bin/env python
"""结果汇总：将 results 下的 CSV 整理成 Markdown 表格。"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CODE_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def f(value: Any) -> Optional[float]:
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def pm(mean: Any, std: Any, digits: int = 4) -> str:
    m = f(mean)
    if m is None:
        return "-"
    s = f(std)
    if s is None:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f}±{s:.{digits}f}"


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def note_missing(title: str) -> str:
    return f"**{title}**：未运行（缺少对应 CSV）。\n"


# --------------------------------------------------------------------------- #
def table_detection(results: Path) -> str:
    rows = read_csv(results / "detection.csv")
    if not rows:
        return note_missing("表 4 检测性能")
    body = []
    rows = sorted(rows, key=lambda r: (str(r.get("dataset", "")), str(r.get("method", ""))))
    for row in rows:
        body.append([
            row.get("dataset", "-"),
            row.get("method", "-"),
            pm(row.get("point_precision_mean"), row.get("point_precision_std")),
            pm(row.get("point_recall_mean"), row.get("point_recall_std")),
            pm(row.get("point_f1_mean"), row.get("point_f1_std")),
            pm(row.get("point_f1_adjust_mean"), row.get("point_f1_adjust_std")),
            pm(row.get("event_precision_mean"), row.get("event_precision_std")),
            pm(row.get("event_recall_mean"), row.get("event_recall_std")),
            pm(row.get("event_f1_mean"), row.get("event_f1_std")),
            pm(row.get("auc_roc_mean"), row.get("auc_roc_std")),
            pm(row.get("auc_pr_mean"), row.get("auc_pr_std")),
            pm(row.get("pred_rate_mean"), row.get("pred_rate_std")),
            row.get("n_runs", "-"),
        ])
    return ("**表 4 检测性能（均值±标准差；按数据集分行，论文主表取 smd 行）**\n\n" + md_table(
        ["数据集", "方法", "点级 P", "点级 R", "点级 F1", "点级 F1（point-adjust）", "事件级 P", "事件级 R", "事件级 F1", "AUC-ROC", "AUC-PR", "告警比例", "运行次数"],
        body,
    ) + "\n")


def table_efficiency(results: Path) -> str:
    rows = read_csv(results / "efficiency.csv")
    if not rows:
        return note_missing("表 5 部署开销")
    buckets: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        buckets[(row.get("dataset", "-"), row.get("method", "-"))].append(row)

    body = []
    for (dataset, method), group in sorted(buckets.items()):
        params = f(group[0].get("params"))
        params_actual = f(group[0].get("params_actual"))
        size = f(group[0].get("model_size_mb"))
        macs = f(group[0].get("macs_per_window_m"))
        p50 = [v for v in (f(r.get("latency_p50_ms")) for r in group) if v is not None]
        p95 = [v for v in (f(r.get("latency_p95_ms")) for r in group) if v is not None]
        cap = [v for v in (f(r.get("single_core_series")) for r in group) if v is not None]
        onnx_p95 = [v for v in (f(r.get("onnx_latency_p95_ms")) for r in group) if v is not None]
        body.append([
            dataset,
            method,
            f"{int(params):,}" if params else "-",
            f"{int(params_actual):,}" if params_actual else "-",
            f"{size:.3f}" if size else "-",
            f"{macs:.2f}" if macs else "-",
            f"{sum(p50)/len(p50):.3f}" if p50 else "-",
            f"{sum(p95)/len(p95):.3f}" if p95 else "-",
            f"{sum(onnx_p95)/len(onnx_p95):.3f}" if onnx_p95 else "-",
            f"{sum(cap)/len(cap):.0f}" if cap else "-",
        ])
    return ("**表 5 部署开销（单核 CPU，batch=1）**\n\n" + md_table(
        ["数据集", "方法", "参数量", "参数（实测）", "模型大小 MB", "MACs/窗口(M)", "p50 ms", "p95 ms", "ONNX p95 ms", "单核可承载序列数"],
        body,
    ) + "\n")


def table_alert(results: Path) -> str:
    rows = read_csv(results / "alert_quality.csv")
    if not rows:
        return note_missing("表 6 告警质量")
    litead_rows = [r for r in rows if str(r.get("method", "")).startswith("LiteAD")]
    if not litead_rows:
        litead_rows = rows
    stage_order = ["仅POT阈值", "+K-of-L过滤", "+同源合并", "+冷却抑制（LiteAD）"]
    litead_rows = sorted(
        litead_rows,
        key=lambda r: stage_order.index(str(r.get("stage", ""))) if str(r.get("stage", "")) in stage_order else 99,
    )
    body = []
    litead_rows = sorted(
        litead_rows, key=lambda r: (str(r.get("dataset", "")), str(r.get("method", "")))
    )
    for row in litead_rows:
        body.append([
            row.get("dataset", "-"),
            row.get("stage", "-"),
            pm(row.get("AP_mean"), row.get("AP_std")),
            pm(row.get("AR_mean"), row.get("AR_std")),
            pm(row.get("CR_mean"), row.get("CR_std")),
            pm(row.get("FARR_mean"), row.get("FARR_std")),
            pm(row.get("MTTD_s_mean"), row.get("MTTD_s_std"), digits=1),
            pm(row.get("daily_alarms_mean"), row.get("daily_alarms_std"), digits=1),
            pm(row.get("output_alerts_mean"), row.get("output_alerts_std"), digits=1),
        ])
    return ("**表 6 告警质量（逐级降噪，按数据集分行）**\n\n" + md_table(
        ["数据集", "阶段", "AP", "AR", "CR", "FARR", "MTTD(s)", "日均告警", "输出告警数"],
        body,
    ) + "\n")


def table_ablation(results: Path) -> str:
    rows = read_csv(results / "ablation.csv")
    if not rows:
        return note_missing("表 7 消融实验")
    order = [
        "LiteAD完整模型", "学生，无蒸馏", "学生+仅输出蒸馏", "学生+仅潜在蒸馏",
        "裸学生-去K-of-L", "裸学生-去合并", "裸学生-去冷却", "教师LSTM-AE",
    ]
    weight = {name: i for i, name in enumerate(order)}
    rows = sorted(rows, key=lambda r: (str(r.get("dataset", "")), weight.get(r.get("variant", ""), 99)))
    body = []
    for row in rows:
        body.append([
            row.get("dataset", "-"),
            row.get("variant", "-"),
            pm(row.get("event_f1_mean"), row.get("event_f1_std")),
            pm(row.get("point_f1_mean"), row.get("point_f1_std")),
            pm(row.get("params_mean"), row.get("params_std"), digits=0),
            pm(row.get("AP_mean"), row.get("AP_std")),
            pm(row.get("CR_mean"), row.get("CR_std")),
            pm(row.get("output_alerts_mean"), row.get("output_alerts_std"), digits=1),
        ])
    return ("**表 7 消融实验（按数据集分行；论文主表取 smd 行）**\n\n" + md_table(
        ["数据集", "变体", "事件级 F1", "点级 F1", "参数量", "AP", "CR", "输出告警数"],
        body,
    ) + "\n")


def table_sensitivity(results: Path) -> str:
    rows = read_csv(results / "sensitivity.csv")
    if not rows:
        return note_missing("敏感性实验（图 3–图 6）")
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("group"), row.get("param"))].append(row)
    parts = []
    for (group, param), items in groups.items():
        items.sort(key=lambda r: f(r.get("value")) or 0)
        body = [[r.get("value"),
                 pm(r.get("event_f1_mean"), r.get("event_f1_std")),
                 pm(r.get("AP_mean"), r.get("AP_std")),
                 pm(r.get("CR_mean"), r.get("CR_std")),
                 pm(r.get("MTTD_s_mean"), r.get("MTTD_s_std"), digits=1)] for r in items]
        parts.append(f"**敏感性：{param}**\n\n" + md_table(
            ["取值", "事件级 F1", "AP", "CR", "MTTD(s)"], body))
    return "\n\n".join(parts) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="汇总实验结果为 Markdown 表")
    parser.add_argument("--results", default=str(CODE_ROOT / "results"))
    parser.add_argument("--out", default="", help="输出 Markdown 路径，默认 <results>/tables.md")
    args = parser.parse_args(argv)

    results = Path(args.results)
    if not results.exists():
        print(f"[错误] 结果目录不存在：{results}")
        return 2

    out_path = Path(args.out) if args.out else results / "tables.md"
    sections = [
        "# LiteAD 实验结果汇总\n",
        "> 由 `tools/collect_results.py` 从 `results/*.csv` 自动汇总。"
        "所有数值均为多次运行的均值±标准差；未运行的实验标注为「未运行」。\n",
        table_detection(results),
        table_efficiency(results),
        table_alert(results),
        table_ablation(results),
        table_sensitivity(results),
    ]
    text = "\n".join(sections)
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
