#!/usr/bin/env python
"""绘图：由实验结果绘制各实验图。"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CODE_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def to_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def series(rows: List[Dict[str, str]], group: str, metric: str = "event_f1_mean") -> Tuple[List[float], List[float], List[float]]:
    picked = [r for r in rows if r.get("group") == group]
    picked.sort(key=lambda r: to_float(r.get("value"), 0.0))
    xs = [to_float(r.get("value")) for r in picked]
    ys = [to_float(r.get(metric)) for r in picked]
    err = [to_float(r.get(metric.replace("_mean", "_std")), 0.0) for r in picked]
    return xs, ys, err


def fallback_figure(fig_path: Path, message: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontsize=11)
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[跳过] {fig_path.name}：{message}")


# --------------------------------------------------------------------------- #
def fig_k(results: Path, figures: Path) -> None:
    rows = read_csv(results / "sensitivity.csv")
    out = figures / "fig3_k_of_l.png"
    xs, ys, err = series(rows, "K")
    ap_x, ap_y, ap_err = series(rows, "K", "AP_mean")
    if not xs:
        fallback_figure(out, "缺少 sensitivity.csv 中的 K 组结果\n请先运行 stage3")
        return
    fig, ax1 = plt.subplots(figsize=(5.2, 3.4))
    ax1.errorbar(xs, ys, yerr=err, marker="o", capsize=3, label="事件级 F1", color="#2b6cb0")
    ax1.set_xlabel("K（L 固定为 5）")
    ax1.set_ylabel("事件级 F1")
    ax1.grid(alpha=0.3, linestyle=":")
    ax2 = ax1.twinx()
    ax2.errorbar(ap_x, ap_y, yerr=ap_err, marker="s", capsize=3, linestyle="--",
                 label="告警精确率 AP", color="#c05621")
    ax2.set_ylabel("AP")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8)
    ax1.set_title("图 3  K-of-L 中 K 的影响", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[图] {out}")


def fig_hidden(results: Path, figures: Path) -> None:
    rows = read_csv(results / "sensitivity.csv")
    out = figures / "fig4_student_hidden.png"
    xs, ys, err = series(rows, "hidden")
    if not xs:
        fallback_figure(out, "缺少 sensitivity.csv 中的 d_S 组结果\n请先运行 stage3")
        return
    fig, ax1 = plt.subplots(figsize=(5.2, 3.4))
    ax1.errorbar(xs, ys, yerr=err, marker="o", capsize=3, color="#2f855a", label="事件级 F1")
    ax1.set_xlabel("学生隐藏维 d_S")
    ax1.set_ylabel("事件级 F1")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(int(x)) for x in xs])
    ax1.grid(alpha=0.3, linestyle=":")

    params = [to_float(r.get("params_mean")) for r in rows if r.get("group") == "hidden"]
    params.sort()
    ax2 = ax1.twinx()
    ax2.plot(sorted(xs), params[: len(xs)], marker="^", linestyle="--", color="#6b46c1", label="参数量")
    ax2.set_ylabel("参数量")
    ax2.set_yscale("log")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8)
    ax1.set_title("图 4  学生隐藏维的精度–开销权衡", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[图] {out}")


def fig_merge_cooldown(results: Path, figures: Path) -> None:
    rows = read_csv(results / "sensitivity.csv")
    out = figures / "fig5_merge_cooldown.png"
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for ax, group, xlabel, title in (
        (axes[0], "T_m", "合并窗口 T_m（分钟）", "图 5(a)  T_m 的影响"),
        (axes[1], "T_c", "冷却时间 T_c（分钟）", "图 5(b)  T_c 的影响"),
    ):
        xs, ys, err = series(rows, group)
        cr_x, cr_y, cr_err = series(rows, group, "CR_mean")
        if not xs:
            ax.axis("off")
            ax.text(0.5, 0.5, f"缺少 {group} 组结果", ha="center", va="center")
            continue
        ax.errorbar(xs, ys, yerr=err, marker="o", capsize=3, color="#2b6cb0", label="事件级 F1")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("事件级 F1")
        ax2 = ax.twinx()
        ax2.errorbar(cr_x, cr_y, yerr=cr_err, marker="s", capsize=3, linestyle="--",
                     color="#c05621", label="告警压缩率 CR")
        ax2.set_ylabel("CR")
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], loc="best", fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, linestyle=":")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[图] {out}")


def fig_alpha_beta(results: Path, figures: Path) -> None:
    rows = read_csv(results / "sensitivity_entity.csv")
    out = figures / "fig6_alpha_beta_heatmap.png"
    grid_rows = [r for r in rows if r.get("group") == "alpha_beta" and r.get("alpha") and r.get("beta")]
    if not grid_rows:
        fallback_figure(out, "缺少 α/β 网格明细\n请先运行 stage3（sensitivity.run_alpha_beta_grid=true）")
        return

    alphas = sorted({round(to_float(r["alpha"]), 3) for r in grid_rows})
    betas = sorted({round(to_float(r["beta"]), 3) for r in grid_rows})
    acc: Dict[Tuple[float, float], List[float]] = defaultdict(list)
    for row in grid_rows:
        acc[(round(to_float(row["alpha"]), 3), round(to_float(row["beta"]), 3))].append(
            to_float(row.get("event_f1"))
        )
    matrix = np.full((len(alphas), len(betas)), np.nan)
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            values = [v for v in acc.get((a, b), []) if math.isfinite(v)]
            if values:
                matrix[i, j] = float(np.mean(values))

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", origin="lower")
    ax.set_xticks(range(len(betas)))
    ax.set_xticklabels([f"{b:.1f}" for b in betas])
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([f"{a:.1f}" for a in alphas])
    ax.set_xlabel("β（潜在通道权重）")
    ax.set_ylabel("α（输出通道权重）")
    ax.set_title("图 6  α、β 对事件级 F1 的影响", fontsize=10)
    for i in range(len(alphas)):
        for j in range(len(betas)):
            if math.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if matrix[i, j] > np.nanmedian(matrix) else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="事件级 F1")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[图] {out}")


def fig_cases(results: Path, figures: Path) -> None:
    out = figures / "fig7_cases.png"
    case_dir = results / "cases"
    files = sorted(case_dir.glob("*_timeline.csv")) if case_dir.exists() else []
    if not files:
        fallback_figure(out, "缺少案例时间线\n请先运行 stage4 或 run_experiments.py 的 stage4")
        return

    panel_files = files[:3]
    fig, axes = plt.subplots(len(panel_files), 1, figsize=(9, 2.4 * len(panel_files)), sharex=False)
    if len(panel_files) == 1:
        axes = [axes]

    for ax, path in zip(axes, panel_files):
        rows = read_csv(path)
        if not rows:
            continue
        t = np.array([to_float(r["timestamp"]) for r in rows])
        s = np.array([to_float(r["score"]) for r in rows])
        tau = to_float(rows[0].get("tau"))
        label = np.array([int(float(r.get("label") or 0)) for r in rows])
        raw = np.array([r.get("raw_flag") in ("True", "1", "true") for r in rows])
        conf = np.array([r.get("confirmed_flag") in ("True", "1", "true") for r in rows])
        gid = np.array([int(float(r.get("group_id") or -1)) for r in rows])

        t_min = (t - t[0]) / 60.0
        ax.plot(t_min, s, color="#2b6cb0", lw=1.0, label="异常分数 s_t")
        ax.axhline(tau, color="#c53030", ls="--", lw=1.0, label=f"POT 阈值 τ={tau:.3f}")

        for i in range(1, len(label)):
            if label[i] == 1 and label[i - 1] == 0:
                start = t_min[i]
            if label[i] == 0 and label[i - 1] == 1:
                ax.axvspan(start, t_min[i], color="#f6ad55", alpha=0.25)
        if label.size and label[-1] == 1:
            ax.axvspan(start, t_min[-1], color="#f6ad55", alpha=0.25)

        ax.scatter(t_min[raw], s[raw], s=10, color="#dd6b20", zorder=3, label="原始候选点")
        ax.scatter(t_min[conf], s[conf], s=14, marker="x", color="#38a169", zorder=4, label="K-of-L 确认点")

        for g in sorted(set(gid) - {-1}):
            seg = t_min[gid == g]
            if seg.size:
                ax.axvspan(seg.min(), seg.max(), color="#805ad5", alpha=0.12)

        ax.set_ylabel("分数")
        ax.set_title(f"{Path(path).stem.replace('_timeline', '')}", fontsize=9)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(fontsize=7, loc="upper right", ncol=2)

    axes[-1].set_xlabel("时间（分钟）")
    fig.suptitle("图 7  典型故障的分数曲线、阈值与告警聚合（橙=真实异常，紫=聚合区间）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[图] {out}")


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="绘制 LiteAD 论文图表")
    parser.add_argument("--results", default=str(CODE_ROOT / "results"))
    parser.add_argument("--figures", default=str(CODE_ROOT / "figures"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)

    results = Path(args.results)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)

    if not results.exists():
        print(f"[错误] 结果目录不存在：{results}\n请先运行 run_experiments.py")
        return 2

    fig_k(results, figures)
    fig_hidden(results, figures)
    fig_merge_cooldown(results, figures)
    fig_alpha_beta(results, figures)
    fig_cases(results, figures)
    print(f"\n全部图表输出到 {figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
