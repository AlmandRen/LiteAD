"""绘图：从容量扫描汇总 CSV 生成容量-判别力曲线。"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_ROOT = Path(__file__).resolve().parent.parent

# 字体：中文方正书宋，英文 Times New Roman
from matplotlib import font_manager
_FZSS = r"C:\Users\86195\AppData\Local\Microsoft\Windows\Fonts\FZSSJW.TTF"
if Path(_FZSS).is_file():  # 用户目录字体需显式注册
    font_manager.fontManager.addfont(_FZSS)
# family 按序回退：Times New Roman 无中文字形，中文自动落到 FZShuSong-Z01S
plt.rcParams["font.family"] = ["Times New Roman", "FZShuSong-Z01S"]
plt.rcParams["axes.unicode_minus"] = False
# 全图文字统一为 6 号字（7.5pt）
plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.titlesize": 7.5,
})


def read_summary(dataset: str):
    p = CODE_ROOT / f"results_sat_{dataset}" / "deliverables" / f"{dataset}_summary.csv"
    rows = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "params": int(float(r["params"])),
                "auc": float(r["auc_roc_mean"]),
                "auc_sd": float(r["auc_roc_std"]),
                "f1": float(r["event_f1_mean"]),
                "f1_sd": float(r["event_f1_std"]),
                "layers": int(float(r.get("layers", 1))),
            })
    return sorted(rows, key=lambda x: x["params"])


def knee(rows):
    s1 = [r for r in rows if r["layers"] == 1]
    aucs = [r["auc"] for r in s1]
    if len(aucs) < 3:
        return None
    peak = max(range(len(aucs)), key=lambda i: aucs[i])
    tol = 0.01
    left = peak
    while left > 0 and aucs[left - 1] >= aucs[peak] - tol:
        left -= 1
    return s1[left]["params"], s1[peak]["params"], aucs[peak]


def plot_one(dataset: str):
    rows = read_summary(dataset)
    xs = [r["params"] for r in rows]
    auc = [r["auc"] for r in rows]
    auc_sd = [r["auc_sd"] for r in rows]
    f1 = [r["f1"] for r in rows]
    f1_sd = [r["f1_sd"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(8.6, 5.0))
    l1 = ax1.errorbar(xs, auc, yerr=auc_sd, fmt="o-", color="#C0392B",
                      ecolor="#E6B0AA", capsize=3, linewidth=1.8, markersize=5,
                      label="AUC-ROC")
    ax1.fill_between(xs, [a - s for a, s in zip(auc, auc_sd)],
                     [a + s for a, s in zip(auc, auc_sd)],
                     color="#E6B0AA", alpha=0.35, linewidth=0)
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("教师参数量（对数坐标）")
    ax1.set_ylabel("AUC-ROC", color="#C0392B")
    ax1.tick_params(axis="y", labelcolor="#C0392B")
    ax1.grid(alpha=0.25, linestyle="--")

    ax2 = ax1.twinx()
    l2 = ax2.errorbar(xs, f1, yerr=f1_sd, fmt="s--", color="#1F618D",
                      ecolor="#AED6F1", capsize=3, linewidth=1.6, markersize=5,
                      label="事件级 F1")
    ax2.fill_between(xs, [a - s for a, s in zip(f1, f1_sd)],
                     [a + s for a, s in zip(f1, f1_sd)],
                     color="#AED6F1", alpha=0.30, linewidth=0)
    ax2.set_ylabel("事件级 F1", color="#1F618D")
    ax2.tick_params(axis="y", labelcolor="#1F618D")

    k = knee(rows)
    if k:
        knee_p, peak_p, peak_auc = k
        ax1.axvline(knee_p, color="#7D3C98", linestyle=":", linewidth=1.2)
        ax1.annotate(f"拐点≈{knee_p:,}参数", xy=(knee_p, min(auc)), xytext=(8, 10),
                     textcoords="offset points", fontsize=7.5, color="#7D3C98")
    ax1.legend(handles=[l1, l2], loc="center right", frameon=False)
    ax1.set_title(f"{dataset.upper()} 容量—判别力曲线（参数量对数坐标，均值±标准差）")
    fig.tight_layout()
    out = CODE_ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        p = out / f"capacity_saturation_{dataset}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"[图] {p}")
    plt.close(fig)


def main():
    args = sys.argv[1:] or ["all"]
    datasets = ["smd", "asd", "psm"] if "all" in args else args
    for d in datasets:
        try:
            plot_one(d)
        except FileNotFoundError as e:
            print(f"[跳过] {d}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
