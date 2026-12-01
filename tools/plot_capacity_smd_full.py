# -*- coding: utf-8 -*-
"""绘图：从 SMD 逐实体结果汇总并绘制容量-判别力曲线。"""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = r"D:\论文\LiteAD_论文\代码\results_sat_smd"
OUT = r"D:\论文\LiteAD_论文\代码\figures"


def load():
    """返回 {hidden: {seed: [rows]}}"""
    data = defaultdict(lambda: defaultdict(list))
    for cfg in sorted(os.listdir(ROOT)):
        cfg_dir = os.path.join(ROOT, cfg)
        if not os.path.isdir(cfg_dir) or cfg == "deliverables":
            continue
        for seed_dir in sorted(os.listdir(cfg_dir)):
            path = os.path.join(cfg_dir, seed_dir, "entity_level.csv")
            if not os.path.isfile(path):
                continue
            with open(path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    data[cfg][seed_dir].append(row)
    return data


def aggregate(data):
    """[(params, hidden, layers, n_seed, auc_mean, auc_std, f1_mean, f1_std)]"""
    out = []
    for cfg, seeds in data.items():
        per_seed = []
        for seed, rows in seeds.items():
            auc = [float(r["auc_roc"]) for r in rows if r["auc_roc"] not in ("", "nan")]
            f1 = [float(r["event_f1"]) for r in rows if r["event_f1"] not in ("", "nan")]
            if not auc:
                continue
            auc_mean = sum(auc) / len(auc)
            f1_mean = sum(f1) / len(f1) if f1 else float("nan")
            params = float(rows[0]["params"])
            hidden = int(float(rows[0]["hidden"]))
            layers = int(float(rows[0]["layers"]))
            per_seed.append((auc_mean, f1_mean, params, hidden, layers))
        if not per_seed:
            continue
        params, hidden, layers = per_seed[0][2], per_seed[0][3], per_seed[0][4]
        aucs = [p[0] for p in per_seed]
        f1s = [p[1] for p in per_seed]
        n = len(aucs)
        auc_std = math.sqrt(sum((a - sum(aucs) / n) ** 2 for a in aucs) / (n - 1)) if n > 1 else 0.0
        f1_std = math.sqrt(sum((a - sum(f1s) / n) ** 2 for a in f1s) / (n - 1)) if n > 1 else 0.0
        out.append((params, hidden, layers, n, sum(aucs) / n, auc_std,
                    sum(f1s) / n, f1_std))
    return sorted(out, key=lambda r: r[0])


def setup_font():
    from matplotlib import font_manager
    for name in ("Microsoft YaHei", "SimHei", "DengXian"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def main():
    setup_font()
    rows = aggregate(load())
    if not rows:
        raise SystemExit("没有找到任何结果")

    print("%-8s %-6s %-3s %-4s %8s %8s %8s %8s" %
          ("params", "hidden", "L", "seed", "auc", "auc_sd", "ef1", "ef1_sd"))
    for p, h, l, n, am, asd, fm, fsd in rows:
        print("%-8d %-6d %-3d %-4d %8.4f %8.4f %8.4f %8.4f" % (p, h, l, n, am, asd, fm, fsd))

    x = [r[0] for r in rows]
    auc_m, auc_s = [r[4] for r in rows], [r[5] for r in rows]
    f1_m, f1_s = [r[6] for r in rows], [r[7] for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.08})

    C1, C2 = "#1f4e79", "#b45309"
    ax1.fill_between(x, [m - s for m, s in zip(auc_m, auc_s)],
                     [m + s for m, s in zip(auc_m, auc_s)], color=C1, alpha=0.18, lw=0)
    ax1.plot(x, auc_m, "-o", color=C1, ms=5, lw=1.6, mfc="white", mec=C1, mew=1.1,
             label="AUC-ROC", zorder=3)

    # 平台带
    lo, hi = min(auc_m), max(auc_m)
    ax1.axhspan(lo, hi, color="#9a9a9a", alpha=0.16, lw=0, zorder=1)
    ax1.annotate("平台带：%.4f ~ %.4f（跨度 %.4f）" % (lo, hi, hi - lo),
                 xy=(x[0], hi), xytext=(x[0] * 1.05, hi + 0.0035),
                 fontsize=8, color="#333333",
                 arrowprops=dict(arrowstyle="-", lw=0.6, color="#888888"))

    ax1.set_ylabel("AUC-ROC", fontsize=10)
    ax1.set_ylim(lo - 0.012, hi + 0.010)
    ax1.grid(True, which="major", ls=":", lw=0.7, alpha=0.6)
    ax1.legend(loc="lower right", fontsize=9, frameon=False)

    # 标注首点、原锚点、新锚点
    ax1.annotate("最小容量\n%d 参数" % x[0], xy=(x[0], auc_m[0]),
                 xytext=(x[0] * 1.02, auc_m[0] - 0.0085), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.6), ha="left")
    ax1.add_artist(plt.Line2D([x[-1]], [auc_m[-1]], marker="s", color=C2, ms=7,
                              mec="black", mew=0.6, ls="none", zorder=4))
    ax1.annotate("上限锚点 %d 参数\n（hidden=128, layers=2, 2 种子）" % x[-1],
                 xy=(x[-1], auc_m[-1]), xytext=(x[-1] * 0.40, auc_m[-1] - 0.0105),
                 fontsize=8, color=C2, ha="center",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color=C2))

    ax2.fill_between(x, [m - s for m, s in zip(f1_m, f1_s)],
                     [m + s for m, s in zip(f1_m, f1_s)], color=C2, alpha=0.18, lw=0)
    ax2.plot(x, f1_m, "-s", color=C2, ms=4.5, lw=1.6, mfc="white", mec=C2, mew=1.1,
             label="事件级 F1", zorder=3)
    ax2.set_ylabel("事件级 F1", fontsize=10)
    ax2.set_xlabel("参数量（对数坐标）", fontsize=10)
    ax2.set_xscale("log")
    ax2.grid(True, which="major", ls=":", lw=0.7, alpha=0.6)
    ax2.legend(loc="lower right", fontsize=9, frameon=False)

    # 只标关键刻度
    key = [x[0], 2390, 6278, 61862, 221990, x[-1]]
    ax2.set_xticks(key)
    ax2.set_xticklabels(["%d" % k for k in key], fontsize=8, rotation=20)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%d" % v))
    ax2.set_xlim(x[0] * 0.75, x[-1] * 1.06)
    ax2.set_ylim(min(m - s for m, s in zip(f1_m, f1_s)) - 0.006,
                 max(m + s for m, s in zip(f1_m, f1_s)) + 0.006)

    fig.suptitle("SMD：容量—判别力曲线（28 台机器 × 3 种子）", fontsize=11, y=0.955)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(OUT, "capacity_saturation_smd_v2." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("已保存:", path)


if __name__ == "__main__":
    main()
