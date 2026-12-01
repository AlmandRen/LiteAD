# -*- coding: utf-8 -*-
"""绘图：ASD 全量容量扫描曲线。"""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

ROOT = r"D:\论文\LiteAD_论文\代码\results_sat_asd"
FIG = r"D:\论文\LiteAD_论文\代码\figures"
OUT = os.path.join(FIG, "ASD全量容量扫描.png")
OUT_PDF = os.path.join(FIG, "ASD全量容量扫描.pdf")
DROP = {"deliverables", "deliverable"}


def setup_font():
    for name in ("Microsoft YaHei", "SimHei", "DengXian"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return


def load():
    data = defaultdict(lambda: defaultdict(list))
    for cfg in sorted(os.listdir(ROOT)):
        d = os.path.join(ROOT, cfg)
        if not os.path.isdir(d) or cfg in DROP:
            continue
        for seed in sorted(os.listdir(d)):
            p = os.path.join(d, seed, "entity_level.csv")
            if os.path.isfile(p):
                with open(p, newline="", encoding="utf-8-sig") as f:
                    for r in csv.DictReader(f):
                        data[cfg][seed].append(r)
    return data


def aggregate(data):
    out = []
    for cfg, seeds in data.items():
        per = []
        for seed, rows in seeds.items():
            auc = [float(r["auc_roc"]) for r in rows if r["auc_roc"] not in ("", "nan")]
            f1 = [float(r["event_f1"]) for r in rows if r["event_f1"] not in ("", "nan")]
            if not auc:
                continue
            per.append((sum(auc) / len(auc), sum(f1) / len(f1) if f1 else float("nan"),
                        float(rows[0]["params"]), int(float(rows[0]["hidden"])),
                        int(float(rows[0]["layers"]))))
        if not per:
            continue
        params, hidden, layers = per[0][2], per[0][3], per[0][4]
        n = len(per)
        aucs = [p[0] for p in per]
        f1s = [p[1] for p in per]
        sd = lambda xs: math.sqrt(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
        out.append((params, hidden, layers, n, sum(aucs) / n, sd(aucs), sum(f1s) / n, sd(f1s)))
    return sorted(out, key=lambda r: r[0])


def main():
    setup_font()
    rows = aggregate(load())
    for r in rows:
        print("%7d h%-3d L%d n=%d auc=%.4f+-%.4f ef1=%.4f+-%.4f" % r)

    x = [r[0] for r in rows]
    am, asd = [r[4] for r in rows], [r[5] for r in rows]
    fm, fsd = [r[6] for r in rows], [r[7] for r in rows]
    peak = max(range(len(am)), key=lambda i: am[i])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 6.6), sharex=True,
                                   gridspec_kw={"height_ratios": [3.1, 1.9], "hspace": 0.09})
    C1, C2, CG = "#1f4e79", "#b45309", "#2e7d32"

    # --- 上栏 AUC ---
    ax1.fill_between(x, [m - s for m, s in zip(am, asd)], [m + s for m, s in zip(am, asd)],
                     color=C1, alpha=0.18, lw=0)
    ax1.plot(x, am, "-o", color=C1, ms=5, lw=1.7, mfc="white", mec=C1, mew=1.1, zorder=3)
    ax1.axvspan(1611, 4739, color=CG, alpha=0.10, lw=0, zorder=0)

    span = max(am) - min(am)
    ax1.set_ylim(min(am) - span * 0.30, max(am) + span * 0.34)
    ax1.set_ylabel("AUC-ROC", fontsize=10)
    ax1.grid(True, ls=":", lw=0.7, alpha=0.6)

    ax1.annotate("上升段 +0.075\n(134→4 739)", xy=(600, 0.6955), fontsize=8, color="#555555",
                 ha="center")
    ax1.annotate("平台段 +0.0012\n(4 739→55 763)", xy=(9500, 0.7185), fontsize=8, color=CG,
                 ha="center")
    ax1.annotate("峰值 %.4f" % am[peak], xy=(x[peak], am[peak]),
                 xytext=(0, 14), textcoords="offset points", fontsize=7.5, color=C1, ha="center",
                 arrowprops=dict(arrowstyle="-", color=C1, lw=0.6))
    ax1.annotate("饱和后回落 −0.010\n(55 763→472 979)", xy=(175000, 0.7285), fontsize=8,
                 color="#b33a3a", ha="center")
    ax1.annotate("饱和带\n1611–4739", xy=(2650, min(am) - span * 0.02), fontsize=7.5,
                 color=CG, ha="center", va="top")

    # --- 下栏 事件 F1 ---
    ax2.fill_between(x, [m - s for m, s in zip(fm, fsd)], [m + s for m, s in zip(fm, fsd)],
                     color=C2, alpha=0.18, lw=0)
    ax2.plot(x, fm, "-s", color=C2, ms=4.5, lw=1.7, mfc="white", mec=C2, mew=1.1, zorder=3)
    ax2.set_ylabel("事件级 F1", fontsize=10)
    ax2.set_xlabel("参数量（对数坐标）", fontsize=10)
    ax2.set_xscale("log")
    ax2.grid(True, ls=":", lw=0.7, alpha=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["{:,}".format(v).replace(",", " ") for v in x], fontsize=7.5, rotation=25)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%d" % v))
    ax2.set_xlim(x[0] * 0.74, x[-1] * 1.35)
    ax2.set_ylim(min(m - s for m, s in zip(fm, fsd)) - 0.03,
                 max(m + s for m, s in zip(fm, fsd)) + 0.03)
    ax2.annotate("加容量后事件 F1 同步下降：0.362 → 0.321", xy=(320, 0.394), fontsize=7.8,
                 color="#b33a3a", ha="left", va="top")

    fig.suptitle("ASD 全量容量扫描（12 台实体，9 档 × 3 种子，误差带为种子标准差）",
                 fontsize=10.5, y=0.965)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
