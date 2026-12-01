# -*- coding: utf-8 -*-
"""绘图：SMD 与 ASD 容量曲线的三联对比。"""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

BASE = r"D:\论文\LiteAD_论文\代码"
OUT_PNG = os.path.join(BASE, "figures", "对比_SMD_vs_ASD.png")
OUT_PDF = os.path.join(BASE, "figures", "对比_SMD_vs_ASD.pdf")


def setup_font():
    for name in ("Microsoft YaHei", "SimHei", "DengXian"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return


def load(ds):
    root = os.path.join(BASE, "results_sat_" + ds)
    data = defaultdict(lambda: defaultdict(list))
    for cfg in sorted(os.listdir(root)):
        d = os.path.join(root, cfg)
        if not os.path.isdir(d) or cfg == "deliverables":
            continue
        for seed in sorted(os.listdir(d)):
            p = os.path.join(d, seed, "entity_level.csv")
            if os.path.isfile(p):
                with open(p, newline="", encoding="utf-8-sig") as f:
                    for r in csv.DictReader(f):
                        data[cfg][seed].append(r)
    return data


def agg(data):
    out = []
    for cfg, seeds in data.items():
        per = []
        for seed, rows in seeds.items():
            auc = [float(r["auc_roc"]) for r in rows if r["auc_roc"] not in ("", "nan")]
            f1 = [float(r["event_f1"]) for r in rows if r["event_f1"] not in ("", "nan")]
            if not auc:
                continue
            per.append((sum(auc) / len(auc), sum(f1) / len(f1) if f1 else float("nan"),
                        float(rows[0]["params"])))
        if not per:
            continue
        n = len(per)
        aucs = [p[0] for p in per]
        f1s = [p[1] for p in per]
        sd = lambda xs: math.sqrt(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
        out.append((per[0][2], n, sum(aucs) / n, sd(aucs), sum(f1s) / n, sd(f1s)))
    return sorted(out, key=lambda r: r[0])


def draw_own(ax, rows, color, marker, title, note):
    x = [r[0] for r in rows]
    m = [r[2] for r in rows]
    s = [r[3] for r in rows]
    ax.fill_between(x, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)],
                    color=color, alpha=0.18, lw=0)
    ax.plot(x, m, "-", marker=marker, color=color, ms=5, lw=1.6, mfc="white",
            mec=color, mew=1.1, zorder=3)
    ax.set_xscale("log")
    ax.grid(True, ls=":", lw=0.7, alpha=0.6)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("参数量（对数坐标）", fontsize=8.5)
    ax.set_ylabel("AUC-ROC", fontsize=8.5)
    ax.tick_params(labelsize=8)
    span = max(m) - min(m)
    ax.set_ylim(min(m) - span * 0.45, max(m) + span * 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels(["%d" % v for v in x], fontsize=7, rotation=30)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%d" % v))
    ax.set_xlim(x[0] * 0.72, x[-1] * 1.35)
    ax.text(0.03, 0.94, note, transform=ax.transAxes, fontsize=7.8, color="#444444",
            va="top", ha="left")


def main():
    setup_font()
    smd, asd = agg(load("smd")), agg(load("asd"))
    C_SMD, C_ASD = "#1f4e79", "#b45309"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.4),
                                        gridspec_kw={"wspace": 0.32, "width_ratios": [1, 1, 1.15]})

    draw_own(ax1, smd, C_SMD, "o", "SMD（28 台）：全程平台",
             "跨度仅 0.0034\n248 参数即达平台")
    draw_own(ax2, asd, C_ASD, "s", "ASD（12 台）：先升、后平、再回落",
             "跨度 0.0753\n拐点 1.6k–4.7k\n4 万参数后回落 −0.010")

    for rows, color, name, marker in ((smd, C_SMD, "SMD", "o"), (asd, C_ASD, "ASD", "s")):
        x = [r[0] for r in rows]
        base = rows[0][2]
        d = [r[2] - base for r in rows]
        s = [r[3] for r in rows]
        ax3.fill_between(x, [di - si for di, si in zip(d, s)], [di + si for di, si in zip(d, s)],
                         color=color, alpha=0.16, lw=0)
        ax3.plot(x, d, "-", marker=marker, color=color, ms=4.5, lw=1.5, mfc="white",
                 mec=color, mew=1, label="%s（跨度 %.4f）" % (name, max(d) - min(d)), zorder=3)
    ax3.axhline(0, color="#999999", lw=0.8, ls="--", zorder=1)
    ax3.set_xscale("log")
    ax3.grid(True, ls=":", lw=0.7, alpha=0.6)
    ax3.set_title("同一刻度下的 ΔAUC（相对最小容量）", fontsize=9.5)
    ax3.set_xlabel("参数量（对数坐标）", fontsize=8.5)
    ax3.set_ylabel("ΔAUC-ROC", fontsize=8.5)
    ax3.tick_params(labelsize=8)
    ax3.legend(loc="upper left", fontsize=8, frameon=False)
    ax3.axvspan(1611, 4739, color=C_ASD, alpha=0.10, lw=0)
    ax3.annotate("ASD 拐点", xy=(2600, 0.058), fontsize=8, color=C_ASD, ha="center")
    ax3.annotate("SMD 全程在 ±0.002 内\n（此处被压成一条线）", xy=(30000, 0.012),
                 fontsize=7.8, color=C_SMD, ha="center")

    fig.suptitle("SMD 与 ASD 容量—判别力对比：前两栏各用自己的刻度，第三栏同一刻度比幅度",
                 fontsize=10.5, y=1.03)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print("saved:", OUT_PNG)


if __name__ == "__main__":
    main()
