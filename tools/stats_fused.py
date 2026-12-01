"""统计：对融合评分结果做配对检验并输出 Markdown 表。"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CODE_ROOT = Path(__file__).resolve().parent.parent
PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else CODE_ROOT / "results" / "fused_28.csv"
MODES = {"teacher": "教师", "student_nodistill": "学生无蒸馏", "student_dual": "LiteAD"}
METRICS = [("auc_roc", "AUC-ROC"), ("auc_pr", "AUC-PR"),
           ("point_f1", "点级F1"), ("point_f1_adjust", "PA-F1"),
           ("event_f1", "事件F1")]


def load() -> list[dict]:
    with open(PATH, "r", newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("auc_roc", "auc_pr", "point_f1", "point_f1_adjust",
                  "event_f1", "pred_rate", "tau"):
            try:
                r[k] = float(r[k])
            except (KeyError, ValueError):
                r[k] = float("nan")
    return rows


def paired(x: list[float], y: list[float]) -> dict:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    d = x[ok] - y[ok]
    n = d.size
    if n < 3:
        return {"n": n, "diff": float("nan"), "p_t": float("nan"),
                "p_w": float("nan"), "dz": float("nan"), "w": 0, "l": 0}
    t, p_t = stats.ttest_rel(x[ok], y[ok])
    try:
        _, p_w = stats.wilcoxon(x[ok], y[ok])
    except Exception:
        p_w = float("nan")
    sd = float(np.std(d, ddof=1))
    dz = float(d.mean() / sd) if sd > 0 else float("nan")
    return {"n": n, "diff": float(d.mean()), "p_t": float(p_t),
            "p_w": float(p_w), "dz": dz,
            "w": int((d > 0).sum()), "l": int((d < 0).sum())}


def boot_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    rows = load()
    print(f"# 融合评分统计（{PATH.name}）\n")
    for rule in ("q96", "oracle"):
        print(f"\n## 阈值口径：{rule}\n")
        print("| 方法 | " + " | ".join(name for _, name in METRICS) + " |")
        print("|---|" + "---:|" * len(METRICS))
        table = {}
        for mode, label in MODES.items():
            sub = {r["entity"]: r for r in rows if r["mode"] == mode and r["rule"] == rule}
            table[mode] = sub
            cells = []
            for key, _ in METRICS:
                vals = np.array([v[key] for v in sub.values()], float)
                lo, hi = boot_ci(vals)
                cells.append(f"{np.nanmean(vals):.4f} [{lo:.4f}, {hi:.4f}]")
            print(f"| {label} | " + " | ".join(cells) + " |")

        print("\n**逐实体配对检验**\n")
        print("| 对比 | 指标 | 均值差 | 95%CI | t 检验 p | Wilcoxon p | Cohen dz | 赢/输 |")
        print("|---|---|---:|---|---:|---:|---:|---:|")
        ents = sorted(set(table["student_dual"]) & set(table["student_nodistill"])
                      & set(table["teacher"]))
        for a, b in (("student_dual", "student_nodistill"),
                     ("student_dual", "teacher"),
                     ("student_nodistill", "teacher")):
            for key, name in METRICS:
                x = [table[a][e][key] for e in ents]
                y = [table[b][e][key] for e in ents]
                st = paired(x, y)
                d = np.array(x) - np.array(y)
                lo, hi = boot_ci(d)
                print(f"| {MODES[a]} - {MODES[b]} | {name} | {st['diff']:+.4f} | "
                      f"[{lo:+.4f}, {hi:+.4f}] | {st['p_t']:.4f} | {st['p_w']:.4f} | "
                      f"{st['dz']:+.3f} | {st['w']}/{st['l']} |")


if __name__ == "__main__":
    main()
