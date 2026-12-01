"""汇总：阈值口径、平滑窗口、配对检验与预算相关性。"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = CODE_ROOT / "results" / "protocol_28.csv"
MODES = {"teacher": "教师", "student_nodistill": "学生无蒸馏", "student_dual": "LiteAD"}
METRICS = ["point_f1", "point_f1_adjust", "event_f1", "auc_roc", "auc_pr",
           "event_precision", "event_recall", "pred_rate"]


def load() -> list[dict]:
    with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("smooth",):
            r[k] = int(r[k])
        for k in METRICS + ["tau", "p_rate"]:
            try:
                r[k] = float(r[k])
            except (KeyError, TypeError, ValueError):
                r[k] = float("nan")
    return rows


def mean(vals):
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def paired(a: list[float], b: list[float]) -> dict:
    x = np.asarray(a, float)
    y = np.asarray(b, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    d = x - y
    n = d.size
    if n < 3:
        return {"n": n, "mean_diff": float("nan"), "t": float("nan"),
                "p_t": float("nan"), "p_wilcoxon": float("nan"),
                "cohen_dz": float("nan"), "wins": 0, "losses": 0}
    from scipy import stats
    t, p_t = stats.ttest_rel(x, y)
    try:
        _, p_w = stats.wilcoxon(x, y)
    except Exception:
        p_w = float("nan")
    sd = np.std(d, ddof=1)
    dz = float(d.mean() / sd) if sd > 0 else float("nan")
    return {"n": n, "mean_diff": float(d.mean()), "t": float(t),
            "p_t": float(p_t), "p_wilcoxon": float(p_w),
            "cohen_dz": dz, "wins": int((d > 0).sum()),
            "losses": int((d < 0).sum())}


def main() -> None:
    rows = load()
    print(f"rows={len(rows)}")

    for smooth in (1, 61, 121):
        print(f"\n===== 平滑窗口 H={smooth} =====")
        for mode in ("teacher", "student_nodistill", "student_dual"):
            sub = [r for r in rows if r["smooth"] == smooth and r["mode"] == mode]
            print(f"-- {MODES[mode]}")
            print("rule".ljust(14) + "".join(k.rjust(11) for k in METRICS))
            by_rule = defaultdict(list)
            for r in sub:
                by_rule[r["rule"]].append(r)
            for rule in ("q90", "q95", "q96", "pot_val", "tiered", "oracle"):
                g = by_rule.get(rule, [])
                if not g:
                    continue
                print(rule.ljust(14) + "".join(f"{mean([x[k] for x in g]):11.4f}" for k in METRICS))

    # 配对检验：LiteAD vs 学生，LiteAD vs 教师（阈值无关 AUC + q95 事件 F1）
    print("\n===== 配对检验（28 台，逐实体）=====")
    for smooth in (1, 121):
        for metric in ("auc_roc", "event_f1"):
            for rule in (("q95",) if metric == "event_f1" else ("q95",)):
                pass
            a = {r["entity"]: r for r in rows if r["smooth"] == smooth
                 and r["mode"] == "student_dual" and r["rule"] in ("q95", "oracle")}
            b = {r["entity"]: r for r in rows if r["smooth"] == smooth
                 and r["mode"] == "student_nodistill" and r["rule"] in ("q95", "oracle")}
            c = {r["entity"]: r for r in rows if r["smooth"] == smooth
                 and r["mode"] == "teacher" and r["rule"] in ("q95", "oracle")}
            for rule in ("q95", "oracle"):
                aa = {k: v for k, v in a.items() if v["rule"] == rule}
                bb = {k: v for k, v in b.items() if v["rule"] == rule}
                cc = {k: v for k, v in c.items() if v["rule"] == rule}
                ents = sorted(set(aa) & set(bb) & set(cc))
                if not ents:
                    continue
                for metric in ("auc_roc", "event_f1", "point_f1", "point_f1_adjust"):
                    print(f"  H={smooth} rule={rule} metric={metric}: "
                          f"LiteAD-学生 {paired([aa[e][metric] for e in ents], [bb[e][metric] for e in ents])}")
                    print(f"  H={smooth} rule={rule} metric={metric}: "
                          f"LiteAD-教师 {paired([aa[e][metric] for e in ents], [cc[e][metric] for e in ents])}")

    # 预算估计：p 与真实异常比例的相关性
    print("\n===== p=mean(s_test>τ_val) 与真实异常比例 =====")
    sub = [r for r in rows if r["smooth"] == 1 and r["mode"] == "student_dual" and r["rule"] == "tiered"]
    ratios = {}
    for r in sub:
        ratios[r["entity"]] = r["p_rate"]
    # 真实比例从 labels 重新算
    from tools.analyze_scores import load_pack
    x, y = [], []
    for ent in sorted(ratios):
        p = load_pack(ent, "student_dual")
        x.append(ratios[ent])
        y.append(float(np.mean(p["labels"])))
    from scipy import stats
    print("  pearson", stats.pearsonr(x, y))
    print("  spearman", stats.spearmanr(x, y))
    for ent, pv, tv in sorted(zip(sorted(ratios), x, y), key=lambda z: -z[1]):
        print(f"  {ent:14s} p={pv:.3f} true={tv:.3f} tier={next(r['tier'] for r in sub if r['entity']==ent)}")


if __name__ == "__main__":
    main()
