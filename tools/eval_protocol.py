"""28 台离线评估：比较打分平滑与阈值口径，输出逐机明细。"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from litead.eval.detection_metrics import (  # noqa: E402
    auc_pr, auc_roc, event_metrics, flags_to_events, point_adjust, point_metrics,
)
from tools.analyze_scores import load_pack, score_variant, pot_val  # noqa: E402

RES_DIR = CODE_ROOT / "outputs" / "residuals"
ENTITIES = sorted({p.name.split("__")[0] for p in RES_DIR.glob("*.npz")})
MODES = ["teacher", "student_nodistill", "student_dual"]
FIELDS = [
    "entity", "mode", "smooth", "rule", "tau", "tier", "p_rate",
    "point_f1", "point_f1_adjust", "event_f1", "event_precision",
    "event_recall", "auc_roc", "auc_pr", "pred_rate",
]


def causal_ma(s: np.ndarray, w: int) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    if w <= 1:
        return s
    c = np.cumsum(np.concatenate([[0.0], s]))
    out = np.empty_like(s)
    for i in range(s.size):
        a = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[a]) / (i + 1 - a)
    return out


def fast_metrics(y: np.ndarray, s: np.ndarray, tau: float,
                 gt_events=None) -> dict:
    flags = s > tau
    pm = point_metrics(y, flags)
    adj = point_adjust(y, flags)
    adjm = point_metrics(y, adj)
    if gt_events is None:
        gt_events = flags_to_events(y)
    pe = flags_to_events(flags)
    em = event_metrics(gt_events, pe, delta=1, matching="set")
    return {
        "point_f1": pm["point_f1"],
        "point_f1_adjust": adjm["point_f1"],
        "event_f1": em["event_f1"],
        "event_precision": em["event_precision"],
        "event_recall": em["event_recall"],
        "pred_rate": float(np.mean(flags)),
    }


def tiered_tau(val_scores: np.ndarray, test_scores: np.ndarray,
               init_quantile=0.95, q=0.001) -> tuple[float, str, float]:
    tau = pot_val(val_scores, init_quantile=init_quantile, q=q)
    p = float(np.mean(test_scores > tau))
    if p > 0.50:
        return float(np.quantile(test_scores, 0.85)), "q85", p
    if p > 0.10:
        return float(np.quantile(test_scores, 0.90)), "q90", p
    if p < 0.04:
        return float(np.quantile(test_scores, 0.96)), "q96", p
    return tau, "pot_val", p


def oracle_scan(y: np.ndarray, s: np.ndarray, n_steps: int = 120) -> dict:
    """测试标签扫描阈值，仅作 oracle 上界；返回两种口径的最优值。"""
    gt = flags_to_events(y)
    qs = np.unique(np.quantile(s, np.linspace(0.55, 0.999, n_steps)))
    best = {"oracle_point_f1": (-1.0, np.nan), "oracle_event_f1": (-1.0, np.nan)}
    for tau in qs:
        m = fast_metrics(y, s, float(tau), gt_events=gt)
        if m["point_f1"] > best["oracle_point_f1"][0]:
            best["oracle_point_f1"] = (m["point_f1"], float(tau))
        if m["event_f1"] > best["oracle_event_f1"][0]:
            best["oracle_event_f1"] = (m["event_f1"], float(tau))
    return {
        "oracle_point_f1": best["oracle_point_f1"][0],
        "oracle_point_tau": best["oracle_point_f1"][1],
        "oracle_event_f1": best["oracle_event_f1"][0],
        "oracle_event_tau": best["oracle_event_f1"][1],
    }


def main() -> None:
    rows = []
    for ent in ENTITIES:
        for mode in MODES:
            p = load_pack(ent, mode)
            y = p["labels"].astype(int)
            gt = flags_to_events(y)
            val_raw, test_raw = score_variant(p, "mean", "mean")
            for w in (1, 61, 121):
                val = causal_ma(val_raw, w)
                test = causal_ma(test_raw, w)
                auc_roc_v = auc_roc(y, test)
                auc_pr_v = auc_pr(y, test)
                tau_val = pot_val(val, init_quantile=0.95, q=0.001)
                tau_tier, tier, p_rate = tiered_tau(val, test)
                rules = (
                    ("q90", float(np.quantile(test, 0.90))),
                    ("q95", float(np.quantile(test, 0.95))),
                    ("q96", float(np.quantile(test, 0.96))),
                    ("pot_val", tau_val),
                    ("tiered", tau_tier),
                )
                for name, tau in rules:
                    m = fast_metrics(y, test, tau, gt_events=gt)
                    rows.append({"entity": ent, "mode": mode, "smooth": w,
                                 "rule": name, "tau": tau, "tier": tier,
                                 "p_rate": p_rate, "auc_roc": auc_roc_v,
                                 "auc_pr": auc_pr_v, **m})
                o = oracle_scan(y, test)
                rows.append({"entity": ent, "mode": mode, "smooth": w,
                             "rule": "oracle", "tau": o["oracle_point_tau"],
                             "tier": "", "p_rate": np.nan,
                             "auc_roc": auc_roc_v, "auc_pr": auc_pr_v,
                             "point_f1": o["oracle_point_f1"],
                             "point_f1_adjust": np.nan,
                             "event_f1": o["oracle_event_f1"],
                             "event_precision": np.nan, "event_recall": np.nan,
                             "pred_rate": np.nan})
            print(f"[{ent}] done", flush=True)

    out = CODE_ROOT / "results" / "protocol_28.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print("saved", out)

    keys = ["point_f1", "point_f1_adjust", "event_f1", "auc_roc", "auc_pr", "pred_rate"]
    for smooth in (1, 61, 121):
        print(f"\n===== smooth={smooth} (student_dual) =====")
        sub = [r for r in rows if r["smooth"] == smooth and r["mode"] == "student_dual"]
        by_rule = defaultdict(list)
        for r in sub:
            by_rule[r["rule"]].append(r)
        print("rule".ljust(14) + "".join(k.rjust(12) for k in keys))
        for rule, group in by_rule.items():
            vals = [np.nanmean([r[k] for r in group]) for k in keys]
            print(rule.ljust(14) + "".join(f"{v:12.4f}" for v in vals))


if __name__ == "__main__":
    main()
