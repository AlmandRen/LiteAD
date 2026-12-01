"""28 台多尺度融合评分评估：窗口平均与窗口峰值两种口径。"""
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
TMAX_DIR = CODE_ROOT / "outputs" / "residuals_tmax"
ENTITIES = sorted({p.name.split("__")[0] for p in RES_DIR.glob("*.npz")})
MODES = ["teacher", "student_nodistill", "student_dual"]
FIELDS = [
    "entity", "mode", "rule", "tau", "point_f1", "point_f1_adjust",
    "event_f1", "event_precision", "event_recall", "auc_roc", "auc_pr",
    "pred_rate",
]


def rz_ref(s: np.ndarray, ref: np.ndarray) -> np.ndarray:
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med))) * 1.4826
    return (np.asarray(s, dtype=float) - med) / max(mad, 1e-9)


def fused_scores(entity: str, mode: str, peak_key: str = "tmax1") -> tuple[np.ndarray, np.ndarray]:
    p = load_pack(entity, mode)
    vwin, twin = score_variant(p, "mean", "mean")
    d = np.load(TMAX_DIR / f"{entity}__{mode}.npz")
    vpeak = d[f"val_{peak_key}"].astype(float).mean(axis=1)
    tpeak = d[f"test_{peak_key}"].astype(float).mean(axis=1)
    v = rz_ref(vwin, vwin) + rz_ref(vpeak, vpeak)
    t = rz_ref(twin, vwin) + rz_ref(tpeak, vpeak)
    return v, t


def fast_metrics(y: np.ndarray, s: np.ndarray, tau: float, gt=None) -> dict:
    flags = s > tau
    pm = point_metrics(y, flags)
    adj = point_metrics(y, point_adjust(y, flags))
    if gt is None:
        gt = flags_to_events(y)
    em = event_metrics(gt, flags_to_events(flags), delta=1, matching="set")
    return {
        "point_f1": pm["point_f1"], "point_f1_adjust": adj["point_f1"],
        "event_f1": em["event_f1"], "event_precision": em["event_precision"],
        "event_recall": em["event_recall"], "pred_rate": float(flags.mean()),
    }


def oracle(y: np.ndarray, s: np.ndarray, gt) -> dict:
    qs = np.unique(np.quantile(s, np.linspace(0.55, 0.999, 120)))
    best = {"oracle_point_f1": -1.0, "oracle_event_f1": -1.0}
    for tau in qs:
        m = fast_metrics(y, s, float(tau), gt)
        best["oracle_point_f1"] = max(best["oracle_point_f1"], m["point_f1"])
        best["oracle_event_f1"] = max(best["oracle_event_f1"], m["event_f1"])
    return best


def main() -> None:
    rows = []
    for ent in ENTITIES:
        for mode in MODES:
            p = load_pack(ent, mode)
            y = p["labels"].astype(int)
            gt = flags_to_events(y)
            val, test = fused_scores(ent, mode, "tmax1")
            auc_r = auc_roc(y, test)
            auc_p = auc_pr(y, test)
            tau_val = pot_val(val, init_quantile=0.95, q=0.001)
            rules = {
                "q90": float(np.quantile(test, 0.90)),
                "q95": float(np.quantile(test, 0.95)),
                "q96": float(np.quantile(test, 0.96)),
                "pot_val": tau_val,
            }
            for name, tau in rules.items():
                m = fast_metrics(y, test, tau, gt)
                rows.append({"entity": ent, "mode": mode, "rule": name,
                             "tau": tau, "auc_roc": auc_r, "auc_pr": auc_p, **m})
            o = oracle(y, test, gt)
            rows.append({"entity": ent, "mode": mode, "rule": "oracle",
                         "tau": np.nan, "auc_roc": auc_r, "auc_pr": auc_p,
                         "point_f1": o["oracle_point_f1"], "point_f1_adjust": np.nan,
                         "event_f1": o["oracle_event_f1"], "event_precision": np.nan,
                         "event_recall": np.nan, "pred_rate": np.nan})
        print(f"[{ent}] done", flush=True)

    out = CODE_ROOT / "results" / "fused_28.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print("saved", out)

    keys = ["point_f1", "point_f1_adjust", "event_f1", "auc_roc", "auc_pr", "pred_rate"]
    for mode in MODES:
        print(f"\n===== {mode} =====")
        sub = [r for r in rows if r["mode"] == mode]
        by_rule = defaultdict(list)
        for r in sub:
            by_rule[r["rule"]].append(r)
        print("rule".ljust(14) + "".join(k.rjust(12) for k in keys))
        for rule, group in by_rule.items():
            vals = [np.nanmean([r[k] for r in group]) for k in keys]
            print(rule.ljust(14) + "".join(f"{v:12.4f}" for v in vals))


if __name__ == "__main__":
    main()
