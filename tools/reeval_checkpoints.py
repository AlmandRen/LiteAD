"""离线重算：用已有检查点重新打分与评估，不重新训练。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from litead.config import load_config  # noqa: E402
from litead.models.distill import MODE_DUAL, MODE_NODISTILL, MODE_TEACHER, MODE_LABELS  # noqa: E402
from litead.models.lstm_ae import load_checkpoint  # noqa: E402
from litead.data import available_entities, load_entity  # noqa: E402
from litead.pipeline import (  # noqa: E402
    ALERT_COLUMNS, DETECTION_COLUMNS, DETECTION_METRICS, TrainedModel,
    aggregate, build_bundle, calibrate_threshold, evaluate_mode,
    region_scores, resolve_threshold, score_entity,
)
from litead.utils import (  # noqa: E402
    coerce_numeric, ensure_dir, get_logger, read_csv, save_json, write_csv,
    write_csv_merged,
)

MODES = ((MODE_TEACHER, 128, 2), (MODE_NODISTILL, 32, 1), (MODE_DUAL, 32, 1))


def _flush(out: Path, det_rows: list, alert_rows: list, stats_rows: list,
           retries: int = 6) -> None:
    """每台机器跑完就落盘，避免进程被内存回收时丢掉全部进度。

    Windows 上杀毒/索引服务偶尔会短暂锁住 CSV，命中 PermissionError 时
    重试几秒即可；重试仍失败才向上抛。
    """
    import time

    for attempt in range(retries):
        try:
            if det_rows:
                write_csv_merged(out / "entity_level.csv", det_rows, DETECTION_COLUMNS,
                                 key_fields=("dataset", "method", "entity", "seed"))
                numeric = coerce_numeric(read_csv(out / "entity_level.csv"))
                write_csv(out / "detection.csv",
                          aggregate(numeric, ("dataset", "method"), DETECTION_METRICS))
            if alert_rows:
                write_csv_merged(out / "alert_quality_entity.csv", alert_rows, ALERT_COLUMNS,
                                 key_fields=("dataset", "method", "stage", "entity", "seed"))
                alert_num = coerce_numeric(read_csv(out / "alert_quality_entity.csv"))
                write_csv(out / "alert_quality.csv", aggregate(
                    alert_num, ("dataset", "method", "stage"),
                    ("AP", "AR", "CR", "FARR", "MTTD_s", "daily_alarms",
                     "output_alerts", "raw_points"),
                ))
            if stats_rows:
                write_csv_merged(out / "dataset_stats.csv", stats_rows,
                                 key_fields=("dataset", "entity", "seed"))
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            print(f"[落盘重试 {attempt + 1}/{retries}] 文件被占用，等待后重写", flush=True)
            time.sleep(1.5 * (attempt + 1))


def main() -> int:
    import torch
    torch.set_num_threads(2)  # 单进程低内存运行
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CODE_ROOT / "configs" / "smd.yaml"))
    ap.add_argument("--out", default=str(CODE_ROOT / "results_v2_offline"))
    ap.add_argument("--entities", default="", help="逗号分隔；默认全部 28 台")
    ap.add_argument("--no-resume", action="store_true",
                    help="不跳过已完成实体（默认跳过 entity_level.csv 中已有 3 行的实体）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    entities = [x.strip() for x in args.entities.split(",") if x.strip()] or None
    get_logger("reeval", level=30)
    out = ensure_dir(Path(args.out))
    names = entities or available_entities(cfg)

    # 断点续跑：已有 3 个模式行的实体直接跳过
    done = set()
    prev_path = out / "entity_level.csv"
    if not args.no_resume and prev_path.exists():
        counts: dict[str, int] = {}
        for row in read_csv(prev_path):
            counts[str(row.get("entity"))] = counts.get(str(row.get("entity")), 0) + 1
        done = {e for e, c in counts.items() if c >= len(MODES)}
    if done:
        print(f"[续跑] 已完成 {len(done)} 台，跳过：{sorted(done)}", flush=True)

    det_rows, alert_rows, stats_rows, score_store = [], [], [], {}
    for name in names:
        if name in done:
            continue
        data = load_entity(cfg, name)  # 一次只加载一台，降低内存
        bundle = build_bundle(cfg, data, logger=None)
        stats = {**bundle.summary(), "seed": int(cfg.train.seed)}
        stats_rows.append(stats)
        for mode, hidden, layers in MODES:
            ckpt = cfg.paths.ckpt_dir / f"{bundle.entity}_{mode}.pt"
            if not ckpt.exists():
                print(f"[跳过] {ckpt} 不存在")
                continue
            model, _ = load_checkpoint(ckpt)
            thr, ref = calibrate_threshold(cfg, model, bundle)
            pack = score_entity(cfg, model, bundle, fusion=ref.get("fusion"))
            thr = resolve_threshold(
                thr, ref["val_scores"], region_scores(bundle, pack["scores"]),
                cfg, bundle.entity, MODE_LABELS[mode],
            )
            info = TrainedModel(mode=mode, model=model, hidden=hidden, layers=layers)
            res = evaluate_mode(cfg, bundle, info, thr, pack, with_efficiency=False)
            det_rows.append(res["detection"])
            alert_rows.extend(res["alerts"])
            score_store[f"{bundle.entity}|{mode}|{cfg.train.seed}"] = res["scores"]["scores_region"]
            d = res["detection"]
            print(f"[{bundle.entity}] {MODE_LABELS[mode]} "
                  f"pt={d['point_f1']:.3f} pa={d['point_f1_adjust']:.3f} "
                  f"ev={d['event_f1']:.3f} auc={d['auc_roc']:.3f}", flush=True)
        _flush(out, det_rows, alert_rows, stats_rows)
        print(f"[{name}] 已落盘", flush=True)

    _flush(out, det_rows, alert_rows, stats_rows)
    score_dir = ensure_dir(out / "scores")
    np.savez_compressed(score_dir / "smd_scores.npz", **score_store)
    save_json(score_dir / "smd_meta.json", {
        "dataset": str(cfg.data.dataset),
        "threshold_rule": str(cfg.pot.threshold_rule),
        "test_quantile": float(cfg.pot.test_quantile),
        "fusion": bool(cfg.score.fusion),
        "peak_weight": float(cfg.score.peak_weight),
        "entities": names,
    })
    print(f"done -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
