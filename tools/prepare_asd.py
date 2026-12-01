"""数据准备：将 InterFusion 的 ASD 数据整理为 LiteAD 实体布局。"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
SRC = CODE_ROOT / "data" / "asd_raw"
DST = CODE_ROOT / "data" / "asd_entity"
N_SERVERS = 12
N_FEATURES = 19


def load_pkl(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    return np.asarray(obj)


def main() -> int:
    header = [f"metric_{i}" for i in range(N_FEATURES)]
    total_pos = total_n = 0
    ok_servers = []

    for i in range(1, N_SERVERS + 1):
        name = f"omi-{i}"
        paths = {
            "train": SRC / f"{name}_train.pkl",
            "test": SRC / f"{name}_test.pkl",
            "test_label": SRC / f"{name}_test_label.pkl",
        }
        # 下载完整性核对：pkl 太小视为 429/404 占位内容
        missing = [k for k, p in paths.items() if not p.exists() or p.stat().st_size < 1000]
        if missing:
            print(f"[跳过] {name}：缺少或占位文件 {missing}，请先补全下载。")
            continue

        try:
            train = load_pkl(paths["train"])
            test = load_pkl(paths["test"])
            label = load_pkl(paths["test_label"]).reshape(-1)
        except Exception as exc:
            print(f"[跳过] {name}：pkl 读取失败 {exc}")
            continue

        if train.ndim != 2 or train.shape[1] != N_FEATURES:
            print(f"[跳过] {name}：train 形状 {train.shape} 异常，期望 (*, {N_FEATURES})")
            continue
        if test.ndim != 2 or test.shape[1] != N_FEATURES:
            print(f"[跳过] {name}：test 形状 {test.shape} 异常，期望 (*, {N_FEATURES})")
            continue
        if label.shape[0] != test.shape[0]:
            print(f"[跳过] {name}：标签数 {label.shape[0]} 与测试行数 {test.shape[0]} 不一致")
            continue

        # 训练段尾部 10% 切正常验证集
        n_val = max(1, int(round(train.shape[0] * 0.1)))
        n_val = min(n_val, max(1, train.shape[0] // 5))
        tr, va = train[:-n_val], train[-n_val:]

        out_dir = DST / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, mat in (("train.csv", tr), ("test.csv", test), ("val.csv", va)):
            with (out_dir / fname).open("w", encoding="utf-8", newline="") as fout:
                # 用 csv 模块写出，避免 numpy.savetxt 的科学计数法
                import csv
                w = csv.writer(fout)
                w.writerow(header)
                for row in mat:
                    w.writerow([f"{float(x):.6f}" for x in row])

        lab = (label > 0.5).astype(int)
        with (out_dir / "test_label.csv").open("w", encoding="utf-8", newline="") as fout:
            for v in lab:
                fout.write(f"{int(v)}\n")

        n_pos = int(lab.sum())
        total_pos += n_pos
        total_n += lab.shape[0]
        ok_servers.append(name)
        print(f"[写出] {out_dir}  train={tr.shape[0]} val={va.shape[0]} "
              f"test={test.shape[0]} 异常={n_pos}/{lab.shape[0]}={n_pos/lab.shape[0]:.4%}")

    if not ok_servers:
        print("[错误] 没有任何服务器转换成功，请先补全 ASD pkl 下载。")
        return 2

    print(f"\n[完成] 共 {len(ok_servers)} 台服务器：{', '.join(ok_servers)}")
    print(f"[异常比例] 合计 {total_pos}/{total_n} = {total_pos/total_n:.4%}")
    if total_pos / total_n > 0.04:
        print("[提示] ASD 标注异常比例高于 4% 告警预算（q0.96）；容量扫描只比较相对 "
              "AUC/F1，配置间口径一致，论文中如实说明。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
