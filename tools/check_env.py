#!/usr/bin/env python
"""环境自检：检查依赖、数据路径与实体数量。"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import sys
from pathlib import Path
from typing import List, Optional

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from litead.config import load_config  # noqa: E402


PACKAGES = (
    ("numpy", True), ("scipy", True), ("sklearn", True), ("torch", True),
    ("yaml", True), ("matplotlib", False), ("onnx", False), ("onnxruntime", False),
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LiteAD 环境自检")
    parser.add_argument("--config", default=str(CODE_ROOT / "configs" / "base.yaml"))
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    print("=" * 70)
    print(f"Python     : {sys.version.split()[0]}  ({sys.executable})")
    print(f"平台       : {platform.platform()}")
    print(f"CPU 线程   : {cfg.train.num_threads}（论文 4 核）")
    print("-" * 70)

    missing_required: List[str] = []
    for mod, required in PACKAGES:
        found = importlib.util.find_spec(mod) is not None
        mark = "OK" if found else ("缺失" if required else "未安装")
        if required and not found:
            missing_required.append(mod)
        print(f"{mod:<12}: {mark}")
        if mod == "torch" and found:
            import torch

            print(f"  torch     : {torch.__version__}  cuda={torch.cuda.is_available()}")
        if mod == "onnxruntime" and found:
            import onnxruntime

            print(f"  onnxruntime: {onnxruntime.__version__}")

    print("-" * 70)
    smd_root = Path(cfg.paths.smd_root)
    syn_root = cfg.paths.resolve(cfg.paths.synthetic_root)
    res_dir = cfg.paths.results_dir
    print(f"SMD 根目录 : {smd_root}（存在={smd_root.exists()}）")
    print(f"合成数据   : {syn_root}（存在={syn_root.exists()}）")
    print(f"结果目录   : {res_dir}")
    print("-" * 70)

    from litead.data import available_entities

    for dataset in ("smd", "prometheus", "synthetic"):
        cfg.data.dataset = dataset
        try:
            names = available_entities(cfg)
            print(f"{dataset:<11}: {len(names)} 个实体  {names[:3]}{' ...' if len(names) > 3 else ''}")
        except Exception as exc:
            print(f"{dataset:<11}: 不可用（{exc}）")

    print("=" * 70)
    if missing_required:
        print(f"[提示] 缺少必需依赖：{missing_required}")
        print("      pip install -r requirements.txt")
        return 1
    print("环境就绪。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
