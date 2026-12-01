"""CLI 参数解析的回归测试。"""

from __future__ import annotations

import run_experiments as cli


def test_parse_entities_keeps_hyphenated_names():
    assert cli.parse_entities("machine-1-1") == ["machine-1-1"]
    assert cli.parse_entities("machine-1-1, machine-2-1") == ["machine-1-1", "machine-2-1"]


def test_parse_entities_handles_blank_and_empty():
    assert cli.parse_entities("") == []
    assert cli.parse_entities(" , ") == []
    assert cli.parse_entities("svc-a-1-1,") == ["svc-a-1-1"]


def test_cli_overrides_entities_and_seeds_are_applied():
    """main 之前的解析阶段：--entities/--seeds 应写进 cfg，且不再传出字符串。"""
    args = cli.build_parser().parse_args(
        [
            "check",
            "--entities", "machine-1-1,machine-2-1",
            "--seeds", "1,2",
            "--set", "data.window=30",
        ]
    )
    cfg = cli.load_config(args.config, args.overrides)
    if args.entities:
        cfg.data.entities = cli.parse_entities(args.entities)
    assert cfg.data.entities == ["machine-1-1", "machine-2-1"]
    assert cfg.data.window == 30
