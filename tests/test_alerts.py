"""告警降噪单元测试：K-of-L、同源合并、冷却抑制与逐级压缩。"""

import numpy as np

from litead.alerts import AlertPipeline, StreamSpec
from litead.alerts.cooldown import apply_cooldown
from litead.alerts.merge import AlertGroup, CandidateAlert, merge_alerts
from litead.alerts.persistence import k_of_l_flags


def _stream(scores, dims=None, step=60.0, svc="svc-a", inst="svc-a-1"):
    return StreamSpec(
        svc=svc, inst=inst, scores=np.asarray(scores, dtype=float),
        timestamps=np.arange(len(scores)) * step,
        dim_residual=np.asarray(dims) if dims is not None else None,
        step_seconds=step,
    )


# --------------------------------------------------------------------------- #
def test_k_of_l_requires_k_hits_in_window():
    flags = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
    out = k_of_l_flags(flags, K=3, L=5)
    # 前 5 个点里恰好 3 次命中 → 第 5 个点（下标 4）起确认
    assert bool(out[4])
    assert not out[3]           # 下标 3 时窗口内只有 2 次命中
    # 命中停止后，滚出窗口即不再确认
    assert not out[8]


def test_k_of_l_isolated_spike_suppressed():
    flags = np.zeros(50, dtype=bool)
    flags[20] = True
    out = k_of_l_flags(flags, K=3, L=5)
    assert not out.any()


def test_merge_same_source_within_T_m():
    alerts = [
        CandidateAlert(t=0, ts=0.0, svc="a", inst="a-1", family="cpu", dim=0, score=1.0),
        CandidateAlert(t=2, ts=120.0, svc="a", inst="a-1", family="memory", dim=2, score=2.0),
        CandidateAlert(t=3, ts=180.0, svc="a", inst="a-1", family="cpu", dim=1, score=3.0),
    ]
    groups = merge_alerts(alerts, T_m_steps=5)
    assert len(groups) == 1
    assert groups[0].n_raw == 3
    assert groups[0].t_start == 0 and groups[0].t_end == 3


def test_merge_keeps_different_service_separate():
    alerts = [
        CandidateAlert(t=0, ts=0.0, svc="a", inst="a-1", family="cpu", dim=0, score=1.0),
        CandidateAlert(t=1, ts=60.0, svc="b", inst="b-1", family="cpu", dim=0, score=2.0),
    ]
    assert len(merge_alerts(alerts, T_m_steps=10)) == 2


def test_merge_outside_window_separate():
    alerts = [
        CandidateAlert(t=0, ts=0.0, svc="a", inst="a-1", family="cpu", dim=0, score=1.0),
        CandidateAlert(t=20, ts=1200.0, svc="a", inst="a-1", family="cpu", dim=0, score=1.0),
    ]
    assert len(merge_alerts(alerts, T_m_steps=5)) == 2


def test_cooldown_suppresses_repeat_within_window():
    groups = [
        AlertGroup(gid=0, svc="a", insts={"a-1"}, families={"cpu"}, t_start=0, t_end=1, ts_start=0, ts_end=60, n_raw=2, primary_family="cpu"),
        AlertGroup(gid=1, svc="a", insts={"a-1"}, families={"cpu"}, t_start=3, t_end=4, ts_start=180, ts_end=240, n_raw=2, primary_family="cpu"),
        AlertGroup(gid=2, svc="a", insts={"a-1"}, families={"cpu"}, t_start=50, t_end=51, ts_start=3000, ts_end=3060, n_raw=2, primary_family="cpu"),
    ]
    kept = apply_cooldown(groups, T_c_steps=10)
    # 前两条同键且在冷却期内 → 只输出第一条；第三条已超出冷却期 → 输出
    assert len(kept) == 2
    assert kept[0].t_start == 0 and kept[1].t_start == 50
    # 不同指标族不共享冷却键
    other = AlertGroup(gid=3, svc="a", insts={"a-1"}, families={"memory"}, t_start=5, t_end=6, ts_start=300, ts_end=360, n_raw=1, primary_family="memory")
    assert len(apply_cooldown(groups[:2] + [other], T_c_steps=10)) == 2


# --------------------------------------------------------------------------- #
def test_pipeline_stages_monotone_compression():
    # 60 点里 3 段持续 3 点的候选，段间间隔 15 点
    scores = np.zeros(60)
    for s in (5, 25, 45):
        scores[s:s + 3] = 1.0
    stream = _stream(scores, dims=np.zeros((60, 4)))
    pipe = AlertPipeline(K=2, L=4, T_m_steps=10, T_c_steps=20, dims=4)
    stages = pipe.run_stages([stream], tau=0.5)
    names = list(stages.keys())
    assert names[0] == "仅POT阈值" and names[-1] == "+冷却抑制（LiteAD）"
    counts = [stages[n].output_alerts for n in names]
    assert counts[0] >= counts[1], counts
    assert counts[-1] <= counts[2]


def test_pipeline_flags_respect_length():
    scores = np.array([0.1, 0.9, 0.9, 0.1])
    stream = _stream(scores)
    pipe = AlertPipeline(K=2, L=2, T_m_steps=2, T_c_steps=2)
    run = pipe.run([stream], tau=0.5)
    assert run.raw_points == 2
    assert run.output_alerts == 1
    assert 0 <= run.tau


def test_pipeline_multiple_streams_merge_across_instances():
    a = _stream([0, 1, 1, 0, 0], dims=np.zeros((5, 3)), svc="s", inst="s-1")
    b = _stream([0, 0, 1, 1, 0], dims=np.zeros((5, 3)), svc="s", inst="s-2")
    pipe = AlertPipeline(K=1, L=2, T_m_steps=3, T_c_steps=3, dims=3)
    run = pipe.run([a, b], tau=0.5)
    assert run.raw_points == 4
    assert run.output_alerts == 1       # 两个实例同属一个服务，落在同一窗口内
