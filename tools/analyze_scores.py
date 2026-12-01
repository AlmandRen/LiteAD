"""离线打分与阈值口径对比：只读已有残差，不训练、不改写结果文件。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from litead.eval.detection_metrics import (  # noqa: E402
    auc_pr, auc_roc, evaluate_detection,
)

RES_DIR = CODE_ROOT / "outputs" / "residuals"


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def load_pack(entity: str, mode: str) -> dict:
    d = np.load(RES_DIR / f"{entity}__{mode}.npz")
    return {k: d[k] for k in d.files}


# --------------------------------------------------------------------------- #
# 逐维 → 单点分数
# --------------------------------------------------------------------------- #
def _robust_scale(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - med), axis=axis, keepdims=True) * 1.4826
    mad = np.maximum(mad, 1e-12)
    return med, mad


def reduce_dims(r2: np.ndarray, scheme: str, ref: np.ndarray | None = None) -> np.ndarray:
    """r2: (n, M) 残差平方；ref: 参考分布（val）用于标准化。"""
    x = np.asarray(r2, dtype=np.float64)
    if scheme == "mean":
        return x.mean(axis=1)
    if scheme == "median":
        return np.median(x, axis=1)
    if scheme == "max":
        return x.max(axis=1)
    if scheme.startswith("top"):
        k = int(scheme[3:])
        k = max(1, min(k, x.shape[1]))
        return np.sort(x, axis=1)[:, -k:].mean(axis=1)
    if scheme == "logmean":
        return np.log1p(x).mean(axis=1)
    if scheme == "zmean_test":
        med, mad = _robust_scale(x, axis=0)
        return np.clip((x - med) / mad, 0, 20).mean(axis=1)
    if scheme == "zmean_val":
        assert ref is not None
        med, mad = _robust_scale(ref, axis=0)
        return np.clip((x - med) / mad, 0, 20).mean(axis=1)
    if scheme == "zmax_test":
        med, mad = _robust_scale(x, axis=0)
        return np.clip((x - med) / mad, 0, 20).max(axis=1)
    if scheme == "rankmean":
        # 每维在测试流内的经验分位（并列取平均秩）
        ranks = np.empty_like(x)
        n = x.shape[0]
        for j in range(x.shape[1]):
            order = np.argsort(x[:, j], kind="mergesort")
            r = np.empty(n)
            i = 0
            while i < n:
                k = i + 1
                while k < n and x[order[k], j] == x[order[i], j]:
                    k += 1
                r[order[i:k]] = 0.5 * (i + k - 1) + 1
                i = k
            ranks[:, j] = r / n
        return ranks.mean(axis=1)
    raise ValueError(scheme)


def smooth(s: np.ndarray, k: int = 3, how: str = "mean") -> np.ndarray:
    if k <= 1:
        return s
    if how == "mean":
        pad = np.concatenate([np.full(k - 1, s[0]), s])
        c = np.cumsum(pad)
        return (c[k - 1:] - np.concatenate([[0], c[:-k]])) / k
    if how == "max":
        out = np.empty_like(s)
        for i in range(s.size):
            out[i] = s[max(0, i - k + 1):i + 1].max()
        return out
    raise ValueError(how)


TIME_KEYS = {"mean": "test_mean", "last": "test_last", "last5": "test_last5"}
TIME_KEYS_VAL = {"mean": "val_mean", "last": "val_last", "last5": "val_last5"}


def score_variant(pack: dict, time: str, dim: str, smooth_k: int = 1,
                  smooth_how: str = "mean") -> tuple[np.ndarray, np.ndarray]:
    val = reduce_dims(pack[TIME_KEYS_VAL[time]], dim, ref=pack[TIME_KEYS_VAL[time]])
    test = reduce_dims(pack[TIME_KEYS[time]], dim, ref=pack[TIME_KEYS_VAL[time]])
    if smooth_k > 1:
        val = smooth(val, smooth_k, smooth_how)
        test = smooth(test, smooth_k, smooth_how)
    return val, test


# --------------------------------------------------------------------------- #
# 阈值规则（全部只用无标签分数）
# --------------------------------------------------------------------------- #
def threshold_quantile(scores: np.ndarray, q: float) -> float:
    return float(np.quantile(scores, q))


def threshold_mad(scores: np.ndarray, k: float = 6.0) -> float:
    med, mad = _robust_scale(scores.reshape(-1, 1), axis=0)
    return float(med[0, 0] + k * mad[0, 0])


def threshold_gmm(scores: np.ndarray, max_components: int = 2) -> float:
    """对 log 分数拟合 1~2 个高斯，取“异常分量”的 0.5% 尾部分位。"""
    from sklearn.mixture import GaussianMixture

    s = np.log1p(np.maximum(scores, 0)).reshape(-1, 1)
    best = None
    for k in (1, 2, 3):
        g = GaussianMixture(n_components=k, covariance_type="full",
                            random_state=0, n_init=3, max_iter=200)
        g.fit(s)
        bic = g.bic(s)
        if best is None or bic < best[0]:
            best = (bic, g)
    g = best[1]
    means = g.means_.reshape(-1)
    idx = int(np.argmax(means))
    pi = float(g.weights_[idx])
    # 异常分量内部的尾概率按 0.5% 设定，等价于总预算约 0.5%*pi
    from scipy.stats import norm
    mu, var = float(means[idx]), float(g.covariances_[idx].reshape(-1)[0])
    thr_log = mu + norm.ppf(0.995) * np.sqrt(max(var, 1e-12))
    return float(np.expm1(thr_log))


def threshold_streaming_spot(scores: np.ndarray, init: int = 500, memory: int = 2000,
                             recal: int = 200, q: float = 0.01) -> np.ndarray:
    """真正因果的在线阈值：只用当前点之前的分数重估分位数。"""
    s = np.asarray(scores, dtype=float)
    taus = np.empty_like(s)
    buf = list(s[:init])
    tau = float(np.quantile(buf, 1 - q))
    for i in range(s.size):
        taus[i] = tau
        buf.append(float(s[i]))
        if len(buf) > memory:
            buf.pop(0)
        if (i + 1) % recal == 0 and len(buf) >= 100:
            tau = float(np.quantile(buf, 1 - q))
    return taus


CALIBRATORS = {
    "val_pot": None,  # 由 evaluate 外部处理
    "q90": lambda s: threshold_quantile(s, 0.90),
    "q94": lambda s: threshold_quantile(s, 0.94),
    "q96": lambda s: threshold_quantile(s, 0.96),
    "q98": lambda s: threshold_quantile(s, 0.98),
    "mad4": lambda s: threshold_mad(s, 4.0),
    "mad6": lambda s: threshold_mad(s, 6.0),
    "mad8": lambda s: threshold_mad(s, 8.0),
    "gmm": threshold_gmm,
}


def pot_val(val_scores: np.ndarray, init_quantile=0.95, q=0.001) -> float:
    from litead.detection.pot import POTThreshold

    return float(POTThreshold.fit(val_scores, init_quantile=init_quantile, q=q,
                                  min_exceedances=50, fallback_quantile=0.96).tau)


def eval_at_flags(y: np.ndarray, s: np.ndarray, flags: np.ndarray) -> dict:
    m = evaluate_detection(
        y_true=y, scores=s, pred_flags=flags, delta_steps=1,
        event_matching="set", merge_gap_steps=0, point_adjust_f1=True,
    )
    return m


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def cmd_auc(entities, modes) -> None:
    schemes = [
        ("mean", "mean", 1), ("median", "mean", 1), ("top3", "mean", 1),
        ("top5", "mean", 1), ("top10", "mean", 1), ("max", "mean", 1),
        ("logmean", "mean", 1), ("zmean_val", "mean", 1), ("zmean_test", "mean", 1),
        ("zmax_test", "mean", 1), ("rankmean", "mean", 1),
        ("mean", "last", 1), ("mean", "last5", 1),
        ("top5", "last", 1), ("zmean_val", "last", 1),
        ("mean", "last", 3), ("mean", "last", 5),
        ("mean", "last", 5),
    ]
    rows = []
    for ent in entities:
        for mode in modes:
            p = load_pack(ent, mode)
            y = p["labels"].astype(int)
            rec = {"entity": ent, "mode": mode}
            for dim, time, sk in schemes:
                val, test = score_variant(p, time, dim, sk)
                key = f"{dim}/{time}/s{sk}"
                rec[key] = auc_roc(y, test)
            rows.append(rec)
    keys = [k for k in rows[0] if k not in ("entity", "mode")]
    print("实体\t模式\t" + "\t".join(keys))
    for r in rows:
        print(f"{r['entity']}\t{r['mode']}\t" + "\t".join(f"{r[k]:.4f}" for k in keys))
    # 平均
    print("\n平均：")
    print("\t".join(keys))
    print("\t".join(f"{np.nanmean([r[k] for r in rows]):.4f}" for k in keys))


def cmd_calib(entities, modes) -> None:
    rules = ["q90", "q94", "q96", "q98", "mad4", "mad6", "mad8", "gmm", "val_pot"]
    schemes = [("mean", "mean"), ("top5", "last"), ("zmean_val", "last"), ("mean", "last")]
    print("规则\t打分\t点F1\tPA-F1\t事件F1\t预测比例")
    for dim, time in schemes:
        agg = {r: [] for r in rules}
        for ent in entities:
            for mode in modes:
                p = load_pack(ent, mode)
                y = p["labels"].astype(int)
                val, test = score_variant(p, time, dim)
                for r in rules:
                    if r == "val_pot":
                        tau = pot_val(val)
                    else:
                        tau = CALIBRATORS[r](test)
                    flags = test > tau
                    m = eval_at_flags(y, test, flags)
                    agg[r].append((m["point_f1"], m["point_f1_adjust"], m["event_f1"],
                                   flags.mean()))
        for r in rules:
            a = np.asarray(agg[r], dtype=float)
            print(f"{r}\t{dim}/{time}\t{a[:,0].mean():.4f}\t{a[:,1].mean():.4f}\t"
                  f"{a[:,2].mean():.4f}\t{a[:,3].mean():.4f}")
        print()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "auc"
    ents = (sys.argv[2].split(",") if len(sys.argv) > 2
            else ["machine-1-1", "machine-1-6", "machine-3-2"])
    modes = ["teacher", "student_nodistill", "student_dual"]
    if cmd == "auc":
        cmd_auc(ents, modes)
    elif cmd == "calib":
        cmd_calib(ents, modes)
    else:
        raise SystemExit(f"未知命令 {cmd}")
