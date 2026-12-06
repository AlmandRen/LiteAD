# LiteAD：容量饱和驱动的轻量时序异常检测与告警降噪

本文的复现代码与结果数据。论文主线为：**服务器重构式检测器的判别力在小容量处即已饱和 → 采用裸学生模型 LiteAD → 多尺度评分、无标签阈值重校准与三级告警降噪构成可部署闭环**。

本仓库提供论文第 3 章方法、第 4 章实验的完整实现，以及全部结果表图对应的数据文件。数据集因版权与体积原因不随仓库分发，获取方式见 [数据准备](#3-数据准备)。

---

## 1. 目录结构

```
.
├─ README.md                     本说明
├─ run_experiments.py            统一 CLI 入口（check/smoke/stage1..4/all）
├─ requirements.txt              依赖清单
├─ litead/                       核心包
│  ├─ config.py                  配置与派生量
│  ├─ utils.py                   日志/随机种子/CSV/统计
│  ├─ data/                      数据读取与预处理（SMD/Prometheus/合成数据）
│  ├─ models/                    LSTM-AE、参数量与 MACs、蒸馏探针
│  ├─ detection/                 多尺度评分、POT/无标签分位阈值
│  ├─ alerts/                    三级降噪：K-of-L → 同源合并 → 冷却抑制
│  ├─ eval/                      点级/事件级指标、告警质量、部署开销
│  ├─ baselines/                 5 个统一口径复现的基线方法
│  └─ pipeline.py                训练→打分→阈值→降噪→指标 编排
├─ configs/                      7 个 YAML 配置（base/smd/asd/ablation/...）
├─ tools/                        复现脚本：容量扫描、绘图、结果汇总、数据校验
├─ tests/                        单元测试（预处理/POT/告警/指标/模型/配置/CLI）
├─ results/                      论文表 1–7 对应的结果数据（CSV，见第 4 节映射）
│  └─ capacity_saturation/       SMD/ASD 两数据集容量扫描明细与汇总
└─ figures/                      论文图 1–6，按图号分文件夹，含可编辑源文件（见下）
   ├─ 图1_总体框架/              PDF + PNG（drawio 导出）
   ├─ 图2_蒸馏探针/              PNG（仅导出图）
   ├─ 图3_SMD容量判别力/         PNG + PDF + EMF（矢量）+ OPJU（Origin 工程）
   ├─ 图4_ASD容量扫描/           AUC/F1 各 PNG+PDF+EMF + OPJU 工程
   ├─ 图5_精度开销权衡/          PNG + PDF + EMF + OPJU
   └─ 图6_三级告警降噪/          PNG + PDF + EMF + OPJU
```

矢量坐标图（图 3–6）同时提供 **PNG（300 dpi，便于预览）、PDF、EMF（可编辑矢量，投稿用）与 OPJU（Origin 工程源文件，可改数据重绘）**。图 1 为 drawio 导出的框架图，图 2 仅有 PNG 导出图，均无 Origin 工程源文件。

---

## 2. 环境与安装

要求 Python 3.10–3.12（3.13 下部分科学计算包无预编译轮子）。实验在纯 CPU（AMD Ryzen 7 5800H，16 GB）上完成，PyTorch 2.9.1+cpu。

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 ; Linux/macOS: source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
```

`onnx` / `onnxruntime` 可选：缺失时部署开销阶段自动跳过 ONNX 延迟导出，其余实验不受影响。

自检：

```bash
python run_experiments.py check
python -m pytest tests -q
```

---

## 3. 数据准备

**数据集不随本仓库分发**，需自行获取后放到指定路径；路径均可在 `configs/*.yaml` 的 `paths.*` 或运行时用 `--set paths.xxx=...` 覆盖。

| 数据集 | 用途 | 获取来源 | 放置路径 |
|---|---|---|---|
| **SMD**（Server Machine Dataset） | 主实验、容量扫描、师生对比 | OmniAnomaly 官方仓库（数据集位于仓库内 `ServerMachineDataset/` 目录）https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset （国内镜像 https://gitcode.com/gh_mirrors/om/OmniAnomaly ） | `data/smd/{train,test,test_label,interpretation_label}/` |
| **ASD**（Application Server Dataset） | 容量扫描拐点证据 | InterFusion 官方仓库 https://github.com/zhhlee/InterFusion/tree/main/data （数据位于 `data/processed/`，取 `omi-1`…`omi-12` 共 12 台、19 指标；同目录的 `machine-*` 是 SMD 子集，勿混淆） | `data/asd_raw/` + `prepare_asd.py` 预处理 |

SMD 校验（28 实体、38 维、708,420 点、异常比例 4.16%，应与论文一致）：

```bash
python tools/validate_smd.py
```

ASD 预处理：

```bash
python tools/prepare_asd.py
```

如需无数据快速跑通流程，可生成合成数据（仅用于功能验证，**论文中不得当作真实结果**）：

```bash
python tools/make_synthetic_prometheus.py --root data/synthetic --entities 4 --points 2400
python run_experiments.py smoke
```

---

## 4. 结果数据 ↔ 论文表图映射

论文中的每张表、每张图都能在本仓库找到对应的数据或源文件：

| 论文 | 内容 | 本仓库文件 |
|---|---|---|
| 表 1 | SMD 容量扫描（248→485,158 参数） | `results/capacity_saturation/smd/smd_summary.csv`、`smd_detail.csv` |
| 表 2 | 28 台 × 7 方法检测结果（seed 2024） | `results/detection_28_methods_seed2024.csv`、`detection_28_entities_seed2024.csv` |
| 表 3 | ASD 容量扫描 | `results/capacity_saturation/asd/asd_summary.csv`、`asd_detail.csv` |
| 表 4 | 部署开销（参数/MACs/延迟） | `results/efficiency_smd.csv`（SMD 口径：教师 485,158 / 学生 18,662 参数，MACs 压缩 26.3 倍）；理论计数见 `litead/eval/efficiency.py` 与 `tests/test_models.py` |
| 表 5 | 三级告警降噪效果 | `results/alert_quality.csv`、`alert_quality_entity.csv`（SMD 28 台、seed 2024、无标签 q0.96 阈值口径） |
| 表 6 | 同口径告警质量对比 | `results/alert_quality.csv`、`alert_quality_entity.csv` 中 `+冷却抑制（LiteAD）` 行的 LiteAD（学生无蒸馏） vs 双通道蒸馏；阈值扫描口径见 `results/threshold_fused_28.csv`、`threshold_protocol_28.csv` |
| 表 7 | LiteAD 机制消融（28 台） | `results/ablation_mechanism.csv`、`ablation_mechanism_entity.csv`（完整 / −多尺度 / −q0.96 重校准 / −三级降噪）；师生与蒸馏变体见 `results/ablation_28.csv`、`ablation_28_entity.csv` |
| 图 1 | LiteAD 总体框架 | `figures/图1_总体框架/`（PDF 矢量 + PNG） |
| 图 2 | 双通道蒸馏探针结构 | `figures/图2_蒸馏探针/fig2_kd.png` |
| 图 3 | SMD 容量-判别力曲线 | `figures/图3_SMD容量判别力/`（PNG/PDF/EMF/OPJU）；数据 `results/capacity_saturation/smd/` |
| 图 4 | ASD 容量扫描 | `figures/图4_ASD容量扫描/`（AUC 与 F1 各 PNG/PDF/EMF + OPJU 工程）；数据 `results/capacity_saturation/asd/` |
| 图 5 | 检测精度与推理开销权衡 | `figures/图5_精度开销权衡/`（PNG/PDF/EMF/OPJU） |
| 图 6 | 三级告警降噪效果 | `figures/图6_三级告警降噪/`（PNG/PDF/EMF/OPJU） |

两数据集容量扫描的三句话结论与平台跨度汇总见 `results/capacity_saturation/report.md`。

---

## 5. 复现实验

### 5.1 主实验（表 2、表 5、表 6）

```bash
# 单机打通
python run_experiments.py stage1 --config configs/smd.yaml --entities machine-1-1
# 全 28 台 × 3 个种子（2024/2025/2026）
python run_experiments.py stage2 --config configs/smd.yaml --seeds 2024,2025,2026
# 表 7 消融
python run_experiments.py stage3 --config configs/ablation.yaml --seeds 2024,2025,2026 --skip-sensitivity
# 部署开销
python run_experiments.py stage4 --entities machine-1-1,machine-2-1
```

### 5.2 容量扫描（表 1、表 3、图 3、图 4）

统一设置：hidden ∈ {1,2,4,8,16,32,64,128} × layers 1，加锚点 128×2（共 9 配置）；无标签 q0.96、Adam lr 1e-3、batch 64、clip 1.0、patience 10、窗口 W=60。

```bash
python tools/capacity_saturation_scan.py --dataset smd --full   # SMD 28 台 × 3 seed
python tools/capacity_saturation_scan.py --dataset asd --full   # ASD
python tools/capacity_saturation_scan.py --compare              # 三句话结论汇总
```

多配置并行可用 `tools/run_parallel_scan.sh <dataset> <configs> <seeds>`。绘图脚本 `tools/plot_capacity*.py` 从 `results/capacity_saturation/*/` 的 CSV 生成 300 dpi 图。

---

## 6. 复现注意事项

1. **SMD 保持 38 维**：`configs/smd.yaml` 显式设 `data.drop_zero_var: false`，否则部分机器会因零方差剔除变成 30 维，与论文口径及指标族维号错位。
2. **阈值口径**：部署用无标签 q0.96 分位重校准（不使用测试标签）；POT（u=95% 分位、q=1e-3）仅作离线名义/严格对照。早停默认用平均验证重构损失，稳健性对照用逐窗口中位数。
3. **告警降噪顺序**：K-of-L（K=3/L=5）→ 同源合并（T_m=5 min）→ 冷却抑制（T_c=10 min），事件级容差 δ=1 min。
4. **point-adjust 只作参考**：结果 CSV 同时给出未调整与调整后点级指标，论文主表用未调整值。
5. **基线为统一口径复现**：OmniAnomaly、Anomaly Transformer 等在统一框架与阈值口径下复现，各方法评测条件一致；本文的容量饱和与师生等效结论由教师容量扫描和逐实体配对检验独立支撑，不依赖基线绝对数值。
6. **固定随机种子**：`set_seed` 同时设置 numpy/torch/random；CPU 线程数影响延迟测量，论文为 4 线程。
7. **蒸馏为离线探针**：最终部署采用无蒸馏的 LiteAD；图 2 的蒸馏探针仅用于反向确证"教师无多余可迁移判别力"，不参与在线推理。
