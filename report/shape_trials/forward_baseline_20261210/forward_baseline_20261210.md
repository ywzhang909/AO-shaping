# 前向预测精度离线基线（2026-12-10）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/eval_forward_prediction_baseline_20261210.py`](../../../scripts/slm/eval_forward_prediction_baseline_20261210.py)
> **复现命令**: `python scripts/slm/eval_forward_prediction_baseline_20261210.py --capture-dir data/capture/multishape_20261210 --out-dir data/debug/forward_baseline_20261210/stage3`
> **运行环境**: 离线；仅读现有采集与冻结检查点，未占用 SLM/CCD/激光
> **说明**: 前向预测精度离线基线：冻结检查点对实际写入面板的相位做前向预测，与实测帧按同一采样窗分层比较。含 Stage-3 纯掩膜采集评估与根因诊断，结论限于离线预测精度，不构成机上可行性声明。
<!-- provenance:end -->

## 1. 用途与边界

给 `data/capture/multishape_20261210/` 落盘即跑的离线评价骨架：同一个冻结检查点
对「实际写入面板的相位」做前向预测，与实测帧按同一采样窗比较，按
**形状 × 相位档** 分层给出中位数与四分位。

- 本基线只判离线预测精度，**不判机上可行性**；任何数字都不能表述为「机上对齐」。
- 所有样本只读；不重拟合检查点、不改 `src/`、不建 `bench.lock`、不接触设备。

脚本：`scripts/slm/eval_forward_prediction_baseline_20261210.py`

## 2. 评价量定义与分母

指标原语全部复用 `scripts/slm/analyze_fwdmodel_fit.py`，不新造定义：

| 指标 | 定义 | 说明 |
|---|---|---|
| `pearson` | 整窗展平 Pearson | 尺度无关，受背景/零级位置影响 |
| `pearson_aligned` | 核内仿射 `a·P+b` 后再算 Pearson | 仅当 `a>0` 时给出，避免反相假象 |
| `spearman` | 整窗秩相关 | 对单调非线性稳健 |
| `nrmse` | 双方各自峰值归一后的 `‖ŷ−x̂‖₂/‖x̂‖₂` | 无量纲，1 表示形状几乎无关 |
| `shape_residual` | 核内仿射对齐后 `√(Σ(âP+b−M)²/ΣM²)` | 吸收每图样绝对增益/偏置 |
| `affine_gain` | 核内最小二乘 `a` | 负值表示核内反相，单独报告不参与 EE |
| `ee_roi_model/measured` | **目标框内能量 / 该样本整窗能量** | 分母是同一窗的总能量，**不是**冻结平场 `E0`；模型与实测各自同口径 |
| `core_cv_model/measured` | 核内 `std/mean`（`masked_cv` 唯一口径） | 与既有验收脚本一致 |
| `target_pearson_model/measured` | 与目标掩膜的相关 | 模型一侧用非负截断的原始预测 |
| `peak_ratio` | 模型峰 / 实测峰 | 仅作尺度差异提示 |

## 3. 采样窗与采样方式

- 采样网格来自数据自带的 `camera_xy`（221×221），按四舍五入取整采样；
  越界直接报错，不补零。
- 实测强度 = `raw_frames` 各帧平均后在同一点取值。
- 目标框 `target>0.5`，核 `core` 由该目标框腐蚀得到（数据自带）。
- 相位档按标签划分：pilot 为 `seed/final`；bench verify 为 `transfer/inverted`；
  Stage-3 为 `A01…A08`（幅度档）。
- 支持三种落盘格式：`npz`（`capture_records.pkl` + `capture_*.npz`）、
  `bench_verify`（`verify_*/` + `phases/`）、`stage3`（`stage3_manifest.json` +
  `frames/` + `phases/`）。Stage-3 不落 `camera_xy` / `target` / `core`：采样网格
  由相机窗中心与帧尺寸以 2 px 步长重建，目标相关指标（EE、target_pearson）留空，
  **不伪造目标掩膜**；ROI 取样时减去窗口左上角，避免把绝对坐标当帧内下标。

## 4. 模型预测接入

- 检查点默认 `data/slm_models/22030090/latest`（`load_frozen_parameters`）。
- 输入：`panel_phase`（1200×1920 面板命令）按 1920 px 铺满双线性降采样到
  `grid_size=128` 控制网格（pitch 15 px，与 `PhysicalForwardFit` 几何一致）。
- `exposure_ms` 取该样本采集记录（`bias_counts` 口径必需）。
- `--origin-center batch`（默认）把检查点 `origin_xy` 换成该批相机窗中心。
  这是**几何对齐**，不改增益/背景/Zernike/离焦；`checkpoint` 保留原值用于跨批对照。
- 默认 `--device cpu`，避免与并行车道争用 GPU。

## 5. 数据划分与泄漏防护

- 留出目录**唯一常量**：脚本顶部 `HOLDOUT_DIRS`（默认
  `data/capture/multishape_20261210/holdout`）。
- 留出形状由 `--holdout-shapes` 声明，缺省读 `data/capture/multishape_20261210/split.json`
  的 `holdout_shapes`（`star/cross/annular`，与 Stage-3 manifest 的 `held_out` 一致）；
  Stage-3 帧的 `held_out` 标记直接生效。命中任一条件的样本只出现在「留出」段落，
  **不进入任何中位数/四分位，不参与任何阈值选择**。
- 正式评估前必须先冻结划分文件，再跑本脚本；跑完调参则该批不再承担最终验收。

## 6. 试跑结果

### 6.1 既有数据（pilot / bench verify，仅验证骨架可跑）

命令与退出码：

```powershell
# pilot（4 形状 × 2 档，star 为留出）
.\.venv\Scripts\python.exe scripts/slm/eval_forward_prediction_baseline_20261210.py `
  data/debug/slm_transfer/pilot_multishape_20261128_4shapes `
  --holdout-shapes star --output data/debug/forward_baseline_20261210/pilot
# EXIT=0

# bench verify（cross/star transfer，star 为留出）
.\.venv\Scripts\python.exe scripts/slm/eval_forward_prediction_baseline_20261210.py `
  data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ `
  --holdout-shapes star --output data/debug/forward_baseline_20261210/bench_verify
# EXIT=0

# 仅重算聚合（不跑模型）
.\.venv\Scripts\python.exe scripts/slm/eval_forward_prediction_baseline_20261210.py `
  --analyze-only --output data/debug/forward_baseline_20261210/pilot
# EXIT=0
```

| 数据集 | n(开发/留出) | Pearson 中位 [Q1,Q3] | NRMSE 中位 | shape_residual 中位 | EE 模型/实测 |
|---|---|---|---|---|---|
| pilot（batch 对齐） | 6 / 2 | 0.482 [0.459, 0.504] | 0.982 | 0.689 | 0.028 / 0.314 |
| pilot（checkpoint 对齐） | 6 / 2 | −0.025 [−0.026, −0.022] | 0.983 | 0.716 | 0.027 / 0.314 |
| bench verify cross | 1 / 1 | 0.125 | 0.983 | — | — |

对照说明：同一批数据仅把 `origin_xy` 从检查点换成批内窗口中心，Pearson 从
−0.025 升到 0.482。**几何错位是当前跨批预测失效的主因**，模型形状/幅度问题
是第二层；EE 模型 0.028 vs 实测 0.314 说明模型把能量摊到目标框外，形状结构
仍不匹配。留出形状 `star`（pilot 0.479/0.502，bench 0.393）与开发形状无系统差异，
样本量太小不做结论。

### 6.2 Stage-3 批（2026-12-10，6 形状 × 8 幅度档）

命令与退出码：

```powershell
.\.venv\Scripts\python.exe scripts/slm/eval_forward_prediction_baseline_20261210.py `
  data/capture/multishape_20261210 --schema stage3 `
  --output data/debug/forward_baseline_20261210/stage3
# EXIT=0
```

数据划分：审计 48 样本，6 形状 × A01–A08，0 个饱和样本，曝光 0.1 ms。
开发组 square / triangle / circle（n=24），留出组 star / cross / annular（n=24），
留出组**只打分**，不进任何中位数/四分位。

| 分组 | n | Pearson 中位 [Q1,Q3] | NRMSE 中位 | shape_residual 中位 | affine_gain 中位 | peak_ratio 中位 |
|---|---|---|---|---|---|---|
| 开发 | 24 | 0.532 [0.498, 0.564] | 0.983 [0.981, 0.985] | 0.792 [0.763, 0.805] | 27.3 [26.3, 28.7] | 0.035 [0.032, 0.041] |
| 留出 | 24 | 0.482 [0.468, 0.489] | 0.984 [0.983, 0.986] | 0.812 [0.806, 0.818] | 26.8 | 0.033 [0.031, 0.036] |

几何对齐修复：Stage-3 相位为纯掩膜（无 tilt / defocus），实测能量全部集中在
0 级光斑。对齐原点由相机窗中心 (1296, 972) 改为平场峰值
`references.flat_start.peak_xy_cam = (1233, 1108)`（经 `Sample.beam_centre` 传入，
`window_centre` 仅用于 ROI 裁切偏移）。修复前开发组 Pearson 中位 −0.0065，
修复后 0.532。

### 6.3 根因诊断：整窗 Pearson 不代表整形预测能力

Stage-3 的整窗 Pearson（0.53 / 0.48）**不能读作模型的整形预测能力**。
诊断脚本 `scripts/slm/diag_forward_baseline_stage3_20261210.py` 在同一
221×221 网格（中心取光束中心，步长 2 px，外围 = r>100 px）上给出对照：

```powershell
.\.venv\Scripts\python.exe scripts/slm/diag_forward_baseline_stage3_20261210.py `
  data/capture/multishape_20261210 `
  --per-sample data/debug/forward_baseline_20261210/stage3/per_sample.json `
  --output data/debug/forward_baseline_20261210/stage3_diag
# EXIT=0
```

| 指标 | 开发组 中位 [Q1,Q3] | 留出组 中位 [Q1,Q3] |
|---|---|---|
| `model_vs_meas`（整窗） | 0.532 | 0.482 |
| `model_vs_meas_inner`（r≤100 px） | 0.516 [0.479, 0.549] | 0.461 [0.447, 0.470] |
| `model_vs_meas_outer`（r>100 px） | 0.078 [0.062, 0.108] | 0.084 [0.067, 0.098] |
| `model_vs_meas_dev`（模型 vs 实测相对平场的变化） | −0.052 [−0.200, 0.006] | −0.298 [−0.332, −0.255] |
| `flat_vs_meas`（平场基线，整窗） | 0.980 [0.955, 0.993] | 0.988 [0.981, 0.995] |
| `flat_vs_meas_outer`（r>100 px） | 0.095 [0.092, 0.100] | 0.091 [0.085, 0.099] |
| `peak_ratio`（模型峰/实测峰） | 0.035 [0.032, 0.041] | 0.033 [0.031, 0.036] |
| `energy_out_frac`（r>100 px 能量占比） | 0.744 [0.737, 0.746] | 0.744 [0.738, 0.748] |

判读：

1. 整窗 Pearson 几乎全部来自中心 r≤100 px 的弥散斑：外围（承载约 74% 能量）
   相关只有 0.08，中心外区域的整形结构没有被模型或实测复现。
2. 把实测平场帧当作预测，整窗相关达 **0.98**，远高于模型的 0.53：说明
   Stage-3 的整形帧与平场几乎相同，整形在像面几乎没有改变图像，模型反而偏离
   了实测。
3. `model_vs_meas_dev` 中位 −0.05（开发）/ −0.30（留出）：模型没有预测出
   「相对平场的空间变化」。
4. `peak_ratio` 约 0.035：模型峰值约为实测峰的 3.5%，幅度响应缺失。

结论：Stage-3 数据在当前几何下**没有提供可检验的整形信号**，瓶颈在光路整形/
光瞳匹配（实测几乎全部留在 0 级弥散斑），不在模型拟合。该批的整窗 Pearson
不应作为模型精度结论引用；在光瞳内门控与光斑尺寸可行性验证之前，任何
target→phase 模型都无法在该批上证明优于平场基线。

## 7. 已知局限

- 离线精度 ≠ 机上判据通过；本表不支持任何「机上对齐」表述。
- 模型输入是面板命令相位，不含采集端的门控或响应修正。
- `origin=batch` 只对齐相机窗几何；跨批增益、背景、Zernike、离焦残差未修正。
- 相位档按标签划分，不是按相位距离；正式批次应改用相位元数据。
- 单形状单档 n=1 时中位数即单点值，四分位退化；正式评估需 ≥8 相位/形状。
- 现有数据中 `inverted` 帧缺完整面板命令（只有 gray 面板图），本脚本跳过并告警。
- Stage-3 为纯掩膜相位（无 tilt / defocus），像面能量集中在 0 级光斑；该批
  整形信号本身缺失（见 §6.3），整窗 Pearson 不承载模型精度含义，引用时必须
  与 `model_vs_meas_outer`、`flat_vs_meas`、`peak_ratio` 一起看。

## 8. 产物

- `data/debug/forward_baseline_20261210/{pilot,bench_verify,pilot_ckpt_origin}/`
  - `per_sample.json`（逐样本指标，`--analyze-only` 的唯一输入）
  - `summary.json`（审计、分层聚合、留出段、警告）
  - `summary.md`（同文本表格）
- `data/debug/forward_baseline_20261210/stage3/`（Stage-3 正式评估，同上三项）
- `data/debug/forward_baseline_20261210/stage3_diag/`
  - `diag.json` / `diag.md`（模型 vs 平场 vs 外围区域对照，见 §6.3）
- 诊断脚本：`scripts/slm/diag_forward_baseline_stage3_20261210.py`
