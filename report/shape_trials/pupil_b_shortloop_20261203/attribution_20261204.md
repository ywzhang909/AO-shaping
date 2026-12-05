# 短闭环 EE 的模型-实验失配归因（同相位差分析，2026-12-04）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/attrib_ee_mismatch_20261204.py`](../../../scripts/slm/attrib_ee_mismatch_20261204.py)
> **复现命令**: `.venv\Scripts\python.exe -X utf8 scripts/slm/attrib_ee_mismatch_20261204.py --reoptimize`
> **数据/关联脚本**: [`scripts/slm/analyze_retest_20261203.py`](../../../scripts/slm/analyze_retest_20261203.py)
> **运行环境**: 纯离线；只读 data/model_in_loop_hw 下两轮 NPY，不占 SLM / CCD / 激光
> **说明**: 同相位差归因：43 vs 688 网格 px 窗口错位、平背景分母、曝光/信号级重投影、settle 超时与冻结像差残差；含同曝光 A/B 复测方案（未执行）。机读结果 data/debug/attrib_ee_mismatch_20261204/attribution.json。报告内相对链接均可解析，无需加入 _PREEXISTING_BROKEN。
<!-- provenance:end -->

## 摘要

`retest_20261203.md` 记录的失配是「模型预测权重 0.4/0.6 → 0.2/0.8 把 EE 提高 **+32%**，实验同口径只 +9.7%，且两轮 ΔEE 均为负」。离线同相位差分析把该失配拆开，四点结论：

1. **+32% 与 +9.7% 不是同一窗口上的数。** 模型侧的 43 是 4096 远场网格上的像素数，折合 **≈2.48 相机 px**；而优化器 loss 里的目标被放大 `far_field_size / region = 16` 倍到 **688 网格 px（≈39.7 相机 px，与实验 40×40 ROI 同宽）**。同一批相位在 688 px 窗口的相对增益只有 **+8.8%（150 步重跑）/ +9.0%（保存相位）**，不是 +32%。报告的 +32% 是 43 px 窗口内的分数，对相位微差高度敏感（同一 0.2/0.8 配置两次重建在 43 px 相差 15%，在 688 px 相差 0.2%）。
2. **实验的 +9.7% 也不是权重带来的。** 两轮曝光不同（0.05 vs 0.08 ms），实测信号级只差 **1.086×（before）/ 1.104×（shaped）**；把该信号级增益套到 run1 帧的**信号部分**（固定 15 ADU 平底）后，run2 的 EE 被预测到残差 **+0.7% / −0.0%**。即跨轮 +9.7% 由信号级/曝光效应即可完整解释，权重项不必参与。
3. **绝对值不可比。** 实验帧 **99.3–99.8% 的全帧能量来自 ~15 ADU 平底**（99.6% 像素落在 ±2 ADU 内）；去背景后 before EE 从 0.008 变 0.33。模型无背景、无噪声，两边的 raw EE 不是同一量纲，绝对值（都约 0.005）同量级纯属巧合。
4. **同轮 ΔEE < 0 是真实的，且比模型更差**：模型在 688 px 预测保留 **79%（0.4/0.6）/ 86%（0.2/0.8）** 的窗口能量，实验去背景后只保留 **65% / 65%**；差 **14–21 个百分点**，离线不可归因（见 §4）。因此**不声称权重调整改善了封装能量**。

**硬门不变**：判据仍是 40×40 相机 px ROI 的 EE。两轮 shaped 均低于 before（−0.003114 / −0.003356），不构成改善；本轮没有放宽任何 settle 判据，也没有把旧帧当新证据复用。

## 1. 输入与口径

| 项 | 值 | 来源 |
|---|---|---|
| 硬件帧 | `hw_{before,shaped}_{20261203_201728,20261203_230621}.npy`（4096², 12 bit, 满量程 4095） | `data/model_in_loop_hw/`（只读） |
| 相位 | `hw_phase_20261203_{201728,230621}.npy`（256², 模型空间弧度） | 同上 |
| 同口径指标 | `square_metrics_at_zero_order` / `compute_square_metrics` | 与 runbook 日志同源 |
| 几何 | `region=256`、`far_field_size=4096`、`camera_px_per_model_px=0.923123`、`spot_fwhm_camera_px=15.52`、`method="sweep"` | `bench_geometry.json` |
| 两轮条件 | run1：0.4/0.6、0.05 ms；run2：0.2/0.8、0.08 ms | `retest/analysis.json` |

两个窗口（本报告的核心）：

| 窗口 | 像素数 | 折合相机 px | 谁在用 |
|---|---|---|---|
| as-reported | 43（4096 网格） | 2.48 | 离线预算扫描表的 EE（`square_metrics_at_zero_order(pred, 43)`），即 `+32%` 的来源；runbook 日志里的 `target 40→43 model px` 用的是同一个 43——这正是两处混用的起点 |
| matched | 688（4096 网格）＝43×16 | 39.70 | 优化器 loss 的目标（`create_target_mask(...,43)` 后按 16× 放大）、实验 40×40 ROI 的物理同宽 |

模型 EE 的零级锚点取远场网格几何中心 `(2048, 2048)`；不用 `resolve_zero_order_center`——在 688 px 的方形图上强度质心会偏离光轴数十像素（run1 shaped 质心 `(2010,1875)`），会让宽窗结果依赖图案不对称性。实验帧仍按官方口径 `square_metrics_at_zero_order`（零级由偏好中心/椭圆中心给出，before 帧为真实高斯斑，锚点可靠）。

## 2. 归因表

| 来源 | 数值（本轮实测/复算） | 符号 | 解释了失配的哪一部分 |
|---|---|---|---|
| 窗口尺度不同步 | 43 px → 688 px：模型 EE 0.004759 → 0.783547（同一相位） | — | `+32%` 出自 2.48 相机 px 的窗口；同尺度下模型增益只有 +8.8% |
| 权重在正确窗口的真实增益 | 0.783547 → 0.852235 = **+8.8%**（150 步重跑）；保存相位 +9.0% | + | 模型预测的权重增益约 +9%，不是 +32%（与实验 +9.7% 的数值接近但成因不同，见下行） |
| 曝光 / 信号级 | 峰值增益 1.086/1.104 → 重投影预测 +8.2%/+9.7%，实测 +9.0%/+9.6%，残差 ≤0.7% | + | 实验跨轮 +9.7% 由信号级变化解释 |
| 平背景底 | 平底占全帧能量 99.3%/99.8%；before EE 0.008144 → 0.327210（去背景） | — | 实验 raw EE 与模型 EE 绝对值不可比 |
| 冻结像差 / 物理预测模型残差 | before 窗口能量：模型 0.9925 vs 实验 0.327（去背景），约 3.0× | −（绝对值） | 模型绝对 EE 系统性偏乐观；对相对增益的影响未能离线分离 |
| 沉降超时 | settle 行 8 条，`settled=False (timeout)` **4 处**（run1、run2 的 before 与 shaped 各一） | ≈0（共模） | 对 ΔEE 是共模，不能单独解释符号翻转；单帧指标精度不可离线重建 |

## 3. 逐项证据

### 3.1 窗口尺度：报告的 +32% 长在 2.48 相机 px 的窗口上

保存相位的前向结果（零级锚点 `(2048,2048)`）：

| 窗口 | before | shaped run1 | shaped run2 | 跨轮 shaped |
|---|---|---|---|---|
| 43 网格 px（≈2.48 相机 px，报告口径） | 0.868226 | 0.004759 | 0.005381 | +13.1% |
| 688 网格 px（≈39.70 相机 px，优化器目标） | 0.992544 | 0.783547 | 0.854201 | +9.0% |

150 步重跑（同一 `StepBConfig`，种子 0，CPU）复现权重效应：

| 权重 w_u / w_e | EE @43 px | EE @688 px |
|---|---|---|
| 0.4 / 0.6 | 0.004759 | 0.783547 |
| 0.2 / 0.8 | 0.006207 | 0.852235 |
| 相对变化 | **+30.4%** | **+8.8%** |

原始离线扫描记的是 +32.2%（0.004456 → 0.005891，锚点用 `resolve_zero_order_center`），与重跑的 +30.4% 同量级；差 2 个百分点来自 43 px 窗口对锚点与相位微差的敏感性。旁证：

- 同一 0.2/0.8 配置，实验系统保存相位与离线重跑在 **688 px 相差 0.2%**（0.854201 vs 0.852235），在 **43 px 相差 15%**（0.005381 vs 0.006207）。实验系统那次求解 loss 末值 0.2453、离线 0.2482，差异极小却足以让 43 px 数字跳动 15%。
- 43 px 窗口只覆盖形状特征中心的一小块（目标宽 688 px 的 6%），因此它测的不是"能量是否进目标"，而是"中心一小块有多亮"。

结论：报告的 +32% 是**指标窗口与优化目标不同步**造成的口径伪影（16× 尺度错位），不是物理增益。

### 3.2 平背景底：实验 raw EE 的分母 99% 是底噪

| 项 | run1 | run2 |
|---|---|---|
| 全帧中位数 | 15.00 ADU | 15.00 ADU |
| 落在中位数 ±2 ADU 的像素占比 | 99.6% | 99.6% |
| 平底贡献的全帧能量占比 | 99.3%（before） | 99.8%（before） |
| before EE：raw → 去背景 @40 px | 0.008144 → 0.327210 | 0.008874 → 0.371230 |
| shaped EE：raw → 去背景 @40 px | 0.005029 → 0.214058 | 0.005518 → 0.240515 |
| 同轮 shaped/before（去背景） | 0.654 | 0.648 |

两点推论：

1. 实验 raw EE 的分子是信号、分母主要是 15 ADU 平底，因此它随**信号级**变化、而不只是随能量分布变化（§3.3 用的就是这一点）。
2. 去背景后同轮 shaped/before 仍为 0.654/0.648（−34.6%/−35.2%），与 raw 的 −38.2%/−37.8% 同向同量级——**同轮 ΔEE < 0 不是背景造成的**。

### 3.3 曝光 / 信号级：跨轮 +9.7% 可用信号级完整解释

| 项 | before | shaped |
|---|---|---|
| 标称曝光 0.05 → 0.08 ms | ×1.60 | ×1.60 |
| 实测峰值增益（run1 → run2，去平底） | **1.0859** | **1.1036** |
| run1 EE × 增益 = 预测 run2 EE | 0.008811 | 0.005499 |
| run2 EE 实测（以 before 帧中心为锚） | 0.008874 | 0.005496 |
| 重投影残差 | **+0.7%** | **−0.0%** |
| 跨轮实测变化 | +9.0% | +9.6% |

即：**把权重完全保持不变**，只把 run1 的信号部分按实测峰值增益放大 1.086×/1.104×，就能把 run2 的 raw EE 复现到 1% 以内。跨轮 shaped 的 +9.7% 因此与权重无关，是信号级（曝光链路）效应。数值上它恰与模型同窗口的 +8.8% 接近，但两者成因不同——不能当作"模型与实验一致"的证据。

两条排除项：两轮曝光上限探测为 **0.1048 ms（run1）/ 0.1008 ms（run2）**，last safe 均 0.0800；实测峰值只到满量程的 51%/30%（before）与 28%/30%（shaped），全程未饱和，因此曝光的影响不通过截幅进入 EE。

### 3.4 沉降超时：共模，不能解释符号

日志（UTF-16 带 BOM，脚本按 BOM 解码）里 `settle criterion not met ... settled=False (timeout)` 共 **4 处**：

| 轮次 | 帧 | 时长 / 探测数 / 峰值 / FWHM |
|---|---|---|
| run1 | before | 7.20 s / 4 probes / peak 2042 / 15.8 px |
| run1 | shaped | 8.21 s / 8 probes / peak 1175 / 16.4 px |
| run2 | before | 7.63 s / 7 probes / peak 2190 / 15.8 px |
| run2 | shaped | 7.33 s / 7 probes / peak 1132 / 16.2 px |

两轮 before 与 shaped **都**超时，属共模：它降低单帧指标可信度，但不会单独把 ΔEE 的符号翻过来。帧内是否仍在弛豫无法离线重建（没有 settle 过程中的中间帧），因此本报告把它记为未消除的精度项，而不是归因项。判据本身（`--settle-s 0.5 --max-wait-s 6.0`、`n_stable=3`）未作任何放宽。

### 3.5 冻结像差 / 物理预测模型残差：绝对水平偏高 3 倍左右

实验系统 `stage_shape` 实际传入的冻结像差是 `np.zeros((256,256))`，孪生前向同样不含实验系统静态像差；模型用高斯腰斑 + 硬边方形目标，不含散射、噪声与像素 MTF。结果是窗口内能量占比的绝对水平系统性偏高：

| 帧 | 模型 @688 px | 实验去背景 @40 px | 比值 |
|---|---|---|---|
| before（零相位） | 0.9925 | 0.327 / 0.371 | 3.03× / 2.68× |
| shaped run1 | 0.7835 | 0.214 | 3.66× |
| shaped run2 | 0.8542 | 0.241 | 3.55× |

另有一条几何侧的旁证：实验 shaped 特征在 10% 峰值阈值的包围盒是 **33×39 / 36×40 px**（大致与 40 px 目标同宽），但 2% 阈值下是 **55×76 / 58×69 px**——软边裙边超出 40×40 ROI，模型里那条硬边方形的裙边不会这样溢出。这解释了"绝对值偏高"的一部分，但无法离线定量拆成"静态像差 / 散射 / 软边 / 噪声"各占多少。

（`bench_geometry.json::calibration_notes` 里 tilt 交叉检查给出 7.2531 cam px/model px 并自标 UNTRUSTWORTHY；本报告采用的 0.9231 属 `method="sweep"`，与实验 shaped 特征宽 33–40 px ≈ 43×0.923 自洽，故不改动几何。）

## 4. 未解释残差（明确声明）

以下四项**本轮不能归因**，不并入上面的分解：

1. **同轮 ΔEE 的绝对差距**：模型在 688 px 预测窗口能量保留 79%（0.4/0.6）/ 86%（0.2/0.8），实验去背景只保留 65% / 65%。实验多损失 **14–21 个百分点**。候选原因是实验系统静态像差未进模型、软边裙边被 ROI 截断、settle 超时帧未达稳态；三者都无法用现有离线数据分离。
2. **曝光链路非线性**：标称曝光比 1.6×，实测信号级只 1.086×/1.104×。中间经过相机曝光设置/增益/位深链路，具体环节未定位（不影响 §3.3 的结论——那里用实测增益，不用标称值）。
3. **超时帧的真实相位状态**：没有 settle 过程的中间帧，无法重建 4 帧中每次采集时的实际 LCOS 响应。
4. **物理预测模型绝对偏高的构成**：3.0–3.7× 的总体偏高无法拆项。

## 5. 硬门与结论

判据保持 **40×40 相机 px ROI 的 EE**（`square_metrics_at_zero_order`，与 runbook 同源）：

| 轮次 | before | shaped | ΔEE | 同轮判定 |
|---|---|---|---|---|
| run1（0.4/0.6, 0.05 ms） | 0.008144 | 0.005029 | **−0.003114** | 未改善 |
| run2（0.2/0.8, 0.08 ms） | 0.008874 | 0.005518 | **−0.003356** | 未改善 |

- 权重从 0.4/0.6 切到 0.2/0.8：模型在优化器真正使用的 688 px 窗口只 +8.8%，实验跨轮 +9.7% 可被信号级完整解释 → **不声称权重调整改善了封装能量**。
- CV/flat 的两轮小幅改善不作为效果结论（本报告不引用它们）。
- `retest_20261203.md` 的负面结论维持不变；本轮只是把"+32% vs +9.7%"这个表面失配定位为口径问题。

## 6. 同曝光 A/B 复测方案（未执行）

要判定权重是否真的改变实验 EE，必须**锁同一曝光**把权重单独隔离。runbook 没有 `--exposure-lock-ms`（该参数只存在于 `airy_sameexposure_capture_20261201.py` / `direction_amplitude_abba_capture_20261201.py`），因此用固定 `--exposure-ms` + 峰值比自检替代。

两次设备运行（A = 对照 0.4/0.6，B = 试验 0.2/0.8），除权重外参数完全一致：

```powershell
# A：对照（默认权重）
.\.venv\Scripts\python.exe -X utf8 scripts/slm/model_in_loop_hw_runbook.py --stage shape --out data/model_in_loop_hw --region 256 --far-field-size 4096 --collect-disc 262 --zernike-radius 262 --illumination-radius-px 262 --pupil-center 1050,712 --target-cam-px 40 --shape-iterations 150 --weight-uniformity 0.4 --weight-efficiency 0.6 --exposure-ms 0.08 --frames 3 --discard 3 --settle-s 0.5 --max-wait-s 6.0

# B：试验（EE 权重）
.\.venv\Scripts\python.exe -X utf8 scripts/slm/model_in_loop_hw_runbook.py --stage shape --out data/model_in_loop_hw --region 256 --far-field-size 4096 --collect-disc 262 --zernike-radius 262 --illumination-radius-px 262 --pupil-center 1050,712 --target-cam-px 40 --shape-iterations 150 --weight-uniformity 0.2 --weight-efficiency 0.8 --exposure-ms 0.08 --frames 3 --discard 3 --settle-s 0.5 --max-wait-s 6.0
```

执行后分析（两个分析脚本都是固定 stamp，无 CLI，需把新 stamp 填进常量）：

- `scripts/slm/analyze_retest_20261203.py::RUNS` 增加 A/B 两组（`stamp` / `weights` / `exposure_ms`），复算 `analysis.json`；
- 或用 `scripts/slm/analyze_shortloop_20261203.py`（改 `STAMP`）。

预登记判据（执行前固定，不得事后改）：

| # | 检查 | 通过条件 | 不通过时 |
|---|---|---|---|
| 1 | 曝光是否真的锁住 | 两轮 before 峰值占比之差 ≤2% | 结果作废，重测 |
| 2 | settle | 记录 4 帧是否 timeout；判据不放宽 | 照实标注为低可信帧 |
| 3 | 硬门（40×40 ROI EE） | 同轮 ΔEE > 0 | 维持负面结论 |
| 4 | shaped 绝对水平 | B 的 shaped EE ≥ 0.005518（两轮历史最好） | 权重无效 |
| 5 | A/B 差 | B − A 的 shaped EE ≥ +5%（模型同窗口预测 +8.8%） | 权重无效 |

**本轮未执行**：需要人工释放 SLM #1 与 Daheng CCD 占用后另起一次设备会话；本报告全程离线，未打开任何设备、未修改原始数据与历史报告。

## 7. 复现与门禁

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/slm/attrib_ee_mismatch_20261204.py --reoptimize
# EXIT=0
.\.venv\Scripts\ruff.exe check scripts/slm/attrib_ee_mismatch_20261204.py
# All checks passed!
```

脚本控制台输出（节选，完整输出见运行日志）：

```
=== 40x40 相机 px 硬门（官方口径 square_metrics_at_zero_order） ===
  run1_default: toward EE 0.008144 -> shaped 0.005029  dEE -0.003114
  run2_ee_weight: toward EE 0.008874 -> shaped 0.005518  dEE -0.003356
  shaped 跨轮: 0.005029 -> 0.005518  (+9.7%)

=== 硬件帧背景（EE 分母被平底主导） ===
  run1_default before: median 15.00 ADU, ±2ADU 占 99.6%, 平底占全帧 99.3%
    40px 去背景: before 0.327210 -> shaped 0.214058 (-34.6%)
  run2_ee_weight before: median 15.00 ADU, ±2ADU 占 99.6%, 平底占全帧 99.8%
    40px 去背景: before 0.371230 -> shaped 0.240515 (-35.2%)

=== 模型 EE（保存相位，窗口宽度扫描，零级锚点） ===
  run1_default: as-reported(43px) shaped 0.004759, matched(688px) shaped 0.783547
  run2_ee_weight: as-reported(43px) shaped 0.005381, matched(688px) shaped 0.854201
  before(as-reported) 0.868226; before(matched) 0.992544
  跨轮 shaped (as-reported 43px): 0.004759 -> 0.005381 (+13.1%)
  跨轮 shaped (matched 688px):   0.783547 -> 0.854201 (+9.0%)

=== 复现预算扫描（150 iters，双权重，双窗口） ===
  w=[0.4, 0.6]: ee_as_reported 0.004759, ee_matched 0.783547
  w=[0.2, 0.8]: ee_as_reported 0.006207, ee_matched 0.852235
  权重 0.4/0.6 -> 0.2/0.8: as-reported +30.4%, matched +8.8%

=== 曝光 / 信号级重投影（固定背景底） ===
  before: gain 1.0859, EE1 0.008144 -> 预测 0.008811 / 实测 0.008874 (实测 +9.0%, 重投影残差 +0.7%)
  shaped: gain 1.1036, EE1 0.005015 -> 预测 0.005499 / 实测 0.005496 (实测 +9.6%, 重投影残差 -0.0%)

=== 沉降：settle 行 8 条, settled=False(timeout) 4 处 ===
  shape_shortloop_20261203.err.log: exposure ceiling probed from the image: 0.1048 ms (last safe 0.0800 ms, saturated at 0.1600 ms)
  shape_retest_20261203.log: exposure ceiling probed from the image: 0.1008 ms (last safe 0.0800 ms, saturated at 0.1600 ms)

写入: data\debug\attrib_ee_mismatch_20261204\attribution.json
exit 0
```

机读结果：`data/debug/attrib_ee_mismatch_20261204/attribution.json`（硬件/模型/曝光/沉降/重跑五块）与 `reopt_metrics.json`（150 步重跑缓存，`--reoptimize` 才会重建，约 5.5 min CPU）。
