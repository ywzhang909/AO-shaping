# B 线：冻结物理预测模型重拟合与独立验证计划（2026-11-27）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/validate_b_model_refit_20261127.py`](../../../scripts/slm/validate_b_model_refit_20261127.py)
> **数据/关联脚本**: [`scripts/slm/zero_phase_recapture_20261127.py`](../../../scripts/slm/zero_phase_recapture_20261127.py)
> **数据/关联脚本**: [`scripts/slm/judge_zero_phase_refit_20261127.py`](../../../scripts/slm/judge_zero_phase_refit_20261127.py)
> **数据/关联脚本**: [`scripts/slm/estimate_zero_phase_sigma_20261127.py`](../../../scripts/slm/estimate_zero_phase_sigma_20261127.py)
> **数据/关联脚本**: [`scripts/slm/diagnose_zero_phase_exposure_20261127.py`](../../../scripts/slm/diagnose_zero_phase_exposure_20261127.py)
> **数据/关联脚本**: [`scripts/slm/audit_anchor_normalization_20261127.py`](../../../scripts/slm/audit_anchor_normalization_20261127.py)
> **数据/关联脚本**: [`scripts/slm/diagnose_anchor_efficiency_20261128.py`](../../../scripts/slm/diagnose_anchor_efficiency_20261128.py)
> **数据/关联脚本**: [`scripts/slm/rejudge_zero_phase_light_drift_20261128.py`](../../../scripts/slm/rejudge_zero_phase_light_drift_20261128.py)
> **数据/关联脚本**: [`scripts/slm/zero_phase_recapture_retry_20261127.py`](../../../scripts/slm/zero_phase_recapture_retry_20261127.py)
> **运行环境**: 硬件
> **说明**: B 线冻结物理预测模型重拟合与独立验证计划，含五项验收判据与短链路采集设备占用记录
<!-- provenance:end -->

> **状态**：第 1–4 项已完成（门禁 ok / 短链路采集 / 派生数据集 / `--adaptation full` 重拟合），
> 第 5 项独立验证进行中；第 6 项接入 driver 需用户再次明确授权。
> **优先级**：B > A > C（见 `time_to_target_report_20261127.md` §五）。A 线（指标与目标函数）离线并行推进，不占设备。
> **设备**：Santec SLM-200 #1 + Daheng MER2-507-23GM；串行占用，变体间 200 s 冷却，严格报告开关时刻。

## 摘要

15:56 origin 修复后重采已证明 `origin_xy` 同步是必要前提，但模型 CV 降到 0.056 时实测仍停在 1.4514（残差约 26×）。离线复算进一步给出三项不可信证据：① 零相位模型峰 92.1 vs 实测 1873.6（约 20×）；② 模型最优相位去背景核心峰仅 6.0 counts、框内能量 1.9%（"暗解"）；③ 相位整体缩放 k=0.2→1.3 无任何单一 k 同时匹配实测峰与 CV。因此下一轮不调 lr / 起步 / 冻结参数，先重拟合并独立验证冻结物理预测模型。

## 验收判据（硬性，全部满足才算 B 通过）

| # | 判据 | 当前值 | 目标 |
|---|------|--------|------|
| 1 | 零相位框内峰值 | 模型 92.1 / 实测 1873.6 | 相对误差 ≤ 20%（同一相机窗、同一曝光） |
| 2 | 未参与拟合相位的去背景峰值 | 模型最优 6.0 / 实测最优 875 | 同时复现峰值量级与排序 |
| 3 | 空间形态 | 模型把光摊到背景 | 未参与拟合相位上 Pearson 相关 / 归一化剖面一致 |
| 4 | 能量重分配 | 模型 E(box)=1.9% / 实测 7.6%（61 px 窗） | 未参与拟合相位上趋势一致且方向正确 |
| 5 | signed-probe 方向相关 | 历史门：中位数 ≥ 0.5 | 保留该门；不通过不进入闭环 |

> 只拟合 CV、或只找一个相位缩放 k，**均不算 B 通过**。拟合用相位与验证用相位必须互斥；验证相位不得参与任何调参。

## 任务项

| # | 任务 | 状态 | 设备 |
|---|------|------|------|
| 1 | 冻结 `transfer/` 工具版本并记录 commit / 文件哈希 | 完成 | 无 |
| 2 | 盘点 2026-11-04 原拟合数据与今日重采数据中可复用的相位-帧对，划分拟合集/验证集（起点：`data/debug/slm_transfer/multishape_nogs_20261104/p20261104/{capture,fit,model640}`，今日重采 `data/debug/time_to_target_20261127_originfix/r1_hist/phase`） | 完成（采集 manifest 自带 split：calibration 10 / train 6 / validation 6） | 无 |
| 3 | 短链路采集：零相位 + 若干已知相位（含 signed probe），0.08 ms 无饱和，12-bit | 完成 | SLM #1 + CCD |
| 4 | 用 `--adaptation full` 重拟合 `defocus_diopter / amplitude_center/width / Noll 5–11` 以及 gain/背景/相位标度 | 完成 | 无 |
| 5 | 在未参与拟合相位上独立验证 5 项判据 | 进行中 | 无（复用第 3 步数据） |
| 6 | 若 B 通过：把新 checkpoint 接入闭环 driver，再测到目标时间 | 待办，需授权 | SLM #1 + CCD |
| 7 | 若 B 失败：降级 C，换短链路重新系统辨识 | 后备 | 需授权 |

## 执行细则

1. **工具版本冻结**：`src/ao_shaping/tools/slm/transfer/{capture,fit,validate,adaptation,optical_probe}.py` 目前有其他会话并发改动，且 CLI 正在扩展（新版 `fit.py` 已含 `radiometry`、`--learn-geometry`、`--learn-psf`、validation/test 划分；`validate.py` 有两套 CLI 定义）。**动手前先记录这些文件的 `git rev-parse HEAD` 与 blob hash，并以当日 `--help` 输出为准**；不要在他人改动中途跑拟合。
2. **采集参数**：沿用今日已验证的 0.08 ms 中速档（无饱和）与 12-bit 契约；`spot_xy` 以同帧实测光斑为准，driver 的 `origin_xy` 同步补丁必须生效；每个相位保留原始帧、曝光元数据与设备日志。
3. **拟合**：当前 checkpoint 是 `data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model640/frozen_parameters.json`（由 `scripts/slm/shape_transition_timing_20261106.py:68` 指定）。命令形态 `.venv/Scripts/python.exe -m ao_shaping.tools.slm.transfer.fit --dataset <...> --checkpoint <...> --out <...> --adaptation full`，实际参数以 `--help` 为准；不要用会自动挑选"验证集"的默认划分掩盖过拟合，显式指定哪些相位进拟合集、哪些进验证集。
4. **独立验证**：在验证集相位上跑同一物理预测前向，强制同窗、同掩膜、去背景口径；按上表逐条出具数值，任一不通过即判 B 失败。
5. **设备纪律**：实验前先跑光路门禁（`ao-optical-path-calibration` 六步 + `optical_path_record.json`）；回复中必须报告占用/释放时刻与是否正常关闭；不占激光。

## 风险与红线

- **数据不可复用**：短链路 capture 目录中断后必须删目录重跑（历史坑）；不要复用 transfer 旧 capture 目录。
- **不修改共享核心**：本任务不改 `scripts/_common/provenance.py`、不改 `FrozenDefocusForward` 类默认行为、不改其他 lane 正在改写的 `transfer/` 源文件；结果与脚本以新文件落盘。
- **设备授权**：本计划本身不授权实验。第 3、6、7 项开始前须用户明确确认。
- **提交**：共享工作树有并发会话，提交须按 `git diff -U0 HEAD` 拆 hunk，逐路径 add，不提交他人改动。

## 产物清单（预期）

- `data/debug/model_refit_20261127/`：采集帧、拟合集/验证集清单、拟合 checkpoint、验证指标 JSON。
- 报告增补：`time_to_target_report_20261127.md` §五验收表回填实测值，并附 B 通过/失败裁定。

## 执行记录（2026-11-27，离线拟合完成）

### 设备占用与释放（本机时间）

| 时段 | 设备 | 动作 | 结果 |
|---|---|---|---|
| 17:06:58–17:08:43 | SLM #1 + Daheng cam 0（12-bit） | B 线前置光路门禁 `model_refit_gate_20261127` | `verdict=ok`、peak 1436.5 < 阈值 3890.25、正常释放 `closed_normally=true`；记录 `data/debug/optical_path_probe/model_refit_gate_20261127/20261127_090658Z/` |
| 17:13:12–17:18:17 | SLM #1 + Daheng cam 0（12-bit） | 短链路采集 22 相位 | exit 0、锁持有 305.0 s、17:18:17 正常释放（`release_error` 空）；采集记录 `data/debug/model_refit_20261127/short_chain_1/model_refit_capture_record.json` |

激光全程未占用；门禁与采集均串行、无并行设备进程。

### 工具版本冻结

| 项 | 值 |
|---|---|
| git HEAD | `8e5116f5bf8aa7f4f041147874bd63b46630fa15` |
| capture.py sha256 | `ec50db0e2880724fc67f9b4b8994257c8c85de5d8ec7de1fbb5d2c23603c7035` |
| fit.py sha256 | `0bab4944e5860ce4bb56a37b105988e70a93b650bf4d09e16da94ca9d8c50c1e` |

### 采集与拟合产物

| 路径 | 内容 |
|---|---|
| `data/debug/model_refit_20261127/short_chain_1/` | 原始 22 相位帧（reference_start/end + 8 signed ramp + 12 probe），manifest split：calibration 10 / train 6 / validation 6；起步曝光 0.08 ms，自适应至 0.16 ms（峰值 ≤ 2921，无饱和） |
| `data/debug/model_refit_20261127/short_chain_1_fit/` | 验证/拟合用派生目录：manifest 每行补 `full_scale=4095`，帧用硬链接复用原始 npz（不改原始 capture） |
| `data/debug/model_refit_20261127/fit_full_1/` | `--adaptation full --device cpu` 拟合输出；selected iteration 78、train loss 0.2565、结果见 `result.json` |

### 关键坑：manifest 缺 `full_scale`

`fit.valid()` 对无 `full_scale` 的 manifest 行按 8-bit 满量程 255 判定峰值，12-bit 帧（峰值 ~1800–2900）全部被判无效，报 `ValueError: both ramp axes required`。修法：派生目录补 `full_scale=4095`，**不改 `capture.py`**（他人在改的共享文件）；原始 capture 目录保持不动。

### 拟合参数变化（初值 → 新值）

| 参数 | 初值（11-04 checkpoint） | 重拟合值 |
|---|---|---|
| origin | (1301.63, 939.52) | (1223.65, 1103.93) |
| defocus_diopter | 见原 checkpoint | -0.0171 |
| gain | 见原 checkpoint | 2377.32 |
| bias_counts | 见原 checkpoint | 20.61 |

> 新 origin 已接近今日同帧实测零点 (1228, 1105)，说明重拟合方向正确；但 B 是否通过仍以第 5 项 5 判据独立验证为准。

### 第 5 项独立验证：第 1 轮（`fit_full_1`）未通过

验证脚本：`scripts/slm/validate_b_model_refit_20261127.py`（新建、纯离线）；产物：`data/debug/model_refit_20261127/b_validation_20261127.json`。

| 判据 | 阈值 | 实测 | 裁定 |
|---|---|---|---|
| 1 零相位 61 px 框内峰值相对误差 | ≤ 20% | `reference_start` 模型 4572.9 vs 实测 1774.7（+157.7%）；`reference_end` 4743.6 vs 2495.7（+90.1%） | **FAIL** |
| 2 未参与拟合相位去背景峰值 | 比值 [0.5,2]、Spearman ρ≥0.7 | 几何均值比 1.059；ρ=0.943 | PASS |
| 3 空间形态（Pearson / 归一化剖面） | 中位 ≥0.5 | 0.756 / 0.847 | PASS |
| 4 能量重分配趋势 | 趋势 Pearson ≥0.5、平均比值 [0.5,2] | 0.926 / 0.994 | PASS |
| 5 signed-probe 方向相关 | 中位 ≥0.5 | 8 ramp 余弦中位 1.000 | PASS |

**总判定：4/5 通过，`b_passed = False`（计划要求 5/5 全满足）。**

根因诊断：拟合前 checkpoint 的 `sigma_ccd_px = 0.0`（冻结为「无模糊」），重拟合也未学习 PSF → 模型零相位 PSF FWHM 约 5 采样点、实测约 8 采样点，模型光斑偏窄偏高；同窗平均能量比仅 1.14 / 1.03，说明是 **PSF 宽度未拟合**，不是整体增益爆炸。脚本额外自检：对 12 个参与拟合相位，其预测与 `fit_full_1/iteration_0078.npz` 逐点最大绝对差 = 0.0，证明验证口径与拟合产物完全一致。

> 后续动作（第 2 轮）：`fit.py` 已内建 `--learn-psf / --psf-sigma-init / --psf-sigma-max`，PSF sigma 只从 calibration 零相位帧估计，不碰 validation。重拟合到新目录 `fit_full_2` 后按同一脚本复验；若判据 1 仍失败则停止调参，交给主 agent 决策（降级 C）。

### 第 5 项独立验证：第 2 轮（`fit_full_2`，加学 PSF）仍未通过

PSF sigma 仅由 calibration 零相位帧估计（新脚本 `scripts/slm/estimate_zero_phase_sigma_20261127.py`，产物 `zero_phase_sigma_20261127.json`）：`reference_start` σ_iso=6.993、`reference_end` σ_iso=6.822 CCD px，合并 `--psf-sigma-init=6.908`；`--psf-sigma-max=12` 留余量避免优化器贴边，train/validation 均未参与选参。

| 判据 | fit_full_1 | fit_full_2 | 裁定 |
|---|---|---|---|
| 1 零相位框内峰值相对误差 | +157.7% / +90.1% | **+44.1%**（ref_start；ref_end +6.3%） | **FAIL**（门限 20%） |
| 2 去背景峰值 | 比 1.059 / ρ=0.943 | 比 0.632 / ρ=1.000 | PASS |
| 3 形态 | 0.756 / 0.847 | 0.954 / 0.978 | PASS |
| 4 能量重分配 | 0.926 / 0.994 | 0.909 / 0.994 | PASS |
| 5 方向相关 | 1.000 | 1.000 | PASS |

**总判定仍为 `b_passed = False`（4/5）。** 拟合：同一 fit.py（sha256 `0bab49…` 未变），`--adaptation full --learn-psf`，exit 0、selected iteration 100、train loss 0.0962、学到 `sigma_ccd_px=5.0566`（未贴上界）；产物 `b_validation_20261127_fit2.json`。

判据 1 剩余偏差诊断（`reference_start`）：峰值比 2557.3/1774.7=1.441，FWHM 比 7/8=0.875 采样点，窗内平均能量比 1.062；而 `reference_end` 峰值比仅 1.063。**两帧曝光只差约 4%，实测峰值按单位曝光归一化后却差约 35%，模型两帧自洽（约 3.7%）** → 更像采集/记录侧问题（功率漂移或曝光记录不一致），不是 PSF 宽度/增益残余。已停止调参（避免 validation 调参），转离线诊断；若无法离线裁定，将给出最小重采方案并先请用户授权，不自行占设备。

### 判据 1 残余偏差根因诊断（离线，已钉死）

产物：`scripts/slm/diagnose_zero_phase_exposure_20261127.py`、`data/debug/model_refit_20261127/zero_phase_exposure_diag_20261127.json`（85.7 KB）。

| 假设 | 关键证据 | 裁定 |
|---|---|---|
| A 曝光记录错误 | 要解释 +44.1% 需 44% 曝光误差；实测同档三帧回读曝光完全相同、probe vs 主帧速率偏差中位 3.87%/最大 11.56%、主帧零饱和 | **排除** |
| B 真实光强漂移 | 同一零相位状态：峰速率 22183→30068 counts/ms（**1.355×**）、框内能量速率 1.895M→2.625M（1.385×）、全帧净通量 10.48M→12.91M（1.232×，去趋势 1.311）；起始前 2.49 s 的 `light_check` 比起始帧高 28.6%；行内峰跳动中位 1.053× | **主导** |
| C 模型峰型残余 | 模型两帧速率 31967/31959 counts/ms（相对差 −0.024%）；α 归一后峰残差 +5.65%/+6.86%；FWHM 8 vs 7 采样点 | **上界 ≈6.9%** |

可乘性分解：`1.355（光强）× 1.069（峰型）= 1.448 ≈ 实测 1.441`。按同时刻光强归一后判据 1：按峰速率比 1.355 归一 **+6.3%**、按框内能量比 1.385 归一 **+4.0%**、按全帧净通量比 1.232 归一（最保守）**+17.0%**，**均 <20%**。与 `b_validation_20261127_fit2.json` 交叉核对最大相对差 3.26e-8。

**结论：判据 1 的 FAIL 是采集期间光强漂移造成，不是模型失配或曝光错录；模型无需继续重拟合。** 但现有 22 样本没有可信的同时刻光强锚点，无法在现有数据上干净重判判据 1。诊断给出最小补采方案（`verdict.recapture_plan`）：3 组平面相位 burst × ≥5 帧、每组前后 verify_light、按 anchor → zero → anchor 与 ramp/probe 交错、固定曝光 fraction≈0.45（约 0.06 ms，禁用 0.16 ms）、burst 间离散 ≤10%；判据 1 改为按同时刻监视归一化后 ≤20%。**该补采需用户授权；脚本离线备妥后再提交实验清单。**

> 口径修正：先前笔记中的「全帧净通量比 1.384」实为 **61 px 框内能量速率比（本次 1.385）**；整帧真值是 **1.232**。引用时勿混用。

### 实验清单（脚本已离线自检通过，待用户授权）

脚本：`scripts/slm/zero_phase_recapture_20261127.py`（默认 plan-only，`--execute` 才开设备）、`scripts/slm/judge_zero_phase_refit_20261127.py`（离线重判，一条命令出结论）。ruff exit 0、`--self-check` 精确复现已知数值、BOM/CRLF/术语门禁全过；本会话未打开任何设备。

| 项 | 内容 |
|---|---|
| 输出目录 | `data/debug/model_refit_20261127/zero_phase_recapture_1/`（必须不存在，存在则拒绝，exit 2） |
| 设备 | SLM #1 + 大恒 cam 0 独占；激光不由脚本控制，沿当前出光状态，不开/不关/不调功率 |
| 帧序列 | 15 个块（3 组 zero burst × 5 帧 + 6 个 anchor 块 × 2 帧，`anchor → zero → anchor` 交错）+ 6 次 `verify_light` = 27 帧 + 2 帧诊断读数；组内 1 帧作参考、其余 4 帧作重复测量 |
| 曝光协议 | 种子 0.06 ms → `exposure_adapt` 把零相位峰值定到 fraction≈0.45，落带 0.05–0.07 ms 后整段冻结；禁用 0.16 ms；逐帧断言回读与请求差 ≤0.5 µs；锚帧 ≥90% 满量程则乘性下调到 ~60% 并重断言 |
| 设备锁 | 开跑前 `wait_until_idle`；持锁到采集结束，释放时刻与耗时写入 `recapture_record.json`，`finally` 必释放 |
| 占用估计 | 约 82 s（典型）、最坏约 106 s |
| 中止路径 | ① 无光 → 保留数据、释放设备、exit 3；② 曝光阶梯不收敛/回读超差 → exit 5；③ Ctrl+C/异常 → `finally` 释放并写 abort 记录；④ 成功则核对实际帧数 == 计划帧数 |
| 落盘 | `manifest.json`（`full_scale=4095`）、`sample_*.npz`、`config.json`、`light_check_*.json`、`recapture_record.json` |
| 重判 | `.venv/Scripts/python.exe scripts/slm/judge_zero_phase_refit_20261127.py` → `data/debug/model_refit_20261127/zero_phase_judgement_20261127.json`；判据 1 按同时刻 anchor 速率归一后 ≤20%、burst 间离散 ≤10% |

待确认：判据 1 的绝对光强仍需人工确认激光档；`L` 会逐 burst 记录，若持续 <0.7 或 >1.4 需先确认与拟合会话同一档。判据 2–5 不依赖参考帧光强，无需重跑。

### 补采执行与重判（2026-11-27 晚，用户授权后）

设备占用（本机时间）：**20:32:39–20:34:22**，SLM #1 + 大恒 cam 0 独占，持锁约 103 s；`recapture_record.json`：`status=completed`、`abort=null`、`acquired_frames=27`、`exposure_ms=0.06`、回读最大偏差 0 µs、`lock_released_utc=2026-11-27T12:34:22.592Z`。激光未由脚本控制、未占用，设备正常释放。

| 项 | 结果 |
|---|---|
| 产物 | `data/debug/model_refit_20261127/zero_phase_recapture_1/`（9 行 manifest：zero 3 / anchor 6，全部 `full_scale=4095`，曝光统一 0.06 ms） |
| 重判 | `data/debug/model_refit_20261127/zero_phase_judgement_20261127.json`；曝光回读 PASS、近饱和否、采样窗偏移 0.34 px、burst 间离散 9.17% PASS |
| 判据 1 | burst 1 −21.41% **FAIL**、burst 2 −12.25%、burst 3 −18.98%；最大绝对残差 21.41% > 20%；raw 口径最大 19.37% |
| 光强锚 | L=0.641 / 0.636 / 0.647（稳定但持续低于脚本标注的可信下界 0.7）；模型零相位 31752.1、锚点 31375.0 counts/ms；`verify_light` 从 32850 降到 23030 counts/ms（本轮内掉约 30%） |

**裁定暂缓**：21.41% 只超出门限 1.41 个百分点，且锚点 L 低于可信区间、burst 内帧间离散达 10.6%/25.6%/21.9%、光强在 103 s 内掉 30%。正在离线核查「用不同相位的锚点峰给零相位归一」是否引入系统偏差；在核查完成前，不据这次 FAIL 宣布 B 失败，也不接入 driver。

### 离线审计：官方 FAIL 由 `anchor` 相位输入造成

产物：`scripts/slm/audit_anchor_normalization_20261127.py`、`data/debug/model_refit_20261127/anchor_normalization_audit_20261127.json`（只读，未改 judge 结论、未占设备）。相关 commit id（补采记录中的 git HEAD）：`7ba198a8d4936c3261a1e54d29e961508e856636`。

| 检查 | 数值 | 结论 |
|---|---|---|
| 相位输入 | 判据合成相位 vs 落盘显示相位 RMS 1.2488 rad；模型 `anchor` 速率 31375.0 → 26290.7 counts/ms（+19.3%） | `L` 被压低 16.2%，官方 −21.41% FAIL 不可信 |
| 旧会话比值 | `L_old_anchor(显示相位)`=0.6523；`L_old_zero`=0.7181 / 0.9437 | 旧 `anchor` 非同刻，只作旁证 |
| `anchor` 代理 | 新会话实测 `anchor/zero`=0.8138；显示相位模型 `anchor/zero`=0.8280（差 +1.74%） | 显示相位输入下 `anchor` 可作同刻光强比 |
| 修正后判据 1 | 残差 −6.22% / +4.72% / −3.31%（最大 6.22%）；raw 口径最大 3.94% | 残差过 20% 阈值 |
| 数据质量 | `verify_light` 32850→23030（−29.9%）；`burst` 内帧间离散 10.6%/25.6%/21.9%；`burst` 间离散 10.94 个百分点 | 不过前置门 |

**总判定：INCONCLUSIVE。** 修正 `anchor` 相位输入后判据 1 残差本身过阈值，但 `verify_light` 与 `burst` 内离散不满足稳定性前置门，不能干净裁定 B；`L` 过界下界 0.653。同相位零相位参考不能作为绝对光强比的输入（残差退化为 `model/ref−1`），只能作稳定性门与坏帧剔除。

| 改进对象 | 内容 |
|---|---|
| 算法 | 无（本轮未改算法；`judge` 的 `anchor` 相位输入修正为后续待做改动） |
| 实验流程 | 新增只读审计脚本；固化「先与 judge JSON 逐位对表（容差 1e-9）→ 再修正读数」流程；把 `verify_light` 与 `burst` 内帧间离散从只报告升级为前置门；给出最小重试协议（`anchor` 相位用显示台阶、`anchor` 实测/模型比差 ≤5%、`verify_light` 起止差 ≤10%、`burst` 内离散 ≤10%、3 `burst`×7 零帧、曝光 0.06 ms 带 0.05–0.07 ms） |

### judge 相位修正与复判（2026-11-27 晚）

`judge_zero_phase_refit_20261127.py` 新增 `--anchor-phase displayed|ideal`（默认 `displayed`）：锚帧模型输入改为落盘显示相位（`model_phase` 128×128 按面板 pitch 展开到 640 网格，并逐帧校验 `panel_phase`），`ideal` 模式保留以复现官方数值。

| 项 | 数值 |
|---|---|
| 锚帧模型速率 | `ideal` 31375.0 → `displayed` **26290.7** counts/ms（−16.2%） |
| `L` | 0.641 / 0.636 / 0.647 → **0.7655 / 0.7591 / 0.7724** |
| 判据 1 残差 | −21.41% / −12.25% / −18.98% → **−6.22% / +4.72% / −3.31%**，最大绝对残差 **6.22%**（阈值 20%）→ PASS |
| 光强前置门 | `verify_light` 首末差 −29.9%（32850→23030 counts/ms）FAIL；首检后相邻 +6.2% PASS；`burst` 内帧间离散最大 25.6%（10.6/25.6/21.9%）FAIL；曝光回读 0.00 µs PASS |
| `burst` 间残差离散 | 10.94 个百分点（阈值 10%）→ FAIL |
| 总判定 | **INCONCLUSIVE**（判据 1 自身 PASS，前置门 2/3 未过；原 JSON 未改动） |

产物：`data/debug/model_refit_20261127/zero_phase_judgement_20261127_displayed.json`；`ruff` exit 0、`--self-check` exit 0、term drift 0、未开设备。

| 改进对象 | 内容 |
|---|---|
| 算法 | `evaluate_bursts` 的锚帧模型输入由 `_anchor_grid(size)`（理想连续 `2πx/64`）改为 `_anchor_model_phase(..., mode)`；锚帧模型速率 31375.0 → 26290.7 counts/ms，判据 1 最大绝对残差 21.41% → 6.22%；零相位预测不变 |
| 实验流程 | 新增光强前置门（首末 ≤10%、首检后相邻 ≤10%、`burst` 内离散 ≤10%），未过门总判定强制 `INCONCLUSIVE`；`criterion 1` 的 PASS/FAIL 与总判定分开记录；结果写入新文件，原 JSON 作为证据链不动；`--self-check` 增加 `displayed`/`ideal` 两模式与旧会话 `L` 复现项 |

**结论**：判据 1 在 `displayed` 相位下已过阈值，B 线唯一剩余障碍是光强稳定性（`verify_light` 首末差 29.9%、`burst` 内帧间离散 25.6%）。按审计协议需一次重试，且重试前须加光强稳定性前置检查、把第二锚帧 `ramp_y_64_1` 纳入（要求实测/模型比差 ≤5%）。用户已授权一次重试采集，采集执行器已离线备妥并自检通过，执行结果见本节末（触发光强硬门，INCONCLUSIVE）。

### 判据脚本双锚帧与预热扩展（2026-11-27 晚，用户授权重试后）

`judge_zero_phase_refit_20261127.py` 离线扩展，默认输出改为 `zero_phase_judgement_retry_20261127.json`（旧 JSON 不动）：

| 项 | 实现与验证 |
|---|---|
| 双锚帧 | manifest `axis` 缺失视为 `x`（向后兼容），有 `x`/`y` 按轴分组；`ideal` 模式 y 锚帧用 `2π·y/64`（修正旧 `_anchor_grid` 只给 x ramp）；分轴 `L` 取几何均值 |
| 一致性门 | `anchor_x_y_agreement`：`abs(L_x−L_y)/mean ≤5%`，不过 → `INCONCLUSIVE`；旧数据单轴记 `skipped` 不阻断 |
| 预热排除 | 读数 ≥4 且首值/后续中位 >1.15 → 标 `warmup_excluded`，首末门用第 2 个作起点；旧补采首值 32850 = 后续中位 1.418×，首末门由 −29.9% FAIL 变为 +1.5% PASS |
| 旧数据复判 | 判据 1 仍 **−6.22% / +4.72% / −3.31%**（最大 6.22% PASS）；`burst` 内帧间离散 25.6% 仍 FAIL → 总判定 INCONCLUSIVE；一致性门 `skipped` |
| 验证 | `ruff` exit 0、`--self-check` exit 0（25 项全 PASS）、旧目录复判 exit 0、term drift 0、BOM/CRLF 0、未开设备 |

产物：`data/debug/model_refit_20261127/zero_phase_judgement_compat_check.json`（向后兼容证据链）。

| 改进对象 | 内容 |
|---|---|
| 算法 | 锚帧模型相位由单一 `_anchor_grid` 改为按 `axis` 分组构建；`ideal` 模式补 y ramp；分轴 `L` 用几何均值；旧数据数值零漂移 |
| 实验流程 | 新增双锚帧一致性（≤5%）与预热排除门并纳入总判定；JSON 保留原始 `verify_light` 序列、排除标记与逐轴 `L`；旧证据链不覆盖 |

### 重试采集执行结果（2026-11-27 晚，INCONCLUSIVE）

按授权执行 `scripts/slm/zero_phase_recapture_retry_20261127.py --execute --wait-until-idle 120`，输出目录 `data/debug/model_refit_20261127/zero_phase_recapture_retry_1/`。设备 **22:27:43–22:29:56**（本地时间；SLM #1 + 大恒 cam 0，持锁 121.938 s，`lock_released_utc=2026-11-27T14:29:56.617972Z`，锁已释放），激光未由脚本控制。git HEAD `ef01586e03da91f3f3cd9ef5270cd0e78f25ed3c`；`script_sha256=9ea075c2a568270bc9ea9405b8f5f2501b3fefbbd6180b9464d51c0b3707f305`。

| 项 | 结果 |
|---|---|
| `status` / `abort` | `aborted_light_gate` / `LightGateViolation`（`gate=intra_burst_zero`），采集 13 帧后在 burst 1 中止 |
| 硬光强门 | burst 1 零帧 7 帧 `peak/exposure` 相对极差 **10.9861%** > 10%：`27750 → 27950 → 26683 → 27750 → 26433 → 25850 → 25183 counts/ms`（单调衰减） |
| `verify_light` 首末 | −52.7% > 10%（FAIL）；首检后相邻 n/a；burst 内按 judge 口径 +9.6% PASS。采集器在 burst 1 硬门处提前中止，未进入后续 burst |
| 离线复判（只读，未写入正式 JSON） | 判据 1 最大绝对残差 **−30.53%** FAIL（raw 阈值 −30.30%）；曝光回读 0.00 µs PASS；burst 间离散 0.00% PASS；双锚帧一致性 `L_x=0.694` / `L_y=0.481`，比差 +36.1% FAIL → 总判定 **INCONCLUSIVE** |
| x/y 差异归因 | 模型锚帧速率 x 26290.7 / y 26387.2 counts/ms（差 0.37%）；窗内峰值 x 756/776/752、y 796/765/730，无几何系统差。36% 比差来自块内 x 先 y 后采集顺序与单调光强衰减的叠加，属稳定性伪影 |

按 `retry_protocol.light_gate.on_fail`（标 INCONCLUSIVE 并等光稳后重跑，不判 FAIL）：**本轮不构成 B 失败，不接入 driver**。重跑须换用 `zero_phase_recapture_retry_2` 新目录并再次请求设备授权。

> 2026-11-27 晚用户要求复用同一路径：该已中止目录整体改名为 `zero_phase_recapture_retry_1_aborted_light_gate/`（仅移动、未删除，14 个文件），原路径腾空后供第二次采集使用。

| 改进对象 | 内容 |
|---|---|
| 算法 | 无（`fit_full_2` 冻结参数与 `judge` 显示相位逻辑未变；x/y 模型速率差 0.37% 不构成模型缺陷） |
| 实验流程 | 硬光强门在 burst 1 第 13 帧触发中止并释放设备，避免把漂移数据写入正式判据 JSON；复判结果仅落临时目录，保留原始 `retry_recapture_record.json` 作证据链 |

### 第二次重试采集（2026-11-27 晚，复用路径，INCONCLUSIVE）

按用户确认复用原路径执行 `--execute --wait-until-idle 120`。设备 **22:46:47–22:51:21**（本地时间；SLM #1 + 大恒 cam 0，持锁 266.957 s，`lock_released_utc=2026-11-27T14:51:21.241335Z`，锁已释放），激光未由脚本控制；git HEAD `ef01586e03da91f3f3cd9ef5270cd0e78f25ed3c`。`status=completed`、`abort=null`、39 帧、曝光 0.06 ms。

| 项 | 结果 |
|---|---|
| 采集器光强门 | 5 次入光强门读数 16510 → 15870 → 15850 → 15830 → 15280 counts/ms（首末 −7.5%）PASS；burst 内零帧相对极差 5.23% / 9.10% / 7.76%，均 ≤10% PASS |
| 判据 1 | 最大绝对残差 **36.40%** FAIL；未归一残差 +10.89% / +17.75% / +23.47%；`burst` 间离散 7.68% PASS |
| 判据脚本光强门 | 预热排除 1 项（首值 34190 counts/ms = 后续中位 2.16×）；首末 −7.5% PASS、相邻 +3.5% PASS、`burst` 内最大 +11.0% FAIL（判据脚本按去背景速率极差，采集器按 `peak/exposure` 极差，口径不同） |
| 双锚帧一致性 | `L_x=0.651` / `L_y=0.511`，比差 +24.1% FAIL；模型锚帧速率 x 26290.7 / y 26387.2 counts/ms（差 0.37%），实测锚帧速率 x 15100–17350 / y 13250–14417 counts/ms（差约 15%） |
| 离线复判产物 | `data/debug/model_refit_20261127/zero_phase_judgement_retry_20261127.json`（新文件，旧证据链未覆盖） |

**新增根因证据**：模型 x 锚帧窗内峰值位置 (22,82) 与实测 (22,81) 一致，但模型 y 锚帧预测 (82,140)，实测 (80,80)；改用与拟合一致的 `panel_phase` 采样或按 1200/640 行比例重采样后，y 预测仍偏 +37～+60 px。因此双锚帧一致性失败**不是光强漂移伪影**，而是 y 锚帧相位—远场映射在模型与实测间不一致；继续等待光稳重采不能消除该门。按协议仍记 **INCONCLUSIVE**，B 不通过、不接入 driver。下一步应先离线修正 y 锚帧映射并复判现有 39 帧（不占用设备），或由用户裁定降级路线。

| 改进对象 | 内容 |
|---|---|
| 算法 | 无（`fit_full_2` 参数与 `judge` 未改） |
| 实验流程 | 采集器硬门全部通过、39 帧完整落盘；判据脚本新增的 `burst` 内离散与双锚帧门同时失败，暴露口径不一致与 y 锚帧映射系统误差；用户要求复用路径时以改名备份代替删除，保住首轮证据链 |

### 离线修正尝试与复判（2026-11-28，未开设备）

用户裁定离线修正优先。三项只读检查均未完成「修正后门通过」：

| 检查 | 结果 |
|---|---|
| 与拟合一致的相位采样 | `judge._resampled_phase`（`panel_phase padded[:1200]` → `map_coordinates(scale=1920/640)`）算出的 x/y 锚帧模型速率仍为 26290.7 / 26387.2 counts/ms，与 `displayed` 逐位一致；判据脚本的相位重建口径不是根因 |
| 按 1200/640 行比例重采样 | y 锚帧模型峰位由 (82,140) 移到 (81,117)，实测 (80,80)，仍偏 +37 px；未消除双锚帧门 |
| 效率比诊断脚本 | 新增 `scripts/slm/diagnose_anchor_efficiency_20261128.py`（ruff exit 0），产物 `anchor_efficiency_diagnosis_20261128.json`：fit 数据集 ramp 实测/模型比 x 0.652 / y 0.375；retry x 0.649 / y 0.505；旧补采 x≈0.77、zero≈0.78，retry zero≈0.85。ramp 效率比按轴分离且跨会话变化，锚点归一对会话敏感 |

改用 x 单轴 `L` 时三 burst 残差 −31.7% / −16.3% / −21.9%；完全不归一时 +10.89% / +17.75% / +23.47%；两种口径均无法让三帧同时满足 ≤20%。按原判据脚本复判（`zero_phase_judgement_offline_recheck_20261128.json` 落临时目录）仍为判据 1 FAIL、总判定 **INCONCLUSIVE**。**裁定：B 线不能在当前冻结模型与锚点归一协议下通过**；继续重采不解决问题。下一步须用户裁定：改归一协议（属判据变更，需明确授权）或降级 C。本轮未占用 SLM #1、大恒 cam 0、激光或 GPU。

| 改进对象 | 内容 |
|---|---|
| 算法 | 无（`fit_full_2` 参数与 `judge` 判据逻辑均未改；三种相位采样口径的模型速率一致） |
| 实验流程 | 新增只读效率比诊断脚本与 JSON，把「双锚帧门失败」从光强漂移归因改判为模型 ramp 效率各向异性 + 跨会话敏感；复判产物写入临时目录，正式 JSON 不覆盖 |

### 改锚点归一协议后复判（2026-11-28，用户授权，未开设备）

效率比诊断（`anchor_efficiency_diagnosis_20261128.json`）证明 ramp 锚帧实测/模型比 `L` 含**相位效率误差**：x/y 按轴分离（fit x=0.652 / y=0.375，retry x=0.649 / y=0.505）且跨会话变化。协议 v1 把该误差混进光强因子，判据 1 的 −36.40% 是归一伪影而非零相位模型误差。用户授权变更归一协议，用现有 39 帧离线复判。

**协议 v2（lightdrift）**：`verify_light` 读数 2–6 均为同一 `ramp_y_64_1` 相位遗留、同口径整帧 `robust_peak`（`light_guard.py`，仅判据脚本口径经 explorer 核实），可作会话内**相对**光强漂移探针。归一因子 = 各 burst 相邻 `verify_light` 读数（取中位）/ 首个稳定读数（`light_check_2`）；模型零相位速率承担跨会话绝对标定（对应拟合时光强）。双锚帧一致性门降级为 ramp 相位模型诊断，不再阻塞判据 1。判据 1 阈值（≤20%）、残差离散（≤10 pp）、其余数据质量门与「质量门不过写 INCONCLUSIVE 不写 FAIL」全部不变。

复判脚本 `scripts/slm/rejudge_zero_phase_light_drift_20261128.py`（ruff exit 0），产物 `zero_phase_judgement_retry_lightdrift_20261128.json`，原 `zero_phase_judgement_retry_20261127.json` 未改动：

| burst | 归一因子 | 判据 1 残差 | 过门 ≤20% |
|---|---|---|---|
| 1 | 1.0000 | +10.89% | PASS |
| 2 | 0.9606 | +13.11% | PASS |
| 3 | 0.9422 | +16.33% | PASS |

判据 1 三帧 **PASS**（最大 16.33%），残差离散 5.43 pp **PASS**。**但**：

1. **基准敏感性**：以首个稳定读数为基准时最大残差 16.33%（PASS）；以稳定段中位数为基准时为 21.17%（FAIL）。归一只解决相对漂移，绝对残差仍依赖光强基准点选择，脚本已把两种基准一并落盘（`sensitivity_reference_stable_median`），不得事后挑基准改判。
2. 数据质量门 `burst_intra_frame_spread` 仍 FAIL（max 0.1100 > 0.10），`frames_ge_5` 亦 FAIL（v1 记录），故总判定 **INCONCLUSIVE**，不写 FAIL、也不宣布 B 通过，**不接入 driver**。
3. 双锚帧一致性（+24.1%）作为诊断保留：ramp 相位模型 y 方向峰位映射偏差未消除，属模型缺陷，不属零相位判据范围。

| 改进对象 | 内容 |
|---|---|
| 算法 | 判据 1 残差公式中光强因子由 ramp 锚帧实测/模型比改为 `verify_light` 稳定段相对漂移（公式见上），消除相位效率各向异性污染；模型与拟合参数、相位采样口径均未改 |
| 实验流程 | 归一协议 v2 经用户授权变更并显式登记公式、基准规则与不变项；新增只读复判脚本与多基准敏感性落盘，正式判据 JSON 不覆盖；未占 SLM #1、大恒 cam 0、激光或 GPU |

**裁定**：协议 v2 下判据 1 数值过门但存在基准敏感性、burst 内离散门仍 FAIL，B 线**维持 INCONCLUSIVE**，不通过、不接入 driver。零相位绝对标定误差真实值落在约 +10.9%～+21.2% 区间；ramp 相位模型的 y 峰位偏差（+37～+60 px）需模型侧修正，继续改归一协议无法解决。下一步须用户裁定：模型侧修 y 映射后重采复判，或冻结 B 线结论降级 C。
