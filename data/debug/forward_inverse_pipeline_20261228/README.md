# 冻结前向下的离线反演补强与全新目标验证（2026-12-28）

## 🎯 结论

本目录在冻结参数与冻结前向链不变的前提下，完成旧离线反演入口 `target_pearson` 负值诊断、反演补强对照实验，以及 3 个全新未见 ≥600 CCD px 目标的完整离线流水线验证：

- **旧入口诊断**：旧盘 `target_pearson` 为负的主因是反演未收敛、主瓣弥散到整个采样窗（窗口内目标外均值高于目标内均值），不是窗口/裁剪归一化问题，也不是零级峰值单独造成（剔除零级圆盘后仍为负且更负）。见 `evidence/old_entry_diagnosis.json`。
- **反演补强**：在反演循环内将控制网格相位包裹到 `[-π, π]`，并把优化预算从 200 步 / 学习率 0.05 提高到 1200 步 / 学习率 0.20（固定配置，不按目标分别调参）。同目标对照中，冻结口径 `target_pearson` 从负值提升到 0.70–0.77。
- **全新目标流水线**：`grid`、`checkerboard`、`letter_h` 三个目标均通过全部几何契约检查，产出 float64 弧度相位盘、`gray993` 量化盘、控制网格、目标掩膜与 `phases/manifest.json`；`manifest.json` 记录的 sha256 与磁盘逐字节一致。
- **检查与测试**：冻结前向复现、梯度检查、合成输入烟测（CPU，沿用旧入口设备约定）退出码均为 0；`ruff check` 退出码 0；定向 pytest `9 passed`；从零离线烟测退出码 0。

> ⚠️ **以上全部为离线计算，未实机验证，未与真实 transfer final 对照，不判胜。** 未操作相机、SLM、SLM-300 或任何设备（`device_touched=false`）；未修改冻结参数源、冻结判据、历史产物、`.gitignore` 或其他车道文件；未在 8 张留出帧上选参或调参。

## 🔒 冻结契约

| 项目 | 取值 / 来源 |
| --- | --- |
| 唯一参数源 | `data/debug/forward_checkpoint_residual2_20261228/frozen_parameters.json` |
| 参数源 SHA256 | `abc78c52a1dc585d972af43b08deff915befabbdc02f1dbda234db6facf9ed4f`（脚本启动校验，匹配） |
| 前向链 | `FrozenDefocusForward` + 既有残差层 + `bench_gate_psf`，未新增第二个 FFT、未重拟合 |
| 双门控中心 / 半径 | `(1050.0, 712.5)` px / `487.0` px |
| PSF sigma | `[8.0, 12.0]` px |
| 仿射校准 | `scale = 17.698634721479756`，`offset = -69.10855440912674` |
| 曝光 | `1.2 ms` |
| 相机采样窗 | 中心 `(1654.8, 1107.1)` px，span `800` px，stride `2` px，输出 `[401, 401]` |
| 相位面板 / 控制网格 | `[1200, 1920]`，控制网格 `384`，pitch `5` px，可见行 `240`，零行 `144`，`gray993` 量化 |
| 冻结判据 | 未改任何冻结判据；冻结判定保持原判据不变；扣台基/扣零级只进诊断表，**不构成翻案** |

## 🧩 全新目标与几何检查

三个目标均未出现在拟合/留出/旧盘使用的 `square`、`triangle`、`circle`、`star`、`cross`、`annular`、`rectangle`、`pentagon` 清单中；目标尺寸 ≥600 CCD px，位于标定视场内，与冻结零级 40 px 圆盘无重叠；未发生静默缩放。

| 目标 | 形状参数 | 实测 ink 包围盒 (px) | ink 面积 (cells) | 目标盒到零级圆盘间距 (px) | 零级在目标盒内最大值 (counts) | 几何检查 |
| --- | --- | --- | --- | --- | --- | --- |
| `grid` | `side=600`, `line_width=0.12`, `nx=4`, `ny=4` | `608 × 608` | 54391 | 41.90 | 0.0463 | 全部通过 |
| `checkerboard` | `side=600`, `cells_per_axis=4` | `600 × 600` | 45000 | 41.90 | -0.0104 | 全部通过 |
| `letter_h` | `side=600`, `bar_fraction=0.18` | `602 × 602` | 43615 | 41.90 | 0.0435 | 全部通过 |

- `grid` 走仓库规范 `create_target_shape("grid", ...)`，按 1 CCD px = 1 px 采样映射。
- `checkerboard` 与 `letter_h` 为确定性栅格掩膜函数（项目内置形状清单不含这两种），采样映射与 `target_at` 一致；已在代码中显式登记，不静默替换。
- 几何默认声明框为 `600 × 600` px，实测 ink 包围盒可能因线宽/抗锯齿略大于 600（`grid` 608、`letter_h` 602），均满足 ≥600 要求。

## 📊 逐目标指标与旧入口并列对比

冻结口径指标来自落盘相位盘经“面板展开 → 圆周均值回控制网格”往返后的冻结前向预测（`calibrated` 口径），单位与旧盘 manifest 一致。

### 交付相位盘（补强配置：循环内相位包裹，1200 步，学习率 0.20，Adam）

| 目标 | `target_pearson` | `ee_roi` | `core_cv` | 归一化 L2 | `window_peak` | `window_mean` | `total` | 优化损失（初→末） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `grid` | 0.6956 | 0.6182 | 0.2113 | 1.0248 | 2101.68 | 34.29 | 5514591.47 | 116.441 → 1.326 |
| `checkerboard` | 0.7518 | 0.5964 | 0.2164 | 1.1908 | 2102.28 | 34.28 | 5511800.63 | 117.054 → 1.441 |
| `letter_h` | 0.7749 | 0.6000 | 0.1831 | 1.1731 | 2101.72 | 34.37 | 5527248.41 | 117.166 → 1.399 |

### 旧入口配置在同目标上的对照（200 步，学习率 0.05，不包裹，不落盘交付盘）

| 目标 | `target_pearson` | `ee_roi` | `core_cv` | `window_peak` | `window_mean` | 优化损失（初→末） |
| --- | --- | --- | --- | --- | --- | --- |
| `grid` | -0.0620 | 0.2923 | 0.6326 | 2895.88 | 28.70 | 116.441 → 5.009 |
| `checkerboard` | -0.0515 | 0.2434 | 0.5602 | 2894.84 | 28.75 | 117.054 → 5.621 |
| `letter_h` | -0.0019 | 0.2699 | 0.6071 | 2878.71 | 28.68 | 117.166 → 5.416 |

### 与旧盘（上一轮冻结目录）并列对比

| 来源 / 目标 | `target_pearson` | `ee_roi` | `core_cv` | `window_peak` | `window_mean` |
| --- | --- | --- | --- | --- | --- |
| 旧盘 `rectangle` | -0.1239 | 0.5243 | 0.6226 | 2890.21 | 28.75 |
| 旧盘 `annular` | -0.0637 | 0.2362 | 0.4457 | 2885.10 | 28.79 |
| 旧盘 `pentagon` | -0.1300 | 0.3055 | 0.2958 | 2897.74 | 28.64 |
| 本次 `grid` | 0.6956 | 0.6182 | 0.2113 | 2101.68 | 34.29 |
| 本次 `checkerboard` | 0.7518 | 0.5964 | 0.2164 | 2102.28 | 34.28 |
| 本次 `letter_h` | 0.7749 | 0.6000 | 0.1831 | 2101.72 | 34.37 |

### 扣台基 / 扣零级诊断（仅诊断，**冻结判定保持原冻结判据不变；扣减诊断不构成翻案**）

| 目标 | 冻结判定（`target_pearson` / `ee_roi` / `core_cv`） | 剔除零级圆盘 Pearson | 扣零级层：Pearson / `ee_roi` / `core_cv` | 扣背景台基：Pearson / `ee_roi` / `core_cv` |
| --- | --- | --- | --- | --- |
| `grid` | 0.6956 / 0.6182 / 0.2113 | 0.9215 | 0.9270 / 0.5950 / 0.2000 | 0.6956 / 0.4311 / 0.1005 |
| `checkerboard` | 0.7518 / 0.5964 / 0.2164 | 0.9360 | 0.9404 / 0.5693 / 0.2066 | 0.7518 / 0.3848 / 0.1112 |
| `letter_h` | 0.7749 / 0.6000 / 0.1831 | 0.9541 | 0.9576 / 0.5718 / 0.1767 | 0.7749 / 0.3804 / 0.0959 |

## 🔍 旧入口 `target_pearson` 负值诊断

诊断脚本 `diagnose_target_pearson.py`（退出码 0）对旧盘 `rectangle`/`annular`/`pentagon` 复算：

1. **不是归一化/裁剪问题**：`target_metrics` 未做 `clamp`，`inversion_loss` 中的 `clamp_min(0)` 不改变旧盘负 Pearson（`clamped` 与未裁剪值相同）。
2. **不是零级峰值单独造成**：剔除零级 40 px 圆盘后 `rectangle` Pearson 从 `-0.1239` 变为 `-0.1321`（更负），零级圆盘能量占比仅 `8.06%`。
3. **主因是反演未收敛、主瓣弥散**：`rectangle` 旧盘窗口内目标内均值 `24.33`，目标外均值 `30.36`，目标外能量占比 `39.51%`；优化损失仅从 `115.13` 降到 `4.55`，200 步/学习率 0.05 远未收敛。
4. **未包裹训练与部署态不一致**：补强对照显示，同样 800 步/学习率 0.10 下，循环内不包裹相位虽可使未包裹网格 Pearson 达 `0.5395`，但包裹落盘后的部署态 Pearson 仅 `0.1955`；循环内包裹相位后部署态 Pearson 升至 `0.5376`。原因是冻结模型 `phase_gain=0.8`，未包裹的 `2πk` 偏移落盘包裹后不再等价，因此最终固定采用“循环内相位包裹 + 1200 步/学习率 0.20”配置（`rectangle` 补强对照中部署态 Pearson `0.5376`、`ee_roi` `0.7949`、`core_cv` `0.1140`、L2 `0.4993`）。相关对照证据见 `evidence/exp_batch*.json`、`evidence/exp_ablation*.json`。

## 📁 文件清单与 SHA256

### 相位盘与目标（`phases/`，`manifest.json` 记录与磁盘逐字节一致）

| 文件 | 形状 / dtype | SHA256 |
| --- | --- | --- |
| `phases/grid_inverted_phase_rad.npy` | `[1200, 1920]` / float64 | `8ea7aee72756f5d7b05347a5abb5a56572d24292edc29eb7526ea1c0c9cc4218` |
| `phases/grid_inverted_gray993.npy` | `[1200, 1920]` / uint16 | `835a8e1d88a0943c875af68be2493c48f2e1a95ed517f564d97986e0e04345fe` |
| `phases/grid_inverted_grid.npy` | `[384, 384]` / float64 | `99b8d636dc519fee1a22ed32925812419b7e1c6ceb56e9678cb7ea4de9dd2022` |
| `phases/grid_target.npy` | `[401, 401]` / float32 | `6f355740a4373735bac37f7a1ca098b9cdcf75cea18663f455740218dd923aaa` |
| `phases/checkerboard_inverted_phase_rad.npy` | `[1200, 1920]` / float64 | `89e8584499e7360feee637a461859ee474ad71b202042645324754dca5392492` |
| `phases/checkerboard_inverted_gray993.npy` | `[1200, 1920]` / uint16 | `15c1b8b9312e8d85bda87d478b91d71be13222dede68291650ee330c5bbfa8bc` |
| `phases/checkerboard_inverted_grid.npy` | `[384, 384]` / float64 | `5cad4f399832b1676198660bc847ea685fd4799a85b108e3000dbbed52074a44` |
| `phases/checkerboard_target.npy` | `[401, 401]` / float32 | `c7506ed85fb703b050ab6729a8011b6666a168f6ef33e2f38a27c29795b6a96d` |
| `phases/letter_h_inverted_phase_rad.npy` | `[1200, 1920]` / float64 | `caa68deaa0e7c3c550c8cf617734dfa7934885a488caeafd3c142826dcb4e0c9` |
| `phases/letter_h_inverted_gray993.npy` | `[1200, 1920]` / uint16 | `4ce3b95974d1a98495dd14eccbe4e29d92100adfae56448941295613dbdfa281` |
| `phases/letter_h_inverted_grid.npy` | `[384, 384]` / float64 | `bf858267b076723a13fe3f0234442721998b821a7abe560dd9eb30e47a9defc6` |
| `phases/letter_h_target.npy` | `[401, 401]` / float32 | `d1a3d95603d430c209cfc0f304aee2c4c707d0cf27929fa0136ea48937d808c6` |
| `phases/manifest.json` | — | `66a874bbf2dc9a7681d20af2d32ed5ba26f789ac998d0aaa602d785410b2a258` |

### 代码与证据

| 文件 | 说明 |
| --- | --- |
| `offline_inverse_pipeline_20261228.py` | 主流水线入口（verify / gradcheck / synthetic / invert / all），只读复用旧入口，不改冻结契约 |
| `diagnose_target_pearson.py` | 旧入口负 Pearson 诊断脚本 |
| `experiments_inversion.py` | 反演补强对照实验脚本 |
| `probe_geometry.py` | 新目标几何契约探测脚本 |
| `evidence/old_entry_diagnosis.json` | 旧入口逐目标诊断结果 |
| `evidence/exp_batch1.json`、`exp_batch2.json`、`exp_batch3.json`、`exp_ablation.json`、`exp_ablation2.json` | 反演补强对照结果（含对应配置与日志） |
| `evidence/probe_geometry.json` | 候选新形状几何探测结果 |
| `evidence/forward_reproduction.json`、`gradient_check.json`、`synthetic_validation.json` | 前向复现、梯度检查、合成烟测（CPU）证据 |
| `evidence/gradient_check_cuda_device.json`、`synthetic_validation_cuda_device.json` | 同项在 CUDA 设备上的诊断记录（见局限） |
| `evidence/run_summary*.json`、`*_stdout.log`、`smoke_from_zero.log` | 运行汇总、标准输出日志与从零烟测日志 |
| `evidence/hash_verification.json` | 报告与 manifest 记录 sha256 对照磁盘的逐字节核验结果 |

## ▶️ 命令、退出码与测试结果

| 步骤 | 命令 | 退出码 | 证据 |
| --- | --- | --- | --- |
| 旧入口诊断 | `.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\diagnose_target_pearson.py` | 0 | `evidence/old_entry_diagnosis.json` |
| 几何探测 | `.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\probe_geometry.py` | 0 | `evidence/probe_geometry.json` |
| 反演对照实验（四组） | `.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\experiments_inversion.py --device cuda --target rectangle --configs <配置文件> --out <结果文件>` | 均 0 | `evidence/exp_batch*.log`、`evidence/exp_ablation*.log` |
| 前向复现核对 | `.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode verify --device cpu --out data\debug\forward_inverse_pipeline_20261228` | 0 | `evidence/forward_reproduction.json`、`evidence/verify_stdout.log` |
| 梯度检查 | `.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode gradcheck --device cpu --out data\debug\forward_inverse_pipeline_20261228` | 0 | `evidence/gradient_check.json`、`evidence/gradcheck_stdout.log` |
| 合成烟测 | `.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode synthetic --device cpu --out data\debug\forward_inverse_pipeline_20261228` | 0 | `evidence/synthetic_validation.json`、`evidence/synthetic_stdout.log` |
| 新目标反演 | `.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode invert --device cuda --out data\debug\forward_inverse_pipeline_20261228` | 0 | `phases/manifest.json`、`evidence/invert_stdout.log` |
| 从零离线烟测 | `.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode invert --device cuda --out <全新临时目录>` | 0 | `evidence/smoke_from_zero.log` |
| 代码检查 | `.venv\Scripts\ruff.exe check data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py data\debug\forward_inverse_pipeline_20261228\diagnose_target_pearson.py data\debug\forward_inverse_pipeline_20261228\experiments_inversion.py data\debug\forward_inverse_pipeline_20261228\probe_geometry.py` | 0 | `All checks passed!` |
| 定向测试 | `.venv\Scripts\python.exe -m pytest tests\ao_shaping\scripts\test_forward_model_validation_20261228.py tests\ao_shaping\scripts\test_target_phase_predict_20261211.py -q` | 0 | `evidence/pytest_stdout.log`：`9 passed` |

关键校验数值：

- 前向复现核对：`pass=True`，`all_within_tolerance=True`，`all_meta_checks_pass=True`。
- 梯度检查（CPU）：`pass=True`，梯度范数 `0.467557`，方向最大相对误差 `8.58e-03`，逐元素最大相对误差 `4.25e-02`（阈值 `5e-02`）。
- 合成烟测（CPU）：损失 `110.031258 → 14.312466`，通过。
- 定向测试：`9 passed`，无跳过、无失败。

## ⚠️ 局限与未完成事项

1. **未实机验证，未与真实 transfer final 对照，不判胜。** 所有指标均为冻结前向模型上的离线诊断结果，不代表相机实测。
2. **设备精度差异（梯度检查与复现性）**：梯度检查在 CPU 上通过（方向/逐元素最大相对误差 `8.58e-03` / `4.25e-02`）；同一代码在 CUDA 设备上因单精度有限差分误差放大，方向/逐元素最大相对误差为 `0.4787` / `0.7921` 未过阈值（autograd 梯度范数 `0.46756` 与 CPU 一致），已保留 CUDA 诊断记录 `evidence/gradient_check_cuda_device.json`。另外，从零离线烟测在全新临时目录重跑 `invert` 退出码为 0、三目标几何检查全部通过，CUDA 重跑指标与交付盘存在约 `1e-3` 量级的浮点/非确定性差异（例如 `grid` Pearson `0.6960` vs `0.6956`）；结果不保证跨设备或重复运行逐字节一致。
3. **未新增项目内置目标图元**：`checkerboard`、`letter_h` 采用本目录内的确定性栅格掩膜函数，未改动仓库形状库；如后续需纳入统一目标库，应按项目流程另行评审。
4. **冻结判定口径不变**：`target_pearson`、`ee_roi`、`core_cv` 等指标仅作离线诊断，不替代冻结门禁判定；扣台基/扣零级诊断不构成翻案。

## 🔁 固定复现命令

```powershell
.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode verify --device cpu --out data\debug\forward_inverse_pipeline_20261228
.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode gradcheck --device cpu --out data\debug\forward_inverse_pipeline_20261228
.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode synthetic --device cpu --out data\debug\forward_inverse_pipeline_20261228
.venv\Scripts\python.exe data\debug\forward_inverse_pipeline_20261228\offline_inverse_pipeline_20261228.py --mode invert --device cuda --out data\debug\forward_inverse_pipeline_20261228
```
