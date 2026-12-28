# 固定参数离线反演入口（2026-12-28）

## 🎯 结论

本目录提供冻结参数下的可复跑离线反演入口 `frozen_inverse_ready_20261228.py`，包含：

- 冻结前向复现核对（`--mode verify`）：`cross`/`star` 两块冻结相位盘，raw 与 calibrated 共 8 项参考指标全部落在容差内，最大相对误差 `3.25e-07`（容差 `1e-3`）。
- 梯度检查（`--mode gradcheck`）：合成输入上 autograd 与中心有限差分对照，方向最大相对误差 `8.58e-03`，逐元素最大相对误差 `4.25e-02`（阈值 `5e-02`），通过。
- 合成输入烟测（`--mode synthetic`）：25 步优化损失从 `110.031258` 降至 `14.312466`，输出形状 `[401, 401]` 且全部有限，通过。
- 未见目标反演（`--mode invert`）：生成 `rectangle`、`annular`、`pentagon` 三套目标相位盘与 `phases/manifest.json`，几何检查全部通过（目标尺寸 ≥600 CCD px、位于相机采样窗与标定视场内、与冻结零级 40 px 圆盘无重叠）。
- 定向测试与代码检查：`ruff check` 通过；定向 pytest `9 passed`。

> ⚠️ 以上全部为离线计算，**未实机验证**，不操作设备、未使用 SLM-300；未与真实 `transfer final` 对照，**不判定胜负**。清单中的 `target_pearson`/`ee_roi` 等均为离线诊断指标，不构成冻结门禁翻案。

## 🔒 冻结契约

| 项目 | 取值 / 来源 |
| --- | --- |
| 唯一参数源 | `data/debug/forward_checkpoint_residual2_20261228/frozen_parameters.json` |
| 检查点 SHA256 | `abc78c52a1dc585d972af43b08deff915befabbdc02f1dbda234db6facf9ed4f`（脚本内校验，匹配） |
| 前向变体 | `bench_gate_psf`（复用 `scripts/slm/forward_model_validation_20261228.py` 的 `_build_forward`） |
| 双门控 | 中心 `(1050.0, 712.5)` px，半径 `487.0` px（与 validation meta 核对） |
| PSF | `sigma_ccd_px = [8.0, 12.0]`（与 validation meta 核对） |
| 零级层 | 直接取 `frozen_parameters.json["zero_order"]`（与 checkpoint 核对） |
| 仿射系数 | `validation.json` 的 `variants.bench_gate_psf.nuisance_affine`：`scale=17.698634721479756`，`offset=-69.10855440912674` |
| 曝光 | `1.2 ms` |
| 可微传播 | 复用 `FrozenDefocusForward.predict`，未新增第二个 FFT |
| 相机采样窗 | 中心 `(1654.8, 1107.1)` px，span `800` px，stride `2` px，输出 `[401, 401]` |
| 相位面板 | `[1200, 1920]`，控制网格 `384`，pitch `5` px，可见行 `240`，零行 `144`，gray993 量化 |
| 冻结判据 | 未改任何冻结判据；未在 8 张留出帧上拟合、选参或调参 |

## 🧩 未见目标与几何检查

拟合阶段使用 `square`/`triangle`/`circle`，留出与探索使用 `cross`/`star`；本目录三个目标均未出现在上述清单中。

| 目标 | 目标参数 | 实测 ink 包围盒 (px) | ink 面积 (cells) | 与冻结零级盘间距 (px) | 几何检查 |
| --- | --- | --- | --- | --- | --- |
| `rectangle` | `side=600`, `aspect_ratio=1.1` | `662 × 602` | 99631 | 11.901 | 全部通过 |
| `annular` | `inner_radius=180`, `outer_radius=300` | `602 × 602` | 45248 | 41.901 | 全部通过 |
| `pentagon` | 正五边形 `side=664` | `630 × 602` | 65557 | 9.901 | 全部通过 |

说明：

- `annular` 默认 `target_at(..., side=600)` 外径仅 306 px，不满足 ≥600 px；未做缩放，按契约阻断默认调用并改用显式半径参数。
- `pentagon` 默认 `side=600` 时 ink 为 570×544（<600），选定显式几何 `side=664`，实测 ink 630×602 并通过 `assert_target_within_fft_window`。
- 目标包围盒与零级 40 px 圆盘均无重叠，零级高斯尾在目标包围盒内的最大值 ≤0.06 counts（rectangle 为 0.059，annular/pentagon 为负）。

## ▶️ 复现命令、退出码与证据

均在仓库根目录 `D:\Projects\TIFO\AO-shaping` 下执行。

| 步骤 | 命令 | 退出码 | 证据 |
| --- | --- | --- | --- |
| 前向复现 | `.venv\Scripts\python.exe data\debug\forward_inverse_ready_20261228\frozen_inverse_ready_20261228.py --mode verify --device cpu` | 0 | `evidence/verify_stdout.log`，`evidence/forward_reproduction.json`，`evidence/run_summary_verify.json` |
| 梯度检查 | `.venv\Scripts\python.exe data\debug\forward_inverse_ready_20261228\frozen_inverse_ready_20261228.py --mode gradcheck --device cpu` | 0 | `evidence/gradcheck_stdout.log`，`evidence/gradient_check.json`，`evidence/run_summary_gradcheck.json` |
| 合成烟测 | `.venv\Scripts\python.exe data\debug\forward_inverse_ready_20261228\frozen_inverse_ready_20261228.py --mode synthetic --device cpu` | 0 | `evidence/synthetic_stdout.log`，`evidence/synthetic_validation.json`，`evidence/run_summary_synthetic.json` |
| 离线反演 | `.venv\Scripts\python.exe data\debug\forward_inverse_ready_20261228\frozen_inverse_ready_20261228.py --mode invert --device cuda --steps 200 --lr 0.05` | 0 | `evidence/invert_stdout.log`，`evidence/run_summary_invert.json`，`phases/manifest.json` |
| 代码检查 | `.venv\Scripts\ruff.exe check data\debug\forward_inverse_ready_20261228\frozen_inverse_ready_20261228.py` | 0 | `All checks passed!` |
| 定向测试 | `.venv\Scripts\python.exe -m pytest tests\ao_shaping\scripts\test_forward_model_validation_20261228.py tests\ao_shaping\scripts\test_target_phase_predict_20261211.py -q` | 0 | `evidence/pytest_stdout.log`（`9 passed`） |

> `--device cuda` 仅使用本地 GPU 做张量计算，属于离线运行；脚本未打开、未枚举任何 SLM/相机设备（各证据中 `device_touched=false`）。

## 📊 离线反演诊断结果（不构成冻结门禁判定）

| 目标 | 初始损失 | 最终损失 | 反演后 calibrated `target_pearson` | 反演后 calibrated `ee_roi` | 反演后 calibrated `window_peak` |
| --- | --- | --- | --- | --- | --- |
| `rectangle` | 115.1266 | 4.5548 | -0.1239 | 0.5243 | 2890.21 |
| `annular` | 117.0342 | 6.4303 | -0.0637 | 0.2362 | 2885.10 |
| `pentagon` | 115.9434 | 5.6424 | -0.1300 | 0.3055 | 2897.74 |

说明：

- 反演损失为 `(1 - Pearson) + N·‖p_norm - t_norm‖²`，200 步 Adam 均使损失显著下降，几何检查全部通过。
- 反演后的 `target_pearson` 仍为负（-0.13 至 -0.06），且固定零级层峰值位于窗口边缘的冻结零级中心，说明仅靠固定参数前向模型与当前损失权重尚不能让预测图案与目标掩膜正相关。该现象只作为本轮离线烟测诊断记录，**不用于调整冻结参数，也不作为通过冻结门禁的依据**。
- `target_metrics` 与冻结门禁口径不同，仅作诊断；冻结判定仍以既有冻结判据与 `validation.json` 为准。

## 📁 产物清单

- `frozen_inverse_ready_20261228.py`：唯一入口脚本（`verify` / `gradcheck` / `synthetic` / `invert` / `all`）。
- `phases/{rectangle,annular,pentagon}_inverted_phase_rad.npy`：面板弧度相位盘，`[1200, 1920]`，float64，写入后经 `load_plate` 回读校验。
- `phases/{rectangle,annular,pentagon}_inverted_gray993.npy`：gray993 uint16 相位盘，与弧度盘一致。
- `phases/{rectangle,annular,pentagon}_inverted_grid.npy`：`[384, 384]` 控制网格（后 144 行恒 0）。
- `phases/{rectangle,annular,pentagon}_target.npy`：`[401, 401]` 目标掩膜。
- `phases/manifest.json`：冻结来源、契约、几何检查、诊断指标与逐文件 SHA256。
- `evidence/`：各模式证据 JSON、日志与分模式汇总。
- `README.md`：本说明。

关键文件 SHA256（完整逐文件哈希见 `phases/manifest.json`）：

| 文件 | SHA256 |
| --- | --- |
| `frozen_inverse_ready_20261228.py` | `04b9dff31bf78a7fbb1d7ff5ff1235a33c47ebc091a784dde100bb714331534d` |
| `phases/manifest.json` | `af5070801b63ea7b3c653c1f274a5d9a6681299fd21613397f2e818d94178fc2` |
| `evidence/forward_reproduction.json` | `4c6fb3c1224fb9daf721f274dd81488bb3742b1e203e0b18826a8f463cfe31da` |
| `evidence/gradient_check.json` | `f179872526b873dc32ec9c35074e60e5b6817a24bf16acfd57f57a215f63af36` |
| `evidence/synthetic_validation.json` | `592e1b7a88c7e7b7872641dc1c89c7efe7623afb0a02a3960cc24bcf42061540` |
| `evidence/pytest_stdout.log` | `a809586998433e3c241d7b644e086047a598c41d2667f186f8ce9ef6286db881` |
