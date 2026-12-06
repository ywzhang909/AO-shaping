# 路线 (b) 重跑实验清单（pupil_b_20261203b）

> 目的：以 Mono12 + 位深感知饱和判据 + 现场安全高曝光（0.08 ms）重跑 sweep，
> 离线 calibrate 反演 `beam_waist_panel_px`，与路线 (a) 的 262 px 交叉核对。
> 前置状态：runbook 修补已提交到工作树（未 commit），离线 pytest 28/28 通过（EXIT=0），
> CLI 参数 `--bit-depth`（默认 12）/`--exposure-ms`/`--sweep-tilt` 已确认存在。

## 0. 前置条件（已离线核实）

| 项 | 值 | 依据 |
|---|---|---|
| 离线自检 | pytest 28/28, EXIT=0 | 本会话 11:25 运行 |
| 曝光上限 | ceiling 0.1440 ms；last safe 0.0800 ms；saturated 0.1600 ms | `sweep_stage.log` 09:44:31 |
| 本次曝光 | 0.08 ms（=last safe，峰值约 59%） | 0.05 ms 时 1529/4095=37%，线性外推 |
| 驱动板 ID | `22030108`（option `23020027`） | 光学路径记录 20261203_013740Z |
| 设备空闲 | `.device.lock` 空；无 Santec/CCD/python 设备进程（仅 MCP fetch/time） | 本会话检查 |
| SLM #1 间隔 | probe 释放 09:40:12 → sweep 开启 09:44:31（约 240 s，≥220 s） | 历史本次已满足 |

## 1. 六步光路探测（占 SLM + CCD）

```powershell
.\.venv\Scripts\python.exe scripts/slm/probe_optical_path_validity.py --session pupil_b_20261203b --pupil-center 1050,712 --defocus-radius 262
```

探测后确认 `PROBE_EXIT=0`、`probe_status=ok`、驱动板未静默回落、`open_mode=memory`、
位深 12、曝光 0.05 ms 峰值未饱和、`closed_normally=true`，记录释放时间。

## 2. SLM #1 开合间隔 ≥220 s

探测释放后等待 ≥220 s 再开启 sweep（本清单命令按串行手动顺序执行；
若脚本带 `--wait-until-idle`，只保证拿锁，不保证间隔，需加 `--post-acquire-delay-s 210`）。

## 3. 重跑 sweep（占 SLM + CCD）

```powershell
.\.venv\Scripts\python.exe scripts/slm/model_in_loop_hw_runbook.py --stage sweep --out data/model_in_loop_hw_pupil_20261202 --zernike-radius 262 --collect-disc 262 --illumination-radius-px 262 --pupil-center 1050,712 --bit-depth 12 --exposure-ms 0.08
```

确认 `SWEEP_EXIT=0`、55 个扫描点、`sweep_records.npz` 落盘，npz 核验
`zernike_radius=262`/`collect_disc=262`/`pupil_center=[1050 712]`，SLM 正常关闭。

## 4. 离线 calibrate（只读，不占设备）

```powershell
.\.venv\Scripts\python.exe scripts/slm/model_in_loop_hw_runbook.py --stage calibrate --out data/model_in_loop_hw_pupil_20261202 --zernike-radius 262 --collect-disc 262 --illumination-radius-px 262 --pupil-center 1050,712
```

## 5. 判定（采集前写定，不按结果改半径）

> 下面 1–4 是采集前原始判据；2026-12-03 晚间新指示后已由 §5.1 的硬边孔径口径取代，保留原文仅作决策链记录。

1. 仅当 `fit_rms <= _MAX_DEFOCUS_FIT_RMS`（0.10）**且** `waist_determined=True` 时，读 `beam_waist_panel_px` 与 240–270 比对。
2. 落 240–270 → 判一致，写 `bench_geometry.json`（`panel_disc_radius`、`beam_waist_panel_px`，标注来源会话），半径固定 262。
3. 超出 240–270 → 先查 onset 阈值与光路漂移，不按结果改半径。
4. 若 `fit_rms` 超限或 `waist_determined=False` → 记录路线 (b) 未能独立确认，半径 262 维持路线 (a) 口径。

### 5.1 实际结果（2026-12-03，门控未过）

- sweep：`SWEEP_EXIT=0`，55 点，Mono12、0.08 ms，峰值 1014–1888（均 1477，占满量程 25–46%，未饱和），SLM 12:18:04 正常关闭。
- calibrate：`CALIBRATE_EXIT=0`，但 `fit_rms=124.5%`（> 0.10）、`waist_determined=False` → **门控未过**，路线 (b) 未能独立确认。
- `beam_waist_panel_px=262.0` 为 flat-top 默认回显（`waist_model=float(a)=262`），非拟合反演值。
- **排除低 SNR 假设**：SNR 提升 ~40×（峰值 37→1477），joint rel-RMS 反而 104.2%→124.5%。
- **根因 = 模型/物理失配（离线诊断已证伪两条早期推测）**：
  - tilt slope 0.13× 第一性原理预测，但**质心在跟踪、光斑实心**（tiltx cy 2.48 px/2 rad 与 slope 自洽，hollowness 0.90–0.92 稳定）——**不是「质心失联」**。`bench_constants.py` L22-29 记载本 bench naive 公式比实测大 ~17.5×，0.13× 属已知范围。
  - focal scale 35% 分歧是**离线代码 bug，已修（2026-12-03）**：`_fov_ratio_cross_check` 原除 `2592*camera_pixel_m`（整帧，高估 `4096/2592=1.58×`），现改为 `p_fft/camera_pixel_m`；FOV 法 0.9013 vs ramp 0.9231（差 **2.4%**）。回归测试 `tests/ao_shaping/optimizer/wfless/test_focal_crosscheck_fov.py`。`fov_ratio` 只进报告 notes、不进拟合，不影响门控。
  - rel-RMS 124.5% 真正来源：**SLM 在 `create_phase_from_array()` `mod 2π` wrap，模型用 unwrapped 相位**。defocus c=±4 峰值 8 rad > 2π，模型宽响应爆炸到 187.9 camera px vs 实测 16.4（11×），offset 平移无法补偿。
- **收窄系数离线复算（未占设备，脚本 `scripts/slm/diag_calibrate_narrow_coeffs.py`）**：`|c|≤1.0` 时真实 `calibrate_bench_geometry_from_sweep` 给出 `fit_rms=4.6%`（PASS）、`waist_determined=True`、`beam_waist_panel_px=524.0`（**∉[240,270]**）。即收窄系数修复了 rel-RMS 门控（124.5%→4.6%），但完整门控仍因范围检查失败。
- 范围门控失败的更深层原因：**参数语义不匹配**——`beam_waist_panel_px` 是模型高斯腰斑 w，网格上界 `256 model px × model_to_panel 2.047 = 524 panel px = 2×262`；路线 (a) 的 262 是**硬边受照孔径半径**。近平顶照明下腰斑拟合必跑向上界，524 是边界下界非精确值。
- 处置（**用户 2026-12-03 晚间新指示，取代旧决定**）：半径 262 维持路线 (a) 为最终口径；门控口径改为**硬边孔径半径** `aperture_radius_panel_px = a × model_to_panel`（默认 0.0 = 未知，旧 JSON 兼容），`diag_calibrate_narrow_coeffs.py` 同步切换；模型相位改 `np.mod(phase, 2π)` 与 SLM `create_phase_from_array()` 一致。
- **新口径复算结果（同日，离线）**：`python scripts/slm/diag_calibrate_narrow_coeffs.py 1.0` → `fit_rms=4.6%`、`waist_determined=True`、`beam_waist_panel_px=524.0`（不再用于门控）、`aperture_radius_panel_px=262.0 ∈ [240,270]` → **PASS**，路线 (b) 在新门控口径下独立确认 262。`panel_disc_radius=262` 与 `aperture_radius_panel_px=262` 数值相同、语义不同。
- tilt 越界处理：0.13× 超出可信带 0.4–1.6 时，warning 与 notes 追加 `RECOMMENDED corrected focal scale 7.2531`（= 0.9231 × 7.86）；拟合仍用 ramp 法 0.9231。FOV 法 0.9013（2% apart）只进 notes。
- `data/model_in_loop_hw/bench_geometry.json` 运行路径**仍未写入**；需新的实验清单把新几何写进运行路径并做闭环验证。三阶段报告见 `report/shape_trials/pupil_b_calibration_20261203/`（规划 / 实验中 / 实验后）。

## 6. 释放与记录

- 探测与 sweep 结束后确认 `closed_normally=true`，记录释放时间与驱动板 ID 核对。
  - probe B：`closed_normally=true`，SLM 11:47:38 关闭；sweep：SLM 12:18:04 正常关闭，`.device.lock` 空闲。
- 同步更新 `report/shape_trials/pupil_extent_20261202/` 报告与未提交清单。
  - 已更新：§6.1 路线 (b) 实验结果（门控未过）、§7 证据表、§8 状态与边界。
