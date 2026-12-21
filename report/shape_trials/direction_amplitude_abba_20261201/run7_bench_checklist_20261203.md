# E1 编码感知修正 · run7 重采实验清单（2026-12-03）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/probe_optical_path_validity.py`](../../../scripts/slm/probe_optical_path_validity.py)
> **数据/关联脚本**: [`scripts/slm/direction_amplitude_abba_capture_20261201.py`](../../../scripts/slm/direction_amplitude_abba_capture_20261201.py)
> **数据/关联脚本**: [`scripts/slm/direction_amplitude_abba_analysis_20261201.py`](../../../scripts/slm/direction_amplitude_abba_analysis_20261201.py)
> **数据/关联脚本**: [`scripts/slm/abba_frame_stability_20261203.py`](../../../scripts/slm/abba_frame_stability_20261203.py)
> **运行环境**: 离线（清单撰写；执行阶段占 SLM #1 + Daheng CCD）
> **说明**: run6 判负后的 run7 重采实验清单：帧间稳定性质检前置、200 s 防假死空等、无 piston 约定、0.08 ms 曝光与暗场口径、失败即停矩阵
<!-- provenance:end -->

> 状态：**离线备妥，等待现场执行**。本清单写作阶段未占用 SLM / CCD / 激光；所有离线分析与自检不碰设备。
> 执行时**逐段落实现场确认**；任何判据不过就立即停，不把低信噪数据送入 β 判读。
> 一键链 `report/shape_trials/direction_amplitude_abba_20261201/_run7_recapture_chain.ps1` 已落盘（commit `5053a7bb`），离线自检全过（见 §11）。

---

## 1. 为什么重采（run6 判负根因）

run6 在新采集上判负：E1 β=`0.539 / 0.700 / 0.719`、cosine=`0.875–0.919`、diff_snr=`1.2–2.6`，全部不满足冻结判据。诊断把根因定位为**采集期帧间不稳定**，不是编码修正算错：

- 同一探针 5 帧峰值起伏 run6 为 **6–11%**（run3 约 **1%**）；
- 块 `noise_rms`=**125–176**（run3 **28–34**），单探针帧噪声 **8.6–14.8**（run3 **2.0–3.3**）；
- 关键排除：未归一化单探针原始帧噪声 run3/run6 相同（0.485/0.458）、平相位帧总量稳定（`sum std/mean`≈0.0004/0.0003）、参考漂移 0.75px、饱和 0 —— 说明问题出在**同一探针的帧间相位/面板保持**，非全局光强漂移。

编码修正本身仍由 run3（0.08 ms）/ run4（0.09 ms）回放支持（β 全落入 `[0.75,1.25]`）。run6 不能当失败证据，也不能当成功证据。

**run7 目标**：在帧间稳定、无饱和、参考稳定的新采集上，重新判定 E1 编码感知 β 修正是否成立。若 run7 仍出现 6–11% 帧间起伏或驱动板告警，**先处理 SLM 面板/驱动板**，不重采。

## 2. 验收判据（冻结）

```openui-lang
root = Stack([t, note])
t = Table(["判据", "门槛", "说明"], [
  ["E1 β（0.03/0.06/0.09 三档）", "全 ∈ [0.75, 1.25]", "编码感知修正的核心判定"],
  ["E1 cosine", "≥ 0.95", "E1 是唯一仍需判定的方向，run7 表决取严于脚本内置 0.8 的 0.95"],
  ["diff_snr", "≥ 6", "帧间不稳时该项首先崩塌"],
  ["参考漂移", "≤ 1 px", "光斑位置稳定"],
  ["饱和像素", "= 0", "任一档饱和则整档作废"],
  ["帧间峰值起伏（新增门禁）", "≤ 0.03（3%）", "run7 数据质检门槛；脚本 --strict 不达标退出 2"],
  ["两块一致 cosine", "0.96–0.99", "沿用历史一致判据"]
])
note = Callout("任一判据不过都要停：帧间起伏/调制判定不过 → 停并排查面板；饱和 → 停并降曝光；diff_snr 或余弦不足 → 停，β 不采信。", "warning", "失败即停")
```

## 3. 设备占用与硬件纪律（本链 4 步）

- **Phase 0 · 0.08 ms 暗场（人工前置步骤）**：占用 **SLM #1 + Daheng CCD**；`capture_dark_flat_baselines.py` 会 `slm.open()`，需人工遮挡光路并显式 `--beam-blocked`。产出目录 `dark_0p08ms_20261203/`。
- **Step 1 光路探针**：占用 **SLM #1 + Daheng CCD**，六步探测后 normal close。
- **Step 2 暗场核对**：链脚本只检查 `darkDir` 是否存在，**不占设备**；已预采即跳过。
- **Step 3 采集 run7 @0.08 ms**：占用 **SLM #1 + Daheng CCD**。
- **Step 4 帧间质检 + 离线判读**：纯离线，不占设备。
- **SLM 背对背 open/close ≥ 200 s**：两条硬间隔不可省——① Phase 0 暗场 close 后到 Step 1 探针 open 之间；② 探针 close 后 capture 以 `--post-acquire-delay-s 200` 持锁空等满 200 s 再开 SLM。不要用「自适应」等待，固定 200 s。
- **激光**：若为常亮，采集期按实验室规程；整链结束后由用户按规程关闭。
- **设备不可达（`-10002 未找到USB设备`）不是锁冲突**：`lock_released=true` 且报 `SantecError -10002` 时先别重试 `open()`，按 `../../../docs/dev/hardware_discipline.md` 的人工复位步骤，先跑只读 `panel_state_dump_20261128.py --execute` 验证 `addressing_fingerprint`。

## 4. 运行前人工确认（逐项打勾）

- [ ] `bench.lock` 不存在（无其他硬件会话占锁）。
- [ ] 无残留采集/探针进程。
- [ ] SLM #1 面板上电、USB/串口枚举正常（`Get-PnpDevice -PresentOnly | ? { $_.FriendlyName -match 'Santec|SLM|FTDI|USB Serial' }` 非空）。
- [ ] 相机空闲、可枚举。
- [ ] **Phase 0 已完成**：`report/shape_trials/direction_amplitude_abba_20261201/dark_0p08ms_20261203/` 已生成且非空（否则先跑 §5 Phase 0）。
- [ ] **Phase 0 暗场 close 距本次链启动 ≥ 200 s**（否则先等满）。
- [ ] 输出目录 `report/shape_trials/direction_amplitude_abba_20261201/run7` **不存在**（链启动即检查，采集拒绝覆盖）。
- [ ] `.venv\Scripts\python.exe` 可用；允许连续运行 ≥ 1 小时。
- [ ] 光路/零点等现场条件与 run3/run4 一致。

## 5. 执行顺序（关键：**先暗场，后一键链**）

> **不要先跑链再补暗场。** 链在 Step 1 探针（已开关 SLM）之后才检查 `darkDir`，缺失时 `exit 3` 并提示「重跑本链」；若照做会重复探针、且两次 SLM 开关间隔可能 <200 s 触发驱动板假死。因此**必须先把 0.08 ms 暗场采好**，再跑链一次通过。

**Phase 0 · 人工补采 0.08 ms 暗场（遮挡光路后，另一终端执行）**：

```powershell
Set-Location 'D:\Projects\TIFO\AO-shaping'
& '.venv\Scripts\python.exe' scripts/slm/capture_dark_flat_baselines.py `
  --out report/shape_trials/direction_amplitude_abba_20261201/dark_0p08ms_20261203 `
  --exposure-ms 0.08 --condition dark --beam-blocked --slm-number 1 --cam-id 0 --execute
```

完成后确认目录内含 `frames/*.npy` 或 `dark_calib_*.npz`（analysis `--dark` 两者都认），并**等满 200 s**。

**一键链（Phase 0 完成且间隔 ≥200 s 后）**：

```powershell
powershell -ExecutionPolicy Bypass -File report/shape_trials/direction_amplitude_abba_20261201/_run7_recapture_chain.ps1
```

链内：Step 1 探针（核对 `verdict.state=ok` 为硬门禁，driveboardID 缺失仅告警）→ Step 2 暗场核对（已预采则跳过）→ Step 3 采集 @0.08 ms（`--post-acquire-delay-s 200` 持锁空等）→ Step 4 先跑离线判读（`--dark dark_0p08ms_20261203`，产出 `amplitude_abba_analysis.json`）→ 再跑 `--strict` 帧间门禁（不达标 exit 2 立即停）→ 帧间质检汇总表。**门禁必须在 analysis 之后**：帧稳定性脚本要从分析 JSON 读取 `origin_xy`/`crop`，先跑门禁会因文件缺失而误停。任一步非 0 立即停；控制台日志写 `run7_chain_console.log`。

## 6. 分步命令（备用 / 故障排查）

```powershell
$root = 'D:\Projects\TIFO\AO-shaping'; Set-Location $root
$py   = Join-Path $root '.venv\Scripts\python.exe'
$design = 'report/shape_trials/direction_abba_20261201/direction_design.json'
$base   = 'report/shape_trials/direction_amplitude_abba_20261201'
$out    = Join-Path $base 'run7'
$darkDir = Join-Path $base 'dark_0p08ms_20261203'

# Phase 0 0.08 ms 暗场（人工挡光；占 SLM #1 + CCD）
& $py scripts/slm/capture_dark_flat_baselines.py --out $darkDir --exposure-ms 0.08 --condition dark --beam-blocked --slm-number 1 --cam-id 0 --execute
# —— 等满 200 s ——

# Step 1 六步探测（占 SLM #1 + CCD）
& $py scripts/slm/probe_optical_path_validity.py --session e1_run7_20261203 --slm-number 1 --cam-id 0 --bit-depth 12 --wait-until-idle 180

# Step 3 采集 @0.08 ms（占 SLM #1 + CCD；探针 close 后持锁空等满 200 s）
& $py scripts/slm/direction_amplitude_abba_capture_20261201.py --design $design --out $out --exposure-lock-ms 0.08 --post-acquire-delay-s 200 --wait-until-idle 180 --execute

# 离线判读（不占设备；无 piston，编码修正自动生效；必须先跑，产出 amplitude_abba_analysis.json）
& $py scripts/slm/direction_amplitude_abba_analysis_20261201.py --run $out --design $design --dark $darkDir

# 采集后帧间门禁（必须在上一步 analysis 之后；不达标 exit 2；不占设备）
& $py scripts/slm/abba_frame_stability_20261203.py --run $out --frame-stability-max 0.03 --strict --json (Join-Path $out 'frame_stability.json')
```

## 7. 暗场口径（本链用新采 0.08 ms 暗场）

- 现有 `data/calib/dark/<CCD 序列号>.npz` 曝光为 **0.141 ms**，与 0.08 ms 采集不同档；旧链（run3/run4/run6）沿用它做判读。
- 本 run7 链 Step 4 明确用 **新采 `dark_0p08ms_20261203/`（0.08 ms 同曝光暗场）** 作 `--dark`，**不再用 0.141 ms 旧文件**，以满足同曝光口径（也是 fixer 链脚本的既定契约）。
- 数值影响很小（0.141 ms 暗场 level 近零：mean≈0.299 / peak≈2/4095；换 0.08 ms 后更低），但按链契约执行，勿中途改回旧文件。
- 注意：新暗场目录位于 `report/.../dark_0p08ms_20261203/`，其 `frames/*.npy` / `*.npz` 为二进制工作产物，**不随报告提交**（保持 gitignore 口径）。

## 8. 失败即停与处置矩阵

```openui-lang
root = Stack([m])
m = Table(["现象", "处置", "是否继续"], [
  ["链在 Step 2 报 exit 3（darkDir 缺失）", "先按 Phase 0 补采 0.08 ms 暗场、等满 200 s，再从头跑链；切勿在探针已跑后直接重跑链（会重复探针 + 压短 SLM 间隔）", "补采后再跑"],
  ["Step 1 探针 verdict.state != ok", "停；SLM 调制判定失败，按硬件纪律排查面板/控制器（断电重上电、换 USB 口、只读 panel_state_dump 验证）", "否"],
  ["探针记录 driveboardID/ReadSU 为 null", "**仅告警**（run6 同类时序虚警）；以采集日志最终读到的 driveboardID 为准，人工核对", "继续（需日志确认）"],
  ["采集日志仍未见 driveboardID", "停；人工核对 SLM 控制器面板/驱动读数，必要时按硬件纪律复位", "否"],
  ["帧间起伏 > 0.03 或 --strict exit 2", "停；β 不采信；转 SLM 面板/驱动板排查后重采", "否"],
  ["任一档饱和像素 > 0", "停；降曝光或复核光路后再采（不回填旧档）", "否"],
  ["diff_snr < 6", "停；不判 β，先查帧间稳定与暗场", "否"],
  ["参考漂移 > 1 px", "停；查光斑/热漂移/台面", "否"],
  ["probe / capture 退出非 0", "停并保存日志；修问题后重开新目录，不复用半成品", "否"]
])
```

## 9. 结束后设备释放报告（必须写进回复）

按 `../../../docs/dev/hardware_discipline.md` 模板：

1. **占用了什么**：SLM #1、Daheng CCD（WFS/DM 未用）；激光是否常亮。
2. **做了什么**：Phase 0 暗场 → probe → capture run7 @0.08 ms → 离线判读（产出 analysis JSON）→ `--strict` 帧间门禁 → 帧质检汇总。
3. **何时释放**：各设备步骤结束即 close；整链结束后 SLM normal close、CCD 关闭；激光由用户按规程关闭。
4. **是否正常关闭**：`closed_normally=true`？`bench.lock` 是否 ABSENT？有无残留进程？
5. **产物**：`dark_0p08ms_20261203/`、`run7/`（manifest、`sample_*.npz`、`frame_stability.json`）、`amplitude_abba_analysis.{json,md}`。

## 10. 预期产物与验收

- `report/shape_trials/direction_amplitude_abba_20261201/dark_0p08ms_20261203/`：0.08 ms 同曝光暗场（二进制，不提交）。
- `report/shape_trials/direction_amplitude_abba_20261201/run7/`：采集 manifest（86 probes / 18 blocks）、`sample_0000–0085.npz`、`frame_stability.json`、分析 json/md。
- **通过**：§2 全部判据满足，且 `frame_stability.json` 帧间起伏全 ≤0.03 → 可宣告 E1 编码感知修正成立。
- **不通过**：先执行 §8 对应处置，记录到 verdict，不放宽门槛换取通过。

## 11. 离线自检证据（本清单落盘前，均在本机离线执行）

- `abba_frame_stability_20261203.py --self-test` → exit 0（稳定帧 0.0016 PASS / 抖动帧 0.1333 FAIL / noise_rms 0.4495≈解析 0.4472）。
- run6 回放 → 18/18 块 FAIL（E1 块 0.070–0.129），与判负结论吻合；run3 回放 → 18/18 块 PASS（0.010–0.024）。
- `--run run6 --strict` → exit 2（门禁按设计拦截低质量数据）。
- `direction_amplitude_abba_capture_20261201.py --self-test` 与 plan-only → exit 0（86 状态、无 piston、需另采暗场）。
- 链脚本 `Parser::ParseFile` → errors=0；`ruff --extend-select RUF100` → 通过；两脚本均无 BOM。
