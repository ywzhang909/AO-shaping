# 上机清单：E1 同方向多幅值 ABBA（统一口径 2026-12-01 的第一个执行者）

**日期**：2026-12-01
**脚本**：`scripts/slm/direction_amplitude_abba_capture_20261201.py`（采集）＋ `scripts/slm/direction_amplitude_abba_analysis_20261201.py`（离线判读）
**口径**：[unified_shaping_measurement_standard_20261201.md](unified_shaping_measurement_standard_20261201.md) §4.1/§4.4
**本清单性质**：离线自检已全部通过、**未占用任何设备**；下面是「可直接上机」的执行步骤。判读门限为 E1 预注册（冻结），不随数据回头调。

---

## 0. 一句话

E1/E2/E3 三方向 × 3 档幅值（0.03/0.06/0.09 rad）× 2 块 × `+ - - +` 四位共 72 主体状态，加参考与 ramp 共 **86 有光状态 × 5 帧 = 430 帧**；离线按冻结判据算 β、差分余弦、SNR 与两块一致性，回答「这三方向是否可在该幅值段做梯度步」。

---

## 1. 已完成的离线自检（本轮证据）

| 项 | 结果 |
|---|---|
| 采集 `--self-test` | exit 0；86 状态/430 帧、标签唯一、`+ - - +` 顺序、seed 打乱稳定、±相位互为负、噪声传播解析对拍、探针生成器 86 状态 |
| 分析 `--self-test` | exit 0；β=1 可用、β≈0.5 判负、参考漂移判定、无暗场 `available=false`、json+md 产物 |
| 契约测试 | `47 passed in 13.28s`（含 12-01 新增 17 项 + #247 判读 11 + 轴路由 19） |
| ruff | 三文件 `All checks passed!`；UTF-8 无 BOM、LF |
| plan-only（真实 design） | exit 0；`1+8+72+4+1 = 86`，打 WARNING 提示暗场须另采 |
| 超范围幅值 | plan-only 打 WARNING exit 0；`--execute` 无 `--allow-out-of-range` REFUSE 退 2 且不建目录 |
| 判据冻结 | `THRESHOLDS`：SNR≥6.0、cos≥0.8、β∈[0.75,1.25]、两块 cos≥0.8、RMS 比(后/前)∈[0.7,1.4]、饱和 0.0 |

---

## 2. 采集命令（逐条执行）

```powershell
# 0) 全程 .venv；先确认判据与预算（不碰设备）
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_capture_20261201.py --self-test
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_capture_20261201.py --design report\shape_trials\direction_abba_20261201\direction_design.json

# 1) 上机采集（目录须不存在；--wait-until-idle 抢锁；排队场景加 --post-acquire-delay-s 210）
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_capture_20261201.py `
  --design report\shape_trials\direction_abba_20261201\direction_design.json `
  --out report\shape_trials\direction_amplitude_abba_20261201\run1 `
  --wait-until-idle 120 `
  --post-acquire-delay-s 210 `
  --execute
```

参数默认即冻结设计：`--names E1 E2 E3`、`--amps 0.03 0.06 0.09`、`--blocks 2`、`--frames 5`、`--grid 128`、`--seed 120122`、`--camera daheng --cam-id 0 --slm-number 1`。**不要改这些默认值**；只允许按排队情况调 `--wait-until-idle`/`--post-acquire-delay-s`。

### 2.1 暗场（能量段需要，单独步骤）

主体采集结束后**遮挡光路**、同曝光档（以 run 元数据里记到的 `exposure_ms` 为准）：

```powershell
.venv\Scripts\python.exe scripts\slm\capture_dark_flat_baselines.py `
  --out report\shape_trials\direction_amplitude_abba_20261201\run1_dark `
  --condition dark --beam-blocked `
  --exposure-ms <run 中记录的曝光值> `
  --execute
```

### 2.2 离线判读

```powershell
.venv\Scripts\python.exe scripts\slm\direction_amplitude_abba_analysis_20261201.py `
  --run report\shape_trials\direction_amplitude_abba_20261201\run1 `
  --design report\shape_trials\direction_abba_20261201\direction_design.json `
  --dark report\shape_trials\direction_amplitude_abba_20261201\run1_dark
```

产物：`<run>/amplitude_abba_analysis.json` + `.md`。窗口默认取设计 `crop=128`、`crop_origin_xy=[1164,1040]`；不要用 `--origin/--crop` 覆盖去追数据。

---

## 3. 设备纪律（上机四点）

1. **单设备串行**：本清单自锁起独占 SLM+CCD；不并行任何其他硬件会话。
2. **单次 Open/Close**：采集是一个进程一次 open → 全部 430 帧 → 一次 close；中途不重启。
3. **抢锁与排队**：`--wait-until-idle 120` 等锁；**接在别的 SLM 会话后面时**必须加 `--post-acquire-delay-s 210`（SLM #1 背对背 <200 s 假死）。取不到锁 → 脚本打印「未接触设备」退 2，不碰设备。
4. **`-10002` / `-1000` 立即中止不重试**：按 `docs/dev/hardware_discipline.md` 交人工复位 SLM 控制器。

逐场证据：脚本结束打印 `slm_released=` 与 `residual_processes=`，并写入 `probe_plan.json`；判读前先确认这两行。

---

## 4. 判读门限（预注册，冻结）

| 门 | 阈值 | 含义 |
|---|---|---|
| `diff_snr` | ≥ 6.0 | 差分信号可分辨（沿用 `TARGET_SNR=6.0`） |
| `cosine_vs_predicted` | ≥ 0.8 | 差分方向与预测一致 |
| `β` | ∈ [0.75, 1.25] | 线性投影比例（幅值段内可用） |
| 两块一致性 | cos ≥ 0.8 且 RMS 比(后/前) ∈ [0.7, 1.4] | 可重复 |
| 饱和 | = 0.0 | 无饱和像素 |
| 参考漂移 | `drift_ok` | 质心不稳则该场判读作废 |

一个方向全部通过 → `gradient_usable=true`。`net_energy`（F0/M0/S0）只在有同曝光暗场时给出，否则 `available=false`，不默认 0。

**不回套**：这组门不适用于 12-01 旧批次（该批 E1 `β=1.375`、E2 `cos=0.724`，套用会判负）——那正是需要本幅值扫描的原因。

---

## 5. 预期时长

430 帧 × 5 帧/状态：单状态约 3–5 s（含曝光与落盘），**主体约 8–10 min**；加锁等待、ramp、参考与暗场步骤，全场约 **15–25 min**。超 40 min 未完成即暂停检查。

---

## 6. 失败时怎么办

| 现象 | 处置 |
|---|---|
| 锁取不到（「未接触设备」退 2） | 查别的会话持锁；不强行重跑，等释放后重跑整场 |
| `-10002`/`-1000` | 立即中止、人工复位控制器；已采数据保留、目录不删，报告写明中断位置 |
| 参考漂移 `drift_ok=false` | 该场数据照存；判读会标 `drift` 原因，不重采 |
| 无暗场 | 判读仍可跑（图像段+β），能量段 `available=false`；补采暗场后重跑判读即可，不重采主体 |
| 某方向 `gradient_usable=false` | 不重跑凑数；保留原样，进 `two_block`/β 序列描述性报告 |
