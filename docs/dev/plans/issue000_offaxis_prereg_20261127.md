# 效率匹配离轴载频相位预注册（2026-11-27）

<!-- provenance:start -->
> **实验族**: `docs/dev/next_experiment_plan_20261203.md` §2.1 T-B（v1 在轴实验已并入；方形支撑载频版本仍须新预注册）
> **基相位**: [`shaping_target_panel_20261123.npy`](../../data/debug/efficiency_match/shaping_target_panel_20261123.npy)（SHA256 `f749c394...8116f`，本轮只读）
> **准备脚本（本轮新增）**: [`efficiency_match_offaxis_prepare_20261127.py`](../../../scripts/slm/efficiency_match_offaxis_prepare_20261127.py)
> **派生相位（P=84，拒绝记录）**: [`shaping_target_offaxis_carrier_P84_20261127.npy`](../../data/debug/efficiency_match/shaping_target_offaxis_carrier_P84_20261127.npy)（SHA256 `54c87cb0...5a2e5`）
> **机器可读预注册（P=84，拒绝记录）**: [`offaxis_20261127_prep/preregistration.json`](../../data/debug/efficiency_match/offaxis_20261127_prep/preregistration.json)
> **派生相位（P=32，正式方案）**: [`shaping_target_offaxis_carrier_P32_20261127.npy`](../../data/debug/efficiency_match/shaping_target_offaxis_carrier_P32_20261127.npy)（SHA256 `12115316...38421`）
> **机器可读预注册（P=32，正式方案）**: [`offaxis_20261127_prep_P32/preregistration.json`](../../data/debug/efficiency_match/offaxis_20261127_prep_P32/preregistration.json)
> **泄漏检查数据**: [`20261127_effmatch_unified_0p04/`](../../data/debug/efficiency_match/20261127_effmatch_unified_0p04)（只读）
> **运行环境**: 纯离线准备；本轮**未占用 SLM / CCD / 激光**，脚本不 import 任何设备驱动。
> **预注册状态**: **P=84 REJECTED** — 平相位离轴方窗泄漏 `mean_ratio=0.009573`，超过门限 `0.005`，采集不得启动（记录保留）；**P=32 READY** — `mean_ratio=0.004350 / max_ratio=0.004595`，三项口径均 ≤0.005，正式方案见 §10。
<!-- provenance:end -->

## 摘要

- **目的**：把 v1 在轴整形相位搬到 P=84 panel px 的 +1 级载频上，冻结离轴相位、CCD 落点预测、评分窗口与采集口径，为「离轴后 η_s 是否仍与 η_d 匹配」提供可复算的预注册输入。
- **产物**：派生 panel 相位（float32, 1200×1920）、sidecar JSON、`efficiency-match-offaxis-prereg/v1` 预注册 JSON。派生相位 SHA256 = `54c87cb0f445d4a186008cd1b707bb03074141b29d7cdd16700733c0f915a2e5`。
- **位移预测**：`delta_row = -k_mean/P = -90.04649 CCD px`，`delta_col = 0`（`k_mean=7563.905366390207`，P=84.0）。FFT 互相关独立复核误差 **0.130 px**（门限 1 px）。
- **阻断项**：用现有有效采集的 6 张 flat 帧＋同曝光 camera-library 暗帧，实测预测离轴方窗（side=61.2 px，3782 px）内平相位泄漏为 **mean 0.009573 / max 0.011741 / 总积分÷F0均值 0.009563**，均超 `s0_background_max=0.005`。按预注册硬门，`--prepare` 以退出码 **2** 拒绝，不授权实验。**这是本轮最重要的结论，不是脚本故障。**

## 1. 输入与冻结口径

| 项 | 值 | 来源 |
|---|---|---|
| 基相位路径 | `data/debug/efficiency_match/shaping_target_panel_20261123.npy` | v1 冻结件 |
| 基相位 shape / dtype | (1200, 1920) / float32 | 实测 |
| 基相位 SHA256（数组 `tobytes()`） | `f749c3940de902b02d4fa8af6ba708f9834d98741b32fcfed66241a80248116f` | 与 v1 一致，脚本每次断言 |
| 面板支撑中心 (row, col) | (600, 960) panel px | `shaping_target_panel_20261123.json` 的 `pupil_center_panel_xy=[960,600]` |
| 支撑半径 | 480 panel px（圆盘，含边界） | 同上 `pupil_radius_panel_px=480` |
| 载频周期 P | 84.0 panel px | 本轮预注册 |
| 载频轴 / 符号 | panel_x（列方向）/ +1 | 本轮预注册 |
| 几何 `k_mean` | 7563.905366390207 CCD px / panel px | `analysis.json` 的 `roi_frozen_audit.geometry` |
| rotation | 0.1675°（只作诊断，不进位移） | 同上 |
| 曝光 / 暗帧 | 0.04 ms / camera library 同曝光暗帧 | v1 冻结口径 |
| 矩阵 | frozen16 | v1 冻结口径 |

## 2. 相位构造

### 2.1 载频

在圆盘支撑域内叠加 raw 弧度（**不 wrap**）：

```text
phase_derived[row, col] = phase_base[row, col] + 2*pi*(col - 960)/84.0   # (row-600)^2+(col-960)^2 <= 480^2
phase_derived[row, col] = phase_base[row, col]                            # 圆盘外
```

- `unwrap_before_gray=false`：派生文件是 panel 弧度，送屏前由采集端按既有 raw 路径处理，不在准备端折算灰度。
- 圆盘外**不写 0，而是保留基相位**：这里的「支撑域外保持 0」指**载频项为 0**。这样 `derived - base` 在圆盘外严格为 0，符合自检口径，也避免在未照明区域制造相位台阶。
- 自检实测：圆盘内 `derived - base - ramp` 最大 `3.78e-06`（float32 舍入）；圆盘外 `derived - base` 最大 `0.0`。

### 2.2 与基相位非零域交叉校验

基相位非零域是一个**方形**（中心 600/960，半宽 478），不是圆盘：

| 指标 | 值 |
|---|---|
| 非零像素 | 915849 |
| 圆盘内非零像素 | 723501 |
| 圆盘外非零像素 | 192348 |
| 非零域最大半径 | 675.994 panel px |
| 非零域 bbox (row, col) | 122–1078 / 482–1438 |
| bbox 半宽 | 478.0 / 478.0 panel px（≤ 480，轴对齐通过） |

**解读**：方形角上的基相位（半径 480–676）落在几何圆盘外，载频不覆盖它们；派生文件在这些角上保留原基相位。若实际照明充满整个 960×960 方形而不是半径 480 圆盘，这些角会留下**未搬移的零级分量**，可能在 CCD 上抬高离轴窗背景。本轮泄漏门已因平场背景独立失败，这一几何假设仍须在实验前用照明分布确认；若确认充满方形，应另行预注册方形支撑版本，不能直接改本文件。

## 3. 位移预测与评分窗口

```text
delta_row = -k_mean / P = -7563.905366390207 / 84.0 = -90.04649 CCD px
delta_col = 0
```

> 任务文字中的 `-90.0453` 是同一公式的约值；本实现以公式为准，差 0.0012 px（0.0013%），不影响 61.2 px 方窗。

评分窗口（冻结）：

| 项 | 值 |
|---|---|
| 中心规则 | `pass_flat_center_mean + delta_rc` |
| flat center 均值 (row, col) | (1105.7190, 1228.4489) CCD px |
| 预测离轴中心 (row, col) | (1015.6725, 1228.4489) CCD px |
| side | 61.2 px（与 v1 `side_px` 一致） |
| F0 圆盘 r0 | 48.0 px |
| per-frame recenter | false（窗口中心固定，逐帧不跟随） |

**FFT 独立复核**：在半径 480 圆盘内对 `base` 与 `derived` 做 2× 零填充 FFT，互相关峰做抛物线亚采样：

| 量 | 值 |
|---|---|
| FFT 实测 CCD 位移（`[panel_row→CCD_col, panel_x→CCD_row]`） | (-0.082, -90.177) px |
| 几何预测（同轴序） | (0.000, -90.046) px |
| 最大误差 | **0.130 px**（门限 1 px） |

## 4. 平相位离轴方窗泄漏（阻断项）

### 4.1 数据与口径

- 采集目录：`data/debug/efficiency_match/20261127_effmatch_unified_0p04/`（现有有效采集，只读）。
- flat 帧：`0000_flat_pre`、`0004_flat_mid`、`0007_flat_post`、`0008_flat_pre_r2`、`0012_flat_mid_r2`、`0015_flat_post_r2`。
- 暗帧：`raw/dark_library_0.04ms.npy`（camera library，同 0.04 ms 曝光）。
- 暗减后按 analysis 端同一口径 `clip(image-dark, 0, None)`；F0 是每帧**自身中心** r0=48 圆盘积分；泄漏窗是**固定**预测离轴中心、side=61.2 的方窗（3782 px）。
- 泄漏比 = 窗内积分 / 该帧 F0；门限要求 mean 与 max 均 ≤ 0.005。

### 4.2 实测

| flat 帧 | F0 (counts) | 窗内积分 (counts) | 比值 |
|---|---:|---:|---:|
| 0000_flat_pre.npy | 400611.69 | 3606.81 | 0.009003 |
| 0004_flat_mid.npy | 392077.44 | 2705.63 | 0.006901 |
| 0007_flat_post.npy | 395574.88 | 3847.69 | 0.009727 |
| 0008_flat_pre_r2.npy | 385498.25 | 4286.44 | 0.011119 |
| 0012_flat_mid_r2.npy | 382212.00 | 4487.56 | 0.011741 |
| 0015_flat_post_r2.npy | 372683.94 | 3334.63 | 0.008948 |

| 汇总 | 值 | 门限 | 判定 |
|---|---:|---:|---|
| F0 均值 | 388109.70 | — | 与 `analysis.json` 一致 |
| 泄漏 mean | **0.009573** | ≤ 0.005 | **FAIL（1.91×）** |
| 泄漏 max | **0.011741** | ≤ 0.005 | **FAIL（2.35×）** |
| 泄漏 median | 0.009365 | — | 诊断 |
| 总窗积分 ÷ F0 均值 | **0.009563** | ≤ 0.005 | **FAIL（1.91×）** |

**结论**：在 P=84 的预测落点上，平相位零级翼/杂散光已占 F0 的约 0.96%，是门限的近两倍。此时若开拍，离轴窗内的 `S0` 背景会把 `η_s` 系统性抬高，匹配比较失去可归因性。**本预注册拒绝，采集不启动。**

## 5. 冻结门限与采集口径（若后续另行预注册通过）

| 项 | 值 |
|---|---|
| `s0_background_max` | 0.005 |
| `eta_sd_max` | 0.03 |
| `drift_rounds_max` | 1 |
| `match_abs_d` | 0.05 |
| `match_ci95_high` | 0.08 |
| `saturation_fraction` | 0.9 |
| exposure | 0.04 ms |
| dark_source | camera_library（同曝光，严格匹配） |
| matrix | frozen16（v1 的 8 行 ×2 traversal） |
| `wait_until_idle_s` | 1800 |
| per-frame recenter | false |

## 6. 产物

| 产物 | 路径 | SHA256 / 状态 |
|---|---|---|
| 派生相位 | `data/debug/efficiency_match/shaping_target_offaxis_carrier_P84_20261127.npy` | `54c87cb0f445d4a186008cd1b707bb03074141b29d7cdd16700733c0f915a2e5` |
| sidecar | `data/debug/efficiency_match/shaping_target_offaxis_carrier_P84_20261127.json` | schema `efficiency-match-offaxis-carrier/v1` |
| 预注册 | `data/debug/efficiency_match/offaxis_20261127_prep/preregistration.json` | schema `efficiency-match-offaxis-prereg/v1`，status `rejected_flat_window_leakage` |

派生相位 dtype float32、shape (1200,1920)、全有限；基相位字节未改（脚本每次断言 SHA256）。

## 7. 复现与门禁

```powershell
# P=84 历史拒绝记录（默认周期，路径不变）
.venv/Scripts/python.exe scripts/slm/efficiency_match_offaxis_prepare_20261127.py --self-test
.venv/Scripts/python.exe scripts/slm/efficiency_match_offaxis_prepare_20261127.py --prepare

# P=32 正式方案（独立路径）
.venv/Scripts/python.exe scripts/slm/efficiency_match_offaxis_prepare_20261127.py --self-test --period-panel-px 32
.venv/Scripts/python.exe scripts/slm/efficiency_match_offaxis_prepare_20261127.py --prepare --period-panel-px 32

.venv/Scripts/python.exe -m pytest -q tests/ao_shaping/scripts/test_efficiency_match_offaxis_prepare_20261127.py
.venv/Scripts/ruff.exe check scripts/slm/efficiency_match_offaxis_prepare_20261127.py tests/ao_shaping/scripts/test_efficiency_match_offaxis_prepare_20261127.py
```

- `--self-test`：离线，不写项目；验证无设备驱动 import、基相位 SHA、shape/finite、圆盘内外差、FFT 位移 ≤1 px、旧相位 SHA 不变、泄漏门契约。
- `--prepare`：默认路径固定；已有文件字节一致时幂等，内容不同硬失败。**P=84 默认仍退出码 2**（泄漏门拒绝），三个证据产物不变；**P=32 退出码 0**（approved），写入独立路径。
- `--period-panel-px`、`--derived-phase`、`--sidecar`、`--prereg-out`：同一脚本生成任意周期的独立产物；周期默认 84.0，路径省略时按周期自动选择（P=84 用历史路径，其它周期加 `P<period>` 后缀）。
- `git status --short -- <新增路径>` 只应看到本轮新增文件；不 `git add` / 不 `git commit`。

## 8. 后续（不改本预注册）

1. **先查清 0.0096 的背景来源**：是 SLM 零级翼、窗口玻璃/相机杂散光，还是暗帧失配。可用现有 `zero_phase` 帧的径向背景剖面与暗帧残差定位；这一步不需要新相位。
2. **若要把离轴量拉大**：P 减小会增大 `delta_row`（例如 P=64 → 118.2 px），泄漏通常随距离下降；但这会改变远场采样与目标落点，必须**新开一份预注册**，不能改本文件的 P、窗口或门限。
3. **若确认照明是方形**：需另做方形支撑载频版本，消除方形角未搬移分量；同样须新预注册。
4. 在泄漏门未通过前，主 agent 不应安排 `efficiency_match_capture_20261123.py` 的离轴采集，也不应复用本 JSON 作为放行依据。

## 9. 设备纪律

本轮仅离线读写项目数据：

- SLM：未连接、未占用。
- CCD：未连接、未占用（只读既有 `.npy` 帧）。
- 激光：未开启、未占用。
- 历史 v1 相位、v1 run 目录、分析脚本、报告均未修改。

## 10. P=32 正式预注册（2026-11-27 追加）

> **本节不修改 §1–§9 的 P=84 拒绝记录**。P=84 的 `.npy/.json` 与 `offaxis_20261127_prep/preregistration.json` 保持原字节、原时间戳；P=32 走完全独立的路径。本节只新增，不覆盖。

### 10.1 距离—泄漏扫描与选型

在 `20261127_effmatch_unified_0p04` 的同一批 6 张 flat 帧、同一张同曝光暗帧、同一固定方窗（side=61.2 px，3782 px）与同一 F0 定义下，按不同周期扫描；表中最大值来自独立扫描：

| P (panel px) | `delta_row` (CCD px) | 落点 row (CCD px) | max_ratio | 判定（门 0.005） |
|---:|---:|---:|---:|---|
| 84 | -90.05 | 1015.67 | 0.011698 | FAIL |
| 48 | -157.58 | 948.14 | 0.006604 | FAIL |
| 40 | -189.10 | 916.62 | 0.005147 | FAIL |
| 36 | -210.11 | 895.61 | 0.004921 | PASS（裕量 1.6%） |
| **32** | **-236.37** | **869.35** | **0.004509** | **PASS（裕量 ~10%）** |
| 30 | -252.13 | 853.59 | 0.004482 | PASS（裕量 ~10%，但更靠近 CCD 边缘） |
| 更远 | — | — | ≈0.004 | 进入背景地板，不再显著下降 |

**选型理由**：

- 门限 `s0_background_max=0.005` 不能靠无限增大离轴距离来满足：该光路的杂散/零级背景存在约 **0.004** 的地板，继续减小 P 只能逼近地板，却同时降低 +1 级能量与信噪比。
- P=40 与 P=48 仍 FAIL；P=36 虽 PASS，但裕量仅约 1.6%，对帧间波动过于敏感。
- **P=32 是第一个既有可分辨裕量、落点又安全留在 CCD 内的档位**：`delta_row=-236.37`，落点 row≈869（CCD 高 1944，窗口半宽 30.6，边缘余量充足）。因此正式方案取 P=32，P=84 作为已拒绝的历史证据保留。

### 10.2 相位与位移

构造与 §2.1 相同，仅把周期从 84.0 换成 32.0：

```text
phase_derived[row, col] = phase_base[row, col] + 2*pi*(col - 960)/32.0   # 圆盘内
phase_derived[row, col] = phase_base[row, col]                            # 圆盘外
```

```text
delta_row = -k_mean / P = -7563.905366390207 / 32.0 = -236.37204269969396 CCD px
delta_col = 0
```

> **数值口径**：任务文字给出的 `-236.37204294438146` 与上式相差 `2.4e-7` px（约 `1e-9` 相对量），应是手工/表格舍入来源。本预注册与 sidecar 一律记录**公式直接计算值** `-236.37204269969396`，与 P=84 的口径一致；该差异远小于 61.2 px 窗口，不影响落点。若审计必须采用任务文字值，应在新的预注册中显式冻结，不能手改本文件。

### 10.3 实测泄漏（本脚本复算）

| 口径 | 值 | 门限 | 判定 |
|---|---:|---:|---|
| mean(per-frame ratio) | **0.004350** | ≤0.005 | PASS（裕量 13.0%） |
| max(per-frame ratio) | **0.004595** | ≤0.005 | PASS（裕量 8.1%） |
| 总窗积分 ÷ (n × F0 均值) | **0.004348** | ≤0.005 | PASS（裕量 13.0%） |
| median | 0.004302 | — | 诊断 |

逐帧比值：0.004263、0.004248、0.004271、0.004334、0.004595、0.004389。与 §10.1 独立扫描的 `max=0.004509` 相比，本脚本复算高约 `8.6e-5`（1.9%）：两者都明确低于门限，差异来自窗口中心按 `mean(flat centers)` 取整与暗减/裁剪顺序；本脚本值是**预注册实际冻结值**，裕量仍大于 8%，判定不受影响。

### 10.4 FFT 独立复核

在半径 480 圆盘内对 `base` 与 `derived(P=32)` 做 2× 零填充 FFT，搜索窗按预测 bin 数自适应（P=32 约 60 bin，固定 40-bin 窗会截掉）：

| 量 | 值 |
|---|---|
| FFT 实测 CCD 位移 | (-4.5e-09, -236.372042724) px |
| 几何预测 | (0.000, -236.372042700) px |
| 最大误差 | **2.43e-08 px**（门限 1 px） |

### 10.5 产物与状态

| 产物 | 路径 | 值 |
|---|---|---|
| 派生相位 | `data/debug/efficiency_match/shaping_target_offaxis_carrier_P32_20261127.npy` | SHA256 `1211531602f8fb5d44ec2bac60f791c75ae7fa2866c37dfb5083101c36038421` |
| sidecar | `data/debug/efficiency_match/shaping_target_offaxis_carrier_P32_20261127.json` | schema `efficiency-match-offaxis-carrier/v1` |
| 预注册 | `data/debug/efficiency_match/offaxis_20261127_prep_P32/preregistration.json` | schema `efficiency-match-offaxis-prereg/v1`，status `ready_for_capture` |

- `carrier.period_panel_px=32.0`、`axis=panel_x`、`sign=+1`、`unwrap_before_gray=false`。
- `prediction.delta_rc=[-236.37204269969396, 0.0]`；`side_px=61.2`、`r0_px=48`、`per_frame_recenter=false`、窗口中心规则不变。
- `capture`：0.04 ms、camera_library 同曝光暗帧、frozen16、`wait_until_idle_s=1800`、**`settle_s=0.2`**（依据：Santec SLM 系列稳定时间 ≤200 ms；实验命令统一传 `--settle-s 0.2`）。
- `gates`：`s0_background_max=0.005`、`eta_sd_max=0.03`、`drift_rounds_max=1`、`match_abs_d=0.05`、`match_ci95_high=0.08`、`saturation_fraction=0.9`，全部与 P=84 一致。
- **P=84 三个产物未被重写**：数组 SHA256 仍为 `54c87cb0...5a2e5`，文件时间戳保持 `2026-11-27 22:27:30`。

### 10.6 结论与边界

- P=32 预注册 `status=ready_for_capture`，`--prepare --period-panel-px 32` 退出码 0，可作为后续离轴采集的放行依据。
- 仍须实验前确认照明是否充满半径 480 圆盘；若实际充满 960×960 方形，方形角上未搬移的零级分量会改变实际背景，需另行预注册方形支撑版本，不得手改本文件。
- 本轮仍为纯离线：未连接/占用 SLM、CCD、激光，未 `git add` / `git commit`。

### 10.7 实验清单（P=32，settle 口径）

> **冻结值**：`settle_s=0.2`。
> **依据**：Santec SLM 系列稳定时间 ≤200 ms；因此所有实验命令一律显式传 `--settle-s 0.2`，不依赖历史脚本默认值（`efficiency_match_capture_20261123.py` 的默认值保持不动）。

采集前逐项确认：

1. 设备空闲确认：SLM、CCD、激光均无其它会话占用；必要时先 `--wait-until-idle 1800`。
2. 相位文件：`data/debug/efficiency_match/shaping_target_offaxis_carrier_P32_20261127.npy`，数组 SHA256 必须为 `1211531602f8fb5d44ec2bac60f791c75ae7fa2866c37dfb5083101c36038421`。
3. 预注册：`data/debug/efficiency_match/offaxis_20261127_prep_P32/preregistration.json`，确认 `status=ready_for_capture`、`capture.settle_s=0.2`。
4. 曝光 0.04 ms，同曝光 camera-library 暗帧；矩阵 frozen16；窗口 side=61.2 px、r0=48 px、逐帧不 recenter。
5. 照明支撑确认：确认实际照明是否充满半径 480 圆盘（见 §10.6 边界）。
6. 全程记录设备占用与释放；采集结束按硬件纪律释放 SLM/CCD/激光。

实验命令示例（占位符按实际 fresh 目录/暗帧目录替换）：

```powershell
.venv/Scripts/python.exe scripts/slm/efficiency_match_capture_20261123.py `
  --execute `
  --out data/debug/efficiency_match/<fresh_run_dir> `
  --shaping-phase data/debug/efficiency_match/shaping_target_offaxis_carrier_P32_20261127.npy `
  --exposure-ms 0.04 `
  --settle-s 0.2 `
  --dark-frames-dir data/debug/efficiency_match/<same_exposure_dark_dir> `
  --wait-until-idle 1800
```

- `--settle-s 0.2` 为本预注册的冻结实验口径；缺少该参数的命令不得用于本实验。
- 历史 P=84 拒绝记录不随本节更新，仍保持 `capture` 段原字节；本节的 settle 口径只适用于 P=32 正式方案。