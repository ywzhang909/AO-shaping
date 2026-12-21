# PINN 整形上机前置判定 checklist（离线阶段）

- 日期：2026-12-21
- 代码基线：`19d01a3e`（本车道）；数据/产物均在工作树本地，未访问 SLM、未打开相机、未取设备锁。
- 产物与证据：
  - 只读重放表：`data/debug/pinn_onsite_adapter_20261220/replay_20261221_125148/replay.json`
  - 离线体模链路：`data/debug/pinn_onsite_adapter_20261220/offline_pipeline_20261221_125148/offline_pipeline.json`
  - 上游目标掩膜冻结：`data/debug/pinn_onsite_adapter_20261220/targets/manifest.json`
  - 探针盘 SHA 校验通过：`data/debug/target_phase_net_machine_20261214/probe_plate/manifest.json`
  - 光瞳几何：`data/debug/pupil_geometry/20261211/pupil_geometry_decision.json`、`data/debug/pupil_d2_20261221/half_width_compare_20261221.json`
  - 12-14 黄金样本与冻结分母：`data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture/`

## 摘要

本轮只做离线推进，不产生任何上机结论。四项物理前置判据 1/4 通过，判定为 **NO-GO**：光瞳几何未收敛（新旧满量级不一致，且旧半径已被停止记录推翻）、曝光窗未与整形帧独立标定、上游目标尺度未经台架实测确认、物理门控（光瞳内调制覆盖）未验证。离线体模给不出比零相位帧更好的结果，说明"相位→远场"这条链在当前离线配置下无法支撑四目标判定；只读重放表同样表明 PINN 未在冻结三指标上胜过同形状 transfer 参照。

## 1 四项物理前置判据

| # | 判据 | 阈值（预先固定） | 实测值 | 判定 | 证据 |
|---|---|---|---|---|---|
| 1 | 光瞳几何收敛 | 同一量级、同一测量口径下，新旧半径相对差 ≤ 10%，且中心有实测值 | x 轴半宽相对变化 0.319（`within_10pct=false`）；y 轴 `within_10pct=true`；`pupil_geometry_decision.json` 明确 `radius_status=unresolved`、`center_status` 无实测中心 | **NO-GO** | `half_width_compare_20261221.json`、`pupil_geometry_decision.json` |
| 2 | 曝光窗 | 整形帧曝光下无饱和、且零级（或整形斑）落在线性区；平场与整形帧均有该曝光的独立记录 | 12-14 实测整形帧只有 `1.2 ms` 一档，平场 `0.022 ms` 系另一档；后续 12-21 探测中平场峰值已达 `255` 上限（`flat_peak=255.0`） | **NO-GO** | `capture_manifest.json`、`half_width_compare_20261221.json` 的 `flat_peak` |
| 3 | 目标尺寸可行 | 目标特征尺寸 ≥ 实测平场 FWHM 的 2 倍，且在软件窗（800 CCD px）内完整 | 平场 FWHM `16×13 px` = `35.2×28.6 µm`；上游 600 px 目标框在 800 px 软件窗内可完整采样，但**该尺度从未在台架上实际显示过** | **NO-GO（未实测确认）** | 平场 FWHM 记录；`targets/manifest.json` |
| 4 | 物理门控 | 相位只作用在受照光瞳内，光瞳外覆盖率为 0 | 受照光瞳半径未收敛，当前冻结前向仍按整块面板施加相位，光瞳外区域不被调制而留在零级 | **NO-GO** | `pupil_geometry_decision.json`、离线体模零级占比 |

结论：四项中 0 项可判 GO，第 3 项属"几何上可行但无实测确认"。任何据离线体模或只读重放得出的"可用于整形"说法均不成立。

## 2 离线体模链路结果（不是实测帧）

链路：冻结探针盘相位（SHA 校验通过）→ 12-14 冻结前向 + nuisance 拟合 → 192×192 软件窗模拟帧 → 冻结三指标；同时用同一前向的零相位帧作决定性零假设。

- 模拟帧 SHA-256：`0bd6a9bf…`（192×192），零级占比 `0.0`
- 冻结分母取自该模拟帧：总能量 `1415668.74`，目标核心均值 dt `35.0935` / star `35.0685`

| 目标 | 口径 | EE_ROI | 核心 CV | target_pearson |
|---|---|---|---|---|
| 上游 DT | 探针相位帧 | `0.125934` | `0.00209` | `-0.01230` |
| 上游 DT | 零相位帧（零假设） | `0.125936` | `0.00210` | `-0.01243` |
| 上游星形 | 探针相位帧 | `0.249609` | `0.00088` | `-0.01898` |
| 上游星形 | 零相位帧（零假设） | `0.249611` | `0.00088` | `-0.01918` |

读法：探针相位帧与零相位帧的三指标差异全部落在 `1e-5` 量级，`target_pearson` 甚至比零假设更负。也就是说，在这套冻结前向与软件窗配置下，PINN 相位对相机窗内的成形几乎没有贡献。这与"精度链的瓶颈在光路项，而不是网络项"的既有结论一致，本表只用于说明链路可运行、可复现，不作为评选依据。

## 3 只读重放：形状 × 方法冻结三指标

数据为该目录下 30 帧（含整形 20 帧），SHA 全部一致（`count=30, bad=0`）。分母按平场曝光 `0.022 ms` 线性外推到整形帧 `1.2 ms`（系数 `54.5455`），不做背景扣除。联合胜出判据：EE_ROI↑、CV↓、target_pearson↑ 三项同时优于**同形状** transfer 中位数。

| 形状 | 方法 | n | EE_ROI | 核心 CV | target_pearson | 联合胜出 |
|---|---|---|---|---|---|---|
| cross | net | 5 | `0.00022383` | `0.16812` | `+0.27076` | 否（CV 劣于参照） |
| cross | net_tto | 5 | `0.00035782` | `0.19509` | `+0.52603` | 否（CV 劣于参照） |
| cross | transfer | 5 | `0.00003543` | `0.00294` | `-0.02710` | 参照 |
| star | net | 5 | `0.00065508` | `0.13556` | `+0.46922` | 否（CV 劣于参照） |
| star | net_tto | 5 | `0.00067946` | `0.11155` | `+0.54589` | 否（CV 劣于参照） |
| star | transfer | 5 | `0.00011273` | `0.00273` | `-0.05100` | 参照 |

逐帧联合胜出：net `0/10`，net_tto `0/10`。形状覆盖仅 cross 与 star；上游 DT、上游星形（新掩膜）没有任何实测帧，因此其结论记为证据缺口，不得登记为胜利。

解释边界：transfer 在 CV 上的优势来自它把能量集中在极小的核心内（EE_ROI 也相应极低），这并不意味着 transfer 是更好的整形方法；冻结判据要求三项同时占优，PINN 恰在 uniformity 项上落败，这是本次唯一可读出的可判定结论。

## 4 离上机还差什么

1. **光瞳几何必须收敛**：需要在同一次照明标定里同时给出中心坐标与半宽，并对 x/y 两轴给出一致的半径与容差，否则无法把相位门控到受照光瞳内，第 4 项不可能通过。
2. **曝光窗必须单独标定**：整形帧与平场必须在同一曝光档上各自给出未饱和的记录，否则分母外推系数无法从"约定值"变成"测量值"。
3. **上游目标必须至少显示一次**：600 px 目标框的几何可行性只是纸面结论，需要一次实际显示并读出 FWHM 与核心位置。
4. **物理门控需要一次可判别实验**：在光瞳内施加相位、光瞳外保持不变，验证零级能量确实随相位调制下降，而不是被整面板相位抹平。

回报约束：`replay` 与 `offline-pipeline` 两个子命令都不触碰设备；上机仍须 `--device-release`、`--confirm RUN` 与设备锁空闲三重放行，且需用户手动许可。

## 5 最小采集集设计

按"每项判据一次可判别采集"的最小集设计，总计 6 个采集块：

| 块 | 目的 | 帧数与配置 | 验收 |
|---|---|---|---|
| A | 光瞳几何收敛 | 照明标定，x/y 两轴各 64 步，同曝光档 `0.15 ms`，重复 2 次 | 两轴中心一致、半宽相对差 ≤ 10%、未饱和 |
| B | 曝光窗 | 平场 3 档（低/中/高），整形 3 档，扫描保证峰值 < 满量程 90% | 选定档位无饱和且信噪比最高 |
| C | 上游 DT 首次显示 | 上游 DT 掩膜相位 + 轻倾斜，5 次重复 | 目标轮廓可辨、中心落在软件窗内 |
| D | 上游星形首次显示 | 上游星形掩膜相位 + 轻倾斜，5 次重复 | 同上 |
| E | 物理门控判别 | 光瞳内相位、光瞳外零相位；对照组为整面板相位，各 5 次 | 光瞳外零级占比显著下降 |
| F | 基线对照 | cross / star 的 transfer 与 net 各 5 次，新曝光档重采 | 与 12-14 帧在冻结三指标上可比 |

以上块均需在放行后执行，且每块采集结束立即保存到 `data/debug/` 下新时间戳目录，禁止覆盖既有产物。

## 6 复现

```bash
.venv\Scripts\python.exe -m ruff check scripts/slm/pinn_onsite_adapter_20261220.py tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py
.venv\Scripts\python.exe -m pytest tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py -q
.venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py replay --out data/debug/pinn_onsite_adapter_20261220/replay_<时间戳>
.venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py offline-pipeline --targets dt star --out data/debug/pinn_onsite_adapter_20261220/offline_pipeline_<时间戳>
```

本轮执行结果：ruff 退出码 `0`（全通过）；pytest `14 passed, 1 skipped`（跳过项为工作树缺失的 `dump` 相机网格）；`replay` 与 `offline-pipeline` 退出码均为 `0`。
