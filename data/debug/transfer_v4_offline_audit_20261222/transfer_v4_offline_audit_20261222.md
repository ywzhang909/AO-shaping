# 迁移整形冻结三指标离线审计与单模型免设备入口报告

- 日期：2026-12-22
- 范围：迁移整形（Transfer Shaping）实现审计、v4 冻结三项判定链复核、离线一致性测试、下一轮单模型免设备入口
- 约束：纯离线，设备停机。未打开 SLM/USB/相机、未枚举设备、未改网卡、未申请采集锁、未修改原始数据；派生与配置隔离于 `data/debug/transfer_v4_offline_audit_20261222/`
- 坐标语义：目标中心与尺寸均为 CCD 像素语义（`coordinate_system: CCD_xy_not_SLM_xy`），不把 CCD +x 当作 SLM +x

## 1. 准入判定：NO-GO

**冻结三项联合判定：FAIL。**

唯一判据：真实 transfer shaping final 相位盘对应的实测帧，按冻结三项（EE_ROI ≥ 0.5、核心区 CV ≤ 1.5、target_pearson ≥ 0.5）联合判定。

v4 冻结登记（`analysis_v4.json` `group_medians.transfer`）三项：

| 指标 | transfer 组中位数 | 冻结阈值 | 单项 |
|---|---:|---:|---|
| EE_ROI | 7.4030814e-05 | ≥ 0.5 | FAIL |
| 核心区 CV | 0.0027682 | ≤ 1.5 | PASS |
| target_pearson | -0.0383820 | ≥ 0.5 | FAIL |

核心区 CV 接近下界（0.0028），任何真实整形的网络方法 CV 都更高，因此 CV↓ 在结构上不可达；冻结三项规则保持不变，不放宽、不换口径。扣台基/扣零级、`ee_roi_window_denom`、`legacy_per_frame_cv`、`zero_order_fraction` 等仅作并列诊断，不翻案。

组间联合胜出（`group_joint_win`）：`net=False`、`net_tto=False`，即 0/10 联合胜出 transfer。这是「transfer 的 CV 结构性偏低」导致的，不构成「网络方法优于 transfer」的证据。

## 2. 实跑命令、退出码与测试通过数

所有命令在仓库根目录执行，Python 为 `.venv\Scripts\python.exe`。

| 步骤 | 命令 | 退出码 | 结果 |
|---|---|---:|---|
| 冻结三项链复核单测 | `-m pytest -q tests/ao_shaping/tools/slm/transfer/test_verify_transfer_v4_frozen_metrics.py` | 0 | 7 passed |
| v4 判定链离线复核 | `scripts/slm/verify_transfer_v4_frozen_metrics.py --capture-dir <formal_capture> --plates-dir <offzero_phases> --out <verification.json>` | 0 | `chain_ok=True status=NO-GO frame_sha=33 max_drift=0` |
| 单模型 dry-run | `scripts/slm/transfer_v4_single_model_entry.py --shape cross --config <single_model_config.json> --out <single_model_dry_run.json>` | 0 | `blocking_pass=True device_touched=False` |
| 模拟设备测试 | 同上加 `--simulate-device` | 0 | `truth_pearson=0.9998 device_touched=False` |
| 放行保护核对 | 同上加 `--execute`（无 `--i-have-authorization`） | 0 | `mode=dry-run device_touched=False`（仍不采集） |

## 3. v4 冻结三项判定链复核

复核对象：`data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture/`。

### 3.1 帧 SHA

`capture_manifest.json` 登记 33 帧（30 形状帧 cross/star × net/net_tto/transfer × 5 重复 + 3 平场帧），逐帧 SHA-256 全部一致（33/33）。`analysis_v4.json` `sha_verify` 记 30/30、bad=0（仅形状帧）。

### 3.2 相位盘 SHA 与来源缺口

`frozen_config.json` 登记的真实 transfer final 相位盘：

| 形状 | gray993 SHA-256 | 落盘状态 |
|---|---|---|
| cross | `25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526` | 一致 |
| star | `2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085` | 一致 |

gray993 是实际加载 SLM 的码值，2/2 逐位一致，判定链不因此中断。

`frozen_config.json` 还登记 `*_transfer_phase_rad.npy`：
- cross 期望 `14937fe61ac2e4797baaa259f6acefcf0723fd4a2a68a9610b346bc3a8d8c5ff`
- star 期望 `6c9d2be677a0d995e355bc5f0d07abdb9230306a40c916779880d1a1bf95856c`

这两个弧度盘在登记的 `target_phase_tool_20261211/phases/` 目录中已不存在，是**来源缺口**（非口径漂移）。`target_phase_offzero_20261211/phases/` 中现存的 `*_transfer_phase_rad.npy` 与 `*_final_phase_rad.npy` 逐位相同（cross `f7187710…`、star `9ccb92db…`），但 SHA 与 v4 登记不同，属于另一批次（offzero）的 final 盘，不能拿来替代 v4 复核盘。复核工具把该缺口记为非阻断诊断，并显式列出，不静默忽略。

### 3.3 冻结分母与采样网格

- `camera_xy.npy` 从 `target_phase_tool_20261211/phases/` 迁到 `target_phase_offzero_20261211/phases/`，SHA-256 仍为 `692ddb34fb09ac9d0c1235043b701d05270152b4b7e465465ab437776c31e19b`，与 `analysis_v4.json` provenance 一致。
- 冻结系数 `flat_extrapolation_factor` 与 `exposure_ms / flat_exposure_ms` 一致。
- 从 3 帧平场重算 `total_energy = 4168554054.5454545`、`flat_core_mean_by_shape = {cross: 823.0523382, star: 825.4618901}`，与登记逐字段一致（漂移 ≤ 1e-9 相对量）。

### 3.4 逐帧复算与分组汇总

用冻结实现 `_group_metrics` 从 30 个原始帧独立复算三项，与 `analysis_v4.json` `records` 逐字段比对，三项最大绝对漂移均为 **0.0**。从 records 重算 `group_medians`，与登记逐字段漂移均为 0.0。

复算口径（冻结实现）：
- `cv = sampled core std / frozen flat core mean`
- `ee_roi = box energy / frozen total energy`
- `target_pearson` 经 `image_metrics` 在采样窗口上计算

复算结果（见 `verification.json`）：

| 方法 | EE_ROI | CV | target_pearson |
|---|---:|---:|---:|
| net | 0.00042296 | 0.14548403 | 0.36773398 |
| net_tto | 0.00051498 | 0.14475740 | 0.53480113 |
| transfer | 0.00007403 | 0.00276820 | -0.03838197 |

## 4. 迁移整形实现审计

### 4.1 真实 final 盘与判定链

- `src/ao_shaping/tools/slm/transfer/validate.py`：`{shape}_final` 最终采集与 `{shape}_champion.npy`  champion 盘；`optical_probe.py` 的 `BEST_PHASE_FILE = "_optical_probe_best.npz"`；`zero_order.py` 的 `_final_file`。判定链中的 final 盘来自真实迁移整形优化器（`target_phase_predict_20261211._run_transfer;60steps`），不是 blaze 或几何控制。
- `src/ao_shaping/tools/slm/transfer/protocol.py`：生产门禁 `FixedAperture` / `acceptance_gate` 使用 SNR、能量、泄漏、零级重叠（默认 `min_snr=6`、`max_leakage_fraction=0.70`、`max_zero_overlap_fraction=0.05`），**不是**冻结三项。冻结三项由 `ao_shaping/algorithm/signal_processing/multishape_objective.py` 的 `image_metrics` / `target_pearson` 实现。
- `src/ao_shaping/tools/slm/transfer/acceptance_state.py`：proposal → model_pass → device_pass → accepted 四级阶梯（纯离线契约，`accepted` 只能从 `device_pass` 到达，模型分数不能直接翻案），尚未接入 GUI。

### 4.2 机上证据与失败根因

- transfer square1200（2026-10-27）：干扰后适配（对齐相关 0.34→0.84）把模型重新对上光路；纯模型提议两块被实测否决，CCD 锚定块把核心 CV 从 0.594 降到 0.573，接受 2/4 块；模型方向相关仅 0.29。结论：transfer 是唯一经过台上验证的基线，但模型只能当提议器，每块必须由实测判决。
- Phase B 候选裁定（2026-12-09）：8 个物理修正候选全部拒绝或弱支持；光瞳门控在验证集上逐位恒等（max|diff|=0，离线不可裁定）；R=262 不可分；方向梯度门中位 +0.4697 < 0.50，不通过。
- 结构性根因：v4 中 transfer 的 EE_ROI ≈ 7.4e-05、Pearson ≈ -0.038，说明能量几乎没有进目标盒；CV 低是因为场近乎空/弥散，不是因为均匀。冻结三项联合失败是真实物理结果，不是指标口径错误。

### 4.3 覆盖缺口

1. v4 phase_rad 来源盘缺失（§3.2），只剩 gray993 可逐位核对。
2. `data/debug/slm_transfer`（square1200 原始活动目录）在本 checkout 不存在，square1200 结论只能引用既有报告，无法就地复算原始帧。
3. 不存在真实 (帧, 目标) → 相位训练对；`run8_e1e2e3` 帧互相关中位 0.989，hwdataset 无目标，不能用仿真对替代真实 transfer final 盘。
4. transfer 生产门禁（SNR/能量/泄漏/零级重叠）与冻结三项是两套口径，GUI 未接入 `acceptance_state.py` 阶梯。

## 5. 下一轮单模型免设备入口

`scripts/slm/transfer_v4_single_model_entry.py` + `data/debug/transfer_v4_offline_audit_20261222/single_model_config.json`：

- 前置门禁：v4 判定链落盘一致、冻结三项登记可复算、gray993 盘 SHA、phase_rad 缺口（非阻断）、诚实登记 NO-GO。
- 无设备 dry-run：默认模式，打印未来一轮 `transfer run` 命令模板与自动停止条件，不导入设备 SDK、不枚举设备、不申请采集锁。
- 模拟设备：`--simulate-device` 生成已知真值线性相机探针（cross 真值 pearson 0.9998），验证入口数据通路。
- 显式放行：`--execute` 必须同时给 `--i-have-authorization` 才构造上机命令；本轮未给授权，保持 dry-run、不采集。
- 自动停止条件（写入 dry-run 报告）：设备打开/枚举失败即停；饱和像素 > 0 即停；采集锁失败即停；零级超冻结登记 2× 即停；连续 3 帧 target_pearson < 0 即停。

## 6. 结论与剩余缺口

**GO / NO-GO：NO-GO。** 冻结三项联合 FAIL，真实 transfer final 的 v4 实测没有把能量搬进目标盒（EE_ROI 7.4e-05、Pearson -0.038），CV 低是空场伪影。判定链本身完整可复核（帧 SHA 33/33、gray 盘 2/2、分母一致、逐帧复算零漂移），但结果不支持放行。

剩余缺口（需下一轮设备在线时处理）：
1. 恢复或重新登记 v4 phase_rad 弧度盘，使来源 SHA 可逐位核对；
2. 在真实光路上验证光瞳门控（R=262）与曝光感知标定，离线数据不可裁定；
3. 将 `acceptance_state.py` 阶梯接入 GUI，冻结三项与生产门禁并列呈现、互不翻案；
4. 补充真实 (帧, 目标) → 相位对或明确其不可获得性，避免用仿真对替代已成判据；
5. 若设备恢复，按免设备入口的自动停止条件执行单模型采集，重新复算冻结三项后由设备负责人判定是否翻案。

## 7. 待 lead 同步的索引/溯源条目

本车道未修改 `report/README.md`、索引或溯源登记。下列条目待 lead 统一同步：
- `data/debug/transfer_v4_offline_audit_20261222/`（本车道派生报告与配置）
- `scripts/slm/verify_transfer_v4_frozen_metrics.py`
- `scripts/slm/transfer_v4_single_model_entry.py`
- `tests/ao_shaping/tools/slm/transfer/test_verify_transfer_v4_frozen_metrics.py`
