# 目标相位命令相位台架证据级采集（2026-12-09）

> **GitHub issue**: #265（[采集] target→phase 命令相位台架证据级采集：冻结全帧 E(0) 分母 + 互异 blaze transfer（44 帧）） — 本计划服务该 issue 的采集目的。
> **kind**: data-collection
> **采集目的**：判定「5 族目标形状（square / triangle / circle / star / **未见 cross**）的命令相位」是否在实测远场产生**可分辨、且高于 transfer 基线**的形状能量分布——即 target→phase 命令相位是否被面板真正执行并在 CCD 上成形（判 X 是否成立，不是「跑一下」）。
> **门禁**：判据在采集前冻结；**不因报告落地或时间流逝而关闭 issue**。
> **设备声明**：将占用 SLM #1（Santec SLM-200，10-bit，2π=993 @1064 nm）/ CCD（Daheng MER2-507，sn FJB24112232，@169.254.220.100；192.168.0.11 实测不可达（2026-11-16 起地址改为 169.254.220.100，链接本地直连网口））/ 激光（1064 nm）；按 `docs/dev/hardware_discipline.md` 前后报告占用与释放。单次 open，fail-fast（背靠背 open/close <200 s 会触发假死 ReadSU=-1000，只能人工重启）。

## 0. 前置条件（解锁本采集的硬门）
- [x] 上一轮 hard_stop 根因已定位（并进一步定位到判据本身）：`_group_metrics` 的 `ee_roi` 用**窗内能量**分母，而冻结分母应为**采集开始时全帧总能量 E(0)**。台基（暗帧中值 15 counts）占 221×221 采样窗能量 65.5%，令 `square_seed_0_zero` 同触 `ee_roi_lt_0.5`（0.3113）与 `core_cv_gt_1.5`（2.244）。**2026-12-09 离线复核进一步证实：未扣台基的原始全帧分母本身不可满足**——`run_20261209T032833Z/offline_hardstop_rootcause.json` 的 `checks` 显示 `frozen_ee_trip=true`、`frozen_cv_trip=true`（原始全帧 EE≈0.00428–0.0045、core_cv≈2.18–2.24），扣台基后 `pedestal_ee_trip=false`、`pedestal_cv_trip=true`。判据已锁定为全帧 E(0) 分母，不因离线证据触发而再次修订；离线复核证实该冻结判据在首个 plan-A 帧即触发（停点 3），记录触发阈值与帧，不切换诊断口径。（诊断脚本 `target_phase_bench_hardstop_rootcause_20261209.py` 已证实。）
- [x] transfer 对照退化已定位并修复入脚本：上轮 `*_3_transfer` 写的是 `zeros`（0 相位），sha256 与同组 `_0_zero` 相同（`d2f9189b…`），**不是互异相位**。脚本已加入 `_blaze_phase`（互异 blaze，period 32，理论一阶位移 ≈231 px）；**但 2026-12-09 采集时该修复未生效**（仅工作树、未提交，run_20261209T032833Z 采集时脚本为修复前版本，`plan_a_square_seed_3_transfer_gray.npy` sha256 仍为 `d2f9189b…`、gray_min/gray_max=0）。须提交、以写入相位 sha256 与 0 相位互异为证后再重采。
- [x] 面板态只读预检全过（`data/debug/target_phase_bench_capture_20261209/slm_precheck/20261209T011406Z/`：fingerprint `717865f7…`、addressing 128/128 全成功；`display_info` / `displayed_memory_number` 为**信息项**，失败仅记录、不阻断）。
- [x] 台架空闲、权威锁可获取（`DeviceLock.default("bench")` = `%TEMP%\ao_shaping\device_mutex\bench.lock`）；2026-12-09 三轮采集均正常取得锁并完成单次 open/close。
- 未满足则**不得启动**本采集。

## 0.1 执行记录（2026-12-09，三轮均判 non-evidence）

| 轮次 | mode | 画幅 | 结果 |
|---|---|---|---|
| run_20261209T022502Z | dry_run | 20 帧 | hard_stop：`square_seed_self role=self tripped=['ee_roi_lt_0.5']` |
| run_20261209T031634Z | live（仅探针） | 972×1296（2× binning） | 探针通过（centroid Δ0.52 px、peak_ratio 0.797、width_ratio 1.000、return 0.21 px），hard_stop=null；未采集形状帧 |
| run_20261209T032833Z | live | 1944×2592（binning 复位修复后） | 捕获 square_seed 组 4 帧（zero/self/other/transfer）后，组 1 即触发 hard_stop：`square_seed_zero role=zero tripped=['ee_roi_lt_0.5','core_cv_gt_1.5']`；triangle / circle / star / cross 各组与 final 变体共 40 帧未采集 |

- 三轮均在冻结判据上触发或未达证据级，判 **non-evidence**（诊断性质）；冻结判定不变，**不关闭 issue**。
- plan_b（4 次 sweep）全部「未收敛」，仅作诊断记录。
- 采集与判据细节见 `data/debug/target_phase_bench_capture_20261209/run_20261209T032833Z/`（`capture_manifest.json`、`offline_analysis.json`、`offline_hardstop_rootcause.json`）。

## 1. 采集设计（冻结项）
| 项 | 值 | 冻结时机 |
|---|---|---|
| 采样窗/网格 | 221×221 `phases/camera_xy.npy` 双线性采样（`_sample_window`） | 采集前（phases 目录已有） |
| EE 分母 E(0) | 计划 A 曝光下 0 相位平场（`flat_pre`）**全帧总能量**，采集开始时冻结，全程不改 | `_freeze_denominators` |
| 核心 CV 分母 | 各形状 `objective.core` 掩膜内的平场均值（`flat_core_mean_by_shape`） | 同上 |
| 曝光 | 本车道平场全帧 / 窗口峰值 **2000–3600 counts**，饱和像素 **0**（采集前用平场确认；**不引用台架车道 0.05 ms ~900**） | 采集前 |
| 帧序列 | **44 帧**：4 参考帧 + 40 形状帧（见下） | 采集前 |
| 探针/相位图案 | 5 形状 × 2 变体（seed/final）`panel_phase`；`*_3_transfer` 用**互异 blaze**（period 32，理论位移 231 px） | phases 目录 + 本轮生成 |
| 暗帧库 | 同 plan_a 曝光；`probe/00_dark_pedestal`（最短曝光帧，无软件挡光，如实标注 `beam_blocked=false`） | 采集前 |

**44 帧方案**：

- **4 参考帧**：
  1. `probe/00_dark_pedestal` — 最短曝光暗帧，台基参考。
  2. `probe/01_flat` — 0 相位平场（探针曝光），探针调制前基线。
  3. `probe/02_z4_defocus` — Z4 离焦探针（A=1.0 rad，Noll (2,0)），面板调制是否生效的验证帧。
  4. `flat_pre` — 计划 A 曝光下 0 相位平场，**冻结 E(0) 分母来源**。
- **40 形状帧**：5 形状（square / triangle / circle / star / **cross**）× 2 变体（seed / final）× 4 角色：
  - `_0_zero` — 组前 0 相位（**drift 参考帧**）。
  - `_1_self` — 本变体相位（**同目标多相位 1**）。
  - `_2_other` — 另一变体相位（**同目标多相位 2**）。
  - `_3_transfer` — **同曝光互异 blaze 相位**（period 32），作 transfer 几何基线；**不是 0 相位**。

**互异 transfer 相位要求（逐帧校验）**：`*_3_transfer` 写入面板的灰度相位盘 sha256 必须与同组 `_0_zero` **不同**；采集时逐帧记录 `written_phase_sha256` 并断言，写入 manifest。全屏 blaze period 32 → 一阶位移 ≈ 231 px（12-09 台架 lane `C=7551` 标定值，仅供参照，不作本 run 判据）。

## 2. 判据与门禁（采集前定，事后不放宽；用户裁定 C：相对指标口径）
- **冻结分母保留**：`EE_ROI` / 核心 `CV` 一律用采集开始时冻结的全帧总能量 `E(0)` 作分母，不回退到窗内能量分母；扣台基 / 扣零级只进诊断表，不改写判定。
- **绝对判线移除**：`EE_ROI ≥ 0.5` / `核心 CV ≤ 1.5` 等绝对判线（无生效登记）已从停止条件移除，**不得作为硬停依据**，仅作诊断表参照值记录。
- **判定改为相对指标**：
  - **浓度增益（vs 0 相位）**：成形帧（`self` / `other`）相对同组 `_0_zero` 的 `EE_ROI` 增益（正=更集中）与核心 `CV` 改善（正=更均匀）。
  - **相对 transfer 基线**：成形帧相对同曝光 `_3_transfer`（blaze）对照帧的 `EE_ROI` / 核心 `CV` 差异（正=优于基线）。**完成判据为相对 transfer 基线（同目标、同曝光，见 `docs/slm/slm_mil_transfer_methodology.md`），非绝对阈值**；须覆盖训练未见形状（含 `cross`）。
  - 零相位与 transfer 帧仅作 drift / 互异校验，不参与浓度增益判定。
- **停止条件只保留数据质量门**：
  1. 门控预检失败
  2. 台架忙 / 设备错误（`-10003` / `-10002` / 相机打不开）
  3. 饱和 = 0 与曝光窗口（本线自有全帧窗口峰值 2000–3600 counts）
  4. 逐帧相位互异校验失败（尤其 transfer 帧不得退化为 0 相位重复）
  5. 漂移参考超出范围（零相位帧质心相对 `flat_pre` 基线偏移 > `DRIFT_MAX_PX` = 15 px）
- **metric_infeasible**：任一形状在该冻结分母下 `EE_ROI` / `CV` 不可算（None / NaN）→ 逐帧标注 `metric_infeasible`，**保留数据，不静默丢弃、不硬停整轮**。
- **扣台基 / 扣零级为诊断值**：只进诊断表；报告须写「冻结口径相对判定保持 X；扣减诊断值 Y，不构成翻案」。
- **口径修正记录（2026-12-09→10）**：原始全帧分母下绝对判线 `EE_ROI ≥ 0.5` 物理不可达（原始全帧 EE≈0.004、core_cv≈2.2，见 §0 / §0.1），经用户裁定 C 改为相对指标口径。属口径修正而非放宽，修正记录随采集报告一并落盘，不事后改判已采集轮次。

## 3. 命令（可照做）
```bash
# 离线自检（不碰硬件；--dry-run stub 证明：不再伪触发、相对指标可算、transfer 帧互异、
#   漂移门与曝光窗口/饱和门可收敛）：
.\.venv\Scripts\python.exe scripts\slm\target_phase_bench_capture_20261209.py --dry-run \
  --skip-plan-b --phases-dir data\debug\target_phase_bench_capture_20261209\phases \
  --out-dir data\debug\target_phase_bench_capture_20261209\dryrun_check_<UTC>

# 上机采集（单次 open，fail-fast；--exposure-a 为起点，脚本收敛到 2000–3600/饱和 0 的证据曝光；
#   先取权威锁→预检→定曝光→冻结→44 帧；plan_b 为诊断 sweep，证据采集跳过）：
.\.venv\Scripts\python.exe scripts\slm\target_phase_bench_capture_20261209.py \
  --skip-plan-b --exposure-a <起点值，如 0.2>

# 离线分析 + 判定（冻结口径权威）
.\.venv\Scripts\python.exe scripts\slm\target_phase_bench_offline_20261209.py --run data/debug/target_phase_bench_capture_20261209/run_<UTC>
```

## 4. 产物落盘与溯源
- 数据：`data/debug/target_phase_bench_capture_20261209/run_<UTC>/`。npy 每帧单独文件、原 dtype、全帧 1944×2592、不 requantize/crop、单文件 <100 MB；目录显式 `.gitignore` 白名单（不用 `-f`）。原始数据不改。
- 结论报告：`report/shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209_evidence_20261209.md`（登记 `provenance.py::REPORTS`，同步三处，`scripts/sync_report_provenance.py --check` 必须 EXIT=0）。
- **证据级报告未产出**：2026-12-09 三轮均判 non-evidence（见 §0.1），上条报告路径留待证据级采集完成后填写；本轮仅落盘诊断性数据（`data/debug/target_phase_bench_capture_20261209/`），不生成证据级报告、不登记 provenance。
- 流水账：`docs/logs/beam-shaping/`。

## 5. 边界
本计划不构成设备启动、长时间运行、阈值修改或关闭 issue 的授权。
- **不碰他车道文件**：`report/shape_trials/pupil_b_shortloop_20261203/*`、`docs/slm/*`、`src/ao_shaping/tools/slm/transfer/{aperture_gate,preflight,validate}.py`、`src/ml/sim2f/config.py`、`report/shape_trials/s1b_20261209/`、`scripts/slm/hwverify_s1b_discriminators_20261209.py`、`scripts/slm/hwverify_s2a_pupil_knee_20261209.py`、`scripts/slm/s2a_knee_model_analysis_20261209.py`、`data/debug/attrib_ee_mismatch_20261204/`、`data/debug/s2a_knee_model_analysis_20261209/`、`.scratch/`。
- 原始数据不改；派生数据隔离在 `data/debug/<task>/`。
- 提交只 `git commit -F <msg> --only -- <本车道路径>`（`-m` 必须在 `--` 之前）。
