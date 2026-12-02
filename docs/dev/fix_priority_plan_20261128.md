# 问题表修复方案：不影响执行路径的三项（2026-11-28）

> **阶段**：P0/P1/P2 修复的第一阶段——只做「不触发执行路径、不碰硬件、不覆盖他人改动」的部分。
> **原则**：共享工作树已有 250+ 个 M 状态文件，所有改动采用「新增文件 + 定点 hunk」，禁止整文件覆盖。

---

## 1. 效率口径统一 η = E_blaze / F0

### 1.1 现状（勘察结论）

**代码侧已基本统一**：

| 落点 | 文件:行 | 状态 |
|------|---------|------|
| 规范加载器 | `src/ao_shaping/gui/slm/closed_loop_shaping.py:307–343` | ✅ 强制 F0 分母，拒绝 `lobe.ratios[blaze_order]` |
| 通用估算器 | `src/ao_shaping/gui/slm/closed_loop_shaping.py:286–305` | ✅ `flat_zero_transfer_fraction(E, F0)`，非法分母报错 |
| 探针数据产出 | `src/ao_shaping/tools/slm/calibration/diffraction_efficiency/probe.py` | ✅ 写 `baseline_zero_window_counts`、`blaze_energy`、饱和统计 |
| 测试锁定 | `tests/ao_shaping/gui/slm/test_closed_loop_efficiency_report.py` | ✅ 18+ 测试，拒绝旧口径分母 |
| 历史对比脚本 | `scripts/slm/analyze_diffraction_vs_shaping_utilization_20261126.py` | ✅ 仅作诊断，标注不参与效率计算 |

**待补强点**：

1. **文档告警**：`docs/tools/slm_diffraction_efficiency.md` 需补充「旧三窗口径已弃用，禁止跨口径换算」的明确声明。
2. **报告标注**：`report/shape_trials/energy_utilization_20261126.md` 已有对比表，但需检查是否每张 η 表都带饱和状态列。
3. **GUI 报告**：`shaping_efficiency_report()` 输出需确认 F0/E_blaze 原始值和饱和状态一起出现在卡片中。

### 1.2 本轮改动（不改代码逻辑）

- ✅ 本文档记录口径统一状态与待办。
- ⏳ 补充 `docs/tools/slm_diffraction_efficiency.md` 口径警告段落。
- ⏳ 检查报告模板中饱和状态列的完整性。

---

## 2. 多形状掩膜统一与预注册阈值

### 2.1 现状（勘察结论）

| 落点 | 文件:行 | 状态 |
|------|---------|------|
| 各形状独立生成掩膜 | `src/ao_shaping/algorithm/signal_processing/multishape_objective.py:73–96` | ⚠ 每形状各自算 `box`/`core`，但 `box = target > 0.5`、`core = erosion(box, 2)` 是**同一确定性口径**，可比值成立 |
| 方框掩膜构建器 | `src/ao_shaping/utils/image/target/masks.py:143` `build_box_core_masks` | ❌ **不能**作为多形状统一入口（只支持方框，表达不了三角/圆/星） |
| 形状验收判读 | `src/ao_shaping/tools/slm/transfer/validate.py:989–991` | ✅ 逐 shape 调 `target_at`，掩膜由 `ShapeObjective` 内部派生 |
| relL2 阈值 | 无 | ❌ 无预注册阈值；且 `rel_l2` 已被物理预测模型 A/B 占用，形状验收不得借用 |

**CV=0.1530 的归属**：来自 `report/shape_trials/multishape_capability/diagnosis_and_transfer_20261023.md`
的列方向低信号区，不是真实光斑均匀度；不得再用作验收结论。

### 2.2 本轮改动

- ✅ 冻结前草案 v2：`docs/dev/transfer_multishape_acceptance_prereg_20261128.md`
  （判据改为产线实际字段 `target_pearson` / `ee_roi` / `cv` / 零饱和，**未冻结**）。
  已撤回 v1 的 `rel_l2` 判据与「统一到 `build_box_core_masks`」方案。
- ✅ 离线 pilot 探针：`scripts/slm/pilot_multishape_acceptance_probe_20261128.py`
  （+ 10 测试）。跑 `live_no_gs_cv_20261024` 得 pearson 0.877–0.884、ee 0.409–0.640、
  cv 0.310–0.416；复算值与产线 `manifest.metrics` 最大差 `8.44e-04` → 同一口径。
- ✅ 实验 pilot 驱动：`scripts/slm/pilot_multishape_acceptance_live_20261128.py`
  （+ 10 测试）。只调已有加锁外壳（`--wait-until-idle --execute`），判读走离线探针。
- ⏳ 代码侧「`ShapeObjective` 接收预计算 `(box, core)`」**本轮未做**：该文件正被其他车道
  修改，避免冲突；且已确认掩膜口径本身是一致的，此改动只省一次腐蚀，不是正确性问题。
- ⚠ 阈值仍不可冻结的两条新证据（离线，见 `agent_notes_20261128.md` 离线复盘三项）：
  ① 该 checkpoint 的模型侧 `cv` 比实测好一个量级（0.10–0.20 vs 0.58–1.25），且峰位差
  2–26 px ⇒ 模型不能当验收判据；② 目标函数里 `energy` 权重 2.0 拉不动 `ee_roi`
  （所有 arm 停在 0.10–0.13，预注册门禁 ≥0.70）⇒ 门禁指标与目标函数不一致。

---

## 3. 采集降时的离线验证

### 3.1 现状（勘察结论）

| 参数 | 当前值 | 消费方 | 改动影响 |
|------|--------|--------|----------|
| `discard_frames` | 默认 3 | `closed_loop_bench.py`、采集脚本、`capture_s1_mapping_disambiguation_20261124.py` 等 | 仅物理采集流程，不直接影响后端门禁 |
| `measure_frames` | 1 或 3 | 均值化/多帧统计 | 影响采集质量，不直接绑定门禁 |
| `min_train_rows` | 4 | `closed_loop_shaping.py:595/823/890` 的 `AdaptationPolicy` | 门禁判据依赖，改采集参数不触发它 |
| `async_capture_write` | 默认 False | `_CaptureWriter`（`validate.py:82`） | 需显式传参启用 |

**墙钟数据**：
- 采集占 40.3%（84.33 s / 209.2 s），出处 `report/shape_trials/closed_loop_speed_tsne_20261125/closed_loop_speed_analysis_20261125.md`。

**测试覆盖**：
- `tests/ao_shaping/gui/slm/test_closed_loop_bench.py`：直接断言 `cam.frames_taken`，改 3→2 需同步更新。
- `tests/ao_shaping/scripts/test_capture_s1_mapping_disambiguation_20261124.py`、`test_probe_a1_zero_order_alignment_20261127.py`：断言 `discard_frames=3`。
- `tests/ao_shaping/tools/slm/transfer/test_capture_io.py`：测异步 npz 写入一致性。

### 3.2 本轮改动（离线，不碰硬件）

**步骤 1：离线验证脚本**（新增文件，不改现有代码）

- 脚本：`scripts/slm/offline_capture_timing_validation_20261128.py`
- 输入：
  - `data/debug/slm_transfer/<session>/manifest.json`
  - `<session>/sample_*.npz`
  - `<session>/session.json`
- 校验项：
  1. 每条采集样本的 `discard_frames` / `measure_frames` 参数记录是否一致
  2. 实际保存帧数与参数的关系
  3. 每轮采集耗时分布（验证 3→2 帧的时间差）
  4. `async_capture_write` 开关与落盘一致性
- 输出：逐条校验表格 + 模拟参数改动后的影响对照。

**步骤 2：不改默认值，只做验证**

- 3→2 的改动留待离线验证报告出来、用户确认后再动代码。

---

## 4. 执行顺序（本轮实际完成）

| 顺序 | 任务 | 文件 | 状态 |
|------|------|------|------|
| 1 | 本文档 | `docs/dev/fix_priority_plan_20261128.md`（新建） | ✅ |
| 2 | 采集降时离线验证脚本 + 单测 | `scripts/slm/offline_capture_timing_validation_20261128.py`、`tests/ao_shaping/scripts/test_offline_capture_timing_validation_20261128.py`（新建） | ✅ 8 测试通过 |
| 3 | η 口径文档告警 | `docs/tools/slm_diffraction_efficiency.md`（定点 hunk） | ✅ |
| 4 | 效率溯源展开模块 + 单测 | `.../diffraction_efficiency/efficiency_provenance.py`、`tests/.../test_efficiency_provenance.py`（新建） | ✅ 5 测试通过，真实 summary 复现 η=0.19274475 |
| 5 | 多形状预注册阈值草案 v2 | `docs/dev/transfer_multishape_acceptance_prereg_20261128.md`（新建） | ✅ 判据改用产线字段；**未冻结**（可达性未知，见 §2.1） |
| 6 | 多形状掩膜代码统一 | `multishape_objective.py` | ⏳ 下一阶段（文件被其他车道占用；已确认口径本身一致，改为纯性能项） |
| 7 | 报告模板饱和列检查 | `report/shape_trials/energy_utilization_20261126.md` | ✅ 已有饱和/资格列（探针表 §4） |
| 8 | 多形状 pilot 离线探针 + 单测 | `scripts/slm/pilot_multishape_acceptance_probe_20261128.py`、`tests/ao_shaping/scripts/test_pilot_multishape_acceptance_probe_20261128.py`（新建） | ✅ 10 测试通过；真实运行口径对账差 8.44e-04 |
| 9 | 多形状 pilot 实验驱动 + 单测 | `scripts/slm/pilot_multishape_acceptance_live_20261128.py`、`tests/ao_shaping/scripts/test_pilot_multishape_acceptance_live_20261128.py`（新建） | ✅ 10 测试通过；空跑自检 + 外壳命令构造已验证，**未实验** |
| 10 | pilot 离线复盘（物理预测模型 vs 实测 + 阶段时间线 + 逐迭代指标） | `scripts/slm/analyze_pilot_run_20261128.py`（新建） | ✅ 真实 run 复算：图相关 0.595–0.822、模型 cv 0.10–0.20 vs 实测 0.58–1.25 ⇒ 该 checkpoint 不能当验收判据 |
| 11 | 采集脚本补记录（默认 `--dump-history --timing-out` + 采后自动复盘） | `scripts/slm/pilot_multishape_acceptance_live_20261128.py`、同名单测 | ✅ 15 测试通过；`--from-run` 离线重跑 exit 0 |
| 12 | 平面相位起跑 200 iter 可微优化验证 | `scripts/slm/offline_diffopt_from_plane_20261128.py`（新建） | ✅ `--accept-every 1` 下 46–99 步追平闭环参照 cv，200 步末 0.063–0.083；不 accept 则被 RMS cap 卡死（假阴性） |

---

## 5. 不做的事项

- 不改任何默认采集参数（3→2 等留待验证后确认）。
- 不碰硬件、不申请设备窗口。
- 不整文件覆盖，不碰 `cli_help_golden.json`、`focus_probe.py` 等他人车道文件。
- 不改 `multishape_objective.py` 等核心算法逻辑，本轮只做方案和验证脚本。
