# P4 闭环可微优化三路对照：新几何相位盘清单预注册（2026-12-17）

> **服务对象**：`report/shape_trials/beam_quality_optimization_plans_20261211/README.md` §2 方案四（三路对照）与 §5 执行顺序。
> **kind**：prereg（采集前预注册，只读离线产物清单与哈希，不打开任何设备）。
> **判定**：**规则不足，不能按既有规则唯一确定本轮的相位盘清单**。本文记录已确定的全部事实、三条缺项各自卡在哪一步、以及补齐各自所需的最小离线动作。在缺项被正式裁定之前，本条目不进入连续窗口。

## 0. 设备声明

本文是离线规格。撰写时未打开、未占用 SLM、CCD、激光，未取 `bench.lock`，未运行任何采集或重拟合。

## 1. 已确定的事实（有证据）

### 1.1 三路命名与形状清单

三路为 transfer 基线、检查点反演、原点对齐反演；形状为留出形状 star、cross、annular。出处：`report/shape_trials/forward_model_synthesis_20261209/forward_model_synthesis_20261209.md` 三路对照一节，原文写明「闭环可微优化三路对照（transfer / checkpoint / 原点对齐反演，用留出形状 star/cross/annular）」。

两路原点的含义由生成脚本定义：`scripts/slm/target_phase_inversion_origin_20261211.py` 的文件头写明 checkpoint 沿用检查点拟合原点（历史口径），flat_peak 以本会话全幅平场峰位更新相机原点。

### 1.2 star / cross 现有盘与归属

| 路线 | star / cross 盘路径 | 归属依据 |
|---|---|---|
| transfer 基线 | `data/debug/target_phase_offzero_20261211/phases/{star,cross}_transfer_phase_rad.npy`（灰度码按冻结量化重建） | `target_phase_tool_20261211/phases` 下的灰度码盘已不在磁盘上；登记的源相位盘与 `{star,cross}_final_phase_rad.npy` 字节相同，重建灰度码逐位等于冻结值，见 [merged_segments_capture_plate_registration_correction_20261218.md](merged_segments_capture_plate_registration_correction_20261218.md) |
| 检查点反演 | `data/debug/target_phase_tool_20261211/phases/{star,cross}_inverted_gray993.npy`；`data/debug/target_phase_inversion_origin_20261211/R{180,220,262}/{star,cross}_inv_checkpoint_rad.npy` | 该目录清单的 `origin` 为检查点原点 `[1224.5659, 1102.6848]`，`invert_steps = 220` |
| 原点对齐反演 | `data/debug/target_phase_inversion_origin_20261211/R{180,220,262}/{star,cross}_inv_flatpeak_rad.npy` | 文件名与生成脚本的 `flat_peak` 分支一一对应 |

另有 `data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/{star,cross}/net_tto_gray993.npy`，其清单 `meta.kind = net_plates`，属 2026-12-14 新增网络路线，**不属于**三路冻结对照。

以上盘对应的受照光瞳半径为 `487 px`（`target_phase_tool` 目录）与 `180/220/262 px`（原点对齐目录），全部基于旋转前的旧几何。

### 1.3 annular

**缺**。`data/debug/target_phase_bench_capture_20261209/phases/` 只有 square、circle、cross、star、triangle 的种子与终盘；`data/debug/target_phase_tool_20261211/phases/`、`target_phase_inversion_origin_20261211/R*/`、`network_plates_v4/` 均只有 star 与 cross。`data/debug/slm_transfer/dyn_phase_matrix_20261120/` 下有 annular 的 target 与 GS 相位，但属于另一条动态相位阵线，不在冻结划分与 few-shot 流程内。`data/capture/multishape_20261210/split.json` 只把 annular 列为留出形状声明，没有对应的种子盘。

## 2. 三条缺项（逐条说明卡点）

### 缺项 A：新几何下三路对照所需的标量半径没有裁定规则（**阻塞**）

簇射光瞳的方���只吃一个标量半径、圆形硬边盘，不支持 x、y 椭圆：`src/ao_shaping/utils/wavefront/pupil_gate.py` 的 `PupilGate` 字段为 `centre_xy_px` 与 `radius_px`，判据是 `np.hypot(xx-cx, yy-cy) <= radius_px`；`src/ao_shaping/algorithm/signal_processing/pupil_gate_geometry.py` 的 `gate_radius_px()` 从配置取单个浮点。`data/debug/pupil_geometry/` 下只有 20261111 的一份裁定（`mode: panel`、`radius_panel_px: null`、`radius_status: unresolved`），没有 2026-12-16 窗口③ 的裁定文件。

窗口③ 报告给出两轴半半径 240 px 与 225 px、中心 (960, 720)，但没有规定取大轴、小轴、均值还是等面积。因此「把 240 与 225 映射成一个标量」这一步**规则不足以确定**。

### 缺项 B：生成新半径的盘缺少前置条件（**阻塞**）

- 检查点反演的基准盘生成入口 `scripts/slm/target_phase_inversion_20261210_bench_plates.py` 用 `next(...)` 在 `data/debug/target_phase_inversion_20261210/radius_scan.json` 的 `scan` 里精确匹配半径，240 与 225 都不在扫描点中（240 只出现在 `knee_evidence.radii` 的能量下降边界证据里，不是 few-shot 扫描点）；直接跑会抛 `StopIteration`。要跑需先对该半径完成 few-shot 重拟合并写入扫描点。
- 原点对齐反演的入口 `scripts/slm/target_phase_inversion_origin_20261211.py` 可接受任意半径（内部对每个半径重做 few-shot 重拟合），单次全量约 2 分钟（GPU）。但它的输入半径同样受缺项 A 约束。
- 两条路线都不需要训练新网络，只做 few-shot 重拟合；耗时不是问题，缺的是半径裁定。

### 缺项 C：annular 没有种子与留出登记（**阻塞**）

反演入口按 `{shape}_{variant}.npz` 直接读种子与终盘，annular 文件名不存在；`split.json` 也没有为 annular 登记划分。要补须新增一轮 annular 种子生成与留出登记，这一动作本身需要离线流程与冻结范围之外的决定。

## 3. 本轮结论与本条目的处置

本轮连续窗口**不包含 P4 段**。理由不是时间不够，而是上述三条缺项都没有在任何既有规则或预注册里给出裁定；按「冻结协议自身无法执行时不得放宽，停止并报告所需条件」的纪律，不得在采集现场临场挑选半径或跳过 annular。

报告所需条件（三项各自的最小离线动作，均不占设备）：

1. **标量半径裁定**：在 `data/debug/pupil_geometry/<日期>/pupil_geometry_decision.json` 写一份新裁定，明确 240 与 225 如何映射为标量（并记录取舍理由），或明确说明本轮按哪一轴取半径。此文件也是同日方向门禁复验所需的输入。
2. **新半径盘生成**：在半径裁定生效后，用 `scripts/slm/target_phase_inversion_origin_20261211.py` 以裁定半径重跑 star 与 cross，产出 checkpoint 与 flat_peak 两路盘；若同时要进检查点反演的基准入口，需把该半径补进 `radius_scan.json` 的扫描点并完成 few-shot 重拟合。产出后把文件路径与 SHA-256 写入新的预注册。
3. **annular 补齐**：另行决定是否为本轮三路对照补齐 annular 种子与留出登记；未补齐前，三路对照只能在 star 与 cross 两个留出形状上执行，并在报告中写明 annular 缺项。

## 4. 同时发现的两处口径问题（不影响冻结判据，只作记录）

1. **光瞳门控采集的 G2 证据格式**：`scripts/slm/pupil_gate_capture_20261211.py` 的 G2 分支从光瞳重测 JSON 的顶层读 `center_x`、`center_y`、`radius_px`；窗口③ 的几何证据把中心与半径放在 `verdict` 子对象里（`verdict.scan_centre_panel_px`、`verdict.radius_px`、`verdict.collect_disc_px`）。两者结构不同，直接把几何证据当 G2 证据传入会读成 0 并触发「偏差 > 2 px」分支。真实窗口前须按该段要求的格式填中心 (1200.0, 825.0) 与半径 225 px，并注明来源为窗口③ 实测，记录与旧值 262 px @ (1050.0, 712.5) 的差异。
2. **门控判据转述矛盾**：`report/shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md` 的主判据原文为「外围 Pearson 中位数 ≥ 0.15，且相对无门控基线提升 ≥ 0.05」；而 `forward_model_synthesis_20261209.md` 与 `beam_quality_optimization_plans_20261211/README.md` 转述为「提升 ≥ 0.5」。按冻结纪律以预注册原文 ≥ 0.05 为准，转述不得作为下调或改动判据的依据。

## 5. 批准状态

- [ ] 标量半径裁定——待裁定（缺项 A）。
- [ ] 新半径盘生成——待半径裁定后执行（缺项 B）。
- [ ] annular 补齐——待决定是否纳入（缺项 C）。
- [ ] 设备放行——独立于本文，待用户 go。
