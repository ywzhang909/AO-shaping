# target→phase 命令相位台架证据级采集报告（2026-12-10）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/target_phase_bench_capture_20261209.py`](../../../scripts/slm/target_phase_bench_capture_20261209.py)
> **复现命令**: `python scripts/slm/target_phase_bench_capture_20261209.py --phases-dir data/debug/target_phase_bench_capture_20261209/phases --out-dir data/debug/target_phase_bench_capture_20261209/run_<UTC> --skip-plan-b`
> **数据/关联脚本**: [`scripts/slm/target_phase_bench_capture_figures_20261210.py`](../../../scripts/slm/target_phase_bench_capture_figures_20261210.py)
> **运行环境**: 硬件（SLM #1 Santec SLM-200 @1064 nm / CCD Daheng MER2-507 / 激光 1064 nm）；本轮为上机实测采集，权威锁全程持有、单进程一次 open、正常 close，退出码 0。
> **说明**: 按裁定 C（相对指标口径）完成 44 帧证据级采集（4 参考 + 40 形状帧），含未见形状 cross。EE_ROI 分母为采集开始时冻结的全帧总能量 E(0)=76,374,411 counts（不回退）；绝对判线 EE≥0.5 / CV≤1.5 仅作诊断参照，退出停止条件。判定改为相对指标（成形帧对 0 相位浓度增益、对同曝光 blaze 几何对照的 EE_ROI 与核心 CV 差异）。该 blaze 帧（`_3_transfer`，period 32 线性闪耀）是互异几何对照，**不是** transfer shaping 算法基线，本报告不宣称「完成判据成立」，与真正 transfer shaping 基线的成形质量对比尚未完成。数据同时构成（CCD 远场光斑、SLM 相位盘、目标掩膜）三元组，供离线训练「远场光斑+相位 → 目标远场相位」模型。
<!-- provenance:end -->

## 摘要

2026-12-10 10:01:42（本地时区）启动、10:03:12 结束的上机采集，以单次 SLM open、全程持有权威锁的方式完成 44 帧证据级数据落盘（文件数 88，计划 A 帧数 40）。采集目的为判定 5 族目标形状（square / triangle / circle / star / 未见 cross）的命令相位是否被面板真正执行、在实测远场产生可分辨的形状能量分布。本轮用作对照的 `_3_transfer` 帧是全屏线性 blaze（互异几何对照），**不是** transfer shaping 算法基线，二者不可等同（详见 §4.2）。

**实测确认结论**：按裁定 C，成形帧相对 blaze 几何对照（`_3_transfer`，互异相位）的 EE_ROI 差异为 +0.0007～+0.0014、核心 CV 差异为 +0.327～+0.720，5 族形状（含未见 cross）10 组全部为正，说明命令相位被面板执行、能量按目标重分布，且相对该 blaze 几何对照目标框内能量占比与核心均匀性更高。**但该 blaze 帧是互异几何对照，不是 transfer shaping 算法基线**，故本报告不宣称「完成判据成立」——与真正 transfer shaping 基线的成形质量对比尚未完成。相对 0 相位基线的差异为 EE −0.0003～−0.0006、核心 CV +0.3～+1.5：EE 略负说明目标框内能量占比未因命令相位而提升，CV 为正仅表示按目标重分布/均匀化，不能读作「浓度增益」。绝对 EE_ROI 为 0.0012～0.0039（冻结全帧分母），是「目标框为全帧极小子集」的结构量级，不是成形质量信号，仅作诊断参照。

**数据质量门全部通过**：曝光收敛至 0.12 ms（峰值 2985 counts，饱和像素 0，落在窗口 2000–3600）；探针光路通过（质心偏移 0.72 px、峰值比 0.787、二阶矩宽度比 1.000）；逐帧相位 sha256 互异（零相位 `11770da8db…`、transfer `e216ce3fd1…` 与成形帧均不同）；零相位到平场前参考漂移 ≤0.31 px（远低于 15 px 停线）；`metric_infeasible_rows=[]`。

**设备占用与释放**：占用 SLM #1（Santec SLM-200，标识 `22030108`）、CCD（Daheng MER2-507，sn `FJB24112232`，169.254.220.100）、1064 nm 激光；10:01:43 取锁，10:03:11 释放锁，10:03:12 正常关闭 SLM #1，退出码 0，无残留进程。

## 1. 采集计划与门禁冻结

采集计划写入 `../../../../../../../../beam-shaping/logs/plans/issue265_target_phase_bench_evidence_20261209.md` 并绑定 GitHub issue #265（[采集] target→phase 命令相位台架证据级采集：冻结全帧 E(0) 分母 + 互异 blaze transfer（44 帧），标签 needs-hardware）。

### 1.1 44 帧方案

| 类别 | 帧数 | 说明 |
|------|------|------|
| 参考帧 | 4 | 暗帧台基、平场、Z4 离焦探针、平场前参考（flat_pre） |
| 形状帧 | 40 | 5 族形状（square / triangle / circle / star / 未见 cross）× 2 变体（seed / final）× 4 角色（zero / self / other / transfer） |

每组 4 帧的角色定义：

- **zero**：全 0 相位基线，兼作该组漂移参考帧。
- **self**：本变体目标形状的优化相位。
- **other**：同形状另一变体的相位（跨变体一致性检验）。
- **transfer**：互异 blaze 相位（32 周期线性闪耀），非 0 相位，作为互异几何对照（**非** transfer shaping 算法基线；与真正 transfer shaping 基线的成形质量对比未在本报告范围内）。

### 1.2 冻结判据与裁定 C

判据在采集前冻结，不因报告落地或时间流逝而变更。分母口径：

| 量 | 定义 |
|----|------|
| EE_ROI 分母 | 采集开始时冻结的全帧总能量 E(0)=76,374,411 counts（不回退） |
| 核心 CV 分母 | 各形状 objective.core 掩膜内平场均值（`flat_core_mean_by_shape`） |
| 零级光占比分子 | 以冻结平场质心为心、半径 40 px 的盘内能量；盘内能量 1,014,213 counts，占比 0.01328 |

裁定 C（用户 2026-12-10 裁定）的四点硬性口径：

1. **冻结全帧 E(0) 分母不回退**——窗内分母、扣台基、扣零级仅进诊断表。
2. **绝对判线 EE≥0.5 / CV≤1.5 从停止条件移除**——仅作诊断参照，不再触发硬停。
3. **判定改为相对指标**——成形帧对 0 相位的浓度增益、对同曝光所谓「transfer 基线」的 EE_ROI / 核心 CV 差异，且须覆盖未见形状 cross。（裁定冻结时称后者为「transfer 基线」；本轮实现中该帧实为互异 blaze 几何对照，**不是** transfer shaping 算法基线，见 §4.2 更正。）
4. **停止条件只保留数据质量门**——预检失败、台架忙/设备错误（−10003 / −10002）、饱和像素非 0 或曝光越出 [2000, 3600] 窗口、逐帧相位互异校验失败、漂移参考 >15 px；不可行度量逐帧标注 `metric_infeasible` 并保留数据（本轮 `[]`）。

术语：能量集中度描述统一使用「E(r)/E(0) 下降 50% 处半径」，不使用其他表述。

## 2. 设备占用与时间线

按 `../../../docs/dev/hardware_discipline.md` 报告占用与释放。设备声明：SLM #1 Santec SLM-200（10-bit，2π=993 @1064 nm）/ CCD Daheng MER2-507（sn `FJB24112232`，169.254.220.100，链路本地直连；192.168.0.11 实测不可达已作废）/ 1064 nm 激光。主测相机按序列号确定，不使用 IP。

| 时刻（本地） | 事件 | 证据 |
|--------------|------|------|
| 10:01:43,074 | 取得权威锁 `bench.lock` | 采集日志 L1「已取得权威锁」 |
| 10:01:43 | 打开相机 `Open cam FJB24112232 success. width=2592, height=1944` | 日志 L25 |
| 10:01:46,956 | 单进程一次 open SLM #1 成功，「相机与 SLM 已打开（单进程一次 open）」 | 日志 L27、L48 |
| 10:01:46,987 | 哨兵[probe]：权威锁持有=True，仓库根 bench.lock 变化=False | 日志 L49 |
| 10:01:54,389 | 哨兵[freeze]：权威锁持有=True，bench.lock 变化=False | 日志 L74 |
| 10:03:11,891 | 哨兵[final]：权威锁持有=True，bench.lock 变化=False | 日志 L250 |
| 10:03:11,894 | 采集完成：计划 A 帧数=40、文件数=88 | 日志 L251 |
| 10:03:11,895 | 权威锁已释放 | 日志 L252 |
| 10:03:12,157 | 「成功关闭SLM #1」 | 日志 L260 |
| — | 进程退出码 `EXIT=0` | 日志 L261 |

**假死防护**：SLM #1 背靠背 open/close 间隔 <200 s 会触发 ReadSU=−1000 假死。本轮前一车道预检 Close 于 01:54:26Z，采集 02:01:42Z 启动，间隔约 7 分钟，远超 200 s；日志显示单进程一次 open、一次 close，无重复 open。残留进程=0 记录于预检 `slm_precheck/20261210T015426Z/`。

**设备释放结论**：SLM #1、CCD、激光均已释放并正常关闭，无残留占用进程；权威锁已释放，未影响后续车道。

## 3. 数据质量门（实测确认）

### 3.1 曝光收敛

| 尝试 | 曝光 (ms) | 峰值 (counts) | 饱和像素 | 判定 |
|------|-----------|---------------|----------|------|
| 0 | 0.20 | 4095（满量程） | 42 | 饱和，收敛失败 |
| 1 | 0.12 | 2985 | 0 | 通过，落在 [2000, 3600] 窗口 |

`exposure_window.converged=true`；41 帧相机帧使用 0.12 ms，另 3 帧探针/参考使用 0.02 / 0.05 ms（暗台基与平场探针，非形状帧）。

### 3.2 探针光路

| 指标 | 值 | 门 |
|------|----|----|
| 质心偏移（平场→Z4 离焦） | 0.72 px | — |
| 峰值比 | 0.787 | — |
| 二阶矩宽度比 | 1.0003 | — |
| 综合 | pass=true | 光路有效 |

探针相位 Noll [2,0]（离焦）、幅度 1.0 rad、半径 240 px。无软件快门/激光控制，暗场为最短曝光下限帧（`beam_blocked=false`），非验证暗场。

### 3.3 逐帧相位互异

40 个计划 A 帧分 10 组，每组 4 帧写入相位 sha256 互异；零相位 sha256 `11770da8db…`、transfer sha256 `e216ce3fd1…`（各组同一 blaze）与成形帧均不同；transfer 帧质心恒为约 (1238, 870.7)，偏向零级方向，zero/self/other 帧质心约 (1234, 1106.5)，位于平场中心——与「互异 blaze 生效、对照不退化」一致。

### 3.4 漂移与度量可行性

零相位到平场前参考漂移 ≤0.31 px（门 15 px）；`metric_infeasible_rows=[]`，无不可行度量。冻结分母于 2026-12-10T02:01:57Z 写入 manifest。

## 4. 相对判定结果（裁定 C）

裁定 C 的相对指标为「成形帧相对同曝光 blaze 几何对照的 EE_ROI 与核心 CV 差异」，用于判定命令相位是否被面板执行、能量是否按目标重分布。该 blaze 几何对照**不是** transfer shaping 算法基线，故相对差异为正不构成「完成判据成立」。图 1 给出逐形状（seed / final）的相对差异，图 2 给出冻结分母下的绝对量级以说明结构背景。

![图1 相对 blaze 几何对照的 EE_ROI 与核心 CV 差异](figures/fig1_relative_judgment.png)

**图 1**：裁定 C 相对判定（对照为 `_3_transfer` blaze 几何对照，非 transfer shaping 基线）。左：EE_ROI（self − blaze）差异，5 族形状 seed/final 全为正（+0.0007～+0.0014）；右：核心 CV（self − blaze）差异，全为正（+0.32～+0.71）。含未见形状 cross，差异全为正说明面板执行了命令相位、能量按目标重分布且相对 blaze 几何对照目标框内占比与均匀性更高；blaze 把光整束打出目标框（构造性对照），不代表成形质量优于 transfer shaping 基线。

![图2 冻结分母下的绝对指标量级](figures/fig2_metric_landscape.png)

**图 2**：冻结全帧分母下的绝对指标（按角色）。左：绝对 EE_ROI 0.0012～0.0039，因目标框仅为全帧极小子集而天然接近 0，是结构量级；右：绝对核心 CV 在 transfer/zero 帧偏高、self/other 偏低，反映能量重分布。两图仅作诊断参照，不构成硬停依据。

### 4.1 逐形状相对指标汇总（seed/final 平均）

| 形状 | EE(self−zero) | EE(self−transfer) | CV(self−zero) | CV(self−transfer) | 双相位 Pearson | 漂移 (px) |
|------|---------------|-------------------|---------------|-------------------|----------------|-----------|
| square | −0.00034 | +0.00132 | +0.896 | +0.703 | 0.9972 | 0.19 |
| triangle | −0.00042 | +0.00107 | +0.406 | +0.428 | 0.9968 | 0.11 |
| circle | −0.00038 | +0.00121 | +0.848 | +0.707 | 0.9968 | 0.21 |
| star | −0.00062 | +0.00074 | +0.324 | +0.327 | 0.9970 | 0.15 |
| cross（未见） | −0.00057 | +0.00088 | +1.535 | +0.714 | 0.9967 | 0.31 |

**全局范围**：EE(self−transfer) +0.0007～+0.0014；CV(self−transfer) +0.327～+0.720；EE(self−zero) −0.0003～−0.0006；CV(self−zero) +0.32～+1.54；双相位 Pearson ≈0.997；绝对 EE_ROI 0.0012～0.0039。

### 4.2 判定说明

- **相对 blaze 几何对照（`_3_transfer`）**：10 组全部为正，且 unseen cross 为正——成形帧相对该 blaze 几何对照稳定提升目标框能量占比与核心均匀性。这一正差异是**构造性的**：blaze 把整束光沿闪耀方向打出目标框（实测 blaze 帧质心 y≈870.7 px，与 zero/self 帧 y≈1106.5 px 相差约 236 px，超过目标框 221×221 的半宽约 110 px），框内 EE 天然更低，故该差异只证明「面板在搬光、相位互异、能量按目标重分布」。**该 blaze 帧是互异几何对照，不是 transfer shaping 算法基线**；与真正 transfer shaping 基线（同目标、同曝光、由 transfer shaping 算法生成的成形相位）的成形质量对比尚未完成，本报告不宣称完成判据成立。
- **相对 0 相位**：EE(self−zero) −0.0003～−0.0006、CV(self−zero) +0.32～+1.54。EE 略负说明命令相位未把能量额外集中到目标框（相对全帧冻结分母，框内能量占比未提升），CV 为正仅表示按目标重分布/均匀化，**不能读作「浓度增益成立」**；结合 transfer 帧质心偏向零级、self/zero 帧质心位于平场中心，判定为「相位被面板执行、能量按目标重分布」而非「能量集中度量提升」（实测确认）。
- **双相位相关性** ≈0.997：同形状 seed/final 两相位远场高度相关（诊断参照，非硬停依据）；该值高不代表两相位相同——相位 sha256 互异已单独校验。
- **绝对量级**：EE_ROI 0.0012～0.0039 远低于已移除的绝对判线 0.5，是冻结全帧分母的结构结果，仅作诊断参照，不作为成形质量结论（实测确认 + 归因推断）。

## 5. 双重用途数据完备性（训练三元组）

本轮采集数据同时服务于证据级判定与离线模型训练。每帧可配成（CCD 远场光斑、SLM 相位盘、目标形状掩膜）三元组：

| 成分 | 文件 / 字段 | 规格 |
|------|-------------|------|
| CCD 远场光斑 | `run_20261210T020143Z/plan_a/*.npy` 与 `flat_pre.npy` | uint16 全帧 2592×1944，原始 dtype、未量化/裁剪，单帧约 10 MB |
| SLM 相位盘 | `run_20261210T020143Z/phases/plan_a/*_gray.npy` | uint16 1200×1920 面板灰度盘，与相机帧按 `written_phase_sha256` 对应 |
| 目标形状掩膜 | `data/debug/target_phase_bench_capture_20261209/phases/*.npz` | 每组含 `target` 221×221 float32∈{0,1}、`core` 221×221 bool、`panel_phase` 1200×1920 float64、`model_phase` 384×384 float64 |
| 采样坐标 | `data/debug/target_phase_bench_capture_20261209/camera_xy.npy` | 全帧→221×221 目标窗的冻结采样网格 |

40 个形状帧（5 形状 × 2 变体 × 4 角色）每帧均具备上述四要素，配对关系由 manifest 中 `label` / `variant` / `phase_index` / `written_phase_sha256` 与相位盘 sha256 双重锁定。原始数据未改动，派生数据全部位于 `data/debug/target_phase_bench_capture_20261209/` 下，经 `.gitignore` 白名单显式授权入库（仅 npy/npz），不依赖 `-f`。

**离线推断（非实测结论）**：该三元组可用于训练「远场光斑 + 相位 → 目标远场相位」模型；本报告不训练模型，仅声明数据完备性，模型性能须由后续独立实验验证。

## 6. 复现命令与校验结果

| 步骤 | 命令 | 退出码 | 关键输出 |
|------|------|--------|----------|
| 采集 | `python scripts/slm/target_phase_bench_capture_20261209.py --phases-dir data/debug/target_phase_bench_capture_20261209/phases --out-dir data/debug/target_phase_bench_capture_20261209/run_20261210T020143Z --skip-plan-b` | 0 | `采集完成: 计划A帧数=40 文件数=88`；`权威锁已释放`；`成功关闭SLM #1` |
| 制图 | `python scripts/slm/target_phase_bench_capture_figures_20261210.py` | 0 | 写出 fig1（54,653 B）、fig2（54,114 B），无字形缺失告警 |
| 溯源校验 | `python scripts/sync_report_provenance.py --check` | 见 §7 提交前校验 | — |
| 回归 | `python -m pytest tests/ao_shaping/scripts/test_report_provenance.py -q` | 见 §7 提交前校验 | — |

采集以 `.\.venv\Scripts\python.exe`（Python 3.13.2）在 PowerShell 后台执行，日志编码 UTF-16-LE；`ctx_execute` 默认解释器 numpy 损坏，涉及 numpy 的读取均走上述 venv。

## 7. 结论与任务项

**实测确认**：

- 44 帧证据级采集完成（4 参考 + 40 形状，含未见 cross），文件数 88，退出码 0，设备正常释放关闭。
- 数据质量门全部通过：曝光收敛、光路探针通过、相位互异、漂移 ≤0.31 px、无不可行度量。
- 相对 blaze 几何对照（`_3_transfer`，互异相位）EE_ROI 与核心 CV 差异 10 组全为正，覆盖未见 cross——说明命令相位被面板执行、能量按目标重分布，相对该几何对照目标框内占比与均匀性更高。
- 冻结全帧 E(0) 分母未回退，绝对判线仅作诊断参照，退出停止条件。

**尚未完成 / 不宣称**：

- 本轮 `_3_transfer` 是互异 blaze 几何对照（period 32 线性闪耀），**不是** transfer shaping 算法基线。blaze 把整束光打出目标框，框内 EE 天然更低，故相对差异为正只证明「面板在搬光、相位互异」，**不等同于成形质量优于 transfer shaping 算法基线**。
- 与真正 transfer shaping 基线（同目标、同曝光、由 transfer shaping 算法生成的成形相位）的成形质量对比尚未完成，**本报告不宣称「完成判据成立」**。
- 相对 0 相位：EE(self−zero) −0.0003～−0.0006（目标框内能量占比未提升）、CV(self−zero) +0.32～+1.54（仅表示按目标重分布/均匀化），**不宣称「浓度增益成立」**。

**任务项清单**：

| 项 | 状态 | 证据 |
|----|------|------|
| issue #265 绑定与采集计划 | 完成 | 计划文档头部 GitHub issue 行 |
| 44 帧采集（含 cross） | 完成 | manifest `plan_a.frame_count=40`、`frames` 88 项 |
| 冻结分母 + 相对判据（裁定 C） | 完成 | manifest `frozen_denominators`、`relative` 字段 |
| 互异 blaze transfer 对照 | 完成 | transfer 相位 sha256 `e216ce3fd1…` 与零相位互异 |
| 训练三元组完备性 | 完成 | npz 掩膜 + 相位盘 + 全帧 npy + camera_xy |
| 溯源登记与校验 | 见提交前校验 | `scripts/_common/provenance.py` 条目 |

**仅作诊断、不作为结论**：绝对 EE_ROI 量级、双相位 Pearson 高相关、扣台基/扣零级口径。

**未验证 / 后续**：离线模型训练性能不在本报告结论内，须独立实验。
