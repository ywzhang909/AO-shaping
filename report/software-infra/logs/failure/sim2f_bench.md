# sim2f_bench 失败个案台账

> **过程记录**，由 `python scripts/report/extract_failure_notes.py --write` 自动生成，勿手改正文条目；
> 补充经验请写回对应的正式报告，再重跑本脚本。
> **不作为现行结论依据**——每条均回链正式报告与设备任务启动脚本。
> 文档状态：历史冻结（个案事实以来源报告为准）。

共 7 条。

## F-20261222-01 首窗口数据与复核

- **日期**：2026-12-22　**状态**：未标注　**证据密度**：2
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../sim2f_bench/issue272_onsite_20261222/README.md)
- **设备任务启动脚本**：`scripts/slm/issue272_identity_probe_20261222.py`（正文推断）
- **关联排障条目**：待归纳

[执行记录](../../../data/debug/sim2f_issue272_onsite_20261222/plan.md)保留计划差异。[原始清单](../../../data/debug/sim2f_issue272_onsite_20261222/capture_20261222T0836Z/manifest.json)记录设备、命令、时间、退出码及逐帧哈希。[分析结果](../../../data/debug/sim2f_issue272_onsite_20261222/capture_20261222T0836Z/analysis.json)包含完整曲线和分组统计。数据仅在本机实验目录保存。以下命令离线校验原始哈希并重算结果。

```powershell
.venv\Scripts\python.exe -B scripts\slm\issue272_onsite_analysis_20261222.py --capture data\debug\sim2f_issue272_onsite_20261222\capture_20261222T0836Z
```

## F-undated-06 G0-4 未通过归因: 瞳面中心偏移扫描 (纯离线)

- **日期**：未标注　**状态**：未标注　**证据密度**：9
- **证据来源**：标题信号
- **来源报告**：[pupil_center_sweep.md](../../../sim2f_bench/twin_vs_hw_corpus/20261027/pupil_center_sweep.md)
- **设备任务启动脚本**：`scripts/ml/calibrate_sim2f_pupil_center.py`
- **关联排障条目**：T-sim2fbench-01

<!-- provenance:start -->
> **生成脚本**: [`scripts/ml/calibrate_sim2f_pupil_center.py`](../../../../scripts/ml/calibrate_sim2f_pupil_center.py)
> **复现命令**: `python scripts/ml/calibrate_sim2f_pupil_center.py`
> **数据/关联脚本**: [`src/ml/sim2f/bench.py`](../../../../src/ml/sim2f/bench.py)
> **数据/关联脚本**: [`src/ml/sim2f/optics.py`](../../../../src/ml/sim2f/optics.py)
> **数据/关联脚本**: [`src/ao_shaping/utils/slm/phase_embed.py`](../../../../src/ao_shaping/utils/slm/phase_embed.py)
> **运行环境**: 离线（只读 runs/sim2f_bench/session 的实测产物 + runs/sim2f_fair 的 checkpoint/语料；torch 仅重建网络相位与孪生预测帧，无 SLM / 无相机）
> **说明**: G0-4 还差 0.01 的归因: 遍历瞳面中心偏移 (13x13, ±120 px) 看 min ncc(实测 net, 孪生 net) 能否达到 0.5; 最优偏移 (0,+20) px 落在 ±20 px 判据带内, 但 5 px 细化在 (+10,-15) px 得到 0.5053, 说明门限恰好压在孪生保真度上; 含重建复现 (2.2e-11) 与网络前向的设备依赖性 (CPU vs CUDA 差 1.0e-3 ncc)
<!-- provenance:end -->

- 被测会话: `runs/sim2f_bench/session/` (实验系统, `--backend hw --samples loop`, 24 样本)
- 被测读数: `min ncc(measured net, twin net) = 0.4898` (G0-4 门限 `0.50`, 差 0.0102)
- 会话的瞳面放置: `session.json.pupil_placement.pupil_center_is_default = true`, 即 `--pupil-center-xy`
  没传、方框贴在面板中心 `(960, 600)`, 角点 `(510, 150)`。`runs/sim2f_bench/README.md` §6.1 第 2 步
  (「确认照明瞳面位置」) **跳过了** —— 本页就是查这一步的代价。
- 脚本: `scripts/ml/calibrate_sim2f_pupil_center.py` (可重跑, 不碰硬件)
- 写于: 2026-10-27, 扫描**之前**

## 0. 预注册判据 (写于任何扫描数据之前, 事后不得改)


…（正文截断，完整证据见来源报告）

## F-undated-05 5. 对「标定已失效」的推论与代价

- **日期**：未标注　**状态**：未标注　**证据密度**：2
- **证据来源**：标题信号
- **来源报告**：[report.md](../../../sim2f_bench/optical_scale_20261027/report.md)
- **设备任务启动脚本**：`scripts/ml/diagnose_sim2f_optical_scale.py`
- **关联排障条目**：T-sim2fbench-01

**H1 未接受 (否决) ⇒ 没有证据说「128 格 ↔ 面板 px」的映射变了。** 因此**不需要**因为这条假说去重训网络或改面板嵌入半径。

1. **已训练网络**: 语料仍按 `region_span_px = 900` 生成。若 H2 也被接受, 那么网络学到的仍然是**旧离焦**下的远场, 换到新离焦后会有系统偏差 —— 但这是离焦的问题, 不是映射的问题, 处置见下。

2. **面板嵌入**: `compose_pupil_dof(radius_px=450)` 保持不变 (它与 `region_span_px = 900` 是配套的)。

3. **H2 未接受 ⇒ 没有证据说相机离焦 / 零级占比失效。** 因此也不需要因为离焦去重训网络。真正的差距 (中位 ncc +0.6247 vs 目标 +0.7500) 仍未被归因, 本报告不猜它来自哪个量。

4. **无论哪条假说的结论如何, 本报告都不改任何已入库文件** (`src/**`、`runs/sim2f_bench/README.md`、上一条 lane 的脚本与报告都只读)。真要落地, 应当是另一条 lane 显式做「改标定量 → 重生成语料 → 重训 → 重测门禁」的完整闭环, 而不是在这里顺手改一个常数。

## F-undated-04 2f 实验系统数字孪生的远场尺度 / 离焦标定是否已失效 (纯离线诊断)

- **日期**：未标注　**状态**：未标注　**证据密度**：12
- **证据来源**：标题信号
- **来源报告**：[report.md](../../../sim2f_bench/optical_scale_20261027/report.md)
- **设备任务启动脚本**：`scripts/ml/diagnose_sim2f_optical_scale.py`
- **关联排障条目**：T-sim2fbench-01

<!-- provenance:start -->
> **生成脚本**: [`scripts/ml/diagnose_sim2f_optical_scale.py`](../../../scripts/ml/diagnose_sim2f_optical_scale.py)
> **复现命令**: `python scripts/ml/diagnose_sim2f_optical_scale.py`
> **数据/关联脚本**: [`scripts/ml/validate_sim2f_vs_hw_corpus.py`](../../../scripts/ml/validate_sim2f_vs_hw_corpus.py)
> **数据/关联脚本**: [`src/ml/hwdataset/records.py`](../../../src/ml/hwdataset/records.py)
> **数据/关联脚本**: [`src/ml/sim2f/config.py`](../../../src/ml/sim2f/config.py)
> **数据/关联脚本**: [`src/ml/sim2f/optics.py`](../../../src/ml/sim2f/optics.py)
> **数据/关联脚本**: [`src/ao_shaping/drivers/sim/bench_twin.py`](../../../src/ao_shaping/drivers/sim/bench_twin.py)
> **数据/关联脚本**: [`src/ao_shaping/tools/slm/bench_twin_calibrate.py`](../../../src/ao_shaping/tools/slm/bench_twin_calibrate.py)
> **运行环境**: 离线（只读 data/debug/ 的 pkl；孪生在 CPU 上跑 torch，无设备、无 GPU 必需）
> **说明**: 2f 实验系统数字孪生的远场尺度 / 离焦标定是否已失效: H1 (region_span_px, 25 点扫描 600–1200 px) 否决 —— 25 个点上无一点同时满足宽度比 ∈ [0.9, 1.1] 与中位 ncc >= 0.75; H2 (相机离焦 / 零级占比) 亦否决 —— defocus_m 相对差 1.2 % 未超 20 %, 中位 ncc 提升 +0.0002 未达 0.05。两条假说都被否决, 现有证据不足以说「标定已失效」: 中位 ncc 仍停在 +0.6247 (门限 +0.7500), 归一化 L1 仍停在 1.3425 (门限 0.50); 不据此改任何已入库标定量
<!-- provenance:end -->

- H1 (否决): 25 个 region_span_px 上没有一点同时满足 (a) 宽度比 ∈ [0.9, 1.1] 与 (b) 中位 ncc >= 0.75
- H2 (否决): defocus_m 相对差 1.2 % 未超 20 %; 中位 ncc 提升 +0.0002 未达 0.05; 中位 L1 1.3324 未达 0.5

…（正文截断，完整证据见来源报告）

## F-undated-03 回归验证

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../sim2f_bench/issue272_effect_20261222/README.md)
- **设备任务启动脚本**：`tests/ao_shaping/ml/sim2f/test_synth.py`（正文推断）
- **关联排障条目**：待归纳

- 定向测试：`tests/ao_shaping/ml/sim2f/test_synth.py`与`tests/ao_shaping/ml/sim2f/test_loop.py`，31项通过，退出码0。
- sim2f全量测试：`tests/ao_shaping/ml/sim2f`，424项通过，退出码0。
- 命令行前后对照：`cli_before.log`、`cli_after.log`、`cli_final.log`与`cli_evidence/`。
- 实验数据：`results_effects.json`、`experiments.py`、`experiments_missing.py`、`stage_ablations/results_ablation.json`、`stage5/results_stage5.json`、`stage5/README.md`、`source.diff`。

## F-undated-02 已采纳项的实现与兼容性

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../sim2f_bench/issue272_effect_20261222/README.md)
- **设备任务启动脚本**：`tests/ao_shaping/ml/sim2f/test_synth.py`（正文推断）
- **关联排障条目**：待归纳

第8项增加了`--calibrated`，支持`errors.NAME`嵌套覆盖和Zernike JSON对。改前旧命令退出码为0，两个新用法退出码均为2；改后三条命令退出码均为0。旧默认产物的SHA-256为`87ec61cc…45a2`，改前改后一致；元数据仅有计时字段差异，配置内容相同。定向单测直接断言标定配置相等与嵌套字段类型正确。

第7项在`LoopConfig`中增加`common_noise`，默认关闭。关闭时反馈帧与评分帧沿用独立噪声流，旧默认产物不变；开启时仅五条最终评分臂（flat、net_open、net_probe、net_closed、oracle）共用一次固定种子探测噪声，探测与重拟合反馈仍保持独立。测试确认默认关闭、无探测器时该开关为空操作，且开启时每样本只追加一次共享评分读取。

## F-undated-01 实验方法

- **日期**：未标注　**状态**：未标注　**证据密度**：0
- **证据来源**：正文硬异常证据兜底（标题本身无信号）
- **来源报告**：[README.md](../../../sim2f_bench/issue272_effect_20261222/README.md)
- **设备任务启动脚本**：`tests/ao_shaping/ml/sim2f/test_synth.py`（正文推断）
- **关联排障条目**：待归纳

每项先声明收益假设、基线、指标、适用条件和有效判据，再运行配对对照。功能型建议以命令退出码、配置相等性、产物哈希和单测为准。对无法取得独立实测证据的项目，只报告代码事实或合成结果，不外推实机收益。阶段1至3在calibrated数字孪生上做累加、移除与参数匹配对照，阶段4使用四类负对照，阶段5做缩减规模七路径闭环诊断并明确标注规模限制。

