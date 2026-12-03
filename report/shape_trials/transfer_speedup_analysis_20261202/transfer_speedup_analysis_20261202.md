# Transfer shaping 算法计算流程与加速点分析（2026-12-02）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 纯离线分析，未占用 SLM / CCD / 激光；2026-12-02 生成
> **说明**: transfer shaping 四阶段 CCD 锚定整形（transport_cv → mono12_cv → mono12_continue → mono12_dense）的计算流程与并行度分析：阶段/形状间严格串行，单设备会话为关键路径唯一瓶颈；实测 ab_session_20261124 单形状墙钟 779.3 s（square）/ 838.1 s（star），每块 7.8–18.3 s；GPU 微基准优化器单步 7.4–53.0 ms、K=8 相对 K=1 为 2.42–4.23×（次线性）；端到端 301 s（=300.96 s，落盘 journal.json 核算）中优化器 <0.5%。按收益排序的加速点：减曝光阶梯/探针设备等待、默认异步落盘、并行拟合早停、复用已落盘采集离线重拟合、收紧迭代与早停参数。数字均由落盘 JSON 复核。人工撰写。
<!-- provenance:end -->

## 摘要

- transfer shaping 的主链路为 **四阶段 CCD 锚定整形**（`transport_cv → mono12_cv → mono12_continue → mono12_dense`），各阶段以上一阶段接受的相位为起点，**阶段之间严格串行**。
- 单个 SLM/CCD 设备会话是**关键路径上的唯一瓶颈**：每块需 SLM 写入、SLM settle、CCD 抓帧、曝光阶梯与落盘。优化器本体占比极小。
- 实测 ab_session_20261124（square / star 各 4 阶段，共 68 个采集块）单形状墙钟约 **779 s（square）** 与 **838 s（star）**；每块 7.8–18.3 s，主要由 I/O 与设备等待构成。
- 离线 GPU 微基准显示，优化器单步仅 **7.4–53.0 ms**，K=8 批前向相对 K=1 为 **2.42–4.23×**（次线性）；端到端 301 s 中优化器占比 <0.5%。因此**批前向 K 不是主要加速途径**。
- 按预期收益排序的加速点：（1）减少采集块与曝光阶梯的设备等待；（2）并行拟合 worker 提前停采（已实现，需核对默认开关与收益）；（3）复用已落盘采集做离线重拟合，避免重采；（4）收紧迭代上限与早停参数；（5）CPU 线程数与写盘并行的核对调优。

## 1. 计算流程（现状）

| 层级 | 位置 | 行为 |
|------|------|------|
| 形状与阶段调度 | `runners/slm/transfer_shapes_runner.py::run_stages` | 按 `order` 生成 `(shape, stage)` 对；`order="stage"` 时按阶段优先，`"shape"` 时按形状优先。代码注明两种顺序**不声称**有墙钟收益。 |
| 阶段配方 | `tools/slm/transfer/stages.py::STAGE_RECIPES` | 4 阶段：块数 4 / 8 / 12 / 4（每形状 28 块，与 `multishape_scale_live_20261028.md` §3.2 一致）；每块更新次数 15 / 20 / 15 / 20；`phase_lr` 0.03→0.015；`bit_depth` 8→12；仅第 4 段使用宽载波模型与 `window_step=2.0`。 |
| 单块循环 | `tools/slm/transfer/workflow.py`（约 L1080–1107） | 以上一块相位为起点，构造 `ShapeObjective`，用 `DifferentiableUniformityOptimizer`（`n_candidates=K`）做 `updates` 次梯度更新，每次更新受 `phase_rms_cap` 限幅。 |
| 采集 | `tools/slm/transfer/capture.py` | 独占 SLM USB；逐探针写 `sample_*.npz`；曝光阶梯每档 0.6 s settle 加落盘（`max_steps=12`）。循环在每个探针前检查 `stop_acquisition.request`。 |
| 异步落盘 | `tools/slm/transfer/validate.py::_CaptureWriter` | 单线程 `ThreadPoolExecutor(max_workers=1)`，最大积压 3。注释实测：一次 `np.savez_compressed` 耗时 **1155 ms**，占两次采集间隔约 5.1 s 的 **23%**，与下一次 SLM settle 重叠可移出关键路径。 |
| 并行拟合 | `tools/slm/transfer/parallel_fit.py` | **独立进程**，不碰设备；流式写 `loss_trace.jsonl`；损失足够低或平台期时写 `stop_acquisition.request` 让采集提前结束；`--finalize` 时调用权威 `fit.fit`。 |
| 权威拟合 | `tools/slm/transfer/fit.py::fit` | 默认 `--iterations 100`，`--patience 8`，`--min-delta 1e-4` 早停；`EarlyStopper` 生效。 |
| 回放与验证 | `tools/slm/transfer/replay_phases.py::replay`、`validate.py` | 基于已落盘采集与相位做离线回放；不需要设备。 |

线程数：`blur.py`、`direction.py`、`axial.py`、`local_response.py`、`validate.py` 中有 `torch.set_num_threads(4)` 硬编码（本次未做实测对比）。

## 2. 实测耗时（落盘 cost.json，已逐文件复核）

| 形状 | 阶段 | 块数 | 墙钟 (s) | 每块 (s) |
|------|------|-----:|---------:|---------:|
| square | transport_cv | 11 | 199.7 | 18.15 |
| square | mono12_cv | 19 | 239.2 | 12.59 |
| square | mono12_continue | 27 | 210.8 | 7.81 |
| square | mono12_dense | 11 | 129.6 | 11.79 |
| **square 合计** | | **68** | **779.3** | |
| star | transport_cv | 11 | 201.7 | 18.34 |
| star | mono12_cv | 19 | 198.7 | 10.46 |
| star | mono12_continue | 27 | 300.8 | 11.14 |
| star | mono12_dense | 11 | 136.9 | 12.45 |
| **star 合计** | | **68** | **838.1** | |

注意：ab_session 的块数（11/19/27/11）与 `STAGE_RECIPES` 的块数（4/8/12/4）不一致，且各阶段 `config.json` 记 `blocks=4` 而 `cost.json` 记 `blocks=11`。该会话目录含 `ab_replay_square_retry`、`ab_validate_base`、`ab_validate_refit` 等 A/B 子目录，属 A/B 对照配置，**不能直接用 STAGE_RECIPES 推算墙钟**；块数差异的确切来源（重试/接受循环/配置叠加）未在本报告内定位，需按 T4 在下一次实验前核对该会话的配置与 journal。

## 3. GPU 微基准（优化器本体）

| 指标 | 数值 | 来源 |
|------|------|------|
| 单步 `update()` 耗时 | 7.4–53.0 ms（grid 32→128，K 1→8；`median_s`） | `results.json`（48 配置点） |
| K=8 相对 K=1 | 2.42–4.23×（grid 32/64/128 按形状平均；次线性） | 同上 |
| 端到端墙钟（含 I/O） | 301 s | `data/debug/slm_transfer/20261117_202916/journal.json`（capture 起点→direction_check 终点 = 300.96 s，8 阶段全 `complete`） |
| 优化器占端到端比例 | <0.5%（优化器本体 ≈1 s） | 由 7.4–53.0 ms 量级对 301 s 推得 |

端到端阶段拆解（由落盘 `journal.json` 逐阶段核算，验证 I/O 主导结构）：

| 阶段 | 墙钟 (s) | 占比 |
|------|---------:|-----:|
| capture | 85.85 | 28.6% |
| fit | 23.11 | 7.7% |
| CCD_model_blocks | 80.54 | 26.8% |
| CCD_anchored_blocks | 100.25 | 33.3% |
| raw_data_audit | 5.58 | 1.9% |
| summary | 2.76 | 0.9% |
| direction_check | 1.99 | 0.7% |
| nominal_initialization | 0.01 | ~0% |

结论：K 批前向只能压缩优化器本体，对端到端几乎无影响。

## 4. 并行度分析

| 环节 | 并行度 | 原因 |
|------|--------|------|
| 设备采集（SLM 写入 / settle / CCD 抓帧） | 1（串行） | SLM USB 独占；曝光阶梯逐档串行 |
| 同一阶段内各块 | 1（串行） | 第 *k* 块以第 *k−1* 块接受相位为起点 |
| 阶段之间 | 1（串行） | 阶段 *n+1* 以阶段 *n* 接受相位为起点 |
| 形状之间（square / star） | 理论可并行，但受单设备约束 | 共享同一 SLM/CCD，实际只能串行或分时 |
| npz 落盘 | 1 线程，与下一次 settle 重叠 | `_CaptureWriter` |
| 并行拟合 worker | 1 进程，与采集并行 | `parallel_fit.py`，不占设备 |
| 优化器 K 候选 | K（批前向） | GPU 批量，次线性收益 |

因此，**关键路径是设备串行链**。在不新增设备的前提下，并行收益只能来自把非设备工作（落盘、拟合、回放）移出链路。

## 5. 加速点（按预期收益排序）

| # | 加速点 | 类别 | 依据 | 预期与风险 |
|--:|--------|------|------|------------|
| 1 | 减少曝光阶梯与探针次数：复用上一阶段或参考帧的曝光档，不再每块重走 12 档 × 0.6 s 阶梯 | 减设备等待 | 阶梯每档 0.6 s settle 为固定开销 | 收益取决于阶梯命中率；需用 `capture` 日志核对命中率，**本次未量化** |
| 2 | 核对并默认开启 `async_capture_write`，使 npz 写入与 settle 重叠 | 并行 | 注释实测每次 1155 ms，约占间隔 23% | 理论上可减约 23% 的采集间隔；需对比 `profile_timing` 分段数据确认开关默认值，**本次未核对** |
| 3 | 用并行拟合 worker 的早停（`stop_acquisition.request`）截断探针序列 | 减迭代/减采集 | 已实现；损失够低即停 | 收益取决于损失曲线形态；需以 `loss_trace.jsonl` 复核停止时机 |
| 4 | 复用已落盘采集做离线重拟合（`replay` / `fit` 直接读 `sample_*.npz`） | 复用测试数据 | `ab_session_20261124` 各阶段已有 `capture_*.npz` 与 `iterations.pkl` | 不占设备；但重拟合结果不得用于选模型或调阈值（冻结规则） |
| 5 | 收紧拟合迭代上限与早停（`--iterations 100`、`--patience 8`） | 减迭代 | 默认值较保守 | 需以已落盘 `iterations.pkl` 复核收敛迭代号，**本次未统计** |
| 6 | 用 K 候选批前向（`--candidates K`） | 并行（GPU） | 微基准 K=8 为 2.42–4.23× | 仅作用于优化器本体，端到端收益可忽略，**低优先级** |
| 7 | 核对 `torch.set_num_threads(4)` 硬编码 | 并行（CPU） | 多个模块硬编码 | 未测量；仅在拟合成为瓶颈时有意义 |
| 8 | 多形状分时复用同一设备会话（减少会话切换开销） | 减设备开销 | `run_stages` 按形状/阶段循环 | 需确认会话重建是否计入墙钟，**本次未量化** |

## 6. 任务项

- [ ] T1：统计 ab_session_20261124 各块曝光阶梯命中档数与 settle 次数（来源：各 `capture_*.npz` 的 manifest 与 `capture_records.pkl`）。
- [ ] T2：核对 `async_capture_write` 与 `profile_timing` 的默认值，并以已有分段数据计算落盘占比。
- [ ] T3：对 `iterations.pkl` 统计每块收敛迭代号，验证 `--iterations 100` 与 `--patience 8` 是否过宽。
- [ ] T4：解释 ab_session 块数（68/形状）与 `STAGE_RECIPES`（28/形状）的差异，确定实验配置来源。
- [ ] T5：离线重拟合基准：仅读取已落盘采集，记录 wall-clock，与原 `cost.json` 比较（不触碰设备）。
- [ ] T6：完成后补登 `scripts/_common/provenance.py::REPORTS` 与 `tests/ao_shaping/scripts/test_report_provenance.py::_PREEXISTING_BROKEN`，并运行 `scripts/sync_report_provenance.py --check`。

## 7. 指标与参数

| 参数 | 取值 | 来源 |
|------|------|------|
| 阶段数 | 4 | `stages.py::STAGE_RECIPES` |
| 每形状块数（recipe） | 28（4/8/12/4） | 同上 |
| 每块更新次数 | 15 / 20 / 15 / 20 | 同上 |
| `phase_lr` | 0.03 / 0.025 / 0.02 / 0.015 | 同上 |
| `phase_rms_cap` | 0.25 / 0.20 / 0.15 / 0.12 | 同上 |
| `window_step` | 4.0 / 4.0 / 4.0 / 2.0 | 同上 |
| 曝光阶梯 | 最多 12 档，每档 0.6 s settle | `capture.py`、`light_guard.py` |
| 拟合默认迭代 | 100，patience 8，min_delta 1e-4 | `fit.py` |
| npz 压缩写入 | 1155 ms / 次，间隔约 5.1 s | `validate.py::_CaptureWriter` 注释 |
| 写入积压上限 | 3 | `validate.py::_MAX_PENDING` |
| GPU 单步 | 7.4–53.0 ms | `results.json` |
| 端到端墙钟（参考） | 301 s（=300.96 s，落盘 `journal.json` 核算） | `data/debug/slm_transfer/20261117_202916/journal.json` |

## 8. 局限

- 本报告为代码与落盘数据的静态分析，未在设备上验证任何加速点。
- 上述 #1、#2、#5、#8 的收益均为未量化的预期，须按 T1–T5 复核后才可写入结论。
- ab_session 与 `STAGE_RECIPES` 的块数差异未解决（见 §2 注）。
