# 闭环整形流程与速度分析（2026-11-25）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **数据/关联脚本**: [`scripts/slm/visualize_closed_loop_tsne_20261125.py`](../../../scripts/slm/visualize_closed_loop_tsne_20261125.py)
> **运行环境**: 硬件采集 + 离线判读；报告阶段不占设备
> **说明**: 闭环整形流程拆解与逐阶段耗时分析（含 t-SNE 权重可视化）。正文人工撰写；配图由 scripts/slm/visualize_closed_loop_tsne_20261125.py 生成，耗时取自 data/debug/slm_transfer/20261124_200949 的会话记录。
<!-- provenance:end -->

**数据**：`data/debug/slm_transfer/20261124_200949/`（2026-11-24 实测会话，star，SLM#1 + Daheng，曝光 0.229 ms，capture_grid 384，CUDA）。纯离线分析，未触碰设备。

## 摘要

- 最新一次完整实测会话总耗时 **≈209 s**，其中**采集占 84.3 s（40%）**，是最大的速度改进对象。
- GUI 实测闭环（`ClosedLoopShapingPage`，target-lock 管线）2026-11-23 两次运行均**第 0 轮即 fault**（一次低信号、一次起点饱和 44 px），归档里**没有多轮闭环耗时数据**；闭环逐轮耗时只能由代码常量与本次会话的同类硬件事务推算。
- 两张 t-SNE 轨迹图：物理预测模型拟合 Zernike 系数轨迹、anchored 反馈优化 SLM 相位轨迹（见文末）。

## 1. 分阶段耗时（journal.json，host 调用口径）

| 阶段 | 耗时 (s) | 占比 | 说明 |
|---|---|---|---|
| capture（24 probe + 10 标定记录） | 84.33 | 40.3% | 写相位 + 稳定 + 3 帧；按 24 probe 摊为 ≈3.5 s/probe |
| nominal_initialization | 0.004 | ~0% | |
| fit（物理预测模型拟合） | 34.77 | 16.6% | 500 上限迭代，patience=3 早停，7 次快照 |
| CCD_model_blocks | 38.04 | 18.2% | 模型空间优化块 |
| CCD_anchored_blocks | 48.29 | 23.1% | 4 块 × 5 内迭代 = 20 步反馈优化 |
| raw_data_audit + summary | 3.77 | 1.8% | |
| **合计** | **≈209.2** | 100% | |

### 1.1 journal 阶段起止时刻与间隙（UTC，2026-11-24）

| 阶段 | 起 (UTC) | 止 (UTC) | 耗时 (s) | 到下阶段间隙 (s) |
|---|---|---|---|---|
| capture | 12:09:53.054 | 12:11:17.385 | 84.330 | 0.146 |
| nominal_initialization | 12:11:17.530 | 12:11:17.534 | 0.004 | 0.012 |
| fit | 12:11:17.546 | 12:11:52.320 | 34.774 | 0.230 |
| CCD_model_blocks | 12:11:52.550 | 12:12:30.586 | 38.036 | 0.000 |
| CCD_anchored_blocks | 12:12:30.587 | 12:13:18.873 | 48.286 | 0.000 |
| raw_data_audit | 12:13:18.873 | 12:13:20.645 | 1.772 | 0.001 |
| summary | 12:13:20.646 | 12:13:22.650 | 2.004 | — |

阶段耗时之和 **209.205 s** + 阶段间隙之和 **0.390 s** = 首尾墙钟 **209.595 s**；间隙主要落在 capture→nominal（0.146 s）与 fit→CCD_model（0.230 s），均为阶段交接开销，非硬件等待。

anchored 阶段内部节奏（iteration 时间戳）：块内 5 个 Adam 步各 **25–40 ms**（纯 GPU 优化，4 块合计 ≈0.58 s），块间间隔 **≈6.0 s**（写相位 + 稳定 + 取 3 帧 + 评估）。按时间戳，48.29 s 中 Adam 计算仅 ≈1.2%，其余几乎全部是硬件与事务开销（原表述"约一半"偏低）。

## 2. 与 GUI 闭环（ClosedLoopRunner）代码口径对照

`ClosedLoopRunner` 每轮成本（代码常量，`closed_loop_shaping.py` / `closed_loop_bench.py`）：

| 环节 | 估算 | 出处 |
|---|---|---|
| 相位下发 + 稳定 | 0.15–0.35 s | `max(settle_s=0.15, pixel_flip_wait_s(...))`（`closed_loop_bench.py:156`，非叠加） |
| 丢帧 + 取帧 | 3+ 帧 × 帧周期 | `discard_frames=3` |
| 候选生成 `refine_phase` | 60 步 Adam | `step_iterations=60, lr=0.02` |
| 在线适配 `refit` | 40 步（仅样本达标且被接受轮） | `AdaptationPolicy.iterations=40`，`validation_every=3` |

按本次会话同硬件事务节奏（块间 ≈6 s）推算，闭环每轮 **≈6–10 s**，8 轮默认配置 **≈1–1.5 分钟**——量级与报告 `report/shape_trials/gui_closed_loop_shaping/gui_closed_loop_shaping_20261014.md` 的流水线口径一致（该报告用 GS 12 轮 + SPGD 12 轮，不同配方，不直接可比）。

## 3. 速度改进建议（按收益排序）

1. **采集是最大头（40%）**：
   - `discard_frames` 3→2（需先验证过渡帧确实只需丢 2 帧，可用现有 capture npz 逐帧对比验证）；
   - 每样本 3 帧（`frames=3`）在低噪声曝光下可减到 2 帧；
   - 24 个采集样本（`count=24`）是 fit 数据量的直接驱动，可与 `min_train_rows` 联动下调。
2. **稳定等待**：`closed_loop_bench.py:156` 已用 `max(pixel_flip_wait_s(...), settle_s=0.15)`，不存在叠加，故"改取 max"不可行；`pixel_flip_wait_s` 已按灰度 ptp 缩放。可动的只有下调 `settle_s` 本身，或对小幅相位步改为更信任 ptp 翻转等待——两者都必须先实测确认 settle 判据不提前通过（2026-10-14 报告已记录过 settle 提前通过导致的重放偏差）。
3. **refit 触发频率**：`validation_every=3` 且仅在样本达标+验证更优时替换，已是节流；进一步可按"自上次提升轮数"推迟 refit。
4. **refine_phase 迭代数**：60 步 Adam 可配 early-stop（本次 anchored 块内每步仅 ~30 ms，单轮成本不高，优先级低）。
5. **闭环验收口径不变**：任何对外"形状变好"的结论仍须交错重放（flat/候选/flat）支撑，闭环内最好值不可直接引用。

### 3.1 可并行性分析（基于代码证据）

**不可并行——共享设备与串行依赖为主因。** 本会话只有一套 SLM+CCD 光路，采集、闭环、anchored 三条管线都在其上严格串行：

- **采集**：`capture.py:635` 逐标签循环 34 条，每 probe 为「写相位 → 固定 `time.sleep(0.6)` → 曝光阶梯 + 读帧 → 光斑定位 / manifest 重写」；Daheng `get_numpy_image` 本身是同步 shot 循环（`drivers/ccd/daheng/driver.py:731-745`），无批量异步 API，SLM 写与 CCD 读无法重叠。
- **闭环轮**：写 → 稳定 → 取新帧 → 门 → 测分 → 可选 refit → 候选的次序由契约固定（`closed_loop_shaping.py:7-10`），设备句柄非重入（`closed_loop_bench.py:7-11`），只能在单 worker 线程串行执行。
- **anchored 块**：下一块读取上一块的 `best` 作为锚定初值（`validate.py:1386`，守卫见 `:1379-1380`），块间依赖不可流水线化。

**可落地的软件级重叠（已实现但未接通）：**

1. **异步 npz 写入（最清晰、可量化）**：`validate.py:82-113` 的 `_CaptureWriter` 在 3 帧读取后把 `np.savez_compressed` 放到后台线程（模块自述实测 **1155 ms/写**，`:85-89`），由 `--async-capture-write` 门控，但 **`workflow.py:764-793` 未把该选项透传**。10 次 anchored 采集可省 ≈**11.5 s**，2 次 model 采集 ≈**2.3 s**，合计约 **14 s**（占 209 s 的 ≈6.6%）。接线是安全软件改动，须作为独立可比车道验证。
2. **跳过无用实时前向**：`validate.py:727-737` 每帧在 `notify_frame` 检查 observer 是否存在**之前**就 eager 计算 `forward.predict(phase)`；`on_frame=None` 时该 GPU 前向白算。按 observer 存在门控是安全改动，仅影响实时视图，未量化。
3. **几何模型构造错峰**：`capture.py:413-429` 的几何模型构造仅需 ramp 行，可在首个非 ramp probe 前的空闲间隙调度（对应 manifest 中 12:10:16→12:10:25 的 ≈9 s 间隔）；安全但须确认 live predictor 不被提前消费。

**不可用**：fit 与采集无设备工作可重叠——fit 依赖已完成的采集，而 `parallel_fit` worker（`parallel_fit.py:185-199`）需要 `save_dataset=true` 落盘样本才能提前停止采集，本会话该开关为 false 且 `workflow.py` 无 parallel-fit 接线。

### 3.2 迭代次数压缩分析

- **fit 已启用早停**：`iterations=500, patience=3, min_delta=0.01`（`session.json`），provenance 记录 `early_stopped=true, stopped_iteration=6`，7 次快照 ≈5 s/次。降低 `patience` 属安全配置改动但有收敛风险；每次迭代还含 CPU 辐射度计算与 `iteration_*.npz` 落盘，跳过 per-iteration 产物写入是安全改动（未量化）。
- **anchored 的 5 步已是压缩结果**：`updates=5`（`workflow.py:1711`, `validate.py:609,1133`），代码注释（`workflow.py:34-38`, `validate.py:605-608`）说明在 `phase_lr=0.30` 下 `step_rms_cap` 2–3 次即饱和，u5 需 18 步/3 接受即可达到 u10 需 32 步的位移。5→3 是纯配置改动（安全软件），但属实验改动、须实测验证；且 ~6 s/块的耗时不在 Adam 步上，压迭代对块间硬件开销无直接帮助。
- **采集侧无迭代压缩空间**：每 probe 成本固定；早期停止采集需落盘样本支持（同上），本会话未启用。
- **闭环侧为纯配置旋钮**：`step_iterations=60`、`AdaptationPolicy.iterations=40`、`validation_every=3`（`closed_loop_shaping.py`），改动即实验改动。

**小结**：真实并行被单一 SLM/CCD 与数据依赖阻断；代码层可落地的重叠仅异步 npz 写入（约省 14 s）与跳过无用实时前向。迭代压缩在 fit（早停 6/500）与 anchored（5 而非 10）已生效，进一步削减是配置级但属实验改动。

## 4. t-SNE 轨迹图

生成脚本：`scripts/slm/visualize_closed_loop_tsne_20261125.py`（可重复运行）。

### 4.1 物理预测模型拟合：Zernike（Noll 5–11）系数轨迹

![fit zernike t-SNE](fit_zernike_tsne.png)

7 次拟合迭代、7 维系数（`fit/iterations.pkl`）。点数少（N=7），t-SNE 仅作示意，图上点间距不可当作优化步长：t-SNE 空间各步距离近似恒定（≈39–45 单位），末步还反向。"步长收缩"只在原始系数空间成立——相邻迭代 Δ 范数由 ≈0.079 逐步降到 ≈0.042，与 patience=3 早停一致。

### 4.2 反馈（anchored）优化：SLM 相位轨迹

![anchored phase t-SNE](anchored_phase_tsne.png)

4 块 × 5 步 = 20 个相位快照（384×384，池化到 48×48 后展平，`anchored/iterations.pkl`），按块着色。多数块间连接（b0→b1、b2→b3）明显大于块内 Adam 步，但 b1→b2 并不比相邻块内步大，故只宜表述为"多数块间跳变更大"；这仍支持"每块采集后优化方向被重新锚定、相位轨迹呈逐块折线"的判断，也与块间 ≈6 s 的硬件事务成本相互印证：减块数或减块间采集成本是反馈阶段提速的直接杠杆。

## 5. 数据缺口

- GUI 闭环（target-lock）最新两次运行均单轮 fault，无多轮 `rounds.jsonl`；要做闭环逐轮 capture/fit/adapt/candidate 分项耗时，需要在写入器补 per-stage 计时后再跑一轮有效运行（本次未实验）。
- `debug_weights_real_force_20261121/fit/debug_weights/weights_trajectory.npz` 含更密的权重轨迹（`--debug-weights`），本次会话 `debug_weights=false` 未产出；如需更细 Zernike 轨迹可重跑拟合时打开该开关。
- **溯源登记待补**：本报告与生成脚本尚未登记进 `scripts/_common/provenance.py::REPORTS`，`sync_report_provenance.py --check` 仍列为 UNREGISTERED；因该文件正被另一在飞车道整文件改写，为避免冲突暂缓登记，待其提交后补齐。
