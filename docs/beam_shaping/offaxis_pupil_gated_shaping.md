---
类型: 技术规范
领域: beam_shaping
状态: 现行
适用范围: Santec SLM-200 #1（1920×1200，1064 nm，2π 灰度 993）+ Daheng MER2-507-23GM NIR（2592×1944，12 bit），2f 傅里叶光路，离轴 +1 级载波硬件 ROI 的动态闭环整形
最后验证日期: 2026-12-24
验证依据: report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md；report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md；report/shape_trials/offaxis_principle_size_20261224/README.md
替代文档: 无（作为动态整形主路线取代轴上全幅闭环；轴上路线与历史冻结判据均不失效）
---

# 离轴光瞳门控动态闭环整形（WS-OPMPC）现行规范

> **状态**：现行（工程参考基线）。光瞳几何冻结门禁 C5b 于 2026-12-23 复测**未通过**，几何量仅作工程参考，不构成"几何标定已通过"的结论。
> **领域**：`beam_shaping`（动态整形主路线）
> **最后验证日期**：2026-12-24（离线尺寸扫档与实测帧只读回放）；真机数据 2026-12-23
> **适用范围**：Santec SLM-200 #1（1920×1200，1064 nm，2π 灰度 993）+ Daheng MER2-507-23GM NIR（2592×1944，12 bit，满量程 4095），2f 傅里叶光路，离轴 +1 级载波
> **验证依据**：[Stage 1 光瞳与载波标定](../../report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md)、[WS-OPMPC 真机 Stage 0–4](../../report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md)、[离轴有效性原因与尺寸限制](../../report/shape_trials/offaxis_principle_size_20261224/README.md)
> **替代关系**：本文取代"轴上全幅闭环"作为动态整形主路线的地位；轴上路线与历史报告、冻结判据均不失效。评价量口径见[整形测量与验收统一口径](unified_measurement_standard.md)，帧稳定性见[帧稳定性与效应判据](frame_stability_criterion.md)。

## 1. 问题与边界

轴上闭环在高功率 1064 nm 台架上有两个结构性缺陷：零级未调制光与目标窗重叠、光瞳门控半径偏小导致大量入射能量被挡在口径外。离轴路线把整形结果搬到 +1 级载波的硬件 ROI 上，用光瞳硬门控只保留瞳内光，再用相机在环（CITL）补偿模型与光路残差。

- **能回答**：任意目标在 ROI 内的形状一致性（Pearson）、核心区均匀性（CV）、窗口能量占比（EE）、核心信噪比与动态切换是否过门。
- **不能回答**：ROI 外、零级、负一级与高级次的能量去向；总光功率守恒；光束绝对效率。这些需要全幅/多级次同步采集，现有评分不计量。

## 2. 入口与分层

| 层 | 落点 | 说明 |
|---|---|---|
| GUI | `python -m ao_shaping.gui.ccd.beam_quality`，导航「闭环整形」（`_NAV_ITEMS` 索引 2）下的「离轴闭环」子标签（`_CLOSED_LOOP_TABS` 索引 2；2026-12-29 `acd11283` 收拢导航前为独立导航项） | `gui/slm/ws_opmpc_page.py` 只做 PySide6 交互，不 import torch、不开线程、不碰设备 |
| 命令行 | `python -m ao_shaping.tools.slm.ws_opmpc` | 默认走离线仿真台架（不传 `--execute`）；只有显式 `--execute` 且提供 Stage 1 `record.json`（或可自动定位）才触硬件 |
| 会话与台架 | `tools/slm/ws_opmpc/{session,session_state,bench}.py` | 闭环状态机、Hold 监测、锁与释放由 `RealWSOPMPCBench` 统一执行；事件与形状缓存类型自 2026-12-28 `598b12c1` 起拆到 `session_state.py`（`session.py` 仍 re-export `DynamicShapingEvent`，导入面不变） |
| 记录落盘 | `tools/slm/ws_opmpc/recording.py` → `utils/io/replay_archive.py` | 自 2026-12-29 `acd11283` 起改用 `replay_v1` 统一归档（`session.json` + `records.jsonl` + `frames/` + `phases/`，资源路径相对会话目录），与持续整形共用同一落盘层 |
| 物理与算子 | `algorithm/signal_processing/offaxis_physical_shaper.py`、`offaxis_cuda_solver.py` | 可微前向、全 GPU 求解（解析 Wirtinger + 零分配 CUDA Graph）、CITL 预补偿；全程 `@torch.no_grad()`，无 autograd。架构与数据流见 §8 |
| 评价算子（叶子） | `utils/image/offaxis_roi.py` | 边框台基、7 形状掩膜、`evaluate_roi_metrics`、几何上限校验；零 torch、零驱动 |
| 标定契约 | `utils/slm/offaxis_calibration.py` | `Stage1Calibration` 解析与 `find_latest_stage1_record` |

模块级登记见 [`dev/module_inventory.md`](../dev/module_inventory.md) §2026-12-23。

## 3. 参数契约

| 参数 | 默认/实测值 | 说明 |
|---|---|---|
| 光瞳工作门控 | 中心 `(868.0, 597.6)` 面板 px、`R_p = 420 px` | 2026-12-23 批实际使用值；旧先验 `r ≈ 230 px` 实测仅截获约 50% 入射能量（r50 = 234.0、r80 = 415.4、r90 = 468.3 px） |
| 载波雅可比 `J` | `[[7596.9, -267.6], [279.7, 7546.3]]` CCD px/(周期/面板 px)，`RMS = 1.62 px` | 由四向三周期闪耀光栅实测拟合；不得用理论焦距/像元换算替代 |
| 硬件 ROI | 512×512，中心 `(1356, 1402)` | 2026-12-23 采集用值；`--roi-size` 可改，省略时沿用 Stage 1 record |
| 控制网格 / FFT | 256 / 512 | 控制网格 256 覆盖 992 面板像素补丁，步长 3.875 面板 px/控制 px |
| SLM 补丁 / 评估网格 | 992 px / 128 | 评估网格与 ROI 边长比约 1/4；降到 96 会显著损失核心信噪比 |
| PSF 标准差 | 1.5 px（仿真/求解内） | 离线扫档固定值 |
| 编码 | 面板 10-bit 满量程 1023；本机物理 2π = 993 | 二者不可互换，见[统一口径](unified_measurement_standard.md) §2 |
| 台基 | ROI 四边 32 px 中位数 | 扣台基后再算 CV、SNR、超额能量 |
| 饱和判定 | 单帧峰值 ≥ 0.95 × 4095 | 任一帧饱和即整批不可判定 |
| 求解器 | 固定步数 CUDA Graph（零分配重放），余弦退火 lr，CITL 增益 0.58 | `wirtinger_adam_step_inplace` 与 `citl_precompensate_torch`，全程 `@torch.no_grad()`，架构见 §8 |
| 轮数上限与达标暂停 | 会话默认 `max_rounds_per_target=0`（不设上限）、`pause_on_gate=False`；桌面「离轴闭环」子标签页固定下发 `max_rounds_per_target=0` + `pause_on_gate=True` | 2026-12-28 `598b12c1` 取消原默认 8 轮上限，改为按 `target_pearson_gate` / `target_cv_gate` 双门达标即暂停，暂停后可改门限再 `resume(pearson_gate=, cv_gate=)` 续跑；无界面 CLI 的 `--max-rounds` 仍是显式上限（默认 6），不改本文任何门限值 |
| 趋势图曲线 | Pearson / Core CV / PIB 三曲线 | 2026-12-28 `e221fbcd` 由双曲线改三曲线，PIB 口径即 `EE_window`（target 框内扣背景能量占整窗扣背景能量比），不是 §4 之外的新指标 |

## 4. 评价量与门禁

| 量 | 定义 | 门限 |
|---|---|---|
| `target_pearson_roi` | ROI 内实测与目标的 Pearson 相关 | ≥ 0.75 |
| `core_cv_bgsub` | 核心区（目标内缩 15%）扣台基后的变异系数 | ≤ 0.35 |
| 核心信噪比 | 核心区平均强度 / 核心区噪声 | ≥ 10 |
| `EE_window` | 目标支撑区超额能量 / ROI 全部超额能量 | ≥ 0.35 |
| 均匀度门 | 闭环 CV 相对同批开环 CV 的降幅 | ≥ 15% |
| 成形门 + 均匀度门 | 两门须同时通过 | — |

- 全部门限继承[分阶段预注册计划](../../report/beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)，本文不新增、不放宽任何阈值。
- 两套统计口径不可混用：原始帧回放每块取首帧；`record.json` 对全部重复帧取中位数。两者数值略有差异（例如方形闭环 CV 0.3004 与 0.3329），方向一致但不能互相替代或拼接。
- 窗口内超额能量下降只说明热点被压平，不等于总能量守恒或转移到了某级次。

## 5. 尺寸约束

### 5.1 三类约束

1. **几何硬上限**：目标半宽 ≤ ROI 半边长 − 32 px 边框台基 − 10 px 模糊余量，有偏移时再减偏移绝对值。512/640/768/384 ROI 分别对应 214/278/342/150 px。
2. **带宽**：控制网格 256 覆盖 992 面板像素时，相位斜率奈奎斯特极限对应约 0.129 周期/面板 px；按实测 `J` 折算单边可合成位移约 980 相机 px，当前尺寸范围内不是瓶颈。
3. **能量与信噪比**：目标面积随半宽平方增长、核心平均强度近似按平方反比下降，核心信噪比成为**实际约束**。

### 5.2 离线扫档结论（2026-12-24，21 档，CUDA 11.112 s）

| 档位（ROI/评估/补丁） | 通过半宽 | 失败点 |
|---|---|---|
| 默认 512/128/992 | 45、75、100、120 px | 160 px（SNR 7.176，几何余量仍有 54 px） |
| 640/160/992 | 75、120 px | 160、220 px（SNR 9.072 / 9.163） |
| 768/192/992 | 75、160 px | 240、320 px（SNR 9.234 / 8.803） |
| 384/96/992 | 45、75 px | 120 px（SNR 9.895） |
| 512/96/992 | 75 px | 120 px（SNR 7.565） |
| 512/128/768 与 512/128/1216 | 75 px（SNR 10.354 / 11.013） | — |

7 个失败行全部因核心信噪比低于 10，几何余量最小仍有 22 px。**结论：默认配置在目标半宽 ≤ 120 px 时全部过门，更大目标先解决曝光/信噪比，不是几何或带宽。**

### 5.3 扩展候选档（待真机验证，不是已通过结论）

- **档 A**：ROI 640×640、评估 160×160，目标半宽 150–190 px（几何余量 88–128 px，相位斜率需求约 0.48–0.61 rad/控制 px）。
- **档 B**：ROI 768×768、评估 192×192，目标半宽 200–280 px（几何余量 62–142 px，相位斜率需求约 0.64–0.90 rad/控制 px）。

上机前必须用提高曝光或延长稳定时间把核心信噪比抬到 10 以上，并重标台基与曝光工作点；冻结判据不因换档降低。

## 6. CITL 机理与证据边界

- **机理**：开环物理初值依赖标定 `J`、光瞳门控与理想前向模型，未覆盖的残余像差、面板响应非均匀与对准误差会在实测量中形成固定热点。CITL 每轮按 `√T*/√Ĩ` 对有效目标做乘性预补偿（增益 0.58，比值裁剪 0.55–1.80，支撑区外衰减 0.75），把光路残差吸收到下一轮求解目标里。
- **实测（2026-12-23 成功批，四形状，record.json 中位数口径）**：开环核心 CV 0.5855–0.6582 → 闭环 0.2590–0.3329；Pearson 0.8035–0.8380 → 0.9189–0.9535；闭环 EE_window 0.8417–0.9069。同批 OP 报告口径下，窗口内超额能量降至开环的 0.451–0.583 倍，峰值降至 0.325–0.513 倍；两口径方向一致，不可互相替代或拼接。
- **不得写成结论的三件事**：① 没有 CITL 就一定保持热点（本批开环是物理初值求解结果，不是零相位平场，也不是单变量因果实验）；② 窗口内减少的能量转移到了某个具体级次；③ 扩大目标后仍保持同等 CV 与 Pearson（只有仿真趋势）。

## 7. 设备纪律与运行时序

- 任何开设备的运行必须持有 `DeviceLock.default("bench")`，背对背开关间隔 > 200 s（实测按 210 s 冷却执行），结束按「SLM 归零 → 关 SLM → 关相机 → 释放锁」收尾。纪律见 [`dev/hardware_discipline.md`](../dev/hardware_discipline.md)。
- 采集期逐帧校验曝光、峰值 < 4095 与设备身份；`-10002` 不重试；身份不符即停机，保留原帧。
- 真机扩展验证按三步逐级放行：阶段 0 只做新 ROI 与曝光标定（不做闭环）、阶段 1 只做方形单形状逐档（75→100→125→150 px）、阶段 2 才做四形状套件与 300 s 保持段。任一档失败即停并保留失败记录。

## 8. GPU 求解架构与数据流

离轴闭环求解在 GPU 上完成全链路：从控制网格相位到 ROI 强度的前向，到 Wirtinger 一阶步进，再到 CITL 预补偿与面板灰度合成，均在张量层面直接进行，不搬移到 CPU，也不构建 autograd 图。算子层位于 `algorithm/signal_processing/offaxis_cuda_solver.py`；物理求解器与闭环状态机位于 `offaxis_physical_shaper.py`。

### 8.1 前向：未搬移双线性 FFT 索引

`BilinearFFTIndex` 将 CCD ROI 像素经实测 2×2 载波雅可比直接映射到未搬移 FFT 频谱面，把 `fftshift`/`ifftshift`/`F.pad` 的几何等价性全部折入预计算的双线性采样表。前向只需一次 `fft2(..., s=(N,N))` 加 4 路索引加权即得到 ROI 强度；反向只需 4 路 `index_add_` 加 `ifft2` 得到相位梯度，避免在 GPU 与 CPU 间搬移像素索引。

### 8.2 目标上下文与评价

`TargetContext` 为每个目标规格预计算一次掩膜、支撑区、中心化目标与各范数，供全批次复用，避免每轮重复计算。`evaluate_roi_torch` 单次 H2D 传输即完成台基（边框中位数）、全部主判据（Pearson、CV、EE_window、SNR、超额能量、饱和像素）与 128×128 预览下采样，全部在张量层面完成。

### 8.3 求解器：解析 Wirtinger + 零分配 CUDA Graph

`wirtinger_adam_step_inplace` 对复相位做解析 Wirtinger 一阶步进：以目标与实测在 ROI 内的复残差构造梯度，直接更新网格相位，不调用 `autograd`、`backward` 或 `requires_grad`，全程 `@torch.no_grad()`。`CUDAGraphPlan` 针对固定迭代步数捕获一次 CUDA Graph，后续每轮只重放固定状态（`p`、`m`、`v`、`amp_t` 等）与学习率表，实现零分配重放，学习率按余弦退火表 `cosine_lr_schedule` 衰减。

### 8.4 CITL 预补偿

`citl_precompensate_torch` 在 GPU 端做可分离 1D 高斯平滑与实测 CCD 乘性负反馈目标预补偿（CITL-IFTA）：用实测超额能量与目标幅度之比，在支撑区上按增益缩放目标幅度，非支撑区衰减，补偿模型与光路残差。输出直接用作下一轮求解的目标。

### 8.5 面板灰度合成

`compose_panel_gray` 将优化后的控制网格相位（含解析倾斜/离焦初相与 Zernike 像差修正）映射到面板灰度（本机物理 2π = 993，10-bit 满量程 1023，二者不可互换），供 SLM 加载。模块共 9 处 `@torch.no_grad()`，代码中不出现 `autograd`、`backward`、`requires_grad`。

### 8.6 数据流汇总

```
CCD 帧 → evaluate_roi_torch（单次 H2D，全 GPU 指标） → wirtinger_adam_step_inplace（零分配 CUDA Graph 重放） → compose_panel_gray → SLM 灰度
              ↑                                                    ↓
        CITL 预补偿（citl_precompensate_torch） ←────────────── 目标上下文（TargetContext 复用）
```

以上 GPU 链路与 §6 的 CITL 证据边界互补：§6 说明 CITL 可补偿的模型/光路残差范围与不可补偿的边界，本节说明其在 GPU 上的实现方式。

## 9. 已验证程度（截至 2026-12-24）

| 项 | 状态 | 依据 |
|---|---|---|
| 静态四形状 A-B-B-A | 通过（4/4，Pearson 0.9189–0.9535，CV 0.2590–0.3329） | [WS-OPMPC 报告](../../report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md) |
| 单轮硬件周期 | 523.6 ms 中位（1.90 Hz），100 轮压测零异常 | 同上 |
| 动态切换质量门 | 5/6（83.3%）达标，双斑因 CV 高 0.02 未过；单帧串扰未过 0.05 严苛门 | 同上 |
| 保持段 CV ≤ 0.35 占比 | 27.0%（77/285 帧），未达 90% 要求 | 同上 |
| 切换耗时 | 10.7–15.9 s（CPU 原型），未达 3 s 目标 | 同上 |
| 光瞳几何冻结门禁 C5b | **未通过**（x 轴 pass2 Rrel 0.3846、cxdiff 57.7 px；y 轴 pass1 拟合不收敛） | [Stage 1 报告](../../report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md) |
| 离轴载波标定 | 12 组相对偏差 1.07%–3.20%，帧间重复 ≤ 0.41 px（工程判读容差内） | 同上 |
| CITL 有效性与尺寸限制 | 实测回放 + 离线扫档已验证；大目标真机档未验证 | [离轴原因与尺寸报告](../../report/shape_trials/offaxis_principle_size_20261224/README.md) |
| 台架准入（截至 2026-12-25） | **阻塞，不可准入**（见 §11） | [结题综合报告](../../report/shape_trials/shaping_conclusion_20261225/README.md) |

按"全部严苛门"口径，动态阶段整体记为**未达标**；引用时必须带上门类与统计口径，不得只写"已达标"。

## 10. 复现

```powershell
# 1) 离线仿真基准（不开设备）
$env:PYTHONPATH='src;libs;.'
.venv\Scripts\python.exe -X utf8 -m ao_shaping.tools.slm.ws_opmpc --shapes square,circle,cross,star

# 2) 实机（须先获授权与设备锁，Stage 1 record 可显式指定或自动定位最新）
.venv\Scripts\python.exe -X utf8 -m ao_shaping.tools.slm.ws_opmpc --execute `
  --stage1-record data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json `
  --shapes square --half-size 75 --max-rounds 6

# 3) 实测帧只读回放（不触设备）
.venv\Scripts\python.exe -X utf8 scripts/slm/offaxis_principle_replay_20261224.py --json

# 4) 离线尺寸扫档（纯仿真，CUDA；重跑会覆盖既有 JSON）
.venv\Scripts\python.exe -X utf8 scripts/slm/offaxis_size_sweep_20261224.py --device cuda `
  --out data/debug/offaxis_size_20261224/offaxis_size_sweep_20261224.json
```

## 11. 当前台架准入状态（截至 2026-12-25 未解除）

本规范的所有实测数值只在"已测光路 + 已放行批次"内成立。2026-12-23 后续复测后，台架处于阻塞状态，不得据本文数值宣称台架常态可用；离线回放与仿真不受此限：

- **曝光越界**：光瞳锚点复测中曝光搜索 0.020 ms 峰值 769 与 915、0.061 ms 峰值 2050 与 1975；逐帧复核 1975 counts 低于 2000–3600 窗口下界，触发停止，线性区未确认。
- **光瞳几何**：刀口拟合稳定度硬失败（见 §9 C5b）；14:51 光路变更使旧光瞳先验 (1320.0, 824.5) 作废。
- **未评估项**：五项光瞳物理修正门未评估；设备与锁已释放（退出码 2）。
- **2026-12-25 11:52 阶段 0 采集**：SLM #1 已成功打开并通过身份核对（Stage 1 record 基线），完成 zero_phase 与 11 步曝光阶梯采集；脚本在报告序列化阶段因 `KeyError: 'zero_saturation'` 崩溃，未产出阶段 0 报告物件，门禁未评估通过；`bench.lock` 已干净释放（`lock_free_after=true`）。此次运行不构成设备准入恢复。

因此：**恢复真机前必须重跑阶段 0–1 并重新通过准入门**。

## 12. 已知限制与未决

1. 光瞳几何门禁未过，几何量（中心、半径）随光路变动，复用前必须重测；旧先验一律作废。
2. 评分只覆盖 ROI 内扣台基后的超额能量，能量去向未计量。
3. 离线扫档只覆盖方形、固定随机种子、固定 PSF σ=1.5，不含真实污点、像差漂移与自动曝光；不替代真机标定。
4. 动态切换耗时（10.7–15.9 s）是 CPU 原型值，集成版已迁 GPU，未重测上报。
5. 单帧激光散斑底约 11%，严苛 `rel_l2 ≤ 0.05` 串扰门在现有信噪比下过不了；改善需从曝光与平均而非放宽门限入手。

## 13. 相关文档与计划

- 综合裁定：[2026-12-25 结题报告](../../report/shape_trials/shaping_conclusion_20261225/README.md)（含离线路线对照与台架阻塞结论）

- 评价口径：[整形测量与验收统一口径](unified_measurement_standard.md)、[帧稳定性与效应判据](frame_stability_criterion.md)
- 代码登记：[`dev/module_inventory.md`](../dev/module_inventory.md)、[`continuous_shaping_contract_20261128.md`](../../report/beam-shaping/logs/archive/continuous_shaping_contract_20261128.md)（已归档过程记录）
- 界面登记：[`gui.md`](../gui.md)
- 放行条件：[`dev/plans/ROADMAP.md`](../dev/plans/ROADMAP.md)、[分阶段预注册计划](../../report/beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)
- 设备纪律：[`dev/hardware_discipline.md`](../dev/hardware_discipline.md)；离线回放门禁：[`../../libs/skills/ao-offline-replay-gates/SKILL.md`](../../libs/skills/ao-offline-replay-gates/SKILL.md)
