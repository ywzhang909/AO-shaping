# PINN 相位到实机采集的样板链路报告（2026年12月20日）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/pinn_onsite_adapter_20261220.py`](../../../scripts/slm/pinn_onsite_adapter_20261220.py)
> **复现命令**: `.venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py generate && .venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py check && .venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py evaluate`
> **数据/关联脚本**: [`tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py`](../../../tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py)
> **运行环境**: 纯离线；未获取设备锁、未打开SLM/CCD/激光，未新增或改写冻结标定
> **说明**: 阶段2离线准备：上游DT与星形相位经zoom到240×240、to_panel、gray993编码成灰度盘，解码往返误差0.00316373与0.00316361rad，低于单灰度量化步长0.00632665rad。六盘计划排除已缺失的cross_net/star_net，device_release=false，采集默认DRY_RUN。12月14日30帧黄金样本三指标逐位复算与analysis_v4.json一致，强制比对PASS；DT字母不映射到冻结cross槽位，上游目标掩膜与六步光路探针盘仍待冻结/恢复。
<!-- provenance:end -->

## 摘要

本报告记录阶段 2 的离线准备：把上游 PINN 的相位盘编码成 12月14日冻结链路可直接显示的灰度盘，并把相位生成、盘校验、设备采集门禁与冻结三指标复算串成一条样板脚本。全程没有申请设备锁、没有打开 SLM/CCD/激光，也没有新增或改写任何冻结标定。离线结果有三项：两盘上游 PINN 相位经灰度编码后的解码往返误差分别为 0.00316373rad 和 0.00316361rad，低于单灰度量化步长 0.00632665rad；预注册六盘计划只引用存在且 SHA 匹配的盘，排除了已经缺失的两盘；对 12月14日黄金样本复算的三指标与 `analysis_v4.json` 逐位一致，强制比对 PASS。上游 DT 字母按预注册保持为独立目标，不映射到冻结十字槽位。上游 DT 与星形的 600px 映射掩膜尚未冻结，六步光路探测探针盘也尚未恢复，因此采集阶段当前只能给出只读门禁状态，不能执行。

## 1. 目标与边界

本次只完成离线可验证的部分，不宣告四方法设备对照完成，也不改写 12月14日的冻结判据。

- 上游基线：`data/debug/pinn_upstream_repro_20261216/` 下两盘相位与权重 SHA 锁定，上游固定提交的 DT 字母与星形远场复现已在前序工作中完成，本次不重复训练。
- 冻结链路：12月14日 `machine_capture_v4.py` 的六盘对照流程与 `legacy._freeze_denominators` / `legacy._group_metrics` 的三指标口径，作为唯一采集与评估实现。
- 目标映射：按四目标预注册，DT 字母、上游星形、主仓库十字、主仓库星形是四个独立目标；`dt_pinn` 保持自身目标，不进冻结十字槽位。
- 设备边界：未加 `--device-release --confirm RUN` 时采集阶段只做只读检查，不获取设备锁、不打开 SDK。

## 2. 四阶段实现

| 阶段 | 入口 | 离线/设备 | 输出 |
|---|---|---|---|
| 生成 | `generate` | 离线 | 240×240 控制网格、1200×1920 弧度盘、993 灰度盘、manifest、六盘计划 |
| 校验 | `check` | 离线 | 六盘 shape/dtype/SHA 与灰度解码往返结果 |
| 采集 | `capture` | 默认只读 | 设备锁状态、命令构造、阻断项；不带三重确认不执行 |
| 评估 | `evaluate` | 离线 | 未扣减三指标复算与黄金样本逐位比对 |

编码链路为上游 `phi`（1000×1000）经三阶最近边界缩放至 240×240 控制网格，再按 12月14日 `to_panel` 平铺到 1200×1920 面板，最后用 `gray993` 环绕编码成 uint16 灰度盘。解码按灰度乘 2π/993 还原弧度并回采控制网格；由于面板只有 1200 行，240 个控制行中只有前 150 行在盘上，比对也只覆盖这 150 行，与生成阶段一致。

## 3. 生成与校验结果

两盘上游输入的 SHA256 与锁定值一致：`dt_pretrained.npz` 为 `fabb5fbd…ea3f9e`，`star_pretrained.npz` 为 `6887b542…c73bc0f`；权重 SHA256 与前序复现记录一致。生成盘记录如下。

| 目标 | 文件 | SHA256 | shape | dtype |
|---|---|---|---|---|
| DT | `grid_240.npy` | `b4451cc4…` | 240×240 | float64 |
| DT | `phase_rad.npy` | `a51802a6…` | 1200×1920 | float64 |
| DT | `gray993.npy` | `bab91365…` | 1200×1920 | uint16 |
| 星形 | `grid_240.npy` | `90647f93…` | 240×240 | float64 |
| 星形 | `phase_rad.npy` | `9ad15d2c…` | 1200×1920 | float64 |
| 星形 | `gray993.npy` | `e52a3ea7…` | 1200×1920 | uint16 |

灰度解码往返最大环绕误差：DT 为 0.0031637288531563rad，星形为 0.0031636119361415638rad，均低于单灰度量化步长 2π/993≈0.00632665rad。校验结果是六盘全部 PASS。

六盘计划：`dt_pinn`、`star_pinn` 为新生成盘，`cross_transfer`、`star_transfer`、`cross_net_tto`、`star_net_tto` 为在盘冻结盘；`cross_net` 与 `star_net` 灰盘已缺失，明确排除。计划沿用 12月14日几何：CCD 形状 1944×2592，目标中心 `(1654.8,1107.1)`，边长 600px，候选曝光 `[1.1,1.2,1.3,1.4]`，平场曝光 0.022ms。计划状态为 `PRE_REGISTRATION_DRAFT`，`device_release=false`。

## 4. 黄金样本复算

对 12月14日 `formal_capture` 的 30 帧成形帧按冻结口径复算，与 `analysis_v4.json` 的三组中位数逐位一致，强制比对 PASS。

| 方法 | EE_ROI | 核心 CV | 目标 Pearson |
|---|---:|---:|---:|
| `net` | 0.0004229559427392991 | 0.14548403410260807 | 0.3677339847421419 |
| `net_tto` | 0.0005149822532969605 | 0.1447574001263332 | 0.5348011301996818 |
| `transfer` | 7.403081403334484e-05 | 0.0027682014609600714 | -0.03838197238200545 |

帧 SHA 校验 30 帧全部通过，坏帧 0。冻结分母、联合胜出判定与 `analysis_v4.json` 完全一致。这是评估链可复用的证据，不是新的整形结论；12月14日 `DESIGN_GATE_FAILED_V4` 不变。

## 5. 采集门禁现状

只读检查给出 `DRY_RUN`，当前阻断项有两类：六步光路探测探针盘（`probe_plate/gray993.npy`、`probe_plate/model_phase.npy`）在盘缺失，须先行恢复；即使加 `--execute`，也必须同时给出 `--device-release` 与 `--confirm RUN`，否则保持 `BLOCKED`。设备锁为只读查询，未获取。

## 6. 验证与回归

新增 4 个定向测试覆盖缩放形状与有限性、灰度编码解码往返、假上游输入下的生成校验与采集只读门禁、黄金样本逐位复算。连同阶段 1 的 6 个回归测试，合计 10 个测试全部通过（22.26s）。测试不依赖设备与 GPU。Windows 环境下用 `.venv\Scripts\python.exe` 运行，以规避系统 Python 的 numpy 损坏。

## 7. 未决事项与下一步

- 冻结上游 DT 与星形的 600px 映射掩膜并登记 SHA256；在此之前不生成对应的评估目标对象。
- 恢复六步光路探测探针盘，否则采集阶段无法进入可执行状态。
- 设备放行后，先完成一次小规模采集，用同一评估链复算三指标，再判断是否需要继续优化 PINN。
- 任何扣减口径只作诊断，不改写冻结判定；不引用缺失的 `cross_net` / `star_net` 灰盘，不把 blaze 当基线。
