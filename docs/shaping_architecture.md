---
类型: 技术参考
领域: beam-shaping
状态: 现行
适用范围: AO-Shaping桌面端、SLM整形运行器、闭环与迁移会话、离线仿真及脚本维护
最后验证日期: 2026-12-30
验证依据: 当前工作树的Python调用关系、函数语法树、Git跟踪清单、离线测试源码和报告溯源登记
替代文档: 无
---

# 光束整形架构与代码维护

整形有三类入口。桌面外壳负责装配页面，命令行运行器负责配置和启动优化，实验脚本负责复现特定输入、采集流程或分析。定位问题时先确定由哪个会话持有设备、哪个函数判定数据有效，再追踪相位如何生成和更新。

本文描述截至2026-12-30的源码结构。调用图展示主要分支，省略界面事件和部分中间函数。设备接口见[驱动架构](drivers_architecture.md)，相位、光场和坐标单位见[物理量数据模型](architecture.md)，测量定义见[统一测量标准](beam_shaping/unified_measurement_standard.md)。本文不对实机性能或实验结果作判定。

## 入口与分层

桌面入口`python -m ao_shaping.gui.ccd.beam_quality`经[包入口](../src/ao_shaping/gui/ccd/beam_quality/__init__.py)惰性调用`shell.main`。[DesktopShellApp](../src/ao_shaping/gui/ccd/beam_quality/shell.py)嵌入光束质量测量窗口`BeamQualityApp`，并按需创建其他页面。整形页面与测量窗口共享外壳，各自维护运行状态。

```mermaid
flowchart TD
    Shell[DesktopShellApp] --> Beam[BeamQualityApp 测量与导出]
    Shell --> Shape[ShapingPage]
    Shape --> Static[静态与动态页面]
    Static --> Pattern[generate_phase_radians]
    Pattern --> Helper[PatternHelper]
    Shape --> Open[OpenLoopShapingPage]
    Shell --> Transfer[TransferPage]
    Transfer --> Workflow[run_session]
    Controls[shaping_controls] --> Workflow
    Workflow --> Rounds[_run_session_rounds]
    Rounds --> Fit[拟合与轮次验收]
    Rounds --> Offline[离线相位合成]
    Workflow --> Summary[_session_write_summary]
    Shell --> Closed[ClosedLoopShapingPage]
    Shell --> Continuous[ContinuousShapingPage]
    Continuous --> Sequence[ContinuousShapingSession]
    Sequence --> Loop[ClosedLoopRunner]
    Closed --> Loop
    Loop --> Gate[check_frame 与 compare_to_target]
    Loop --> Bench[Bench 设备接口]
    Shell --> WS[WSOPMPCShapingPage]
    WS --> Session[WSOPMPCSession]
    Session --> Solver[OffAxisPhysicalShaper]
    Offline --> Model[FrozenDefocusForward]
    Simulation[generate_dataset] --> Model
```

| 场景 | 运行入口 | 职责与下游 |
|---|---|---|
| 静态、动态与开环 | [ShapingPage](../src/ao_shaping/gui/slm/dynamic_shaping_page.py) | 静态和动态页面共用[图案规格](../src/ao_shaping/gui/slm/pattern_specs.py)生成弧度相位。动态页面生成起止相位，[动态工作线程](../src/ao_shaping/gui/slm/dynamic_shaping.py)执行过渡并记录。开环页另行装配。 |
| 传统方斑优化 | [SLM命令行运行器](../src/ao_shaping/runners/slm/slm_shaping_runner.py) | `square`路径调用[optimize_slm_square](../src/ao_shaping/optimizer/wfless/slm_square_shaping.py)，由`_run_square_session`执行优化会话。 |
| GS精修、模型辅助优化 | [GS运行器](../src/ao_shaping/runners/slm/gs_refine_runner.py)、[模型辅助运行器](../src/ao_shaping/runners/slm/model_in_loop_runner.py) | 分别调用[GS优化器](../src/ao_shaping/optimizer/wfless/slm_gs_refine.py)与[模型辅助优化器](../src/ao_shaping/optimizer/wfless/slm_model_in_loop.py)，保留各自的配置和结果约定。 |
| 迁移学习 | [桌面迁移页](../src/ao_shaping/gui/slm/transfer_desktop/page.py)、[整形控制页](../src/ao_shaping/gui/slm/shaping_controls.py) | 复用迁移会话。界面接收进度，工作流负责采集、拟合、验收和输出。 |
| 单目标与连续整形 | [单目标页](../src/ao_shaping/gui/slm/closed_loop_shaping_page.py)、[连续会话](../src/ao_shaping/gui/slm/continuous_shaping.py) | 单目标页注入[HardwareBench](../src/ao_shaping/gui/slm/closed_loop_bench.py)。连续会话管理轨迹与各目标的执行顺序，复用单目标运行器。 |
| 离轴闭环 | [WS-OPMPC页面](../src/ao_shaping/gui/slm/ws_opmpc_page.py) | 启动独立的离轴会话，使用离轴求解器在线更新目标与相位。 |

## 单目标闭环的数据流与生命周期

[closed_loop_shaping.py](../src/ao_shaping/gui/slm/closed_loop_shaping.py)保留`Bench`协议、`ClosedLoopConfig`、`ClosedLoopRunner`和结果记录。[closed_loop_frame_gate.py](../src/ao_shaping/gui/slm/closed_loop_frame_gate.py)承载`GateThresholds`、`FrameGate`、质心、网格采样、背景与偏置处理、目标比较和窗口能量计算。运行器模块继续导入已有门禁符号，兼容原调用方。`compare_to_target`复用[迁移拟合模块](../src/ao_shaping/tools/slm/transfer/fit.py)的`metrics`，无需再在页面实现一套指标。

1. **准备设备。** `run`打开设备，读取状态，应用曝光设置。启用自动曝光时由`_run_auto_exposure`寻找工作点。失败即结束，避免使用无效曝光建立基准。
2. **建立起点。** `_cl_measure_baseline`先测量配置的起始相位。启用热启动时，仅对门禁通过的探针帧进行匹配。匹配成功直接复用该帧，失败则回到零相位，按配置重新自动曝光并重新采集。最终基准不合格时终止。
3. **登记基准。** `_cl_register_baseline`记录起始相位、得分、最佳帧和参考环均值。仅在实际相位全零时登记平场并对齐参考原点。这样可避免把已有整形图案当作平场。
4. **测量候选。** `_measure`取得`CapturedFrame`，其中包含帧数组、帧号、曝光、满量程和单调时钟时间戳。`check_frame`依据曝光、信号和质心等条件生成`FrameGate`。每轮的`RoundRecord`记录门禁与决策。未通过门禁的帧不得参与候选评分、接受或模型适配。
5. **更新与退出。** `_cl_accept_candidate`处理接受分支，`_cl_register_sample`依据策略登记适配样本。门禁通过但未被接受的候选是否参与适配由配置决定。运行器保留回退、暂停、停止和故障处理，在退出路径关闭已打开的设备，并通过`LoopSummary`区分当前应用状态与历史最佳结果。

## 迁移学习的会话与轮次

[workflow.py](../src/ao_shaping/tools/slm/transfer/workflow.py)中的`TransferSession`描述整次运行配置。`run_session`负责阶段初始化、复用检查与数据获取。可复用的光路会话可走`_run_reused_session`提前返回。普通路径经`_acquire_session_dataset`进入`_run_session_rounds`，最后调用`_session_write_summary`。

| 数据或阶段 | 负责模块 | 边界 |
|---|---|---|
| 采集与拟合 | [capture.py](../src/ao_shaping/tools/slm/transfer/capture.py)、[fit.py](../src/ao_shaping/tools/slm/transfer/fit.py) | 采集和模型拟合分别执行。轮次编排决定何时使用采集结果、检查点或离线输入。 |
| 轮次描述 | [acceptance_rounds.py](../src/ao_shaping/tools/slm/transfer/acceptance_rounds.py) | 冻结数据类`SessionRound.at(out, index)`集中生成目录、阶段前缀和训练策略。首轮使用`fit`、`model`、`anchored`，后续轮次追加`.roundN`并启用`train_all`。 |
| 验收与记录 | 同一轮次模块 | `AcceptanceVerdict.from_quality`同时检查相关性下限与相对L2上限，缺失质量结果时不通过。`round_record`构造记录。`record_round`追加内存记录，按开关写入`rounds.json`。`write_round_audit`单独写审计文件。计算和文件写入有明确边界。 |
| 摘要与成功标记 | `workflow._session_write_summary` | 无CCD的开环模式读取显示记录生成摘要，有CCD时由`summary_anchor_dir`选择最后一轮目录，启用ABBA时追加方向检查。离线模式跳过实机摘要与成功标记。已有`acceptance_verdict`入口继续提供历史记录判读。 |

[optical_session.number_or_none](../src/ao_shaping/tools/slm/transfer/optical_session.py)供光路会话和[检查点登记](../src/ao_shaping/tools/slm/transfer/checkpoint_registry.py)共用。`bool`、`None`及触发`TypeError`或`ValueError`的输入返回`None`，`NaN`和正负无穷值按浮点值保留。[成本表](../src/ao_shaping/tools/slm/transfer/cost_table.py)另做有限值检查。若将有限性检查放入公共转换函数，会改变历史记录的解析语义。

## 离轴、迁移和仿真的边界

- [WSOPMPCSession](../src/ao_shaping/tools/slm/ws_opmpc/session.py)持有离轴目标上下文和实测反馈。它调用[OffAxisPhysicalShaper](../src/ao_shaping/algorithm/signal_processing/offaxis_physical_shaper.py)准备目标、优化相位、编码面板，并根据采集结果更新有效目标。离轴坐标与光瞳约束见[离轴光瞳门控整形](beam_shaping/offaxis_pupil_gated_shaping.md)。
- 迁移工作流通过`_offline_synthesize`使用`FrozenDefocusForward`和`DifferentiableUniformityOptimizer`合成相位。单目标闭环也可加载冻结前向模型生成候选。两者共享模型能力，各自负责验收和设备生命周期。
- [simulation.generate_dataset](../src/ao_shaping/tools/slm/transfer/simulation.py)调用`FrozenDefocusForward.predict`得到预测帧。预测帧可用于离线数据生成和算法验证，不能据此判定实机曝光、光路有效性或闭环成效。离轴在线反馈和迁移离线合成没有共用同一个会话控制器。

## 脚本必要性与复现证据

2026-12-30执行`git ls-files -- 'scripts/slm/*.py'`，得到628个Git跟踪的Python文件。先按是否位于子目录分组，再将顶层文件依次按下划线前缀、日期后缀、其他文件分类。每个文件只计一次，统计不含未跟踪文件或`src`中的运行器。

| 互斥分组 | 数量 | 可核查的保留依据 |
|---|---:|---|
| 顶层名以下划线开头 | 20 | [方斑扫描报告生成器](../scripts/slm/generate_hw_gs_square_scans_report.py)直接导入[分析函数](../scripts/slm/_hw_gs_square_scans_analysis.py)。仅搜索命令行入口会漏掉这类依赖。 |
| 其余顶层文件名以`_`和8位数字加`.py`结束 | 360 | [多形状验收脚本](../scripts/slm/pilot_multishape_acceptance_live_20261128.py)由[离线测试](../tests/ao_shaping/scripts/test_pilot_multishape_acceptance_live_20261128.py)按路径加载并调用`main`。日期属于复现路径的一部分。 |
| 子目录内文件 | 24 | [对照实验入口](../scripts/slm/ab_236_maskcv_20261209/ab_run.py)在[报告溯源登记](../scripts/_common/provenance.py)中保留运行命令。迁移目录会影响该命令。 |
| 其余顶层文件 | 224 | [前向模型拟合分析](../scripts/slm/analyze_fwdmodel_fit.py)也有报告复现命令。无日期后缀不能直接说明其是否是通用入口。 |

这次清点只确认文件分布和代表性引用，未逐项判定或删除脚本。评估单个脚本时应同时查直接导入、路径加载、命令注册、测试、报告生成和复现命令。多处实验共享的计算可下沉到对应的`src`领域模块，仍被引用的脚本保留参数、路径和输出约定。

## 重构取舍与回归检查

依据[Ponytail审计规则](../libs/skills/ponytail/SKILL.md)，本次以运行路径、输入语义和复现依赖判断必要性。下表行数是本次核对时的模块总行数与函数语法树跨度，供评估拆分规模。持续约束由[模块大小基线](../scripts/_common/module_size_baseline.json)和[函数形状测试](../tests/ao_shaping/test_issue205_function_shape.py)维护。

| 处理 | 核对结果 | 回归风险与检查位置 |
|---|---|---|
| 删除失效分支 | 移除旧`_cl_auto_expose`与`_cl_seed_baseline`，运行路径只保留现行自动曝光与基准流程。 | [闭环测试](../tests/ao_shaping/gui/slm/test_closed_loop_shaping.py)覆盖热启动复用、零相位回退和参考环记录。 |
| 拆分闭环 | 帧计算移出运行器，测量、基准登记和候选接受分别封装。`closed_loop_shaping.py`共2101行，`run`共247行。 | [连续整形测试](../tests/ao_shaping/gui/slm/test_continuous_shaping.py)与[页面测试](../tests/ao_shaping/gui/slm/test_closed_loop_shaping_page.py)约束调用兼容性。 |
| 拆分迁移轮次 | 引入`SessionRound`及验收与记录函数。`workflow.py`共2097行，`_run_session_rounds`共160行。保留并接入`_session_write_summary`。 | [迁移工作流测试](../tests/ao_shaping/tools/slm/test_transfer_workflow.py)是核对模式分支、目录和输出的入口。 |
| 合并同义工具 | 光路与检查点共用数值转换，成本表保留独立的有限性规则。 | 分别检查[光路会话](../tests/ao_shaping/tools/slm/transfer/test_optical_session.py)、[检查点](../tests/ao_shaping/tools/slm/transfer/test_checkpoint_registry.py)和[成本表](../tests/ao_shaping/tools/slm/transfer/test_cost_table.py)的输入边界。 |
