# 实验路线与放行条件

本周重点是动态光束整形。先读[离轴实测](../../../report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md)与[离轴整形现行规范](../../beam_shaping/offaxis_pupil_gated_shaping.md)；光瞳复测记录见 [`report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md`](../../../report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md)（已入库；其中光瞳几何冻结门禁 C5b 未通过，几何量仅作工程参考）。两条路线的光瞳定义和验收范围不同。静态质量、单轮周期、切换到达标的时间分别判定。**当前台架因曝光越界（1975 counts 低于 2000–3600 窗口）与光瞳刀口稳定度硬失败处于阻塞状态，不可准入**；恢复路径见[离轴规范 §10](../../beam_shaping/offaxis_pupil_gated_shaping.md)。

## 下一轮按依赖执行

|顺序|任务及依据|进入下一步的条件|
|---|---|---|
|1．离线核对|对照[分阶段预注册](../../../report/beam-shaping/logs/plans/issue000_dynamic_closed_loop_shaping_plan_20261223.md)与采集实现，核对目标尺寸、真实迁移终盘、原始三指标、串扰和帧序。计划仍为待建号，相关进展见[#221](https://github.com/ywzhang909/AO-shaping/issues/221)。|补齐正式绑定和方案偏差记录。串扰按原定2%验收，5%仅复现旧实现。未满足前不进入动态验收。|
|2．核实当前构型|[#267](../../../report/beam-shaping/logs/plans/issue267_pupil_centre_knife_recheck_v6_offline_design_20261221.md)先核实控制器应答、相机身份及双平场收敛，再做双轴两遍和跨会话复测。|按原光瞳判据裁决。径向扫描的420px仅供离轴工程复现，不能回填双轴标定。失败即停，保留原帧。|
|3．分离时间误差和噪声|同曝光固定图案重复取帧，配对交替切换。分别记录指令、上屏、等待、曝光、读出与评价时间。|原始单帧相对L2≤2%，Pearson降幅和核心区CV升幅均≤0.02，中位周期≤1s，100轮无异常。重复帧噪声仅供归因。|
|4．动态验收|通过前序条件后按原协议重测连续轨迹、突变和300s保持。保留GPU版本独立实测。|轨迹至少7/8且中位≤3轮、≤3s。突变至少5/6达标且至少5/6净改善、中位≤5s。保持期达标时间≥90%，1–3轮纠偏成功率≥80%。|

## 并行离线工作

- #259、#271以[纯物理留出对照](../../../report/sim2f_bench/physical_forward_20261222/README.md)为基线，复核曝光归一、幅值阶梯和等参数消融。[相位残差](../../../report/sim2f_bench/pinn_residual_forward_20261223/README.md)未证实优于基线。#266先补绝对均匀度规格。
- #268按[同曝光协议](../../../report/beam-shaping/logs/plans/zero_order_suppression_same_exposure_pair_20261215.md)重核盘哈希及曝光可行性。#269依[四方法前置清单](../../../report/beam-shaping/logs/plans/issue269_pinn_onsite_prereq_checklist_20261221.md)复核目标完整入窗及零级残余。#270先补六算法数据来源与采集哈希，#247保留倾斜与离焦配对计划。其余任务查[计划清单](issue_manifest.json)。
- 上机须另获授权，遵守[设备纪律](../hardware_discipline.md)，共享台架串行占用。新构型单独建基线。扣台基、扣零级等诊断不得替代冻结判据。

[计划编写与绑定](README.md) · [本周核查](../../../report/beam-shaping/logs/daily/20261224.md) · [历史执行和待办](../../../report/beam-shaping/logs/archive/roadmap_20261212_20261219.md)
