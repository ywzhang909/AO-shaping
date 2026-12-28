# 一次预测模型输入补齐与留出形状族离线验证报告

日期：2026-12-28
范围：仅离线。未打开SLM、相机或USB设备，未做采集，未重训权重，未做迭代优化（一次预测单独列出，不与迭代优化混记）。
判定口径：冻结三指标（EE_ROI、核心区CV、目标Pearson）；未扣减口径为主口径，扣台基/扣零级后的净光列仅作诊断并列，不构成翻案。既有NO-GO结论、冻结判据与阈值不变。

## 1. 本轮改动

- 条件通道由“固定探测相位及其观测”改为“当前SLM相位盘cos/sin编码 + 该相位盘下远场帧 + 目标掩膜 + nuisance”，仍为13通道。
- `scripts/slm/target_phase_net_20261214/data.py`：新增通道顺序常量`CHANNEL_ORDER`、相位相量编码`phase_phasor`、按给定相位盘渲染帧的`render_current_phase`、单样本装配`batch_from_target`；`Batch.probe_phasor`更名为`current_phasor`；`build_batch`新增`current_phase`与`target_camera`参数，保留`probe=`作为旧调用方别名；两者均缺省时当前相位盘取零相位盘。
- 新增`scripts/slm/target_phase_net_20261214/holdout_family.py`：三角形/六边形/环形整族留出目标栅格化。六边形在车道内复用`points_in_polygon`与`target_at`同一坐标映射口径实现，不改仓库标准形状表。
- 新增`scripts/slm/target_phase_net_20261214/predict_joint_holdout.py`：权重一次前向、不重训的离线一次预测脚本。
- 新增定向测试`scripts/slm/target_phase_net_20261214/tests/test_target_phase_net_joint_input_20261228.py`（7项）；既有`tests/ao_shaping/scripts/test_target_phase_net_20261214.py`未改动且全部通过。

提交记录：`f202c272`为首版提交（当时测试误放`tests/ao_shaping/scripts/`，已在整改提交中移入车道路径）；整改提交与入库信息见第9节。

## 2. 数据形态说明（13通道）

| 通道 | 名称 | 形态与口径 |
|---|---|---|
|0|`target_mask`|`(240,240)`目标掩膜，由`(192,192)`相机软件窗经面积平均重采样|
|1–9|`nuisance_0`…`nuisance_8`|nuisance归一化向量逐元素广播到`(240,240)`|
|10|`current_phase_cos`|当前SLM相位盘的cos，`(240,240)`|
|11|`current_phase_sin`|当前SLM相位盘的sin，`(240,240)`|
|12|`far_field_frame`|该相位盘下远场帧重采样到`(240,240)`，按帧峰值归一化并截断到`[0,1]`|

- 条件张量形态`(13,240,240)`，`float32`。
- 当前相位盘：缺省为零相位盘（SLM未加载相位命令的初始态）。
- 远场观测帧：由冻结前向模型在当前相位盘与样本nuisance下渲染的**模型空间虚拟台架帧**，不是机上实测帧，属离线推断。
- 目标像素占比（相机软件窗`192×192=36864`像素）：三角形6688（18.1%），六边形13316（36.1%），环形3480（9.4%）。

## 3. 留出形状族口径与瑕疵

- 三角形：仓库标准形状表已有，旧训练常量未包含，属严格未见族。
- 六边形：标准形状表没有，旧训练从未出现，属严格未见族。
- 环形：标准形状表对应`annular`，而`annular`出现在旧训练常量`TRAIN_SHAPES`中，**不是严格未见族**。结果单列标注，不作为未见家族上的胜利证据。
- 全部按整族留出，未做像素级或单样本随机拆分；确定性预处理在训练与推理路径上一致（面积重采样、峰值归一化）。

## 4. 权重与输入口径不匹配披露

- 沿用权重：`data/debug/target_phase_net_20261214/r3/generator.pt`，SHA256 `cf0425e9dada44091804f7c84964f347a6d81f457cd4710ceec2306e94207e3a`。
- 权重元数据：`grid=240`、`features=(32,64,128)`、`camera_grid=192`、`exposure_ms=0.1`、训练步数8000；训练形状包含`annular`。
- 该权重在旧输入口径（固定探测相位相量 + 固定探测相位下的帧）下训练；本轮**不重训**，仅做一次前向（`iterations=1`），新输入口径下的结果存在输入分布不匹配，属离线推断，需与同一权重在旧输入口径下的对照列并读。

## 5. 一次预测指标表

设置：每形状4个确定性样本（种子`20261228`起步），曝光`0.1 ms`，无附加噪声，采样nuisance对三种方法相同，分母为同曝光同目标掩膜的平场参考（逐样本计算）。主口径未扣减；净光列仅诊断。

|形状族|方法|EE_ROI|核心区CV|目标Pearson|净光EE_ROI（诊断）|净光CV（诊断）|
|---|---|---:|---:|---:|---:|---:|
|triangle|当前相位（未整形）|0.1758|0.0001|-0.0189|0.0008|1.0148|
|triangle|新输入一次预测|0.2010|0.2242|0.4787|0.8553|1.4584|
|triangle|旧输入一次预测（对照）|0.2012|0.2084|0.4964|0.8549|1.3654|
|hexagon|当前相位（未整形）|0.3496|0.0002|-0.0327|0.0017|1.4950|
|hexagon|新输入一次预测|0.3773|0.1440|0.3454|0.9258|1.7834|
|hexagon|旧输入一次预测（对照）|0.3771|0.1417|0.3453|0.9198|1.7685|
|ring|当前相位（未整形）|0.0901|0.0001|-0.0122|0.0003|0.6862|
|ring|新输入一次预测|0.1211|0.3846|0.5001|0.6239|1.2718|
|ring|旧输入一次预测（对照）|0.1222|0.3538|0.5183|0.6293|1.2891|

逐样本平场分母范围：EE分母约`4.8×10^5`至`1.9×10^6`，核心区均值分母约`11.6`至`49.4`，平场净光约`1.7×10^4`至`5.3×10^4`。

## 6. 解读（离线推断）

- 新输入与旧输入一次预测结果几乎一致：三角形EE_ROI 0.2010对0.2012、CV 0.2242对0.2084、Pearson 0.4787对0.4964；六边形三项差异均在0.003以内；环形EE_ROI 0.1211对0.1222、CV 0.3846对0.3538、Pearson 0.5001对0.5183。新输入未在冻结三指标上带来可观测改进，在严格未见族上CV与Pearson略低或持平。
- 原因推断：两种口径的观测通道都被背景台基与强零级斑主导（本轮附加诊断：零相位与探测相位归一化远场帧相关系数0.986，台基约40.6 counts，强斑峰值约1291 counts），相位相关分量占比很小；且权重按旧输入口径训练，两端叠加导致输入改动未被网络有效区分。
- 当前相位（未整形）列的EE_ROI主要来自背景落在目标窗口内，核心区CV约`1×10^-4`来自核心区近似均匀台基，Pearson接近0，不能解读为整形效果。
- 环形非严格未见族；三角与六边形上的结果与既有NO-GO方向一致。本轮为离线推断，不是机上实测确认，也不改变任何既有冻结判据或结论。

## 7. 验证记录

- `ruff check`（4个本车道文件）：退出码0，All checks passed。
- 定向`pytest`（新增7项 + 既有10项，`PYTHONPATH`含`scripts/slm`与`src`）：退出码0，17 passed。
- 一次预测脚本：退出码0，产出3个文件；条件通道形态与数值范围已逐通道落盘核对（含当前相位与探测相位两口径第10–12通道的min/max/mean对照）。

产出目录`data/debug/target_phase_net_offline_audit_20261222/joint_input_holdout/`：

- `joint_input_holdout.json`（全量配置、留出族口径、逐样本逐方法36行原始指标、汇总）
- `joint_input_holdout_table.md`（指标表）
- `joint_input_data_shapes.json`（13通道顺序、张量形态、逐形状目标像素与通道统计）

## 8. 复现命令

```bash
cd D:/Projects/TIFO/AO-shaping
.venv/Scripts/python.exe -m ruff check scripts/slm/target_phase_net_20261214/data.py scripts/slm/target_phase_net_20261214/holdout_family.py scripts/slm/target_phase_net_20261214/predict_joint_holdout.py scripts/slm/target_phase_net_20261214/tests/test_target_phase_net_joint_input_20261228.py

$env:AO_SKIP_CUBLAS_PRELOAD="1"
$env:PYTHONPATH="D:/Projects/TIFO/AO-shaping/scripts/slm;D:/Projects/TIFO/AO-shaping/src"
.venv/Scripts/python.exe -m pytest scripts/slm/target_phase_net_20261214/tests/test_target_phase_net_joint_input_20261228.py tests/ao_shaping/scripts/test_target_phase_net_20261214.py -q

.venv/Scripts/python.exe -m target_phase_net_20261214.predict_joint_holdout --checkpoint data/debug/target_phase_net_20261214/r3/generator.pt --out data/debug/target_phase_net_offline_audit_20261222/joint_input_holdout
```

## 9. 入库路径与提交记录

- 报告与结果文件位于`data/debug/target_phase_net_offline_audit_20261222/`，目录被根目录`.gitignore`的`data*`规则忽略；已用强制添加方式纳入版本库，未改动`.gitignore`，未影响其他数据目录的忽略规则。
- 入库文件（相对仓库根目录）：
  - `data/debug/target_phase_net_offline_audit_20261222/JOINT_INPUT_HOLDOUT_REPORT_20261228.md`
  - `data/debug/target_phase_net_offline_audit_20261222/joint_input_holdout/joint_input_holdout.json`
  - `data/debug/target_phase_net_offline_audit_20261222/joint_input_holdout/joint_input_holdout_table.md`
  - `data/debug/target_phase_net_offline_audit_20261222/joint_input_holdout/joint_input_data_shapes.json`
- 代码与测试入库文件：
  - `scripts/slm/target_phase_net_20261214/data.py`
  - `scripts/slm/target_phase_net_20261214/holdout_family.py`
  - `scripts/slm/target_phase_net_20261214/predict_joint_holdout.py`
  - `scripts/slm/target_phase_net_20261214/tests/test_target_phase_net_joint_input_20261228.py`
- 首版提交`f202c272`（含上述代码与误放`tests/ao_shaping/scripts/`的测试文件）；整改入库提交`8d5f52e6`（测试移入车道路径并删除旧路径，报告与3个结果文件首次入库；本报告文字中标注的入库提交即为该哈希）。
- 本报告当前版本仅补充上述入库提交哈希，未改动代码逻辑、指标与判据结论（文字补充单独提交）。
