# PINN 单模型离线链路修复与下一轮上机入口（2026-12-22）

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **复现命令**:
> `python scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py --out data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate --device cpu`
> `python scripts/slm/pinn_single_model_onsite_entry_20261222.py dry-run --plan data/debug/pinn_onsite_adapter_20261220/comparison_plan.json --out data/debug/pinn_single_model_onsite_entry_20261222/dry_run`
> `python scripts/slm/pinn_single_model_onsite_entry_20261222.py simulate --plan data/debug/pinn_onsite_adapter_20261220/comparison_plan.json --out data/debug/pinn_single_model_onsite_entry_20261222/simulate`
> **数据/关联脚本**: [`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`](../../../scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py)、[`scripts/slm/pinn_onsite_adapter_20261220.py`](../../../scripts/slm/pinn_onsite_adapter_20261220.py)、[`scripts/slm/pinn_single_model_onsite_entry_20261222.py`](../../../scripts/slm/pinn_single_model_onsite_entry_20261222.py)、[`tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py`](../../../tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py)、[`tests/ao_shaping/slm/test_pinn_sim2f_pupil_gate_offline_20261220.py`](../../../tests/ao_shaping/slm/test_pinn_sim2f_pupil_gate_offline_20261220.py)、[`tests/ao_shaping/slm/test_pinn_single_model_onsite_entry_20261222.py`](../../../tests/ao_shaping/slm/test_pinn_single_model_onsite_entry_20261222.py)
> **运行环境**: 离线；仅读取已落盘数据与结果表，不打开SLM/USB/相机、不枚举设备、不申请采集锁、不运行任何上机采集
> **说明**: PINN 单模型离线链路修复、在机适配采集门禁收紧与下一轮单模型上机入口建设。全部指标为离线或合成流程结论，非机上结论；本轮设备停机，未执行上机采集，上机前置门禁仍为 NO_GO。
<!-- provenance:end -->

| 维度 | 取值 |
| --- | --- |
| 证据类型 | 离线分析、合成流程自测（无实测） |
| 复现状态 | 已验证（离线） |
| 实验结论 | 未达标（上机前置门禁 NO_GO） |
| 文档状态 | 正式 |

## 摘要

本轮在设备停机约束下完成三项离线工作：修复并核验 PINN 单模型的离线链路与冻结参照、收紧在机适配的采集门禁、新增下一轮单模型上机统一入口并补离线自测。

- 光瞳门控离线重放脚本修复了失效的冻结坐标路径，补充核验冻结坐标 SHA 与真实迁移整形的最终相位盘参照；重跑退出码0，门控诊断 `ee_roi` 十字 0.000182125、星形 0.000354797，真实迁移参照确认 `final_identical_bytes=true`。
- 在机适配的采集状态新增上机前置门禁只读检查：前置门为 NO_GO、缺失或不可读、或未同时给出实机放行与确认口令时一律 BLOCKED，不再输出 READY。
- 新增下一轮单模型上机统一入口，支持无设备 dry-run 与合成设备 simulate，复用逐帧自动停止链路；dry-run 因前置门 NO_GO 退出码2，simulate 合成流程退出码0，仅证明流程可执行、不构成实测证据。
- 定向回归三个测试文件合计30项全部通过、无跳过。

**最终判断**：上机前置门禁仍为 NO_GO（唯一硬失败为光瞳半径门禁），单模型入口**不可上机**；本轮未产生任何新的机上结论，未放宽、未改写任何冻结判据。

## 1. 实验目的

本轮要回答的问题有三个：

1. 既有的 PINN 单模型离线重放链路能否在修复失效路径后，以冻结坐标与真实迁移整形最终相位盘为唯一参照独立复算，并给出冻结三指标的门控诊断。
2. 在机适配的采集入口在物理前置门未通过、且未取得显式放行时，能否被硬阻断，不再把「离线阻断清空」误判为可上机。
3. 下一轮单模型上机能否有一个统一入口，在设备停机条件下通过无设备 dry-run 与合成设备模拟验证门禁链路与逐帧自动停止条件。

## 2. 实验条件

- 设备：本轮**设备停机**，不打开SLM/USB/相机、不枚举设备、不改网卡、不申请采集锁、不运行任何上机采集。无新增实测帧。
- 参数与数据（只读已落盘）：
  - 冻结坐标 `data/debug/target_phase_offzero_20261211/phases/camera_xy.npy`，SHA-256 `692ddb34fb09ac9d0c1235043b701d05270152b4b7e465465ab437776c31e19b`，形状 [401, 401, 2]，与 `analysis_v4.json::provenance.camera_xy_sha256` 逐字节一致。
  - 真实迁移整形对照方案 `data/debug/target_phase_net_machine_20261214/comparison_v4/comparison_plan_v4.json`，SHA-256 `98d54f61e2aa0bec89718b2cc0eeaca52048ec267f7b30de4abe2ee14bbe5231`。
  - 冻结分母与实测参照 `data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture/analysis_v4.json`。
  - 本车道六盘采集方案 `data/debug/pinn_onsite_adapter_20261220/comparison_plan.json`，SHA-256 `a3b17b9cd5db3462975944e3163cf1bedd06d0e3111f2493769a7eb1c6084c95`。
  - 上机前置门机读结果 `data/debug/target_phase_offline_audit_20261222/preflight.json`（9门，8门通过、1门硬失败，判定 NO_GO）。
  - 冻结三指标：目标内能量 `EE_ROI`、核心区变异系数 `CV`、目标相关系数 `Pearson`。
- 软件版本：Python 3.12 项目虚拟环境，`torch 2.14.0+cu132`，本轮离线运行设备为 CPU。
- 代码版本：本车道提交前基线 `1996cca1`，加上本报告所在提交的本车道文件。

## 3. 实验方法

### 3.1 口径纪律

- 冻结三指标为唯一判定口径，未放宽任何阈值，未代表用户更改口径。
- 扣台基、扣零级等新度量只作并列诊断，不改写冻结判据，不据此翻案。
- 联合胜要求三指标同时同向更优；单一指标方向不构成联合胜，也不构成停止。
- 仅数据质量与光瞳几何硬失败构成上机 NO_GO；指标方向不构成停止。
- 对照必须为真实迁移整形最终相位盘，不得以 blaze 或几何对照冒充迁移基线。
- 目标尺寸与中心按 CCD 坐标语义理解，禁止把 CCD 的 +x 方向当作 SLM 的 +x 方向。
- 原始数据不做任何改动；派生产物与配置隔离在 `data/debug/` 下对应任务目录。

### 3.2 离线重放修复

`pinn_sim2f_pupil_gate_offline_20261220.py` 原冻结坐标路径指向已删除的 `dump/` 目录，改为冻结坐标的现行路径 `target_phase_offzero_20261211/phases/camera_xy.npy`；新增冻结坐标 SHA 核验与真实迁移参照核验，并在结果负载中加入 `transfer_reference` 与 `metric_source` 字段，使对照来源可从结果文件直接核验。同时清理了重复导入。

### 3.3 在机适配采集门禁收紧

`pinn_onsite_adapter_20261220.py` 的采集状态新增上机前置门禁只读检查：读取 `preflight.json`，仅当 `verdict=PASS` 且无硬失败、无可评估缺口时视为通过；否则把阻断原因写入 `blockers`。实机执行需同时满足前置门通过、设备锁空闲、探针盘通过、且显式同时给出实机放行与确认口令，才可能输出 READY，否则一律 BLOCKED。评估阶段默认相位盘目录也由已删除的 `dump/` 路径改为实际冻结相位盘路径。

### 3.4 下一轮单模型上机统一入口

新增 `pinn_single_model_onsite_entry_20261222.py`，三种模式：

- `dry-run`：只读校验相位盘哈希与格式、探针盘、上机前置门与设备锁，构造命令，不打开任何 SDK、不获取锁；本身不构成设备放行。
- `simulate`：用合成设备走完整门禁与逐帧停止链路，输出合成帧与 `capture_manifest.json`，结果显式标记为合成、不作为实测证据。
- `capture`：上机入口，仅当前置门通过、锁空闲、探针盘通过、且显式同时给出实机放行与确认口令时放行，否则输出 BLOCKED 与阻断原因，不执行任何设备命令。本轮设备停机，未运行该模式。

逐帧自动停止条件复用既有 `CaptureHardStop`：平场三帧门禁失败、平场峰值漂移超过 10%、平场线性残差超限、曝光阶梯饱和或峰值越界、正式成形帧门禁失败，任一触发立即停止后续帧采集并写清单。

## 4. 判定依据

- 上机准入判定唯一依据为上机前置门禁的机读结论：`verdict=PASS` 且无硬失败、无可评估缺口才视为可上机；否则 NO_GO。
- 冻结三指标联合胜判据沿用既有冻结口径，未新增或放宽阈值。
- 光瞳半径门禁直接复述冻结刀口判据（`two_pass_R`、`two_pass_dstar`、轴判定与稳定性判据），不参与通过判定的历史光瞳锚点 262 px 仅作口径说明。
- 合成流程自测结果只证明链路可执行，不作为实测证据，也不改变上机准入。

## 5. 实验结果

### 5.1 光瞳门控离线重放（离线，CPU）

- 命令：`pinn_sim2f_pupil_gate_offline_20261220.py --out data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate --device cpu`，退出码0。
- 门控诊断 `ee_roi`：十字 0.000182125、星形 0.000354797。
- 冻结坐标核验通过：`camera_xy.npy` SHA-256 `692ddb34fb09ac9d0c1235043b701d05270152b4b7e465465ab437776c31e19b`，形状 [401, 401, 2]。
- 真实迁移参照核验通过：来源为真实迁移整形最终相位盘，十字与星形的最终盘均 `final_identical_bytes=true`，优化器来源为 `target_phase_predict_20261211._run_transfer;60steps`，各5帧。
- 结果文件 `data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate/offline_result.json`，SHA-256 `b4fef287440f9b1419a081e961f3479ec6f1741f4f9f54ed92f5c50fbad3988b`。
- 分组三指标中位数（模型空间，未扣台基/零级）：迁移参照 `ee_roi` 7.403e-05、`cv` 0.002768、`target_pearson` -0.03838；扣零级 `net` 与扣零级扣全光 `net_tto` 的各三指标均记录在结果文件中；联合胜计数 `net` 与 `net_tto` 均为 false。既有冻结门状态保持 `DESIGN_GATE_FAILED_V4 不变`。

### 5.2 在机适配采集门禁（离线）

- 采集状态在实机执行请求下，若前置门 NO_GO、缺失或未读入，仍返回 BLOCKED 并列出硬失败；仅在伪造前置门 PASS、锁空闲、探针盘通过且同时给放行与确认口令时才返回 READY。
- 定向离线单测 `test_pinn_onsite_adapter_20261220.py`：16项通过、退出码0。

### 5.3 下一轮单模型上机入口（离线与合成）

- dry-run：退出码2，判定 NO_GO，阻断原因为上机前置门未通过（硬失败 `pupil_radius_gate`），命令构造正常。
- simulate：合成设备走通完整门禁与逐帧停止链路，退出码0，状态 `simulation-ok`，`capture_manifest.json` 中 `simulation.enabled=true`、`data_source=synthetic`；结果显式标注不作为实测证据。
- 定向离线单测 `test_pinn_single_model_onsite_entry_20261222.py`：7项通过、退出码0。

### 5.4 定向回归

- 三个测试文件合并执行：30项通过、无跳过，退出码0。
- 上机前置门禁现状：9门中8门通过、1门硬失败（`pupil_radius_gate`），判定 NO_GO；与既有四项物理前置结论（1/4通过、准入 NO_GO；逐帧联合胜 `net` 0/10、`net_tto` 0/10；冻结形状覆盖仅十字与星形）一致，未被本轮任何改动放宽。

## 6. 讨论

- 本轮只做离线与合成流程验证，未新增任何实测，不能把合成帧或模型空间指标当作机上证据。
- 光瞳半径硬失败未消除前，单模型入口不得上机；本轮收紧采集门禁后，即使离线阻断项被清空，也不再把缺失或未通过的前置门视为可放行。
- 真实迁移对照已从结果文件层面可核验（最终相位盘逐字节一致），避免以 blaze 或几何对照冒充迁移基线。
- 已知缺口依旧成立：不存在真实「帧、目标 → 相位」训练对；相位作用于整块面板而光瞳仅占小部分面积；few-shot 曾选半径与物理半径存在失配；台基分母口径冲突；目标内能量单指标会被中央亮斑抬高。上述缺口不因本轮修复而消除。

## 7. 结论

- 离线重放链路修复后退出码0，冻结坐标与真实迁移最终盘参照均已核验，门控诊断为模型空间结论。
- 采集门禁已收紧：前置门未通过、缺失或未显式放行时不再输出 READY，改为 BLOCKED。
- 下一轮单模型上机统一入口已具备无设备 dry-run 与合成设备 simulate 能力，逐帧自动停止条件复用既有硬停止链路。
- 上机前置门禁仍为 NO_GO，唯一硬失败为光瞳半径门禁；单模型入口**不可上机**。

下一轮上机前的必要条件：重新完成光瞳刀口实测并取得通过判定，使光瞳半径门禁由硬失败转为通过；在此之前不得执行任何单模型上机采集。

## 8. 复现与自检

```bash
# 1) 光瞳门控离线重放（CPU，只读）
python scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py \
  --out data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate --device cpu

# 2) 下一轮单模型入口：无设备 dry-run
python scripts/slm/pinn_single_model_onsite_entry_20261222.py dry-run \
  --plan data/debug/pinn_onsite_adapter_20261220/comparison_plan.json \
  --out data/debug/pinn_single_model_onsite_entry_20261222/dry_run

# 3) 下一轮单模型入口：合成设备 simulate
python scripts/slm/pinn_single_model_onsite_entry_20261222.py simulate \
  --plan data/debug/pinn_onsite_adapter_20261220/comparison_plan.json \
  --out data/debug/pinn_single_model_onsite_entry_20261222/simulate

# 4) 定向单测
python -m pytest -q \
  tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py \
  tests/ao_shaping/slm/test_pinn_sim2f_pupil_gate_offline_20261220.py \
  tests/ao_shaping/slm/test_pinn_single_model_onsite_entry_20261222.py
```

## 待登记条目（由 lead 同步）

本轮新增报告与脚本尚未登记进共享索引与溯源登记，以下条目需由 lead 同步，本车道不擅自修改共享索引、`report/README.md` 与 provenance 登记：

- 报告：`report/shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md`，溯源登记 `script=HANDWRITTEN`。
- 脚本：`scripts/slm/pinn_single_model_onsite_entry_20261222.py`。
- 单测：`tests/ao_shaping/slm/test_pinn_single_model_onsite_entry_20261222.py`。
- 已改动脚本：`scripts/slm/pinn_onsite_adapter_20261220.py`、`scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py`。
- 已改动单测：`tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py`、`tests/ao_shaping/slm/test_pinn_sim2f_pupil_gate_offline_20261220.py`。
- 离线产物：`data/debug/pinn_pipeline_audit_20261222/sim2f_pupil_gate/offline_result.json`、`data/debug/pinn_single_model_onsite_entry_20261222/dry_run/dry_run_manifest.json`、`data/debug/pinn_single_model_onsite_entry_20261222/simulate/simulate_manifest.json`（`data/` 不入库）。
