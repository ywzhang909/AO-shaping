# 目标远场到 SLM 相位的可微反演：离线复核与单模型上机前置门禁（2026-12-22）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/target_phase_single_preflight_20261222.py`](../../../scripts/slm/target_phase_single_preflight_20261222.py)
> **复现命令**:
> `python scripts/slm/target_phase_single_preflight_20261222.py verify-offline --results data/debug/offline_sota_bench_20261210/results.json --out data/debug/target_phase_offline_audit_20261222`
> `python scripts/slm/target_phase_single_preflight_20261222.py preflight --capture-manifest data/debug/target_phase_offzero_20261211/live/capture_manifest.json --pupil-summary data/capture/halfplane_boundary_20261215_y/summary.json --out data/debug/target_phase_offline_audit_20261222`
> **数据/关联脚本**: [`scripts/slm/target_phase_inversion_20261210.py`](../../../scripts/slm/target_phase_inversion_20261210.py)、[`scripts/slm/offline_sota_bench_20261210.py`](../../../scripts/slm/offline_sota_bench_20261210.py)、[`src/ao_shaping/utils/wavefront/pupil_gate.py`](../../../src/ao_shaping/utils/wavefront/pupil_gate.py)
> **运行环境**: 离线（纯读已落盘采集产物与结果表，不占用 SLM/CCD/激光，不导入设备驱动、不申请采集锁）
> **说明**: 对「可微前向 + 梯度反演」方法的离线对账，以及下一轮单模型上机入口的前置门禁复核。全部指标为**离线模型结论**，未扣减台基/零级，**非机上结论**；光瞳半径门禁直接复述冻结刀口判据，未新增或放宽阈值。本轮设备停机，未执行任何上机采集。
<!-- provenance:end -->

## 摘要

本轮在不接触任何硬件的前提下，对「可微前向 + 梯度反演」方法做两件离线工作：

1. **离线对账**：以已冻结的离线基准结果表为输入，按冻结三指标（目标内能量 `EE_ROI`、核心区变异系数 `CV`、目标相关系数 `Pearson`）重算联合胜，核对落盘结论与重算结论是否一致。结论为 **PASS**，无漂移。
2. **单模型上机前置门禁**：对下一轮单模型入口所需的采集清单、相位盘完整性、坐标语义、零级与目标不交叠、曝光收敛、调制探针、冻结分母、光瞳几何逐门复核。结论为 **NO_GO**，唯一硬失败来自光瞳半径门禁。

关键结论：离线模型空间中，反演候选在十字形状上对真实迁移整形基线取得三指标联合胜，但在星形形状上未取得联合胜；该优势为离线模型结论，不构成机上证明。**光瞳半径门禁未消除前，单模型入口不得上机。**

## 1. 背景与本轮范围

「目标远场 → SLM 相位」的可微反演方法由三层构成：冻结物理前向、强度侧层与 few-shot 适配、目标到相位的梯度反演。其离线结论此前已在独立报告中给出，本轮不重复推导方法，只做两件事：

- 对已冻结的离线基准结果做**可复算对账**，确认落盘结论可由结果表独立重算得到，未发生静默漂移；
- 对下一轮单模型上机入口做**前置门禁复核**，把上机前必须满足的数据质量与光瞳几何条件固化为可复跑的门禁，避免在不满足硬条件时上机。

本轮硬约束：设备停机，**严禁**打开 SLM/USB/相机、枚举设备、改网卡、申请采集锁或运行任何上机采集；只读已落盘数据，做离线分析、代码、单测与模拟回放。原始数据不做任何改动，派生产物与配置隔离在 `data/debug/target_phase_offline_audit_20261222/`。

## 2. 方法归属与实测-离线边界

本轮只复用既有方法与既有数据，不引入新方法。需要明确区分两类结论：

- **实测确认**：已由物理采集直接得出、可由落盘原始数据复算的结论。本轮不新增任何实测。光瞳半径门禁所依据的刀口判定（`data/capture/halfplane_boundary_20261215_y/summary.json`）为既有实测结论，本轮仅读取复用。
- **离线推断**：由模型空间（冻结前向预测）得出、未经机上采集验证的结论。本轮离线对账的全部指标均属此类。

**口径纪律**：

- 冻结三指标为唯一判定口径，不放宽阈值，不代表用户更改口径。
- 扣台基、扣零级等新度量只能作为**并列诊断**，不得改写冻结判据，不得据此翻案。
- 联合胜判定要求三指标**同时同向**更优；单一指标方向不构成联合胜，也不构成停止。
- 仅数据质量与光瞳几何**硬失败**构成上机 NO_GO；指标方向不构成停止。
- 对照必须为真实迁移整形 final 相位盘，不得以 blaze 或几何对照冒充转移基线。
- 目标尺寸与中心按 CCD 坐标语义理解，禁止把 CCD 的 +x 方向当作 SLM 的 +x 方向。

## 3. 离线对账结果

对账输入为已冻结的离线基准结果表 `data/debug/offline_sota_bench_20261210/results.json`（SHA-256 `46321c609b34429998a44807a4c77fd2c456717344ec59e21950fe4c3f3989e9`），对账口径与落盘口径一致：以真实迁移整形相位盘为对照，三指标同时同向更优记为联合胜。

重算结论与落盘结论完全一致，**无 mismatch、无 drift**，判定 **PASS**。落盘产物 `data/debug/target_phase_offline_audit_20261222/offline_verify.json`。

### 3.1 联合胜计数

| 候选方法 | 联合胜计数 |
| --- | --- |
| baseline_adam | 1 |
| unrolled_tv | 1 |
| prior_sweep | 1 |

三个反演候选各在一个形状上取得联合胜，计数与落盘一致。

### 3.2 分形状对照（模型空间，未扣台基/零级）

| 形状 | 对照（迁移整形）EE_ROI / CV / Pearson | 候选联合胜 |
| --- | --- | --- |
| 十字 | 0.25229 / 0.68774 / 0.51749 | 三候选全部联合胜 |
| 星形 | 0.13757 / 0.40143 / 0.77097 | 三候选均未联合胜 |

要点：

- 十字形状上，三个反演候选对真实迁移整形基线取得三指标联合胜，离线模型空间成立。
- 星形形状上，对照的能量虽低，但核心区变异系数与目标相关系数更优，反演候选未能三指标同时同向更优，联合胜不成立。
- 两形状结果不一致，说明反演优势并非跨形状稳定复现；此为离线模型结论，**不构成机上证明**，不改写为全胜。

## 4. 单模型上机前置门禁逐门结果

门禁输入为既有单模型采集清单 `data/debug/target_phase_offzero_20261211/live/capture_manifest.json` 与光瞳刀口判定 `data/capture/halfplane_boundary_20261215_y/summary.json`。共 9 门，8 门通过、1 门硬失败，判定 **NO_GO**。落盘产物 `data/debug/target_phase_offline_audit_20261222/preflight.json`。

| 门禁 | 状态 | 依据摘要 |
| --- | --- | --- |
| 采集模式已记录 | PASS | 模式为 live，dry_run 证据不得充当实测 |
| 相位盘哈希完整性 | PASS | 四块单模型相位盘均有合法 SHA-256 |
| 反演盘与迁移盘互异 | PASS | 反演盘与真实迁移整形盘互异（迁移盘等于 final 属预期，不作互异要求） |
| CCD 坐标语义 | PASS | 坐标系统为 CCD 坐标，禁止把 CCD +x 当作 SLM +x |
| 零级与目标不交叠 | PASS | 不交叠，间隙 80.680 px |
| 曝光窗口收敛 | PASS | 曝光 0.097 ms，峰值窗口 (2000.0, 3600.0)，峰值 3001.0，饱和像素 0 |
| 调制探针通过 | PASS | 探针通过 |
| 冻结分母先于帧记录 | PASS | 总能量、目标内能量分母、平场核心均值均已先于帧记录 |
| **光瞳半径门禁** | **HARD_FAIL** | 刀口判定为光瞳半径硬失败，y 轴两遍半径与两遍半径差均未达标，`y.C5b_fit_stability` 判据未过 |

光瞳半径门禁直接复述冻结刀口判据，未新增或放宽半径阈值。历史实测光瞳锚点 262 px 仅作口径说明，不参与本次门禁的通过判定；缺光瞳判定证据时该门记为不可评估，不自动视为通过。

## 5. GO / NO-GO 结论

- **离线对账：PASS。** 落盘结论可由结果表独立重算得到，无漂移，冻结三指标联合胜计数一致。
- **单模型上机前置门禁：NO_GO。** 唯一硬失败为光瞳半径门禁（刀口判定为光瞳半径硬失败，y 轴判据未过）。

**上机判定**：在光瞳半径门禁硬失败消除之前，单模型入口**不可上机**。该阻断为数据质量与光瞳几何硬失败，与指标方向无关。

## 6. 与既有结论的关系

- 本轮离线对账**确认**既有离线基准的落盘结论可复算，未产生新的模型结论，也未改变任何冻结判据。
- 本轮门禁**复用**既有光瞳刀口实测判定，未放宽、未替代、未翻案任何历史冻结判据。
- 既有机上对照结论（十字形状反演三指标联合胜、星形仅能量升高而其余两指标劣化、跨形状泛化未成立）为证伪性结果，本轮不改写、不外推。
- 已知缺口依旧成立：不存在真实的「帧、目标 → 相位」训练对；相位作用于整块面板而光瞳仅占小部分面积；few-shot 曾选半径与物理半径存在显著失配；台基分母存在口径冲突；目标内能量单指标会被中央亮斑抬高。上述缺口不因本轮离线复核而消除。

## 7. 任务项与后续

| 任务项 | 状态 |
| --- | --- |
| 离线对账脚本与定向单测 | 已完成 |
| 单模型前置门禁脚本与定向单测 | 已完成 |
| 离线对账复跑 | 已完成，PASS |
| 前置门禁复跑 | 已完成，NO_GO |
| 消除光瞳半径硬失败 | 未开始，阻塞上机 |
| 单模型上机采集 | 未开始，被本轮停机与光瞳硬失败双重阻断 |

下一轮上机前的**必要条件**：重新完成光瞳刀口实测并取得通过判定，使光瞳半径门禁由硬失败转为通过；在此之前不得执行任何单模型上机采集。

## 8. 结论

本轮以纯离线方式完成了「可微前向 + 梯度反演」方法的对账与单模型上机前置门禁复核。离线对账确认既有结论可复算、无漂移；前置门禁明确给出 NO_GO，唯一硬失败为光瞳半径门禁。在光瞳几何硬失败消除前，单模型入口不具备上机条件。本轮未产生任何新的机上结论，未放宽任何冻结判据。

## 复现与自检

```bash
# 1) 离线对账（重算冻结三指标联合胜并与落盘结论对账）
python scripts/slm/target_phase_single_preflight_20261222.py verify-offline \
  --results data/debug/offline_sota_bench_20261210/results.json \
  --out data/debug/target_phase_offline_audit_20261222

# 2) 单模型上机前置门禁复核
python scripts/slm/target_phase_single_preflight_20261222.py preflight \
  --capture-manifest data/debug/target_phase_offzero_20261211/live/capture_manifest.json \
  --pupil-summary data/capture/halfplane_boundary_20261215_y/summary.json \
  --out data/debug/target_phase_offline_audit_20261222

# 3) 定向单测
python -m pytest tests/ao_shaping/scripts/test_target_phase_single_preflight_20261222.py -q
```

## 待登记条目（由 lead 同步）

本轮新增报告与脚本尚未登记进共享索引与溯源登记，以下条目需由 lead 同步，本车道不擅自修改共享索引、`report/README.md` 与 provenance 登记：

- 报告：`report/shape_trials/target_phase_single_preflight_20261222/target_phase_single_preflight_20261222.md`
- 脚本：`scripts/slm/target_phase_single_preflight_20261222.py`
- 单测：`tests/ao_shaping/scripts/test_target_phase_single_preflight_20261222.py`
- 产物：`data/debug/target_phase_offline_audit_20261222/offline_verify.json`、`data/debug/target_phase_offline_audit_20261222/preflight.json`
